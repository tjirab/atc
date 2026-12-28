"""Multi-agent, multi-provider async Coordinator facade with modular orchestration backends."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from atc.agents import (
    AgentProvider,
    AgentRegistry,
    AgentTurnResult,
    QuotaReport,
    TokenUsage,
)
from atc.ci_gate import (
    CIGate,
)
from atc.ci_gate import (
    format_ci_blocking_issues as _format_ci_blocking_issues,
)
from atc.ci_gate import (
    format_ci_failure_summary as _format_ci_failure_summary,
)
from atc.ci_gate import (
    merge_conflict_blocking_issue as _merge_conflict_blocking_issue,
)
from atc.config import REVIEW_SCHEMA_PATH, WORKER_SCHEMA_PATH
from atc.db import ACTIVE_TASK_STATUSES, Database
from atc.events import (
    CoordinatorConflictError as CoordinatorConflictError,
)
from atc.events import (
    EventBus as EventBus,
)
from atc.events import (
    extract_step_label as _extract_step_label,
)
from atc.events import (
    send_desktop_notification as _send_desktop_notification,
)
from atc.events import (
    utc_iso as _utc_iso,
)
from atc.followup import FollowupRunner
from atc.human_input import HumanInputHandler, validate_artifact_mode
from atc.phases import (
    ORCHESTRATOR_FRESH_FIX_CONTEXT_TOKENS as _ORCHESTRATOR_FRESH_FIX_CONTEXT_TOKENS,
)
from atc.phases import (
    escalate_needs_human,
    finalize_draft_pr,
    make_turn_event_handler,
    resolve_fix_resume_conv_id,
    resolve_turn_mode,
    run_fix_phase,
    run_implement_phase,
    run_review_phase,
    run_turn_with_retries,
)
from atc.phases import (
    extract_conflict_base_branch as _extract_conflict_base_branch,
)
from atc.phases import (
    guidance_requests_base_merge as _guidance_requests_base_merge,
)
from atc.providers import (
    CICheckResult,
    TaskProvider,
    TaskProviderError,
    TaskProviderRegistry,
)
from atc.sandbox import SandboxConfig, detect_sandbox_backends, resolve_sandbox_config
from atc.scheduler import Scheduler
from atc.turn_diagnostics import TurnStepTracker
from atc.workers import WorkerPool
from atc.workflow import (
    CheckResult,
    CommitPushResult,
    MergePrepResult,
    WorktreeCleanupResult,
    WorktreeSetup,
    _tail,
    commit_and_push_worktree,
    prepare_base_merge,
    provision_worktree,
    run_repo_checks,
)
from atc.worktree_cleanup import CleanupSummary, WorktreeCleaner

__all__ = [
    "Coordinator",
    "CoordinatorConflictError",
    "EventBus",
    "_ORCHESTRATOR_FRESH_FIX_CONTEXT_TOKENS",
    "_extract_conflict_base_branch",
    "_extract_step_label",
    "_format_ci_blocking_issues",
    "_format_ci_failure_summary",
    "_guidance_requests_base_merge",
    "_merge_conflict_blocking_issue",
    "_send_desktop_notification",
    "_utc_iso",
]

_DONE_CLEANUP_LABEL_FIELDS: dict[str, tuple[str, ...]] = {
    "queued": ("queue_label",),
    "implementing": ("in_progress_label", "queue_label"),
    "reviewing": ("in_progress_label", "queue_label"),
    "fixing": ("in_progress_label", "queue_label"),
    "waiting_quota": ("in_progress_label", "queue_label"),
    "needs_human": ("needs_human_label", "in_progress_label"),
    "awaiting_input": ("in_progress_label", "queue_label"),
    "awaiting_approval": ("in_progress_label", "queue_label"),
    "failed": ("needs_human_label", "in_progress_label"),
    "cancelled": ("needs_human_label", "in_progress_label"),
}


class Coordinator:
    """Coordinates multiple repositories across pluggable AgentProvider & TaskProvider backends."""

    def __init__(
        self,
        db: Database,
        *,
        agents: AgentRegistry | None = None,
        task_providers: TaskProviderRegistry | None = None,
        worker_schema_path: Path = WORKER_SCHEMA_PATH,
        review_schema_path: Path = REVIEW_SCHEMA_PATH,
    ) -> None:
        self.db = db
        self.agents = agents or AgentRegistry()
        self.task_providers = task_providers or TaskProviderRegistry()
        self.worker_schema_path = worker_schema_path
        self.review_schema_path = review_schema_path

        self.bus = EventBus()
        self._scheduler = Scheduler(self)
        self._ci_gate = CIGate(self)
        self._followup = FollowupRunner(self)
        self._human_input = HumanInputHandler(self)
        self._worktree_cleaner = WorktreeCleaner(
            self.db,
            task_providers=self.task_providers,
            coordinator=self,
        )

        self.engine_state: str = "paused"
        self.current_activity: str = "Coordinator paused."
        self.current_activity_at: str | None = None
        self.last_poll_at: str | None = None
        self.next_poll_at: str | None = None
        self.quota_report: QuotaReport | None = None
        self.quota_error: str | None = None
        self.quota_wait_until: str | None = None
        self.repo_queues: dict[str, list[dict[str, Any]]] = {}
        self.agent_models: dict[str, list[dict[str, str]]] = {}

        self._workers = WorkerPool()
        self._wake_event = asyncio.Event()
        self._main_task: asyncio.Task[None] | None = None
        self._stop_requested = False
        self._last_check_results: dict[int, tuple[str, CheckResult]] = {}

    # --- Active Execution Compatibility Properties ---

    @property
    def active_task_id(self) -> int | None:
        return self._workers.primary_task_id()

    @active_task_id.setter
    def active_task_id(self, value: int | None) -> None:
        self._workers.legacy_active_task_id = value

    @property
    def active_task_ids(self) -> list[int]:
        return self._workers.active_task_ids()

    @property
    def active_turn_tokens(self) -> dict[str, int]:
        primary = self._workers.primary_task_id()
        if primary is not None and self._workers.get_slot(primary) is not None:
            return self._workers.get_turn_tokens(primary)
        return self._workers.legacy_turn_tokens

    @active_turn_tokens.setter
    def active_turn_tokens(self, value: dict[str, int]) -> None:
        primary = self._workers.primary_task_id()
        if primary is not None and self._workers.get_slot(primary) is not None:
            self._workers.set_turn_tokens(primary, value)
        self._workers.legacy_turn_tokens = dict(value)

    @property
    def _active_turn_task(self) -> asyncio.Task[Any] | None:
        return self._workers.legacy_turn_task or self._workers.primary_turn_task()

    @_active_turn_task.setter
    def _active_turn_task(self, value: asyncio.Task[Any] | None) -> None:
        self._workers.legacy_turn_task = value

    @property
    def _manual_task(self) -> asyncio.Task[None] | None:
        return self._workers.latest_manual_task()

    @_manual_task.setter
    def _manual_task(self, value: asyncio.Task[None] | None) -> None:
        if value is None:
            return

    @property
    def _cancel_requested(self) -> bool:
        return self._workers.has_any_cancel_requested()

    @_cancel_requested.setter
    def _cancel_requested(self, value: bool) -> None:
        self._workers.legacy_cancel_requested = value

    # --- Provider Resolution ---

    def resolve_task_providers(self, repo: dict[str, Any]) -> list[TaskProvider]:
        settings = self.db.get_settings()
        names = repo.get("task_providers") or [
            repo.get("task_provider") or settings.get("default_task_provider") or "github"
        ]
        return [self.task_providers.get(str(n)) for n in names]

    def resolve_task_provider(self, repo: dict[str, Any]) -> TaskProvider:
        return self.resolve_task_providers(repo)[0]

    def resolve_task_provider_for_task(
        self, task: dict[str, Any], repo: dict[str, Any]
    ) -> TaskProvider:
        name = task.get("source_provider") or repo.get("task_provider") or "github"
        return self.task_providers.get(str(name))

    def resolve_agent(self, repo: dict[str, Any], *, is_review: bool) -> AgentProvider:
        settings = self.db.get_settings()
        worker_name = repo.get("agent_provider") or settings.get("default_agent") or "agy"
        if is_review:
            rev_name = (
                repo.get("review_agent_provider")
                or settings.get("default_review_agent")
                or worker_name
            )
            return self.agents.get(rev_name)
        return self.agents.get(worker_name)

    def resolve_turn_model_and_effort(
        self, repo: dict[str, Any], *, is_review: bool
    ) -> tuple[str, str]:
        settings = self.db.get_settings()
        if is_review:
            model = (
                repo.get("review_model")
                or settings.get("review_model")
                or repo.get("worker_model")
                or settings.get("worker_model")
                or ""
            )
            effort = (
                repo.get("review_effort")
                or settings.get("review_effort")
                or repo.get("worker_effort")
                or settings.get("worker_effort")
                or ""
            )
            return model, effort
        model = repo.get("worker_model") or settings.get("worker_model") or ""
        effort = repo.get("worker_effort") or settings.get("worker_effort") or ""
        return model, effort

    def resolve_quota_group(self, repo: dict[str, Any], *, is_review: bool) -> str:
        settings = self.db.get_settings()
        explicit = str(repo.get("quota_group") or "").strip()
        if explicit:
            return explicit
        model, _ = self.resolve_turn_model_and_effort(repo, is_review=is_review)
        lowered = model.lower()
        if lowered.startswith(("claude", "gpt")):
            return "Claude and GPT models"
        if lowered.startswith("gemini"):
            return "Gemini Models"
        return settings.get("quota_group") or "Gemini Models"

    def resolve_sandbox(self, repo: dict[str, Any]) -> SandboxConfig:
        """Resolve effective sandbox settings for `repo` (per-repo overrides global)."""
        return resolve_sandbox_config(self.db.get_settings(), repo)

    # --- Workflow Hooks (indirection keeps module-level monkeypatching intact) ---

    async def _provision_worktree(self, *args: Any, **kwargs: Any) -> WorktreeSetup:
        repo_path = args[0] if args else kwargs.get("repo_path")
        if isinstance(repo_path, (Path, str)):
            async with self._workers.repo_git_lock(Path(repo_path)):
                return await provision_worktree(*args, **kwargs)
        return await provision_worktree(*args, **kwargs)

    async def _commit_and_push_worktree(self, *args: Any, **kwargs: Any) -> CommitPushResult:
        return await commit_and_push_worktree(*args, **kwargs)

    async def _run_repo_checks(self, *args: Any, **kwargs: Any) -> CheckResult | None:
        return await run_repo_checks(*args, **kwargs)

    async def _prepare_base_merge(self, *args: Any, **kwargs: Any) -> MergePrepResult:
        return await prepare_base_merge(*args, **kwargs)

    # --- Lifecycle ---

    async def start(self) -> None:
        """Start the background coordinator loop."""
        if self._main_task and not self._main_task.done():
            return
        self._stop_requested = False
        settings = self.db.get_settings()
        if settings.get("runner_enabled") == "true":
            self.engine_state = "idle"
            self._set_activity("Starting coordinator...")
        else:
            self.engine_state = "paused"
            self._set_activity("Coordinator paused.")
        self._main_task = asyncio.create_task(self._run_loop(), name="atc-coordinator")
        await self.refresh_models()
        await self.refresh_quota()

    async def stop(self) -> None:
        """Cancel all active turns/workers and stop the background coordinator loop."""
        self._stop_requested = True
        self._wake_event.set()
        await self._workers.stop_all()
        if self._main_task and not self._main_task.done():
            self._main_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._main_task

    # --- Public Controls & State Helpers ---

    def _is_enabled(self) -> bool:
        return self.db.get_settings().get("runner_enabled") == "true"

    def is_task_active(self, task_id: int) -> bool:
        return self._workers.is_task_active(task_id)

    def _is_busy(self) -> bool:
        return not self._workers.has_capacity(self.db.get_settings())

    def _mark_engine_running(self) -> None:
        if self.engine_state not in ("draining", "weekly_paused"):
            self.engine_state = "running"

    def _reconcile_engine_state(
        self, *, manual: bool = False, prev_engine_state: str = "paused"
    ) -> None:
        if self._workers.has_active_workers():
            return
        if self.engine_state == "weekly_paused":
            self._set_activity("Paused — weekly quota floor reached.")
            return
        if self.engine_state == "waiting_quota" and self.quota_wait_until:
            return
        if manual:
            self._restore_state_after_manual(prev_engine_state)
        elif not self._is_enabled():
            self.engine_state = "paused"
            self.next_poll_at = None
            self._set_activity("Coordinator paused.")

    def _restore_state_after_manual(self, prev_engine_state: str) -> None:
        """Restore engine_state and idle/paused activity after a manual follow-up or run."""
        if self._is_enabled():
            self.engine_state = "idle"
            self._set_activity(self._idle_activity_message())
        elif prev_engine_state == "weekly_paused":
            self.engine_state = "weekly_paused"
            self._set_activity("Paused — weekly quota floor reached.")
        else:
            self.engine_state = "paused"
            self._set_activity("Coordinator paused.")

    def _set_activity(
        self,
        message: str,
        *,
        task_id: int | None = None,
        publish: bool = False,
        record: bool = False,
        tokens: dict[str, int] | None = None,
    ) -> None:
        now = _utc_iso()
        self.current_activity = message
        self.current_activity_at = now
        if task_id is not None:
            self._workers.set_activity(task_id, message, now)
        if publish:
            payload: dict[str, Any] = {
                "message": message,
                "task_id": task_id,
                "is_current": True,
            }
            if tokens is not None:
                payload["tokens"] = tokens
            self.bus.publish("activity", payload, record=record)

    def _record_log(
        self,
        message: str,
        *,
        task_id: int | None = None,
        update_activity: bool = True,
    ) -> None:
        if update_activity:
            self._set_activity(message, task_id=task_id, publish=True, record=True)
        else:
            self.bus.publish(
                "activity",
                {"message": message, "task_id": task_id, "is_current": False},
                record=True,
            )

    def _broadcast_state(self) -> None:
        if not self.bus.has_subscribers():
            return
        self.bus.publish(
            "state",
            {"snapshot": self.snapshot(include_events=False)},
            record=False,
        )

    async def set_runner_enabled(self, enabled: bool) -> dict[str, Any]:
        """Enable or pause the coordinator globally (draining gracefully if mid-turn)."""
        self.db.set_setting("runner_enabled", "true" if enabled else "false")
        if enabled:
            if self.engine_state in ("paused", "weekly_paused"):
                self.engine_state = "idle"
                self._set_activity("Coordinator enabled — preparing to poll...")
            self.quota_wait_until = None
            self._scheduler.clear_quota_backoff()
            self._record_log("Coordinator enabled.", update_activity=False)
        else:
            if self._workers.has_active_workers() or self._workers.has_active_turns():
                self.engine_state = "draining"
                self._record_log(
                    "Coordinator pausing after active turn(s) finish (draining)..."
                )
            else:
                self.engine_state = "paused"
                self.next_poll_at = None
                self._record_log("Coordinator paused.")
        self._wake_event.set()
        self._broadcast_state()
        return self.snapshot()

    async def cancel_task(self, task_id: int) -> bool:
        """Cancel a specific active task or follow-up turn."""
        if not self._workers.cancel_task(task_id):
            return False
        self._record_log(f"Cancellation requested for task #{task_id}.", task_id=task_id)
        return True

    async def cancel_active_task(self, task_id: int | None = None) -> bool:
        """Cancel a specific active task, or all active turns when `task_id` is omitted."""
        if task_id is not None:
            return await self.cancel_task(task_id)
        cancelled_ids = self._workers.cancel_all()
        if not cancelled_ids and not self._workers.legacy_cancel_requested:
            return False
        if len(cancelled_ids) == 1:
            self._record_log(
                f"Cancellation requested for task #{cancelled_ids[0]}.",
                task_id=cancelled_ids[0],
            )
        else:
            self._record_log("Cancellation requested for active turn(s).")
        return True

    async def trigger_issue(
        self,
        repo_id: int,
        issue_number: int,
        *,
        provider_name: str | None = None,
        artifact_mode: str = "",
    ) -> dict[str, Any]:
        """Queue a specific work item for immediate pickup."""
        clean_mode = validate_artifact_mode(artifact_mode, allow_empty=True)
        repo = self.db.get_repo(repo_id)
        if not repo:
            raise ValueError(f"Repository {repo_id} not found")
        if self.db.has_active_task_for_issue(repo_id, issue_number):
            raise ValueError(f"Issue #{issue_number} in {repo['name']} already has an active task")

        if provider_name:
            provider = self.task_providers.get(provider_name)
        else:
            provider = self.resolve_task_provider(repo)
        item = await provider.get_item(Path(repo["path"]), str(issue_number))
        task = self.db.create_task(
            repo_id,
            issue_number,
            source_provider=provider.name,
            issue_title=item.title,
            issue_url=item.url,
            status="queued",
            phase="implement",
            stage="triage",
            round_num=1,
            max_rounds=int(repo["max_rounds"]),
            artifact_mode=clean_mode,
        )
        self._record_log(
            f"Manually queued {repo['name']}#{issue_number} ({provider.name}): "
            f"{task['issue_title']}",
            task_id=task["id"],
            update_activity=False,
        )
        self._wake_event.set()
        self._broadcast_state()
        return task

    async def retry_task(self, task_id: int, *, guidance: str = "") -> dict[str, Any]:
        """Re-queue a failed, cancelled, or needs_human task from its last checkpoint."""
        task = self.db.get_task(task_id)
        if not task:
            raise ValueError(f"Task {task_id} not found")
        if task["status"] in ACTIVE_TASK_STATUSES:
            raise ValueError(f"Task #{task_id} is already {task['status']}")

        clean_guidance = guidance.strip()
        has_pr = int(task["pr_number"] or 0) > 0 and bool(task["worktree_dir"])
        wt_dir = str(task.get("worktree_dir") or "")
        has_worktree_session = (
            bool(wt_dir) and Path(wt_dir).is_dir() and bool(task.get("worker_conv_id"))
        )
        max_rounds = int(task["max_rounds"] or 3)
        cur_round = int(task["round"] or 1)
        next_blocking = list(task.get("blocking_issues") or [])

        if clean_guidance and (has_pr or has_worktree_session):
            next_phase = "fix"
            next_round = 1 if cur_round >= max_rounds else cur_round
        elif (
            not has_pr
            and task["status"] == "needs_human"
            and has_worktree_session
            and (next_blocking or task.get("error_message"))
        ):
            next_phase = "fix"
            next_round = 1 if cur_round >= max_rounds else cur_round
            if not next_blocking and task.get("error_message"):
                next_blocking = [f"Previous failure:\n{_tail(str(task['error_message']), 4000)}"]
        else:
            next_phase = "review" if has_pr else "implement"
            next_round = min(cur_round, max_rounds) if next_phase == "review" else cur_round

        next_stage = (
            "review"
            if next_phase == "review"
            else ("implement" if next_phase == "fix" or has_worktree_session else "triage")
        )
        updated = self.db.update_task(
            task_id,
            status="queued",
            phase=next_phase,
            stage=next_stage,
            round=next_round,
            error_message="",
            human_guidance=clean_guidance,
            blocking_issues=next_blocking,
            pending_questions=[],
            finished_at=None,
        )
        assert updated is not None
        self._record_log(
            f"Re-queued task #{task_id} ({updated['repo_name']}#{updated['issue_number']}) "
            f"at phase={next_phase}, round={next_round}",
            task_id=task_id,
            update_activity=False,
        )
        self._wake_event.set()
        self._broadcast_state()
        return updated

    async def mark_task_done(self, task_id: int, *, note: str = "") -> dict[str, Any]:
        """Manually mark a task as done, cleaning up provider labels and queue cache."""
        task = self.db.get_task(task_id)
        if not task:
            raise LookupError(f"Task {task_id} not found")
        if self.is_task_active(task_id):
            raise CoordinatorConflictError(
                f"Task #{task_id} is currently running; cancel it first."
            )
        if task["status"] in ("approved", "done"):
            raise ValueError(f"Task #{task_id} is already {task['status']}")

        repo = self.db.get_repo(int(task["repo_id"]))
        prev_status = str(task["status"])
        clean_note = note.strip()
        summary = (
            f"Manually marked as done: {clean_note}"
            if clean_note
            else (str(task.get("last_summary") or "").strip() or "Manually marked as done.")
        )
        msg_text = (
            f"Manually marked as done: {clean_note}"
            if clean_note
            else "Manually marked as done — no further attention required."
        )

        # Persist the terminal transition and prune caches before any await so
        # _run_loop() and concurrent callers cannot race on this task.
        updated = self.db.update_task(
            task_id,
            status="done",
            phase="done",
            stage="done",
            error_message="",
            blocking_issues=[],
            human_guidance="",
            last_summary=summary,
            finished_at=_utc_iso(),
        )
        assert updated is not None
        self.db.add_task_message(task_id, role="system", content=msg_text, mode="done")
        if repo:
            queue_key = str(repo["id"])
            if queue_key in self.repo_queues:
                issue_num = int(task["issue_number"])
                self.repo_queues[queue_key] = [
                    item
                    for item in self.repo_queues[queue_key]
                    if int(item.get("number") or 0) != issue_num
                ]

        self._record_log(
            f"Manually marked task #{task_id} ({updated['repo_name']}#"
            f"{updated['issue_number']}) as done.",
            task_id=task_id,
            update_activity=False,
        )
        self._broadcast_state()

        if repo and Path(str(repo["path"])).is_dir():
            label_fields = _DONE_CLEANUP_LABEL_FIELDS.get(prev_status, ())
            labels_to_remove: list[str] = []
            for field in label_fields:
                clean_lbl = str(repo.get(field) or "").strip()
                if clean_lbl and clean_lbl not in labels_to_remove:
                    labels_to_remove.append(clean_lbl)

            if labels_to_remove:
                repo_path = Path(str(repo["path"]))
                with contextlib.suppress(KeyError):
                    provider = self.resolve_task_provider_for_task(task, repo)
                    for lbl in labels_to_remove:
                        with contextlib.suppress(TaskProviderError):
                            await provider.transition_item(
                                repo_path, str(task["issue_number"]), lbl, None
                            )

        if (
            self.db.get_settings().get("auto_cleanup_worktrees", "true") == "true"
            and str(task.get("worktree_dir") or "").strip()
        ):
            await self._worktree_cleaner.cleanup_task_worktree(task_id, auto=True)
            updated = self.db.get_task(task_id) or updated

        return updated

    async def cleanup_worktrees(self, **kwargs: Any) -> CleanupSummary:
        """Clean up done, merged/closed PR, and stale task worktrees."""
        return await self._worktree_cleaner.cleanup_worktrees(**kwargs)

    async def cleanup_task_worktree(self, task_id: int, **kwargs: Any) -> WorktreeCleanupResult:
        """Clean up the worktree recorded on a single task."""
        return await self._worktree_cleaner.cleanup_task_worktree(task_id, **kwargs)

    def _spawn_task(self, task: dict[str, Any], *, manual: bool = False) -> asyncio.Task[None]:
        task_id = int(task["id"])
        wt_str = str(task.get("worktree_dir") or "").strip()
        slot = self._workers.register_slot(
            task_id,
            int(task["repo_id"]),
            manual=manual,
            kind="task",
            workdir=Path(wt_str) if wt_str else None,
        )
        prefix = "atc-manual-task" if manual else "atc-task"
        runner = asyncio.create_task(
            self._execute_task(task, manual=manual), name=f"{prefix}-{task_id}"
        )
        slot.runner_task = runner
        return runner

    def _launch_manual_task(self, task: dict[str, Any]) -> None:
        self._spawn_task(task, manual=True)

    def snapshot(self, *, include_events: bool = True) -> dict[str, Any]:
        """Return full dashboard state payload for `/api/state` and SSE."""
        settings = self.db.get_settings()
        repos = self.db.list_repos()
        last_poll_at = self.last_poll_at or max(
            (str(r["last_polled_at"]) for r in repos if r.get("last_polled_at")),
            default=None,
        )
        active_ids = self._workers.active_task_ids()
        active_tasks: list[dict[str, Any]] = []
        for tid in active_ids:
            row = self.db.get_task(tid)
            if not row:
                continue
            slot = self._workers.get_slot(tid)
            row["live_tokens"] = self._workers.get_turn_tokens(tid)
            row["live_activity"] = slot.activity if slot else self.current_activity
            row["live_activity_at"] = slot.activity_at if slot else self.current_activity_at
            row["worker_kind"] = slot.kind if slot else "task"
            row["manual"] = slot.manual if slot else False
            row["started_at"] = slot.started_at if slot else ""
            active_tasks.append(row)
        active_task = (
            active_tasks[0]
            if active_tasks
            else (self.db.get_task(self.active_task_id) if self.active_task_id else None)
        )
        agents_meta = [
            {**a, "models": self.agent_models.get(a["name"], [])}
            for a in self.agents.list_providers()
        ]
        payload: dict[str, Any] = {
            "engine_state": self.engine_state,
            "runner_enabled": settings.get("runner_enabled") == "true",
            "current_activity": self.current_activity,
            "current_activity_at": self.current_activity_at,
            "last_poll_at": last_poll_at,
            "next_poll_at": self.next_poll_at,
            "active_task_id": self.active_task_id,
            "active_task_ids": active_ids,
            "active_task": active_task,
            "active_tasks": active_tasks,
            "active_turn_tokens": dict(self.active_turn_tokens),
            "concurrency": self._workers.concurrency_summary(settings),
            "quota": self.quota_report.to_dict() if self.quota_report else None,
            "quota_error": self.quota_error,
            "quota_wait_until": self.quota_wait_until,
            "settings": settings,
            "repos": repos,
            "repo_queues": self.repo_queues,
            "tasks": self.db.list_tasks(limit=100),
            "kpis": self.db.get_kpi_stats(),
            "available_agents": agents_meta,
            "available_task_providers": self.task_providers.list_providers(),
            "available_sandboxes": detect_sandbox_backends(),
        }
        if include_events:
            payload["events"] = self.bus.history()
        return payload

    # --- Task Execution State Machine ---

    async def _execute_task(self, task: dict[str, Any], *, manual: bool = False) -> None:
        task_id = int(task["id"])
        repo = self.db.get_repo(int(task["repo_id"]))
        if not repo:
            self.db.update_task(task_id, status="failed", error_message="Repository deleted")
            return

        prev_engine_state = self.engine_state
        wt_str = str(task.get("worktree_dir") or "").strip()
        self._workers.ensure_slot(
            task_id,
            int(task["repo_id"]),
            manual=manual,
            kind="task",
            workdir=Path(wt_str) if wt_str else None,
            runner_task=asyncio.current_task(),
        )
        self._workers.clear_cancel(task_id)
        try:
            if task["phase"] == "implement":
                ok = await self._run_implement_phase(task, repo, manual=manual)
                if not ok:
                    return
                task = self.db.get_task(task_id) or task

            while int(task["round"]) <= int(task["max_rounds"]):
                if self._stop_requested:
                    return
                if not manual and not self._is_enabled():
                    if self.engine_state != "weekly_paused":
                        self.engine_state = (
                            "draining"
                            if self._workers.active_count(exclude_task_id=task_id) > 0
                            else "paused"
                        )
                    self._record_log(
                        f"Paused before {task['phase']} round {task['round']}.",
                        task_id=task_id,
                    )
                    self._broadcast_state()
                    return

                if task["phase"] == "review":
                    if not manual:
                        review_agent = self.resolve_agent(repo, is_review=True)
                        review_qgroup = self.resolve_quota_group(repo, is_review=True)
                        if not await self._ensure_quota_ready(review_agent.name, review_qgroup):
                            self.db.update_task(task_id, status="waiting_quota")
                            return

                    done = await self._run_review_phase(task, repo)
                    if done:
                        return
                    task = self.db.get_task(task_id) or task

                if task["phase"] == "fix":
                    if self._stop_requested:
                        return
                    if not manual and not self._is_enabled():
                        if self.engine_state != "weekly_paused":
                            self.engine_state = (
                                "draining"
                                if self._workers.active_count(exclude_task_id=task_id) > 0
                                else "paused"
                            )
                        self._record_log(
                            f"Paused before fix round {task['round']}.", task_id=task_id
                        )
                        self._broadcast_state()
                        return
                    if not manual:
                        worker_agent = self.resolve_agent(repo, is_review=False)
                        worker_qgroup = self.resolve_quota_group(repo, is_review=False)
                        if not await self._ensure_quota_ready(worker_agent.name, worker_qgroup):
                            self.db.update_task(task_id, status="waiting_quota")
                            return

                    ok = await self._run_fix_phase(task, repo)
                    if not ok:
                        return
                    task = self.db.get_task(task_id) or task
        except asyncio.CancelledError:
            if self._workers.is_cancel_requested(task_id):
                self.db.update_task(
                    task_id,
                    status="cancelled",
                    error_message="Cancelled by user",
                    finished_at=_utc_iso(),
                )
                self._record_log(f"Task #{task_id} cancelled.", task_id=task_id)
            else:
                raise
        finally:
            self._last_check_results.pop(task_id, None)
            self._workers.finish_slot(task_id)
            self._reconcile_engine_state(manual=manual, prev_engine_state=prev_engine_state)
            self._wake_event.set()
            self._broadcast_state()

    # --- Delegated Follow-up Chat ---

    async def _run_followup_chat(
        self,
        task: dict[str, Any],
        repo: dict[str, Any],
        workdir: Path,
        message: str,
        user_msg: dict[str, Any],
    ) -> None:
        await self._followup.run_followup_chat(task, repo, workdir, message, user_msg)

    async def followup_task(
        self, task_id: int, message: str, *, reverify: bool = False
    ) -> dict[str, Any]:
        """Send an in-task follow-up chat message or queue a fix+review+CI re-verification."""
        return await self._followup.followup_task(task_id, message, reverify=reverify)

    # --- Delegated Human Input & Plan Review ---

    async def _pause_for_input(self, *args: Any, **kwargs: Any) -> None:
        await self._human_input.pause_for_input(*args, **kwargs)

    async def _pause_for_plan_approval(self, *args: Any, **kwargs: Any) -> None:
        await self._human_input.pause_for_plan_approval(*args, **kwargs)

    async def submit_task_input(
        self,
        task_id: int,
        *,
        answers: dict[str, Any] | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Persist user answers to pending questions and re-queue the task."""
        return await self._human_input.submit_user_input(
            task_id, answers=answers, note=note
        )

    async def review_task_plan(
        self,
        task_id: int,
        *,
        decision: str,
        feedback: str = "",
    ) -> dict[str, Any]:
        """Process a user's plan review decision (`approve`, `revise`, or `approve_done`)."""
        return await self._human_input.review_plan(
            task_id, decision=decision, feedback=feedback
        )

    # --- Delegated CI Gating ---

    async def check_task_ci(self, task_id: int, *, auto_fix: bool = False) -> dict[str, Any]:
        """Inspect live remote CI checks for a task's PR and optionally trigger self-heal."""
        return await self._ci_gate.check_task_ci(task_id, auto_fix=auto_fix)

    async def _wait_for_ci_checks(
        self,
        *,
        task_id: int,
        pr_number: int,
        repo_path: Path,
        worktree_path: Path,
        provider: TaskProvider,
    ) -> CICheckResult | None:
        return await self._ci_gate.wait_for_ci_checks(
            task_id=task_id,
            pr_number=pr_number,
            repo_path=repo_path,
            worktree_path=worktree_path,
            provider=provider,
        )

    # --- Delegated Scheduler ---

    async def refresh_models(self) -> None:
        """Discover available models for each installed agent provider."""
        await self._scheduler.refresh_models()

    async def refresh_quota(
        self,
        agent_name: str | None = None,
        quota_group: str | None = None,
    ) -> tuple[QuotaReport | None, bool]:
        """Refresh quota from the specified or default agent."""
        return await self._scheduler.refresh_quota(agent_name, quota_group)

    async def poll_repo(self, repo: dict[str, Any]) -> list[dict[str, Any]]:
        """Poll open review counts and queued items across all configured task providers."""
        return await self._scheduler.poll_repo(repo)

    def _idle_activity_message(self) -> str:
        return self._scheduler.idle_activity_message()

    async def refresh_now(self) -> dict[str, Any]:
        """Refresh models, quota, and poll all enabled repositories immediately."""
        return await self._scheduler.refresh_now()

    async def _sleep_wakeable(self, seconds: float) -> None:
        await self._scheduler.sleep_wakeable(seconds)

    async def _run_loop(self) -> None:
        await self._scheduler.run_loop()

    async def _ensure_quota_ready(
        self, agent_name: str | None = None, quota_group: str | None = None
    ) -> bool:
        return await self._scheduler.ensure_quota_ready(agent_name, quota_group)

    async def _select_next_task(self) -> dict[str, Any] | None:
        return await self._scheduler.select_next_task()

    # --- Delegated Phase Runners ---

    async def _run_implement_phase(
        self, task: dict[str, Any], repo: dict[str, Any], *, manual: bool = False
    ) -> bool:
        return await run_implement_phase(self, task, repo, manual=manual)

    async def _finalize_draft_pr(
        self,
        *,
        task: dict[str, Any],
        repo: dict[str, Any],
        provider: TaskProvider,
        repo_path: Path,
        wt_path: Path,
        issue_num: int,
        issue_title: str,
        branch: str,
        default_branch: str,
        commit_sha: str,
        out: dict[str, Any],
        summary: str,
        conv_id: str,
        w_status: str = "done",
    ) -> tuple[int, str] | None:
        return await finalize_draft_pr(
            self,
            task=task,
            repo=repo,
            provider=provider,
            repo_path=repo_path,
            wt_path=wt_path,
            issue_num=issue_num,
            issue_title=issue_title,
            branch=branch,
            default_branch=default_branch,
            commit_sha=commit_sha,
            out=out,
            summary=summary,
            conv_id=conv_id,
            w_status=w_status,
        )

    async def _run_review_phase(self, task: dict[str, Any], repo: dict[str, Any]) -> bool:
        return await run_review_phase(self, task, repo)

    def _resolve_fix_resume_conv_id(
        self,
        task_id: int,
        worker_conv_id: str,
        *,
        worker_model: str,
        settings: dict[str, str],
    ) -> tuple[str, str]:
        return resolve_fix_resume_conv_id(
            self,
            task_id,
            worker_conv_id,
            worker_model=worker_model,
            settings=settings,
        )

    async def _run_fix_phase(self, task: dict[str, Any], repo: dict[str, Any]) -> bool:
        return await run_fix_phase(self, task, repo)

    @staticmethod
    def _resolve_turn_mode(kind: str, settings: dict[str, str]) -> str:
        return resolve_turn_mode(kind, settings)

    def _make_turn_event_handler(
        self,
        *,
        task_id: int,
        turn_id: int,
        step_usages: dict[int, TokenUsage],
        turn_mono_start: float,
        step_first_seen: dict[int, float],
        turn_kind: str = "",
        initial_stage: str = "",
        on_text_delta: Callable[[int, str], Awaitable[None]] | None = None,
        step_tracker: TurnStepTracker | None = None,
    ) -> Callable[[dict[str, Any]], Awaitable[None]]:
        return make_turn_event_handler(
            self,
            task_id=task_id,
            turn_id=turn_id,
            step_usages=step_usages,
            turn_mono_start=turn_mono_start,
            step_first_seen=step_first_seen,
            turn_kind=turn_kind,
            initial_stage=initial_stage,
            on_text_delta=on_text_delta,
            step_tracker=step_tracker,
        )

    async def _run_turn_with_retries(
        self,
        *,
        task_id: int,
        repo: dict[str, Any],
        agent: AgentProvider,
        kind: str,
        round_num: int,
        workdir: Path,
        prompt: str,
        schema_path: Path,
        is_review: bool,
        resume_conv_id: str,
        add_dirs: list[Path] | None = None,
    ) -> AgentTurnResult | None:
        return await run_turn_with_retries(
            self,
            task_id=task_id,
            repo=repo,
            agent=agent,
            kind=kind,
            round_num=round_num,
            workdir=workdir,
            prompt=prompt,
            schema_path=schema_path,
            is_review=is_review,
            resume_conv_id=resume_conv_id,
            add_dirs=add_dirs,
        )

    async def _escalate_needs_human(
        self,
        task: dict[str, Any],
        repo: dict[str, Any],
        issue_number: int,
        pr_number: int,
        reason: str,
        *,
        status: str = "needs_human",
        extra_fields: dict[str, Any] | None = None,
    ) -> None:
        await escalate_needs_human(
            self,
            task,
            repo,
            issue_number,
            pr_number,
            reason,
            status=status,
            extra_fields=extra_fields,
        )
