"""Multi-agent, multi-provider async Coordinator with quota gating and SSE events."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import shutil
import subprocess
import sys
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from atc.agents import (
    AgentProvider,
    AgentRegistry,
    AgentTurnRequest,
    AgentTurnResult,
    QuotaReport,
    TokenUsage,
    seconds_until_reset,
)
from atc.config import REVIEW_SCHEMA_PATH, WORKER_SCHEMA_PATH
from atc.db import ACTIVE_TASK_STATUSES, Database
from atc.escalation import format_escalation_comment
from atc.progress import infer_step_stage
from atc.prompts import (
    build_fix_prompt,
    build_followup_prompt,
    build_review_prompt,
    build_worker_prompt,
)
from atc.providers import (
    CICheckResult,
    TaskProvider,
    TaskProviderError,
    TaskProviderRegistry,
    WorkItem,
)
from atc.repo_config import (
    DEFAULT_CHECK_TIMEOUT_SEC,
    ResolvedRepoRuntime,
    resolve_repo_runtime,
    summarize_repo_runtime,
)
from atc.turn_diagnostics import (
    TERMINAL_STEP_STATES,
    TurnStepTracker,
    diagnose_followup_outcome,
    diagnose_turn_outcome,
)
from atc.workflow import (
    CheckResult,
    MergePrepResult,
    WorktreeSetup,
    _tail,
    commit_and_push_worktree,
    derive_branch_name,
    detect_default_branch,
    format_commit_message,
    format_pr_body,
    format_pr_title,
    get_git_diff_between,
    get_head_sha,
    is_git_repo,
    is_merge_in_progress,
    is_recoverable_commit_push_error,
    list_changed_files,
    prepare_base_merge,
    provision_worktree,
    run_repo_checks,
    update_pr_body_verification,
)

_ORCHESTRATOR_FRESH_FIX_CONTEXT_TOKENS = 100_000

_CONFLICT_BASE_RE = re.compile(r"has merge conflicts with `([^`]+)`")
_CONFLICT_GUIDANCE_RE = re.compile(
    r"\b(?:resolve|fix|handle|address|clear|unblock)\b[^.!?\n]{0,40}\b(?:merge\s+)?conflicts?\b",
    re.IGNORECASE,
)
_NEGATED_MERGE_PREFIX_RE = re.compile(r"\b(?:do\s+not|don't|never)\s+$", re.IGNORECASE)
_DONE_CLEANUP_LABEL_FIELDS: dict[str, tuple[str, ...]] = {
    "queued": ("queue_label",),
    "implementing": ("in_progress_label", "queue_label"),
    "reviewing": ("in_progress_label", "queue_label"),
    "fixing": ("in_progress_label", "queue_label"),
    "waiting_quota": ("in_progress_label", "queue_label"),
    "needs_human": ("needs_human_label", "in_progress_label"),
    "failed": ("needs_human_label", "in_progress_label"),
    "cancelled": ("needs_human_label", "in_progress_label"),
}


def _utc_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_conflict_base_branch(summary: str) -> str:
    match = _CONFLICT_BASE_RE.search(summary or "")
    if not match:
        return ""
    candidate = match.group(1).strip()
    if not candidate or candidate.startswith("-") or any(ch.isspace() for ch in candidate):
        return ""
    return candidate


def _guidance_requests_base_merge(guidance: str, base_branch: str) -> bool:
    """Return True when human guidance explicitly asks to resolve conflicts or merge base."""
    text = (guidance or "").strip()
    if not text:
        return False
    for match in _CONFLICT_GUIDANCE_RE.finditer(text):
        prefix = text[max(0, match.start() - 24) : match.start()]
        if not _NEGATED_MERGE_PREFIX_RE.search(prefix):
            return True
    base = base_branch.strip() or "main"
    branch_alts = "|".join(sorted({re.escape(b) for b in ("main", "master", base) if b}))
    merge_re = re.compile(
        rf"\b(?:merge|sync|update|pull)\b[^.!?\n]{{0,40}}\b(?:origin/)?(?:{branch_alts})\b",
        re.IGNORECASE,
    )
    for match in merge_re.finditer(text):
        prefix = text[max(0, match.start() - 24) : match.start()]
        if not _NEGATED_MERGE_PREFIX_RE.search(prefix):
            return True
    return False


def _merge_conflict_blocking_issue(
    pr_number: int,
    base_branch: str,
    *,
    auto_git: bool = False,
) -> str:
    """Build actionable instructions to resolve PR merge conflicts without rebasing."""
    base = base_branch.strip() or "main"
    pr_ref = f"PR #{pr_number}" if pr_number > 0 else "This PR"
    if auto_git:
        return (
            f"{pr_ref} has merge conflicts with `{base}` so remote CI workflows cannot run. "
            f"`atc` will prepare the merge of `origin/{base}` into this worktree before your "
            "fix turn; resolve all conflicts cleanly (do NOT run `git merge` or `git rebase`), "
            "and verify repository checks pass."
        )
    return (
        f"{pr_ref} has merge conflicts with `{base}` so remote CI workflows cannot run. "
        f"Run `git fetch origin {base} && git merge origin/{base}` inside the worktree, "
        "resolve all conflicts cleanly (do NOT rebase or rewrite pushed history), "
        "and verify repository checks pass."
    )


def _format_ci_failure_summary(pr_number: int, ci_res: CICheckResult) -> str:
    """Format a concise summary for failed CI checks or merge conflicts."""
    if ci_res.merge_conflict:
        base = ci_res.base_branch or "main"
        return (
            f"PR #{pr_number} has merge conflicts with `{base}` "
            "(CI checks cannot run until resolved)."
        )
    return f"CI checks failed on PR #{pr_number} ({ci_res.summary})."


def _format_ci_blocking_issues(
    ci_res: CICheckResult,
    *,
    pr_number: int = 0,
    auto_git: bool = False,
) -> list[str]:
    """Build actionable blocking issue entries from a failed CICheckResult."""
    items: list[str] = []
    if ci_res.merge_conflict:
        items.append(
            _merge_conflict_blocking_issue(
                pr_number, ci_res.base_branch or "main", auto_git=auto_git
            )
        )
    failed = [
        c
        for c in ci_res.checks
        if c.status == "fail" and not (ci_res.merge_conflict and c.conclusion == "CONFLICTING")
    ]
    cancelled = [c for c in ci_res.checks if c.status == "cancelled"]
    targets = failed if failed else cancelled
    for chk in targets:
        prefix = f"{chk.workflow}: " if chk.workflow else ""
        conclusion = chk.conclusion or chk.status
        url_part = f" ({chk.url})" if chk.url else ""
        items.append(f"CI check `{prefix}{chk.name}` failed [{conclusion}]{url_part}")
    if not items and ci_res.summary:
        items.append(ci_res.summary)
    if ci_res.failed_logs:
        items.append(f"CI failure logs:\n{ci_res.failed_logs}")
    return items


def _extract_step_label(step: dict[str, Any]) -> str:
    """Extract a concise single-line label (command, file path, query) from a step_update."""
    tool_name = str(step.get("tool_name") or step.get("tool") or "")
    tool_info = step.get("tool_info")
    params = tool_info.get("parameters") if isinstance(tool_info, dict) else None
    raw = ""
    if (
        tool_name == "update_steps"
        and isinstance(params, dict)
        and isinstance(params.get("steps"), list)
    ):
        steps = params["steps"]
        done = sum(1 for item in steps if isinstance(item, dict) and item.get("status") == "done")
        return f"update_steps ({done}/{len(steps)} done)"[:160]
    if isinstance(params, dict):
        for key in (
            "CommandLine",
            "command",
            "Path",
            "TargetFile",
            "AbsolutePath",
            "DirectoryPath",
            "Query",
            "Pattern",
        ):
            val = params.get(key)
            if isinstance(val, str) and val.strip():
                raw = val.strip()
                if key in ("Path", "TargetFile", "AbsolutePath"):
                    start_line = params.get("StartLine")
                    end_line = params.get("EndLine")
                    if start_line is not None and end_line is not None:
                        raw = f"{raw}#L{start_line}-{end_line}"
                    elif start_line is not None:
                        raw = f"{raw}#L{start_line}"
                    elif end_line is not None:
                        raw = f"{raw}#L1-{end_line}"
                break
    if not raw:
        raw = str(tool_name or step.get("step_type") or "")
    single_line = " ".join(raw.split())
    return single_line[:160]


def _send_desktop_notification(title: str, body: str) -> None:
    """Best-effort desktop notification on macOS (osascript) or Linux (notify-send)."""
    try:
        if sys.platform == "darwin" and shutil.which("osascript"):
            script = f"display notification {json.dumps(body)} with title {json.dumps(title)}"
            subprocess.run(
                ["osascript", "-e", script],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
        elif sys.platform.startswith("linux") and shutil.which("notify-send"):
            subprocess.run(
                ["notify-send", title, body],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
    except Exception:
        pass


class EventBus:
    """In-memory pub/sub for SSE clients plus a ring buffer of recent activity events."""

    def __init__(self, max_history: int = 100) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._history: deque[dict[str, Any]] = deque(maxlen=max_history)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=200)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(queue)

    def history(self) -> list[dict[str, Any]]:
        return list(self._history)

    def publish(self, event_type: str, data: dict[str, Any], *, record: bool = False) -> None:
        payload = {"type": event_type, "ts": _utc_iso(), **data}
        if record:
            self._history.append(payload)
        for queue in list(self._subscribers):
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(payload)


class CoordinatorConflictError(RuntimeError):
    """Raised when an operation conflicts with an active task or busy coordinator."""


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
        self.engine_state: str = "paused"
        self.current_activity: str = "Coordinator paused."
        self.current_activity_at: str | None = None
        self.last_poll_at: str | None = None
        self.next_poll_at: str | None = None
        self.active_task_id: int | None = None
        self.active_turn_tokens: dict[str, int] = TokenUsage().to_dict()
        self.quota_report: QuotaReport | None = None
        self.quota_error: str | None = None
        self.quota_wait_until: str | None = None
        self.repo_queues: dict[str, list[dict[str, Any]]] = {}
        self.agent_models: dict[str, list[dict[str, str]]] = {}

        self._wake_event = asyncio.Event()
        self._main_task: asyncio.Task[None] | None = None
        self._active_turn_task: asyncio.Task[Any] | None = None
        self._manual_task: asyncio.Task[None] | None = None
        self._cancel_requested = False
        self._stop_requested = False
        self._rr_index = 0
        self._last_quota_refresh = 0.0
        self._last_check_results: dict[int, tuple[str, CheckResult]] = {}
        self._repo_config_warned: dict[int, str] = {}

    # --- Provider & Repo Config Resolution ---

    def resolve_repo_runtime(
        self, repo: dict[str, Any], *, settings: dict[str, str] | None = None
    ) -> ResolvedRepoRuntime:
        base_settings = settings if settings is not None else self.db.get_settings()
        return resolve_repo_runtime(repo, base_settings)

    def _log_repo_config_warnings(
        self, repo: dict[str, Any], runtime: ResolvedRepoRuntime, *, task_id: int | None = None
    ) -> None:
        repo_id = int(repo.get("id") or 0)
        parts: list[str] = []
        if runtime.config_error:
            parts.append(
                f"Invalid .atc.toml for {repo['name']} (using local/global defaults): "
                f"{runtime.config_error}"
            )
        elif runtime.untrusted_check_commands:
            cmds = ", ".join(" ".join(c) for c in runtime.untrusted_check_commands)
            parts.append(
                f"Ignoring untrusted .atc.toml check command(s) for {repo['name']} "
                f"({cmds}); enable trust_repo_checks or allowlist locally."
            )
        sig = " | ".join(parts)
        if not sig:
            self._repo_config_warned.pop(repo_id, None)
            return
        if self._repo_config_warned.get(repo_id) == sig:
            return
        self._repo_config_warned[repo_id] = sig
        for msg in parts:
            self._record_log(msg, task_id=task_id, update_activity=False)

    async def _run_checks_for_repo(
        self, wt_path: Path, runtime: ResolvedRepoRuntime
    ) -> CheckResult | None:
        if (
            runtime.check_commands is None
            and runtime.check_timeout_sec == DEFAULT_CHECK_TIMEOUT_SEC
        ):
            return await run_repo_checks(wt_path)
        return await run_repo_checks(
            wt_path,
            timeout_seconds=runtime.check_timeout_sec,
            commands=runtime.check_commands,
        )

    def resolve_task_providers(self, repo: dict[str, Any]) -> list[TaskProvider]:
        settings = self.db.get_settings()
        eff_repo = self.resolve_repo_runtime(repo, settings=settings).repo
        names = eff_repo.get("task_providers") or [
            eff_repo.get("task_provider") or settings.get("default_task_provider") or "github"
        ]
        return [self.task_providers.get(str(n)) for n in names]

    def resolve_task_provider(self, repo: dict[str, Any]) -> TaskProvider:
        return self.resolve_task_providers(repo)[0]

    def resolve_task_provider_for_task(
        self, task: dict[str, Any], repo: dict[str, Any]
    ) -> TaskProvider:
        eff_repo = self.resolve_repo_runtime(repo).repo
        name = task.get("source_provider") or eff_repo.get("task_provider") or "github"
        return self.task_providers.get(str(name))

    def resolve_agent(self, repo: dict[str, Any], *, is_review: bool) -> AgentProvider:
        settings = self.db.get_settings()
        eff_repo = self.resolve_repo_runtime(repo, settings=settings).repo
        worker_name = eff_repo.get("agent_provider") or settings.get("default_agent") or "agy"
        if is_review:
            rev_name = (
                eff_repo.get("review_agent_provider")
                or settings.get("default_review_agent")
                or worker_name
            )
            return self.agents.get(rev_name)
        return self.agents.get(worker_name)

    def resolve_turn_model_and_effort(
        self, repo: dict[str, Any], *, is_review: bool
    ) -> tuple[str, str]:
        settings = self.db.get_settings()
        eff_repo = self.resolve_repo_runtime(repo, settings=settings).repo
        if is_review:
            model = (
                eff_repo.get("review_model")
                or settings.get("review_model")
                or eff_repo.get("worker_model")
                or settings.get("worker_model")
                or ""
            )
            effort = (
                eff_repo.get("review_effort")
                or settings.get("review_effort")
                or eff_repo.get("worker_effort")
                or settings.get("worker_effort")
                or ""
            )
            return model, effort
        model = eff_repo.get("worker_model") or settings.get("worker_model") or ""
        effort = eff_repo.get("worker_effort") or settings.get("worker_effort") or ""
        return model, effort

    def resolve_quota_group(self, repo: dict[str, Any], *, is_review: bool) -> str:
        settings = self.db.get_settings()
        eff_repo = self.resolve_repo_runtime(repo, settings=settings).repo
        explicit = str(eff_repo.get("quota_group") or "").strip()
        if explicit:
            return explicit
        model, _ = self.resolve_turn_model_and_effort(repo, is_review=is_review)
        lowered = model.lower()
        if lowered.startswith(("claude", "gpt")):
            return "Claude and GPT models"
        if lowered.startswith("gemini"):
            return "Gemini Models"
        return settings.get("quota_group") or "Gemini Models"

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
        """Cancel any active turn and stop the background coordinator loop."""
        self._stop_requested = True
        self._wake_event.set()
        if self._active_turn_task and not self._active_turn_task.done():
            self._active_turn_task.cancel()
        if self._manual_task and not self._manual_task.done():
            self._manual_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._manual_task
        if self._main_task and not self._main_task.done():
            self._main_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._main_task

    # --- Public Controls ---

    def _is_enabled(self) -> bool:
        return self.db.get_settings().get("runner_enabled") == "true"

    def _is_busy(self) -> bool:
        return (
            self.active_task_id is not None
            or (self._active_turn_task is not None and not self._active_turn_task.done())
            or (self._manual_task is not None and not self._manual_task.done())
        )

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
        self.bus.publish("state", {"snapshot": self.snapshot()}, record=False)

    async def set_runner_enabled(self, enabled: bool) -> dict[str, Any]:
        """Enable or pause the coordinator globally (draining gracefully if mid-turn)."""
        self.db.set_setting("runner_enabled", "true" if enabled else "false")
        if enabled:
            if self.engine_state in ("paused", "weekly_paused"):
                self.engine_state = "idle"
                self._set_activity("Coordinator enabled — preparing to poll...")
            self.quota_wait_until = None
            self._record_log("Coordinator enabled.", update_activity=False)
        else:
            if self._active_turn_task and not self._active_turn_task.done():
                self.engine_state = "draining"
                self._record_log("Coordinator pausing after current turn finishes (draining)...")
            else:
                self.engine_state = "paused"
                self.next_poll_at = None
                self._record_log("Coordinator paused.")
        self._wake_event.set()
        self._broadcast_state()
        return self.snapshot()

    async def cancel_active_task(self) -> bool:
        """Cancel the currently executing agent turn."""
        if not self._active_turn_task or self._active_turn_task.done():
            return False
        self._cancel_requested = True
        self._active_turn_task.cancel()
        self._record_log("Cancellation requested for active turn.", task_id=self.active_task_id)
        return True

    async def trigger_issue(
        self,
        repo_id: int,
        issue_number: int,
        *,
        provider_name: str | None = None,
    ) -> dict[str, Any]:
        """Queue a specific work item for immediate pickup."""
        repo = self.db.get_repo(repo_id)
        if not repo:
            raise ValueError(f"Repository {repo_id} not found")
        if self.db.has_active_task_for_issue(repo_id, issue_number):
            raise ValueError(f"Issue #{issue_number} in {repo['name']} already has an active task")

        if provider_name:
            provider = self.task_providers.get(provider_name)
        else:
            provider = self.resolve_task_provider(repo)
        eff_repo = self.resolve_repo_runtime(repo).repo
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
            max_rounds=int(eff_repo["max_rounds"]),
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
        if self.active_task_id == task_id:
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
            eff_repo = self.resolve_repo_runtime(repo).repo
            label_fields = _DONE_CLEANUP_LABEL_FIELDS.get(prev_status, ())
            labels_to_remove: list[str] = []
            for field in label_fields:
                clean_lbl = str(eff_repo.get(field) or "").strip()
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

        return updated

    async def _run_manual_task_wrapper(self, task: dict[str, Any]) -> None:
        try:
            await self._execute_task(task, manual=True)
        finally:
            self._manual_task = None

    def _launch_manual_task(self, task: dict[str, Any]) -> None:
        self.active_task_id = int(task["id"])
        self._cancel_requested = False
        self._manual_task = asyncio.create_task(
            self._run_manual_task_wrapper(task),
            name=f"atc-manual-task-{task['id']}",
        )

    async def _run_followup_chat(
        self,
        task: dict[str, Any],
        repo: dict[str, Any],
        workdir: Path,
        message: str,
        user_msg: dict[str, Any],
    ) -> None:
        task_id = int(task["id"])
        repo_path = Path(str(repo["path"]))
        agent = self.resolve_agent(repo, is_review=False)
        local_settings = self.db.get_settings()
        runtime = self.resolve_repo_runtime(repo, settings=local_settings)
        settings = runtime.settings
        model, effort = self.resolve_turn_model_and_effort(repo, is_review=False)
        timeout = settings.get("worker_timeout") or "30m"
        mode = self._resolve_turn_mode("followup", settings)
        skip_perms = local_settings.get("skip_permissions") == "true"
        resume_conv_id = str(task.get("worker_conv_id") or "")
        round_num = int(task.get("round") or 1)
        prev_engine_state = self.engine_state

        self.engine_state = "running"
        self.active_turn_tokens = TokenUsage().to_dict()
        turn_id = self.db.create_turn(
            task_id,
            kind="followup",
            round_num=round_num,
            agent_provider=agent.name,
            model=model,
            conversation_id=resume_conv_id,
        )
        self._record_log(
            f"Starting follow-up chat via {agent.name} for task #{task_id}...",
            task_id=task_id,
        )
        self._broadcast_state()
        self.bus.publish(
            "followup_started",
            {"task_id": task_id, "turn_id": turn_id, "user_message": user_msg},
        )

        step_usages: dict[int, TokenUsage] = {}
        step_first_seen: dict[int, float] = {}
        turn_mono_start = asyncio.get_running_loop().time()
        streamed_chunks: list[str] = []

        async def on_text_delta(step_index: int, delta: str) -> None:
            streamed_chunks.append(delta)
            self.bus.publish(
                "followup_delta",
                {
                    "task_id": task_id,
                    "turn_id": turn_id,
                    "step_index": step_index,
                    "text_delta": delta,
                },
            )

        step_tracker = TurnStepTracker()
        on_event = self._make_turn_event_handler(
            task_id=task_id,
            turn_id=turn_id,
            step_usages=step_usages,
            turn_mono_start=turn_mono_start,
            step_first_seen=step_first_seen,
            on_text_delta=on_text_delta,
            step_tracker=step_tracker,
        )

        prompt = build_followup_prompt(task, message, workdir=workdir)
        add_dirs = [repo_path] if (workdir != repo_path and is_git_repo(repo_path)) else []
        req = AgentTurnRequest(
            workdir=workdir,
            prompt=prompt,
            schema_path=None,
            timeout=timeout,
            mode=mode,
            model=model,
            effort=effort,
            resume_conv_id=resume_conv_id,
            skip_permissions=skip_perms,
            add_dirs=add_dirs,
        )

        try:
            self._active_turn_task = asyncio.create_task(
                agent.run_turn(req, on_event=on_event)
            )
            result = await self._active_turn_task
            if result.conversation_id:
                self.db.update_task(task_id, worker_conv_id=result.conversation_id)
            turn_status, reply, turn_error = diagnose_followup_outcome(
                result=result,
                streamed_text="".join(streamed_chunks),
                tracker=step_tracker,
                agent_name=agent.name,
                mode=mode,
                skip_permissions=skip_perms,
            )
            self.db.finish_turn(
                turn_id,
                status=turn_status,
                conversation_id=result.conversation_id,
                summary=reply[:400],
                input_tokens=result.usage.input_tokens,
                output_tokens=result.usage.output_tokens,
                thinking_tokens=result.usage.thinking_tokens,
                cache_read_tokens=result.usage.cache_read_tokens,
                total_tokens=result.usage.total_tokens,
                num_turns=result.num_turns,
                duration_seconds=result.duration_seconds,
                error_message=turn_error,
            )
            msg_role = "assistant" if turn_status == "success" else "system"
            saved_msg = self.db.add_task_message(
                task_id,
                role=msg_role,
                content=reply,
                turn_id=turn_id,
                mode="chat",
            )
            self.bus.publish(
                "followup_finished",
                {
                    "task_id": task_id,
                    "turn_id": turn_id,
                    "status": turn_status,
                    "message": saved_msg,
                    "error": turn_error,
                },
            )
            self._record_log(
                f"Follow-up chat finished for task #{task_id} ({turn_status}).",
                task_id=task_id,
                update_activity=False,
            )
        except asyncio.CancelledError:
            self.db.finish_turn(
                turn_id,
                status="cancelled",
                input_tokens=self.active_turn_tokens["input_tokens"],
                output_tokens=self.active_turn_tokens["output_tokens"],
                thinking_tokens=self.active_turn_tokens["thinking_tokens"],
                cache_read_tokens=self.active_turn_tokens["cache_read_tokens"],
                total_tokens=self.active_turn_tokens["total_tokens"],
                error_message="Cancelled",
            )
            if self._cancel_requested:
                cancel_msg = self.db.add_task_message(
                    task_id,
                    role="system",
                    content="Follow-up cancelled by user.",
                    turn_id=turn_id,
                    mode="chat",
                )
                self.bus.publish(
                    "followup_finished",
                    {
                        "task_id": task_id,
                        "turn_id": turn_id,
                        "status": "cancelled",
                        "message": cancel_msg,
                        "error": "Cancelled by user",
                    },
                )
                self._record_log(f"Follow-up chat cancelled for task #{task_id}.", task_id=task_id)
            else:
                raise
        except Exception as exc:
            err = str(exc)
            self.db.finish_turn(
                turn_id,
                status="error",
                input_tokens=self.active_turn_tokens["input_tokens"],
                output_tokens=self.active_turn_tokens["output_tokens"],
                thinking_tokens=self.active_turn_tokens["thinking_tokens"],
                cache_read_tokens=self.active_turn_tokens["cache_read_tokens"],
                total_tokens=self.active_turn_tokens["total_tokens"],
                error_message=err,
            )
            err_msg = self.db.add_task_message(
                task_id,
                role="system",
                content=f"Follow-up turn error: {err}",
                turn_id=turn_id,
                mode="chat",
            )
            self.bus.publish(
                "followup_finished",
                {
                    "task_id": task_id,
                    "turn_id": turn_id,
                    "status": "error",
                    "message": err_msg,
                    "error": err,
                },
            )
            self._record_log(
                f"Follow-up chat error for task #{task_id}: {err}",
                task_id=task_id,
                update_activity=False,
            )
        finally:
            self._active_turn_task = None
            self.active_task_id = None
            self.active_turn_tokens = TokenUsage().to_dict()
            self._manual_task = None
            self._restore_state_after_manual(prev_engine_state)
            self._broadcast_state()

    async def followup_task(
        self, task_id: int, message: str, *, reverify: bool = False
    ) -> dict[str, Any]:
        """Send an in-task follow-up chat message or queue a fix+review+CI re-verification."""
        task = self.db.get_task(task_id)
        if not task:
            raise LookupError(f"Task {task_id} not found")
        repo = self.db.get_repo(int(task["repo_id"]))
        if not repo:
            raise ValueError(f"Repository for task {task_id} not found")
        clean_msg = message.strip()
        if not clean_msg:
            raise ValueError("Follow-up message cannot be empty")
        if task["status"] in ACTIVE_TASK_STATUSES:
            raise CoordinatorConflictError(f"Task #{task_id} is currently {task['status']}")

        wt_str = str(task.get("worktree_dir") or "").strip()
        repo_path = Path(str(repo["path"]))
        if wt_str and Path(wt_str).is_dir():
            workdir = Path(wt_str)
        elif repo_path.is_dir():
            workdir = repo_path
        else:
            raise ValueError(
                f"Neither worktree nor repository directory exists for task #{task_id}"
            )

        if not reverify:
            if self._is_busy():
                raise CoordinatorConflictError(
                    "Another turn is currently executing; wait or cancel it first."
                )
            user_msg = self.db.add_task_message(
                task_id, role="user", content=clean_msg, mode="chat"
            )
            self.active_task_id = task_id
            self._cancel_requested = False
            self._manual_task = asyncio.create_task(
                self._run_followup_chat(task, repo, workdir, clean_msg, user_msg),
                name=f"atc-followup-{task_id}",
            )
            return {
                "task": self.db.get_task(task_id),
                "user_message": user_msg,
                "mode": "chat",
                "running": True,
                "snapshot": self.snapshot(),
            }

        if not self._is_enabled() and self._is_busy():
            raise CoordinatorConflictError(
                "Coordinator is paused and another turn is currently executing; "
                "wait for it to finish or cancel it first."
            )

        has_wt = bool(wt_str) and Path(wt_str).is_dir()
        pr_number = int(task["pr_number"] or 0)
        if pr_number > 0 and not has_wt:
            raise ValueError(
                f"Task #{task_id} has no local worktree directory to re-verify PR #{pr_number}"
            )

        user_msg = self.db.add_task_message(
            task_id, role="user", content=clean_msg, mode="verify"
        )
        next_phase = "fix" if has_wt else "implement"
        max_rounds = int(task["max_rounds"] or 3)
        cur_round = int(task["round"] or 1)
        next_round = 1 if cur_round >= max_rounds else cur_round
        next_max_rounds = max(max_rounds, next_round + 1) if next_phase == "fix" else max_rounds
        next_blocking = (
            [] if task["status"] == "approved" else list(task.get("blocking_issues") or [])
        )

        updated = self.db.update_task(
            task_id,
            status="queued",
            phase=next_phase,
            stage="implement" if next_phase == "fix" else "triage",
            round=next_round,
            max_rounds=next_max_rounds,
            error_message="",
            human_guidance=clean_msg,
            blocking_issues=next_blocking,
            finished_at=None,
        )
        assert updated is not None
        self._record_log(
            f"Queued follow-up & re-verify for task #{task_id} "
            f"({updated['repo_name']}#{updated['issue_number']}) "
            f"at phase={next_phase}, round={next_round}",
            task_id=task_id,
            update_activity=False,
        )
        if self._is_enabled():
            self._wake_event.set()
        else:
            self._launch_manual_task(updated)
        self._broadcast_state()
        return {
            "task": updated,
            "user_message": user_msg,
            "mode": "verify",
            "running": True,
            "snapshot": self.snapshot(),
        }

    async def check_task_ci(self, task_id: int, *, auto_fix: bool = False) -> dict[str, Any]:
        """Inspect live remote CI checks for a task's PR and optionally trigger self-heal."""
        task = self.db.get_task(task_id)
        if not task:
            raise LookupError(f"Task {task_id} not found")
        repo = self.db.get_repo(int(task["repo_id"]))
        if not repo:
            raise ValueError(f"Repository for task {task_id} not found")
        pr_number = int(task.get("pr_number") or 0)
        if pr_number <= 0:
            raise ValueError(f"Task #{task_id} has no pull request")

        provider = self.resolve_task_provider_for_task(task, repo)
        get_checks = getattr(provider, "get_review_checks", None)
        if not callable(get_checks):
            raise ValueError(f"Task provider '{provider.name}' does not support CI checks")

        repo_path = Path(str(repo["path"]))
        ci_res = await get_checks(
            repo_path,
            str(pr_number),
            expected_sha="",
            include_failure_logs=True,
        )
        ci_payload: dict[str, Any] = {
            "status": ci_res.status,
            "summary": ci_res.summary,
            "failed_logs": ci_res.failed_logs,
            "merge_conflict": ci_res.merge_conflict,
            "base_branch": ci_res.base_branch,
            "checks": [
                {
                    "name": c.name,
                    "status": c.status,
                    "workflow": c.workflow,
                    "url": c.url,
                    "conclusion": c.conclusion,
                    "log_excerpt": c.log_excerpt,
                }
                for c in ci_res.checks
            ],
        }

        if auto_fix and ci_res.status == "failed":
            task = self.db.get_task(task_id)
            if not task:
                raise LookupError(f"Task {task_id} not found")
            if task["status"] in ACTIVE_TASK_STATUSES:
                raise CoordinatorConflictError(f"Task #{task_id} is currently {task['status']}")
            if not self._is_enabled() and self._is_busy():
                raise CoordinatorConflictError(
                    "Coordinator is paused and another turn is currently executing; "
                    "wait for it to finish or cancel it first."
                )
            wt_str = str(task.get("worktree_dir") or "").strip()
            if not wt_str or not Path(wt_str).is_dir():
                raise ValueError(
                    f"Task #{task_id} has no local worktree directory for CI self-heal"
                )

            auto_git = (
                self.db.get_settings().get("auto_worktree", "true") == "true"
                and is_git_repo(repo_path)
            )
            ci_summary = _format_ci_failure_summary(pr_number, ci_res)
            ci_blocking = _format_ci_blocking_issues(
                ci_res, pr_number=pr_number, auto_git=auto_git
            )
            sys_msg = (
                f"CI check detected merge conflicts on PR #{pr_number}: {ci_res.summary}. "
                "Triggering conflict-resolution fix."
                if ci_res.merge_conflict
                else f"CI check detected failures on PR #{pr_number}: {ci_res.summary}. "
                "Triggering self-heal fix."
            )
            self.db.add_task_message(
                task_id,
                role="system",
                mode="ci_check",
                content=sys_msg,
            )
            max_rounds = int(task["max_rounds"] or 3)
            cur_round = int(task["round"] or 1)
            next_round = 1 if cur_round >= max_rounds else cur_round
            next_max_rounds = max(max_rounds, next_round + 1)
            updated = self.db.update_task(
                task_id,
                status="queued",
                phase="fix",
                stage="implement",
                round=next_round,
                max_rounds=next_max_rounds,
                last_verdict="REQUEST_CHANGES",
                last_summary=ci_summary,
                blocking_issues=ci_blocking,
                error_message="",
                human_guidance="",
                finished_at=None,
            )
            assert updated is not None
            self._record_log(
                f"Triggered CI self-heal for task #{task_id} PR #{pr_number}: {ci_res.summary}",
                task_id=task_id,
                update_activity=False,
            )
            if self._is_enabled():
                self._wake_event.set()
            else:
                self._launch_manual_task(updated)
            self._broadcast_state()
            return {
                "ci": ci_payload,
                "triggered_fix": True,
                "task": updated,
                "snapshot": self.snapshot(),
            }

        return {
            "ci": ci_payload,
            "triggered_fix": False,
            "task": task,
            "snapshot": self.snapshot(),
        }

    async def refresh_models(self) -> None:
        """Discover available models for each installed agent provider."""
        for info in self.agents.list_providers():
            name = info["name"]
            agent = self.agents.get(name)
            if not agent.is_available():
                self.agent_models.setdefault(name, [])
                continue
            try:
                self.agent_models[name] = await agent.list_models()
            except Exception as exc:
                self._record_log(f"Model discovery failed for {name}: {exc}", update_activity=False)

    async def refresh_quota(
        self,
        agent_name: str | None = None,
        quota_group: str | None = None,
    ) -> tuple[QuotaReport | None, bool]:
        """Refresh quota from the specified or default agent.

        Returns `(report, supports_quota)`. When `supports_quota` is False, callers
        should skip quota gating rather than treating `report is None` as an error.
        """
        settings = self.db.get_settings()
        target_agent_name = agent_name or settings.get("default_agent") or "agy"
        group_name = quota_group or settings.get("quota_group") or "Gemini Models"
        try:
            agent = self.agents.get(target_agent_name)
            report = await agent.fetch_quota(group_name)
            if report is None:
                self.quota_error = None
                return None, False
            self.quota_report = report
            self.quota_error = None
            self._last_quota_refresh = asyncio.get_running_loop().time()
            return report, True
        except Exception as exc:
            self.quota_error = str(exc)
            return None, True

    async def poll_repo(self, repo: dict[str, Any]) -> list[dict[str, Any]]:
        """Poll open review counts and queued items across all configured task providers."""
        repo_path = Path(repo["path"])
        runtime = self.resolve_repo_runtime(repo)
        self._log_repo_config_warnings(repo, runtime)
        eff_repo = runtime.repo
        open_prs = 0
        serialized: list[dict[str, Any]] = []
        for provider in self.resolve_task_providers(repo):
            open_prs += await provider.count_open_reviews(repo_path)
            items = await provider.list_queued_items(repo_path, eff_repo["queue_label"], limit=20)
            for item in items:
                serialized.append(
                    {
                        "number": int(item.id),
                        "id": item.id,
                        "title": item.title,
                        "url": item.url,
                        "provider": provider.name,
                    }
                )
        self.db.update_repo_poll_stats(repo["id"], open_prs, len(serialized))
        self.repo_queues[str(repo["id"])] = serialized
        self.last_poll_at = _utc_iso()
        return serialized

    def _idle_activity_message(self) -> str:
        enabled_repos = [r for r in self.db.list_repos() if r["enabled"]]
        return (
            "Idle — waiting for next poll."
            if enabled_repos
            else "Idle — no enabled repositories."
        )

    async def refresh_now(self) -> dict[str, Any]:
        """Refresh models, quota, and poll all enabled repositories immediately."""
        was_idle = self.active_task_id is None
        prev_activity = self.current_activity
        prev_activity_at = self.current_activity_at
        if was_idle:
            self._set_activity("Refreshing quota and repositories...")
            self._broadcast_state()
        await self.refresh_models()
        await self.refresh_quota()
        for repo in self.db.list_repos():
            if not repo["enabled"]:
                continue
            try:
                await self.poll_repo(repo)
            except Exception as exc:
                self._record_log(
                    f"Poll failed for {repo['name']}: {exc}",
                    update_activity=False,
                )
        self.last_poll_at = _utc_iso()
        if was_idle and self.active_task_id is None:
            if not self._is_enabled() and self.engine_state != "weekly_paused":
                self._set_activity("Coordinator paused.")
            elif self.engine_state == "idle":
                self._set_activity(self._idle_activity_message())
            else:
                self.current_activity = prev_activity
                self.current_activity_at = prev_activity_at
        self._wake_event.set()
        self._broadcast_state()
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        """Return full dashboard state payload for `/api/state` and SSE."""
        settings = self.db.get_settings()
        repos = [
            {**r, **summarize_repo_runtime(self.resolve_repo_runtime(r, settings=settings))}
            for r in self.db.list_repos()
        ]
        last_poll_at = self.last_poll_at or max(
            (str(r["last_polled_at"]) for r in repos if r.get("last_polled_at")),
            default=None,
        )
        active_task = self.db.get_task(self.active_task_id) if self.active_task_id else None
        agents_meta = [
            {**a, "models": self.agent_models.get(a["name"], [])}
            for a in self.agents.list_providers()
        ]
        return {
            "engine_state": self.engine_state,
            "runner_enabled": settings.get("runner_enabled") == "true",
            "current_activity": self.current_activity,
            "current_activity_at": self.current_activity_at,
            "last_poll_at": last_poll_at,
            "next_poll_at": self.next_poll_at,
            "active_task_id": self.active_task_id,
            "active_task": active_task,
            "active_turn_tokens": dict(self.active_turn_tokens),
            "quota": self.quota_report.to_dict() if self.quota_report else None,
            "quota_error": self.quota_error,
            "quota_wait_until": self.quota_wait_until,
            "settings": settings,
            "repos": repos,
            "repo_queues": self.repo_queues,
            "tasks": self.db.list_tasks(limit=100),
            "kpis": self.db.get_kpi_stats(),
            "events": self.bus.history(),
            "available_agents": agents_meta,
            "available_task_providers": self.task_providers.list_providers(),
        }

    # --- Background Coordinator Loop ---

    async def _sleep_wakeable(self, seconds: float) -> None:
        self._wake_event.clear()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._wake_event.wait(), timeout=max(0.5, seconds))

    async def _run_loop(self) -> None:
        while not self._stop_requested:
            try:
                now = asyncio.get_running_loop().time()
                if now - self._last_quota_refresh >= 60.0 or self.quota_report is None:
                    await self.refresh_quota()
                    self._broadcast_state()

                if self._is_busy():
                    await self._sleep_wakeable(1.0)
                    continue

                if not self._is_enabled():
                    self.next_poll_at = None
                    if self.engine_state != "weekly_paused":
                        self.engine_state = "paused"
                        self._set_activity("Coordinator paused.")
                    self.quota_wait_until = None
                    self._broadcast_state()
                    await self._sleep_wakeable(60.0)
                    continue

                if not await self._ensure_quota_ready():
                    continue

                self.next_poll_at = None
                self._set_activity("Checking repositories for queued work...")
                self._broadcast_state()

                task = await self._select_next_task()
                if self._is_busy():
                    await self._sleep_wakeable(1.0)
                    continue
                if task is None:
                    self.engine_state = "idle"
                    poll_sec = max(15, int(self.db.get_settings().get("poll_interval_sec") or 300))
                    self.next_poll_at = (
                        datetime.now(UTC) + timedelta(seconds=poll_sec)
                    ).strftime("%Y-%m-%dT%H:%M:%SZ")
                    self._set_activity(self._idle_activity_message())
                    self._broadcast_state()
                    await self._sleep_wakeable(float(poll_sec))
                    self.next_poll_at = None
                    continue

                self.next_poll_at = None
                await self._execute_task(task)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self.next_poll_at = (datetime.now(UTC) + timedelta(seconds=15)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )
                self._record_log(f"Coordinator loop error: {exc}")
                self._broadcast_state()
                await self._sleep_wakeable(15.0)
                self.next_poll_at = None

    async def _ensure_quota_ready(
        self, agent_name: str | None = None, quota_group: str | None = None
    ) -> bool:
        """Gate execution against weekly and 5h quota floors when the agent supports quotas."""
        settings = self.db.get_settings()
        min_weekly = int(settings.get("min_weekly_pct") or 15)
        min_5h = int(settings.get("min_5h_pct") or 20)

        report, supports_quota = await self.refresh_quota(agent_name, quota_group)
        if not supports_quota:
            return True

        if report is None:
            self.next_poll_at = None
            self._record_log(f"Quota check failed ({self.quota_error}); backing off 60s.")
            self.engine_state = "waiting_quota"
            self._broadcast_state()
            await self._sleep_wakeable(60.0)
            return False

        if report.weekly_pct < min_weekly:
            self.next_poll_at = None
            self.db.set_setting("runner_enabled", "false")
            self.engine_state = "weekly_paused"
            self.quota_wait_until = report.weekly_reset
            msg = (
                f"Weekly quota at {report.weekly_pct}% (< {min_weekly}% floor). "
                f"Coordinator paused cleanly (resets {report.weekly_reset or 'unknown'})."
            )
            self._record_log(msg)
            _send_desktop_notification("atc paused", msg)
            self._broadcast_state()
            return False

        if report.five_h_pct < min_5h:
            self.next_poll_at = None
            wait_secs = max(60, seconds_until_reset(report.five_h_reset) + 75)
            wake_at = (datetime.now(UTC) + timedelta(seconds=wait_secs)).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            self.engine_state = "waiting_quota"
            self.quota_wait_until = wake_at
            self._record_log(
                f"5h quota at {report.five_h_pct}% (< {min_5h}% floor); "
                f"waiting {wait_secs}s until {wake_at}."
            )
            _send_desktop_notification(
                "atc waiting for 5h quota",
                f"5h quota at {report.five_h_pct}%. Sleeping {wait_secs // 60}m.",
            )
            self._broadcast_state()
            await self._sleep_wakeable(float(wait_secs))
            self.quota_wait_until = None
            return False

        self.quota_wait_until = None
        return True

    async def _select_next_task(self) -> dict[str, Any] | None:
        """Select resumable task, manually queued task, or round-robin provider work item."""
        resumable = self.db.find_resumable_task()
        if resumable:
            return resumable

        queued = self.db.find_queued_task()
        if queued:
            return queued

        repos = [r for r in self.db.list_repos() if r["enabled"]]
        if not repos:
            self.last_poll_at = _utc_iso()
            return None

        count = len(repos)
        start_idx = self._rr_index % count
        for offset in range(count):
            idx = (start_idx + offset) % count
            repo = repos[idx]
            self._set_activity(f"Polling {repo['name']}...")
            self._broadcast_state()
            try:
                issues = await self.poll_repo(repo)
            except (TaskProviderError, KeyError) as exc:
                self._record_log(f"Provider poll failed for {repo['name']}: {exc}")
                continue

            fresh_repo = self.db.get_repo(repo["id"]) or repo
            eff_repo = self.resolve_repo_runtime(fresh_repo).repo
            max_prs = int(eff_repo["max_open_prs"])
            if max_prs > 0 and int(fresh_repo["open_prs_count"]) >= max_prs:
                self._record_log(
                    f"Skipping {repo['name']}: open PRs "
                    f"({fresh_repo['open_prs_count']}/{max_prs}) reached cap."
                )
                continue

            for issue in issues:
                issue_num = int(issue["number"])
                if self.db.has_active_task_for_issue(repo["id"], issue_num):
                    continue
                self._rr_index = (idx + 1) % count
                task = self.db.create_task(
                    repo["id"],
                    issue_num,
                    source_provider=str(issue.get("provider") or eff_repo["task_provider"]),
                    issue_title=issue.get("title", ""),
                    issue_url=issue.get("url", ""),
                    status="queued",
                    phase="implement",
                    stage="triage",
                    round_num=1,
                    max_rounds=int(eff_repo["max_rounds"]),
                )
                self._record_log(
                    f"Picked up {repo['name']}#{issue_num} ({task['source_provider']}): "
                    f"{task['issue_title']}",
                    task_id=task["id"],
                )
                return task

        self._rr_index = (start_idx + 1) % count
        self.last_poll_at = _utc_iso()
        return None

    # --- Task Execution State Machine ---

    async def _execute_task(self, task: dict[str, Any], *, manual: bool = False) -> None:
        task_id = int(task["id"])
        repo = self.db.get_repo(int(task["repo_id"]))
        if not repo:
            self.db.update_task(task_id, status="failed", error_message="Repository deleted")
            return

        prev_engine_state = self.engine_state
        self.active_task_id = task_id
        self._cancel_requested = False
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
                    self.engine_state = "paused"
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
                        self.engine_state = "paused"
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
            if self._cancel_requested:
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
            self.active_task_id = None
            self.active_turn_tokens = TokenUsage().to_dict()
            if manual:
                self._restore_state_after_manual(prev_engine_state)
            self._broadcast_state()

    async def _run_implement_phase(
        self, task: dict[str, Any], repo: dict[str, Any], *, manual: bool = False
    ) -> bool:
        task_id = int(task["id"])
        issue_num = int(task["issue_number"])
        repo_path = Path(repo["path"])
        provider = self.resolve_task_provider_for_task(task, repo)
        agent = self.resolve_agent(repo, is_review=False)
        qgroup = self.resolve_quota_group(repo, is_review=False)

        if self._stop_requested:
            return False
        if not manual:
            if not self._is_enabled():
                return False
            if not await self._ensure_quota_ready(agent.name, qgroup):
                self.db.update_task(task_id, status="waiting_quota")
                return False

        self.engine_state = "running"
        self.db.update_task(task_id, status="implementing", phase="implement", stage="triage")
        self._broadcast_state()

        runtime = self.resolve_repo_runtime(repo)
        self._log_repo_config_warnings(repo, runtime, task_id=task_id)
        eff_repo = runtime.repo
        with contextlib.suppress(TaskProviderError):
            await provider.transition_item(
                repo_path, str(issue_num), eff_repo["queue_label"], eff_repo["in_progress_label"]
            )

        settings = runtime.settings
        worker_cmd = settings.get("worker_command", "")
        auto_worktree = settings.get("auto_worktree", "true") == "true"
        repo_is_git = is_git_repo(repo_path)

        work_item: WorkItem | None = None
        with contextlib.suppress(TaskProviderError):
            work_item = await provider.get_item(repo_path, str(issue_num))

        issue_title = (
            work_item.title
            if work_item and work_item.title
            else str(task.get("issue_title") or f"Issue {issue_num}")
        )
        issue_labels = work_item.labels if work_item else []

        wt_setup: WorktreeSetup | None = None
        turn_workdir = repo_path
        turn_add_dirs: list[Path] = []
        default_branch = "main"

        human_guidance = str(task.get("human_guidance") or "")
        if auto_worktree and repo_is_git:
            branch_name = str(task.get("branch") or "") or derive_branch_name(
                issue_num, issue_title, issue_labels
            )
            try:
                wt_setup = await provision_worktree(repo_path, branch_name)
            except (RuntimeError, OSError) as exc:
                await self._escalate_needs_human(
                    task,
                    repo,
                    issue_num,
                    int(task.get("pr_number") or 0),
                    f"Failed to provision worktree: {exc}",
                    status="failed",
                )
                return False
            self.db.update_task(
                task_id,
                worktree_dir=str(wt_setup.worktree_dir),
                branch=wt_setup.branch,
            )
            self._record_log(
                f"Provisioned worktree {wt_setup.worktree_dir.name} on branch {wt_setup.branch}",
                task_id=task_id,
            )
            turn_workdir = wt_setup.worktree_dir
            turn_add_dirs = [repo_path]
            default_branch = wt_setup.default_branch
            prompt = build_worker_prompt(
                issue_num,
                command=worker_cmd,
                work_item=work_item,
                worktree_dir=wt_setup.worktree_dir,
                branch=wt_setup.branch,
                default_branch=default_branch,
                auto_git=True,
                human_guidance=human_guidance,
            )
        else:
            prompt = build_worker_prompt(
                issue_num,
                command=worker_cmd,
                work_item=work_item,
                human_guidance=human_guidance,
            )

        result = await self._run_turn_with_retries(
            task_id=task_id,
            repo=repo,
            agent=agent,
            kind="implement",
            round_num=1,
            workdir=turn_workdir,
            prompt=prompt,
            schema_path=self.worker_schema_path,
            is_review=False,
            resume_conv_id=task.get("worker_conv_id") or "",
            add_dirs=turn_add_dirs,
        )
        if result is None:
            return False

        if result.status != "SUCCESS" or not result.structured_output:
            err_detail = result.error or "missing structured output"
            await self._escalate_needs_human(
                task,
                repo,
                issue_num,
                int(task.get("pr_number") or 0),
                f"Worker failed during implementation: {err_detail}",
                status="failed",
            )
            return False

        out = result.structured_output
        w_status = str(out.get("status") or "")
        pr_number = int(out.get("pr_number") or 0)
        pr_url = str(out.get("pr_url") or "")
        branch = str(out.get("branch") or (wt_setup.branch if wt_setup else ""))
        raw_wt = str(out.get("worktree_dir") or (str(wt_setup.worktree_dir) if wt_setup else ""))
        summary = str(out.get("summary") or "")

        wt_path = Path(raw_wt)
        if raw_wt and not wt_path.is_absolute():
            wt_path = (repo_path / wt_path).resolve()

        if w_status != "done" or not raw_wt or not wt_path.is_dir():
            await self._escalate_needs_human(
                task,
                repo,
                issue_num,
                pr_number,
                f"Worker could not complete #{issue_num} (status={w_status}, pr={pr_number}, "
                f"worktree='{raw_wt}'). Summary: {summary}",
                status="needs_human",
                extra_fields={
                    "worker_conv_id": result.conversation_id,
                    "pr_number": pr_number,
                    "pr_url": pr_url,
                    "branch": branch,
                    "worktree_dir": str(wt_path) if raw_wt else "",
                    "last_summary": summary,
                },
            )
            return False

        if wt_setup is not None and pr_number <= 0:
            prefix = branch.split("/", 1)[0] if "/" in branch else "feat"
            commit_msg = format_commit_message(
                str(out.get("commit_message") or out.get("pr_title") or ""),
                fallback_prefix=prefix,
                fallback_title=issue_title,
            )
            self.db.update_task(task_id, stage="test")
            self._broadcast_state()
            cp_res = await commit_and_push_worktree(
                wt_path,
                branch=branch,
                default_branch=default_branch,
                commit_message=commit_msg,
                push=True,
            )
            if cp_res.error:
                round_num = int(task.get("round") or 1)
                max_rounds = int(task.get("max_rounds") or 1)
                if is_recoverable_commit_push_error(cp_res) and round_num < max_rounds:
                    stage = cp_res.error_stage.replace("_", " ")
                    fix_summary = (
                        f"Auto-commit/push failed during `{stage}`; "
                        "handing back to worker to resolve."
                    )
                    blocking = [f"Automated `{stage}` failed:\n{cp_res.error}"]
                    self.db.update_task(
                        task_id,
                        status="fixing",
                        phase="fix",
                        stage="implement",
                        round=round_num,
                        worker_conv_id=result.conversation_id,
                        branch=branch,
                        worktree_dir=str(wt_path),
                        last_verdict="REQUEST_CHANGES",
                        last_summary=fix_summary,
                        blocking_issues=blocking,
                        human_guidance="",
                    )
                    self._record_log(
                        f"Commit/push failed ({stage}, round {round_num}/{max_rounds}); "
                        "handing to worker agent to resolve.",
                        task_id=task_id,
                    )
                    return True

                await self._escalate_needs_human(
                    task,
                    repo,
                    issue_num,
                    0,
                    f"Auto-commit/push failed: {cp_res.error}",
                    status="needs_human",
                    extra_fields={
                        "worker_conv_id": result.conversation_id,
                        "branch": branch,
                        "worktree_dir": str(wt_path),
                        "last_summary": summary,
                        "blocking_issues": [f"Automated commit/push failed:\n{cp_res.error}"],
                        "human_guidance": "",
                    },
                )
                return False

            if not cp_res.has_changes_ahead:
                await self._escalate_needs_human(
                    task,
                    repo,
                    issue_num,
                    0,
                    f"Auto-commit/push failed: No commits ahead of {default_branch} "
                    f"for #{issue_num}.",
                    status="needs_human",
                    extra_fields={
                        "worker_conv_id": result.conversation_id,
                        "branch": branch,
                        "worktree_dir": str(wt_path),
                        "last_summary": summary,
                        "human_guidance": "",
                    },
                )
                return False

            finalized = await self._finalize_draft_pr(
                task=task,
                repo=repo,
                provider=provider,
                repo_path=repo_path,
                wt_path=wt_path,
                issue_num=issue_num,
                issue_title=issue_title,
                branch=branch,
                default_branch=default_branch,
                commit_sha=cp_res.commit_sha,
                out=out,
                summary=summary,
                conv_id=result.conversation_id,
                w_status=w_status,
            )
            if finalized is None:
                return False
            pr_number, pr_url = finalized

        if pr_number <= 0:
            await self._escalate_needs_human(
                task,
                repo,
                issue_num,
                pr_number,
                f"Worker could not complete #{issue_num} (status={w_status}, pr={pr_number}, "
                f"worktree='{raw_wt}'). Summary: {summary}",
                status="needs_human",
                extra_fields={
                    "worker_conv_id": result.conversation_id,
                    "pr_number": pr_number,
                    "pr_url": pr_url,
                    "branch": branch,
                    "worktree_dir": str(wt_path),
                    "last_summary": summary,
                    "human_guidance": "",
                },
            )
            return False

        self.db.update_task(
            task_id,
            status="reviewing",
            phase="review",
            stage="review",
            round=1,
            worker_conv_id=result.conversation_id,
            pr_number=pr_number,
            pr_url=pr_url,
            branch=branch,
            worktree_dir=str(wt_path),
            last_summary=summary,
            last_review_summary="",
            last_review_blocking=[],
            last_reviewed_sha="",
            human_guidance="",
        )
        self._record_log(
            f"Implementation ready: PR #{pr_number} ({pr_url})", task_id=task_id
        )
        return True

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
        """Run repo verification checks and create a draft PR via the task provider."""
        task_id = int(task["id"])
        self.db.update_task(task_id, stage="test")
        self._broadcast_state()
        runtime = self.resolve_repo_runtime(repo)
        self._log_repo_config_warnings(repo, runtime, task_id=task_id)
        check_res = await self._run_checks_for_repo(wt_path, runtime)
        if check_res is not None and commit_sha:
            self._last_check_results[task_id] = (commit_sha, check_res)

        create_draft = getattr(provider, "create_draft_review", None)
        if not callable(create_draft):
            await self._escalate_needs_human(
                task,
                repo,
                issue_num,
                0,
                f"Worker could not complete #{issue_num} (status={w_status}, pr=0, "
                f"worktree='{wt_path}'). Summary: {summary}",
                status="needs_human",
                extra_fields={
                    "worker_conv_id": conv_id,
                    "pr_number": 0,
                    "pr_url": "",
                    "branch": branch,
                    "worktree_dir": str(wt_path),
                    "last_summary": summary,
                    "human_guidance": "",
                },
            )
            return None

        prefix = branch.split("/", 1)[0] if "/" in branch else "feat"
        pr_title = format_pr_title(
            str(out.get("pr_title") or out.get("commit_message") or ""),
            fallback_prefix=prefix,
            fallback_title=issue_title,
        )
        pr_changes = [str(x) for x in (out.get("pr_changes") or []) if isinstance(x, str)]
        verification_notes = [
            str(x) for x in (out.get("verification_notes") or []) if isinstance(x, str)
        ]
        pr_body = format_pr_body(
            wt_path,
            issue_id=issue_num,
            summary=summary,
            changes=pr_changes,
            verification_notes=verification_notes,
            check_result=check_res,
        )
        try:
            pr_number, pr_url = await create_draft(
                repo_path,
                branch=branch,
                base_branch=default_branch,
                title=pr_title,
                body=pr_body,
            )
        except TaskProviderError as exc:
            await self._escalate_needs_human(
                task,
                repo,
                issue_num,
                0,
                f"Draft PR creation failed: {exc}",
                status="needs_human",
                extra_fields={
                    "worker_conv_id": conv_id,
                    "branch": branch,
                    "worktree_dir": str(wt_path),
                    "last_summary": summary,
                    "human_guidance": "",
                },
            )
            return None

        if int(pr_number or 0) <= 0:
            await self._escalate_needs_human(
                task,
                repo,
                issue_num,
                0,
                f"Draft PR creation returned invalid PR number ({pr_number}) for #{issue_num}.",
                status="needs_human",
                extra_fields={
                    "worker_conv_id": conv_id,
                    "branch": branch,
                    "worktree_dir": str(wt_path),
                    "last_summary": summary,
                    "human_guidance": "",
                },
            )
            return None

        return int(pr_number), str(pr_url or "")

    async def _run_review_phase(self, task: dict[str, Any], repo: dict[str, Any]) -> bool:
        """Run fresh code review. Return True if task reached a terminal state."""
        task_id = int(task["id"])
        issue_num = int(task["issue_number"])
        pr_number = int(task["pr_number"])
        round_num = int(task["round"])
        max_rounds = int(task["max_rounds"])
        repo_path = Path(repo["path"])
        worktree_path = Path(task["worktree_dir"])
        provider = self.resolve_task_provider_for_task(task, repo)
        agent = self.resolve_agent(repo, is_review=True)

        self.engine_state = "running"
        self.db.update_task(task_id, status="reviewing", phase="review")
        self._broadcast_state()

        runtime = self.resolve_repo_runtime(repo)
        self._log_repo_config_warnings(repo, runtime, task_id=task_id)
        eff_repo = runtime.repo
        settings = runtime.settings
        review_cmd = settings.get("review_command", "")
        repo_is_git = is_git_repo(repo_path)
        auto_git = settings.get("auto_worktree", "true") == "true" and repo_is_git

        if worktree_path.is_dir() and repo_is_git and await is_merge_in_progress(worktree_path):
            base_branch = await detect_default_branch(repo_path)
            conflict_summary = (
                f"PR #{pr_number} has merge conflicts with `{base_branch}` "
                "(unresolved merge in worktree)."
            )
            conflict_blocking = [
                _merge_conflict_blocking_issue(pr_number, base_branch, auto_git=auto_git)
            ]
            self._record_log(conflict_summary, task_id=task_id)
            if round_num >= max_rounds:
                await self._escalate_needs_human(
                    task,
                    repo,
                    issue_num,
                    pr_number,
                    f"{conflict_summary}\n\n- {conflict_blocking[0]}",
                    status="needs_human",
                    extra_fields={
                        "last_verdict": "REQUEST_CHANGES",
                        "last_summary": conflict_summary,
                        "blocking_issues": conflict_blocking,
                    },
                )
                return True
            self.db.update_task(
                task_id,
                status="fixing",
                phase="fix",
                stage="implement",
                last_verdict="REQUEST_CHANGES",
                last_summary=conflict_summary,
                blocking_issues=conflict_blocking,
            )
            return False

        check_res: CheckResult | None = None
        head_sha = ""
        if worktree_path.is_dir():
            head_sha = await get_head_sha(worktree_path)
            cached = self._last_check_results.get(task_id)
            if head_sha and cached is not None and cached[0] == head_sha:
                check_res = cached[1]
            else:
                self.db.update_task(task_id, stage="test")
                self._broadcast_state()
                check_res = await self._run_checks_for_repo(worktree_path, runtime)
                if check_res is not None and head_sha:
                    self._last_check_results[task_id] = (head_sha, check_res)
        if check_res is not None and not check_res.passed:
            summary = f"Pre-review automated checks failed ({check_res.failed_command})."
            blocking = [f"Automated check `{check_res.failed_command}` failed:\n{check_res.output}"]
            self._record_log(
                f"Pre-review checks failed for PR #{pr_number}: {check_res.failed_command}",
                task_id=task_id,
            )
            if round_num >= max_rounds:
                comment = (
                    f"Automated checks failed on PR #{pr_number} after {max_rounds} rounds.\n\n"
                    f"**Summary**: {summary}\n\n"
                    f"**Blocking Issues**:\n- {blocking[0]}"
                )
                await self._escalate_needs_human(
                    task,
                    repo,
                    issue_num,
                    pr_number,
                    comment,
                    status="needs_human",
                    extra_fields={
                        "last_verdict": "REQUEST_CHANGES",
                        "last_summary": summary,
                        "blocking_issues": blocking,
                    },
                )
                return True
            self.db.update_task(
                task_id,
                status="fixing",
                phase="fix",
                stage="implement",
                last_verdict="REQUEST_CHANGES",
                last_summary=summary,
                blocking_issues=blocking,
            )
            return False

        self.db.update_task(task_id, stage="review")
        self._broadcast_state()

        pr_context: dict[str, Any] | None = None
        get_ctx = getattr(provider, "get_review_context", None)
        if callable(get_ctx):
            with contextlib.suppress(TaskProviderError):
                pr_context = await get_ctx(repo_path, str(pr_number))

        if pr_context and (
            pr_context.get("mergeable") == "CONFLICTING"
            or pr_context.get("merge_state_status") == "DIRTY"
        ):
            base_branch = str(pr_context.get("base_branch") or "main").strip() or "main"
            conflict_summary = (
                f"PR #{pr_number} has merge conflicts with `{base_branch}` "
                "(CI checks cannot run until resolved)."
            )
            conflict_blocking = [
                _merge_conflict_blocking_issue(pr_number, base_branch, auto_git=auto_git)
            ]
            self._record_log(conflict_summary, task_id=task_id)
            if round_num >= max_rounds:
                await self._escalate_needs_human(
                    task,
                    repo,
                    issue_num,
                    pr_number,
                    f"{conflict_summary}\n\n- {conflict_blocking[0]}",
                    status="needs_human",
                    extra_fields={
                        "last_verdict": "REQUEST_CHANGES",
                        "last_summary": conflict_summary,
                        "blocking_issues": conflict_blocking,
                    },
                )
                return True
            self.db.update_task(
                task_id,
                status="fixing",
                phase="fix",
                stage="implement",
                last_verdict="REQUEST_CHANGES",
                last_summary=conflict_summary,
                blocking_issues=conflict_blocking,
            )
            return False

        update_review = getattr(provider, "update_review", None)
        if check_res is not None and pr_context and callable(update_review):
            existing_body = str(pr_context.get("body") or "")
            updated_body = update_pr_body_verification(existing_body, check_res)
            if updated_body != existing_body:
                with contextlib.suppress(TaskProviderError):
                    await update_review(repo_path, str(pr_number), body=updated_body)
                    pr_context["body"] = updated_body

        issue_context: WorkItem | None = None
        if pr_context or (settings.get("auto_worktree", "true") == "true" and repo_is_git):
            with contextlib.suppress(TaskProviderError):
                issue_context = await provider.get_item(repo_path, str(issue_num))

        previous_review: dict[str, Any] | None = None
        prev_rev_summary = str(task.get("last_review_summary") or "").strip()
        prev_rev_blocking = list(task.get("last_review_blocking") or [])
        if round_num > 1 and (prev_rev_summary or prev_rev_blocking):
            prev_sha = str(task.get("last_reviewed_sha") or "").strip()
            delta_diff = (
                await get_git_diff_between(worktree_path, prev_sha, head_sha or "HEAD")
                if (prev_sha and worktree_path.is_dir() and repo_is_git)
                else ""
            )
            previous_review = {
                "round": round_num - 1,
                "summary": prev_rev_summary,
                "blocking_issues": prev_rev_blocking,
                "fix_summary": str(task.get("last_summary") or "").strip(),
                "reviewed_sha": prev_sha,
                "delta_diff": delta_diff,
            }

        prompt = build_review_prompt(
            pr_number,
            eff_repo["queue_label"],
            command=review_cmd,
            pr_context=pr_context,
            check_result=check_res,
            issue_context=issue_context,
            previous_review=previous_review,
        )
        result = await self._run_turn_with_retries(
            task_id=task_id,
            repo=repo,
            agent=agent,
            kind="review",
            round_num=round_num,
            workdir=worktree_path,
            prompt=prompt,
            schema_path=self.review_schema_path,
            is_review=True,
            resume_conv_id="",
            add_dirs=[repo_path] if repo_is_git else [],
        )
        if result is None:
            return True

        if result.status != "SUCCESS" or not result.structured_output:
            await self._escalate_needs_human(
                task,
                repo,
                issue_num,
                pr_number,
                f"Review round {round_num} failed: {result.error or 'missing structured output'}",
                status="failed",
            )
            return True

        out = result.structured_output
        verdict = str(out.get("verdict") or "")
        blocking = [str(x) for x in (out.get("blocking_issues") or [])]
        summary = str(out.get("summary") or "")

        non_blocking = out.get("non_blocking_issues") or []
        create_followup = getattr(provider, "create_followup_item", None)
        if non_blocking and callable(create_followup):
            excluded = {
                str(eff_repo.get(k) or "").strip()
                for k in (
                    "queue_label",
                    "in_progress_label",
                    "pr_open_label",
                    "needs_human_label",
                )
                if str(eff_repo.get(k) or "").strip()
            }
            created_urls: list[str] = []
            for item in non_blocking:
                if not isinstance(item, dict):
                    continue
                nb_title = str(item.get("title") or "").strip()
                nb_body = str(item.get("body") or "").strip()
                if not nb_title:
                    continue
                with contextlib.suppress(TaskProviderError):
                    url = await create_followup(
                        repo_path,
                        title=nb_title,
                        body=nb_body or nb_title,
                        excluded_labels=excluded,
                    )
                    if url:
                        created_urls.append(url)
            if created_urls:
                self._record_log(
                    f"Triaged {len(created_urls)} non-blocking follow-up issue(s).",
                    task_id=task_id,
                )

        self._record_log(
            f"Review round {round_num}/{max_rounds} ({agent.name}): "
            f"verdict={verdict}, blocking={len(blocking)}",
            task_id=task_id,
        )

        if verdict == "APPROVE" and len(blocking) == 0:
            ci_res = await self._wait_for_ci_checks(
                task_id=task_id,
                pr_number=pr_number,
                repo_path=repo_path,
                worktree_path=worktree_path,
                provider=provider,
                settings=settings,
            )
            if ci_res is not None:
                if ci_res.status == "failed":
                    ci_summary = _format_ci_failure_summary(pr_number, ci_res)
                    ci_blocking = _format_ci_blocking_issues(
                        ci_res, pr_number=pr_number, auto_git=auto_git
                    )
                    self._record_log(ci_summary, task_id=task_id)
                    if round_num >= max_rounds:
                        bullets = "\n".join(f"- {item}" for item in ci_blocking)
                        await self._escalate_needs_human(
                            task,
                            repo,
                            issue_num,
                            pr_number,
                            f"{ci_summary}\n\n{bullets}",
                            status="needs_human",
                            extra_fields={
                                "last_verdict": "REQUEST_CHANGES",
                                "last_summary": ci_summary,
                                "last_review_summary": ci_summary,
                                "last_review_blocking": ci_blocking,
                                "last_reviewed_sha": head_sha,
                                "blocking_issues": ci_blocking,
                            },
                        )
                        return True
                    self.db.update_task(
                        task_id,
                        status="fixing",
                        phase="fix",
                        stage="implement",
                        last_verdict="REQUEST_CHANGES",
                        last_summary=ci_summary,
                        last_review_summary=ci_summary,
                        last_review_blocking=ci_blocking,
                        last_reviewed_sha=head_sha,
                        blocking_issues=ci_blocking,
                    )
                    return False
                if ci_res.status in ("pending", "error"):
                    reason = (
                        f"CI checks timed out on PR #{pr_number}: {ci_res.summary}"
                        if ci_res.status == "pending"
                        else f"CI checks could not be verified on PR #{pr_number}: {ci_res.summary}"
                    )
                    await self._escalate_needs_human(
                        task,
                        repo,
                        issue_num,
                        pr_number,
                        reason,
                        status="needs_human",
                        extra_fields={
                            "last_verdict": verdict,
                            "last_summary": reason,
                            "last_review_summary": reason,
                            "last_review_blocking": [reason],
                            "last_reviewed_sha": head_sha,
                            "blocking_issues": [reason],
                        },
                    )
                    return True
                if ci_res.status == "passed":
                    self._record_log(
                        f"CI checks passed on PR #{pr_number}: {ci_res.summary}",
                        task_id=task_id,
                    )

            await provider.mark_review_ready(repo_path, str(pr_number))
            with contextlib.suppress(TaskProviderError):
                await provider.transition_item(
                    repo_path,
                    str(issue_num),
                    eff_repo["in_progress_label"],
                    eff_repo["pr_open_label"],
                )
            self.db.update_task(
                task_id,
                status="approved",
                phase="done",
                stage="done",
                last_verdict=verdict,
                last_summary=summary,
                last_review_summary=summary,
                last_review_blocking=blocking,
                last_reviewed_sha=head_sha,
                blocking_issues=[],
                finished_at=_utc_iso(),
            )
            _send_desktop_notification(
                f"atc ({repo['name']})",
                f"PR #{pr_number} for #{issue_num} approved and ready",
            )
            self._record_log(
                f"PR #{pr_number} marked ready for review ({task['pr_url']}).", task_id=task_id
            )
            return True

        if round_num >= max_rounds:
            bullets = "\n".join(f"- {item}" for item in blocking) or "- (none listed)"
            comment = (
                f"Automated review did not approve PR #{pr_number} after {max_rounds} rounds.\n\n"
                f"**Last Verdict**: `{verdict}`\n"
                f"**Summary**: {summary}\n\n"
                f"**Remaining Blocking Issues**:\n{bullets}"
            )
            await self._escalate_needs_human(
                task,
                repo,
                issue_num,
                pr_number,
                comment,
                status="needs_human",
                extra_fields={
                    "last_verdict": verdict,
                    "last_summary": summary,
                    "last_review_summary": summary,
                    "last_review_blocking": blocking,
                    "last_reviewed_sha": head_sha,
                    "blocking_issues": blocking,
                },
            )
            return True

        self.db.update_task(
            task_id,
            status="fixing",
            phase="fix",
            stage="implement",
            last_verdict=verdict,
            last_summary=summary,
            last_review_summary=summary,
            last_review_blocking=blocking,
            last_reviewed_sha=head_sha,
            blocking_issues=blocking,
        )
        return False

    async def _wait_for_ci_checks(
        self,
        *,
        task_id: int,
        pr_number: int,
        repo_path: Path,
        worktree_path: Path,
        provider: TaskProvider,
        settings: dict[str, str] | None = None,
    ) -> CICheckResult | None:
        """Poll remote CI checks for `pr_number` when CI gating is enabled."""
        settings = settings if settings is not None else self.db.get_settings()
        if settings.get("ci_checks_enabled", "true") != "true":
            return None
        get_checks = getattr(provider, "get_review_checks", None)
        if not callable(get_checks):
            return None

        try:
            timeout_sec = max(1.0, float(settings.get("ci_timeout_sec") or 600.0))
        except ValueError:
            timeout_sec = 600.0
        try:
            poll_sec = max(0.0, float(settings.get("ci_poll_interval_sec") or 15.0))
        except ValueError:
            poll_sec = 15.0

        expected_sha = await get_head_sha(worktree_path) if worktree_path.is_dir() else ""

        async def _poll() -> CICheckResult:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout_sec
            none_polls = 0
            while True:
                try:
                    res = await get_checks(
                        repo_path,
                        str(pr_number),
                        expected_sha=expected_sha,
                        include_failure_logs=False,
                    )
                except TaskProviderError as exc:
                    return CICheckResult(
                        status="error",
                        summary=f"Failed to query CI checks: {exc}",
                    )

                if res.status == "passed":
                    return res

                if res.status == "none":
                    if none_polls == 0 and poll_sec > 0 and loop.time() < deadline:
                        none_polls += 1
                        self._set_activity(
                            f"Waiting for CI checks to register on PR #{pr_number}...",
                            task_id=task_id,
                            publish=True,
                        )
                        await asyncio.sleep(min(poll_sec, 10.0, max(0.0, deadline - loop.time())))
                        continue
                    return res

                if res.status == "failed":
                    with contextlib.suppress(TaskProviderError):
                        return await get_checks(
                            repo_path,
                            str(pr_number),
                            expected_sha=expected_sha,
                            include_failure_logs=True,
                        )
                    return res

                if res.status == "pending":
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        if any(c.status == "fail" for c in res.checks):
                            detailed = res
                            with contextlib.suppress(TaskProviderError):
                                detailed = await get_checks(
                                    repo_path,
                                    str(pr_number),
                                    expected_sha=expected_sha,
                                    include_failure_logs=True,
                                )
                            detailed.status = "failed"
                            return detailed
                        return CICheckResult(
                            status="pending",
                            checks=res.checks,
                            summary=(
                                f"CI checks timed out after {int(timeout_sec)}s ({res.summary})"
                            ),
                        )
                    self._set_activity(
                        f"Waiting for CI checks on PR #{pr_number}: {res.summary}",
                        task_id=task_id,
                        publish=True,
                    )
                    await asyncio.sleep(min(poll_sec, remaining))
                    continue

                return res

        self._active_turn_task = asyncio.create_task(_poll())
        try:
            return await self._active_turn_task
        finally:
            self._active_turn_task = None

    def _resolve_fix_resume_conv_id(
        self,
        task_id: int,
        worker_conv_id: str,
        *,
        worker_model: str,
        settings: dict[str, str],
    ) -> tuple[str, str]:
        """Return `(resume_conv_id, fresh_reason)` deciding whether to reuse the worker cache."""
        if not worker_conv_id:
            return "", ""
        try:
            max_age_sec = int(settings.get("fix_resume_max_age_sec") or 300)
        except ValueError:
            max_age_sec = 300
        if max_age_sec <= 0:
            return worker_conv_id, ""

        worker_turns = [
            t
            for t in self.db.list_turns(task_id)
            if t.get("kind") in ("implement", "fix") and t.get("finished_at")
        ]
        if not worker_turns:
            return worker_conv_id, ""

        last_turn = worker_turns[-1]
        fin_dt = Database._parse_iso_ts(str(last_turn.get("finished_at") or ""))
        if fin_dt is not None:
            age = (datetime.now(UTC) - fin_dt).total_seconds()
            if age > max_age_sec:
                return (
                    "",
                    f"previous worker session ended {int(age)}s ago (> {max_age_sec}s cache TTL)",
                )

        model_clean = worker_model.strip().lower()
        if not model_clean or "orchestrator" in model_clean:
            last_turn_id = int(last_turn["id"])
            peak_ctx = max(
                (
                    int(s.get("input_tokens") or 0) + int(s.get("cache_read_tokens") or 0)
                    for s in self.db.list_turn_steps(task_id)
                    if int(s["turn_id"]) == last_turn_id and s.get("step_type") == "agent_response"
                ),
                default=0,
            )
            if peak_ctx >= _ORCHESTRATOR_FRESH_FIX_CONTEXT_TOKENS:
                return (
                    "",
                    f"previous worker context ({peak_ctx:,} tok) exceeds "
                    f"{_ORCHESTRATOR_FRESH_FIX_CONTEXT_TOKENS:,} on default/orchestrator model",
                )

        return worker_conv_id, ""

    async def _run_fix_phase(self, task: dict[str, Any], repo: dict[str, Any]) -> bool:
        task_id = int(task["id"])
        issue_num = int(task["issue_number"])
        pr_number = int(task.get("pr_number") or 0)
        had_pr_before_fix = pr_number > 0
        pr_url = str(task.get("pr_url") or "")
        round_num = int(task["round"])
        max_rounds = int(task.get("max_rounds") or 1)
        worktree_path = Path(task["worktree_dir"])
        provider = self.resolve_task_provider_for_task(task, repo)
        agent = self.resolve_agent(repo, is_review=False)

        self.engine_state = "running"
        self.db.update_task(task_id, status="fixing", phase="fix", stage="implement")
        self._broadcast_state()

        runtime = self.resolve_repo_runtime(repo)
        self._log_repo_config_warnings(repo, runtime, task_id=task_id)
        settings = runtime.settings
        repo_path = Path(repo["path"])
        repo_is_git = is_git_repo(repo_path)
        auto_git = settings.get("auto_worktree", "true") == "true" and repo_is_git
        branch = str(task.get("branch") or "")
        human_guidance = str(task.get("human_guidance") or "")
        last_summary = str(task.get("last_summary") or "")

        merge_prep: MergePrepResult | None = None
        if auto_git and pr_number > 0 and worktree_path.is_dir():
            merge_active = await is_merge_in_progress(worktree_path)
            summary_is_conflict = last_summary.strip().lower().startswith(
                f"pr #{pr_number} has merge conflicts"
            )
            base_branch = (
                _extract_conflict_base_branch(last_summary)
                or await detect_default_branch(repo_path)
            )
            if (
                merge_active
                or summary_is_conflict
                or _guidance_requests_base_merge(human_guidance, base_branch)
            ):
                merge_prep = await prepare_base_merge(
                    worktree_path,
                    branch=branch,
                    base_branch=base_branch,
                )
                if merge_prep.status == "error":
                    await self._escalate_needs_human(
                        task,
                        repo,
                        issue_num,
                        pr_number,
                        f"Failed to prepare merge of `origin/{base_branch}` into "
                        f"`{branch}`: {merge_prep.error}",
                        status="needs_human",
                        extra_fields={
                            "last_summary": last_summary,
                            "blocking_issues": [merge_prep.error],
                            "human_guidance": "",
                        },
                    )
                    return False
                if merge_prep.status == "conflicts":
                    files_note = (
                        f" ({len(merge_prep.conflicted_files)} conflicted file(s))"
                        if merge_prep.conflicted_files
                        else ""
                    )
                    self._record_log(
                        f"Prepared merge of origin/{merge_prep.base_branch} into {branch}"
                        f"{files_note}; handing conflicts to worker.",
                        task_id=task_id,
                    )
                elif merge_prep.status == "merged_cleanly":
                    self._record_log(
                        f"Cleanly merged origin/{merge_prep.base_branch} into {branch}.",
                        task_id=task_id,
                    )
                elif merge_prep.status == "already_up_to_date":
                    self._record_log(
                        f"Branch {branch} is already up to date with "
                        f"origin/{merge_prep.base_branch}.",
                        task_id=task_id,
                    )

        worker_model, _ = self.resolve_turn_model_and_effort(repo, is_review=False)
        fix_resume_conv_id, fresh_reason = self._resolve_fix_resume_conv_id(
            task_id,
            task.get("worker_conv_id") or "",
            worker_model=worker_model,
            settings=settings,
        )
        changed_files: list[str] = []
        if fresh_reason:
            self._record_log(
                f"Starting fresh fix session for task #{task_id} ({fresh_reason}).",
                task_id=task_id,
                update_activity=False,
            )
            if worktree_path.is_dir() and repo_is_git:
                base_for_diff = (
                    merge_prep.base_branch
                    if merge_prep is not None
                    else await detect_default_branch(repo_path)
                )
                changed_files = await list_changed_files(worktree_path, base_for_diff)

        prompt = build_fix_prompt(
            pr_number,
            round_num,
            last_summary,
            task.get("blocking_issues") or [],
            worktree_dir=worktree_path if auto_git else None,
            branch=branch,
            auto_git=auto_git,
            issue_number=issue_num,
            human_guidance=human_guidance,
            merge_prep=merge_prep,
            fresh_session=bool(fresh_reason),
            issue_title=str(task.get("issue_title") or ""),
            changed_files=changed_files,
        )
        result = await self._run_turn_with_retries(
            task_id=task_id,
            repo=repo,
            agent=agent,
            kind="fix",
            round_num=round_num,
            workdir=worktree_path,
            prompt=prompt,
            schema_path=self.worker_schema_path,
            is_review=False,
            resume_conv_id=fix_resume_conv_id,
            add_dirs=[repo_path] if repo_is_git else [],
        )
        if result is None:
            return False

        if result.status != "SUCCESS" or not result.structured_output:
            await self._escalate_needs_human(
                task,
                repo,
                issue_num,
                pr_number,
                f"Fix round {round_num} failed: {result.error or 'missing structured output'}",
                status="failed",
            )
            return False

        out = result.structured_output
        fix_status = str(out.get("status") or "")
        fix_summary = str(out.get("summary") or "")
        conv_id = result.conversation_id or task.get("worker_conv_id") or ""

        if fix_status != "done":
            await self._escalate_needs_human(
                task,
                repo,
                issue_num,
                pr_number,
                f"Worker reported blocked during fix round {round_num}: {fix_summary}",
                status="needs_human",
                extra_fields={
                    "worker_conv_id": conv_id,
                    "last_summary": fix_summary,
                    "human_guidance": "",
                },
            )
            return False

        if auto_git and worktree_path.is_dir():
            default_branch = (
                merge_prep.base_branch
                if merge_prep is not None
                else await detect_default_branch(repo_path)
            )
            if merge_prep is not None and merge_prep.status == "conflicts":
                fallback_title = f"merge {merge_prep.base_branch} into {branch}"
            elif pr_number <= 0:
                fallback_title = str(task.get("issue_title") or f"Issue {issue_num}")
            else:
                fallback_title = f"address PR #{pr_number} review round {round_num}"
            commit_msg = format_commit_message(
                str(out.get("commit_message") or ""),
                fallback_prefix="fix",
                fallback_title=fallback_title,
            )
            self.db.update_task(task_id, stage="test")
            self._broadcast_state()
            cp_res = await commit_and_push_worktree(
                worktree_path,
                branch=branch,
                default_branch=default_branch,
                commit_message=commit_msg,
                push=True,
            )
            if cp_res.error:
                if is_recoverable_commit_push_error(cp_res) and (round_num + 1) < max_rounds:
                    stage = cp_res.error_stage.replace("_", " ")
                    blocking = [f"Automated `{stage}` failed:\n{cp_res.error}"]
                    self.db.update_task(
                        task_id,
                        status="fixing",
                        phase="fix",
                        stage="implement",
                        round=round_num + 1,
                        worker_conv_id=conv_id,
                        last_summary=f"Commit/push failed in fix round {round_num} ({stage}).",
                        blocking_issues=blocking,
                        human_guidance="",
                    )
                    self._record_log(
                        f"Fix round {round_num} commit/push failed ({stage}); "
                        f"continuing to round {round_num + 1}/{max_rounds}.",
                        task_id=task_id,
                    )
                    return True

                await self._escalate_needs_human(
                    task,
                    repo,
                    issue_num,
                    pr_number,
                    f"Failed to commit/push fix round {round_num}: {cp_res.error}",
                    status="needs_human",
                    extra_fields={
                        "worker_conv_id": conv_id,
                        "last_summary": fix_summary,
                        "blocking_issues": [f"Automated commit/push failed:\n{cp_res.error}"],
                        "human_guidance": "",
                    },
                )
                return False

            if pr_number <= 0:
                if not cp_res.has_changes_ahead:
                    await self._escalate_needs_human(
                        task,
                        repo,
                        issue_num,
                        0,
                        f"Auto-commit/push failed: No commits ahead of {default_branch} "
                        f"for #{issue_num}.",
                        status="needs_human",
                        extra_fields={
                            "worker_conv_id": conv_id,
                            "last_summary": fix_summary,
                            "human_guidance": "",
                        },
                    )
                    return False

                work_item: WorkItem | None = None
                with contextlib.suppress(TaskProviderError):
                    work_item = await provider.get_item(repo_path, str(issue_num))
                issue_title = (
                    work_item.title
                    if work_item and work_item.title
                    else str(task.get("issue_title") or f"Issue {issue_num}")
                )
                finalized = await self._finalize_draft_pr(
                    task=task,
                    repo=repo,
                    provider=provider,
                    repo_path=repo_path,
                    wt_path=worktree_path,
                    issue_num=issue_num,
                    issue_title=issue_title,
                    branch=branch,
                    default_branch=default_branch,
                    commit_sha=cp_res.commit_sha,
                    out=out,
                    summary=fix_summary,
                    conv_id=conv_id,
                    w_status=fix_status,
                )
                if finalized is None:
                    return False
                pr_number, pr_url = finalized

        if human_guidance or self.db.list_task_messages(task_id):
            self.db.add_task_message(
                task_id,
                role="assistant",
                content=fix_summary or f"Applied fix round {round_num} and pushed changes.",
                mode="verify",
            )

        next_round = (round_num + 1) if had_pr_before_fix else 1
        self.db.update_task(
            task_id,
            status="reviewing",
            phase="review",
            stage="review",
            round=next_round,
            pr_number=pr_number,
            pr_url=pr_url,
            worker_conv_id=conv_id,
            last_summary=fix_summary,
            blocking_issues=[],
            human_guidance="",
        )
        return True

    @staticmethod
    def _resolve_turn_mode(kind: str, settings: dict[str, str]) -> str:
        """Select per-phase agy execution mode (defaulting all phases to auto)."""
        if kind == "review":
            return settings.get("review_agy_mode") or settings.get("agy_mode") or "auto"
        if kind in ("fix", "followup"):
            return settings.get("fix_agy_mode") or settings.get("agy_mode") or "auto"
        return settings.get("agy_mode") or "auto"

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
        """Build an async stream-event callback for recording steps and publishing activity."""
        current_stage = [initial_stage]

        async def on_event(ev: dict[str, Any]) -> None:
            ev_type = ev.get("event")
            if ev_type == "init":
                cid = ev.get("conversation_id") or ""
                self._set_activity(
                    f"Session initialized ({cid[:8]})",
                    task_id=task_id,
                    publish=True,
                    record=True,
                )
            elif ev_type == "step_update":
                step = ev.get("step_update") or {}
                step_index = int(step.get("step_index") or 0)
                step_type = str(step.get("step_type") or "step")
                state = str(step.get("state") or "")
                tool = str(step.get("tool_name") or step.get("tool") or "")
                duration = float(step.get("duration_seconds") or 0.0)
                now_offset = max(0.0, asyncio.get_running_loop().time() - turn_mono_start)
                step_first_seen.setdefault(step_index, now_offset)
                step_usage = TokenUsage()
                if isinstance(step.get("usage"), dict):
                    step_usage = TokenUsage.from_dict(step["usage"])
                    step_usages[step_index] = step_usage
                    self.active_turn_tokens = {
                        "input_tokens": sum(u.input_tokens for u in step_usages.values()),
                        "output_tokens": sum(u.output_tokens for u in step_usages.values()),
                        "thinking_tokens": sum(u.thinking_tokens for u in step_usages.values()),
                        "cache_read_tokens": sum(
                            u.cache_read_tokens for u in step_usages.values()
                        ),
                        "total_tokens": sum(u.total_tokens for u in step_usages.values()),
                    }

                if on_text_delta is not None:
                    delta = step.get("text_delta")
                    if isinstance(delta, str) and delta:
                        await on_text_delta(step_index, delta)

                step_label = _extract_step_label(step)
                if turn_kind in ("implement", "fix", "review"):
                    next_stage = infer_step_stage(
                        step_type,
                        tool,
                        step_label,
                        current_stage=current_stage[0],
                        turn_kind=turn_kind,
                        step_index=step_index,
                    )
                    if next_stage != current_stage[0]:
                        current_stage[0] = next_stage
                        self.db.update_task(task_id, stage=next_stage)
                        self._broadcast_state()

                terminal = state.upper() in TERMINAL_STEP_STATES
                if terminal:
                    if step_tracker is not None:
                        step_tracker.record(step, label=step_label)
                    raw_start_offset = step.get("start_offset_seconds")
                    if raw_start_offset is not None:
                        start_offset: float | None = max(0.0, float(raw_start_offset))
                    elif duration > 0:
                        start_offset = (
                            round(max(0.0, now_offset - duration), 3)
                            if now_offset >= duration * 0.5
                            else None
                        )
                    else:
                        start_offset = round(step_first_seen.get(step_index, now_offset), 3)

                    self.db.record_turn_step(
                        turn_id,
                        task_id,
                        step_index=step_index,
                        step_type=step_type,
                        tool_name=tool,
                        label=step_label,
                        state=state,
                        duration_seconds=duration,
                        start_offset_seconds=start_offset,
                        input_tokens=step_usage.input_tokens,
                        output_tokens=step_usage.output_tokens,
                        thinking_tokens=step_usage.thinking_tokens,
                        cache_read_tokens=step_usage.cache_read_tokens,
                        total_tokens=step_usage.total_tokens,
                    )

                head = f"{step_type} ({tool})" if tool else step_type
                dur_tag = f" · {duration:.1f}s" if duration > 0 else ""
                has_ctx = terminal and step_label != (tool or step_type)
                ctx = f" {step_label[:70]}" if has_ctx else ""
                self._set_activity(
                    f"Step {step_index}: {head} [{state}{dur_tag}]{ctx}",
                    task_id=task_id,
                    publish=True,
                    record=terminal,
                    tokens=self.active_turn_tokens,
                )

        return on_event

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
        local_settings = self.db.get_settings()
        settings = self.resolve_repo_runtime(repo, settings=local_settings).settings
        model, effort = self.resolve_turn_model_and_effort(repo, is_review=is_review)
        timeout = (
            settings.get("review_timeout") or "20m"
            if is_review
            else settings.get("worker_timeout") or "30m"
        )
        qgroup = self.resolve_quota_group(repo, is_review=is_review)

        mode = self._resolve_turn_mode(kind, settings)
        skip_perms = local_settings.get("skip_permissions") == "true"

        current_resume = resume_conv_id
        for attempt in range(1, 4):
            self.active_turn_tokens = TokenUsage().to_dict()
            turn_id = self.db.create_turn(
                task_id,
                kind=kind,
                round_num=round_num,
                agent_provider=agent.name,
                model=model,
                conversation_id=current_resume,
            )
            self._record_log(
                f"Starting {kind} turn via {agent.name} (round {round_num}, attempt {attempt})...",
                task_id=task_id,
            )

            step_usages: dict[int, TokenUsage] = {}
            step_tracker = TurnStepTracker()
            turn_mono_start = asyncio.get_running_loop().time()
            step_first_seen: dict[int, float] = {}
            initial_stage = str((self.db.get_task(task_id) or {}).get("stage") or "")
            on_event = self._make_turn_event_handler(
                task_id=task_id,
                turn_id=turn_id,
                step_usages=step_usages,
                turn_mono_start=turn_mono_start,
                step_first_seen=step_first_seen,
                turn_kind=kind,
                initial_stage=initial_stage,
                step_tracker=step_tracker,
            )

            turn_resume_id = current_resume
            req = AgentTurnRequest(
                workdir=workdir,
                prompt=prompt,
                schema_path=schema_path,
                timeout=timeout,
                mode=mode,
                model=model,
                effort=effort,
                resume_conv_id=turn_resume_id,
                skip_permissions=skip_perms,
                add_dirs=list(add_dirs or []),
            )

            try:
                self._active_turn_task = asyncio.create_task(
                    agent.run_turn(req, on_event=on_event)
                )
                result = await self._active_turn_task
            except asyncio.CancelledError:
                self.db.finish_turn(
                    turn_id,
                    status="cancelled",
                    input_tokens=self.active_turn_tokens["input_tokens"],
                    output_tokens=self.active_turn_tokens["output_tokens"],
                    thinking_tokens=self.active_turn_tokens["thinking_tokens"],
                    cache_read_tokens=self.active_turn_tokens["cache_read_tokens"],
                    total_tokens=self.active_turn_tokens["total_tokens"],
                    error_message="Cancelled",
                )
                raise
            finally:
                self._active_turn_task = None

            if result.conversation_id:
                current_resume = result.conversation_id
                if not is_review:
                    self.db.update_task(task_id, worker_conv_id=current_resume)

            is_valid, diag_error, clear_structured = diagnose_turn_outcome(
                result=result,
                tracker=step_tracker,
                schema_required=req.schema_path is not None,
                resumed=bool(turn_resume_id),
                agent_name=agent.name,
                mode=mode,
                skip_permissions=skip_perms,
            )
            if clear_structured:
                result.structured_output = None
            if not is_valid:
                result.error = diag_error
                result.status = "ERROR"

            verdict = ""
            summary = ""
            if isinstance(result.structured_output, dict):
                verdict = str(result.structured_output.get("verdict") or "")
                summary = str(result.structured_output.get("summary") or "")

            self.db.finish_turn(
                turn_id,
                status="success" if is_valid else "error",
                conversation_id=result.conversation_id,
                verdict=verdict,
                summary=summary,
                input_tokens=result.usage.input_tokens,
                output_tokens=result.usage.output_tokens,
                thinking_tokens=result.usage.thinking_tokens,
                cache_read_tokens=result.usage.cache_read_tokens,
                total_tokens=result.usage.total_tokens,
                num_turns=result.num_turns,
                duration_seconds=result.duration_seconds,
                error_message=diag_error if not is_valid else result.error,
            )
            self._broadcast_state()

            if is_valid:
                return result

            if result.is_quota_error and attempt < 3:
                self._record_log(
                    f"Hit rate/quota limit during {kind} (attempt {attempt}/3); waiting...",
                    task_id=task_id,
                )
                if not await self._ensure_quota_ready(agent.name, qgroup):
                    self.db.update_task(task_id, status="waiting_quota")
                    return None
                await self._sleep_wakeable(120.0)
                if not self._is_enabled():
                    return None
                continue

            return result

        return None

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
        task_id = int(task["id"])
        repo_path = Path(repo["path"])
        eff_repo = self.resolve_repo_runtime(repo).repo
        provider = self.resolve_task_provider_for_task(task, repo)
        with contextlib.suppress(TaskProviderError):
            await provider.transition_item(
                repo_path,
                str(issue_number),
                eff_repo["in_progress_label"],
                eff_repo["needs_human_label"],
            )
        task_snapshot = {
            **task,
            **(extra_fields or {}),
            "status": status,
            "error_message": reason,
            "pr_number": pr_number,
        }
        comment_body = format_escalation_comment(task_snapshot, reason)
        with contextlib.suppress(TaskProviderError):
            if pr_number > 0:
                await provider.post_comment(repo_path, "pr", str(pr_number), comment_body)
            else:
                await provider.post_comment(repo_path, "issue", str(issue_number), comment_body)

        fields: dict[str, Any] = {
            "status": status,
            "error_message": reason,
            "finished_at": _utc_iso(),
        }
        if extra_fields:
            fields.update(extra_fields)
        self.db.update_task(task_id, **fields)
        self._record_log(f"Task #{task_id} flagged {status}: {reason[:120]}", task_id=task_id)
        _send_desktop_notification(
            f"atc ({repo['name']})", f"Issue #{issue_number} needs human attention"
        )
