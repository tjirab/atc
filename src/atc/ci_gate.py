"""Remote CI check gating, polling, and CI/conflict formatting helpers."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from atc.db import ACTIVE_TASK_STATUSES
from atc.events import CoordinatorConflictError
from atc.providers import CICheckProvider, CICheckResult, TaskProvider, TaskProviderError
from atc.workflow import get_head_sha, is_git_repo

if TYPE_CHECKING:
    from atc.coordinator import Coordinator


def merge_conflict_blocking_issue(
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


def format_ci_failure_summary(pr_number: int, ci_res: CICheckResult) -> str:
    """Format a concise summary for failed CI checks or merge conflicts."""
    if ci_res.merge_conflict:
        base = ci_res.base_branch or "main"
        return (
            f"PR #{pr_number} has merge conflicts with `{base}` "
            "(CI checks cannot run until resolved)."
        )
    return f"CI checks failed on PR #{pr_number} ({ci_res.summary})."


def format_ci_blocking_issues(
    ci_res: CICheckResult,
    *,
    pr_number: int = 0,
    auto_git: bool = False,
) -> list[str]:
    """Build actionable blocking issue entries from a failed CICheckResult."""
    items: list[str] = []
    if ci_res.merge_conflict:
        items.append(
            merge_conflict_blocking_issue(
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


class CIGate:
    """Polls remote CI checks and triggers CI self-heal fix rounds."""

    def __init__(self, coord: Coordinator) -> None:
        self._coord = coord

    async def wait_for_ci_checks(
        self,
        *,
        task_id: int,
        pr_number: int,
        repo_path: Path,
        worktree_path: Path,
        provider: TaskProvider,
    ) -> CICheckResult | None:
        """Poll remote CI checks for `pr_number` when CI gating is enabled."""
        settings = self._coord.db.get_settings()
        if settings.get("ci_checks_enabled", "true") != "true":
            return None
        if not isinstance(provider, CICheckProvider):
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
                    res = await provider.get_review_checks(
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
                        self._coord._set_activity(
                            f"Waiting for CI checks to register on PR #{pr_number}...",
                            task_id=task_id,
                            publish=True,
                        )
                        await asyncio.sleep(min(poll_sec, 10.0, max(0.0, deadline - loop.time())))
                        continue
                    return res

                if res.status == "failed":
                    with contextlib.suppress(TaskProviderError):
                        return await provider.get_review_checks(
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
                                detailed = await provider.get_review_checks(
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
                    self._coord._set_activity(
                        f"Waiting for CI checks on PR #{pr_number}: {res.summary}",
                        task_id=task_id,
                        publish=True,
                    )
                    await asyncio.sleep(min(poll_sec, remaining))
                    continue

                return res

        poll_task = asyncio.create_task(_poll())
        self._coord._workers.set_turn_task(task_id, poll_task)
        try:
            return await poll_task
        finally:
            self._coord._workers.clear_turn_task(task_id)

    async def check_task_ci(self, task_id: int, *, auto_fix: bool = False) -> dict[str, Any]:
        """Inspect live remote CI checks for a task's PR and optionally trigger self-heal."""
        task = self._coord.db.get_task(task_id)
        if not task:
            raise LookupError(f"Task {task_id} not found")
        repo = self._coord.db.get_repo(int(task["repo_id"]))
        if not repo:
            raise ValueError(f"Repository for task {task_id} not found")
        pr_number = int(task.get("pr_number") or 0)
        if pr_number <= 0:
            raise ValueError(f"Task #{task_id} has no pull request")

        provider = self._coord.resolve_task_provider_for_task(task, repo)
        if not isinstance(provider, CICheckProvider):
            raise ValueError(f"Task provider '{provider.name}' does not support CI checks")

        repo_path = Path(str(repo["path"]))
        ci_res = await provider.get_review_checks(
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
            task = self._coord.db.get_task(task_id)
            if not task:
                raise LookupError(f"Task {task_id} not found")
            if task["status"] in ACTIVE_TASK_STATUSES or self._coord.is_task_active(task_id):
                raise CoordinatorConflictError(f"Task #{task_id} is currently {task['status']}")
            wt_str = str(task.get("worktree_dir") or "").strip()
            settings = self._coord.db.get_settings()
            if not self._coord._is_enabled() and (
                not self._coord._workers.has_capacity(settings)
                or (wt_str and self._coord._workers.is_workdir_active(Path(wt_str)))
            ):
                raise CoordinatorConflictError(
                    "Coordinator is paused and another turn is currently executing; "
                    "wait for it to finish or cancel it first."
                )
            if not wt_str or not Path(wt_str).is_dir():
                raise ValueError(
                    f"Task #{task_id} has no local worktree directory for CI self-heal"
                )

            auto_git = (
                self._coord.db.get_settings().get("auto_worktree", "true") == "true"
                and is_git_repo(repo_path)
            )
            ci_summary = format_ci_failure_summary(pr_number, ci_res)
            ci_blocking = format_ci_blocking_issues(
                ci_res, pr_number=pr_number, auto_git=auto_git
            )
            sys_msg = (
                f"CI check detected merge conflicts on PR #{pr_number}: {ci_res.summary}. "
                "Triggering conflict-resolution fix."
                if ci_res.merge_conflict
                else f"CI check detected failures on PR #{pr_number}: {ci_res.summary}. "
                "Triggering self-heal fix."
            )
            self._coord.db.add_task_message(
                task_id,
                role="system",
                mode="ci_check",
                content=sys_msg,
            )
            max_rounds = int(task["max_rounds"] or 3)
            cur_round = int(task["round"] or 1)
            next_round = 1 if cur_round >= max_rounds else cur_round
            next_max_rounds = max(max_rounds, next_round + 1)
            updated = self._coord.db.update_task(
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
            self._coord._record_log(
                f"Triggered CI self-heal for task #{task_id} PR #{pr_number}: {ci_res.summary}",
                task_id=task_id,
                update_activity=False,
            )
            if self._coord._is_enabled():
                self._coord._wake_event.set()
            else:
                self._coord._launch_manual_task(updated)
            self._coord._broadcast_state()
            return {
                "ci": ci_payload,
                "triggered_fix": True,
                "task": updated,
                "snapshot": self._coord.snapshot(),
            }

        return {
            "ci": ci_payload,
            "triggered_fix": False,
            "task": task,
            "snapshot": self._coord.snapshot(),
        }
