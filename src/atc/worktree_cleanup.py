"""Automated and manual cleanup service for merged, closed, and stale task worktrees."""

from __future__ import annotations

import logging
import stat
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from atc.analytics import parse_iso_ts
from atc.db import ACTIVE_TASK_STATUSES, AWAITING_HUMAN_STATUSES, Database
from atc.providers import TaskProviderError, TaskProviderRegistry
from atc.workflow import (
    WorktreeCleanupResult,
    _run_cmd,
    compute_worktree_base_dir,
    is_git_repo,
    list_git_worktrees,
    prune_worktree_metadata,
    remove_worktree,
)

if TYPE_CHECKING:
    from atc.coordinator import Coordinator

logger = logging.getLogger(__name__)

_STALE_CANDIDATE_STATUSES = frozenset({"cancelled", "failed", "needs_human"})
_PROTECTED_TASK_STATUSES = frozenset((*ACTIVE_TASK_STATUSES, *AWAITING_HUMAN_STATUSES))


@dataclass(slots=True)
class CleanupSummary:
    """Aggregated summary of a batch worktree cleanup run."""

    results: list[WorktreeCleanupResult] = field(default_factory=list)
    dry_run: bool = False
    force: bool = False

    @property
    def removed_count(self) -> int:
        return sum(1 for r in self.results if r.status == "removed")

    @property
    def would_remove_count(self) -> int:
        return sum(1 for r in self.results if r.status == "would_remove")

    @property
    def skipped_count(self) -> int:
        return sum(1 for r in self.results if r.status.startswith("skipped_"))

    @property
    def missing_count(self) -> int:
        return sum(1 for r in self.results if r.status == "already_missing")

    @property
    def error_count(self) -> int:
        return sum(1 for r in self.results if r.status == "error")

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "force": self.force,
            "removed_count": self.removed_count,
            "would_remove_count": self.would_remove_count,
            "skipped_count": self.skipped_count,
            "missing_count": self.missing_count,
            "error_count": self.error_count,
            "results": [r.to_dict() for r in self.results],
        }


def _parse_stale_days(raw: str | int | None, default: int = 14) -> int:
    if raw is None or str(raw).strip() == "":
        return default
    try:
        value = int(str(raw).strip())
    except ValueError:
        return default
    return max(0, value)


def _is_older_than_days(
    iso_ts: str | None,
    days: int,
    *,
    now: datetime | None = None,
) -> bool:
    if days <= 0 or not iso_ts:
        return False
    parsed = parse_iso_ts(iso_ts)
    if parsed is None:
        return False
    ref = now or datetime.now(UTC)
    return (ref - parsed) >= timedelta(days=days)


async def _get_worktree_last_activity_ts(worktree_path: Path) -> float | None:
    """Return the latest activity timestamp for a git worktree, failing closed on error."""
    try:
        st = worktree_path.stat()
    except OSError:
        return None
    if not stat.S_ISDIR(st.st_mode):
        return None

    rc_gd, gd_out = await _run_cmd(
        ["git", "-C", str(worktree_path), "rev-parse", "--git-dir"],
        cwd=worktree_path,
        timeout_seconds=10.0,
    )
    if rc_gd != 0 or not gd_out:
        return None
    git_dir_raw = Path(gd_out.splitlines()[0].strip())
    git_dir = git_dir_raw if git_dir_raw.is_absolute() else (worktree_path / git_dir_raw)
    if not git_dir.is_dir():
        return None

    rc_log, log_out = await _run_cmd(
        ["git", "-C", str(worktree_path), "log", "-1", "--format=%ct"],
        cwd=worktree_path,
        timeout_seconds=10.0,
    )
    if rc_log != 0 or not log_out:
        return None
    try:
        commit_ts = float(log_out.splitlines()[0].strip())
    except ValueError:
        return None

    timestamps: list[float] = [st.st_mtime, commit_ts]
    for rel in ("HEAD", "index", "logs/HEAD"):
        try:
            timestamps.append((git_dir / rel).stat().st_mtime)
        except OSError:
            continue
    return max(timestamps)


async def _is_worktree_older_than_days(
    worktree_path: Path,
    days: int,
    *,
    now_ts: float | None = None,
) -> bool:
    if days <= 0:
        return False
    last_activity = await _get_worktree_last_activity_ts(worktree_path)
    if last_activity is None:
        return False
    ref_ts = now_ts if now_ts is not None else datetime.now(UTC).timestamp()
    return (ref_ts - last_activity) >= (days * 86400)


class WorktreeCleaner:
    """Safely prunes task worktrees for done, merged, closed, or stale work."""

    def __init__(
        self,
        db: Database,
        *,
        task_providers: TaskProviderRegistry,
        coordinator: Coordinator | None = None,
    ) -> None:
        self.db = db
        self.task_providers = task_providers
        self._coord = coordinator

    def _log(self, message: str, *, task_id: int | None = None) -> None:
        logger.info("%s", message)
        if self._coord is not None:
            self._coord._record_log(message, task_id=task_id, update_activity=False)

    def _collect_active_paths(self, all_wt_tasks: list[dict[str, Any]]) -> set[Path]:
        active_ids = set(self._coord.active_task_ids) if self._coord is not None else set()
        active_paths: set[Path] = set()
        for t in all_wt_tasks:
            wt_str = str(t.get("worktree_dir") or "").strip()
            if not wt_str:
                continue
            if t["status"] in _PROTECTED_TASK_STATUSES or int(t["id"]) in active_ids:
                active_paths.add(Path(wt_str).resolve())
        return active_paths

    def _resolve_provider_name(self, task: dict[str, Any], repo: dict[str, Any]) -> str:
        return str(task.get("source_provider") or repo.get("task_provider") or "github")

    def _log_result(self, res: WorktreeCleanupResult, *, prefix: str = "") -> None:
        label = f"{prefix} " if prefix else ""
        target = f"{res.repo_name}:{res.worktree_dir.name}" if res.repo_name else str(
            res.worktree_dir
        )
        self._log(
            f"Worktree cleanup {label}[{res.status}] {target}: {res.reason}",
            task_id=res.task_id,
        )

    async def cleanup_task_worktree(
        self,
        task_id: int,
        *,
        force: bool = False,
        dry_run: bool = False,
        base_dir: Path | None = None,
        auto: bool = False,
    ) -> WorktreeCleanupResult:
        """Clean up the worktree recorded on a single task."""
        task = self.db.get_task(task_id)
        if not task:
            raise LookupError(f"Task {task_id} not found")

        active_ids = set(self._coord.active_task_ids) if self._coord is not None else set()
        wt_str = str(task.get("worktree_dir") or "").strip()
        if task["status"] in _PROTECTED_TASK_STATUSES or task_id in active_ids:
            res = WorktreeCleanupResult(
                worktree_dir=Path(wt_str) if wt_str else Path("."),
                status="skipped_active",
                reason="Task is currently active or awaiting human input/approval",
                branch=str(task.get("branch") or ""),
                task_id=task_id,
                repo_name=str(task.get("repo_name") or ""),
            )
            self._log_result(res, prefix="(auto)" if auto else "")
            return res

        if not wt_str:
            return WorktreeCleanupResult(
                worktree_dir=Path("."),
                status="already_missing",
                reason="Task has no recorded worktree directory",
                branch=str(task.get("branch") or ""),
                task_id=task_id,
                repo_name=str(task.get("repo_name") or ""),
            )

        repo = self.db.get_repo(int(task["repo_id"]))
        if not repo:
            res = WorktreeCleanupResult(
                worktree_dir=Path(wt_str),
                status="skipped_unsafe",
                reason="Repository not found",
                branch=str(task.get("branch") or ""),
                task_id=task_id,
            )
            self._log_result(res, prefix="(auto)" if auto else "")
            return res

        active_paths = self._collect_active_paths(self.db.list_tasks_with_worktrees())
        res = await remove_worktree(
            Path(str(repo["path"])),
            Path(wt_str),
            active_paths=active_paths,
            base_dir=base_dir,
            force=force,
            dry_run=dry_run,
        )
        res.task_id = task_id
        res.repo_name = str(repo["name"])
        res.branch = res.branch or str(task.get("branch") or "")
        self._log_result(res, prefix="(auto)" if auto else "")

        if not dry_run and res.status in ("removed", "already_missing"):
            self.db.update_task(task_id, worktree_dir="")
            if res.status == "removed":
                self.db.add_task_message(
                    task_id,
                    role="system",
                    content=f"Cleaned up worktree: {res.worktree_dir}",
                    mode="cleanup",
                )
            if self._coord is not None:
                self._coord._broadcast_state()

        return res

    async def _evaluate_task_trigger(
        self,
        task: dict[str, Any],
        repo: dict[str, Any],
        *,
        include_stale: bool,
        stale_days: int,
    ) -> str:
        status = str(task.get("status") or "")
        if status == "done":
            return "task done"

        pr_number = int(task.get("pr_number") or 0)
        if pr_number > 0:
            repo_path = Path(str(repo["path"]))
            provider_name = self._resolve_provider_name(task, repo)
            try:
                provider = self.task_providers.get(provider_name)
            except KeyError as exc:
                self._log(
                    f"Worktree cleanup skipped PR #{pr_number} for {repo['name']}: {exc}",
                    task_id=int(task["id"]),
                )
                return ""
            get_state = getattr(provider, "get_review_state", None)
            if callable(get_state):
                try:
                    pr_state = await get_state(repo_path, str(pr_number))
                except TaskProviderError as exc:
                    self._log(
                        f"Worktree cleanup skipped PR #{pr_number} for {repo['name']} "
                        f"(state check failed): {exc}",
                        task_id=int(task["id"]),
                    )
                    return ""
                if pr_state in ("merged", "closed"):
                    return f"PR #{pr_number} {pr_state}"
                if pr_state == "open":
                    return ""

        if (
            include_stale
            and stale_days > 0
            and status in _STALE_CANDIDATE_STATUSES
            and _is_older_than_days(task.get("updated_at"), stale_days)
        ):
            return f"stale ({status}, >{stale_days}d)"
        return ""

    async def cleanup_worktrees(
        self,
        *,
        repo_id: int | None = None,
        force: bool = False,
        dry_run: bool = False,
        include_stale: bool = True,
        stale_days: int | None = None,
        base_dir: Path | None = None,
        auto: bool = False,
    ) -> CleanupSummary:
        """Clean up done, merged/closed PR, and stale task worktrees across repos."""
        settings = self.db.get_settings()
        if stale_days is not None:
            if stale_days < 0:
                raise ValueError("stale_days must be >= 0")
            effective_stale_days = stale_days
        else:
            effective_stale_days = _parse_stale_days(settings.get("worktree_stale_days"), 14)

        if repo_id is not None:
            single_repo = self.db.get_repo(repo_id)
            if not single_repo:
                raise LookupError(f"Repository {repo_id} not found")
            repos = [single_repo]
        else:
            repos = self.db.list_repos()

        all_wt_tasks = self.db.list_tasks_with_worktrees()
        active_paths = self._collect_active_paths(all_wt_tasks)
        summary = CleanupSummary(dry_run=dry_run, force=force)
        active_ids = set(self._coord.active_task_ids) if self._coord is not None else set()

        for repo in repos:
            repo_path = Path(str(repo["path"]))
            if not is_git_repo(repo_path):
                continue

            rid = int(repo["id"])
            repo_tasks = [t for t in all_wt_tasks if int(t["repo_id"]) == rid]
            by_path: dict[Path, list[dict[str, Any]]] = {}
            for t in repo_tasks:
                wt_resolved = Path(str(t["worktree_dir"])).resolve()
                by_path.setdefault(wt_resolved, []).append(t)

            # Pass 1: tracked tasks grouped by resolved worktree path (latest task wins)
            for wt_path, group in by_path.items():
                latest = group[-1]
                latest_id = int(latest["id"])
                is_active = wt_path in active_paths or (
                    latest["status"] in _PROTECTED_TASK_STATUSES or latest_id in active_ids
                )
                if is_active:
                    if not auto:
                        res = WorktreeCleanupResult(
                            worktree_dir=wt_path,
                            status="skipped_active",
                            reason="Worktree is currently in use by an active task",
                            branch=str(latest.get("branch") or ""),
                            task_id=latest_id,
                            repo_name=str(repo["name"]),
                        )
                        self._log_result(res)
                        summary.results.append(res)
                    continue

                trigger = await self._evaluate_task_trigger(
                    latest,
                    repo,
                    include_stale=include_stale,
                    stale_days=effective_stale_days,
                )
                if not trigger:
                    continue

                res = await remove_worktree(
                    repo_path,
                    Path(str(latest["worktree_dir"])),
                    active_paths=active_paths,
                    base_dir=base_dir,
                    force=force,
                    dry_run=dry_run,
                )
                res.task_id = latest_id
                res.repo_name = str(repo["name"])
                res.branch = res.branch or str(latest.get("branch") or "")
                res.reason = f"{trigger}: {res.reason}"
                self._log_result(res, prefix="(auto)" if auto else "")
                summary.results.append(res)

                if not dry_run and res.status in ("removed", "already_missing"):
                    for member in group:
                        if member["status"] not in _PROTECTED_TASK_STATUSES:
                            self.db.update_task(int(member["id"]), worktree_dir="")
                    if res.status == "removed":
                        self.db.add_task_message(
                            latest_id,
                            role="system",
                            content=f"Cleaned up worktree ({trigger}): {res.worktree_dir}",
                            mode="cleanup",
                        )

            # Pass 2: untracked / orphaned git worktrees inside the managed root
            if include_stale and effective_stale_days > 0:
                wt_root = compute_worktree_base_dir(repo_path, base_dir=base_dir)
                tracked_paths = set(by_path.keys())
                for entry in await list_git_worktrees(repo_path):
                    if entry.is_main or entry.path == wt_root:
                        continue
                    if not entry.path.is_relative_to(wt_root):
                        continue
                    if entry.path in tracked_paths or entry.path in active_paths:
                        continue
                    if entry.prunable:
                        if not dry_run:
                            await prune_worktree_metadata(repo_path)
                        res = WorktreeCleanupResult(
                            worktree_dir=entry.path,
                            status="already_missing",
                            reason="prunable stale git worktree metadata",
                            branch=entry.branch,
                            repo_name=str(repo["name"]),
                        )
                        self._log_result(res, prefix="(auto)" if auto else "")
                        summary.results.append(res)
                    elif await _is_worktree_older_than_days(entry.path, effective_stale_days):
                        res = await remove_worktree(
                            repo_path,
                            entry.path,
                            active_paths=active_paths,
                            base_dir=base_dir,
                            force=force,
                            dry_run=dry_run,
                        )
                        res.repo_name = str(repo["name"])
                        res.branch = res.branch or entry.branch
                        res.reason = (
                            f"stale untracked worktree (>{effective_stale_days}d): {res.reason}"
                        )
                        self._log_result(res, prefix="(auto)" if auto else "")
                        summary.results.append(res)

        if not dry_run and summary.removed_count > 0 and self._coord is not None:
            self._coord._broadcast_state()

        return summary

    async def cleanup_repo_if_enabled(self, repo: dict[str, Any]) -> CleanupSummary | None:
        """Run automatic non-forced cleanup for `repo` when `auto_cleanup_worktrees` is enabled."""
        if self.db.get_settings().get("auto_cleanup_worktrees", "true") != "true":
            return None
        if not is_git_repo(Path(str(repo["path"]))):
            return None
        return await self.cleanup_worktrees(
            repo_id=int(repo["id"]),
            force=False,
            dry_run=False,
            include_stale=True,
            auto=True,
        )
