"""Worker slot tracking, concurrency limits, cancellation, and per-repo git locks."""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from atc.agents import TokenUsage
from atc.events import utc_iso


def parse_positive_int(raw: str | int | None, default: int = 1) -> int:
    """Parse a positive integer (>= 1), falling back to `default` on invalid input."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        return default
    if isinstance(raw, int):
        return raw if raw >= 1 else default
    text = str(raw).strip()
    if not text:
        return default
    try:
        value = int(text)
    except ValueError:
        return default
    return value if value >= 1 else default


@dataclass
class WorkerSlot:
    """Tracks a single active task or follow-up execution slot."""

    task_id: int
    repo_id: int
    manual: bool = False
    kind: str = "task"
    workdir: Path | None = None
    runner_task: asyncio.Task[None] | None = None
    activity: str = ""
    activity_at: str | None = None
    started_at: str = field(default_factory=utc_iso)


class WorkerPool:
    """Manages concurrent worker slots, turn tasks, token usage, cancellation, and locks."""

    def __init__(self) -> None:
        self._slots: dict[int, WorkerSlot] = {}
        self._turn_tasks: dict[int, asyncio.Task[Any]] = {}
        self._turn_tokens: dict[int, dict[str, int]] = {}
        self._cancel_requested: set[int] = set()
        self._repo_git_locks: dict[Path, asyncio.Lock] = {}

        # Legacy compatibility fields for callers/tests setting Coordinator attributes directly.
        self.legacy_active_task_id: int | None = None
        self.legacy_turn_task: asyncio.Task[Any] | None = None
        self.legacy_turn_tokens: dict[str, int] = TokenUsage().to_dict()
        self.legacy_cancel_requested: bool = False

    def global_limit(self, settings: dict[str, str]) -> int:
        """Return configured global max concurrent tasks (>= 1)."""
        return parse_positive_int(settings.get("max_concurrent_tasks"), 1)

    def effective_repo_limit(self, repo: dict[str, Any], settings: dict[str, str]) -> int:
        """Return effective concurrent task cap for `repo` (forced to 1 without worktrees)."""
        if settings.get("auto_worktree", "true") != "true":
            return 1
        repo_cap = parse_positive_int(repo.get("max_concurrent_tasks"), 1)
        return min(repo_cap, self.global_limit(settings))

    def register_slot(
        self,
        task_id: int,
        repo_id: int,
        *,
        manual: bool = False,
        kind: str = "task",
        workdir: Path | None = None,
        runner_task: asyncio.Task[None] | None = None,
    ) -> WorkerSlot:
        """Insert or replace an active worker slot synchronously."""
        resolved_wd = workdir.resolve() if workdir is not None else None
        slot = WorkerSlot(
            task_id=task_id,
            repo_id=repo_id,
            manual=manual,
            kind=kind,
            workdir=resolved_wd,
            runner_task=runner_task,
        )
        self._slots[task_id] = slot
        self._turn_tokens.setdefault(task_id, TokenUsage().to_dict())
        return slot

    def ensure_slot(
        self,
        task_id: int,
        repo_id: int,
        *,
        manual: bool = False,
        kind: str = "task",
        workdir: Path | None = None,
        runner_task: asyncio.Task[None] | None = None,
    ) -> WorkerSlot:
        """Keep an existing slot (updating optional fields) or register a new one."""
        existing = self._slots.get(task_id)
        if existing is None:
            return self.register_slot(
                task_id,
                repo_id,
                manual=manual,
                kind=kind,
                workdir=workdir,
                runner_task=runner_task,
            )
        if runner_task is not None:
            existing.runner_task = runner_task
        if workdir is not None:
            existing.workdir = workdir.resolve()
        return existing

    def set_workdir(self, task_id: int, workdir: Path) -> None:
        """Record the resolved worktree directory on an active slot."""
        slot = self._slots.get(task_id)
        if slot is not None:
            slot.workdir = workdir.resolve()

    def finish_slot(self, task_id: int) -> None:
        """Remove all in-memory tracking state for a finished task slot."""
        self._slots.pop(task_id, None)
        self._turn_tasks.pop(task_id, None)
        self._turn_tokens.pop(task_id, None)
        self._cancel_requested.discard(task_id)

    def get_slot(self, task_id: int) -> WorkerSlot | None:
        """Return the active slot for `task_id`, if any."""
        return self._slots.get(task_id)

    def active_slots(self) -> list[WorkerSlot]:
        """Return active worker slots in insertion order."""
        return list(self._slots.values())

    def active_task_ids(self) -> list[int]:
        """Return active task IDs across slots plus legacy active task ID if set."""
        ids = list(self._slots.keys())
        if self.legacy_active_task_id is not None and self.legacy_active_task_id not in self._slots:
            ids.append(self.legacy_active_task_id)
        return ids

    def primary_task_id(self) -> int | None:
        """Return the first active task ID, or None if idle."""
        ids = self.active_task_ids()
        return ids[0] if ids else None

    def is_task_active(self, task_id: int) -> bool:
        """Return True when `task_id` has an active slot, legacy ID, or live turn task."""
        if task_id in self._slots or task_id == self.legacy_active_task_id:
            return True
        turn_task = self._turn_tasks.get(task_id)
        return turn_task is not None and not turn_task.done()

    def active_count(self, *, exclude_task_id: int | None = None) -> int:
        """Return count of distinct active executions, optionally excluding one task ID."""
        ids = [tid for tid in self.active_task_ids() if tid != exclude_task_id]
        if ids:
            return len(ids)
        if self.legacy_turn_task is not None and not self.legacy_turn_task.done():
            return 1
        return 0

    def active_count_for_repo(self, repo_id: int) -> int:
        """Return number of active worker slots currently running for `repo_id`."""
        return sum(1 for slot in self._slots.values() if slot.repo_id == repo_id)

    def has_active_workers(self) -> bool:
        """Return True when at least one worker or legacy task is active."""
        return self.active_count() > 0

    def has_active_turns(self) -> bool:
        """Return True when any agent turn or CI poll asyncio task is running."""
        if self.legacy_turn_task is not None and not self.legacy_turn_task.done():
            return True
        return any(not t.done() for t in self._turn_tasks.values())

    def has_capacity(self, settings: dict[str, str]) -> bool:
        """Return True if another concurrent task can start under the global limit."""
        return self.active_count() < self.global_limit(settings)

    def can_start_in_repo(self, repo: dict[str, Any], settings: dict[str, str]) -> bool:
        """Return True if both global and per-repo concurrency limits allow starting a task."""
        if not self.has_capacity(settings):
            return False
        repo_id = int(repo["id"])
        return self.active_count_for_repo(repo_id) < self.effective_repo_limit(repo, settings)

    def full_repo_ids(self, repos: list[dict[str, Any]], settings: dict[str, str]) -> set[int]:
        """Return repository IDs that are currently at or above their effective concurrency cap."""
        full: set[int] = set()
        for repo in repos:
            rid = int(repo["id"])
            if self.active_count_for_repo(rid) >= self.effective_repo_limit(repo, settings):
                full.add(rid)
        return full

    def is_workdir_active(self, workdir: Path, *, exclude_task_id: int | None = None) -> bool:
        """Return True if any active slot is already operating inside `workdir`."""
        target = workdir.resolve()
        for slot in self._slots.values():
            if exclude_task_id is not None and slot.task_id == exclude_task_id:
                continue
            if slot.workdir is not None and slot.workdir == target:
                return True
        return False

    def is_worker_coroutine(self) -> bool:
        """Return True when called from inside one of the registered worker runner tasks."""
        current = asyncio.current_task()
        if current is None:
            return False
        return any(slot.runner_task is current for slot in self._slots.values())

    def active_runner_tasks(self) -> list[asyncio.Task[None]]:
        """Return all live worker `asyncio.Task` runners."""
        return [
            slot.runner_task
            for slot in self._slots.values()
            if slot.runner_task is not None and not slot.runner_task.done()
        ]

    def latest_manual_task(self) -> asyncio.Task[None] | None:
        """Return the most recently registered live manual runner task, if any."""
        for slot in reversed(list(self._slots.values())):
            if slot.manual and slot.runner_task is not None and not slot.runner_task.done():
                return slot.runner_task
        return None

    def set_turn_task(self, task_id: int, task: asyncio.Task[Any]) -> None:
        """Register the active agent turn or CI poll task for `task_id`."""
        self._turn_tasks[task_id] = task

    def clear_turn_task(self, task_id: int) -> None:
        """Remove the active turn task reference for `task_id`."""
        self._turn_tasks.pop(task_id, None)

    def primary_turn_task(self) -> asyncio.Task[Any] | None:
        """Return the first live per-task turn task, if any."""
        for task in self._turn_tasks.values():
            if not task.done():
                return task
        return None

    def reset_turn_tokens(self, task_id: int) -> None:
        """Reset live token usage tracking for `task_id`."""
        self._turn_tokens[task_id] = TokenUsage().to_dict()

    def set_turn_tokens(self, task_id: int, tokens: dict[str, int]) -> None:
        """Update live token usage tracking for `task_id`."""
        self._turn_tokens[task_id] = dict(tokens)

    def get_turn_tokens(self, task_id: int) -> dict[str, int]:
        """Return a copy of live token usage for `task_id`."""
        toks = self._turn_tokens.get(task_id)
        return dict(toks) if toks is not None else TokenUsage().to_dict()

    def set_activity(self, task_id: int, message: str, ts: str) -> None:
        """Record the latest activity message for an active worker slot."""
        slot = self._slots.get(task_id)
        if slot is not None:
            slot.activity = message
            slot.activity_at = ts

    def is_cancel_requested(self, task_id: int) -> bool:
        """Return True if user cancellation was requested for `task_id`."""
        return task_id in self._cancel_requested or self.legacy_cancel_requested

    def clear_cancel(self, task_id: int) -> None:
        """Clear any prior cancellation flag for `task_id`."""
        self._cancel_requested.discard(task_id)

    def has_any_cancel_requested(self) -> bool:
        """Return True if any cancellation flag is currently set."""
        return self.legacy_cancel_requested or bool(self._cancel_requested)

    def cancel_task(self, task_id: int) -> bool:
        """Request cancellation for a specific task ID."""
        turn_task = self._turn_tasks.get(task_id)
        if turn_task is not None and not turn_task.done():
            self._cancel_requested.add(task_id)
            turn_task.cancel()
            return True
        slot = self._slots.get(task_id)
        if slot is not None and slot.runner_task is not None and not slot.runner_task.done():
            self._cancel_requested.add(task_id)
            slot.runner_task.cancel()
            return True
        return False

    def cancel_all(self) -> list[int]:
        """Request cancellation for all active tasks and any legacy turn task."""
        cancelled: list[int] = []
        seen: set[int] = set()
        for tid in [*self._turn_tasks.keys(), *self._slots.keys()]:
            if tid in seen:
                continue
            seen.add(tid)
            if self.cancel_task(tid):
                cancelled.append(tid)
        if self.legacy_turn_task is not None and not self.legacy_turn_task.done():
            self.legacy_cancel_requested = True
            self.legacy_turn_task.cancel()
            if (
                self.legacy_active_task_id is not None
                and self.legacy_active_task_id not in seen
            ):
                cancelled.append(self.legacy_active_task_id)
        return cancelled

    def has_live_legacy_turn(self) -> bool:
        """Return True if the legacy turn task is set and still running."""
        return self.legacy_turn_task is not None and not self.legacy_turn_task.done()

    async def stop_all(self) -> None:
        """Cancel and await all running worker tasks and turn tasks."""
        for turn_task in list(self._turn_tasks.values()):
            if not turn_task.done():
                turn_task.cancel()
        if self.legacy_turn_task is not None and not self.legacy_turn_task.done():
            self.legacy_turn_task.cancel()
        runners = self.active_runner_tasks()
        for runner in runners:
            runner.cancel()
        for runner in runners:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await runner
        self._slots.clear()
        self._turn_tasks.clear()
        self._turn_tokens.clear()
        self._cancel_requested.clear()

    def repo_git_lock(self, repo_path: Path) -> asyncio.Lock:
        """Return a per-repository asyncio lock keyed by resolved path."""
        key = repo_path.resolve()
        lock = self._repo_git_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._repo_git_locks[key] = lock
        return lock

    def concurrency_summary(self, settings: dict[str, str]) -> dict[str, Any]:
        """Return concurrency telemetry for dashboard snapshots."""
        by_repo: dict[str, int] = {}
        for slot in self._slots.values():
            key = str(slot.repo_id)
            by_repo[key] = by_repo.get(key, 0) + 1
        return {
            "active_count": self.active_count(),
            "max_concurrent_tasks": self.global_limit(settings),
            "by_repo": by_repo,
        }
