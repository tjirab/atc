"""Scheduler loop, quota gating, repository polling, and round-robin task selection."""

from __future__ import annotations

import asyncio
import contextlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from atc.agents import QuotaReport, seconds_until_reset
from atc.events import send_desktop_notification, utc_iso
from atc.providers import TaskProviderError

if TYPE_CHECKING:
    from atc.coordinator import Coordinator


class Scheduler:
    """Owns the background polling loop, quota gating, and round-robin task pickup."""

    def __init__(self, coord: Coordinator) -> None:
        self._coord = coord
        self.rr_index: int = 0
        self.last_quota_refresh: float = 0.0
        self._quota_lock = asyncio.Lock()
        self._inflight_quota: dict[
            tuple[str, str], asyncio.Task[tuple[QuotaReport | None, bool]]
        ] = {}
        self._quota_blocked_until: dict[tuple[str, str], tuple[float, str]] = {}
        self._quota_notified: set[tuple[str, str]] = set()
        self._weekly_notified: bool = False

    def clear_quota_backoff(self) -> None:
        """Reset cached quota backoff windows and deduplication flags."""
        self._quota_blocked_until.clear()
        self._quota_notified.clear()
        self._weekly_notified = False

    def _resolve_quota_key(
        self, agent_name: str | None = None, quota_group: str | None = None
    ) -> tuple[str, str]:
        settings = self._coord.db.get_settings()
        target_agent_name = agent_name or settings.get("default_agent") or "agy"
        group_name = quota_group or settings.get("quota_group") or "Gemini Models"
        return target_agent_name, group_name

    def _is_quota_key_blocked(self, key: tuple[str, str]) -> bool:
        entry = self._quota_blocked_until.get(key)
        if entry is None:
            return False
        deadline, _ = entry
        if asyncio.get_running_loop().time() < deadline:
            return True
        self._quota_blocked_until.pop(key, None)
        self._quota_notified.discard(key)
        return False

    async def refresh_models(self) -> None:
        """Discover available models for each installed agent provider."""
        for info in self._coord.agents.list_providers():
            name = info["name"]
            agent = self._coord.agents.get(name)
            if not agent.is_available():
                self._coord.agent_models.setdefault(name, [])
                continue
            try:
                self._coord.agent_models[name] = await agent.list_models()
            except Exception as exc:
                self._coord._record_log(
                    f"Model discovery failed for {name}: {exc}", update_activity=False
                )

    async def _do_fetch_quota(
        self, target_agent_name: str, group_name: str
    ) -> tuple[QuotaReport | None, bool]:
        try:
            agent = self._coord.agents.get(target_agent_name)
            report = await agent.fetch_quota(group_name)
            if report is None:
                self._coord.quota_error = None
                return None, False
            self._coord.quota_report = report
            self._coord.quota_error = None
            self.last_quota_refresh = asyncio.get_running_loop().time()
            return report, True
        except Exception as exc:
            self._coord.quota_error = str(exc)
            return None, True

    async def refresh_quota(
        self,
        agent_name: str | None = None,
        quota_group: str | None = None,
    ) -> tuple[QuotaReport | None, bool]:
        """Refresh quota with single-flight deduplication per `(agent, quota_group)`.

        Returns `(report, supports_quota)`. When `supports_quota` is False, callers
        should skip quota gating rather than treating `report is None` as an error.
        """
        key = self._resolve_quota_key(agent_name, quota_group)
        existing = self._inflight_quota.get(key)
        if existing is not None and not existing.done():
            return await asyncio.shield(existing)
        fetch_task = asyncio.create_task(self._do_fetch_quota(key[0], key[1]))
        self._inflight_quota[key] = fetch_task
        try:
            return await asyncio.shield(fetch_task)
        finally:
            if self._inflight_quota.get(key) is fetch_task:
                self._inflight_quota.pop(key, None)

    async def poll_repo(self, repo: dict[str, Any]) -> list[dict[str, Any]]:
        """Poll open review counts and queued items across all configured task providers."""
        repo_path = Path(repo["path"])
        open_prs = 0
        serialized: list[dict[str, Any]] = []
        for provider in self._coord.resolve_task_providers(repo):
            open_prs += await provider.count_open_reviews(repo_path)
            items = await provider.list_queued_items(repo_path, repo["queue_label"], limit=20)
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
        self._coord.db.update_repo_poll_stats(repo["id"], open_prs, len(serialized))
        self._coord.repo_queues[str(repo["id"])] = serialized
        self._coord.last_poll_at = utc_iso()
        try:
            await self._coord._worktree_cleaner.cleanup_repo_if_enabled(repo)
        except Exception as exc:
            self._coord._record_log(
                f"Worktree cleanup failed for {repo['name']}: {exc}",
                update_activity=False,
            )
        return serialized

    def idle_activity_message(self) -> str:
        """Return the idle status message reflecting whether any repositories are enabled."""
        enabled_repos = [r for r in self._coord.db.list_repos() if r["enabled"]]
        return (
            "Idle — waiting for next poll."
            if enabled_repos
            else "Idle — no enabled repositories."
        )

    async def refresh_now(self) -> dict[str, Any]:
        """Refresh models, quota, and poll all enabled repositories immediately."""
        self.clear_quota_backoff()
        was_idle = not self._coord._workers.has_active_workers()
        prev_activity = self._coord.current_activity
        prev_activity_at = self._coord.current_activity_at
        if was_idle:
            self._coord._set_activity("Refreshing quota and repositories...")
            self._coord._broadcast_state()
        await self._coord.refresh_models()
        await self._coord.refresh_quota()
        for repo in self._coord.db.list_repos():
            if not repo["enabled"]:
                continue
            try:
                await self._coord.poll_repo(repo)
            except Exception as exc:
                self._coord._record_log(
                    f"Poll failed for {repo['name']}: {exc}",
                    update_activity=False,
                )
        self._coord.last_poll_at = utc_iso()
        if was_idle and not self._coord._workers.has_active_workers():
            if not self._coord._is_enabled() and self._coord.engine_state != "weekly_paused":
                self._coord._set_activity("Coordinator paused.")
            elif self._coord.engine_state == "idle":
                self._coord._set_activity(self._coord._idle_activity_message())
            else:
                self._coord.current_activity = prev_activity
                self._coord.current_activity_at = prev_activity_at
        self._coord._wake_event.set()
        self._coord._broadcast_state()
        return self._coord.snapshot()

    async def sleep_wakeable(self, seconds: float) -> None:
        """Sleep up to `seconds`, waking early when the coordinator wake event is set."""
        self._coord._wake_event.clear()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._coord._wake_event.wait(), timeout=max(0.5, seconds))

    async def _wait_for_workers_or_wake(self, timeout: float) -> None:
        """Wait until any active worker finishes, wake event fires, or `timeout` elapses."""
        runner_tasks = self._coord._workers.active_runner_tasks()
        if not runner_tasks:
            await self._coord._sleep_wakeable(timeout)
            return
        self._coord._wake_event.clear()
        wake_task = asyncio.create_task(self._coord._wake_event.wait())
        try:
            await asyncio.wait(
                {*runner_tasks, wake_task},
                timeout=max(0.5, timeout),
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if not wake_task.done():
                wake_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await wake_task

    async def run_loop(self) -> None:
        """Main background scheduler loop dispatching concurrent isolated workers."""
        while not self._coord._stop_requested:
            try:
                now = asyncio.get_running_loop().time()
                if now - self.last_quota_refresh >= 60.0 or self._coord.quota_report is None:
                    await self._coord.refresh_quota()
                    self._coord._broadcast_state()

                if not self._coord._is_enabled():
                    if (
                        self._coord._workers.has_active_workers()
                        or self._coord._workers.has_active_turns()
                    ):
                        await self._wait_for_workers_or_wake(1.0)
                        continue
                    self._coord.next_poll_at = None
                    if self._coord.engine_state != "weekly_paused":
                        self._coord.engine_state = "paused"
                        self._coord._set_activity("Coordinator paused.")
                    self._coord.quota_wait_until = None
                    self._coord._broadcast_state()
                    await self._coord._sleep_wakeable(60.0)
                    continue

                if self._coord._is_busy():
                    wait_sec = 15.0 if self._coord._workers.active_runner_tasks() else 1.0
                    await self._wait_for_workers_or_wake(wait_sec)
                    continue

                if not await self._coord._ensure_quota_ready():
                    continue

                self._coord.next_poll_at = None
                if not self._coord._workers.has_active_workers():
                    self._coord._set_activity("Checking repositories for queued work...")
                    self._coord._broadcast_state()

                task = await self._coord._select_next_task()
                if task is not None and (
                    self._coord._is_busy() or self._coord.is_task_active(int(task["id"]))
                ):
                    await self._wait_for_workers_or_wake(1.0)
                    continue
                if task is None:
                    poll_sec = max(
                        15, int(self._coord.db.get_settings().get("poll_interval_sec") or 300)
                    )
                    self._coord.next_poll_at = (
                        datetime.now(UTC) + timedelta(seconds=poll_sec)
                    ).strftime("%Y-%m-%dT%H:%M:%SZ")
                    if not self._coord._workers.has_active_workers():
                        self._coord.engine_state = "idle"
                        self._coord._set_activity(self._coord._idle_activity_message())
                        self._coord._broadcast_state()
                        await self._coord._sleep_wakeable(float(poll_sec))
                    else:
                        self._coord._broadcast_state()
                        await self._wait_for_workers_or_wake(float(poll_sec))
                    self._coord.next_poll_at = None
                    continue

                self._coord.next_poll_at = None
                self._coord._spawn_task(task)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self._coord.next_poll_at = (datetime.now(UTC) + timedelta(seconds=15)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )
                self._coord._record_log(f"Coordinator loop error: {exc}")
                self._coord._broadcast_state()
                await self._coord._sleep_wakeable(15.0)
                self._coord.next_poll_at = None

    async def ensure_quota_ready(
        self, agent_name: str | None = None, quota_group: str | None = None
    ) -> bool:
        """Gate execution against weekly and 5h quota floors safely across concurrent workers."""
        settings = self._coord.db.get_settings()
        min_weekly = int(settings.get("min_weekly_pct") or 15)
        min_5h = int(settings.get("min_5h_pct") or 20)
        key = self._resolve_quota_key(agent_name, quota_group)
        is_worker = self._coord._workers.is_worker_coroutine()
        sleep_secs: float | None = None
        clear_after_sleep = False

        async with self._quota_lock:
            existing = self._quota_blocked_until.get(key)
            if existing is not None:
                deadline, wake_at = existing
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining > 0:
                    if is_worker:
                        return False
                    self._coord.quota_wait_until = wake_at
                    sleep_secs = remaining
                    clear_after_sleep = True
                else:
                    self._quota_blocked_until.pop(key, None)
                    self._quota_notified.discard(key)

            if sleep_secs is None:
                report, supports_quota = await self._coord.refresh_quota(agent_name, quota_group)
                if not supports_quota:
                    return True

                if report is None:
                    self._coord.next_poll_at = None
                    self._coord._record_log(
                        f"Quota check failed ({self._coord.quota_error}); backing off 60s."
                    )
                    self._coord.engine_state = "waiting_quota"
                    self._coord._broadcast_state()
                    if is_worker:
                        self._coord._wake_event.set()
                        return False
                    sleep_secs = 60.0
                elif report.weekly_pct < min_weekly:
                    self._coord.next_poll_at = None
                    self._coord.db.set_setting("runner_enabled", "false")
                    self._coord.engine_state = "weekly_paused"
                    self._coord.quota_wait_until = report.weekly_reset
                    if not self._weekly_notified:
                        self._weekly_notified = True
                        msg = (
                            f"Weekly quota at {report.weekly_pct}% (< {min_weekly}% floor). "
                            "Coordinator paused cleanly "
                            f"(resets {report.weekly_reset or 'unknown'})."
                        )
                        self._coord._record_log(msg)
                        send_desktop_notification("atc paused", msg)
                    self._coord._broadcast_state()
                    self._coord._wake_event.set()
                    return False
                elif report.five_h_pct < min_5h:
                    self._coord.next_poll_at = None
                    wait_secs = max(60, seconds_until_reset(report.five_h_reset) + 75)
                    wake_at = (datetime.now(UTC) + timedelta(seconds=wait_secs)).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    )
                    self._quota_blocked_until[key] = (
                        asyncio.get_running_loop().time() + wait_secs,
                        wake_at,
                    )
                    self._coord.engine_state = "waiting_quota"
                    self._coord.quota_wait_until = wake_at
                    if key not in self._quota_notified:
                        self._quota_notified.add(key)
                        self._coord._record_log(
                            f"5h quota at {report.five_h_pct}% (< {min_5h}% floor); "
                            f"waiting {wait_secs}s until {wake_at}."
                        )
                        send_desktop_notification(
                            "atc waiting for 5h quota",
                            f"5h quota at {report.five_h_pct}%. Sleeping {wait_secs // 60}m.",
                        )
                    self._coord._broadcast_state()
                    if is_worker:
                        self._coord._wake_event.set()
                        return False
                    sleep_secs = float(wait_secs)
                    clear_after_sleep = True
                else:
                    self._quota_blocked_until.pop(key, None)
                    self._quota_notified.discard(key)
                    self._weekly_notified = False
                    if not self._quota_blocked_until:
                        self._coord.quota_wait_until = None
                    return True

        await self._coord._sleep_wakeable(sleep_secs)
        if clear_after_sleep:
            async with self._quota_lock:
                entry = self._quota_blocked_until.get(key)
                if entry is not None and asyncio.get_running_loop().time() >= entry[0]:
                    self._quota_blocked_until.pop(key, None)
                    self._quota_notified.discard(key)
                    if (
                        not self._quota_blocked_until
                        and self._coord.engine_state != "weekly_paused"
                    ):
                        self._coord.quota_wait_until = None
        return False

    def _blocked_repo_ids(self, repos: list[dict[str, Any]], settings: dict[str, str]) -> set[int]:
        if not self._quota_blocked_until:
            return set()
        blocked: set[int] = set()
        for repo in repos:
            agent_name = repo.get("agent_provider") or settings.get("default_agent") or "agy"
            qgroup = self._coord.resolve_quota_group(repo, is_review=False)
            if self._is_quota_key_blocked((str(agent_name), str(qgroup))):
                blocked.add(int(repo["id"]))
        return blocked

    def _active_pre_pr_count_for_repo(self, repo_id: int) -> int:
        count = 0
        for slot in self._coord._workers.active_slots():
            if slot.repo_id != repo_id or slot.kind != "task":
                continue
            task = self._coord.db.get_task(slot.task_id)
            if task and int(task.get("pr_number") or 0) <= 0:
                count += 1
        return count

    async def select_next_task(self) -> dict[str, Any] | None:
        """Select resumable task, manually queued task, or round-robin provider work item."""
        settings = self._coord.db.get_settings()
        repos = [r for r in self._coord.db.list_repos() if r["enabled"]]
        active_ids = self._coord._workers.active_task_ids()
        excl_repo_ids = self._coord._workers.full_repo_ids(repos, settings) | (
            self._blocked_repo_ids(repos, settings)
        )
        excl_kwargs: dict[str, Any] = {}
        if active_ids:
            excl_kwargs["exclude_task_ids"] = active_ids
        if excl_repo_ids:
            excl_kwargs["exclude_repo_ids"] = excl_repo_ids

        resumable = self._coord.db.find_resumable_task(**excl_kwargs)
        if resumable:
            return resumable

        queued = self._coord.db.find_queued_task(**excl_kwargs)
        if queued:
            return queued

        if not repos:
            self._coord.last_poll_at = utc_iso()
            return None

        count = len(repos)
        start_idx = self.rr_index % count
        for offset in range(count):
            idx = (start_idx + offset) % count
            repo = repos[idx]
            if int(repo["id"]) in excl_repo_ids:
                continue
            if not self._coord._workers.has_active_workers():
                self._coord._set_activity(f"Polling {repo['name']}...")
                self._coord._broadcast_state()
            try:
                issues = await self._coord.poll_repo(repo)
            except (TaskProviderError, KeyError) as exc:
                self._coord._record_log(f"Provider poll failed for {repo['name']}: {exc}")
                continue

            fresh_repo = self._coord.db.get_repo(repo["id"]) or repo
            max_prs = int(fresh_repo["max_open_prs"])
            in_flight_pre_pr = self._active_pre_pr_count_for_repo(int(repo["id"]))
            effective_prs = int(fresh_repo["open_prs_count"]) + in_flight_pre_pr
            if max_prs > 0 and effective_prs >= max_prs:
                self._coord._record_log(
                    f"Skipping {repo['name']}: open PRs "
                    f"({fresh_repo['open_prs_count']}/{max_prs}) reached cap."
                )
                continue

            for issue in issues:
                issue_num = int(issue["number"])
                if self._coord.db.has_active_task_for_issue(repo["id"], issue_num):
                    continue
                self.rr_index = (idx + 1) % count
                task = self._coord.db.create_task(
                    repo["id"],
                    issue_num,
                    source_provider=str(issue.get("provider") or repo["task_provider"]),
                    issue_title=issue.get("title", ""),
                    issue_url=issue.get("url", ""),
                    status="queued",
                    phase="implement",
                    stage="triage",
                    round_num=1,
                    max_rounds=int(fresh_repo["max_rounds"]),
                )
                self._coord._record_log(
                    f"Picked up {repo['name']}#{issue_num} ({task['source_provider']}): "
                    f"{task['issue_title']}",
                    task_id=task["id"],
                )
                return task

        self.rr_index = (start_idx + 1) % count
        self._coord.last_poll_at = utc_iso()
        return None
