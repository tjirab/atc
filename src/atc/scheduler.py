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

    async def refresh_quota(
        self,
        agent_name: str | None = None,
        quota_group: str | None = None,
    ) -> tuple[QuotaReport | None, bool]:
        """Refresh quota from the specified or default agent.

        Returns `(report, supports_quota)`. When `supports_quota` is False, callers
        should skip quota gating rather than treating `report is None` as an error.
        """
        settings = self._coord.db.get_settings()
        target_agent_name = agent_name or settings.get("default_agent") or "agy"
        group_name = quota_group or settings.get("quota_group") or "Gemini Models"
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
        was_idle = self._coord.active_task_id is None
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
        if was_idle and self._coord.active_task_id is None:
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

    async def run_loop(self) -> None:
        """Main background scheduler loop."""
        while not self._coord._stop_requested:
            try:
                now = asyncio.get_running_loop().time()
                if now - self.last_quota_refresh >= 60.0 or self._coord.quota_report is None:
                    await self._coord.refresh_quota()
                    self._coord._broadcast_state()

                if self._coord._is_busy():
                    await self._coord._sleep_wakeable(1.0)
                    continue

                if not self._coord._is_enabled():
                    self._coord.next_poll_at = None
                    if self._coord.engine_state != "weekly_paused":
                        self._coord.engine_state = "paused"
                        self._coord._set_activity("Coordinator paused.")
                    self._coord.quota_wait_until = None
                    self._coord._broadcast_state()
                    await self._coord._sleep_wakeable(60.0)
                    continue

                if not await self._coord._ensure_quota_ready():
                    continue

                self._coord.next_poll_at = None
                self._coord._set_activity("Checking repositories for queued work...")
                self._coord._broadcast_state()

                task = await self._coord._select_next_task()
                if self._coord._is_busy():
                    await self._coord._sleep_wakeable(1.0)
                    continue
                if task is None:
                    self._coord.engine_state = "idle"
                    poll_sec = max(
                        15, int(self._coord.db.get_settings().get("poll_interval_sec") or 300)
                    )
                    self._coord.next_poll_at = (
                        datetime.now(UTC) + timedelta(seconds=poll_sec)
                    ).strftime("%Y-%m-%dT%H:%M:%SZ")
                    self._coord._set_activity(self._coord._idle_activity_message())
                    self._coord._broadcast_state()
                    await self._coord._sleep_wakeable(float(poll_sec))
                    self._coord.next_poll_at = None
                    continue

                self._coord.next_poll_at = None
                await self._coord._execute_task(task)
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
        """Gate execution against weekly and 5h quota floors when the agent supports quotas."""
        settings = self._coord.db.get_settings()
        min_weekly = int(settings.get("min_weekly_pct") or 15)
        min_5h = int(settings.get("min_5h_pct") or 20)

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
            await self._coord._sleep_wakeable(60.0)
            return False

        if report.weekly_pct < min_weekly:
            self._coord.next_poll_at = None
            self._coord.db.set_setting("runner_enabled", "false")
            self._coord.engine_state = "weekly_paused"
            self._coord.quota_wait_until = report.weekly_reset
            msg = (
                f"Weekly quota at {report.weekly_pct}% (< {min_weekly}% floor). "
                f"Coordinator paused cleanly (resets {report.weekly_reset or 'unknown'})."
            )
            self._coord._record_log(msg)
            send_desktop_notification("atc paused", msg)
            self._coord._broadcast_state()
            return False

        if report.five_h_pct < min_5h:
            self._coord.next_poll_at = None
            wait_secs = max(60, seconds_until_reset(report.five_h_reset) + 75)
            wake_at = (datetime.now(UTC) + timedelta(seconds=wait_secs)).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            self._coord.engine_state = "waiting_quota"
            self._coord.quota_wait_until = wake_at
            self._coord._record_log(
                f"5h quota at {report.five_h_pct}% (< {min_5h}% floor); "
                f"waiting {wait_secs}s until {wake_at}."
            )
            send_desktop_notification(
                "atc waiting for 5h quota",
                f"5h quota at {report.five_h_pct}%. Sleeping {wait_secs // 60}m.",
            )
            self._coord._broadcast_state()
            await self._coord._sleep_wakeable(float(wait_secs))
            self._coord.quota_wait_until = None
            return False

        self._coord.quota_wait_until = None
        return True

    async def select_next_task(self) -> dict[str, Any] | None:
        """Select resumable task, manually queued task, or round-robin provider work item."""
        resumable = self._coord.db.find_resumable_task()
        if resumable:
            return resumable

        queued = self._coord.db.find_queued_task()
        if queued:
            return queued

        repos = [r for r in self._coord.db.list_repos() if r["enabled"]]
        if not repos:
            self._coord.last_poll_at = utc_iso()
            return None

        count = len(repos)
        start_idx = self.rr_index % count
        for offset in range(count):
            idx = (start_idx + offset) % count
            repo = repos[idx]
            self._coord._set_activity(f"Polling {repo['name']}...")
            self._coord._broadcast_state()
            try:
                issues = await self._coord.poll_repo(repo)
            except (TaskProviderError, KeyError) as exc:
                self._coord._record_log(f"Provider poll failed for {repo['name']}: {exc}")
                continue

            fresh_repo = self._coord.db.get_repo(repo["id"]) or repo
            max_prs = int(fresh_repo["max_open_prs"])
            if max_prs > 0 and int(fresh_repo["open_prs_count"]) >= max_prs:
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
