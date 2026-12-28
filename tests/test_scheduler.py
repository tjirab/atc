"""Unit tests for `atc.scheduler` (polling, quota gating, loop guards, round-robin pickup)."""

from __future__ import annotations

from pathlib import Path

import pytest

from atc.agents import (
    AgentRegistry,
    AgentTurnRequest,
    AgentTurnResult,
    EventCallback,
    QuotaBucket,
    QuotaGroup,
    QuotaReport,
)
from atc.coordinator import Coordinator
from atc.db import Database
from atc.providers import TaskProviderError, TaskProviderRegistry, WorkItem
from atc.scheduler import Scheduler


class _UnavailableAgent:
    name = "codex"
    display_name = "Codex"

    def is_available(self) -> bool:
        return False

    async def list_models(self) -> list[dict[str, str]]:
        raise AssertionError("Should not be called when unavailable")

    async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
        return None

    async def run_turn(
        self, request: AgentTurnRequest, on_event: EventCallback | None = None
    ) -> AgentTurnResult:
        raise AssertionError("unused")


class _StubProvider:
    name = "github"
    display_name = "Stub"

    def __init__(self, queued: list[WorkItem] | None = None, open_prs: int = 0) -> None:
        self.queued = queued or []
        self.open_prs = open_prs

    async def validate_workspace(self, path: str | Path) -> Path:
        return Path(path).resolve()

    async def count_open_reviews(self, workspace: Path) -> int:
        return self.open_prs

    async def list_queued_items(
        self, workspace: Path, queue_filter: str, limit: int = 20
    ) -> list[WorkItem]:
        return list(self.queued)

    async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
        return WorkItem(id=item_id, title=f"Issue {item_id}", url="")

    async def transition_item(
        self, workspace: Path, item_id: str, remove_tag: str | None, add_tag: str | None
    ) -> None:
        return None

    async def mark_review_ready(self, workspace: Path, review_id: str) -> None:
        return None

    async def post_comment(
        self, workspace: Path, target_kind: str, target_id: str, body: str
    ) -> None:
        return None

    async def init_tags(self, workspace: Path, tags: dict[str, tuple[str, str]]) -> None:
        return None


def _make_coord(
    tmp_path: Path, provider: _StubProvider | None = None
) -> tuple[Database, Coordinator]:
    db = Database(tmp_path / "atc.db")
    agent_reg = AgentRegistry(load_builtins=False, load_entry_points=False)
    agent_reg.register(_UnavailableAgent())
    tp_reg = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    if provider is not None:
        tp_reg.register(provider)
    coord = Coordinator(db, agents=agent_reg, task_providers=tp_reg)
    return db, coord


async def test_refresh_models_skips_unavailable_agent(tmp_path: Path) -> None:
    _, coord = _make_coord(tmp_path, _StubProvider())
    sched = Scheduler(coord)
    await sched.refresh_models()
    assert coord.agent_models["codex"] == []


async def test_run_loop_busy_guards_before_and_after_select(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, coord = _make_coord(tmp_path, _StubProvider())
    db.set_setting("runner_enabled", "true")
    coord.quota_report = None
    sleeps: list[float] = []

    async def fake_refresh_quota(
        agent_name: str | None = None, quota_group: str | None = None
    ) -> tuple[QuotaReport | None, bool]:
        coord._scheduler.last_quota_refresh = 999999999.0
        return None, False

    async def fake_ensure_quota_ready(
        agent_name: str | None = None, quota_group: str | None = None
    ) -> bool:
        return True

    async def fake_select() -> dict[str, object] | None:
        coord.active_task_id = 42
        return {"id": 42}

    iteration = [0]

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        iteration[0] += 1
        if iteration[0] == 1:
            # First sleep came from busy guard before enabled check -> clear to reach post-select
            coord.active_task_id = None
        else:
            coord._stop_requested = True

    monkeypatch.setattr(coord, "refresh_quota", fake_refresh_quota)
    monkeypatch.setattr(coord, "_ensure_quota_ready", fake_ensure_quota_ready)
    monkeypatch.setattr(coord, "_select_next_task", fake_select)
    monkeypatch.setattr(coord, "_sleep_wakeable", fake_sleep)

    coord.active_task_id = 1
    await Scheduler(coord).run_loop()
    assert sleeps == [1.0, 1.0]


async def test_run_loop_paused_and_quota_not_ready_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, coord = _make_coord(tmp_path, _StubProvider())
    db.set_setting("runner_enabled", "false")
    coord._scheduler.last_quota_refresh = 999999999.0
    coord.quota_report = None

    async def fake_refresh_quota(
        agent_name: str | None = None, quota_group: str | None = None
    ) -> tuple[QuotaReport | None, bool]:
        coord._scheduler.last_quota_refresh = 999999999.0
        return None, False

    step = [0]

    async def fake_sleep(seconds: float) -> None:
        step[0] += 1
        db.set_setting("runner_enabled", "true")

    async def fake_ensure_quota_ready(
        agent_name: str | None = None, quota_group: str | None = None
    ) -> bool:
        coord._stop_requested = True
        return False

    monkeypatch.setattr(coord, "refresh_quota", fake_refresh_quota)
    monkeypatch.setattr(coord, "_sleep_wakeable", fake_sleep)
    monkeypatch.setattr(coord, "_ensure_quota_ready", fake_ensure_quota_ready)

    await Scheduler(coord).run_loop()
    assert step[0] == 1


async def test_select_next_task_edge_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _StubProvider(
        queued=[
            WorkItem(id="10", title="Already active", url=""),
            WorkItem(id="11", title="Fresh item", url="https://example.com/11"),
        ]
    )
    db, coord = _make_coord(tmp_path, provider)
    repo1_dir = tmp_path / "r1"
    repo2_dir = tmp_path / "r2"
    repo3_dir = tmp_path / "r3"
    for d in (repo1_dir, repo2_dir, repo3_dir):
        d.mkdir()
    r1 = db.add_repo("r1", str(repo1_dir), task_provider="github", max_open_prs=1)
    r2 = db.add_repo("r2", str(repo2_dir), task_provider="github", max_open_prs=1)
    r3 = db.add_repo("r3", str(repo3_dir), task_provider="github", max_open_prs=5)

    # 1) Resumable task returned first
    resumable = db.create_task(r1["id"], 1, status="reviewing", phase="review")
    picked = await coord._select_next_task()
    assert picked is not None and picked["id"] == resumable["id"]

    # 2) Queued task returned next
    db.update_task(resumable["id"], status="done", phase="done")
    queued = db.create_task(r1["id"], 2, status="queued", phase="implement")
    picked2 = await coord._select_next_task()
    assert picked2 is not None and picked2["id"] == queued["id"]

    # 3) Poll error on r1, PR cap reached on r2, active issue skipped on r3, picks #11
    db.update_task(queued["id"], status="done", phase="done")
    db.create_task(r3["id"], 10, status="implementing", phase="implement")
    orig_find_resumable = db.find_resumable_task
    monkeypatch.setattr(db, "find_resumable_task", lambda: None)

    async def scripted_poll(repo: dict[str, object]) -> list[dict[str, object]]:
        if repo["id"] == r1["id"]:
            raise TaskProviderError("boom")
        if repo["id"] == r2["id"]:
            db.update_repo_poll_stats(r2["id"], 1, 1)
            return [{"number": 99, "title": "capped", "url": "", "provider": "github"}]
        return [
            {"number": 10, "title": "active", "url": "", "provider": "github"},
            {"number": 11, "title": "pick me", "url": "", "provider": "github"},
        ]

    monkeypatch.setattr(coord, "poll_repo", scripted_poll)
    picked3 = await coord._select_next_task()
    assert picked3 is not None
    assert picked3["repo_id"] == r3["id"]
    assert picked3["issue_number"] == 11
    assert any("Provider poll failed for r1" in e["message"] for e in coord.bus.history())
    assert any("open PRs (1/1) reached cap" in e["message"] for e in coord.bus.history())

    # 4) All issues already active -> returns None and advances round-robin index
    db.update_task(picked3["id"], status="done", phase="done")
    db.create_task(r3["id"], 11, status="reviewing", phase="review")
    assert await coord._select_next_task() is None
    monkeypatch.setattr(db, "find_resumable_task", orig_find_resumable)


async def test_polling_emits_lightweight_activity_without_snapshot_broadcasts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    db, coord = _make_coord(tmp_path, _StubProvider(queued=[]))
    db.set_setting("runner_enabled", "true")
    for name in ("r1", "r2", "r3"):
        d = tmp_path / name
        d.mkdir()
        db.add_repo(name, str(d), task_provider="github")

    snapshot_calls = 0
    orig_snapshot = coord.snapshot

    def counting_snapshot(*, include_events: bool = True) -> dict[str, object]:
        nonlocal snapshot_calls
        snapshot_calls += 1
        return orig_snapshot(include_events=include_events)

    monkeypatch.setattr(coord, "snapshot", counting_snapshot)

    sub = coord.bus.subscribe()
    try:
        picked = await coord._select_next_task()
        assert picked is None
        assert snapshot_calls == 0
        assert coord.bus.history() == []

        seen: list[dict[str, object]] = []
        while not sub.empty():
            seen.append(sub.get_nowait())
        assert [e["type"] for e in seen] == ["activity", "activity", "activity"]
        assert [e["message"] for e in seen] == [
            "Polling r1...",
            "Polling r2...",
            "Polling r3...",
        ]
        assert all(e["is_current"] is True and e["task_id"] is None for e in seen)

        sched = Scheduler(coord)
        coord._scheduler = sched
        sched.last_quota_refresh = asyncio.get_running_loop().time()
        coord.quota_report = QuotaReport(
            selected_group="Gemini Models",
            fetched_at="2026-12-28T19:00:00Z",
            groups=[
                QuotaGroup(
                    name="Gemini Models",
                    description="Gemini",
                    buckets=[
                        QuotaBucket("w", "Weekly", "weekly", 0.9, "2026-12-30T16:00:00Z"),
                        QuotaBucket("5h", "5h", "5h", 0.9, "2026-12-28T22:00:00Z"),
                    ],
                )
            ],
        )

        async def fake_ensure_quota_ready(
            agent_name: str | None = None, quota_group: str | None = None
        ) -> bool:
            return True

        async def fake_sleep(seconds: float) -> None:
            coord._stop_requested = True

        monkeypatch.setattr(coord, "_ensure_quota_ready", fake_ensure_quota_ready)
        monkeypatch.setattr(coord, "_sleep_wakeable", fake_sleep)

        await sched.run_loop()
        assert snapshot_calls == 1

        loop_events: list[dict[str, object]] = []
        while not sub.empty():
            loop_events.append(sub.get_nowait())
        activity_msgs = [e["message"] for e in loop_events if e["type"] == "activity"]
        assert "Checking repositories for queued work..." in activity_msgs
        for name in ("r1", "r2", "r3"):
            assert f"Polling {name}..." in activity_msgs
        state_events = [e for e in loop_events if e["type"] == "state"]
        assert len(state_events) == 1
        snap = state_events[0]["snapshot"]
        assert isinstance(snap, dict)
        assert "events" not in snap
    finally:
        coord.bus.unsubscribe(sub)


async def test_refresh_now_emits_activity_before_single_final_broadcast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, coord = _make_coord(tmp_path, _StubProvider(queued=[]))
    for name in ("r1", "r2"):
        d = tmp_path / name
        d.mkdir()
        db.add_repo(name, str(d), task_provider="github")

    snapshot_calls = 0
    orig_snapshot = coord.snapshot

    def counting_snapshot(*, include_events: bool = True) -> dict[str, object]:
        nonlocal snapshot_calls
        snapshot_calls += 1
        return orig_snapshot(include_events=include_events)

    monkeypatch.setattr(coord, "snapshot", counting_snapshot)

    sub = coord.bus.subscribe()
    try:
        result = await coord.refresh_now()
        # One snapshot for the single SSE broadcast, one for the returned dict.
        assert snapshot_calls == 2
        assert "events" in result

        seen: list[dict[str, object]] = []
        while not sub.empty():
            seen.append(sub.get_nowait())
        assert seen[0]["type"] == "activity"
        assert seen[0]["message"] == "Refreshing quota and repositories..."
        assert seen[0]["is_current"] is True

        state_events = [e for e in seen if e["type"] == "state"]
        assert len(state_events) == 1
        snap = state_events[0]["snapshot"]
        assert isinstance(snap, dict)
        assert "events" not in snap
    finally:
        coord.bus.unsubscribe(sub)
