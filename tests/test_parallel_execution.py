"""Tests for parallel multi-repo/multi-task execution, quota coordination, and WorkerPool."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from atc import cli
from atc.agents import (
    AgentRegistry,
    AgentTurnRequest,
    AgentTurnResult,
    EventCallback,
    QuotaBucket,
    QuotaGroup,
    QuotaReport,
    TokenUsage,
)
from atc.coordinator import Coordinator
from atc.db import Database
from atc.events import CoordinatorConflictError
from atc.providers import TaskProviderRegistry, WorkItem
from atc.workers import WorkerPool, parse_positive_int
from atc.worktree_cleanup import WorktreeCleaner


def _make_quota(*, five_h: float = 0.9, weekly: float = 0.9) -> QuotaReport:
    return QuotaReport(
        selected_group="Gemini Models",
        fetched_at="2026-12-27T20:00:00Z",
        groups=[
            QuotaGroup(
                name="Gemini Models",
                description="Gemini",
                buckets=[
                    QuotaBucket(
                        id="5h",
                        name="5h",
                        window="5h",
                        remaining_fraction=five_h,
                        reset_time="2026-12-28T05:00:00Z",
                    ),
                    QuotaBucket(
                        id="weekly",
                        name="weekly",
                        window="weekly",
                        remaining_fraction=weekly,
                        reset_time="2027-01-03T00:00:00Z",
                    ),
                ],
            )
        ],
    )


def _ok_impl_result(wt: Path, pr_num: int, conv_id: str) -> AgentTurnResult:
    return AgentTurnResult(
        status="SUCCESS",
        conversation_id=conv_id,
        structured_output={
            "status": "done",
            "pr_number": pr_num,
            "pr_url": f"https://github.com/o/r/pull/{pr_num}",
            "branch": f"feat/{pr_num}",
            "worktree_dir": str(wt),
            "summary": f"Implemented {pr_num}",
        },
        response_text="",
        usage=TokenUsage(10, 5, 0, 0, 15),
        duration_seconds=0.1,
        num_turns=1,
    )


def _ok_review_result(conv_id: str) -> AgentTurnResult:
    return AgentTurnResult(
        status="SUCCESS",
        conversation_id=conv_id,
        structured_output={
            "verdict": "APPROVE",
            "blocking_issues": [],
            "non_blocking_issues": [],
            "summary": "Looks good",
        },
        response_text="",
        usage=TokenUsage(8, 4, 0, 0, 12),
        duration_seconds=0.1,
        num_turns=1,
    )


class _StubProvider:
    name = "github"
    display_name = "Stub GitHub"

    def __init__(self, queues: dict[str, list[WorkItem]] | None = None) -> None:
        self.queues = queues or {}

    async def validate_workspace(self, path: str | Path) -> Path:
        return Path(path).resolve()

    async def count_open_reviews(self, workspace: Path) -> int:
        return 0

    async def list_queued_items(
        self, workspace: Path, queue_filter: str, limit: int = 20
    ) -> list[WorkItem]:
        return list(self.queues.get(workspace.name, []))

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


class _ScriptedAgent:
    name = "agy"
    display_name = "Scripted Agent"

    def __init__(
        self,
        handler: Any,
        quota: QuotaReport | None = None,
    ) -> None:
        self._handler = handler
        self.quota = quota or _make_quota()
        self.quota_calls = 0
        self.quota_gate: asyncio.Event | None = None
        self.quota_started: asyncio.Event | None = None
        self.fail_quota = False

    def is_available(self) -> bool:
        return True

    async def list_models(self) -> list[dict[str, str]]:
        return []

    async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
        self.quota_calls += 1
        if self.quota_started is not None:
            self.quota_started.set()
        if self.quota_gate is not None:
            await self.quota_gate.wait()
        if self.fail_quota:
            raise RuntimeError("quota api down")
        return self.quota

    async def run_turn(
        self, request: AgentTurnRequest, on_event: EventCallback | None = None
    ) -> AgentTurnResult:
        return await self._handler(request, on_event)


def _build_env(
    tmp_path: Path,
    agent: _ScriptedAgent,
    provider: _StubProvider | None = None,
) -> tuple[Database, Coordinator]:
    db = Database(tmp_path / "atc.db")
    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(agent)
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(provider or _StubProvider())
    coord = Coordinator(db, agents=agents, task_providers=providers)
    return db, coord


async def test_worker_pool_unit_coverage(tmp_path: Path) -> None:
    assert parse_positive_int(None, 3) == 3
    assert parse_positive_int(True, 3) == 3
    assert parse_positive_int(0, 3) == 3
    assert parse_positive_int(5, 3) == 5
    assert parse_positive_int("", 3) == 3
    assert parse_positive_int("bad", 3) == 3
    assert parse_positive_int("4", 3) == 4
    assert parse_positive_int("-1", 3) == 3

    pool = WorkerPool()
    settings = {"max_concurrent_tasks": "2", "auto_worktree": "true"}
    repo = {"id": 1, "max_concurrent_tasks": 3}
    assert pool.global_limit(settings) == 2
    assert pool.effective_repo_limit(repo, settings) == 2
    assert (
        pool.effective_repo_limit(repo, {"max_concurrent_tasks": "2", "auto_worktree": "false"})
        == 1
    )
    assert pool.is_worker_coroutine() is False

    wt1 = tmp_path / "wt1"
    wt2 = tmp_path / "wt2"
    wt1.mkdir()
    wt2.mkdir()

    slot1 = pool.register_slot(1, 1, manual=False, kind="task", workdir=wt1)
    assert pool.ensure_slot(1, 1, workdir=wt1) is slot1
    pool.set_workdir(1, wt2)
    assert pool.is_workdir_active(wt2) is True
    assert pool.is_workdir_active(wt2, exclude_task_id=1) is False
    assert pool.is_workdir_active(wt1) is False
    assert pool.can_start_in_repo({"id": 1, "max_concurrent_tasks": 2}, settings) is True
    assert pool.can_start_in_repo({"id": 1, "max_concurrent_tasks": 1}, settings) is False
    assert pool.full_repo_ids([{"id": 1, "max_concurrent_tasks": 1}], settings) == {1}

    # Ensure slot creates when missing and updates runner_task when present
    async def sleeper() -> None:
        await asyncio.sleep(10)

    t1 = asyncio.create_task(sleeper())
    pool.ensure_slot(1, 1, runner_task=t1)
    assert pool.active_runner_tasks() == [t1]
    assert pool.latest_manual_task() is None

    t2 = asyncio.create_task(sleeper())
    pool.ensure_slot(2, 1, manual=True, runner_task=t2)
    assert pool.can_start_in_repo(repo, settings) is False
    assert pool.latest_manual_task() is t2
    assert pool.has_active_turns() is False

    # Turn task + cancel_task + cancel_all + legacy turn task
    lt = asyncio.create_task(sleeper())
    pool.legacy_turn_task = lt
    assert pool.has_active_turns() is True
    assert pool.primary_turn_task() is None
    assert pool.has_live_legacy_turn() is True

    tt1 = asyncio.create_task(sleeper())
    pool.set_turn_task(1, tt1)
    assert pool.primary_turn_task() is tt1
    assert pool.is_task_active(1) is True
    assert pool.cancel_task(999) is False
    assert pool.cancel_task(1) is True
    assert tt1.cancelled() or tt1.cancelling() > 0

    pool.legacy_active_task_id = 99
    assert 99 in pool.active_task_ids()
    cancelled = pool.cancel_all()
    assert 1 in cancelled and 2 in cancelled and 99 in cancelled

    # Lock reuse per resolved path
    lock_a = pool.repo_git_lock(wt1)
    lock_b = pool.repo_git_lock(wt1.resolve())
    assert lock_a is lock_b

    # Summary & stop_all
    summary = pool.concurrency_summary(settings)
    assert summary["max_concurrent_tasks"] == 2
    assert summary["by_repo"] == {"1": 2}
    await pool.stop_all()
    assert pool.has_active_turns() is False
    assert pool.is_task_active(99) is True
    pool.legacy_active_task_id = None
    assert pool.active_count() == 0


async def test_parallel_execution_two_repos_barrier(tmp_path: Path) -> None:
    r1_dir = tmp_path / "r1"
    r2_dir = tmp_path / "r2"
    r1_dir.mkdir()
    r2_dir.mkdir()

    barrier = asyncio.Barrier(2)
    impl_seen: list[str] = []

    async def handler(
        req: AgentTurnRequest, on_event: EventCallback | None
    ) -> AgentTurnResult:
        if req.schema_path and "worker" in req.schema_path.name:
            impl_seen.append(req.workdir.name)
            await asyncio.wait_for(barrier.wait(), timeout=2.0)
            pr_num = 101 if req.workdir.name == "r1" else 202
            if on_event is not None:
                await on_event(
                    {
                        "event": "step_update",
                        "step_update": {
                            "step_index": 0,
                            "step_type": "agent_response",
                            "state": "DONE",
                            "usage": {
                                "input_tokens": pr_num,
                                "output_tokens": 1,
                                "thinking_tokens": 0,
                                "cache_read_tokens": 0,
                                "total_tokens": pr_num + 1,
                            },
                        },
                    }
                )
            return _ok_impl_result(req.workdir, pr_num, f"w-{pr_num}")
        return _ok_review_result(f"r-{req.workdir.name}")

    agent = _ScriptedAgent(handler)
    db, coord = _build_env(tmp_path, agent)
    db.set_setting("runner_enabled", "true")
    db.set_setting("auto_worktree", "false")
    db.set_setting("max_concurrent_tasks", "2")
    r1 = db.add_repo("r1", str(r1_dir), max_concurrent_tasks=1)
    r2 = db.add_repo("r2", str(r2_dir), max_concurrent_tasks=1)
    t1 = db.create_task(r1["id"], 1, status="queued", phase="implement")
    t2 = db.create_task(r2["id"], 2, status="queued", phase="implement")

    loop_task = asyncio.create_task(coord._run_loop())
    coord._main_task = loop_task
    try:
        for _ in range(100):
            s1 = (db.get_task(t1["id"]) or {})["status"]
            s2 = (db.get_task(t2["id"]) or {})["status"]
            if s1 == "approved" and s2 == "approved":
                break
            await asyncio.sleep(0.05)
        assert sorted(impl_seen) == ["r1", "r2"]
        assert (db.get_task(t1["id"]) or {})["status"] == "approved"
        assert (db.get_task(t2["id"]) or {})["status"] == "approved"
    finally:
        await coord.stop()
        assert loop_task.done()


async def test_same_repo_concurrency_cap_and_max_open_prs(tmp_path: Path) -> None:
    r1_dir = tmp_path / "r1"
    r1_dir.mkdir()
    wt1 = tmp_path / "wt1"
    wt2 = tmp_path / "wt2"
    wt1.mkdir()
    wt2.mkdir()

    agent = _ScriptedAgent(lambda req, ev: asyncio.sleep(0))
    provider = _StubProvider(
        queues={
            "r1": [
                WorkItem(id="1", title="One", url=""),
                WorkItem(id="2", title="Two", url=""),
            ]
        }
    )
    db, coord = _build_env(tmp_path, agent, provider)
    db.set_setting("auto_worktree", "true")
    db.set_setting("max_concurrent_tasks", "2")
    r1 = db.add_repo("r1", str(r1_dir), max_concurrent_tasks=2, max_open_prs=1)

    # First pickup succeeds (0 open PRs + 0 active pre-PR < 1)
    t1 = await coord._select_next_task()
    assert t1 is not None
    coord._workers.register_slot(t1["id"], r1["id"], kind="task", workdir=wt1)
    # Second pickup blocked by effective_prs = 0 open + 1 in-flight pre-PR >= 1
    assert await coord._select_next_task() is None

    # Raise max_open_prs to 2 -> second task in same repo CAN be picked up
    db.update_repo(r1["id"], max_open_prs=2)
    t2 = await coord._select_next_task()
    assert t2 is not None and t2["id"] != t1["id"]

    # Lower repo cap to 1 -> repo excluded even though global limit is 2
    db.update_repo(r1["id"], max_concurrent_tasks=1)
    db.create_task(r1["id"], 3, status="queued", phase="implement")
    assert await coord._select_next_task() is None


async def test_shared_quota_single_flight_and_exhaustion(tmp_path: Path) -> None:
    r1_dir = tmp_path / "r1"
    r2_dir = tmp_path / "r2"
    r1_dir.mkdir()
    r2_dir.mkdir()

    agent = _ScriptedAgent(lambda req, ev: asyncio.sleep(0), quota=_make_quota(five_h=0.9))
    agent.quota_started = asyncio.Event()
    agent.quota_gate = asyncio.Event()
    db, coord = _build_env(tmp_path, agent)
    db.set_setting("runner_enabled", "true")
    db.set_setting("max_concurrent_tasks", "2")
    r1 = db.add_repo("r1", str(r1_dir))
    r2 = db.add_repo("r2", str(r2_dir))

    # 1) Single-flight deduplication for concurrent refresh_quota calls
    f1 = asyncio.create_task(coord.refresh_quota("agy", "Gemini Models"))
    await agent.quota_started.wait()
    f2 = asyncio.create_task(coord.refresh_quota("agy", "Gemini Models"))
    await asyncio.sleep(0.01)
    agent.quota_gate.set()
    res1, res2 = await asyncio.gather(f1, f2)
    assert res1 == res2
    assert agent.quota_calls == 1

    # 2) Worker coroutine hitting 5h quota floor returns False without sleeping,
    # sets blocked_until once, and excludes matching repos in select_next_task
    agent.quota_gate = None
    agent.quota_started = None
    agent.quota = _make_quota(five_h=0.05, weekly=0.9)
    t1 = db.create_task(r1["id"], 10, status="queued", phase="review")
    db.update_task(t1["id"], worktree_dir=str(r1_dir), pr_number=10)
    t2 = db.create_task(r2["id"], 20, status="queued", phase="review")
    db.update_task(t2["id"], worktree_dir=str(r2_dir), pr_number=20)

    # First worker refreshes quota -> 5h blocked -> marks waiting_quota
    await coord._execute_task(t1)
    assert (db.get_task(t1["id"]) or {})["status"] == "waiting_quota"
    assert coord.engine_state == "waiting_quota"
    assert coord.quota_wait_until is not None

    # Second worker hits cached block via worker coroutine check -> no extra fetch
    calls_before = agent.quota_calls

    async def worker_probe() -> bool:
        coord._workers.register_slot(
            t2["id"], r2["id"], runner_task=asyncio.current_task()
        )
        try:
            return await coord._ensure_quota_ready("agy", "Gemini Models")
        finally:
            coord._workers.finish_slot(t2["id"])

    assert await asyncio.create_task(worker_probe()) is False
    assert agent.quota_calls == calls_before

    # Repos matching blocked quota key are excluded from selection
    assert coord._scheduler._blocked_repo_ids([r1, r2], db.get_settings()) == {
        r1["id"],
        r2["id"],
    }

    # Scheduler caller hitting cached block sleeps and clears it once deadline elapses
    sleeps: list[float] = []

    async def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        coord._scheduler._quota_blocked_until[("agy", "Gemini Models")] = (
            0.0,
            "2020-01-01T00:00:00Z",
        )

    coord._sleep_wakeable = fake_sleep  # type: ignore[method-assign]
    assert await coord._ensure_quota_ready("agy", "Gemini Models") is False
    assert len(sleeps) == 1
    assert coord.quota_wait_until is None

    # Worker hitting report=None (quota fetch error) returns False cleanly without sleeping
    agent.fail_quota = True

    async def worker_err_probe() -> bool:
        coord._workers.register_slot(
            t2["id"], r2["id"], runner_task=asyncio.current_task()
        )
        try:
            return await coord._ensure_quota_ready("agy", "Gemini Models")
        finally:
            coord._workers.finish_slot(t2["id"])

    assert await asyncio.create_task(worker_err_probe()) is False
    agent.fail_quota = False

    # Weekly quota exhaustion pauses runner and notifies once across workers
    agent.quota = _make_quota(five_h=0.9, weekly=0.05)
    assert await coord._ensure_quota_ready("agy", "Gemini Models") is False
    assert coord.engine_state == "weekly_paused"
    assert db.get_settings()["runner_enabled"] == "false"
    assert coord._scheduler._weekly_notified is True
    # Second call does not duplicate weekly log
    weekly_logs_before = [
        e for e in coord.bus.history() if "Weekly quota" in e.get("message", "")
    ]
    assert await coord._ensure_quota_ready("agy", "Gemini Models") is False
    weekly_logs_after = [
        e for e in coord.bus.history() if "Weekly quota" in e.get("message", "")
    ]
    assert len(weekly_logs_after) == len(weekly_logs_before)

    # Expired blocked entry gets cleared automatically
    coord._scheduler._quota_blocked_until[("agy", "Gemini Models")] = (0.0, "2020-01-01T00:00:00Z")
    assert coord._scheduler._is_quota_key_blocked(("agy", "Gemini Models")) is False

    # Healthy quota resets flags cleanly
    agent.quota = _make_quota(five_h=0.9, weekly=0.9)
    assert await coord._ensure_quota_ready("agy", "Gemini Models") is True
    assert coord._scheduler._weekly_notified is False

    # Expired block encountered inside ensure_quota_ready clears before refresh
    coord._scheduler._quota_blocked_until[("agy", "Gemini Models")] = (0.0, "2020-01-01T00:00:00Z")
    assert await coord._ensure_quota_ready("agy", "Gemini Models") is True


async def test_targeted_cancel_followup_and_worktree_protection(tmp_path: Path) -> None:
    r1_dir = tmp_path / "r1"
    r2_dir = tmp_path / "r2"
    r3_dir = tmp_path / "r3"
    wt1 = tmp_path / "wt1"
    wt2 = tmp_path / "wt2"
    for d in (r1_dir, r2_dir, r3_dir, wt1, wt2):
        d.mkdir()

    a_started = asyncio.Event()
    b_started = asyncio.Event()
    b_release = asyncio.Event()

    async def handler(
        req: AgentTurnRequest, on_event: EventCallback | None
    ) -> AgentTurnResult:
        if req.workdir == r1_dir:
            a_started.set()
            await asyncio.sleep(10)
        if req.workdir == r2_dir:
            b_started.set()
            await b_release.wait()
            if req.schema_path and "worker" in req.schema_path.name:
                return _ok_impl_result(r2_dir, 222, "w-b")
            return _ok_review_result("r-b")
        return AgentTurnResult(
            status="SUCCESS",
            conversation_id="conv-c",
            structured_output=None,
            response_text="Followup reply",
            usage=TokenUsage(5, 5, 0, 0, 10),
            duration_seconds=0.1,
            num_turns=1,
        )

    agent = _ScriptedAgent(handler)
    db, coord = _build_env(tmp_path, agent)
    db.set_setting("runner_enabled", "true")
    db.set_setting("auto_worktree", "false")
    db.set_setting("max_concurrent_tasks", "3")
    r1 = db.add_repo("r1", str(r1_dir))
    r2 = db.add_repo("r2", str(r2_dir))
    r3 = db.add_repo("r3", str(r3_dir))

    ta = db.create_task(r1["id"], 1, status="queued", phase="implement")
    db.update_task(ta["id"], worktree_dir=str(wt1))
    tb = db.create_task(r2["id"], 2, status="queued", phase="implement")
    db.update_task(tb["id"], worktree_dir=str(wt2))
    tc = db.create_task(r3["id"], 3, status="approved", phase="done")
    db.update_task(tc["id"], worktree_dir=str(r3_dir))

    runner_a = coord._spawn_task(db.get_task(ta["id"]) or ta)
    runner_b = coord._spawn_task(db.get_task(tb["id"]) or tb)
    await asyncio.wait_for(a_started.wait(), timeout=2.0)
    await asyncio.wait_for(b_started.wait(), timeout=2.0)

    # Mark non-primary active task done raises CoordinatorConflictError
    with pytest.raises(CoordinatorConflictError, match="currently running"):
        await coord.mark_task_done(tb["id"])

    # WorktreeCleaner protects ALL active worktrees
    cleaner = WorktreeCleaner(db, task_providers=coord.task_providers, coordinator=coord)
    active_paths = cleaner._collect_active_paths(db.list_tasks_with_worktrees())
    assert wt1.resolve() in active_paths
    assert wt2.resolve() in active_paths

    # Concurrent follow-up on tc succeeds while ta and tb are running
    res_f = await coord.followup_task(tc["id"], "Quick check", reverify=False)
    assert res_f["running"] is True
    for _ in range(50):
        if not coord.is_task_active(tc["id"]):
            break
        await asyncio.sleep(0.02)
    assert db.list_task_messages(tc["id"])[-1]["content"] == "Followup reply"

    # Follow-up on active task or busy workdir raises Conflict
    db.update_task(tc["id"], status="approved", worktree_dir=str(r1_dir))
    with pytest.raises(CoordinatorConflictError):
        await coord.followup_task(tc["id"], "Collide with r1_dir", reverify=False)

    # Global capacity full raises Conflict for follow-up
    db.set_setting("max_concurrent_tasks", "2")
    db.update_task(tc["id"], worktree_dir=str(r3_dir))
    with pytest.raises(CoordinatorConflictError, match="Concurrency limit"):
        await coord.followup_task(tc["id"], "No slot", reverify=False)

    # Cancel ONLY task A; task B completes cleanly
    assert await coord.cancel_task(ta["id"]) is True
    await runner_a
    assert (db.get_task(ta["id"]) or {})["status"] == "cancelled"

    # Cancel non-existent task via cancel_active_task(task_id=...)
    assert await coord.cancel_active_task(task_id=9999) is False

    # Releasing task B completes it as approved
    b_release.set()
    await runner_b
    assert (db.get_task(tb["id"]) or {})["status"] == "approved"
    assert coord.active_task_ids == []


async def test_draining_with_multiple_workers_and_weekly_pause_preserve(
    tmp_path: Path,
) -> None:
    r1_dir = tmp_path / "r1"
    r2_dir = tmp_path / "r2"
    r1_dir.mkdir()
    r2_dir.mkdir()

    gate1 = asyncio.Event()
    gate2 = asyncio.Event()

    async def handler(
        req: AgentTurnRequest, on_event: EventCallback | None
    ) -> AgentTurnResult:
        if req.workdir == r1_dir:
            await gate1.wait()
            return _ok_impl_result(r1_dir, 11, "w-11")
        await gate2.wait()
        return _ok_impl_result(r2_dir, 22, "w-22")

    agent = _ScriptedAgent(handler)
    db, coord = _build_env(tmp_path, agent)
    db.set_setting("runner_enabled", "true")
    db.set_setting("auto_worktree", "false")
    db.set_setting("max_concurrent_tasks", "2")
    r1 = db.add_repo("r1", str(r1_dir))
    r2 = db.add_repo("r2", str(r2_dir))
    t1 = db.create_task(r1["id"], 1, status="queued", phase="implement")
    t2 = db.create_task(r2["id"], 2, status="queued", phase="implement")

    runner1 = coord._spawn_task(t1)
    runner2 = coord._spawn_task(t2)
    await asyncio.sleep(0.05)

    # Disabling runner while 2 workers run transitions to draining
    snap = await coord.set_runner_enabled(False)
    assert snap["engine_state"] == "draining"
    assert snap["concurrency"]["active_count"] == 2
    assert len(snap["active_tasks"]) == 2

    # First worker finishes -> engine stays draining because worker 2 is still running
    gate1.set()
    await runner1
    assert coord.engine_state == "draining"

    # Second worker finishes -> engine transitions to paused
    gate2.set()
    await runner2
    assert coord.engine_state == "paused"

    # Weekly paused is preserved when last worker exits
    coord.engine_state = "weekly_paused"
    coord._reconcile_engine_state(manual=False)
    assert coord.engine_state == "weekly_paused"

    # Snapshot with cancel_active_task() cancelling multiple tasks
    gate1.clear()
    gate2.clear()
    db.set_setting("runner_enabled", "true")
    t3 = db.create_task(r1["id"], 3, status="queued", phase="implement")
    t4 = db.create_task(r2["id"], 4, status="queued", phase="implement")
    r3 = coord._spawn_task(t3)
    r4 = coord._spawn_task(t4)
    await asyncio.sleep(0.05)
    assert await coord.cancel_active_task() is True
    await asyncio.gather(r3, r4)
    assert (db.get_task(t3["id"]) or {})["status"] == "cancelled"
    assert (db.get_task(t4["id"]) or {})["status"] == "cancelled"


def test_cli_max_concurrent_tasks(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo_dir = tmp_path / "local_repo"
    repo_dir.mkdir()
    db_path = tmp_path / "cli.db"

    assert (
        cli.main(
            [
                "add-repo",
                str(repo_dir),
                "--provider",
                "local",
                "--max-concurrent-tasks",
                "3",
                "--db",
                str(db_path),
            ]
        )
        == 0
    )
    capsys.readouterr()

    db = Database(db_path)
    repo = db.list_repos()[0]
    assert repo["max_concurrent_tasks"] == 3

    assert cli.main(["list-repos", "--db", str(db_path)]) == 0
    assert "conc=3" in capsys.readouterr().out

    assert (
        cli.main(
            [
                "edit-repo",
                str(repo["id"]),
                "--max-concurrent-tasks",
                "2",
                "--db",
                str(db_path),
            ]
        )
        == 0
    )
    assert db.list_repos()[0]["max_concurrent_tasks"] == 2


async def test_outer_cancellation_and_compat_property_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "repo"
    wt_dir = tmp_path / "wt"
    repo_dir.mkdir()
    wt_dir.mkdir()

    turn_started = asyncio.Event()

    async def blocking_handler(
        req: AgentTurnRequest, on_event: EventCallback | None
    ) -> AgentTurnResult:
        turn_started.set()
        await asyncio.sleep(10)
        raise AssertionError("should be cancelled")

    agent = _ScriptedAgent(blocking_handler)
    db, coord = _build_env(tmp_path, agent)
    db.set_setting("runner_enabled", "false")
    db.set_setting("auto_worktree", "false")
    db.set_setting("max_concurrent_tasks", "2")
    repo = db.add_repo("repo", str(repo_dir))
    task = db.create_task(repo["id"], 1, status="approved", phase="implement")
    db.update_task(task["id"], worktree_dir=str(wt_dir), pr_number=1)

    # 1) Legacy compatibility properties with an active slot + cancel flag
    coord._workers.register_slot(task["id"], repo["id"], workdir=wt_dir)
    coord.active_turn_tokens = TokenUsage(3, 2, 0, 0, 5).to_dict()
    assert coord.active_turn_tokens["total_tokens"] == 5
    coord._cancel_requested = True
    assert coord._cancel_requested is True
    coord._cancel_requested = False
    coord._workers.finish_slot(task["id"])

    # 2) is_worker_coroutine when asyncio.current_task returns None
    monkeypatch.setattr(asyncio, "current_task", lambda loop=None: None)
    assert coord._workers.is_worker_coroutine() is False
    monkeypatch.undo()

    # 3) _is_quota_key_blocked with missing key
    assert coord._scheduler._is_quota_key_blocked(("agy", "Nonexistent")) is False

    # 4) Outer task cancellation in run_turn_with_retries (turn_runner.py)
    turn_started.clear()
    outer_turn = asyncio.create_task(
        coord._run_turn_with_retries(
            task_id=task["id"],
            repo=repo,
            agent=agent,
            kind="implement",
            round_num=1,
            workdir=wt_dir,
            prompt="go",
            schema_path=coord.worker_schema_path,
            is_review=False,
            resume_conv_id="",
        )
    )
    await asyncio.wait_for(turn_started.wait(), timeout=2.0)
    outer_turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await outer_turn
    assert db.list_turns(task["id"])[-1]["status"] == "cancelled"

    # 5) Outer task cancellation in FollowupRunner.run_followup_chat (followup.py)
    turn_started.clear()
    user_msg = db.add_task_message(task["id"], role="user", content="hi", mode="chat")
    outer_followup = asyncio.create_task(
        coord._run_followup_chat(task, repo, wt_dir, "hi", user_msg)
    )
    await asyncio.wait_for(turn_started.wait(), timeout=2.0)
    outer_followup.cancel()
    with pytest.raises(asyncio.CancelledError):
        await outer_followup
    assert db.list_turns(task["id"])[-1]["status"] == "cancelled"

    # 6) Outer task cancellation in CIGate.wait_for_ci_checks (ci_gate.py)
    from atc.providers import CICheckItem, CICheckResult

    ci_started = asyncio.Event()

    class _PendingCIProvider(_StubProvider):
        async def get_review_checks(
            self,
            workspace: Path,
            review_id: str,
            *,
            expected_sha: str = "",
            include_failure_logs: bool = False,
        ) -> CICheckResult:
            ci_started.set()
            return CICheckResult(
                status="pending",
                checks=[CICheckItem("ci", "pending", conclusion="")],
                summary="waiting",
            )

    ci_provider = _PendingCIProvider()
    outer_ci = asyncio.create_task(
        coord._wait_for_ci_checks(
            task_id=task["id"],
            pr_number=1,
            repo_path=repo_dir,
            worktree_path=wt_dir,
            provider=ci_provider,
        )
    )
    await asyncio.wait_for(ci_started.wait(), timeout=2.0)
    outer_ci.cancel()
    with pytest.raises(asyncio.CancelledError):
        await outer_ci

    # 7) Scheduler._wait_for_workers_or_wake cancels pending wake_task when worker exits
    #    and run_loop waits while runner_enabled=false and worker is active (draining)
    worker_gate = asyncio.Event()

    async def tiny_worker() -> None:
        await worker_gate.wait()

    w_task = asyncio.create_task(tiny_worker())
    coord._workers.register_slot(task["id"], repo["id"], runner_task=w_task)
    coord._scheduler.last_quota_refresh = asyncio.get_running_loop().time() + 9999.0
    coord.quota_report = _make_quota()
    db.set_setting("runner_enabled", "false")

    async def stop_soon() -> None:
        await asyncio.sleep(0.05)
        coord._stop_requested = True
        worker_gate.set()

    stopper = asyncio.create_task(stop_soon())
    await coord._scheduler.run_loop()
    await stopper
    await w_task
    coord._workers.finish_slot(task["id"])
    assert coord.engine_state != "idle"

    # 8) _wait_for_workers_or_wake when worker finishes before wake_event fires
    coord._stop_requested = False
    w_task2 = asyncio.create_task(asyncio.sleep(0.02))
    coord._workers.register_slot(task["id"], repo["id"], runner_task=w_task2)
    await coord._scheduler._wait_for_workers_or_wake(5.0)
    coord._workers.finish_slot(task["id"])
    assert w_task2.done()

    # 9) _active_pre_pr_count_for_repo skips non-matching repo and followup slots
    coord._workers.register_slot(task["id"], repo["id"], kind="followup")
    assert coord._scheduler._active_pre_pr_count_for_repo(repo["id"]) == 0
    assert coord._scheduler._active_pre_pr_count_for_repo(repo["id"] + 99) == 0
    coord._workers.finish_slot(task["id"])

    # 10) run_loop waits on active worker when capacity remains but select_next_task returns None
    db.set_setting("runner_enabled", "true")
    coord._stop_requested = False
    w_gate = asyncio.Event()

    async def wait_worker() -> None:
        await w_gate.wait()

    async def no_more_tasks() -> dict[str, Any] | None:
        return None

    async def stop_after_wait() -> None:
        await asyncio.sleep(0.05)
        coord._stop_requested = True
        w_gate.set()

    w_task3 = asyncio.create_task(wait_worker())
    coord._workers.register_slot(task["id"], repo["id"], runner_task=w_task3)
    coord._scheduler.last_quota_refresh = asyncio.get_running_loop().time() + 9999.0
    coord.quota_report = _make_quota()
    orig_select = coord._select_next_task
    monkeypatch.setattr(coord, "_select_next_task", no_more_tasks)
    stopper2 = asyncio.create_task(stop_after_wait())
    await coord._scheduler.run_loop()
    await stopper2
    await w_task3
    coord._workers.finish_slot(task["id"])
    monkeypatch.setattr(coord, "_select_next_task", orig_select)


async def test_non_worktree_implement_sets_workdir_and_blocks_conflicts(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    turn_started = asyncio.Event()
    release_turn = asyncio.Event()

    async def handler(
        req: AgentTurnRequest, on_event: EventCallback | None
    ) -> AgentTurnResult:
        if req.schema_path and "worker" in req.schema_path.name:
            turn_started.set()
            await release_turn.wait()
            return _ok_impl_result(repo_dir, 42, "w-42")
        return _ok_review_result("r-42")

    agent = _ScriptedAgent(handler)
    db, coord = _build_env(tmp_path, agent)
    db.set_setting("runner_enabled", "true")
    db.set_setting("auto_worktree", "false")
    db.set_setting("max_concurrent_tasks", "2")
    repo = db.add_repo("r1", str(repo_dir))
    t1 = db.create_task(repo["id"], 1, status="queued", phase="implement")
    t2 = db.create_task(repo["id"], 2, status="approved", phase="done")
    db.update_task(t2["id"], worktree_dir=str(repo_dir))

    runner = coord._spawn_task(t1)
    try:
        await asyncio.wait_for(turn_started.wait(), timeout=2.0)
        slot = coord._workers.get_slot(t1["id"])
        assert slot is not None
        assert slot.workdir == repo_dir.resolve()
        assert coord._workers.is_workdir_active(repo_dir) is True

        with pytest.raises(CoordinatorConflictError):
            await coord.followup_task(t2["id"], "Check repo", reverify=False)

        db.set_setting("runner_enabled", "false")
        with pytest.raises(CoordinatorConflictError):
            await coord.followup_task(t2["id"], "Reverify", reverify=True)
    finally:
        release_turn.set()
        await runner

    assert coord._workers.is_workdir_active(repo_dir) is False


async def test_early_wakeup_preserves_quota_backoff_and_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    notifications: list[tuple[str, str]] = []

    monkeypatch.setattr(
        "atc.scheduler.send_desktop_notification",
        lambda title, message: notifications.append((title, message)),
    )

    agent = _ScriptedAgent(
        lambda req, ev: asyncio.sleep(0), quota=_make_quota(five_h=0.05, weekly=0.9)
    )
    db, coord = _build_env(tmp_path, agent)
    db.set_setting("runner_enabled", "true")
    db.set_setting("max_concurrent_tasks", "2")
    repo = db.add_repo("r1", str(repo_dir))
    task = db.create_task(repo["id"], 1, status="queued", phase="review")
    key = ("agy", "Gemini Models")

    async def worker_trigger() -> bool:
        coord._workers.register_slot(
            task["id"], repo["id"], runner_task=asyncio.current_task()
        )
        try:
            return await coord._ensure_quota_ready(*key)
        finally:
            coord._workers.finish_slot(task["id"])

    assert await asyncio.create_task(worker_trigger()) is False
    wake_at = coord.quota_wait_until
    assert wake_at is not None
    assert agent.quota_calls == 1
    assert len(notifications) == 1
    assert sum("5h quota at" in e.get("message", "") for e in coord.bus.history()) == 1

    # Simulate sibling worker exiting and setting _wake_event before deadline elapses
    async def wake_early() -> None:
        await asyncio.sleep(0.02)
        coord._wake_event.set()

    waker = asyncio.create_task(wake_early())
    assert await coord._ensure_quota_ready(*key) is False
    await waker
    assert key in coord._scheduler._quota_blocked_until
    assert key in coord._scheduler._quota_notified
    assert coord.quota_wait_until == wake_at

    # Second early wakeup still does not refetch or duplicate logs/notifications
    waker2 = asyncio.create_task(wake_early())
    assert await coord._ensure_quota_ready(*key) is False
    await waker2
    assert agent.quota_calls == 1
    assert len(notifications) == 1
    assert sum("5h quota at" in e.get("message", "") for e in coord.bus.history()) == 1

    # Once deadline actually elapses during sleep, backoff and dedup state clear
    async def expire_during_sleep(_sec: float) -> None:
        coord._scheduler._quota_blocked_until[key] = (0.0, wake_at)

    coord._sleep_wakeable = expire_during_sleep  # type: ignore[method-assign]
    assert await coord._ensure_quota_ready(*key) is False
    assert key not in coord._scheduler._quota_blocked_until
    assert key not in coord._scheduler._quota_notified
    assert coord.quota_wait_until is None
