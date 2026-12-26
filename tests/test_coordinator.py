"""Tests for Coordinator multi-agent, multi-provider orchestration."""

from __future__ import annotations

import asyncio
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
    TokenUsage,
)
from atc.coordinator import (
    Coordinator,
    CoordinatorConflictError,
    _extract_conflict_base_branch,
    _guidance_requests_base_merge,
)
from atc.db import Database
from atc.providers import (
    CICheckItem,
    CICheckResult,
    TaskProviderError,
    TaskProviderRegistry,
    WorkItem,
)


def make_quota(five_h: float = 0.9, weekly: float = 0.9) -> QuotaReport:
    return QuotaReport(
        selected_group="Gemini Models",
        fetched_at="2026-12-17T14:00:00Z",
        groups=[
            QuotaGroup(
                name="Gemini Models",
                description="Gemini",
                buckets=[
                    QuotaBucket("w", "Weekly", "weekly", weekly, "2026-12-23T16:00:00Z"),
                    QuotaBucket("5h", "5h", "5h", five_h, "2026-12-17T18:00:00Z"),
                ],
            )
        ],
    )


class FakeTaskProvider:
    name = "github"
    display_name = "Fake GitHub"

    def __init__(self, queued: list[WorkItem] | None = None) -> None:
        self.queued = queued or []
        self.open_reviews = 0
        self.transitions: list[tuple[str, str | None, str | None]] = []
        self.ready_reviews: list[str] = []
        self.comments: list[tuple[str, str, str]] = []

    async def validate_workspace(self, path: str | Path) -> Path:
        return Path(path).resolve()

    async def count_open_reviews(self, workspace: Path) -> int:
        return self.open_reviews

    async def list_queued_items(
        self, workspace: Path, queue_filter: str, limit: int = 20
    ) -> list[WorkItem]:
        return list(self.queued)

    async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
        return WorkItem(
            id=str(item_id),
            title=f"Issue {item_id}",
            url=f"https://github.com/org/repo/issues/{item_id}",
        )

    async def transition_item(
        self, workspace: Path, item_id: str, remove_tag: str | None, add_tag: str | None
    ) -> None:
        self.transitions.append((item_id, remove_tag, add_tag))

    async def mark_review_ready(self, workspace: Path, review_id: str) -> None:
        self.ready_reviews.append(review_id)

    async def post_comment(
        self, workspace: Path, target_kind: str, target_id: str, body: str
    ) -> None:
        self.comments.append((target_kind, target_id, body))

    async def init_tags(self, workspace: Path, tags: dict[str, tuple[str, str]]) -> None:
        return None


class FakeAgentProvider:
    def __init__(
        self,
        name: str,
        quota: QuotaReport | None,
        turns: list[AgentTurnResult],
    ) -> None:
        self.name = name
        self.display_name = f"Fake {name}"
        self.quota = quota
        self.turns = list(turns)
        self.requests: list[AgentTurnRequest] = []

    async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
        self.last_quota_group = quota_group
        return self.quota

    def is_available(self) -> bool:
        return True

    async def list_models(self) -> list[dict[str, str]]:
        return [{"id": "claude-opus-5-5-high", "label": "Claude Opus 5.5 (High)"}]

    async def run_turn(
        self,
        request: AgentTurnRequest,
        on_event: EventCallback | None = None,
    ) -> AgentTurnResult:
        self.requests.append(request)
        return self.turns.pop(0)


def make_registries(
    agents: list[FakeAgentProvider],
    provider: FakeTaskProvider,
) -> tuple[AgentRegistry, TaskProviderRegistry]:
    agent_reg = AgentRegistry(load_builtins=False, load_entry_points=False)
    for a in agents:
        agent_reg.register(a)
    tp_reg = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    tp_reg.register(provider)
    return agent_reg, tp_reg


async def test_happy_path_cross_agent_review(tmp_path: Path) -> None:
    """Worker uses 'worker-agent', reviewer uses distinct 'reviewer-agent' (quota=None)."""
    repo_dir = tmp_path / "alpha"
    wt_dir = tmp_path / "wt-42"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    db.add_repo(
        "alpha",
        str(repo_dir),
        task_provider="github",
        agent_provider="worker-agent",
        review_agent_provider="reviewer-agent",
        max_rounds=3,
    )

    provider = FakeTaskProvider(
        queued=[WorkItem(id="42", title="Fix parser", url="https://github.com/o/r/issues/42")]
    )
    worker_agent = FakeAgentProvider(
        "worker-agent",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="worker-conv-1",
                structured_output={
                    "status": "done",
                    "pr_number": 99,
                    "pr_url": "https://github.com/o/r/pull/99",
                    "branch": "fix/42-parser",
                    "worktree_dir": str(wt_dir),
                    "summary": "Implemented fix",
                },
                response_text="",
                usage=TokenUsage(1000, 200, 50, 100, 1200),
                duration_seconds=10.0,
                num_turns=2,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="worker-conv-1",
                structured_output={
                    "status": "done",
                    "pr_number": 99,
                    "pr_url": "https://github.com/o/r/pull/99",
                    "branch": "fix/42-parser",
                    "worktree_dir": str(wt_dir),
                    "summary": "Added test",
                },
                response_text="",
                usage=TokenUsage(400, 100, 10, 200, 500),
                duration_seconds=4.0,
                num_turns=1,
            ),
        ],
    )
    reviewer_agent = FakeAgentProvider(
        "reviewer-agent",
        None,  # no quota endpoint
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="rev-conv-1",
                structured_output={
                    "verdict": "REQUEST_CHANGES",
                    "blocking_issues": ["Add edge-case test"],
                    "triaged_issue_urls": [],
                    "summary": "Missing edge test",
                },
                response_text="",
                usage=TokenUsage(500, 100, 20, 0, 600),
                duration_seconds=5.0,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="rev-conv-2",
                structured_output={
                    "verdict": "APPROVE",
                    "blocking_issues": [],
                    "triaged_issue_urls": [],
                    "summary": "All checks pass",
                },
                response_text="",
                usage=TokenUsage(300, 50, 10, 100, 350),
                duration_seconds=3.0,
                num_turns=1,
            ),
        ],
    )

    agent_reg, tp_reg = make_registries([worker_agent, reviewer_agent], provider)
    coord = Coordinator(db, agents=agent_reg, task_providers=tp_reg)

    task = await coord._select_next_task()
    assert task is not None
    await coord._execute_task(task)

    finished = db.get_task(task["id"])
    assert finished is not None
    assert finished["status"] == "approved"
    assert finished["round"] == 2
    assert finished["total_tokens"] == 2650
    assert provider.ready_reviews == ["99"]
    assert ("42", "auto-in-progress", "auto-pr-open") in provider.transitions

    # Verify worker resumed its session while reviewer stayed fresh
    assert worker_agent.requests[0].resume_conv_id == ""
    assert worker_agent.requests[1].resume_conv_id == "worker-conv-1"
    assert reviewer_agent.requests[0].resume_conv_id == ""
    assert reviewer_agent.requests[1].resume_conv_id == ""

    # Verify each turn recorded the distinct agent_provider
    turns = db.list_turns(task["id"])
    assert [t["agent_provider"] for t in turns] == [
        "worker-agent",
        "reviewer-agent",
        "worker-agent",
        "reviewer-agent",
    ]


async def test_max_rounds_exceeded_escalates_needs_human(tmp_path: Path) -> None:
    repo_dir = tmp_path / "beta"
    wt_dir = tmp_path / "wt-7"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    db.add_repo("beta", str(repo_dir), max_rounds=1)

    provider = FakeTaskProvider(
        queued=[WorkItem(id="7", title="Bug", url="https://github.com/o/r/issues/7")]
    )
    agy = FakeAgentProvider(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w1",
                structured_output={
                    "status": "done",
                    "pr_number": 12,
                    "pr_url": "https://github.com/o/r/pull/12",
                    "branch": "fix/7-bug",
                    "worktree_dir": str(wt_dir),
                    "summary": "Done",
                },
                response_text="",
                usage=TokenUsage(100, 20, 0, 0, 120),
                duration_seconds=1.0,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="r1",
                structured_output={
                    "verdict": "REQUEST_CHANGES",
                    "blocking_issues": ["Still failing lint"],
                    "triaged_issue_urls": [],
                    "summary": "Lint errors remain",
                },
                response_text="",
                usage=TokenUsage(100, 20, 0, 0, 120),
                duration_seconds=1.0,
                num_turns=1,
            ),
        ],
    )

    agent_reg, tp_reg = make_registries([agy], provider)
    coord = Coordinator(db, agents=agent_reg, task_providers=tp_reg)
    task = await coord._select_next_task()
    assert task is not None
    await coord._execute_task(task)

    finished = db.get_task(task["id"])
    assert finished is not None
    assert finished["status"] == "needs_human"
    assert finished["blocking_issues"] == ["Still failing lint"]
    assert len(provider.comments) == 1
    assert provider.comments[0][:2] == ("pr", "12")
    assert ("7", "auto-in-progress", "auto-needs-human") in provider.transitions


async def test_weekly_quota_floor_pauses_cleanly(tmp_path: Path) -> None:
    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    db.set_setting("min_weekly_pct", "15")

    agy = FakeAgentProvider("agy", make_quota(five_h=0.90, weekly=0.10), [])
    agent_reg, tp_reg = make_registries([agy], FakeTaskProvider())
    coord = Coordinator(db, agents=agent_reg, task_providers=tp_reg)

    ok = await coord._ensure_quota_ready("agy")
    assert ok is False
    assert coord.engine_state == "weekly_paused"
    assert db.get_settings()["runner_enabled"] == "false"


async def test_draining_pause_and_trigger_retry(tmp_path: Path) -> None:
    repo_dir = tmp_path / "alpha"
    wt_dir = tmp_path / "wt-5"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    repo = db.add_repo("alpha", str(repo_dir), max_rounds=3)

    provider = FakeTaskProvider(
        queued=[WorkItem(id="5", title="Task", url="https://github.com/o/r/issues/5")]
    )

    class PausingAgent(FakeAgentProvider):
        async def run_turn(
            self,
            request: AgentTurnRequest,
            on_event: EventCallback | None = None,
        ) -> AgentTurnResult:
            res = await super().run_turn(request, on_event=on_event)
            db.set_setting("runner_enabled", "false")
            return res

    agy = PausingAgent(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w5",
                structured_output={
                    "status": "done",
                    "pr_number": 55,
                    "pr_url": "https://github.com/o/r/pull/55",
                    "branch": "feat/5",
                    "worktree_dir": str(wt_dir),
                    "summary": "Implemented",
                },
                response_text="",
                usage=TokenUsage(100, 10, 0, 0, 110),
                duration_seconds=1.0,
                num_turns=1,
            ),
        ],
    )

    agent_reg, tp_reg = make_registries([agy], provider)
    coord = Coordinator(db, agents=agent_reg, task_providers=tp_reg)
    task = await coord._select_next_task()
    assert task is not None
    await coord._execute_task(task)

    paused_task = db.get_task(task["id"])
    assert paused_task is not None
    assert paused_task["phase"] == "review"
    assert paused_task["status"] == "reviewing"
    assert len(agy.requests) == 1

    # Also test manual trigger & retry
    t2 = await coord.trigger_issue(repo["id"], 88)
    assert t2["status"] == "queued"
    db.update_task(t2["id"], status="failed", error_message="boom")
    retried = await coord.retry_task(t2["id"])
    assert retried["status"] == "queued"
    assert retried["error_message"] == ""


async def test_multi_provider_and_per_repo_model_quota_inference(tmp_path: Path) -> None:
    """Repo with ['github', 'local'] picks items from both and infers quota group."""
    repo_dir = tmp_path / "beta"
    wt_dir = tmp_path / "wt-101"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    db.add_repo(
        "beta",
        str(repo_dir),
        task_providers=["github", "local"],
        agent_provider="agy",
        worker_model="claude-opus-5-5-high",
        review_model="gemini-4-neon-high",
        max_rounds=2,
    )

    gh_provider = FakeTaskProvider(queued=[])
    local_provider = FakeTaskProvider(
        queued=[WorkItem(id="101", title="Local task", url="")]
    )
    local_provider.name = "local"
    local_provider.display_name = "Fake Local"

    seen_quota_groups: list[str] = []

    class TrackingAgy(FakeAgentProvider):
        async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
            seen_quota_groups.append(quota_group)
            return self.quota

    agy = TrackingAgy(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-101",
                structured_output={
                    "status": "done",
                    "pr_number": 200,
                    "pr_url": "https://github.com/o/r/pull/200",
                    "branch": "feat/101",
                    "worktree_dir": str(wt_dir),
                    "summary": "Done",
                },
                response_text="",
                usage=TokenUsage(100, 50, 0, 0, 150),
                duration_seconds=1.0,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="r-101",
                structured_output={
                    "verdict": "APPROVE",
                    "blocking_issues": [],
                    "triaged_issue_urls": [],
                    "summary": "Clean",
                },
                response_text="",
                usage=TokenUsage(80, 20, 0, 0, 100),
                duration_seconds=1.0,
                num_turns=1,
            ),
        ],
    )

    agent_reg = AgentRegistry(load_builtins=False, load_entry_points=False)
    agent_reg.register(agy)
    tp_reg = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    tp_reg.register(gh_provider)
    tp_reg.register(local_provider)

    coord = Coordinator(db, agents=agent_reg, task_providers=tp_reg)
    await coord.refresh_models()
    assert coord.agent_models["agy"][0]["id"] == "claude-opus-5-5-high"

    task = await coord._select_next_task()
    assert task is not None
    assert task["source_provider"] == "local"
    await coord._execute_task(task)

    assert agy.requests[0].model == "claude-opus-5-5-high"
    assert agy.requests[1].model == "gemini-4-neon-high"
    assert "Claude and GPT models" in seen_quota_groups
    assert "Gemini Models" in seen_quota_groups
    assert local_provider.ready_reviews == ["200"]
    assert gh_provider.ready_reviews == []


async def test_poll_clocks_and_live_activity_tracking(tmp_path: Path) -> None:
    """Verify last_poll_at, next_poll_at, and current_activity across coordinator states."""
    import asyncio
    import contextlib

    repo_dir = tmp_path / "gamma"
    repo_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "false")
    db.set_setting("poll_interval_sec", "45")
    repo = db.add_repo("gamma", str(repo_dir))

    provider = FakeTaskProvider(queued=[])
    agy = FakeAgentProvider("agy", make_quota(), [])
    agent_reg, tp_reg = make_registries([agy], provider)
    coord = Coordinator(db, agents=agent_reg, task_providers=tp_reg)

    # Initial paused state and DB fallback for last_poll_at
    snap0 = coord.snapshot()
    assert snap0["current_activity"] == "Coordinator paused."
    assert snap0["last_poll_at"] is None
    assert snap0["next_poll_at"] is None

    db.update_repo_poll_stats(repo["id"], 1, 2)
    snap_db = coord.snapshot()
    assert snap_db["last_poll_at"] is not None

    # Side-channel logs (trigger_issue / retry_task / update_activity=False) do not clobber activity
    triggered = await coord.trigger_issue(repo["id"], 12)
    assert coord.current_activity == "Coordinator paused."
    db.update_task(triggered["id"], status="failed")
    await coord.retry_task(triggered["id"])
    assert coord.current_activity == "Coordinator paused."

    # Mark task approved so loop goes idle and sets next_poll_at
    db.update_task(triggered["id"], status="approved")

    # refresh_now updates last_poll_at and restores paused activity
    refreshed = await coord.refresh_now()
    assert refreshed["last_poll_at"] is not None
    assert refreshed["current_activity"] == "Coordinator paused."

    # Run loop briefly while enabled: polls repo, goes idle, sets next_poll_at
    db.set_setting("runner_enabled", "true")
    await coord.start()
    try:
        for _ in range(40):
            if coord.next_poll_at is not None and coord.engine_state == "idle":
                break
            await asyncio.sleep(0.02)
        assert coord.engine_state == "idle"
        assert coord.last_poll_at is not None
        assert coord.next_poll_at is not None
        assert coord.current_activity == "Idle — waiting for next poll."

        # Pausing clears next_poll_at and updates current_activity
        paused_snap = await coord.set_runner_enabled(False)
        assert paused_snap["engine_state"] == "paused"
        assert paused_snap["next_poll_at"] is None
        assert paused_snap["current_activity"] == "Coordinator paused."
    finally:
        with contextlib.suppress(Exception):
            await coord.stop()


async def test_live_activity_updates_from_turn_events(tmp_path: Path) -> None:
    """Turn init and step_update events update current_activity and publish is_current."""
    repo_dir = tmp_path / "delta"
    wt_dir = tmp_path / "wt-9"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    db.add_repo("delta", str(repo_dir), max_rounds=1)

    class EventEmittingAgent(FakeAgentProvider):
        async def run_turn(
            self,
            request: AgentTurnRequest,
            on_event: EventCallback | None = None,
        ) -> AgentTurnResult:
            if on_event:
                await on_event({"event": "init", "conversation_id": "abcd1234efgh"})
                assert coord.current_activity == "Session initialized (abcd1234)"
                await on_event(
                    {
                        "event": "step_update",
                        "step_update": {
                            "step_index": 1,
                            "step_type": "tool",
                            "tool_name": "run_command",
                            "state": "RUNNING",
                            "tool_info": {"parameters": {"CommandLine": "pytest"}},
                        },
                    }
                )
                assert "Step 1: tool (run_command) [RUNNING]" in coord.current_activity
                await on_event(
                    {
                        "event": "step_update",
                        "step_update": {
                            "step_index": 1,
                            "step_type": "tool",
                            "tool_name": "run_command",
                            "state": "DONE",
                            "duration_seconds": 1.2,
                            "tool_info": {"parameters": {"CommandLine": "pytest"}},
                        },
                    }
                )
                assert "Step 1: tool (run_command) [DONE · 1.2s] pytest" in coord.current_activity
            return await super().run_turn(request, on_event=on_event)

    provider = FakeTaskProvider(
        queued=[WorkItem(id="9", title="Live check", url="https://github.com/o/r/issues/9")]
    )
    agy = EventEmittingAgent(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="abcd1234efgh",
                structured_output={
                    "status": "done",
                    "pr_number": 90,
                    "pr_url": "https://github.com/o/r/pull/90",
                    "branch": "feat/9",
                    "worktree_dir": str(wt_dir),
                    "summary": "Done",
                },
                response_text="",
                usage=TokenUsage(50, 10, 0, 0, 60),
                duration_seconds=1.5,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="rev-9",
                structured_output={
                    "verdict": "APPROVE",
                    "blocking_issues": [],
                    "triaged_issue_urls": [],
                    "summary": "Approved",
                },
                response_text="",
                usage=TokenUsage(30, 5, 0, 0, 35),
                duration_seconds=0.5,
                num_turns=1,
            ),
        ],
    )
    agent_reg, tp_reg = make_registries([agy], provider)
    coord = Coordinator(db, agents=agent_reg, task_providers=tp_reg)

    sub = coord.bus.subscribe()
    try:
        task = await coord._select_next_task()
        assert task is not None
        await coord._execute_task(task)
        assert coord.current_activity_at is not None

        seen_events = []
        while not sub.empty():
            seen_events.append(sub.get_nowait())
        running_ev = [
            e
            for e in seen_events
            if e.get("type") == "activity" and "[RUNNING]" in e.get("message", "")
        ]
        assert len(running_ev) == 2
        assert all(e["is_current"] is True for e in running_ev)
    finally:
        coord.bus.unsubscribe(sub)


async def test_coordinator_activity_and_poll_clock_edge_branches(tmp_path: Path) -> None:
    """Cover paused start, enable/resume, refresh_now states, errors, and quota paths."""
    import asyncio
    import contextlib

    repo_dir = tmp_path / "omega"
    wt_dir = tmp_path / "wt-omega"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "false")
    db.set_setting("min_weekly_pct", "15")
    db.set_setting("min_5h_pct", "20")

    class FlakyModelsAgent(FakeAgentProvider):
        fail_models = False
        fail_quota = False

        async def list_models(self) -> list[dict[str, str]]:
            if self.fail_models:
                raise RuntimeError("models unavailable")
            return await super().list_models()

        async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
            if self.fail_quota:
                raise RuntimeError("quota offline")
            return self.quota

    class FlakyTaskProvider(FakeTaskProvider):
        fail_poll = False

        async def list_queued_items(
            self, workspace: Path, queue_filter: str, limit: int = 20
        ) -> list[WorkItem]:
            if self.fail_poll:
                raise RuntimeError("gh timeout")
            return await super().list_queued_items(workspace, queue_filter, limit)

    agy = FlakyModelsAgent("agy", make_quota(), [])
    provider = FlakyTaskProvider()
    agent_reg, tp_reg = make_registries([agy], provider)
    coord = Coordinator(db, agents=agent_reg, task_providers=tp_reg)

    # 1. start() when runner_enabled == "false" enters paused state and runs paused loop branch
    await coord.start()
    try:
        for _ in range(30):
            if coord.engine_state == "paused" and coord.bus.history():
                break
            await asyncio.sleep(0.02)
        assert coord.engine_state == "paused"
        assert coord.current_activity == "Coordinator paused."
        assert coord.next_poll_at is None

        # 2. set_runner_enabled(True) from paused transitions to idle
        enabled_snap = await coord.set_runner_enabled(True)
        assert enabled_snap["engine_state"] == "idle"
        assert enabled_snap["quota_wait_until"] is None
    finally:
        with contextlib.suppress(Exception):
            await coord.stop()

    # 3. set_runner_enabled(True) from weekly_paused transitions to idle
    coord.engine_state = "weekly_paused"
    coord.quota_wait_until = "2026-12-23T16:00:00Z"
    resumed = await coord.set_runner_enabled(True)
    assert resumed["engine_state"] == "idle"
    assert resumed["quota_wait_until"] is None

    # 4. refresh_models() failure preserves current_activity
    coord._set_activity("Preserved before model error")
    agy.fail_models = True
    await coord.refresh_models()
    assert coord.current_activity == "Preserved before model error"
    agy.fail_models = False

    # 5. Zero-enabled-repos idle path in _select_next_task() and refresh_now()
    coord.engine_state = "idle"
    coord.last_poll_at = None
    assert await coord._select_next_task() is None
    assert coord.last_poll_at is not None

    idle_zero = await coord.refresh_now()
    assert idle_zero["current_activity"] == "Idle — no enabled repositories."

    # 6. refresh_now() preserves activity in weekly_paused and waiting_quota states
    db.set_setting("runner_enabled", "false")
    coord.engine_state = "weekly_paused"
    coord._set_activity("Weekly quota floor reached.")
    wp_snap = await coord.refresh_now()
    assert wp_snap["current_activity"] == "Weekly quota floor reached."

    db.set_setting("runner_enabled", "true")
    coord.engine_state = "waiting_quota"
    coord._set_activity("5h quota low; waiting.")
    wq_snap = await coord.refresh_now()
    assert wq_snap["current_activity"] == "5h quota low; waiting."

    # 7. refresh_now() with enabled repo in idle state -> "Idle — waiting for next poll."
    repo = db.add_repo("omega", str(repo_dir))
    coord.engine_state = "idle"
    idle_with_repo = await coord.refresh_now()
    assert idle_with_repo["current_activity"] == "Idle — waiting for next poll."

    # 8. refresh_now() when poll raises & active task is running preserves active step activity
    provider.fail_poll = True
    coord.active_task_id = 999
    coord._set_activity("Step 3: tool (pytest) [RUNNING]")
    coord.last_poll_at = None
    err_snap = await coord.refresh_now()
    assert err_snap["current_activity"] == "Step 3: tool (pytest) [RUNNING]"
    assert err_snap["last_poll_at"] is not None
    assert any(
        "Poll failed for omega" in ev["message"] and ev.get("is_current") is False
        for ev in coord.bus.history()
    )
    coord.active_task_id = None
    provider.fail_poll = False

    # 9. _ensure_quota_ready() paths clearing next_poll_at
    async def instant_sleep(_seconds: float) -> None:
        return None

    coord._sleep_wakeable = instant_sleep  # type: ignore[method-assign]

    coord.next_poll_at = "2026-12-17T22:00:00Z"
    agy.fail_quota = True
    assert await coord._ensure_quota_ready("agy") is False
    assert coord.engine_state == "waiting_quota"
    assert coord.next_poll_at is None
    agy.fail_quota = False

    coord.next_poll_at = "2026-12-17T22:00:00Z"
    agy.quota = make_quota(five_h=0.9, weekly=0.05)
    assert await coord._ensure_quota_ready("agy") is False
    assert coord.engine_state == "weekly_paused"
    assert coord.next_poll_at is None

    db.set_setting("runner_enabled", "true")
    coord.next_poll_at = "2026-12-17T22:00:00Z"
    agy.quota = make_quota(five_h=0.05, weekly=0.9)
    assert await coord._ensure_quota_ready("agy") is False
    assert coord.engine_state == "waiting_quota"
    assert coord.next_poll_at is None
    assert coord.quota_wait_until is None

    # Restore healthy quota and test _run_loop() zero-repo idle, task execution, and loop error
    agy.quota = make_quota(five_h=0.9, weekly=0.9)
    db.update_repo(repo["id"], enabled=False)

    coord2 = Coordinator(db, agents=agent_reg, task_providers=tp_reg)
    sleep_calls = 0

    async def waking_sleep(_seconds: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls >= 3:
            coord2._stop_requested = True

    coord2._sleep_wakeable = waking_sleep  # type: ignore[method-assign]

    orig_select = coord2._select_next_task
    loop_step = 0

    async def scripted_select() -> dict | None:
        nonlocal loop_step
        loop_step += 1
        if loop_step == 1:
            # First pass: zero enabled repos -> idle message "Idle — no enabled repositories."
            return await orig_select()
        if loop_step == 2:
            # Second pass: raise loop error to exercise exception branch + next_poll_at recovery
            raise RuntimeError("boom")
        if loop_step == 3:
            # Third pass: return a task to execute
            db.update_repo(repo["id"], enabled=True)
            provider.queued = [
                WorkItem(id="77", title="Loop task", url="https://github.com/o/r/issues/77")
            ]
            return await orig_select()
        provider.queued = []
        coord2._stop_requested = True
        return None

    agy.turns = [
        AgentTurnResult(
            status="SUCCESS",
            conversation_id="w-77",
            structured_output={
                "status": "done",
                "pr_number": 770,
                "pr_url": "https://github.com/o/r/pull/770",
                "branch": "feat/77",
                "worktree_dir": str(wt_dir),
                "summary": "Done",
            },
            response_text="",
            usage=TokenUsage(20, 10, 0, 0, 30),
            duration_seconds=1.0,
            num_turns=1,
        ),
        AgentTurnResult(
            status="SUCCESS",
            conversation_id="r-77",
            structured_output={
                "verdict": "APPROVE",
                "blocking_issues": [],
                "triaged_issue_urls": [],
                "summary": "Clean",
            },
            response_text="",
            usage=TokenUsage(10, 5, 0, 0, 15),
            duration_seconds=0.5,
            num_turns=1,
        ),
    ]
    coord2._select_next_task = scripted_select  # type: ignore[method-assign]
    await coord2._run_loop()

    assert any("Coordinator loop error: boom" in ev["message"] for ev in coord2.bus.history())
    assert coord2.next_poll_at is None
    finished_77 = [t for t in db.list_tasks() if t["issue_number"] == 77]
    assert len(finished_77) == 1
    assert finished_77[0]["status"] == "approved"


async def test_auto_worktree_prefetched_review_and_fast_fail_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Python worktree provisioning, commit/push, draft PR, fast-fail checks, and triage."""
    import subprocess

    def _git(cwd: Path, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True
        ).stdout.strip()

    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    repo_dir = tmp_path / "myproj"
    repo_dir.mkdir()
    _git(repo_dir, "init", "-b", "main")
    _git(repo_dir, "config", "user.email", "dev@example.com")
    _git(repo_dir, "config", "user.name", "Dev")
    (repo_dir / "Makefile").write_text("check:\n\t@python3 check_ok.py\n", encoding="utf-8")
    (repo_dir / "check_ok.py").write_text("print('ok')\n", encoding="utf-8")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "chore: init")
    _git(repo_dir, "remote", "add", "origin", str(remote))
    _git(repo_dir, "push", "-u", "origin", "main")
    _git(remote, "symbolic-ref", "HEAD", "refs/heads/main")
    _git(repo_dir, "fetch", "origin")
    _git(repo_dir, "remote", "set-head", "origin", "main")

    monkeypatch.setenv("AGENT_WORKTREES_DIR", str(tmp_path / "wt-root"))

    class RichTaskProvider(FakeTaskProvider):
        def __init__(self, queued: list[WorkItem]) -> None:
            super().__init__(queued)
            self.drafts: list[tuple[str, str, str, str]] = []
            self.updates: list[tuple[str, str | None, str | None]] = []
            self.followups: list[tuple[str, str, set[str]]] = []

        async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
            return WorkItem(
                id=str(item_id),
                title="chore(ci): harden dpf-check.yml safety and tff base-branch diff support",
                url="https://github.com/o/r/issues/11",
                body="Implement X cleanly.",
                labels=["enhancement", "auto-ready"],
            )

        async def create_draft_review(
            self,
            workspace: Path,
            *,
            branch: str,
            base_branch: str,
            title: str,
            body: str,
        ) -> tuple[int, str]:
            self.drafts.append((branch, base_branch, title, body))
            return 88, "https://github.com/o/r/pull/88"

        async def update_review(
            self,
            workspace: Path,
            review_id: str,
            *,
            title: str | None = None,
            body: str | None = None,
        ) -> None:
            self.updates.append((review_id, title, body))
            if self.drafts and body is not None:
                b, base, t, _ = self.drafts[-1]
                self.drafts[-1] = (b, base, title or t, body)

        async def get_review_context(self, workspace: Path, review_id: str) -> dict:
            latest_body = self.drafts[-1][3] if self.drafts else "Closes #11"
            latest_title = self.drafts[-1][2] if self.drafts else "feat: add X"
            latest_branch = (
                self.drafts[-1][0]
                if self.drafts
                else "chore/11-harden-dpf-check-yml-safety-and-tff-base"
            )
            return {
                "number": 88,
                "title": latest_title,
                "body": latest_body,
                "head_branch": latest_branch,
                "base_branch": "main",
                "files": ["feature.txt"],
                "diff": "+hello",
            }

        async def create_followup_item(
            self,
            workspace: Path,
            *,
            title: str,
            body: str,
            labels: list[str] | None = None,
            excluded_labels: set[str] | None = None,
        ) -> str:
            self.followups.append((title, body, set(excluded_labels or set())))
            return "https://github.com/o/r/issues/99"

    class ScriptedGitAgent(FakeAgentProvider):
        async def run_turn(
            self,
            request: AgentTurnRequest,
            on_event: EventCallback | None = None,
        ) -> AgentTurnResult:
            res = await super().run_turn(request, on_event=on_event)
            if len(self.requests) == 1:
                # Worker writes a failing check first so round 1 pre-review fast-fails!
                _git(request.workdir, "config", "user.email", "dev@example.com")
                _git(request.workdir, "config", "user.name", "Dev")
                (request.workdir / "check_ok.py").write_text(
                    "import sys; sys.exit(1)\n", encoding="utf-8"
                )
            elif len(self.requests) == 2:
                # Fix turn repairs the check without running git commit/push
                (request.workdir / "check_ok.py").write_text("print('fixed')\n", encoding="utf-8")
            return res

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    db.add_repo("myproj", str(repo_dir), max_rounds=3)

    provider = RichTaskProvider(
        queued=[
            WorkItem(
                id="11",
                title="chore(ci): harden dpf-check.yml safety and tff base-branch diff support",
                url="https://github.com/o/r/issues/11",
            )
        ]
    )
    agy = ScriptedGitAgent(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-11",
                structured_output={
                    "status": "done",
                    "pr_number": 0,
                    "pr_url": "",
                    "branch": "",
                    "worktree_dir": "",
                    "summary": "Implemented CI workflow safety improvements.",
                    "pr_title": "chore(ci): harden dpf-check.yml for tff (closes #11)",
                    "commit_message": "chore(ci): harden dpf-check.yml for tff (closes #11)",
                    "pr_changes": [
                        "Added `fetch-depth: 0` to `actions/checkout@v4`",
                        "Bound `PRODUCT: ${{ matrix.product }}` via `env:`",
                    ],
                    "verification_notes": ["`make check`: ran verification script"],
                },
                response_text="",
                usage=TokenUsage(100, 20, 0, 0, 120),
                duration_seconds=2.0,
                num_turns=1,
            ),
            # Note: Review round 1 is skipped entirely because pre-review `make check` fails!
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-11",
                structured_output={
                    "status": "done",
                    "pr_number": 88,
                    "pr_url": "https://github.com/o/r/pull/88",
                    "branch": "chore/11-harden-dpf-check-yml-safety-and-tff-base",
                    "worktree_dir": "",
                    "summary": "Fixed check",
                    "commit_message": "fix: repair check script (closes #11)",
                },
                response_text="",
                usage=TokenUsage(50, 10, 0, 0, 60),
                duration_seconds=1.0,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="r-11",
                structured_output={
                    "verdict": "APPROVE",
                    "blocking_issues": [],
                    "triaged_issue_urls": [],
                    "summary": "Clean",
                    "non_blocking_issues": [
                        "non-dict entry",
                        {"title": "chore: polish", "body": "Minor cleanup"},
                        {"title": "", "body": "skip empty"},
                    ],
                },
                response_text="",
                usage=TokenUsage(40, 10, 0, 0, 50),
                duration_seconds=1.0,
                num_turns=1,
            ),
        ],
    )

    agent_reg, tp_reg = make_registries([agy], provider)
    coord = Coordinator(db, agents=agent_reg, task_providers=tp_reg)

    # Spy on run_repo_checks to confirm round-1 review reuses the implement-phase cached check
    import atc.coordinator as coord_mod

    orig_run_checks = coord_mod.run_repo_checks
    check_calls = 0

    async def counting_run_checks(wt_path: Path, *, timeout_seconds: float = 300.0):
        nonlocal check_calls
        check_calls += 1
        return await orig_run_checks(wt_path, timeout_seconds=timeout_seconds)

    monkeypatch.setattr("atc.coordinator.run_repo_checks", counting_run_checks)

    task = await coord._select_next_task()
    assert task is not None
    await coord._execute_task(task)

    finished = db.get_task(task["id"])
    assert finished is not None
    assert finished["status"] == "approved"
    assert finished["pr_number"] == 88
    assert finished["round"] == 2
    assert check_calls == 2  # once after implement, reused on review r1, once after fix r1!
    assert len(agy.requests) == 3  # implement, fix, review r2 (review r1 fast-failed!)
    assert agy.requests[0].mode == "auto"
    assert agy.requests[0].add_dirs == [repo_dir]
    assert agy.requests[1].mode == "auto"  # fix turn
    assert agy.requests[2].mode == "auto"  # review turn
    assert "Pre-fetched Issue #11" in agy.requests[0].prompt
    assert "Do NOT run `git commit`" in agy.requests[1].prompt
    assert "Pre-fetched PR Context" in agy.requests[2].prompt
    assert "Pre-run Automated Checks" in agy.requests[2].prompt
    assert len(provider.drafts) == 1
    draft_branch, draft_base, draft_title, final_body = provider.drafts[0]
    assert draft_branch == "chore/11-harden-dpf-check-yml-safety-and-tff-base"
    assert draft_base == "main"
    assert draft_title == "chore(ci): harden dpf-check.yml for tff"
    assert "(closes #11)" not in draft_title.lower()
    assert "- Added `fetch-depth: 0` to `actions/checkout@v4`" in final_body
    assert "- Bound `PRODUCT: ${{ matrix.product }}` via `env:`" in final_body
    assert "- `make check`: ran verification script" in final_body
    assert "**PASS**" in final_body
    assert "**FAIL**" not in final_body
    assert final_body.endswith("Closes #11\n")
    assert len(provider.updates) == 1
    assert provider.updates[0][0] == "88"
    assert "**PASS**" in (provider.updates[0][2] or "")
    assert "**PASS**" in agy.requests[2].prompt
    assert len(provider.followups) == 1
    assert provider.followups[0][0] == "chore: polish"
    assert "auto-ready" in provider.followups[0][2]

    # Verify branch was pushed to bare remote and commit subjects omit `(closes #11)`
    assert draft_branch in _git(remote, "branch", "--list")
    commit_subjects = _git(remote, "log", draft_branch, "-n", "2", "--format=%s").splitlines()
    assert commit_subjects[0] == "fix: repair check script"
    assert commit_subjects[1] == "chore(ci): harden dpf-check.yml for tff"
    assert coord._last_check_results == {}


async def test_auto_worktree_failure_and_prereview_max_rounds_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover provision failure, commit/PR failure, and pre-review check max_rounds escalation."""
    import subprocess

    repo_dir = tmp_path / "edgeproj"
    repo_dir.mkdir()
    for cmd in (
        ["git", "init", "-b", "main"],
        ["git", "config", "user.email", "d@e.com"],
        ["git", "config", "user.name", "D"],
    ):
        subprocess.run(cmd, cwd=str(repo_dir), check=True, capture_output=True)
    (repo_dir / "Makefile").write_text("check:\n\t@exit 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True
    )

    monkeypatch.setenv("AGENT_WORKTREES_DIR", str(tmp_path / "wt-edge"))
    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    repo = db.add_repo("edgeproj", str(repo_dir), max_rounds=1)

    # 1) Worktree provision failure -> failed
    async def fail_provision(*args, **kwargs):
        raise RuntimeError("worktree boom")

    monkeypatch.setattr("atc.coordinator.provision_worktree", fail_provision)
    provider = FakeTaskProvider(
        queued=[WorkItem(id="1", title="T1", url="https://github.com/o/r/issues/1")]
    )
    agy = FakeAgentProvider("agy", make_quota(), [])
    agent_reg, tp_reg = make_registries([agy], provider)
    coord = Coordinator(db, agents=agent_reg, task_providers=tp_reg)
    t1 = await coord._select_next_task()
    assert t1 is not None
    await coord._execute_task(t1)
    t1_done = db.get_task(t1["id"])
    assert t1_done is not None and t1_done["status"] == "failed"

    # 2) Pre-review check failure at max_rounds=1 -> needs_human
    t2 = db.create_task(
        repo["id"],
        2,
        issue_title="T2",
        status="reviewing",
        phase="review",
        round_num=1,
        max_rounds=1,
    )
    db.update_task(t2["id"], pr_number=5, worktree_dir=str(repo_dir), branch="feat/2")
    await coord._execute_task(db.get_task(t2["id"]) or t2)
    t2_done = db.get_task(t2["id"])
    assert t2_done is not None and t2_done["status"] == "needs_human"

    # 3) Worker succeeds with no commits ahead -> needs_human
    monkeypatch.undo()
    monkeypatch.setenv("AGENT_WORKTREES_DIR", str(tmp_path / "wt-edge"))
    t3 = db.create_task(repo["id"], 3, issue_title="T3", status="queued", phase="implement")
    agy.turns = [
        AgentTurnResult(
            status="SUCCESS",
            conversation_id="w3",
            structured_output={
                "status": "done",
                "pr_number": 0,
                "pr_url": "",
                "branch": "",
                "worktree_dir": "",
                "summary": "Nothing changed",
            },
            response_text="",
            usage=TokenUsage(10, 5, 0, 0, 15),
            duration_seconds=0.5,
            num_turns=1,
        )
    ]
    await coord._execute_task(db.get_task(t3["id"]) or t3)
    t3_done = db.get_task(t3["id"])
    assert t3_done is not None and t3_done["status"] == "needs_human"

    # 4) Draft PR creation failure & fix commit/push failure -> needs_human
    from atc.workflow import CommitPushResult

    async def ok_cp(*args, **kwargs):
        return CommitPushResult(
            committed=True, commit_sha="abc", pushed=True, has_changes_ahead=True
        )

    async def fail_cp(*args, **kwargs):
        return CommitPushResult(
            committed=False, commit_sha="", pushed=False, has_changes_ahead=False, error="push err"
        )

    class FailDraftProvider(FakeTaskProvider):
        async def create_draft_review(self, *args, **kwargs):
            raise TaskProviderError("gh pr create failed")

    monkeypatch.setattr("atc.coordinator.commit_and_push_worktree", ok_cp)
    fail_agents, fail_tps = make_registries([agy], FailDraftProvider())
    coord_fail_pr = Coordinator(db, agents=fail_agents, task_providers=fail_tps)
    t4 = db.create_task(repo["id"], 4, issue_title="T4", status="queued", phase="implement")
    agy.turns = [
        AgentTurnResult(
            status="SUCCESS",
            conversation_id="w4",
            structured_output={
                "status": "done",
                "pr_number": 0,
                "pr_url": "",
                "branch": "",
                "worktree_dir": "",
                "summary": "Changed",
            },
            response_text="",
            usage=TokenUsage(10, 5, 0, 0, 15),
            duration_seconds=0.5,
            num_turns=1,
        )
    ]
    await coord_fail_pr._execute_task(db.get_task(t4["id"]) or t4)
    t4_done = db.get_task(t4["id"])
    assert t4_done is not None and t4_done["status"] == "needs_human"

    # 4b) Auto-worktree with provider lacking create_draft_review & pr_number=0 -> needs_human
    t4b = db.create_task(repo["id"], 40, issue_title="T4b", status="queued", phase="implement")
    agy.turns = [
        AgentTurnResult(
            status="SUCCESS",
            conversation_id="w4b",
            structured_output={
                "status": "done",
                "pr_number": 0,
                "pr_url": "",
                "branch": "",
                "worktree_dir": "",
                "summary": "No draft helper",
            },
            response_text="",
            usage=TokenUsage(10, 5, 0, 0, 15),
            duration_seconds=0.5,
            num_turns=1,
        )
    ]
    await coord._execute_task(db.get_task(t4b["id"]) or t4b)
    t4b_done = db.get_task(t4b["id"])
    assert t4b_done is not None and t4b_done["status"] == "needs_human"

    monkeypatch.setattr("atc.coordinator.commit_and_push_worktree", fail_cp)
    t5 = db.create_task(repo["id"], 5, issue_title="T5", status="fixing", phase="fix")
    db.update_task(t5["id"], pr_number=55, worktree_dir=str(repo_dir), branch="feat/5")
    agy.turns = [
        AgentTurnResult(
            status="SUCCESS",
            conversation_id="w5",
            structured_output={
                "status": "done",
                "pr_number": 55,
                "pr_url": "",
                "branch": "feat/5",
                "worktree_dir": str(repo_dir),
                "summary": "Fixed",
            },
            response_text="",
            usage=TokenUsage(10, 5, 0, 0, 15),
            duration_seconds=0.5,
            num_turns=1,
        )
    ]
    await coord._execute_task(db.get_task(t5["id"]) or t5)
    t5_done = db.get_task(t5["id"])
    assert t5_done is not None and t5_done["status"] == "needs_human"


async def test_pre_pr_push_hook_failure_self_heals_and_exhaustion_escalates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-PR push hook failures route to worker fix rounds; auth errors or max_rounds escalate."""
    import subprocess

    from atc.workflow import CommitPushResult

    repo_dir = tmp_path / "proj"
    repo_dir.mkdir()
    for cmd in (
        ["git", "init", "-b", "main"],
        ["git", "config", "user.email", "d@e.com"],
        ["git", "config", "user.name", "D"],
    ):
        subprocess.run(cmd, cwd=str(repo_dir), check=True, capture_output=True)
    (repo_dir / "README.md").write_text("# Demo\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True
    )

    monkeypatch.setenv("AGENT_WORKTREES_DIR", str(tmp_path / "wt-heal"))

    class DraftCapableProvider(FakeTaskProvider):
        def __init__(self, queued=None):
            super().__init__(queued=queued)
            self.drafts: list[tuple[str, str, str, str]] = []

        async def get_review_context(self, workspace: Path, review_id: str) -> dict:
            return {
                "number": int(review_id),
                "title": "feat: fix",
                "body": "Closes #1",
                "head_branch": "feat/1",
                "base_branch": "main",
                "files": ["a.py"],
                "diff": "+x",
            }

        async def create_draft_review(
            self, workspace: Path, *, branch: str, base_branch: str, title: str, body: str
        ) -> tuple[int, str]:
            self.drafts.append((branch, base_branch, title, body))
            return 77, "https://github.com/o/r/pull/77"

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    repo = db.add_repo("proj", str(repo_dir), max_rounds=3)

    # 1) Implement push fails on pre-push hook -> worker fix -> push succeeds -> PR -> APPROVE
    push_calls = 0

    async def heal_cp(*args, **kwargs):
        nonlocal push_calls
        push_calls += 1
        if push_calls == 1:
            return CommitPushResult(
                committed=True,
                commit_sha="sha1",
                pushed=False,
                has_changes_ahead=True,
                error=(
                    "git push failed: pre-push hook: "
                    "ModuleNotFoundError: No module named 'sqlmesh'"
                ),
                error_stage="git_push",
            )
        return CommitPushResult(
            committed=True, commit_sha="sha2", pushed=True, has_changes_ahead=True
        )

    monkeypatch.setattr("atc.coordinator.commit_and_push_worktree", heal_cp)
    provider1 = DraftCapableProvider(
        queued=[WorkItem(id="10", title="Fix bug", url="https://github.com/o/r/issues/10")]
    )
    agy1 = FakeAgentProvider(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-10",
                structured_output={
                    "status": "done",
                    "pr_number": 0,
                    "pr_url": "",
                    "branch": "",
                    "worktree_dir": "",
                    "summary": "Initial fix",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-10",
                structured_output={
                    "status": "done",
                    "pr_number": 0,
                    "pr_url": "",
                    "branch": "",
                    "worktree_dir": "",
                    "summary": "Synced extras and fixed tests",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="r-10",
                structured_output={
                    "verdict": "APPROVE",
                    "blocking_issues": [],
                    "summary": "LGTM",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
        ],
    )
    ag1, tp1 = make_registries([agy1], provider1)
    coord1 = Coordinator(db, agents=ag1, task_providers=tp1)
    t1 = await coord1._select_next_task()
    assert t1 is not None
    await coord1._execute_task(t1)
    t1_done = db.get_task(t1["id"])
    assert t1_done is not None
    assert t1_done["status"] == "approved"
    assert t1_done["pr_number"] == 77
    assert t1_done["round"] == 1
    assert push_calls == 2
    assert len(agy1.requests) == 3
    assert "pre-PR commit/push checks" in agy1.requests[1].prompt
    assert "ModuleNotFoundError" in agy1.requests[1].prompt

    # 2) Repeated hook failures exhaust max_rounds=2 -> needs_human with structured comment
    proj2_dir = tmp_path / "proj2"
    proj2_dir.mkdir()
    repo2 = db.add_repo("proj2", str(proj2_dir), max_rounds=2)
    for cmd in (
        ["git", "init", "-b", "main"],
        ["git", "config", "user.email", "d@e.com"],
        ["git", "config", "user.name", "D"],
    ):
        subprocess.run(cmd, cwd=str(proj2_dir), check=True, capture_output=True)
    (proj2_dir / "README.md").write_text("# Demo\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(proj2_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=str(proj2_dir), check=True, capture_output=True
    )

    async def always_hook_fail(*args, **kwargs):
        return CommitPushResult(
            committed=True,
            commit_sha="sha",
            pushed=False,
            has_changes_ahead=True,
            error="git push failed: pre-push pytest failed: 3 failed",
            error_stage="git_push",
        )

    monkeypatch.setattr("atc.coordinator.commit_and_push_worktree", always_hook_fail)
    provider2 = DraftCapableProvider()
    agy2 = FakeAgentProvider(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-20",
                structured_output={
                    "status": "done",
                    "pr_number": 0,
                    "pr_url": "",
                    "branch": "",
                    "worktree_dir": "",
                    "summary": "Attempt 1",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-20",
                structured_output={
                    "status": "done",
                    "pr_number": 0,
                    "pr_url": "",
                    "branch": "",
                    "worktree_dir": "",
                    "summary": "Attempt 2",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
        ],
    )
    ag2, tp2 = make_registries([agy2], provider2)
    coord2 = Coordinator(db, agents=ag2, task_providers=tp2)
    t2 = await coord2.trigger_issue(repo2["id"], 20)
    await coord2._execute_task(t2)
    t2_done = db.get_task(t2["id"])
    assert t2_done is not None
    assert t2_done["status"] == "needs_human"
    assert t2_done["blocking_issues"]
    assert "### Action Needed:" in provider2.comments[-1][2]

    # 3) Retry with no guidance routes pre-PR needs_human with worktree session to fix
    retried_no_guidance = await coord2.retry_task(t2_done["id"])
    assert retried_no_guidance["phase"] == "fix"
    assert retried_no_guidance["round"] == 1

    # 4) Retry with explicit guidance injects guidance into fix prompt and clears it after turn
    db.update_task(t2_done["id"], status="needs_human", error_message="still failed")
    retried_guided = await coord2.retry_task(
        t2_done["id"], guidance="Run uv sync --all-extras before pytest"
    )
    assert retried_guided["phase"] == "fix"
    assert retried_guided["human_guidance"] == "Run uv sync --all-extras before pytest"

    async def ok_cp_after_guidance(*args, **kwargs):
        return CommitPushResult(
            committed=True, commit_sha="sha3", pushed=True, has_changes_ahead=True
        )

    monkeypatch.setattr("atc.coordinator.commit_and_push_worktree", ok_cp_after_guidance)
    agy2.turns = [
        AgentTurnResult(
            status="SUCCESS",
            conversation_id="w-20",
            structured_output={
                "status": "done",
                "pr_number": 0,
                "pr_url": "",
                "branch": "",
                "worktree_dir": "",
                "summary": "Fixed with guidance",
            },
            response_text="",
            usage=TokenUsage(10, 5, 0, 0, 15),
            duration_seconds=0.5,
            num_turns=1,
        ),
        AgentTurnResult(
            status="SUCCESS",
            conversation_id="r-20",
            structured_output={"verdict": "APPROVE", "blocking_issues": [], "summary": "OK"},
            response_text="",
            usage=TokenUsage(10, 5, 0, 0, 15),
            duration_seconds=0.5,
            num_turns=1,
        ),
    ]
    await coord2._execute_task(retried_guided)
    t2_final = db.get_task(t2_done["id"])
    assert t2_final is not None
    assert t2_final["status"] == "approved"
    assert t2_final["human_guidance"] == ""
    assert "Run uv sync --all-extras before pytest" in agy2.requests[-2].prompt

    # 5) Non-recoverable git_push auth error escalates immediately without fix round
    async def auth_fail_cp(*args, **kwargs):
        return CommitPushResult(
            committed=True,
            commit_sha="sha-auth",
            pushed=False,
            has_changes_ahead=True,
            error="git push failed: fatal: Authentication failed for 'https://github.com/o/r.git'",
            error_stage="git_push",
        )

    monkeypatch.setattr("atc.coordinator.commit_and_push_worktree", auth_fail_cp)
    agy3 = FakeAgentProvider(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-30",
                structured_output={
                    "status": "done",
                    "pr_number": 0,
                    "pr_url": "",
                    "branch": "",
                    "worktree_dir": "",
                    "summary": "Done",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
        ],
    )
    ag3, tp3 = make_registries([agy3], DraftCapableProvider())
    coord3 = Coordinator(db, agents=ag3, task_providers=tp3)
    t3 = await coord3.trigger_issue(repo["id"], 30)
    await coord3._execute_task(t3)
    t3_done = db.get_task(t3["id"])
    assert t3_done is not None
    assert t3_done["status"] == "needs_human"
    assert len(agy3.requests) == 1


class CICheckTaskProvider(FakeTaskProvider):
    def __init__(
        self,
        queued: list[WorkItem] | None = None,
        ci_sequence: list[CICheckResult | Exception] | None = None,
    ) -> None:
        super().__init__(queued=queued)
        self.ci_sequence: list[CICheckResult | Exception] = list(ci_sequence or [])
        self.ci_calls: list[tuple[str, str, bool]] = []

    async def get_review_checks(
        self,
        workspace: Path,
        review_id: str,
        *,
        expected_sha: str = "",
        include_failure_logs: bool = False,
    ) -> CICheckResult:
        self.ci_calls.append((review_id, expected_sha, include_failure_logs))
        if not self.ci_sequence:
            return CICheckResult(status="none", summary="No CI checks reported")
        item = self.ci_sequence.pop(0) if len(self.ci_sequence) > 1 else self.ci_sequence[0]
        if isinstance(item, Exception):
            raise item
        return item


async def test_ci_gate_pending_then_passed_none_and_disabled(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    wt_dir = tmp_path / "wt-1"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    db.set_setting("ci_poll_interval_sec", "0.01")
    db.set_setting("ci_timeout_sec", "5")
    repo = db.add_repo("repo", str(repo_dir), max_rounds=2)

    def _impl_res(pr_num: int) -> AgentTurnResult:
        return AgentTurnResult(
            status="SUCCESS",
            conversation_id=f"w-{pr_num}",
            structured_output={
                "status": "done",
                "pr_number": pr_num,
                "pr_url": f"https://github.com/o/r/pull/{pr_num}",
                "branch": f"feat/{pr_num}-ci",
                "worktree_dir": str(wt_dir),
                "summary": "Done",
            },
            response_text="",
            usage=TokenUsage(10, 5, 0, 0, 15),
            duration_seconds=0.2,
            num_turns=1,
        )

    def _approve_res() -> AgentTurnResult:
        return AgentTurnResult(
            status="SUCCESS",
            conversation_id="r-1",
            structured_output={"verdict": "APPROVE", "blocking_issues": [], "summary": "LGTM"},
            response_text="",
            usage=TokenUsage(10, 5, 0, 0, 15),
            duration_seconds=0.2,
            num_turns=1,
        )

    # 1) Pending -> Passed promotes PR and completes task
    provider1 = CICheckTaskProvider(
        ci_sequence=[
            CICheckResult(
                status="pending",
                checks=[CICheckItem("test (3.13)", "pending")],
                summary="0/1 passed, 1 pending",
            ),
            CICheckResult(
                status="passed",
                checks=[CICheckItem("test (3.13)", "pass", conclusion="SUCCESS")],
                summary="1/1 checks passed",
            ),
        ]
    )
    agy1 = FakeAgentProvider("agy", make_quota(), [_impl_res(101), _approve_res()])
    ag1, tp1 = make_registries([agy1], provider1)
    coord1 = Coordinator(db, agents=ag1, task_providers=tp1)
    t1 = await coord1.trigger_issue(repo["id"], 1)
    await coord1._execute_task(t1)
    t1_done = db.get_task(t1["id"])
    assert t1_done is not None
    assert t1_done["status"] == "approved"
    assert provider1.ready_reviews == ["101"]
    assert len(provider1.ci_calls) == 2

    # 2) Repo with no CI ("none") re-checks once and approves cleanly
    provider2 = CICheckTaskProvider(
        ci_sequence=[CICheckResult(status="none", summary="No CI checks reported")]
    )
    agy2 = FakeAgentProvider("agy", make_quota(), [_impl_res(102), _approve_res()])
    ag2, tp2 = make_registries([agy2], provider2)
    coord2 = Coordinator(db, agents=ag2, task_providers=tp2)
    t2 = await coord2.trigger_issue(repo["id"], 2)
    await coord2._execute_task(t2)
    t2_done = db.get_task(t2["id"])
    assert t2_done is not None
    assert t2_done["status"] == "approved"
    assert provider2.ready_reviews == ["102"]
    assert len(provider2.ci_calls) == 2

    # 3) ci_checks_enabled = "false" skips get_review_checks
    db.set_setting("ci_checks_enabled", "false")
    provider3 = CICheckTaskProvider(
        ci_sequence=[CICheckResult(status="failed", summary="Should be ignored")]
    )
    agy3 = FakeAgentProvider("agy", make_quota(), [_impl_res(103), _approve_res()])
    ag3, tp3 = make_registries([agy3], provider3)
    coord3 = Coordinator(db, agents=ag3, task_providers=tp3)
    t3 = await coord3.trigger_issue(repo["id"], 3)
    await coord3._execute_task(t3)
    t3_done = db.get_task(t3["id"])
    assert t3_done is not None
    assert t3_done["status"] == "approved"
    assert provider3.ready_reviews == ["103"]
    assert provider3.ci_calls == []


async def test_ci_gate_failure_self_heals_then_approves(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    wt_dir = tmp_path / "wt-ci"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    db.set_setting("ci_poll_interval_sec", "0.01")
    repo = db.add_repo("repo", str(repo_dir), max_rounds=3)

    failed_item = CICheckItem(
        name="test (3.13)",
        status="fail",
        workflow="CI",
        url="https://github.com/o/r/actions/runs/50/job/99",
        conclusion="FAILURE",
    )
    provider = CICheckTaskProvider(
        ci_sequence=[
            CICheckResult(
                status="failed",
                checks=[failed_item],
                summary="1 check(s) failed: test (3.13)",
            ),
            CICheckResult(
                status="failed",
                checks=[failed_item],
                summary="1 check(s) failed: test (3.13)",
                failed_logs="### CI: test (3.13)\nFAILED test_bruin.py::test_loop",
            ),
            CICheckResult(
                status="passed",
                checks=[CICheckItem("test (3.13)", "pass", workflow="CI", conclusion="SUCCESS")],
                summary="1/1 checks passed",
            ),
        ]
    )
    agy = FakeAgentProvider(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-ci",
                structured_output={
                    "status": "done",
                    "pr_number": 556,
                    "pr_url": "https://github.com/o/r/pull/556",
                    "branch": "fix/542-symlinks",
                    "worktree_dir": str(wt_dir),
                    "summary": "Implemented fix",
                },
                response_text="",
                usage=TokenUsage(20, 10, 0, 0, 30),
                duration_seconds=0.5,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="r-1",
                structured_output={"verdict": "APPROVE", "blocking_issues": [], "summary": "LGTM"},
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-ci",
                structured_output={
                    "status": "done",
                    "pr_number": 556,
                    "pr_url": "https://github.com/o/r/pull/556",
                    "branch": "fix/542-symlinks",
                    "worktree_dir": str(wt_dir),
                    "summary": "Fixed 3.13 compatibility",
                },
                response_text="",
                usage=TokenUsage(20, 10, 0, 0, 30),
                duration_seconds=0.5,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="r-2",
                structured_output={"verdict": "APPROVE", "blocking_issues": [], "summary": "LGTM"},
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
        ],
    )
    ag, tp = make_registries([agy], provider)
    coord = Coordinator(db, agents=ag, task_providers=tp)
    task = await coord.trigger_issue(repo["id"], 542)
    await coord._execute_task(task)

    finished = db.get_task(task["id"])
    assert finished is not None
    assert finished["status"] == "approved"
    assert finished["round"] == 2
    assert provider.ready_reviews == ["556"]
    assert provider.ci_calls[0][2] is False
    assert provider.ci_calls[1][2] is True
    assert provider.ci_calls[2][2] is False

    # Fix turn prompt received CI failure summary, logs, and matrix hint
    fix_prompt = agy.requests[2].prompt
    assert "Remote CI checks failed on PR #556 (round 1)." in fix_prompt
    assert "FAILED test_bruin.py::test_loop" in fix_prompt
    assert "CI matrix differences" in fix_prompt


async def test_ci_gate_exhaustion_timeout_and_provider_error_escalate(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    wt_dir = tmp_path / "wt-esc"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    db.set_setting("ci_poll_interval_sec", "0.05")
    db.set_setting("ci_timeout_sec", "1")
    repo = db.add_repo("repo", str(repo_dir), max_rounds=1)

    def _turns(pr_num: int) -> list[AgentTurnResult]:
        return [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id=f"w-{pr_num}",
                structured_output={
                    "status": "done",
                    "pr_number": pr_num,
                    "pr_url": f"https://github.com/o/r/pull/{pr_num}",
                    "branch": f"fix/{pr_num}",
                    "worktree_dir": str(wt_dir),
                    "summary": "Done",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.1,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id=f"r-{pr_num}",
                structured_output={"verdict": "APPROVE", "blocking_issues": [], "summary": "OK"},
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.1,
                num_turns=1,
            ),
        ]

    # 1) CI failure on max_rounds=1 -> needs_human, PR stays draft
    provider_fail = CICheckTaskProvider(
        ci_sequence=[
            CICheckResult(
                status="failed",
                checks=[CICheckItem("test (3.13)", "fail", workflow="CI", conclusion="FAILURE")],
                summary="1 check(s) failed: test (3.13)",
                failed_logs="AssertionError",
            )
        ]
    )
    ag1, tp1 = make_registries([FakeAgentProvider("agy", make_quota(), _turns(201))], provider_fail)
    coord1 = Coordinator(db, agents=ag1, task_providers=tp1)
    t1 = await coord1.trigger_issue(repo["id"], 11)
    await coord1._execute_task(t1)
    t1_done = db.get_task(t1["id"])
    assert t1_done is not None
    assert t1_done["status"] == "needs_human"
    assert provider_fail.ready_reviews == []
    assert "CI checks failed on PR #201" in t1_done["error_message"]

    # 2) CI stays pending past timeout -> needs_human, PR stays draft
    provider_timeout = CICheckTaskProvider(
        ci_sequence=[
            CICheckResult(
                status="pending",
                checks=[CICheckItem("test (3.13)", "pending")],
                summary="0/1 passed, 1 pending",
            )
        ]
    )
    ag2, tp2 = make_registries(
        [FakeAgentProvider("agy", make_quota(), _turns(202))], provider_timeout
    )
    coord2 = Coordinator(db, agents=ag2, task_providers=tp2)
    t2 = await coord2.trigger_issue(repo["id"], 12)
    await coord2._execute_task(t2)
    t2_done = db.get_task(t2["id"])
    assert t2_done is not None
    assert t2_done["status"] == "needs_human"
    assert provider_timeout.ready_reviews == []
    assert "timed out" in t2_done["error_message"]

    # 3) Provider error querying CI -> needs_human, PR stays draft
    provider_err = CICheckTaskProvider(ci_sequence=[TaskProviderError("gh network error")])
    ag3, tp3 = make_registries([FakeAgentProvider("agy", make_quota(), _turns(203))], provider_err)
    coord3 = Coordinator(db, agents=ag3, task_providers=tp3)
    t3 = await coord3.trigger_issue(repo["id"], 13)
    await coord3._execute_task(t3)
    t3_done = db.get_task(t3["id"])
    assert t3_done is not None
    assert t3_done["status"] == "needs_human"
    assert provider_err.ready_reviews == []
    assert "could not be verified" in t3_done["error_message"]


async def test_ci_gate_cancellation_while_waiting(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    wt_dir = tmp_path / "wt-cancel"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    db.set_setting("ci_poll_interval_sec", "5")
    db.set_setting("ci_timeout_sec", "60")
    repo = db.add_repo("repo", str(repo_dir), max_rounds=2)

    waiting_started = asyncio.Event()

    class BlockingCIProvider(FakeTaskProvider):
        async def get_review_checks(
            self,
            workspace: Path,
            review_id: str,
            *,
            expected_sha: str = "",
            include_failure_logs: bool = False,
        ) -> CICheckResult:
            waiting_started.set()
            return CICheckResult(
                status="pending",
                checks=[CICheckItem("test", "pending")],
                summary="0/1 passed, 1 pending",
            )

    provider = BlockingCIProvider()
    agy = FakeAgentProvider(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-c",
                structured_output={
                    "status": "done",
                    "pr_number": 301,
                    "pr_url": "https://github.com/o/r/pull/301",
                    "branch": "feat/301",
                    "worktree_dir": str(wt_dir),
                    "summary": "Done",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.1,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="r-c",
                structured_output={"verdict": "APPROVE", "blocking_issues": [], "summary": "OK"},
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.1,
                num_turns=1,
            ),
        ],
    )
    ag, tp = make_registries([agy], provider)
    coord = Coordinator(db, agents=ag, task_providers=tp)
    task = await coord.trigger_issue(repo["id"], 301)

    exec_task = asyncio.create_task(coord._execute_task(task))
    await asyncio.wait_for(waiting_started.wait(), timeout=2.0)
    # Give _wait_for_ci_checks a tick to enter asyncio.sleep inside _active_turn_task
    await asyncio.sleep(0.02)
    cancelled = await coord.cancel_active_task()
    assert cancelled is True
    await exec_task

    t_done = db.get_task(task["id"])
    assert t_done is not None
    assert t_done["status"] == "cancelled"
    assert provider.ready_reviews == []


async def test_followup_chat_streams_persists_and_works_when_weekly_paused(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "repo"
    wt_dir = tmp_path / "wt-chat"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "false")
    repo = db.add_repo("repo", str(repo_dir), max_rounds=3)
    task = db.create_task(
        repo["id"],
        542,
        issue_title="Bound symlinked pipeline",
        status="approved",
        phase="done",
        round_num=2,
        max_rounds=3,
    )
    db.update_task(
        task["id"],
        worker_conv_id="conv-17db",
        pr_number=556,
        pr_url="https://github.com/tjirab/tff/pull/556",
        branch="feat/542-symlinks",
        worktree_dir=str(wt_dir),
    )

    class StreamingAgent(FakeAgentProvider):
        async def run_turn(self, request, on_event=None):
            self.requests.append(request)
            if on_event:
                await on_event({"event": "init", "conversation_id": "conv-17db"})
                await on_event(
                    {
                        "event": "step_update",
                        "step_update": {
                            "step_index": 0,
                            "step_type": "user_input",
                            "state": "DONE",
                            "duration_seconds": 0.0,
                        },
                    }
                )
                await on_event(
                    {
                        "event": "step_update",
                        "step_update": {
                            "step_index": 1,
                            "step_type": "agent_response",
                            "state": "DONE",
                            "text_delta": "Checked 3.13 ",
                            "duration_seconds": 0.3,
                            "start_offset_seconds": 0.1,
                            "usage": {
                                "input_tokens": 20,
                                "output_tokens": 10,
                                "total_tokens": 30,
                            },
                        },
                    }
                )
                await on_event(
                    {
                        "event": "step_update",
                        "step_update": {
                            "step_index": 2,
                            "step_type": "agent_response",
                            "state": "DONE",
                            "text_delta": "failure cause.",
                            "duration_seconds": 0.2,
                            "usage": {
                                "input_tokens": 25,
                                "output_tokens": 15,
                                "total_tokens": 40,
                            },
                        },
                    }
                )
            return self.turns.pop(0)

    agy = StreamingAgent(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="conv-17db",
                structured_output=None,
                response_text="Checked 3.13 failure cause.",
                usage=TokenUsage(45, 25, 0, 0, 70),
                duration_seconds=0.5,
                num_turns=1,
            )
        ],
    )
    ag, tp = make_registries([agy], FakeTaskProvider())
    coord = Coordinator(db, agents=ag, task_providers=tp)
    coord.engine_state = "weekly_paused"

    queue = coord.bus.subscribe()
    try:
        res = await coord.followup_task(
            task["id"], "Why did CI fail on Python 3.13?", reverify=False
        )
        assert res["mode"] == "chat"
        assert res["running"] is True
        assert res["user_message"]["role"] == "user"

        # Busy guard rejects a concurrent follow-up while the first turn is running
        with pytest.raises(CoordinatorConflictError):
            await coord.followup_task(task["id"], "Second message", reverify=False)

        assert coord._manual_task is not None
        await coord._manual_task

        events: list[dict] = []
        while not queue.empty():
            events.append(queue.get_nowait())
    finally:
        coord.bus.unsubscribe(queue)

    assert len(agy.requests) == 1
    req = agy.requests[0]
    assert req.resume_conv_id == "conv-17db"
    assert req.schema_path is None
    assert req.workdir == wt_dir
    assert "Why did CI fail on Python 3.13?" in req.prompt

    ev_types = [e["type"] for e in events]
    assert "followup_started" in ev_types
    assert "followup_delta" in ev_types
    assert "followup_finished" in ev_types
    deltas = [e["text_delta"] for e in events if e["type"] == "followup_delta"]
    assert "".join(deltas) == "Checked 3.13 failure cause."

    msgs = db.list_task_messages(task["id"])
    assert [(m["role"], m["mode"], m["content"]) for m in msgs] == [
        ("user", "chat", "Why did CI fail on Python 3.13?"),
        ("assistant", "chat", "Checked 3.13 failure cause."),
    ]
    turns = db.list_turns(task["id"])
    assert len(turns) == 1
    assert turns[0]["kind"] == "followup"
    assert turns[0]["status"] == "success"
    assert len(db.list_turn_steps(task["id"])) == 3

    task_after = db.get_task(task["id"])
    assert task_after is not None
    assert task_after["status"] == "approved"
    assert coord.engine_state == "weekly_paused"


async def test_followup_reverify_and_check_ci_self_heal_when_paused(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    wt_dir = tmp_path / "wt-reverify"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "false")
    db.set_setting("ci_poll_interval_sec", "0.01")
    repo = db.add_repo("repo", str(repo_dir), max_rounds=2)

    task = db.create_task(
        repo["id"],
        542,
        issue_title="Bound symlinked pipeline",
        status="approved",
        phase="done",
        round_num=2,
        max_rounds=2,
    )
    db.update_task(
        task["id"],
        worker_conv_id="conv-556",
        pr_number=556,
        pr_url="https://github.com/tjirab/tff/pull/556",
        branch="feat/542-symlinks",
        worktree_dir=str(wt_dir),
    )

    provider = CICheckTaskProvider(
        ci_sequence=[
            # 1) check_task_ci(auto_fix=False)
            CICheckResult(
                status="failed",
                checks=[CICheckItem("test (3.13)", "fail", workflow="CI", conclusion="FAILURE")],
                summary="1 check(s) failed: test (3.13)",
                failed_logs="### CI: test (3.13)\nFAILED test_bruin.py::test_loop",
            ),
            # 2) check_task_ci(auto_fix=True)
            CICheckResult(
                status="failed",
                checks=[CICheckItem("test (3.13)", "fail", workflow="CI", conclusion="FAILURE")],
                summary="1 check(s) failed: test (3.13)",
                failed_logs="### CI: test (3.13)\nFAILED test_bruin.py::test_loop",
            ),
            # 3) _wait_for_ci_checks after fix + review
            CICheckResult(
                status="passed",
                checks=[CICheckItem("test (3.13)", "pass", workflow="CI", conclusion="SUCCESS")],
                summary="1/1 checks passed",
            ),
            # 4) _wait_for_ci_checks after followup_task(reverify=True)
            CICheckResult(
                status="passed",
                checks=[CICheckItem("test (3.13)", "pass", workflow="CI", conclusion="SUCCESS")],
                summary="1/1 checks passed",
            ),
        ]
    )
    agy = FakeAgentProvider(
        "agy",
        make_quota(),
        [
            # Self-heal fix + review
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="conv-556",
                structured_output={
                    "status": "done",
                    "pr_number": 556,
                    "pr_url": "https://github.com/tjirab/tff/pull/556",
                    "branch": "feat/542-symlinks",
                    "worktree_dir": str(wt_dir),
                    "summary": "Fixed Python 3.13 symlink loop handling",
                },
                response_text="",
                usage=TokenUsage(20, 10, 0, 0, 30),
                duration_seconds=0.3,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="rev-1",
                structured_output={"verdict": "APPROVE", "blocking_issues": [], "summary": "OK"},
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.2,
                num_turns=1,
            ),
            # Followup reverify fix + review
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="conv-556",
                structured_output={
                    "status": "done",
                    "pr_number": 556,
                    "pr_url": "https://github.com/tjirab/tff/pull/556",
                    "branch": "feat/542-symlinks",
                    "worktree_dir": str(wt_dir),
                    "summary": "Added extra docstring note",
                },
                response_text="",
                usage=TokenUsage(15, 8, 0, 0, 23),
                duration_seconds=0.2,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="rev-2",
                structured_output={"verdict": "APPROVE", "blocking_issues": [], "summary": "LGTM"},
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.2,
                num_turns=1,
            ),
        ],
    )
    ag, tp = make_registries([agy], provider)
    coord = Coordinator(db, agents=ag, task_providers=tp)

    # 1) Inspect CI without triggering fix
    ci_view = await coord.check_task_ci(task["id"], auto_fix=False)
    assert ci_view["triggered_fix"] is False
    assert ci_view["ci"]["status"] == "failed"
    assert "FAILED test_bruin.py::test_loop" in ci_view["ci"]["failed_logs"]

    # 2) Trigger CI self-heal while coordinator is paused
    heal = await coord.check_task_ci(task["id"], auto_fix=True)
    assert heal["triggered_fix"] is True
    assert coord._manual_task is not None
    await coord._manual_task

    after_heal = db.get_task(task["id"])
    assert after_heal is not None
    assert after_heal["status"] == "approved"
    assert provider.ready_reviews == ["556"]
    assert "Remote CI checks failed on PR #556" in agy.requests[0].prompt

    # 3) Trigger follow-up with reverify=True on the now-approved task
    reverify_res = await coord.followup_task(
        task["id"], "Add a regression note in the module docstring.", reverify=True
    )
    assert reverify_res["mode"] == "verify"
    assert reverify_res["running"] is True
    assert coord._manual_task is not None
    await coord._manual_task

    after_reverify = db.get_task(task["id"])
    assert after_reverify is not None
    assert after_reverify["status"] == "approved"
    assert provider.ready_reviews == ["556", "556"]
    assert "Human follow-up request on PR #556" in agy.requests[2].prompt

    msgs = db.list_task_messages(task["id"])
    assert any(m["mode"] == "ci_check" and m["role"] == "system" for m in msgs)
    assert any(
        m["mode"] == "verify"
        and m["role"] == "user"
        and "regression note" in m["content"]
        for m in msgs
    )
    assert any(
        m["mode"] == "verify"
        and m["role"] == "assistant"
        and "Added extra docstring note" in m["content"]
        for m in msgs
    )


async def test_followup_chat_error_cancel_stop_and_restore_branches(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    wt_dir = tmp_path / "wt-chat-edges"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "false")
    repo = db.add_repo("repo", str(repo_dir), max_rounds=3)
    task = db.create_task(
        repo["id"],
        600,
        issue_title="Chat edge cases",
        status="approved",
        phase="done",
    )
    db.update_task(
        task["id"],
        worker_conv_id="conv-edge",
        worktree_dir=str(wt_dir),
    )

    class ControllableAgent(FakeAgentProvider):
        def __init__(self) -> None:
            super().__init__("agy", make_quota(), [])
            self.mode = "error_result"
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def run_turn(self, request, on_event=None):
            self.requests.append(request)
            self.started.set()
            if self.mode == "error_result":
                return AgentTurnResult(
                    status="ERROR",
                    conversation_id="conv-edge",
                    structured_output=None,
                    response_text="",
                    usage=TokenUsage(10, 0, 0, 0, 10),
                    duration_seconds=0.1,
                    num_turns=1,
                    error="CLI failed",
                )
            if self.mode == "raise":
                raise RuntimeError("boom during chat")
            await self.release.wait()
            return AgentTurnResult(
                status="SUCCESS",
                conversation_id="conv-edge",
                structured_output=None,
                response_text="ok",
                usage=TokenUsage(),
                duration_seconds=0.1,
                num_turns=1,
            )

    agent = ControllableAgent()
    ag, tp = make_registries([agent], FakeTaskProvider())
    coord = Coordinator(db, agents=ag, task_providers=tp)

    # 1) Non-SUCCESS turn result + _restore_state_after_manual with paused prev state
    await coord.followup_task(task["id"], "First try", reverify=False)
    assert coord._manual_task is not None
    await coord._manual_task
    assert coord.engine_state == "paused"
    msgs1 = db.list_task_messages(task["id"])
    assert msgs1[-1]["role"] == "system"
    assert "CLI failed" in msgs1[-1]["content"]

    # 2) Unexpected exception during chat turn + _restore_state_after_manual with runner enabled
    db.set_setting("runner_enabled", "true")
    agent.mode = "raise"
    await coord.followup_task(task["id"], "Second try", reverify=False)
    assert coord._manual_task is not None
    await coord._manual_task
    assert coord.engine_state == "idle"
    msgs2 = db.list_task_messages(task["id"])
    assert msgs2[-1]["role"] == "system"
    assert "Follow-up turn error: boom during chat" in msgs2[-1]["content"]

    # 3) User cancel_active_task() during chat turn
    db.set_setting("runner_enabled", "false")
    agent.mode = "block"
    agent.started.clear()
    await coord.followup_task(task["id"], "Cancel me", reverify=False)
    await asyncio.wait_for(agent.started.wait(), timeout=2.0)
    await asyncio.sleep(0.01)
    assert await coord.cancel_active_task() is True
    assert coord._manual_task is not None
    await coord._manual_task
    msgs3 = db.list_task_messages(task["id"])
    assert msgs3[-1]["content"] == "Follow-up cancelled by user."

    # 4) coordinator.stop() cancels and awaits _manual_task cleanly
    agent.started.clear()
    await coord.followup_task(task["id"], "Stop me", reverify=False)
    await asyncio.wait_for(agent.started.wait(), timeout=2.0)
    await asyncio.sleep(0.01)
    await coord.stop()
    assert coord._manual_task is None


async def test_followup_and_check_ci_validation_conflict_and_max_rounds_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "repo"
    wt_dir = tmp_path / "wt-val"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "false")
    db.set_setting("ci_poll_interval_sec", "0.01")
    repo = db.add_repo("repo", str(repo_dir), max_rounds=1)

    class ToggleCIProvider(FakeTaskProvider):
        def __init__(self) -> None:
            super().__init__()
            self.ci_hook = None

        async def get_review_checks(
            self,
            workspace: Path,
            review_id: str,
            *,
            expected_sha: str = "",
            include_failure_logs: bool = False,
        ) -> CICheckResult:
            if self.ci_hook:
                self.ci_hook()
            return CICheckResult(
                status="failed",
                checks=[CICheckItem("test (3.13)", "fail", workflow="CI", conclusion="FAILURE")],
                summary="1 check(s) failed: test (3.13)",
                failed_logs="FAILED test",
            )

    provider = ToggleCIProvider()
    ag, tp = make_registries([FakeAgentProvider("agy", make_quota(), [])], provider)
    coord = Coordinator(db, agents=ag, task_providers=tp)

    # followup_task validation errors
    with pytest.raises(LookupError):
        await coord.followup_task(99999, "hi")

    t_repo = db.create_task(repo["id"], 10, issue_title="Repo missing", status="approved")
    orig_get_repo = db.get_repo
    monkeypatch.setattr(db, "get_repo", lambda rid: None)
    with pytest.raises(ValueError, match="Repository for task"):
        await coord.followup_task(t_repo["id"], "hi")
    with pytest.raises(ValueError, match="Repository for task"):
        await coord.check_task_ci(t_repo["id"])
    monkeypatch.setattr(db, "get_repo", orig_get_repo)

    with pytest.raises(ValueError, match="cannot be empty"):
        await coord.followup_task(t_repo["id"], "   ")

    # Missing both worktree and repo dir
    missing_repo = db.add_repo("missing", str(tmp_path / "nope"))
    t_nodir = db.create_task(missing_repo["id"], 11, issue_title="No dir", status="approved")
    with pytest.raises(ValueError, match="Neither worktree nor repository directory"):
        await coord.followup_task(t_nodir["id"], "hello")

    # Deleted PR worktree raises ValueError cleanly before adding message (Blocking #5)
    t_del_wt = db.create_task(repo["id"], 12, issue_title="Deleted wt", status="approved")
    db.update_task(
        t_del_wt["id"],
        pr_number=77,
        worktree_dir=str(tmp_path / "deleted-wt"),
    )
    with pytest.raises(ValueError, match="no local worktree directory"):
        await coord.followup_task(t_del_wt["id"], "Reverify", reverify=True)
    assert db.list_task_messages(t_del_wt["id"]) == []

    # check_task_ci validation errors
    with pytest.raises(LookupError):
        await coord.check_task_ci(99999)
    with pytest.raises(ValueError, match="no pull request"):
        await coord.check_task_ci(t_repo["id"])

    # Provider without get_review_checks
    class NoCIProvider(FakeTaskProvider):
        pass

    ag_noci, tp_noci = make_registries(
        [FakeAgentProvider("agy", make_quota(), [])], NoCIProvider()
    )
    coord_noci = Coordinator(db, agents=ag_noci, task_providers=tp_noci)
    with pytest.raises(ValueError, match="does not support CI checks"):
        await coord_noci.check_task_ci(t_del_wt["id"])

    # Paused + busy raises CoordinatorConflictError for reverify=True and auto_fix=True
    t_ok = db.create_task(repo["id"], 13, issue_title="Ok", status="approved")
    db.update_task(t_ok["id"], pr_number=88, worktree_dir=str(wt_dir), round=1, max_rounds=1)
    coord.active_task_id = 999
    with pytest.raises(CoordinatorConflictError):
        await coord.followup_task(t_ok["id"], "Wait", reverify=True)
    with pytest.raises(CoordinatorConflictError):
        await coord.check_task_ci(t_ok["id"], auto_fix=True)
    coord.active_task_id = None

    # TOCTOU: task transitions to active or is deleted during get_checks()
    provider.ci_hook = lambda: db.update_task(t_ok["id"], status="fixing")
    with pytest.raises(CoordinatorConflictError):
        await coord.check_task_ci(t_ok["id"], auto_fix=True)
    db.update_task(t_ok["id"], status="approved")

    provider.ci_hook = lambda: db.update_task(t_del_wt["id"], pr_number=77)
    # Missing worktree in check_task_ci(auto_fix=True)
    provider.ci_hook = None
    with pytest.raises(ValueError, match="no local worktree directory"):
        await coord.check_task_ci(t_del_wt["id"], auto_fix=True)

    # TOCTOU deleted task during get_checks()
    t_vanish = db.create_task(repo["id"], 14, issue_title="Vanish", status="approved")
    db.update_task(t_vanish["id"], pr_number=89, worktree_dir=str(wt_dir))

    def delete_vanish() -> None:
        with db.connect() as conn:
            conn.execute("DELETE FROM tasks WHERE id = ?", (t_vanish["id"],))

    provider.ci_hook = delete_vanish
    with pytest.raises(LookupError):
        await coord.check_task_ci(t_vanish["id"], auto_fix=True)

    # reverify=True with no worktree & no PR queues phase="implement" + wakes enabled runner
    db.set_setting("runner_enabled", "true")
    res_impl = await coord.followup_task(t_repo["id"], "Start fresh", reverify=True)
    assert res_impl["task"]["phase"] == "implement"

    # check_task_ci(auto_fix=True) when runner_enabled="true" wakes loop without _manual_task
    res_enabled_ci = await coord.check_task_ci(t_ok["id"], auto_fix=True)
    assert res_enabled_ci["triggered_fix"] is True
    assert coord._manual_task is None

    # max_rounds == 1 does NOT strand in reviewing for check_task_ci(auto_fix=True)
    db.set_setting("runner_enabled", "false")
    db.update_task(t_ok["id"], status="approved", phase="done", round=1, max_rounds=1)
    ci_seq = [
        CICheckResult(
            status="failed",
            checks=[CICheckItem("test", "fail", conclusion="FAILURE")],
            summary="1 check(s) failed",
        ),
        CICheckResult(
            status="passed",
            checks=[CICheckItem("test", "pass", conclusion="SUCCESS")],
            summary="1/1 passed",
        ),
    ]

    class SeqCIProvider(FakeTaskProvider):
        async def get_review_checks(
            self, workspace, review_id, *, expected_sha="", include_failure_logs=False
        ):
            return ci_seq.pop(0)

    agy_mr1 = FakeAgentProvider(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-1",
                structured_output={
                    "status": "done",
                    "pr_number": 88,
                    "pr_url": "https://github.com/o/r/pull/88",
                    "branch": "feat/13",
                    "worktree_dir": str(wt_dir),
                    "summary": "Fixed",
                },
                response_text="",
                usage=TokenUsage(),
                duration_seconds=0.1,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="r-1",
                structured_output={"verdict": "APPROVE", "blocking_issues": [], "summary": "OK"},
                response_text="",
                usage=TokenUsage(),
                duration_seconds=0.1,
                num_turns=1,
            ),
        ],
    )
    ag_mr, tp_mr = make_registries([agy_mr1], SeqCIProvider())
    coord_mr = Coordinator(db, agents=ag_mr, task_providers=tp_mr)
    heal_mr = await coord_mr.check_task_ci(t_ok["id"], auto_fix=True)
    assert heal_mr["task"]["max_rounds"] == 2
    assert coord_mr._manual_task is not None
    await coord_mr._manual_task
    done_mr = db.get_task(t_ok["id"])
    assert done_mr is not None
    assert done_mr["status"] == "approved"


async def test_run_loop_busy_guards_and_execution_stop_quota_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "repo"
    wt_dir = tmp_path / "wt-loop"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    repo = db.add_repo("repo", str(repo_dir), max_rounds=2)

    ag, tp = make_registries([FakeAgentProvider("agy", make_quota(), [])], FakeTaskProvider())
    coord = Coordinator(db, agents=ag, task_providers=tp)

    # 1) _run_loop hits top-of-loop _is_busy() and mid-loop _is_busy() (Blocking #2)
    exec_calls: list[int] = []

    async def fake_execute(task, *, manual=False):
        exec_calls.append(int(task["id"]))

    monkeypatch.setattr(coord, "_execute_task", fake_execute)

    sleep_count = 0

    async def fake_sleep(sec: float) -> None:
        nonlocal sleep_count
        sleep_count += 1
        if sleep_count == 1:
            coord.active_task_id = None
        elif sleep_count >= 2:
            coord._stop_requested = True

    monkeypatch.setattr(coord, "_sleep_wakeable", fake_sleep)

    async def fake_select() -> dict:
        coord.active_task_id = 777
        return {"id": 888}

    monkeypatch.setattr(coord, "_select_next_task", fake_select)
    coord.active_task_id = 555
    await coord._run_loop()
    assert exec_calls == []
    assert sleep_count >= 2

    # 2) _execute_task and _run_implement_phase stop/disabled/waiting_quota guards
    coord2 = Coordinator(db, agents=ag, task_providers=tp)
    t = db.create_task(repo["id"], 20, issue_title="Guards", status="queued", phase="implement")

    coord2._stop_requested = True
    assert await coord2._run_implement_phase(t, repo) is False
    await coord2._execute_task(t)

    t_rev_stop = db.create_task(
        repo["id"], 201, issue_title="Rev stop", status="queued", phase="review"
    )
    await coord2._execute_task(t_rev_stop)

    coord2._stop_requested = False
    db.set_setting("runner_enabled", "false")
    assert await coord2._run_implement_phase(t, repo) is False

    db.set_setting("runner_enabled", "true")

    async def quota_fail(*_args, **_kwargs) -> bool:
        return False

    monkeypatch.setattr(coord2, "_ensure_quota_ready", quota_fail)
    assert await coord2._run_implement_phase(t, repo) is False
    assert db.get_task(t["id"])["status"] == "waiting_quota"

    t_rev = db.create_task(repo["id"], 21, issue_title="Rev quota", status="queued", phase="review")
    db.update_task(t_rev["id"], pr_number=1, worktree_dir=str(wt_dir))
    await coord2._execute_task(t_rev)
    assert db.get_task(t_rev["id"])["status"] == "waiting_quota"

    t_fix = db.create_task(repo["id"], 22, issue_title="Fix stop", status="queued", phase="fix")
    db.update_task(t_fix["id"], pr_number=1, worktree_dir=str(wt_dir))
    await coord2._execute_task(t_fix)
    assert db.get_task(t_fix["id"])["status"] == "waiting_quota"

    # _stop_requested mid-loop right before fix phase
    t_fix2 = db.create_task(repo["id"], 23, issue_title="Fix stop 2", status="queued", phase="fix")
    db.update_task(t_fix2["id"], pr_number=1, worktree_dir=str(wt_dir))

    async def fake_review_returns_fix(_task, _repo) -> bool:
        coord2._stop_requested = True
        db.update_task(t_fix2["id"], phase="fix")
        return False

    async def quota_ok(*_a, **_kw) -> bool:
        return True

    monkeypatch.setattr(coord2, "_ensure_quota_ready", quota_ok)
    monkeypatch.setattr(coord2, "_run_review_phase", fake_review_returns_fix)
    db.update_task(t_fix2["id"], phase="review")
    await coord2._execute_task(db.get_task(t_fix2["id"]))


async def test_prereview_merge_conflict_routes_to_fix_and_escalates_on_exhaustion(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "repo"
    wt_dir = tmp_path / "wt-conflict"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    db.set_setting("ci_poll_interval_sec", "0.01")
    repo = db.add_repo("repo", str(repo_dir), max_rounds=2)

    class ConflictReviewProvider(CICheckTaskProvider):
        def __init__(self, ctx_sequence: list[dict], ci_sequence: list[CICheckResult]) -> None:
            super().__init__(ci_sequence=ci_sequence)
            self.ctx_sequence = list(ctx_sequence)

        async def get_review_context(self, workspace: Path, review_id: str) -> dict:
            if len(self.ctx_sequence) > 1:
                return self.ctx_sequence.pop(0)
            return self.ctx_sequence[0]

    # 1) Round 1 sees CONFLICTING PR -> skips review turn, routes straight to fix,
    #    then round 2 review + CI pass and PR is marked ready.
    provider = ConflictReviewProvider(
        ctx_sequence=[
            {
                "number": 556,
                "title": "fix(bruin): symlink loop",
                "body": "Closes #542",
                "head_branch": "feat/542",
                "base_branch": "main",
                "files": ["manifest.py"],
                "diff": "+pass",
                "mergeable": "CONFLICTING",
                "merge_state_status": "DIRTY",
            },
            {
                "number": 556,
                "title": "fix(bruin): symlink loop",
                "body": "Closes #542",
                "head_branch": "feat/542",
                "base_branch": "main",
                "files": ["manifest.py"],
                "diff": "+pass",
                "mergeable": "MERGEABLE",
                "merge_state_status": "CLEAN",
            },
        ],
        ci_sequence=[
            CICheckResult(
                status="passed",
                checks=[CICheckItem("test (3.13)", "pass", workflow="CI", conclusion="SUCCESS")],
                summary="1/1 checks passed",
            )
        ],
    )
    agy = FakeAgentProvider(
        "agy",
        make_quota(),
        [
            # Fix turn (round 1)
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-556",
                structured_output={
                    "status": "done",
                    "pr_number": 556,
                    "pr_url": "https://github.com/o/r/pull/556",
                    "branch": "feat/542",
                    "worktree_dir": str(wt_dir),
                    "summary": "Merged origin/main and resolved conflict",
                },
                response_text="",
                usage=TokenUsage(20, 10, 0, 0, 30),
                duration_seconds=0.2,
                num_turns=1,
            ),
            # Review turn (round 2)
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="rev-2",
                structured_output={"verdict": "APPROVE", "blocking_issues": [], "summary": "LGTM"},
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.1,
                num_turns=1,
            ),
        ],
    )
    ag, tp = make_registries([agy], provider)
    coord = Coordinator(db, agents=ag, task_providers=tp)

    task = db.create_task(
        repo["id"], 542, issue_title="Conflict fix", status="queued", phase="review"
    )
    db.update_task(
        task["id"],
        pr_number=556,
        pr_url="https://github.com/o/r/pull/556",
        branch="feat/542",
        worktree_dir=str(wt_dir),
        worker_conv_id="w-556",
    )
    await coord._execute_task(db.get_task(task["id"]))

    after = db.get_task(task["id"])
    assert after is not None
    assert after["status"] == "approved"
    assert provider.ready_reviews == ["556"]
    # Review turn in round 1 was skipped; only fix (round 1) and review (round 2) ran
    assert len(agy.requests) == 2
    assert "merge conflicts that block remote CI" in agy.requests[0].prompt
    assert "git merge origin/main" in agy.requests[0].prompt

    # 2) Round >= max_rounds skips review turn and escalates needs_human
    provider_ex = ConflictReviewProvider(
        ctx_sequence=[
            {
                "number": 557,
                "title": "fix: conflict",
                "body": "Closes #543",
                "head_branch": "feat/543",
                "base_branch": "main",
                "files": [],
                "diff": "",
                "mergeable": "CONFLICTING",
                "merge_state_status": "DIRTY",
            }
        ],
        ci_sequence=[],
    )
    agy_ex = FakeAgentProvider("agy", make_quota(), [])
    ag_ex, tp_ex = make_registries([agy_ex], provider_ex)
    coord_ex = Coordinator(db, agents=ag_ex, task_providers=tp_ex)
    task_ex = db.create_task(
        repo["id"],
        543,
        issue_title="Exhausted conflict",
        status="queued",
        phase="review",
        round_num=2,
        max_rounds=2,
    )
    db.update_task(
        task_ex["id"],
        pr_number=557,
        pr_url="https://github.com/o/r/pull/557",
        branch="feat/543",
        worktree_dir=str(wt_dir),
    )
    await coord_ex._execute_task(db.get_task(task_ex["id"]))
    after_ex = db.get_task(task_ex["id"])
    assert after_ex is not None
    assert after_ex["status"] == "needs_human"
    assert "merge conflicts" in after_ex["error_message"]
    assert len(agy_ex.requests) == 0


async def test_ci_gate_and_check_ci_handle_merge_conflicts(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    wt_dir = tmp_path / "wt-ci-conflict"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "false")
    db.set_setting("ci_poll_interval_sec", "0.01")
    repo = db.add_repo("repo", str(repo_dir), max_rounds=2)

    conflict_ci = CICheckResult(
        status="failed",
        checks=[
            CICheckItem(
                "Merge conflict with main", "fail", workflow="GitHub", conclusion="CONFLICTING"
            ),
            CICheckItem("docs/readthedocs.org:tff", "pass", conclusion="SUCCESS"),
        ],
        summary="PR has merge conflicts with `main` (CI checks cannot run until resolved)",
        merge_conflict=True,
        base_branch="main",
    )
    passed_ci = CICheckResult(
        status="passed",
        checks=[CICheckItem("test (3.13)", "pass", workflow="CI", conclusion="SUCCESS")],
        summary="1/1 checks passed",
        base_branch="main",
    )

    # 1) check_task_ci(auto_fix=True) propagates merge_conflict and triggers conflict-resolution fix
    provider = CICheckTaskProvider(ci_sequence=[conflict_ci, passed_ci])
    agy = FakeAgentProvider(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-1",
                structured_output={
                    "status": "done",
                    "pr_number": 556,
                    "pr_url": "https://github.com/o/r/pull/556",
                    "branch": "feat/542",
                    "worktree_dir": str(wt_dir),
                    "summary": "Resolved conflict with origin/main",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.1,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="r-1",
                structured_output={"verdict": "APPROVE", "blocking_issues": [], "summary": "OK"},
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.1,
                num_turns=1,
            ),
        ],
    )
    ag, tp = make_registries([agy], provider)
    coord = Coordinator(db, agents=ag, task_providers=tp)
    task = db.create_task(
        repo["id"],
        542,
        issue_title="CI conflict",
        status="approved",
        phase="done",
        round_num=2,
        max_rounds=2,
    )
    db.update_task(
        task["id"],
        pr_number=556,
        pr_url="https://github.com/o/r/pull/556",
        branch="feat/542",
        worktree_dir=str(wt_dir),
    )

    res = await coord.check_task_ci(task["id"], auto_fix=True)
    assert res["triggered_fix"] is True
    assert res["ci"]["merge_conflict"] is True
    assert res["ci"]["base_branch"] == "main"
    assert coord._manual_task is not None
    await coord._manual_task

    done = db.get_task(task["id"])
    assert done is not None
    assert done["status"] == "approved"
    assert "merge conflicts that block remote CI" in agy.requests[0].prompt
    msgs = db.list_task_messages(task["id"])
    assert any("Triggering conflict-resolution fix" in m["content"] for m in msgs)

    # 2) _wait_for_ci_checks receiving merge_conflict when rounds are exhausted escalates
    db.set_setting("runner_enabled", "true")
    provider_ex = CICheckTaskProvider(ci_sequence=[conflict_ci])
    agy_ex = FakeAgentProvider(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="r-ex",
                structured_output={"verdict": "APPROVE", "blocking_issues": [], "summary": "OK"},
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.1,
                num_turns=1,
            ),
        ],
    )
    ag_ex, tp_ex = make_registries([agy_ex], provider_ex)
    coord_ex = Coordinator(db, agents=ag_ex, task_providers=tp_ex)
    task_ex = db.create_task(
        repo["id"],
        544,
        issue_title="CI conflict exhausted",
        status="queued",
        phase="review",
        round_num=2,
        max_rounds=2,
    )
    db.update_task(
        task_ex["id"],
        pr_number=558,
        pr_url="https://github.com/o/r/pull/558",
        branch="feat/544",
        worktree_dir=str(wt_dir),
    )
    await coord_ex._execute_task(db.get_task(task_ex["id"]))
    done_ex = db.get_task(task_ex["id"])
    assert done_ex is not None
    assert done_ex["status"] == "needs_human"
    assert "merge conflicts with `main`" in done_ex["error_message"]


async def test_followup_chat_empty_response_surfaces_step_error_or_empty_failure(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "repo"
    wt_dir = tmp_path / "wt-empty-chat"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "false")
    repo = db.add_repo("repo", str(repo_dir), max_rounds=3)
    task = db.create_task(
        repo["id"], 542, issue_title="Empty chat failure", status="approved", phase="done"
    )
    db.update_task(task["id"], worker_conv_id="conv-17db", worktree_dir=str(wt_dir))

    class SilentFailureAgent(FakeAgentProvider):
        def __init__(self) -> None:
            super().__init__("agy", make_quota(), [])
            self.emit_failed_step = True

        async def run_turn(self, request, on_event=None):
            self.requests.append(request)
            if on_event and self.emit_failed_step:
                await on_event(
                    {
                        "event": "step_update",
                        "step_update": {
                            "step_index": 98,
                            "step_type": "tool",
                            "tool_name": "run_command",
                            "state": "ERROR",
                            "error": "permission check failed for unsandboxed command",
                            "tool_info": {
                                "parameters": {"CommandLine": "/usr/local/bin/python3.13 -c ..."}
                            },
                        },
                    }
                )
            return AgentTurnResult(
                status="SUCCESS",
                conversation_id="conv-17db",
                structured_output=None,
                response_text="",
                usage=TokenUsage(10, 0, 0, 0, 10),
                duration_seconds=0.1,
                num_turns=1,
            )

    agent = SilentFailureAgent()
    ag, tp = make_registries([agent], FakeTaskProvider())
    coord = Coordinator(db, agents=ag, task_providers=tp)

    # 1) Empty SUCCESS after a failed tool step records turn as error and surfaces failed step
    queue = coord.bus.subscribe()
    try:
        await coord.followup_task(task["id"], "Inspect CI", reverify=False)
        assert coord._manual_task is not None
        await coord._manual_task

        events: list[dict] = []
        while not queue.empty():
            events.append(queue.get_nowait())
    finally:
        coord.bus.unsubscribe(queue)

    turns = db.list_turns(task["id"])
    assert turns[-1]["status"] == "error"
    assert "step 98 run_command [ERROR]" in turns[-1]["error_message"]
    assert "permission check failed" in turns[-1]["error_message"]

    msgs = db.list_task_messages(task["id"])
    assert msgs[-1]["role"] == "system"
    assert "step 98 run_command [ERROR]" in msgs[-1]["content"]

    finished_ev = next(e for e in events if e["type"] == "followup_finished")
    assert finished_ev["status"] == "error"
    assert "step 98 run_command [ERROR]" in finished_ev["error"]

    # 2) Empty SUCCESS with no failed steps still surfaces an explicit error
    agent.emit_failed_step = False
    await coord.followup_task(task["id"], "Try again", reverify=False)
    assert coord._manual_task is not None
    await coord._manual_task

    turns2 = db.list_turns(task["id"])
    assert turns2[-1]["status"] == "error"
    assert turns2[-1]["error_message"] == "Follow-up turn returned no response text."
    msgs2 = db.list_task_messages(task["id"])
    assert msgs2[-1]["role"] == "system"
    assert msgs2[-1]["content"] == "Follow-up turn returned no response text."


def test_guidance_requests_base_merge_cases() -> None:
    assert _guidance_requests_base_merge("Resolve the merge conflict", "main") is True
    assert _guidance_requests_base_merge("Please fix conflicts with develop", "develop") is True
    assert _guidance_requests_base_merge("Merge origin/main into this branch", "main") is True
    assert _guidance_requests_base_merge("Sync with main", "main") is True
    assert _guidance_requests_base_merge("Pull origin/develop before testing", "develop") is True

    assert _guidance_requests_base_merge("", "main") is False
    assert _guidance_requests_base_merge("Add a test for merge conflict handling", "main") is False
    assert _guidance_requests_base_merge("Never merge to main", "main") is False
    assert _guidance_requests_base_merge("Do not merge origin/main", "main") is False
    assert _guidance_requests_base_merge("Don't merge main", "main") is False

    assert _extract_conflict_base_branch("PR #556 has merge conflicts with `develop`") == "develop"
    assert (
        _extract_conflict_base_branch("PR #556 has merge conflicts with `--upload-pack=evil`")
        == ""
    )
    assert _extract_conflict_base_branch("PR #556 has merge conflicts with `main evil`") == ""
    assert _extract_conflict_base_branch("Other summary") == ""


async def test_auto_git_followup_and_prereview_merge_prep_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from atc.workflow import MergePrepResult, commit_and_push_worktree, provision_worktree

    def git(cwd: Path, *args: str) -> str:
        res = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()

    remote = tmp_path / "origin.git"
    subprocess.run(["git", "init", "--bare", "-b", "main", str(remote)], check=True)

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    git(repo_dir, "init", "-b", "main")
    git(repo_dir, "config", "user.email", "dev@example.com")
    git(repo_dir, "config", "user.name", "Dev")
    (repo_dir / "manifest.py").write_text("VALUE = 1\n", encoding="utf-8")
    git(repo_dir, "add", ".")
    git(repo_dir, "commit", "-m", "chore: initial commit")
    git(repo_dir, "remote", "add", "origin", str(remote))
    git(repo_dir, "push", "-u", "origin", "main")

    # Feature worktree edits manifest.py and pushes PR branch
    wt = await provision_worktree(
        repo_dir, "feat/542-symlinks", base_dir=tmp_path / "wt", sync_deps=False
    )
    git(wt.worktree_dir, "config", "user.email", "dev@example.com")
    git(wt.worktree_dir, "config", "user.name", "Dev")
    (wt.worktree_dir / "manifest.py").write_text("VALUE = 'feature'\n", encoding="utf-8")
    init_cp = await commit_and_push_worktree(
        wt.worktree_dir,
        branch="feat/542-symlinks",
        default_branch="main",
        commit_message="feat: update manifest",
        push=True,
    )
    assert init_cp.pushed is True

    # Main advances with conflicting change on manifest.py
    (repo_dir / "manifest.py").write_text("VALUE = 'main'\n", encoding="utf-8")
    git(repo_dir, "add", "manifest.py")
    git(repo_dir, "commit", "-m", "chore: main update")
    git(repo_dir, "push", "origin", "main")

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "false")
    db.set_setting("ci_poll_interval_sec", "0.01")
    repo = db.add_repo("repo", str(repo_dir), max_rounds=3)

    # 1) Follow-up reverify="Resolve the merge conflict": atc prepares merge, agent only edits file
    class ConflictResolvingAgent(FakeAgentProvider):
        async def run_turn(self, request, on_event=None):
            self.requests.append(request)
            if len(self.requests) == 1:
                # Only resolve the file — do NOT run git merge/add/commit/push
                (wt.worktree_dir / "manifest.py").write_text(
                    "VALUE = 'merged'\n", encoding="utf-8"
                )
                return AgentTurnResult(
                    status="SUCCESS",
                    conversation_id="w-542",
                    structured_output={
                        "status": "done",
                        "pr_number": 556,
                        "pr_url": "https://github.com/o/r/pull/556",
                        "branch": "feat/542-symlinks",
                        "worktree_dir": str(wt.worktree_dir),
                        "summary": "Resolved conflict in manifest.py",
                    },
                    response_text="",
                    usage=TokenUsage(20, 10, 0, 0, 30),
                    duration_seconds=0.1,
                    num_turns=1,
                )
            return AgentTurnResult(
                status="SUCCESS",
                conversation_id="r-542",
                structured_output={"verdict": "APPROVE", "blocking_issues": [], "summary": "OK"},
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.1,
                num_turns=1,
            )

    class PostMergeProvider(CICheckTaskProvider):
        async def get_review_context(self, workspace: Path, review_id: str) -> dict:
            return {
                "number": 556,
                "title": "feat: symlinks",
                "body": "Closes #542",
                "head_branch": "feat/542-symlinks",
                "base_branch": "main",
                "files": ["manifest.py"],
                "diff": "+VALUE = 'merged'",
                "mergeable": "MERGEABLE",
                "merge_state_status": "CLEAN",
            }

    provider1 = PostMergeProvider(
        ci_sequence=[
            CICheckResult(
                status="passed",
                checks=[CICheckItem("test (3.13)", "pass", workflow="CI", conclusion="SUCCESS")],
                summary="1/1 passed",
            )
        ]
    )
    agent1 = ConflictResolvingAgent("agy", make_quota(), [])
    ag1, tp1 = make_registries([agent1], provider1)
    coord1 = Coordinator(db, agents=ag1, task_providers=tp1)
    task1 = db.create_task(
        repo["id"], 542, issue_title="Symlinks", status="approved", phase="done", max_rounds=3
    )
    db.update_task(
        task1["id"],
        pr_number=556,
        pr_url="https://github.com/o/r/pull/556",
        branch="feat/542-symlinks",
        worktree_dir=str(wt.worktree_dir),
        worker_conv_id="w-542",
    )

    await coord1.followup_task(task1["id"], "Resolve the merge conflict", reverify=True)
    assert coord1._manual_task is not None
    await coord1._manual_task

    done1 = db.get_task(task1["id"])
    assert done1 is not None
    assert done1["status"] == "approved"
    assert "- `manifest.py`" in agent1.requests[0].prompt
    assert "Do NOT run `git fetch`, `git merge`, `git rebase`, `git commit`, or `git push`" in (
        agent1.requests[0].prompt
    )
    parents = git(wt.worktree_dir, "rev-list", "--parents", "-n", "1", "HEAD").split()
    assert len(parents) == 3
    assert git(wt.worktree_dir, "rev-parse", "HEAD") == git(
        wt.worktree_dir, "rev-parse", "origin/feat/542-symlinks"
    )

    # 2) Pre-review conflict detection in auto_git mode + leftover conflict marker recovery
    (repo_dir / "manifest.py").write_text("VALUE = 'main2'\n", encoding="utf-8")
    git(repo_dir, "add", "manifest.py")
    git(repo_dir, "commit", "-m", "chore: second main conflict")
    git(repo_dir, "push", "origin", "main")

    class MarkerThenResolveAgent(FakeAgentProvider):
        async def run_turn(self, request, on_event=None):
            self.requests.append(request)
            idx = len(self.requests)
            if idx == 1:
                # Leave conflict markers untouched on first fix attempt
                return AgentTurnResult(
                    status="SUCCESS",
                    conversation_id="w-542",
                    structured_output={
                        "status": "done",
                        "pr_number": 556,
                        "pr_url": "https://github.com/o/r/pull/556",
                        "branch": "feat/542-symlinks",
                        "worktree_dir": str(wt.worktree_dir),
                        "summary": "Attempt 1",
                    },
                    response_text="",
                    usage=TokenUsage(10, 5, 0, 0, 15),
                    duration_seconds=0.1,
                    num_turns=1,
                )
            if idx == 2:
                # Resolve markers cleanly on retry fix round
                (wt.worktree_dir / "manifest.py").write_text(
                    "VALUE = 'merged2'\n", encoding="utf-8"
                )
                return AgentTurnResult(
                    status="SUCCESS",
                    conversation_id="w-542",
                    structured_output={
                        "status": "done",
                        "pr_number": 556,
                        "pr_url": "https://github.com/o/r/pull/556",
                        "branch": "feat/542-symlinks",
                        "worktree_dir": str(wt.worktree_dir),
                        "summary": "Resolved conflict markers",
                    },
                    response_text="",
                    usage=TokenUsage(10, 5, 0, 0, 15),
                    duration_seconds=0.1,
                    num_turns=1,
                )
            return AgentTurnResult(
                status="SUCCESS",
                conversation_id="r-542",
                structured_output={"verdict": "APPROVE", "blocking_issues": [], "summary": "LGTM"},
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.1,
                num_turns=1,
            )

    class PrereviewConflictProvider(CICheckTaskProvider):
        def __init__(self) -> None:
            super().__init__(
                ci_sequence=[
                    CICheckResult(
                        status="passed",
                        checks=[
                            CICheckItem("test (3.13)", "pass", workflow="CI", conclusion="SUCCESS")
                        ],
                        summary="1/1 passed",
                    )
                ]
            )
            self.calls = 0

        async def get_review_context(self, workspace: Path, review_id: str) -> dict:
            self.calls += 1
            conflicting = self.calls == 1
            return {
                "number": 556,
                "title": "feat: symlinks",
                "body": "Closes #542",
                "head_branch": "feat/542-symlinks",
                "base_branch": "main",
                "files": ["manifest.py"],
                "diff": "+VALUE",
                "mergeable": "CONFLICTING" if conflicting else "MERGEABLE",
                "merge_state_status": "DIRTY" if conflicting else "CLEAN",
            }

    db.set_setting("runner_enabled", "true")
    agent2 = MarkerThenResolveAgent("agy", make_quota(), [])
    provider2 = PrereviewConflictProvider()
    ag2, tp2 = make_registries([agent2], provider2)
    coord2 = Coordinator(db, agents=ag2, task_providers=tp2)
    task2 = db.create_task(
        repo["id"], 543, issue_title="Conflict retry", status="queued", phase="review", max_rounds=3
    )
    db.update_task(
        task2["id"],
        pr_number=556,
        pr_url="https://github.com/o/r/pull/556",
        branch="feat/542-symlinks",
        worktree_dir=str(wt.worktree_dir),
        worker_conv_id="w-542",
    )
    await coord2._execute_task(db.get_task(task2["id"]))
    done2 = db.get_task(task2["id"])
    assert done2 is not None
    assert done2["status"] == "approved"
    assert len(agent2.requests) == 3
    assert "Unresolved merge conflict markers remain in: manifest.py" in agent2.requests[1].prompt
    assert "`atc` will prepare the merge of `origin/main` into this worktree" in (
        agent2.requests[0].prompt
    )

    # 3) _run_review_phase detects active MERGE_HEAD, skips run_repo_checks, routes to fix/escalates
    (repo_dir / "manifest.py").write_text("VALUE = 'main3'\n", encoding="utf-8")
    git(repo_dir, "add", "manifest.py")
    git(repo_dir, "commit", "-m", "chore: third main conflict")
    git(repo_dir, "push", "origin", "main")
    git(wt.worktree_dir, "fetch", "origin", "main")
    subprocess.run(
        ["git", "-C", str(wt.worktree_dir), "merge", "origin/main"],
        capture_output=True,
        text=True,
    )
    checks_calls = 0

    async def count_repo_checks(*args, **kwargs):
        nonlocal checks_calls
        checks_calls += 1
        return None

    monkeypatch.setattr("atc.coordinator.run_repo_checks", count_repo_checks)
    task_mh_exhausted = db.create_task(
        repo["id"],
        544,
        issue_title="Active MERGE_HEAD",
        status="queued",
        phase="review",
        round_num=2,
        max_rounds=2,
    )
    db.update_task(
        task_mh_exhausted["id"],
        pr_number=556,
        pr_url="https://github.com/o/r/pull/556",
        branch="feat/542-symlinks",
        worktree_dir=str(wt.worktree_dir),
    )
    await coord2._execute_task(db.get_task(task_mh_exhausted["id"]))
    assert checks_calls == 0
    mh_done = db.get_task(task_mh_exhausted["id"])
    assert mh_done is not None
    assert mh_done["status"] == "needs_human"
    assert "unresolved merge in worktree" in mh_done["error_message"]

    # Clean up active merge before testing prepare_base_merge error escalation
    git(wt.worktree_dir, "merge", "--abort")

    async def err_prepare(*args, **kwargs):
        return MergePrepResult(status="error", base_branch="main", error="git fetch failed")

    monkeypatch.setattr("atc.coordinator.prepare_base_merge", err_prepare)
    task_err = db.create_task(
        repo["id"],
        545,
        issue_title="Prep error",
        status="queued",
        phase="fix",
        round_num=1,
        max_rounds=3,
    )
    db.update_task(
        task_err["id"],
        pr_number=556,
        pr_url="https://github.com/o/r/pull/556",
        branch="feat/542-symlinks",
        worktree_dir=str(wt.worktree_dir),
        last_summary=(
            "PR #556 has merge conflicts with `main` (CI checks cannot run until resolved)."
        ),
    )
    await coord2._execute_task(db.get_task(task_err["id"]))
    err_done = db.get_task(task_err["id"])
    assert err_done is not None
    assert err_done["status"] == "needs_human"
    assert "Failed to prepare merge of `origin/main` into `feat/542-symlinks`" in (
        err_done["error_message"]
    )
    assert err_done["escalation_title"] == "Pull request has merge conflicts"

    # Restore real prepare_base_merge for remaining end-to-end checks
    monkeypatch.undo()
    monkeypatch.setattr("atc.coordinator.run_repo_checks", count_repo_checks)

    # 4) _run_review_phase with active MERGE_HEAD and round < max_rounds routes to fix and approves
    git(wt.worktree_dir, "fetch", "origin", "main")
    subprocess.run(
        ["git", "-C", str(wt.worktree_dir), "merge", "origin/main"],
        capture_output=True,
        text=True,
    )
    agent_mh = ConflictResolvingAgent("agy", make_quota(), [])
    ag_mh, tp_mh = make_registries([agent_mh], provider1)
    coord_mh = Coordinator(db, agents=ag_mh, task_providers=tp_mh)
    task_mh_fix = db.create_task(
        repo["id"],
        546,
        issue_title="Active MERGE_HEAD routes to fix",
        status="queued",
        phase="review",
        round_num=1,
        max_rounds=3,
    )
    db.update_task(
        task_mh_fix["id"],
        pr_number=556,
        pr_url="https://github.com/o/r/pull/556",
        branch="feat/542-symlinks",
        worktree_dir=str(wt.worktree_dir),
        worker_conv_id="w-542",
    )
    await coord_mh._execute_task(db.get_task(task_mh_fix["id"]))
    mh_fix_done = db.get_task(task_mh_fix["id"])
    assert mh_fix_done is not None
    assert mh_fix_done["status"] == "approved"
    # Round 1 review skipped run_repo_checks (MERGE_HEAD active); only round 2 review ran it
    assert checks_calls == 1
    assert "- `manifest.py`" in agent_mh.requests[0].prompt

    # Restore real run_repo_checks before follow-up tests
    monkeypatch.undo()

    # 5) _run_fix_phase logs merged_cleanly and already_up_to_date branches
    (repo_dir / "clean_doc.txt").write_text("clean\n", encoding="utf-8")
    git(repo_dir, "add", "clean_doc.txt")
    git(repo_dir, "commit", "-m", "chore: clean main doc")
    git(repo_dir, "push", "origin", "main")

    class CleanSyncAgent(FakeAgentProvider):
        async def run_turn(self, request, on_event=None):
            self.requests.append(request)
            if "review round" in request.prompt or "Pre-fetched PR Context" in request.prompt:
                return AgentTurnResult(
                    status="SUCCESS",
                    conversation_id="r-clean",
                    structured_output={
                        "verdict": "APPROVE",
                        "blocking_issues": [],
                        "summary": "OK",
                    },
                    response_text="",
                    usage=TokenUsage(10, 5, 0, 0, 15),
                    duration_seconds=0.1,
                    num_turns=1,
                )
            return AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-542",
                structured_output={
                    "status": "done",
                    "pr_number": 556,
                    "pr_url": "https://github.com/o/r/pull/556",
                    "branch": "feat/542-symlinks",
                    "worktree_dir": str(wt.worktree_dir),
                    "summary": "Verified after sync",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.1,
                num_turns=1,
            )

    db.set_setting("runner_enabled", "false")
    agent_sync = CleanSyncAgent("agy", make_quota(), [])
    ag_sync, tp_sync = make_registries([agent_sync], provider1)
    coord_sync = Coordinator(db, agents=ag_sync, task_providers=tp_sync)

    await coord_sync.followup_task(task1["id"], "Sync with main", reverify=True)
    assert coord_sync._manual_task is not None
    await coord_sync._manual_task
    assert "was cleanly merged with `origin/main`" in agent_sync.requests[0].prompt

    await coord_sync.followup_task(task1["id"], "Sync with main", reverify=True)
    assert coord_sync._manual_task is not None
    await coord_sync._manual_task
    assert "is already up to date with `origin/main`" in agent_sync.requests[2].prompt

    # 6) _run_fix_phase handles conflicts with empty conflicted_files=[] cleanly
    async def empty_conflicts_prepare(*args, **kwargs):
        return MergePrepResult(status="conflicts", base_branch="main", conflicted_files=[])

    monkeypatch.setattr("atc.coordinator.prepare_base_merge", empty_conflicts_prepare)
    await coord_sync.followup_task(task1["id"], "Resolve the merge conflict", reverify=True)
    assert coord_sync._manual_task is not None
    await coord_sync._manual_task
    assert "Inspect `git status` to identify any unmerged files." in agent_sync.requests[4].prompt


@pytest.mark.asyncio
async def test_live_stage_progression_during_execution(tmp_path: Path) -> None:
    repo_dir = tmp_path / "alpha"
    wt_dir = tmp_path / "wt-1"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "stage_live.db")
    db.set_setting("runner_enabled", "true")
    db.set_setting("auto_worktree", "false")
    db.set_setting("ci_checks_enabled", "false")
    repo = db.add_repo("alpha", str(repo_dir), max_rounds=3)

    observed_stages: list[str] = []

    class StageEmittingAgent(FakeAgentProvider):
        async def run_turn(self, request, on_event=None):
            self.requests.append(request)
            is_review = request.schema_path == coord.review_schema_path
            if not is_review:
                steps = [
                    (1, "tool", "read_file", {"Path": "README.md"}),
                    (2, "tool", "read_file", {"Path": "src/main.py"}),
                    (3, "tool", "edit_file", {"Path": "src/main.py"}),
                    (4, "tool", "run_command", {"CommandLine": "uv run pytest -q"}),
                ]
                for idx, stype, tool, params in steps:
                    if on_event:
                        await on_event(
                            {
                                "event": "step_update",
                                "step_update": {
                                    "step_index": idx,
                                    "step_type": stype,
                                    "tool_name": tool,
                                    "state": "DONE",
                                    "duration_seconds": 0.1,
                                    "tool_info": {"parameters": params},
                                },
                            }
                        )
                    cur = db.get_task(task["id"])
                    assert cur is not None
                    observed_stages.append(cur["stage"])
                return AgentTurnResult(
                    status="SUCCESS",
                    conversation_id="conv-stage",
                    structured_output={
                        "status": "done",
                        "pr_number": 7,
                        "pr_url": "https://github.com/o/r/pull/7",
                        "branch": "feat/7-stage",
                        "worktree_dir": str(wt_dir),
                        "summary": "Implemented with tests",
                    },
                    response_text="",
                    usage=TokenUsage(10, 5, 0, 0, 15),
                    duration_seconds=0.2,
                    num_turns=4,
                )
            cur = db.get_task(task["id"])
            assert cur is not None
            observed_stages.append(cur["stage"])
            return AgentTurnResult(
                status="SUCCESS",
                conversation_id="conv-rev",
                structured_output={
                    "verdict": "APPROVE",
                    "blocking_issues": [],
                    "summary": "LGTM",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.1,
                num_turns=1,
            )

    provider = FakeTaskProvider([WorkItem(id="7", title="Stage tracking", url="")])
    agent = StageEmittingAgent("agy", make_quota(), [])
    agents, providers = make_registries([agent], provider)
    coord = Coordinator(db, agents=agents, task_providers=providers)

    task = await coord.trigger_issue(repo["id"], 7)
    assert task["stage"] == "triage"
    await coord._execute_task(task)

    assert observed_stages == ["triage", "plan", "implement", "test", "review"]
    final_task = db.get_task(task["id"])
    assert final_task is not None
    assert final_task["status"] == "approved"
    assert final_task["phase"] == "done"
    assert final_task["stage"] == "done"
    assert final_task["progress"]["percent"] == 100


@pytest.mark.asyncio
async def test_mark_task_done_cleanup_and_guards(tmp_path: Path) -> None:
    repo_dir = tmp_path / "alpha"
    repo_dir.mkdir()

    db = Database(tmp_path / "mark_done.db")
    repo = db.add_repo("alpha", str(repo_dir), max_rounds=3)

    provider = FakeTaskProvider([WorkItem(id="26", title="Skip me", url="")])
    agent = FakeAgentProvider("agy", make_quota(), [])
    agents, providers = make_registries([agent], provider)
    coord = Coordinator(db, agents=agents, task_providers=providers)

    # 1) Mark a needs_human task done with a note
    t_nh = db.create_task(
        repo["id"],
        26,
        issue_title="Skip me",
        status="needs_human",
        phase="implement",
        stage="test",
    )
    db.update_task(
        t_nh["id"],
        error_message="Hook failed",
        blocking_issues=["Fix lint"],
        human_guidance="Try again",
    )
    coord.repo_queues[str(repo["id"])] = [{"number": 26, "title": "Skip me"}]

    updated = await coord.mark_task_done(t_nh["id"], note="Superseded by PR #29")
    assert updated["status"] == "done"
    assert updated["phase"] == "done"
    assert updated["stage"] == "done"
    assert updated["error_message"] == ""
    assert updated["blocking_issues"] == []
    assert updated["human_guidance"] == ""
    assert updated["last_summary"] == "Manually marked as done: Superseded by PR #29"
    assert updated["finished_at"] is not None
    assert updated["progress"]["detail"] == "Done · Marked manually"
    assert coord.repo_queues[str(repo["id"])] == []
    assert ("26", "auto-needs-human", None) in provider.transitions
    assert ("26", "auto-in-progress", None) in provider.transitions

    msgs = db.list_task_messages(t_nh["id"])
    assert len(msgs) == 1
    assert msgs[0]["role"] == "system"
    assert msgs[0]["mode"] == "done"
    assert "Superseded by PR #29" in msgs[0]["content"]

    assert db.find_resumable_task() is None
    assert db.find_queued_task() is None
    assert db.has_active_task_for_issue(repo["id"], 26) is False

    # 2) Mark a queued task done without a note (cleans queue_label)
    t_q = db.create_task(repo["id"], 27, issue_title="Drop queued", status="queued")
    provider.transitions.clear()
    updated_q = await coord.mark_task_done(t_q["id"])
    assert updated_q["status"] == "done"
    assert updated_q["last_summary"] == "Manually marked as done."
    assert ("27", "auto-ready", None) in provider.transitions

    # 3) Mark a waiting_quota task done (cleans in_progress_label & queue_label)
    t_wq = db.create_task(repo["id"], 28, issue_title="Drop quota", status="waiting_quota")
    provider.transitions.clear()
    updated_wq = await coord.mark_task_done(t_wq["id"])
    assert updated_wq["status"] == "done"
    assert ("28", "auto-in-progress", None) in provider.transitions
    assert ("28", "auto-ready", None) in provider.transitions

    # 4) Guards: missing -> LookupError, already done/approved -> ValueError, active -> Conflict
    with pytest.raises(LookupError):
        await coord.mark_task_done(999999)

    with pytest.raises(ValueError, match="already done"):
        await coord.mark_task_done(t_nh["id"])

    t_app = db.create_task(repo["id"], 29, status="approved", phase="done")
    with pytest.raises(ValueError, match="already approved"):
        await coord.mark_task_done(t_app["id"])

    t_act = db.create_task(repo["id"], 30, status="implementing", phase="implement")
    coord.active_task_id = t_act["id"]
    with pytest.raises(CoordinatorConflictError, match="currently running"):
        await coord.mark_task_done(t_act["id"])
    coord.active_task_id = None


@pytest.mark.asyncio
async def test_mark_task_done_atomic_before_provider_await_and_retry_review_stage(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "alpha"
    wt_dir = tmp_path / "wt-12"
    repo_dir.mkdir()
    wt_dir.mkdir()

    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingTransitionProvider(FakeTaskProvider):
        async def transition_item(
            self, workspace: Path, item_id: str, remove_tag: str | None, add_tag: str | None
        ) -> None:
            started.set()
            await release.wait()
            await super().transition_item(workspace, item_id, remove_tag, add_tag)

    db = Database(tmp_path / "atomic_done.db")
    repo = db.add_repo("alpha", str(repo_dir), max_rounds=3)
    provider = BlockingTransitionProvider([WorkItem(id="40", title="Race me", url="")])
    agent = FakeAgentProvider("agy", make_quota(), [])
    agents, providers = make_registries([agent], provider)
    coord = Coordinator(db, agents=agents, task_providers=providers)

    # 1) TOCTOU prevention: DB update and queue pruning commit before provider await
    queued_task = db.create_task(repo["id"], 40, issue_title="Race me", status="queued")
    coord.repo_queues[str(repo["id"])] = [{"number": 40, "title": "Race me"}]

    first = asyncio.create_task(coord.mark_task_done(queued_task["id"], note="No longer needed"))
    await started.wait()

    mid_state = db.get_task(queued_task["id"])
    assert mid_state is not None
    assert mid_state["status"] == "done"
    assert db.find_queued_task() is None
    assert coord.repo_queues[str(repo["id"])] == []

    with pytest.raises(ValueError, match="already done"):
        await coord.mark_task_done(queued_task["id"])

    release.set()
    res = await first
    assert res["status"] == "done"
    assert ("40", "auto-ready", None) in provider.transitions
    assert len(db.list_task_messages(queued_task["id"])) == 1

    # 2) retry_task with existing PR and no guidance sets next_phase='review' and stage='review'
    pr_task = db.create_task(
        repo["id"],
        41,
        issue_title="Retry review stage",
        status="needs_human",
        phase="review",
        stage="test",
        round_num=1,
        max_rounds=3,
    )
    db.update_task(pr_task["id"], pr_number=12, worktree_dir=str(wt_dir))
    retried = await coord.retry_task(pr_task["id"])
    assert retried["status"] == "queued"
    assert retried["phase"] == "review"
    assert retried["stage"] == "review"


async def test_incremental_review_context_and_delta_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 review stays fresh, receives round 1 context + delta diff, and updates SHA."""
    import subprocess

    def _git(cwd: Path, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True
        ).stdout.strip()

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    _git(repo_dir, "init", "-b", "main")
    _git(repo_dir, "config", "user.email", "d@e.com")
    _git(repo_dir, "config", "user.name", "D")
    (repo_dir / "app.py").write_text("X = 1\n", encoding="utf-8")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "chore: init")

    _git(repo_dir, "checkout", "-b", "feat/10-delta")
    (repo_dir / "app.py").write_text("X = 2\n", encoding="utf-8")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "feat: first change")
    sha1 = _git(repo_dir, "rev-parse", "HEAD")

    class CtxProvider(FakeTaskProvider):
        async def get_review_context(self, workspace: Path, review_id: str) -> dict:
            return {
                "number": int(review_id),
                "title": "feat: delta review",
                "body": "Closes #10",
                "head_branch": "feat/10-delta",
                "base_branch": "main",
                "files": ["app.py"],
                "diff": "+X = 2",
            }

    class AdvancingWorkerReviewAgent(FakeAgentProvider):
        async def run_turn(
            self,
            request: AgentTurnRequest,
            on_event: EventCallback | None = None,
        ) -> AgentTurnResult:
            res = await super().run_turn(request, on_event=on_event)
            if len(self.requests) == 2:
                # Worker fix round advances HEAD so round 2 review gets a delta diff.
                (request.workdir / "app.py").write_text("X = 3\n", encoding="utf-8")
            return res

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    db.set_setting("ci_checks_enabled", "false")
    db.set_setting("worker_model", "gemini-4-neon-high")
    repo = db.add_repo("repo", str(repo_dir), max_rounds=3)

    task = db.create_task(repo["id"], 10, issue_title="Delta review", status="queued")
    db.update_task(
        task["id"],
        status="reviewing",
        phase="review",
        round=1,
        pr_number=55,
        pr_url="https://github.com/o/r/pull/55",
        branch="feat/10-delta",
        worktree_dir=str(repo_dir),
        worker_conv_id="w-10",
    )

    provider = CtxProvider()
    agent = AdvancingWorkerReviewAgent(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="rev-r1",
                structured_output={
                    "verdict": "REQUEST_CHANGES",
                    "blocking_issues": ["Use X = 3 instead of X = 2"],
                    "summary": "Value should be 3",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-10",
                structured_output={
                    "status": "done",
                    "pr_number": 55,
                    "pr_url": "https://github.com/o/r/pull/55",
                    "branch": "feat/10-delta",
                    "worktree_dir": str(repo_dir),
                    "summary": "Updated X to 3",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="rev-r2",
                structured_output={
                    "verdict": "APPROVE",
                    "blocking_issues": [],
                    "summary": "Verified X = 3",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
        ],
    )
    monkeypatch.setattr("atc.coordinator.run_repo_checks", _noop_checks)
    ag_reg, tp_reg = make_registries([agent], provider)
    coord = Coordinator(db, agents=ag_reg, task_providers=tp_reg)

    await coord._execute_task(db.get_task(task["id"]))

    finished = db.get_task(task["id"])
    assert finished is not None
    assert finished["status"] == "approved"
    assert finished["round"] == 2
    assert finished["last_review_summary"] == "Verified X = 3"
    assert finished["last_review_blocking"] == []
    sha2 = _git(repo_dir, "rev-parse", "HEAD")
    assert sha2 != sha1
    assert finished["last_reviewed_sha"] == sha2

    # Round 2 review is a fresh session with round 1 context and delta diff
    assert agent.requests[0].resume_conv_id == ""
    assert agent.requests[2].resume_conv_id == ""
    r2_prompt = agent.requests[2].prompt
    assert "## Previous Review Context (Round 1)" in r2_prompt
    assert "Value should be 3" in r2_prompt
    assert "Use X = 3 instead of X = 2" in r2_prompt
    assert "Updated X to 3" in r2_prompt
    assert "### Delta Diff Since Round 1" in r2_prompt
    assert "+X = 3" in r2_prompt
    assert "Full PR diff omitted" in r2_prompt


async def _noop_checks(*args, **kwargs):
    return None


async def test_cache_aware_fix_resume_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix turns skip --resume when TTL expired or default/orchestrator context >= 100k."""
    import subprocess
    from datetime import UTC, datetime, timedelta

    def _git(cwd: Path, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True
        ).stdout.strip()

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    _git(repo_dir, "init", "-b", "main")
    _git(repo_dir, "config", "user.email", "d@e.com")
    _git(repo_dir, "config", "user.name", "D")
    (repo_dir / "mod.py").write_text("A = 1\n", encoding="utf-8")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "chore: init")
    _git(repo_dir, "checkout", "-b", "feat/9-cache")
    (repo_dir / "mod.py").write_text("A = 2\n", encoding="utf-8")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "feat: change mod")

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    repo = db.add_repo("repo", str(repo_dir), max_rounds=3)

    task = db.create_task(repo["id"], 9, issue_title="Cache gating", status="fixing", phase="fix")
    db.update_task(
        task["id"],
        pr_number=19,
        pr_url="https://github.com/o/r/pull/19",
        branch="feat/9-cache",
        worktree_dir=str(repo_dir),
        worker_conv_id="w-9",
        last_summary="Fix mod.py",
        blocking_issues=["Return int"],
    )

    # Seed a recent implement turn with peak context < 100k
    turn_id = db.create_turn(task["id"], kind="implement", round_num=1, conversation_id="w-9")
    db.finish_turn(turn_id, status="success", conversation_id="w-9")
    db.record_turn_step(
        turn_id,
        task["id"],
        step_index=1,
        step_type="agent_response",
        input_tokens=20_000,
        cache_read_tokens=30_000,
        total_tokens=20_000,
    )

    ag_reg, tp_reg = make_registries(
        [FakeAgentProvider("agy", make_quota(), [])], FakeTaskProvider()
    )
    coord = Coordinator(db, agents=ag_reg, task_providers=tp_reg)

    # 1) Recent + small context -> resumes
    cid, reason = coord._resolve_fix_resume_conv_id(
        task["id"], "w-9", worker_model="", settings=db.get_settings()
    )
    assert cid == "w-9" and reason == ""

    # 2) Large context (>= 100k) on default/orchestrator model -> fresh session
    db.record_turn_step(
        turn_id,
        task["id"],
        step_index=2,
        step_type="agent_response",
        input_tokens=60_000,
        cache_read_tokens=50_000,
        total_tokens=60_000,
    )
    cid_orch, reason_orch = coord._resolve_fix_resume_conv_id(
        task["id"], "w-9", worker_model="", settings=db.get_settings()
    )
    assert cid_orch == "" and "exceeds 100,000" in reason_orch

    cid_orch_named, reason_orch_named = coord._resolve_fix_resume_conv_id(
        task["id"], "w-9", worker_model="gemini-pro-orchestrator", settings=db.get_settings()
    )
    assert cid_orch_named == "" and "exceeds 100,000" in reason_orch_named

    # 3) Pinned single model with recent context >= 100k -> still resumes
    cid_pinned, reason_pinned = coord._resolve_fix_resume_conv_id(
        task["id"], "w-9", worker_model="gemini-4-neon-high", settings=db.get_settings()
    )
    assert cid_pinned == "w-9" and reason_pinned == ""

    # 4) Expired TTL -> fresh session even for pinned model; TTL=0 disables gating
    old_ts = (datetime.now(UTC) - timedelta(seconds=600)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with db.connect() as conn:
        conn.execute("UPDATE turns SET finished_at = ? WHERE id = ?", (old_ts, turn_id))

    cid_exp, reason_exp = coord._resolve_fix_resume_conv_id(
        task["id"], "w-9", worker_model="gemini-4-neon-high", settings=db.get_settings()
    )
    assert cid_exp == "" and "cache TTL" in reason_exp

    db.set_setting("fix_resume_max_age_sec", "not-a-number")
    cid_invalid_ttl, reason_invalid_ttl = coord._resolve_fix_resume_conv_id(
        task["id"], "w-9", worker_model="gemini-4-neon-high", settings=db.get_settings()
    )
    assert cid_invalid_ttl == "" and "300s cache TTL" in reason_invalid_ttl

    db.set_setting("fix_resume_max_age_sec", "0")
    cid_disabled, reason_disabled = coord._resolve_fix_resume_conv_id(
        task["id"], "w-9", worker_model="", settings=db.get_settings()
    )
    assert cid_disabled == "w-9" and reason_disabled == ""

    # 5) End-to-end _run_fix_phase sends empty resume_conv_id and fresh context block
    db.set_setting("fix_resume_max_age_sec", "300")
    db.set_setting("worker_model", "gemini-4-neon-high")
    agent = FakeAgentProvider(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-9-fresh",
                structured_output={
                    "status": "done",
                    "pr_number": 19,
                    "pr_url": "https://github.com/o/r/pull/19",
                    "branch": "feat/9-cache",
                    "worktree_dir": str(repo_dir),
                    "summary": "Fixed mod.py cleanly",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
        ],
    )
    ag_reg2, tp_reg2 = make_registries([agent], FakeTaskProvider())
    coord2 = Coordinator(db, agents=ag_reg2, task_providers=tp_reg2)
    ok = await coord2._run_fix_phase(db.get_task(task["id"]), repo)
    assert ok is True
    assert agent.requests[0].resume_conv_id == ""
    assert "## Task Context (Fresh Session)" in agent.requests[0].prompt
    assert "#9 — Cache gating" in agent.requests[0].prompt
    assert "- `mod.py`" in agent.requests[0].prompt


async def test_approve_then_ci_failure_updates_review_context_and_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """APPROVE followed by CI failure/timeout/error persists review context and SHA."""
    import subprocess

    def _git(cwd: Path, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True
        ).stdout.strip()

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    _git(repo_dir, "init", "-b", "main")
    _git(repo_dir, "config", "user.email", "d@e.com")
    _git(repo_dir, "config", "user.name", "D")
    (repo_dir / "app.py").write_text("V = 0\n", encoding="utf-8")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "chore: init")

    _git(repo_dir, "checkout", "-b", "feat/20-ci-delta")
    (repo_dir / "app.py").write_text("V = 1\n", encoding="utf-8")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "feat: v1")
    sha1 = _git(repo_dir, "rev-parse", "HEAD")

    class CtxCIProvider(CICheckTaskProvider):
        async def get_review_context(self, workspace: Path, review_id: str) -> dict:
            return {
                "number": int(review_id),
                "title": "feat: ci delta",
                "body": "Closes #20",
                "head_branch": "feat/20-ci-delta",
                "base_branch": "main",
                "files": ["app.py"],
                "diff": "+V = 1",
            }

    seen_shas: dict[str, str] = {}

    class ScriptedAgent(FakeAgentProvider):
        async def run_turn(
            self,
            request: AgentTurnRequest,
            on_event: EventCallback | None = None,
        ) -> AgentTurnResult:
            res = await super().run_turn(request, on_event=on_event)
            idx = len(self.requests)
            if idx == 2:
                (request.workdir / "app.py").write_text("V = 2\n", encoding="utf-8")
            elif idx == 4:
                seen_shas["before_fix2"] = _git(request.workdir, "rev-parse", "HEAD")
                st = db.get_task(task["id"])
                assert st is not None
                assert st["last_reviewed_sha"] == seen_shas["before_fix2"]
                assert "CI checks failed on PR #70" in st["last_review_summary"]
                assert any("test" in b for b in st["last_review_blocking"])
                (request.workdir / "app.py").write_text("V = 3\n", encoding="utf-8")
            return res

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    db.set_setting("ci_checks_enabled", "true")
    db.set_setting("ci_poll_interval_sec", "0")
    db.set_setting("worker_model", "gemini-4-neon-high")
    repo = db.add_repo("repo", str(repo_dir), max_rounds=3)

    task = db.create_task(repo["id"], 20, issue_title="CI delta", status="queued")
    db.update_task(
        task["id"],
        status="reviewing",
        phase="review",
        round=1,
        pr_number=70,
        pr_url="https://github.com/o/r/pull/70",
        branch="feat/20-ci-delta",
        worktree_dir=str(repo_dir),
        worker_conv_id="w-20",
    )

    ci_fail = CICheckResult(
        status="failed",
        checks=[CICheckItem(name="test", status="fail", workflow="CI", conclusion="FAILURE")],
        summary="1 check(s) failed: test",
    )
    ci_pass = CICheckResult(
        status="passed",
        checks=[CICheckItem(name="test", status="pass", workflow="CI", conclusion="SUCCESS")],
        summary="1/1 checks passed",
    )
    provider = CtxCIProvider(ci_sequence=[ci_fail, ci_fail, ci_pass])
    agent = ScriptedAgent(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="rev-r1",
                structured_output={
                    "verdict": "REQUEST_CHANGES",
                    "blocking_issues": ["Change V to 2"],
                    "summary": "R1 issue",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-20",
                structured_output={
                    "status": "done",
                    "pr_number": 70,
                    "pr_url": "https://github.com/o/r/pull/70",
                    "branch": "feat/20-ci-delta",
                    "worktree_dir": str(repo_dir),
                    "summary": "Updated V to 2",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="rev-r2",
                structured_output={
                    "verdict": "APPROVE",
                    "blocking_issues": [],
                    "summary": "R2 approved",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="w-20",
                structured_output={
                    "status": "done",
                    "pr_number": 70,
                    "pr_url": "https://github.com/o/r/pull/70",
                    "branch": "feat/20-ci-delta",
                    "worktree_dir": str(repo_dir),
                    "summary": "Fixed CI failure by setting V to 3",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="rev-r3",
                structured_output={
                    "verdict": "APPROVE",
                    "blocking_issues": [],
                    "summary": "R3 approved",
                },
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            ),
        ],
    )
    monkeypatch.setattr("atc.coordinator.run_repo_checks", _noop_checks)
    ag_reg, tp_reg = make_registries([agent], provider)
    coord = Coordinator(db, agents=ag_reg, task_providers=tp_reg)

    await coord._execute_task(db.get_task(task["id"]))

    sha2 = seen_shas["before_fix2"]
    sha3 = _git(repo_dir, "rev-parse", "HEAD")
    assert sha1 != sha2 != sha3

    finished = db.get_task(task["id"])
    assert finished is not None
    assert finished["status"] == "approved"
    assert finished["last_review_summary"] == "R3 approved"
    assert finished["last_review_blocking"] == []
    assert finished["last_reviewed_sha"] == sha3

    # Round 3 review stays fresh and receives CI failure context + sha2..sha3 delta diff
    assert agent.requests[4].resume_conv_id == ""
    r3_prompt = agent.requests[4].prompt
    assert "## Previous Review Context (Round 2)" in r3_prompt
    assert "CI checks failed on PR #70" in r3_prompt
    assert "R1 issue" not in r3_prompt
    assert "Change V to 2" not in r3_prompt
    assert "-V = 2" in r3_prompt
    assert "+V = 3" in r3_prompt
    assert "-V = 1" not in r3_prompt

    # CI failure exhaustion & CI error escalation also persist last_review_* and last_reviewed_sha
    db.update_task(
        task["id"],
        status="reviewing",
        phase="review",
        round=3,
        max_rounds=3,
        last_review_summary="",
        last_review_blocking=[],
        last_reviewed_sha="",
    )
    provider_exhaust = CtxCIProvider(ci_sequence=[ci_fail])
    agent_exhaust = FakeAgentProvider(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="rev-ex",
                structured_output={"verdict": "APPROVE", "blocking_issues": [], "summary": "OK"},
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            )
        ],
    )
    ag_ex, tp_ex = make_registries([agent_exhaust], provider_exhaust)
    coord_ex = Coordinator(db, agents=ag_ex, task_providers=tp_ex)
    await coord_ex._execute_task(db.get_task(task["id"]))
    ex_state = db.get_task(task["id"])
    assert ex_state is not None
    assert ex_state["status"] == "needs_human"
    assert "CI checks failed on PR #70" in ex_state["last_review_summary"]
    assert any("test" in b for b in ex_state["last_review_blocking"])
    assert ex_state["last_reviewed_sha"] == sha3

    db.update_task(
        task["id"],
        status="reviewing",
        phase="review",
        round=1,
        max_rounds=3,
        last_review_summary="",
        last_review_blocking=[],
        last_reviewed_sha="",
    )
    provider_err = CtxCIProvider(ci_sequence=[TaskProviderError("gh down")])
    agent_err = FakeAgentProvider(
        "agy",
        make_quota(),
        [
            AgentTurnResult(
                status="SUCCESS",
                conversation_id="rev-err",
                structured_output={"verdict": "APPROVE", "blocking_issues": [], "summary": "OK"},
                response_text="",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.5,
                num_turns=1,
            )
        ],
    )
    ag_err, tp_err = make_registries([agent_err], provider_err)
    coord_err = Coordinator(db, agents=ag_err, task_providers=tp_err)
    await coord_err._execute_task(db.get_task(task["id"]))
    err_state = db.get_task(task["id"])
    assert err_state is not None
    assert err_state["status"] == "needs_human"
    assert "could not be verified" in err_state["last_review_summary"]
    assert err_state["last_review_blocking"] == [err_state["last_review_summary"]]
    assert err_state["last_reviewed_sha"] == sha3


async def test_resolve_turn_mode_defaults_and_overrides(tmp_path: Path) -> None:
    assert Coordinator._resolve_turn_mode("implement", {}) == "auto"
    assert Coordinator._resolve_turn_mode("fix", {}) == "auto"
    assert Coordinator._resolve_turn_mode("followup", {}) == "auto"
    assert Coordinator._resolve_turn_mode("review", {}) == "auto"
    custom = {"agy_mode": "auto", "review_agy_mode": "plan", "fix_agy_mode": "accept-edits"}
    assert Coordinator._resolve_turn_mode("review", custom) == "plan"
    assert Coordinator._resolve_turn_mode("fix", custom) == "accept-edits"
    assert Coordinator._resolve_turn_mode("followup", custom) == "accept-edits"


async def test_review_missing_structured_output_and_stale_resumed_fix_diagnostics(
    tmp_path: Path,
) -> None:
    """Aborted mid-tool review/fix turns record error status and rich diagnostics."""

    class EventEmittingAgent(FakeAgentProvider):
        def __init__(
            self,
            name: str,
            quota: QuotaReport | None,
            scripted: list[tuple[list[dict], AgentTurnResult]],
        ) -> None:
            super().__init__(name, quota, [])
            self.scripted = list(scripted)

        async def run_turn(
            self,
            request: AgentTurnRequest,
            on_event: EventCallback | None = None,
        ) -> AgentTurnResult:
            self.requests.append(request)
            events, result = self.scripted.pop(0)
            if on_event is not None:
                for ev in events:
                    await on_event(ev)
            return result

    repo_dir = tmp_path / "alpha"
    wt_dir = tmp_path / "wt-38"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.update_settings(
        {
            "runner_enabled": "true",
            "review_agy_mode": "accept-edits",
            "fix_agy_mode": "accept-edits",
        }
    )
    repo = db.add_repo("alpha", str(repo_dir))
    task = db.create_task(repo["id"], 51, issue_title="Diagnostics test", status="reviewing")
    db.update_task(
        task["id"],
        phase="review",
        round=1,
        max_rounds=3,
        pr_number=57,
        pr_url="https://github.com/org/repo/pull/57",
        branch="feat/51-diag",
        worktree_dir=str(wt_dir),
        worker_conv_id="worker-conv-1",
    )

    provider = FakeTaskProvider()
    review_agent = EventEmittingAgent(
        "agy",
        make_quota(),
        [
            (
                [
                    {
                        "event": "step_update",
                        "step_update": {
                            "step_index": 20,
                            "step_type": "tool",
                            "tool_name": "run_command",
                            "state": "DONE",
                            "tool_info": {"parameters": {"CommandLine": "which claude codex"}},
                        },
                    }
                ],
                AgentTurnResult(
                    status="SUCCESS",
                    conversation_id="review-conv-38",
                    structured_output=None,
                    response_text="",
                    usage=TokenUsage(10, 5, 0, 0, 15),
                    duration_seconds=1.2,
                    num_turns=1,
                    stderr="canceled waiting for approval",
                ),
            )
        ],
    )
    ag_reg, tp_reg = make_registries([review_agent], provider)
    coord = Coordinator(db, agents=ag_reg, task_providers=tp_reg)
    await coord._execute_task(db.get_task(task["id"]))

    failed_rev = db.get_task(task["id"])
    assert failed_rev is not None
    assert failed_rev["status"] == "failed"
    assert "missing structured output" in failed_rev["error_message"]
    assert "turn aborted after step 20 run_command [DONE]" in failed_rev["error_message"]
    assert "--mode accept-edits" in failed_rev["error_message"]
    assert "stderr: canceled waiting for approval" in failed_rev["error_message"]

    audit = db.get_task_audit(task["id"])
    assert audit is not None
    assert audit["turns"][0]["status"] == "error"
    assert audit["turns"][0]["error_message"]
    assert audit["escalation"]["actions"][0]["label"] == "Inspect failed review session"
    assert audit["escalation"]["actions"][0]["command"] == "agy --resume review-conv-38"

    # Now verify resumed fix turn with CANCELED step rejects stale structured_output
    db.update_task(
        task["id"],
        status="fixing",
        phase="fix",
        round=1,
        worker_conv_id="worker-conv-1",
        last_summary="Prior blocking issue",
        blocking_issues=["Fix lint error"],
        error_message="",
    )
    fix_agent = EventEmittingAgent(
        "agy",
        make_quota(),
        [
            (
                [
                    {
                        "event": "step_update",
                        "step_update": {
                            "step_index": 61,
                            "step_type": "tool",
                            "tool_name": "run_command",
                            "state": "CANCELED",
                            "tool_info": {"parameters": {"CommandLine": "uv run pytest"}},
                        },
                    }
                ],
                AgentTurnResult(
                    status="SUCCESS",
                    conversation_id="worker-conv-1",
                    structured_output={"status": "done", "summary": "stale implement summary"},
                    response_text="",
                    usage=TokenUsage(10, 5, 0, 0, 15),
                    duration_seconds=0.8,
                    num_turns=1,
                ),
            )
        ],
    )
    ag_reg2, tp_reg2 = make_registries([fix_agent], provider)
    coord2 = Coordinator(db, agents=ag_reg2, task_providers=tp_reg2)
    await coord2._execute_task(db.get_task(task["id"]))

    failed_fix = db.get_task(task["id"])
    assert failed_fix is not None
    assert failed_fix["status"] == "failed"
    assert "ignoring stale structured output" in failed_fix["error_message"]
    assert "step 61 run_command [CANCELED]" in failed_fix["error_message"]
    assert "--mode accept-edits" in failed_fix["error_message"]

    fix_audit = db.get_task_audit(task["id"])
    assert fix_audit is not None
    fix_turn = fix_audit["turns"][-1]
    assert fix_turn["kind"] == "fix"
    assert fix_turn["status"] == "error"
    assert fix_turn["summary"] == ""
    assert fix_turn["steps"][0]["state"] == "CANCELED"
    assert fix_turn["steps"][0]["category"] == "error"


async def test_coordinator_repo_config_precedence_and_check_trust(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "fed-repo"
    wt_dir = tmp_path / "fed-wt"
    repo_dir.mkdir()
    wt_dir.mkdir()

    (repo_dir / ".atc.toml").write_text(
        """
[labels]
queue = "team-ready"
in_progress = "team-wip"
pr_open = "team-pr"
needs_human = "team-human"

[workflow]
max_rounds = 4

[agents]
worker_model = "repo-worker-model"
review_model = "repo-review-model"
worker_effort = "high"

[review]
ci_checks_enabled = false
worker_timeout = "45m"
review_timeout = "25m"
review_agy_mode = "accept-edits"

[checks]
commands = [["python3", "-c", "print('ok')"]]
timeout_sec = 42
""",
        encoding="utf-8",
    )

    db = Database(tmp_path / "atc.db")
    db.update_settings(
        {
            "runner_enabled": "true",
            "auto_worktree": "false",
            "skip_permissions": "false",
            "ci_checks_enabled": "true",
        }
    )
    repo = db.add_repo("fed", str(repo_dir))
    provider = FakeTaskProvider()
    provider.queued = [
        WorkItem(id="99", title="Federated config", url="https://github.com/o/r/issues/99")
    ]
    agent = FakeAgentProvider("agy", make_quota(), [])
    ag_reg, tp_reg = make_registries([agent], provider)
    coord = Coordinator(db, agents=ag_reg, task_providers=tp_reg)

    # Snapshot enriches repo with repo_config + effective metadata
    snap = coord.snapshot()
    snap_repo = snap["repos"][0]
    assert snap_repo["repo_config"]["present"] is True
    assert snap_repo["repo_config"]["valid"] is True
    assert snap_repo["effective"]["queue_label"] == "team-ready"
    assert snap_repo["effective"]["max_rounds"] == 4
    assert snap_repo["repo_config"]["untrusted_check_commands"] == [
        ["python3", "-c", "print('ok')"]
    ]

    # Model/effort resolution uses .atc.toml when local is unset
    assert coord.resolve_turn_model_and_effort(repo, is_review=False) == (
        "repo-worker-model",
        "high",
    )
    assert coord.resolve_turn_model_and_effort(repo, is_review=True) == (
        "repo-review-model",
        "high",
    )

    # Local override beats .atc.toml
    repo_ov = db.update_repo(repo["id"], worker_model="local-override-model")
    assert repo_ov is not None
    assert coord.resolve_turn_model_and_effort(repo_ov, is_review=False)[0] == (
        "local-override-model"
    )

    # poll_repo uses effective queue_label and logs untrusted check warning once (deduped)
    seen_labels: list[str] = []
    orig_list = provider.list_queued_items

    async def spy_list(workspace: Path, queue_filter: str, limit: int = 20):
        seen_labels.append(queue_filter)
        return await orig_list(workspace, queue_filter, limit=limit)

    monkeypatch.setattr(provider, "list_queued_items", spy_list)
    await coord.poll_repo(repo_ov)
    await coord.poll_repo(repo_ov)
    assert seen_labels == ["team-ready", "team-ready"]
    untrusted_logs = [
        e["message"] for e in coord.bus.history() if "untrusted .atc.toml check" in e["message"]
    ]
    assert len(untrusted_logs) == 1

    # _run_checks_for_repo blocks untrusted commands (calls run_repo_checks without commands)
    check_calls: list[tuple[object, float]] = []

    async def spy_run_checks(
        wt: Path, *, timeout_seconds: float = 300.0, commands: list[list[str]] | None = None
    ):
        check_calls.append((commands, timeout_seconds))
        return None

    monkeypatch.setattr("atc.coordinator.run_repo_checks", spy_run_checks)
    rt_untrusted = coord.resolve_repo_runtime(repo_ov)
    await coord._run_checks_for_repo(wt_dir, rt_untrusted)
    assert check_calls[-1] == (None, 42.0)

    # Trusted repo passes explicit commands and timeout_sec from .atc.toml
    repo_trusted = db.update_repo(repo["id"], trust_repo_checks=True)
    assert repo_trusted is not None
    rt_trusted = coord.resolve_repo_runtime(repo_trusted)
    await coord._run_checks_for_repo(wt_dir, rt_trusted)
    assert check_calls[-1] == ([["python3", "-c", "print('ok')"]], 42.0)

    # skip_permissions stays strictly local and review settings come from .atc.toml
    task = db.create_task(repo["id"], 99, issue_title="Turn cfg", status="implementing")
    agent.turns.append(
        AgentTurnResult(
            status="SUCCESS",
            conversation_id="c-cfg",
            structured_output={"status": "done", "summary": "ok"},
            response_text="",
            usage=TokenUsage(1, 1, 0, 0, 2),
            duration_seconds=0.1,
            num_turns=1,
        )
    )
    await coord._run_turn_with_retries(
        task_id=task["id"],
        repo=repo_trusted,
        agent=agent,
        kind="review",
        round_num=1,
        workdir=wt_dir,
        prompt="review",
        schema_path=coord.review_schema_path,
        is_review=True,
        resume_conv_id="",
    )
    assert agent.requests[-1].timeout == "25m"
    assert agent.requests[-1].mode == "accept-edits"
    assert agent.requests[-1].skip_permissions is False

    # _wait_for_ci_checks honors .atc.toml ci_checks_enabled = false
    ci_res = await coord._wait_for_ci_checks(
        task_id=task["id"],
        pr_number=10,
        repo_path=repo_dir,
        worktree_path=wt_dir,
        provider=provider,
        settings=rt_trusted.settings,
    )
    assert ci_res is None

    # Invalid .atc.toml logs warning and clears warning once fixed
    (repo_dir / ".atc.toml").write_text("skip_permissions = true\n", encoding="utf-8")
    rt_bad = coord.resolve_repo_runtime(repo_trusted)
    coord._log_repo_config_warnings(repo_trusted, rt_bad)
    assert any("Invalid .atc.toml" in e["message"] for e in coord.bus.history())
    (repo_dir / ".atc.toml").write_text("schema_version = 1\n", encoding="utf-8")
    rt_fixed = coord.resolve_repo_runtime(repo_trusted)
    coord._log_repo_config_warnings(repo_trusted, rt_fixed)
    assert repo["id"] not in coord._repo_config_warned





