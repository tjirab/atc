"""Tests for step-level spend & duration telemetry, analytics queries, and audit exports."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient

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
from atc.providers import TaskProviderRegistry, WorkItem
from atc.web import create_app


class StubTaskProvider:
    name = "github"
    display_name = "Stub GitHub"

    async def validate_workspace(self, path: str | Path) -> Path:
        return Path(path).resolve()

    async def count_open_reviews(self, workspace: Path) -> int:
        return 0

    async def list_queued_items(self, workspace: Path, queue_filter: str, limit: int = 20):
        return []

    async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
        return WorkItem(id=str(item_id), title=f"Issue {item_id}", url="")

    async def transition_item(self, workspace, item_id, remove_tag, add_tag) -> None:
        return None

    async def mark_review_ready(self, workspace: Path, review_id: str) -> None:
        return None

    async def post_comment(self, workspace, target_kind, target_id, body) -> None:
        return None

    async def init_tags(self, workspace: Path, tags: dict[str, tuple[str, str]]) -> None:
        return None


class StepEmittingAgent:
    name = "agy"
    display_name = "Step Emitting Agy"

    def is_available(self) -> bool:
        return True

    async def list_models(self) -> list[dict[str, str]]:
        return [{"id": "gemini-4-neon-high", "label": "Gemini 4 Neon (High)"}]

    async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
        return QuotaReport(
            selected_group="Gemini Models",
            fetched_at="2026-12-17T16:00:00Z",
            groups=[
                QuotaGroup(
                    name="Gemini Models",
                    description="Gemini",
                    buckets=[
                        QuotaBucket("w", "Weekly", "weekly", 0.9, "2026-12-23T16:00:00Z"),
                        QuotaBucket("5h", "5h", "5h", 0.9, "2026-12-17T18:00:00Z"),
                    ],
                )
            ],
        )

    async def run_turn(
        self, request: AgentTurnRequest, on_event: EventCallback | None = None
    ) -> AgentTurnResult:
        if on_event:
            await on_event({"event": "init", "conversation_id": "conv-steps"})
            await on_event(
                {
                    "event": "step_update",
                    "step_update": {
                        "step_index": 1,
                        "state": "DONE",
                        "step_type": "agent_response",
                        "duration_seconds": 4.5,
                        "usage": {
                            "input_tokens": 1000,
                            "output_tokens": 200,
                            "thinking_tokens": 150,
                            "cache_read_tokens": 0,
                            "total_tokens": 1200,
                        },
                    },
                }
            )
            await on_event(
                {
                    "event": "step_update",
                    "step_update": {
                        "step_index": 2,
                        "state": "DONE",
                        "step_type": "tool",
                        "tool_name": "run_command",
                        "duration_seconds": 12.25,
                        "tool_info": {
                            "name": "run_command",
                            "parameters": {"CommandLine": "uv run pytest -v"},
                        },
                    },
                }
            )
            await on_event(
                {
                    "event": "step_update",
                    "step_update": {
                        "step_index": 3,
                        "state": "DONE",
                        "step_type": "agent_response",
                        "duration_seconds": 2.25,
                        "usage": {
                            "input_tokens": 300,
                            "output_tokens": 100,
                            "thinking_tokens": 50,
                            "cache_read_tokens": 900,
                            "total_tokens": 400,
                        },
                    },
                }
            )
        return AgentTurnResult(
            status="SUCCESS",
            conversation_id="conv-steps",
            structured_output={
                "verdict": "APPROVE",
                "blocking_issues": [],
                "triaged_issue_urls": [],
                "summary": "Clean",
            },
            response_text="",
            usage=TokenUsage(1300, 300, 200, 900, 1600),
            duration_seconds=19.0,
            num_turns=1,
        )


def test_record_turn_step_idempotent_and_analytics_rollups(tmp_path: Path) -> None:
    db = Database(tmp_path / "atc.db")
    r1 = db.add_repo("alpha", str(tmp_path / "alpha"))
    r2 = db.add_repo("beta", str(tmp_path / "beta"))

    t1 = db.create_task(r1["id"], 11, issue_title="Fast task", status="approved")
    t2 = db.create_task(r2["id"], 22, issue_title="Heavy task", status="approved")

    turn1 = db.create_turn(t1["id"], kind="implement", round_num=1, model="gemini-4-neon-high")
    db.record_turn_step(
        turn1,
        t1["id"],
        step_index=1,
        step_type="tool",
        tool_name="run_command",
        label="uv run pytest",
        duration_seconds=3.0,
        total_tokens=0,
    )
    # Idempotent upsert on same (turn_id, step_index)
    db.record_turn_step(
        turn1,
        t1["id"],
        step_index=1,
        step_type="tool",
        tool_name="run_command",
        label="uv run pytest -v",
        duration_seconds=8.0,
        total_tokens=100,
    )
    db.finish_turn(
        turn1,
        status="success",
        input_tokens=800,
        output_tokens=200,
        thinking_tokens=100,
        cache_read_tokens=400,
        total_tokens=1000,
        duration_seconds=10.0,
    )

    turn2 = db.create_turn(t2["id"], kind="review", round_num=1, model="claude-opus-5-5-high")
    db.record_turn_step(
        turn2,
        t2["id"],
        step_index=1,
        step_type="agent_response",
        label="agent_response",
        duration_seconds=25.0,
        input_tokens=3000,
        output_tokens=1000,
        thinking_tokens=500,
        cache_read_tokens=1000,
        total_tokens=4000,
    )
    db.finish_turn(
        turn2,
        status="success",
        input_tokens=3000,
        output_tokens=1000,
        thinking_tokens=500,
        cache_read_tokens=1000,
        total_tokens=4000,
        duration_seconds=30.0,
    )

    steps_t1 = db.list_turn_steps(t1["id"])
    assert len(steps_t1) == 1
    assert steps_t1[0]["label"] == "uv run pytest -v"
    assert steps_t1[0]["duration_seconds"] == 8.0

    # Global analytics
    all_stats = db.get_analytics(days=None)
    assert all_stats["summary"]["total_tasks"] == 2
    assert all_stats["summary"]["total_turns"] == 2
    assert all_stats["summary"]["total_steps"] == 2
    assert all_stats["summary"]["total_tokens"] == 5000
    assert all_stats["summary"]["total_duration_seconds"] == 40.0
    assert len(all_stats["by_repo"]) == 2
    assert len(all_stats["by_model"]) == 2
    assert len(all_stats["over_time"]) == 1
    assert all_stats["heaviest_tasks"][0]["task_id"] == t2["id"]
    assert all_stats["slowest_steps"][0]["duration_seconds"] == 25.0

    # Filter by repo_id
    alpha_stats = db.get_analytics(repo_id=r1["id"], days=None)
    assert alpha_stats["summary"]["total_tasks"] == 1
    assert alpha_stats["summary"]["total_tokens"] == 1000

    # Filter by model
    claude_stats = db.get_analytics(model="claude-opus-5-5-high", days=None)
    assert claude_stats["summary"]["total_turns"] == 1
    assert claude_stats["summary"]["total_tokens"] == 4000

    # Task audit
    audit = db.get_task_audit(t1["id"])
    assert audit is not None
    assert audit["turns"][0]["pct_tokens"] == 100.0
    assert audit["turns"][0]["steps"][0]["label"] == "uv run pytest -v"


async def test_coordinator_persists_step_telemetry_and_sums_live_tokens(tmp_path: Path) -> None:
    repo_dir = tmp_path / "alpha"
    wt_dir = tmp_path / "wt-1"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    repo = db.add_repo("alpha", str(repo_dir), worker_model="gemini-4-neon-high")
    task = db.create_task(
        repo["id"], 10, status="reviewing", phase="review", round_num=1, max_rounds=2
    )
    db.update_task(task["id"], pr_number=5, worktree_dir=str(wt_dir))
    task = db.get_task(task["id"])
    assert task is not None

    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(StepEmittingAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(StubTaskProvider())

    coord = Coordinator(db, agents=agents, task_providers=providers)
    done = await coord._run_review_phase(task, repo)
    assert done is True

    audit = db.get_task_audit(task["id"])
    assert audit is not None
    steps = audit["turns"][0]["steps"]
    assert len(steps) == 3
    assert steps[0]["step_type"] == "agent_response"
    assert steps[0]["total_tokens"] == 1200
    assert steps[1]["tool_name"] == "run_command"
    assert steps[1]["label"] == "uv run pytest -v"
    assert steps[1]["duration_seconds"] == 12.25
    assert steps[2]["cache_read_tokens"] == 900
    assert audit["by_step_type"][0]["step_key"] == "tool:run_command"


def test_analytics_and_export_web_routes(tmp_path: Path) -> None:
    repo_dir = tmp_path / "alpha"
    repo_dir.mkdir()
    db = Database(tmp_path / "atc.db")
    repo = db.add_repo("alpha", str(repo_dir))
    task = db.create_task(repo["id"], 7, issue_title="Slow query", status="approved")
    turn_id = db.create_turn(task["id"], kind="implement", round_num=1, model="gemini-4-neon-high")
    db.record_turn_step(
        turn_id,
        task["id"],
        step_index=1,
        step_type="tool",
        tool_name="run_command",
        label="uv run pytest",
        duration_seconds=14.2,
        total_tokens=250,
    )
    db.finish_turn(turn_id, status="success", total_tokens=1500, duration_seconds=18.5)

    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(StepEmittingAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(StubTaskProvider())
    coord = Coordinator(db, agents=agents, task_providers=providers)
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        r_page = client.get("/analytics")
        assert r_page.status_code == 200
        assert "Analytics &amp; Audit" in r_page.text

        r_api = client.get(f"/api/analytics?repo_id={repo['id']}&days=0")
        assert r_api.status_code == 200
        assert r_api.json()["summary"]["total_steps"] == 1

        r_task_audit = client.get(f"/api/tasks/{task['id']}/audit")
        assert r_task_audit.status_code == 200
        assert r_task_audit.json()["turns"][0]["steps"][0]["label"] == "uv run pytest"

        r_detail = client.get(f"/tasks/{task['id']}")
        assert r_detail.status_code == 200
        assert "Step Timeline" in r_detail.text
        assert "uv run pytest" in r_detail.text

        r_csv = client.get("/api/audit/export?format=csv&scope=steps")
        assert r_csv.status_code == 200
        rows = list(csv.DictReader(io.StringIO(r_csv.text)))
        assert len(rows) == 1
        assert rows[0]["label"] == "uv run pytest"
        assert rows[0]["model"] == "gemini-4-neon-high"

        r_json = client.get("/api/audit/export?format=json&scope=turns")
        assert r_json.status_code == 200
        turns_export = json.loads(r_json.text)
        assert len(turns_export) == 1
        assert turns_export[0]["total_tokens"] == 1500
