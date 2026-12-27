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


def test_waterfall_modes_parallelism_and_task_diagnostics(tmp_path: Path) -> None:
    db = Database(tmp_path / "atc.db")
    repo = db.add_repo("alpha", str(tmp_path / "alpha"))
    task = db.create_task(repo["id"], 99, issue_title="Bottleneck audit", status="approved")
    db.update_task(task["id"], round=2)

    # Turn 1: Exact mode with parallel tool batch, duplicate call, and input spike.
    t1 = db.create_turn(task["id"], kind="implement", round_num=1, model="gemini-4-neon-high")
    db.record_turn_step(
        t1,
        task["id"],
        step_index=1,
        step_type="agent_response",
        label="agent_response",
        duration_seconds=5.0,
        start_offset_seconds=0.0,
        input_tokens=2000,
        output_tokens=500,
        thinking_tokens=300,
        cache_read_tokens=0,
        total_tokens=2500,
    )
    # Parallel batch starting at +5.0s
    db.record_turn_step(
        t1,
        task["id"],
        step_index=2,
        step_type="tool",
        tool_name="run_command",
        label="gh pr view 545",
        duration_seconds=10.0,
        start_offset_seconds=5.0,
    )
    db.record_turn_step(
        t1,
        task["id"],
        step_index=3,
        step_type="tool",
        tool_name="read_file",
        label="/repo/src/big_file.py",
        duration_seconds=9.5,
        start_offset_seconds=5.2,
    )
    # Duplicate call in same turn
    db.record_turn_step(
        t1,
        task["id"],
        step_index=4,
        step_type="tool",
        tool_name="run_command",
        label="gh pr view 545",
        duration_seconds=8.0,
        start_offset_seconds=15.0,
    )
    # Large input spike after preceding tools
    db.record_turn_step(
        t1,
        task["id"],
        step_index=5,
        step_type="agent_response",
        label="agent_response",
        duration_seconds=6.0,
        start_offset_seconds=23.0,
        input_tokens=16500,
        output_tokens=400,
        thinking_tokens=2000,
        cache_read_tokens=2000,
        total_tokens=16900,
    )
    db.finish_turn(
        t1,
        status="success",
        input_tokens=18500,
        output_tokens=900,
        thinking_tokens=2300,
        cache_read_tokens=2000,
        total_tokens=19400,
        duration_seconds=30.0,
    )

    # Turn 2: Reconstructed mode via recorded_at timestamps spread from turn.started_at
    t2 = db.create_turn(task["id"], kind="fix", round_num=1, model="gemini-4-neon-high")
    db.record_turn_step(
        t2,
        task["id"],
        step_index=1,
        step_type="tool",
        tool_name="run_command",
        label="uv run pytest -v",
        duration_seconds=35.0,
    )
    db.record_turn_step(
        t2,
        task["id"],
        step_index=2,
        step_type="tool",
        tool_name="edit_file",
        label="/repo/src/app.py",
        duration_seconds=4.0,
    )
    with db.connect() as conn:
        conn.execute(
            "UPDATE turns SET started_at = '2026-12-17T10:00:00Z', "
            "finished_at = '2026-12-17T10:00:40Z' WHERE id = ?",
            (t2,),
        )
        conn.execute(
            "UPDATE turn_steps SET recorded_at = '2026-12-17T10:00:36Z' "
            "WHERE turn_id = ? AND step_index = 1",
            (t2,),
        )
        conn.execute(
            "UPDATE turn_steps SET recorded_at = '2026-12-17T10:00:36Z' "
            "WHERE turn_id = ? AND step_index = 2",
            (t2,),
        )
    db.finish_turn(
        t2,
        status="success",
        input_tokens=8000,
        output_tokens=1000,
        thinking_tokens=1500,
        cache_read_tokens=1000,
        total_tokens=9000,
        duration_seconds=40.0,
    )
    # Restore realistic timestamps on t2 after finish_turn overwrote finished_at
    with db.connect() as conn:
        conn.execute(
            "UPDATE turns SET started_at = '2026-12-17T10:00:00Z', "
            "finished_at = '2026-12-17T10:00:40Z' WHERE id = ?",
            (t2,),
        )

    # Turn 3: Estimated fallback mode (no start_offset_seconds and no recorded_at spread)
    t3 = db.create_turn(task["id"], kind="review", round_num=2, model="gemini-4-neon-high")
    db.record_turn_step(
        t3,
        task["id"],
        step_index=1,
        step_type="agent_response",
        label="agent_response",
        duration_seconds=3.0,
        input_tokens=1000,
        output_tokens=300,
        total_tokens=1300,
    )
    db.record_turn_step(
        t3,
        task["id"],
        step_index=2,
        step_type="tool",
        tool_name="read_file",
        label="/repo/README.md",
        duration_seconds=2.0,
    )
    with db.connect() as conn:
        conn.execute(
            "UPDATE turns SET started_at = '2026-12-17T10:01:00Z', "
            "finished_at = '2026-12-17T10:01:05Z' WHERE id = ?",
            (t3,),
        )
        conn.execute(
            "UPDATE turn_steps SET recorded_at = '2026-12-17T10:01:00Z' WHERE turn_id = ?",
            (t3,),
        )
    db.finish_turn(
        t3,
        status="success",
        input_tokens=1000,
        output_tokens=300,
        total_tokens=1300,
        duration_seconds=5.0,
    )
    with db.connect() as conn:
        conn.execute(
            "UPDATE turns SET started_at = '2026-12-17T10:01:00Z', "
            "finished_at = '2026-12-17T10:01:05Z' WHERE id = ?",
            (t3,),
        )

    audit = db.get_task_audit(task["id"])
    assert audit is not None

    turn1_audit, turn2_audit, turn3_audit = audit["turns"]
    assert turn1_audit["waterfall_timing_mode"] == "exact"
    assert turn1_audit["parallelism_ratio"] > 1.0
    assert turn1_audit["steps"][1]["category"] == "command"
    assert turn1_audit["steps"][2]["category"] == "read"
    assert turn1_audit["steps"][3]["is_duplicate"] is True
    assert turn1_audit["steps"][1]["is_bottleneck"] is True

    assert turn2_audit["waterfall_timing_mode"] == "reconstructed"
    assert turn2_audit["steps"][1]["category"] == "edit"
    assert turn2_audit["steps"][0]["is_bottleneck"] is True

    assert turn3_audit["waterfall_timing_mode"] == "estimated"
    assert turn3_audit["steps"][0]["start_offset_seconds"] == 0.0
    assert turn3_audit["steps"][1]["start_offset_seconds"] == 3.0

    wf = audit["task_waterfall"]
    assert len(wf["turns"]) == 3
    assert wf["active_duration_seconds"] == 75.0
    assert wf["total_span_seconds"] >= 75.0

    diag = audit["diagnostics"]
    assert diag["rework"]["first_pass_tokens"] == 19400
    assert diag["rework"]["rework_tokens"] == 10300
    assert diag["rework"]["rework_pct"] > 30.0
    assert len(diag["duplicate_tool_calls"]) == 1
    assert diag["duplicate_tool_calls"][0]["label"] == "gh pr view 545"
    assert diag["duplicate_tool_calls"][0]["wasted_duration_seconds"] == 8.0
    assert len(diag["input_spikes"]) == 1
    assert diag["input_spikes"][0]["input_tokens"] == 16500
    assert len(diag["input_spikes"][0]["preceding_tools"]) == 3
    assert diag["bottlenecks"]["slowest_turn"]["id"] == t2
    assert any("duplicate tool call" in rec for rec in diag["recommendations"])
    assert any("Rework tax" in rec for rec in diag["recommendations"])
    assert any("input spike" in rec for rec in diag["recommendations"])
    assert any("Slow tool step" in rec for rec in diag["recommendations"])


def test_analytics_token_io_slowest_tasks_and_optimization_report(tmp_path: Path) -> None:
    repo_dir = tmp_path / "alpha"
    repo_dir.mkdir()
    db = Database(tmp_path / "atc.db")
    repo = db.add_repo("alpha", str(repo_dir))

    # Fast but high-token task
    t_tok = db.create_task(repo["id"], 1, issue_title="Token heavy", status="approved")
    turn_a = db.create_turn(t_tok["id"], kind="implement", round_num=1, model="gemini-4-neon-high")
    db.record_turn_step(
        turn_a,
        t_tok["id"],
        step_index=1,
        step_type="tool",
        tool_name="run_command",
        label="gh pr diff 1",
        duration_seconds=3.0,
        start_offset_seconds=0.0,
    )
    db.record_turn_step(
        turn_a,
        t_tok["id"],
        step_index=2,
        step_type="tool",
        tool_name="run_command",
        label="gh pr diff 1",
        duration_seconds=4.5,
        start_offset_seconds=3.0,
    )
    db.finish_turn(
        turn_a,
        status="success",
        input_tokens=10000,
        output_tokens=1000,
        thinking_tokens=2000,
        cache_read_tokens=5000,
        total_tokens=11000,
        duration_seconds=10.0,
    )

    # Slow but low-token task with round 2 rework
    t_slow = db.create_task(repo["id"], 2, issue_title="Duration heavy", status="approved")
    db.update_task(t_slow["id"], round=2)
    turn_b = db.create_turn(t_slow["id"], kind="fix", round_num=1, model="gemini-4-neon-high")
    db.finish_turn(
        turn_b,
        status="success",
        input_tokens=2000,
        output_tokens=500,
        thinking_tokens=500,
        cache_read_tokens=1000,
        total_tokens=2500,
        duration_seconds=95.0,
    )

    # Task with 0 turns to ensure task_detail renders cleanly when empty
    t_empty = db.create_task(repo["id"], 3, issue_title="Queued only", status="queued")

    analytics = db.get_analytics(days=None)
    assert analytics["heaviest_tasks"][0]["task_id"] == t_tok["id"]
    assert analytics["slowest_tasks"][0]["task_id"] == t_slow["id"]
    tio = analytics["token_io"]
    assert tio["duplicate_tool_call_count"] == 1
    assert tio["duplicate_tool_wasted_seconds"] == 4.5
    assert tio["top_repeated_tools"][0]["label"] == "gh pr diff 1"
    assert tio["first_pass_approval_rate_pct"] == 50.0
    assert tio["rework_tokens"] == 2500

    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(StepEmittingAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(StubTaskProvider())
    coord = Coordinator(db, agents=agents, task_providers=providers)
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        r_md = client.get(f"/api/audit/optimization-report?task_id={t_tok['id']}")
        assert r_md.status_code == 200
        assert "text/markdown" in r_md.headers["content-type"]
        assert "ATC Task Optimization Brief" in r_md.text
        assert "gh pr diff 1" in r_md.text

        r_json = client.get("/api/audit/optimization-report?days=0&format=json")
        assert r_json.status_code == 200
        payload = r_json.json()
        assert payload["scope"] == "analytics"
        assert "ATC Token I/O & Bottleneck Optimization Brief" in payload["markdown"]
        assert payload["data"]["slowest_tasks"][0]["task_id"] == t_slow["id"]

        assert client.get("/api/audit/optimization-report?task_id=999999").status_code == 404
        assert client.get("/api/audit/optimization-report?format=xml").status_code == 400

        r_detail = client.get(f"/tasks/{t_tok['id']}")
        assert r_detail.status_code == 200
        assert "Task Execution Waterfall" in r_detail.text
        assert "Bottlenecks &amp; Token I/O Diagnostics" in r_detail.text
        assert "Copy Optimization Brief" in r_detail.text
        assert "Tokens (% share)" in r_detail.text
        assert "Duration (% share)" in r_detail.text
        assert "wf-bar-" in r_detail.text
        assert "Step Timeline" in r_detail.text

        r_empty = client.get(f"/tasks/{t_empty['id']}")
        assert r_empty.status_code == 200
        assert "No turns executed yet." in r_empty.text

        r_analytics = client.get("/analytics")
        assert r_analytics.status_code == 200
        assert "Autonomy &amp; Efficiency Pulse" in r_analytics.text
        assert "Top Bottlenecks" in r_analytics.text
        assert "Worker &rarr; Reviewer Pairing Matrix" in r_analytics.text
        assert "Outlier Tasks" in r_analytics.text
        assert "Copy Optimization Brief" in r_analytics.text
        assert "Token I/O Health" in r_analytics.text


def test_step_labels_non_duplicate_tools_overlap_and_resume_waterfall_clamp(
    tmp_path: Path,
) -> None:
    """Verify false-positive duplicate filtering, overlap subtraction, and waterfall clamping."""
    from atc.coordinator import _extract_step_label

    assert (
        _extract_step_label(
            {
                "tool_name": "update_steps",
                "tool_info": {
                    "parameters": {
                        "steps": [
                            {"title": "A", "status": "done"},
                            {"title": "B", "status": "in_progress"},
                        ]
                    }
                },
            }
        )
        == "update_steps (1/2 done)"
    )
    assert (
        _extract_step_label(
            {
                "tool_name": "read_file",
                "tool_info": {
                    "parameters": {"Path": "/repo/app.py", "StartLine": 10, "EndLine": 40}
                },
            }
        )
        == "/repo/app.py#L10-40"
    )
    assert (
        _extract_step_label(
            {
                "tool_name": "read_file",
                "tool_info": {"parameters": {"Path": "/repo/app.py", "StartLine": 5}},
            }
        )
        == "/repo/app.py#L5"
    )
    assert (
        _extract_step_label(
            {
                "tool_name": "read_file",
                "tool_info": {"parameters": {"Path": "/repo/app.py", "EndLine": 20}},
            }
        )
        == "/repo/app.py#L1-20"
    )
    assert (
        _extract_step_label(
            {
                "tool_name": "search_web",
                "tool_info": {"parameters": {"query": "pytest-xdist coverage"}},
            }
        )
        == "pytest-xdist coverage"
    )
    assert (
        _extract_step_label(
            {
                "tool_name": "grep",
                "tool_info": {"parameters": {"pattern": "TODO|FIXME"}},
            }
        )
        == "TODO|FIXME"
    )

    repo_dir = tmp_path / "alpha"
    repo_dir.mkdir()
    db = Database(tmp_path / "atc.db")
    repo = db.add_repo("alpha", str(repo_dir))
    task = db.create_task(repo["id"], 15, issue_title="Diag accuracy", status="approved")

    # Turn 1: update_steps & edit_file repeated should NOT be flagged as duplicates;
    # parallel tool overlapping agent_response should subtract overlap.
    t1 = db.create_turn(task["id"], kind="implement", round_num=1, model="gemini-4-neon-high")
    db.record_turn_step(
        t1,
        task["id"],
        step_index=1,
        step_type="agent_response",
        label="agent_response",
        duration_seconds=10.0,
        start_offset_seconds=0.0,
        input_tokens=1000,
        output_tokens=200,
        total_tokens=1200,
    )
    db.record_turn_step(
        t1,
        task["id"],
        step_index=2,
        step_type="tool",
        tool_name="update_steps",
        label="update_steps",
        duration_seconds=9.0,
        start_offset_seconds=1.5,
    )
    db.record_turn_step(
        t1,
        task["id"],
        step_index=3,
        step_type="tool",
        tool_name="update_steps",
        label="update_steps",
        duration_seconds=5.0,
        start_offset_seconds=11.0,
    )
    db.record_turn_step(
        t1,
        task["id"],
        step_index=4,
        step_type="tool",
        tool_name="edit_file",
        label="/repo/app.py",
        duration_seconds=1.0,
        start_offset_seconds=16.0,
    )
    db.record_turn_step(
        t1,
        task["id"],
        step_index=5,
        step_type="tool",
        tool_name="edit_file",
        label="/repo/app.py",
        duration_seconds=1.0,
        start_offset_seconds=17.0,
    )
    db.record_turn_step(
        t1,
        task["id"],
        step_index=6,
        step_type="tool",
        tool_name="run_command",
        label="make check",
        duration_seconds=3.0,
        start_offset_seconds=18.0,
    )
    db.record_turn_step(
        t1,
        task["id"],
        step_index=7,
        step_type="agent_response",
        label="agent_response",
        duration_seconds=8.0,
        start_offset_seconds=21.0,
        input_tokens=500,
        output_tokens=100,
        total_tokens=600,
    )
    # Emitted at 23.0 while agent_response ends at 29.0 -> ends at 30.0 (only 1.0s non-overlapping)
    db.record_turn_step(
        t1,
        task["id"],
        step_index=8,
        step_type="tool",
        tool_name="run_command",
        label="make check",
        duration_seconds=7.0,
        start_offset_seconds=23.0,
    )
    db.finish_turn(t1, status="success", total_tokens=1800, duration_seconds=30.0)

    # Turn 2: historical corrupted `--resume` duration (767s vs 10s wall clock) is clamped
    t2 = db.create_turn(task["id"], kind="fix", round_num=1, model="gemini-4-neon-high")
    db.finish_turn(t2, status="success", total_tokens=500, duration_seconds=767.0)
    # Turn 3: running turn with finished_at=None uses duration_seconds directly
    t3 = db.create_turn(task["id"], kind="review", round_num=2, model="gemini-4-neon-high")
    with db.connect() as conn:
        conn.execute(
            "UPDATE turns SET started_at = '2026-12-17T10:00:00Z', "
            "finished_at = '2026-12-17T10:00:30Z' WHERE id = ?",
            (t1,),
        )
        conn.execute(
            "UPDATE turns SET started_at = '2026-12-17T10:01:00Z', "
            "finished_at = '2026-12-17T10:01:10Z' WHERE id = ?",
            (t2,),
        )
        conn.execute(
            "UPDATE turns SET started_at = '2026-12-17T10:02:00Z', "
            "finished_at = NULL, duration_seconds = 12.0 WHERE id = ?",
            (t3,),
        )

    audit = db.get_task_audit(task["id"])
    assert audit is not None
    dups = audit["diagnostics"]["duplicate_tool_calls"]
    assert len(dups) == 1
    assert dups[0]["tool_name"] == "run_command"
    assert dups[0]["wasted_duration_seconds"] == 1.0

    wf_t2 = audit["task_waterfall"]["turns"][1]
    assert wf_t2["end_offset_seconds"] - wf_t2["start_offset_seconds"] == 10.0
    wf_t3 = audit["task_waterfall"]["turns"][2]
    assert wf_t3["end_offset_seconds"] - wf_t3["start_offset_seconds"] == 12.0

    analytics = db.get_analytics(days=None)
    assert analytics["token_io"]["duplicate_tool_call_count"] == 1
    assert analytics["token_io"]["top_repeated_tools"][0]["tool_name"] == "run_command"


def test_composition_profiling_and_empty_state(tmp_path: Path) -> None:
    from atc.analytics import (
        _parse_json_list,
        analytics_where,
        classify_step_category,
        compute_delta,
        format_analytics_sections,
    )

    w_sql, w_params = analytics_where(task_id=42)
    assert w_sql == "WHERE t.id = ?"
    assert w_params == [42]

    assert _parse_json_list(None) == []
    assert _parse_json_list("{bad") == []
    assert _parse_json_list('{"a": 1}') == []
    assert _parse_json_list('["fix bug", "", "  "]') == ["fix bug"]

    assert classify_step_category("tool", "run_command", "ERROR") == "error"
    assert classify_step_category("agent_response", "", "DONE") == "llm"
    assert classify_step_category("tool", "run_command", "DONE") == "command"
    assert classify_step_category("tool", "read_file", "DONE") == "read"
    assert classify_step_category("tool", "edit_file", "DONE") == "edit"
    assert classify_step_category("tool", "manage_task", "DONE") == "other"

    assert compute_delta(0, 0) == {"abs": 0, "pct": 0.0, "direction": "flat"}
    assert compute_delta(10, 0) == {"abs": 10, "pct": None, "direction": "up"}
    assert compute_delta(5, 10) == {"abs": -5, "pct": -50.0, "direction": "down"}

    db = Database(tmp_path / "empty.db")
    empty = db.get_analytics(days=None)
    assert empty["composition"]["by_step_category"] == []
    assert empty["composition"]["phase_tool_matrix"] == []
    assert empty["composition"]["by_round"] == []
    assert empty["composition"]["turn_composition"]["avg_turns_per_task"] == 0.0
    assert empty["rework_attribution"]["total_rework_turns"] == 0
    assert empty["rework_attribution"]["causes"] == []
    assert empty["period_comparison"]["available"] is False
    assert format_analytics_sections(empty) == []

    # Populate multi-phase, multi-round, multi-category telemetry
    repo = db.add_repo("alpha", str(tmp_path / "alpha"))
    task = db.create_task(repo["id"], 101, issue_title="Composition", status="approved")
    db.update_task(task["id"], round=2)

    t1 = db.create_turn(task["id"], kind="implement", round_num=1, model="m-a")
    db.record_turn_step(
        t1, task["id"], step_index=1, step_type="agent_response", label="resp",
        duration_seconds=4.0, total_tokens=1000,
    )
    db.record_turn_step(
        t1, task["id"], step_index=2, step_type="tool", tool_name="read_file", label="a.py",
        duration_seconds=1.0,
    )
    db.record_turn_step(
        t1, task["id"], step_index=3, step_type="tool", tool_name="edit_file", label="a.py",
        duration_seconds=2.0,
    )
    db.record_turn_step(
        t1, task["id"], step_index=4, step_type="tool", tool_name="run_command", label="pytest",
        duration_seconds=6.0,
    )
    db.record_turn_step(
        t1, task["id"], step_index=5, step_type="tool", tool_name="manage_task", label="list",
        duration_seconds=0.5,
    )
    db.record_turn_step(
        t1, task["id"], step_index=6, step_type="tool", tool_name="run_command", label="bad",
        state="ERROR", duration_seconds=0.5,
    )
    db.finish_turn(t1, status="success", total_tokens=1000, duration_seconds=14.0)

    t2 = db.create_turn(task["id"], kind="fix", round_num=2, model="m-a")
    db.finish_turn(t2, status="success", total_tokens=500, duration_seconds=6.0)

    data = db.get_analytics(days=None)
    comp = data["composition"]
    cats = {c["category"] for c in comp["by_step_category"]}
    assert cats == {"llm", "read", "edit", "command", "other", "error"}
    assert len(comp["phase_tool_matrix"]) == 2
    assert len(comp["by_round"]) == 2
    assert comp["turn_composition"]["avg_turns_per_task"] == 2.0
    assert comp["turn_composition"]["rework_duration_pct"] == 30.0
    assert comp["turn_composition"]["llm_duration_seconds"] == 4.0
    assert comp["turn_composition"]["tool_duration_seconds"] == 10.0

    # Optimization report includes new sections
    report = db.build_optimization_report(days=None)
    assert report is not None
    assert "## Task Composition" in report
    assert "## Rework-Cause Attribution" in report


def test_rework_cause_attribution_all_causes_and_cross_model_prev_turn(tmp_path: Path) -> None:
    from atc.analytics import classify_rework_cause

    # Unit matrix for all 7 causes & branches
    t = {"kind": "fix", "round": 2}
    assert (
        classify_rework_cause(
            t, {"status": "error", "error_message": "merge conflict in a.py"}, {}
        )
        == "merge_conflict"
    )
    assert (
        classify_rework_cause(
            t, {"status": "error", "error_message": "CI checks failed on main"}, {}
        )
        == "ci_failure"
    )
    assert (
        classify_rework_cause(
            t, {"status": "error", "error_message": "pytest failed"}, {}
        )
        == "checks_and_tests"
    )
    assert (
        classify_rework_cause(
            t, {"status": "error", "error_message": "agent crashed"}, {}
        )
        == "turn_error"
    )
    assert (
        classify_rework_cause(
            t,
            {"kind": "review", "verdict": "REQUEST_CHANGES", "summary": "Resolve conflicts"},
            {},
        )
        == "merge_conflict"
    )
    assert (
        classify_rework_cause(
            t,
            {"kind": "review", "verdict": "REQUEST_CHANGES", "summary": "Remote CI failure"},
            {},
        )
        == "ci_failure"
    )
    assert (
        classify_rework_cause(
            t,
            {"kind": "review", "verdict": "REQUEST_CHANGES", "summary": "Add unit test"},
            {},
        )
        == "review_changes"
    )
    assert classify_rework_cause(t, None, {"error_message": "merge_head exists"}) == (
        "merge_conflict"
    )
    assert classify_rework_cause(t, None, {"error_message": "github actions red"}) == "ci_failure"
    assert classify_rework_cause(t, None, {"error_message": "ruff lint error"}) == (
        "checks_and_tests"
    )
    assert classify_rework_cause(t, None, {"human_guidance": "Please use helper"}) == (
        "human_guidance"
    )
    assert classify_rework_cause(t, None, {"last_verdict": "REQUEST_CHANGES"}) == "review_changes"
    assert classify_rework_cause(t, None, {}) == "other"

    # Integration: prev_turn lives on a different model, verify filtering preserves attribution
    db = Database(tmp_path / "rw.db")
    repo = db.add_repo("alpha", str(tmp_path / "alpha"))
    for idx in range(1, 5):
        task = db.create_task(repo["id"], idx, issue_title=f"Issue {idx}", status="approved")
        rev = db.create_turn(task["id"], kind="review", round_num=1, model="reviewer-model")
        db.finish_turn(
            rev,
            status="success",
            verdict="REQUEST_CHANGES",
            summary="Missing edge-case test",
            total_tokens=200,
            duration_seconds=5.0,
        )
        fix = db.create_turn(task["id"], kind="fix", round_num=2, model="worker-model")
        db.finish_turn(fix, status="success", total_tokens=400, duration_seconds=10.0)

    filtered = db.get_analytics(model="worker-model", days=None)
    rw = filtered["rework_attribution"]
    assert rw["total_rework_turns"] == 4
    assert rw["total_rework_tasks"] == 4
    assert rw["causes"][0]["cause"] == "review_changes"
    assert rw["causes"][0]["total_tokens"] == 1600
    assert len(rw["causes"][0]["sample_tasks"]) == 3
    assert len(rw["recent_rework_tasks"]) == 4


def test_period_comparison_and_compare_api_endpoints(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta

    repo_a_dir = tmp_path / "alpha"
    repo_b_dir = tmp_path / "beta"
    repo_a_dir.mkdir()
    repo_b_dir.mkdir()
    db = Database(tmp_path / "cmp.db")
    ra = db.add_repo("alpha", str(repo_a_dir))
    rb = db.add_repo("beta", str(repo_b_dir))

    now = datetime.now(UTC)
    recent_ts = (now - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    prior_ts = (now - timedelta(days=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    older_ts = (now - timedelta(days=45)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _seed_turn(
        repo_id: int,
        issue_num: int,
        model: str,
        started_at: str,
        tokens: int,
        dur: float,
        kind: str = "implement",
    ) -> None:
        task = db.create_task(repo_id, issue_num, issue_title=f"T{issue_num}", status="approved")
        tid = db.create_turn(task["id"], kind=kind, round_num=1, model=model)
        db.finish_turn(
            tid,
            status="success",
            input_tokens=tokens // 2,
            output_tokens=tokens // 4,
            cache_read_tokens=tokens // 4,
            total_tokens=tokens,
            duration_seconds=dur,
        )
        with db.connect() as conn:
            conn.execute("UPDATE turns SET started_at = ? WHERE id = ?", (started_at, tid))

    _seed_turn(ra["id"], 1, "model-a", recent_ts, 1000, 10.0)
    _seed_turn(ra["id"], 2, "model-a", prior_ts, 2000, 20.0)
    _seed_turn(rb["id"], 3, "model-b", recent_ts, 1500, 15.0)
    _seed_turn(rb["id"], 4, "model-b", older_ts, 3000, 30.0)

    # 7d period comparison sees both current (2d ago) and prior (10d ago)
    a7 = db.get_analytics(days=7)
    pc = a7["period_comparison"]
    assert pc["available"] is True
    assert pc["has_previous_data"] is True
    assert pc["current"]["total_tokens"] == 2500
    assert pc["previous"]["total_tokens"] == 2000
    assert pc["deltas"]["total_tokens"]["direction"] == "up"
    report = db.build_optimization_report(days=7)
    assert report is not None
    assert "## Period-over-Period Trend (7d vs prior)" in report

    # Filtered repo with no prior data in 7d window -> has_previous_data is False
    a7_b = db.get_analytics(repo_id=rb["id"], days=7)
    assert a7_b["period_comparison"]["has_previous_data"] is False

    # Repo and model efficiency fields are populated
    assert a7["by_repo"][0]["cache_hit_pct"] > 0
    assert a7["by_model"][0]["first_pass_approval_rate_pct"] == 100.0

    # Test web routes including /analytics deep-link and /api/analytics/compare
    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(StepEmittingAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(StubTaskProvider())
    coord = Coordinator(db, agents=agents, task_providers=providers)
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        r_page = client.get(f"/analytics?repo_id={ra['id']}&model=model-a&days=0")
        assert r_page.status_code == 200
        for marker in (
            'id="composition-card"',
            'id="comparison-card"',
            'id="rework-causes-card"',
            'id="metric-tasks-btn"',
            "escHtml(",
        ):
            assert marker in r_page.text

        # Compare windows (default & explicit & errors)
        r_win = client.get("/api/analytics/compare?dimension=window")
        assert r_win.status_code == 200
        assert r_win.json()["left"]["label"] == "Last 7d"
        assert r_win.json()["right"]["label"] == "Last 30d"

        r_win_exp = client.get("/api/analytics/compare?dimension=window&left=14&right=60&days=0")
        assert r_win_exp.status_code == 200
        assert r_win_exp.json()["left"]["label"] == "Last 14d"

        assert client.get("/api/analytics/compare?dimension=window&left=abc").status_code == 400
        assert client.get("/api/analytics/compare?dimension=window&left=0").status_code == 400
        assert client.get("/api/analytics/compare?dimension=bogus").status_code == 400

        # Compare models (default & explicit)
        r_mod = client.get("/api/analytics/compare?dimension=model&days=0")
        assert r_mod.status_code == 200
        assert r_mod.json()["left"]["id"] == "model-a"
        assert r_mod.json()["right"]["id"] == "model-b"

        # Compare repos (default & explicit & error paths)
        r_rep = client.get("/api/analytics/compare?dimension=repo&days=0")
        assert r_rep.status_code == 200
        assert r_rep.json()["left"]["label"] == "alpha"
        assert r_rep.json()["right"]["label"] == "beta"

        r_rep_exp = client.get(
            f"/api/analytics/compare?dimension=repo&left={rb['id']}&right={ra['id']}&days=0"
        )
        assert r_rep_exp.status_code == 200
        assert r_rep_exp.json()["left"]["label"] == "beta"
        assert r_rep_exp.json()["right"]["label"] == "alpha"

        assert client.get("/api/analytics/compare?dimension=repo&left=xyz").status_code == 400
        assert client.get("/api/analytics/compare?dimension=repo&right=xyz").status_code == 400
        assert client.get("/api/analytics/compare?dimension=repo&left=99999").status_code == 404
        assert client.get("/api/analytics/compare?dimension=repo&right=99999").status_code == 404


def test_rework_attribution_approved_lifecycle_and_propagation(tmp_path: Path) -> None:
    from atc.analytics import classify_rework_cause

    assert (
        classify_rework_cause(
            {"kind": "review", "round": 2},
            {"kind": "fix", "status": "success", "summary": "Ran pytest and fixed bug"},
            {
                "last_verdict": "APPROVE",
                "blocking_issues_json": "[]",
                "last_review_blocking_json": "[]",
            },
            prev_cause="review_changes",
        )
        == "review_changes"
    )

    db = Database(tmp_path / "rw_lifecycle.db")
    repo = db.add_repo("alpha", str(tmp_path / "alpha"))

    # Approved task: implement -> review(REQUEST_CHANGES) -> fix -> review(APPROVE)
    t1 = db.create_task(repo["id"], 1, issue_title="Approved rework", status="approved")
    impl1 = db.create_turn(t1["id"], kind="implement", round_num=1, model="worker-model")
    db.finish_turn(impl1, status="success", total_tokens=1000, duration_seconds=20.0)
    rev1 = db.create_turn(t1["id"], kind="review", round_num=1, model="reviewer-model")
    db.finish_turn(
        rev1,
        status="success",
        verdict="REQUEST_CHANGES",
        summary="Missing validation",
        total_tokens=200,
        duration_seconds=5.0,
    )
    fix1 = db.create_turn(t1["id"], kind="fix", round_num=1, model="worker-model")
    db.finish_turn(
        fix1,
        status="success",
        summary="Added validation and ran pytest",
        total_tokens=400,
        duration_seconds=10.0,
    )
    rev2 = db.create_turn(t1["id"], kind="review", round_num=2, model="reviewer-model")
    db.finish_turn(
        rev2,
        status="success",
        verdict="APPROVE",
        summary="LGTM",
        total_tokens=150,
        duration_seconds=4.0,
    )
    db.update_task(
        t1["id"],
        status="approved",
        round=2,
        last_verdict="APPROVE",
        blocking_issues=[],
        last_review_blocking=[],
    )

    rw = db.get_analytics(days=None)["rework_attribution"]
    assert rw["total_rework_turns"] == 2
    assert rw["total_rework_tasks"] == 1
    assert len(rw["causes"]) == 1
    assert rw["causes"][0]["cause"] == "review_changes"
    assert rw["causes"][0]["turn_count"] == 2
    assert rw["recent_rework_tasks"][0]["cause"] == "review_changes"
    assert rw["recent_rework_tasks"][0]["cause_label"] == "Code Review Findings"

    rw_rev = db.get_analytics(model="reviewer-model", days=None)["rework_attribution"]
    assert rw_rev["total_rework_turns"] == 1
    assert rw_rev["causes"][0]["cause"] == "review_changes"
    assert rw_rev["recent_rework_tasks"][0]["cause"] == "review_changes"

    # Multi-round task: r1 review_changes -> r2 ci_failure -> r3 APPROVE
    t2 = db.create_task(repo["id"], 2, issue_title="Multi-round rework", status="approved")
    impl2 = db.create_turn(t2["id"], kind="implement", round_num=1, model="worker-model")
    db.finish_turn(impl2, status="success", total_tokens=1000, duration_seconds=20.0)
    r2_1 = db.create_turn(t2["id"], kind="review", round_num=1, model="reviewer-model")
    db.finish_turn(
        r2_1,
        status="success",
        verdict="REQUEST_CHANGES",
        summary="Fix edge case",
        total_tokens=200,
        duration_seconds=5.0,
    )
    f2_1 = db.create_turn(t2["id"], kind="fix", round_num=1, model="worker-model")
    db.finish_turn(f2_1, status="success", total_tokens=300, duration_seconds=8.0)
    r2_2 = db.create_turn(t2["id"], kind="review", round_num=2, model="reviewer-model")
    db.finish_turn(
        r2_2,
        status="success",
        verdict="REQUEST_CHANGES",
        summary="Remote CI failure in workflow",
        total_tokens=200,
        duration_seconds=5.0,
    )
    f2_2 = db.create_turn(t2["id"], kind="fix", round_num=2, model="worker-model")
    db.finish_turn(f2_2, status="success", total_tokens=350, duration_seconds=9.0)
    r2_3 = db.create_turn(t2["id"], kind="review", round_num=3, model="reviewer-model")
    db.finish_turn(
        r2_3,
        status="success",
        verdict="APPROVE",
        summary="LGTM",
        total_tokens=150,
        duration_seconds=4.0,
    )
    db.update_task(
        t2["id"],
        status="approved",
        round=3,
        last_verdict="APPROVE",
        blocking_issues=[],
        last_review_blocking=[],
    )

    rw_all = db.get_analytics(days=None)["rework_attribution"]
    causes_by_key = {c["cause"]: c for c in rw_all["causes"]}
    assert "other" not in causes_by_key
    assert causes_by_key["review_changes"]["turn_count"] == 4
    assert causes_by_key["ci_failure"]["turn_count"] == 2
    recent_by_task = {item["task_id"]: item for item in rw_all["recent_rework_tasks"]}
    assert recent_by_task[t2["id"]]["cause"] == "ci_failure"


def test_get_analytics_single_connection_shared_timestamp_and_safe_defaults(
    tmp_path: Path, monkeypatch
) -> None:
    from contextlib import contextmanager
    from datetime import UTC, datetime, timedelta

    import atc.analytics as analytics_mod
    import atc.db as db_mod
    from atc.analytics import enrich_analytics

    fixed_now = datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC)
    boundary_ts = (fixed_now - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")

    db = Database(tmp_path / "single_conn.db")
    repo = db.add_repo("alpha", str(tmp_path / "alpha"))
    task = db.create_task(repo["id"], 1, issue_title="Boundary task", status="approved")
    tid = db.create_turn(task["id"], kind="implement", round_num=1, model="model-a")
    db.finish_turn(
        tid,
        status="success",
        input_tokens=600,
        output_tokens=200,
        cache_read_tokens=400,
        total_tokens=800,
        duration_seconds=10.0,
    )
    with db.connect() as conn:
        conn.execute("UPDATE turns SET started_at = ? WHERE id = ?", (boundary_ts, tid))

    class _DbClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now

    class _DriftedAnalyticsClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now + timedelta(seconds=10)

    connect_calls = 0
    real_connect = db.connect

    @contextmanager
    def _counting_connect():
        nonlocal connect_calls
        connect_calls += 1
        with real_connect() as conn:
            yield conn

    monkeypatch.setattr(db_mod, "datetime", _DbClock)
    monkeypatch.setattr(analytics_mod, "datetime", _DriftedAnalyticsClock)
    monkeypatch.setattr(db, "connect", _counting_connect)

    data = db.get_analytics(days=7)
    assert connect_calls == 1
    assert data["summary"]["total_turns"] == 1
    assert data["by_repo"][0]["cache_hit_pct"] == 40.0
    assert data["by_model"][0]["first_pass_approval_rate_pct"] == 100.0
    assert data["period_comparison"]["current"]["total_turns"] == 1

    # Direct enrich_analytics fallback path (where_sql/params omitted) and stale entries
    stale_base = {
        "summary": {
            "total_tasks": 1,
            "total_turns": 1,
            "total_tokens": 800,
            "total_duration_seconds": 10.0,
        },
        "by_repo": [{"repo_id": 99999, "repo_name": "deleted"}],
        "by_model": [{"model": "deleted-model", "agent_provider": "agy"}],
    }
    with real_connect() as conn:
        enriched = enrich_analytics(conn, stale_base, days=30)
    assert enriched["by_repo"][0]["cache_hit_pct"] == 0.0
    assert enriched["by_repo"][0]["rework_pct"] == 0.0
    assert enriched["by_repo"][0]["first_pass_approval_rate_pct"] == 0.0
    assert enriched["by_model"][0]["rework_pct"] == 0.0
    assert enriched["by_model"][0]["first_pass_approval_rate_pct"] == 0.0


def test_analytics_edge_cases_and_direct_module_api(tmp_path: Path) -> None:
    """Cover waterfall clamping, timestamp parsing, input-spike reports, and direct exports."""
    from datetime import UTC, datetime

    from atc.analytics import (
        aggregate_duplicate_tool_rows,
        build_io_breakdown,
        build_optimization_report,
        build_task_waterfall,
        build_turn_step_waterfall,
        export_audit_rows,
        get_analytics,
        get_kpi_stats,
        get_task_audit,
        parse_iso_ts,
    )

    # parse_iso_ts edge cases
    assert parse_iso_ts(None) is None
    assert parse_iso_ts("") is None
    assert parse_iso_ts("   ") is None
    assert parse_iso_ts("not-a-timestamp") is None
    naive_dt = parse_iso_ts("2026-01-01T12:00:00")
    assert naive_dt == datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    assert parse_iso_ts("2026-01-01T12:00:00Z") == naive_dt

    # build_turn_step_waterfall: missing timestamps + floating-point width clamp
    wf_steps, wf_meta = build_turn_step_waterfall(
        {"duration_seconds": 1.6},
        [
            {
                "step_index": 0,
                "step_type": "tool",
                "tool_name": "read_file",
                "duration_seconds": 0.67,
            },
            {
                "step_index": 1,
                "step_type": "tool",
                "tool_name": "run_command",
                "duration_seconds": 0.93,
            },
        ],
    )
    assert wf_meta["waterfall_timing_mode"] == "estimated"
    assert wf_steps[1]["pct_start"] == 41.88
    assert wf_steps[1]["pct_start"] + wf_steps[1]["pct_width"] <= 100.0
    assert wf_steps[1]["pct_width"] == 58.12

    # build_task_waterfall: floating-point width clamp
    task_wf = build_task_waterfall(
        {},
        [
            {"id": 1, "kind": "implement", "round": 1, "duration_seconds": 0.03},
            {"id": 2, "kind": "review", "round": 1, "duration_seconds": 0.29},
        ],
    )
    assert task_wf["turns"][1]["pct_start"] + task_wf["turns"][1]["pct_width"] <= 100.0
    assert task_wf["turns"][1]["pct_width"] == 90.62

    # format_task_optimization_report with input_spikes + direct module API parity
    db = Database(tmp_path / "direct_analytics.db")
    repo = db.add_repo("alpha", str(tmp_path / "alpha"))
    task = db.create_task(repo["id"], 7, issue_title="Input spike task", status="approved")
    tid = db.create_turn(task["id"], kind="implement", round_num=1, model="model-a")
    db.record_turn_step(
        tid,
        task["id"],
        step_index=0,
        step_type="agent_response",
        input_tokens=500,
        cache_read_tokens=100,
        total_tokens=600,
        duration_seconds=1.0,
    )
    db.record_turn_step(
        tid,
        task["id"],
        step_index=1,
        step_type="tool",
        tool_name="run_command",
        label="pytest -q",
        duration_seconds=2.0,
    )
    db.record_turn_step(
        tid,
        task["id"],
        step_index=2,
        step_type="agent_response",
        input_tokens=15000,
        cache_read_tokens=2000,
        total_tokens=17000,
        duration_seconds=3.0,
    )
    db.finish_turn(
        tid,
        status="success",
        input_tokens=15500,
        output_tokens=200,
        cache_read_tokens=2100,
        total_tokens=17600,
        duration_seconds=6.0,
    )

    task_report = db.build_optimization_report(task_id=task["id"])
    assert task_report is not None
    assert "## Large Input Spikes" in task_report
    assert "15,000 uncached input tok" in task_report

    # Standalone module-level calls (including now=None default in get_analytics)
    direct_audit = get_task_audit(db, task["id"])
    assert direct_audit is not None
    assert direct_audit["task"]["id"] == task["id"]

    direct_analytics = get_analytics(db, days=None)
    assert direct_analytics["summary"]["total_tasks"] == 1

    direct_turns_export = export_audit_rows(db, scope="turns")
    assert len(direct_turns_export) == 1

    direct_report = build_optimization_report(db, days=None)
    assert direct_report is not None
    assert "ATC Token I/O & Bottleneck Optimization Brief" in direct_report

    direct_kpis = get_kpi_stats(db)
    assert direct_kpis["total_tasks"] == 1
    assert direct_kpis["approved_count"] == 1

    io = build_io_breakdown(100, 300, 50, 50, 500)
    assert io["cache_hit_pct"] == 75.0
    assert io["thinking_share_of_output_pct"] == 50.0

    dup_count, dup_wasted, top_dups = aggregate_duplicate_tool_rows(
        [
            {"turn_id": tid, "tool_name": "read_file", "label": "a.py", "duration_seconds": 1.0},
            {"turn_id": tid, "tool_name": "read_file", "label": "a.py", "duration_seconds": 2.5},
        ]
    )
    assert dup_count == 1
    assert dup_wasted == 2.5
    assert top_dups[0]["tool_name"] == "read_file"

