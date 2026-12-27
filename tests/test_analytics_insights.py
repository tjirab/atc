"""Tests for deterministic analytics insights, orthogonal accounting, and 4-tab workbench."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from atc.agents.registry import AgentRegistry
from atc.analytics import format_analytics_sections
from atc.analytics_insights import (
    _fmt_dur_brief,
    _rule_cache_hit_degradation,
    _rule_dominant_rework_cause,
    _rule_duplicate_tool_churn,
    _rule_failed_step_drag,
    _rule_model_or_pair_underperformance,
    _rule_repo_hotspot,
    build_bottleneck_insights,
    classify_step_type,
    is_failed_step_state,
)
from atc.coordinator import Coordinator
from atc.db import Database
from atc.providers.registry import TaskProviderRegistry
from atc.web import create_app


def _seed_task_with_turns(
    db: Database,
    repo_id: int,
    issue_num: int,
    *,
    status: str = "approved",
    round_num: int = 1,
    human_guidance: str = "",
    error_message: str = "",
    user_message: str = "",
    worker_provider: str = "agy",
    worker_model: str = "worker-a",
    reviewer_provider: str = "agy",
    reviewer_model: str = "reviewer-a",
    impl_tokens: int = 1000,
    impl_dur: float = 10.0,
    add_review: bool = True,
    review_tokens: int = 500,
    review_dur: float = 5.0,
    add_fix: bool = False,
    fix_tokens: int = 600,
    fix_dur: float = 8.0,
    fix_summary: str = "",
    review_verdict: str = "APPROVE",
    review_summary: str = "Looks good",
    impl_steps: list[dict[str, Any]] | None = None,
) -> int:
    task = db.create_task(
        repo_id,
        issue_num,
        issue_title=f"Issue #{issue_num}",
        status=status,
    )
    db.update_task(
        task["id"],
        round=round_num,
        human_guidance=human_guidance,
        error_message=error_message,
    )
    if user_message:
        db.add_task_message(task["id"], role="user", content=user_message)

    t_impl = db.create_turn(
        task["id"],
        kind="implement",
        round_num=1,
        agent_provider=worker_provider,
        model=worker_model,
    )
    for idx, step in enumerate(impl_steps or [], start=1):
        db.record_turn_step(
            t_impl,
            task["id"],
            step_index=idx,
            step_type=step.get("step_type", "tool"),
            tool_name=step.get("tool_name", ""),
            label=step.get("label", f"step-{idx}"),
            state=step.get("state", "DONE"),
            duration_seconds=step.get("duration_seconds", 1.0),
            total_tokens=step.get("total_tokens", 0),
        )
    db.finish_turn(
        t_impl,
        status="success",
        input_tokens=impl_tokens // 2,
        output_tokens=impl_tokens // 4,
        cache_read_tokens=impl_tokens // 4,
        total_tokens=impl_tokens,
        duration_seconds=impl_dur,
    )

    if add_review:
        t_rev = db.create_turn(
            task["id"],
            kind="review",
            round_num=1,
            agent_provider=reviewer_provider,
            model=reviewer_model,
        )
        db.finish_turn(
            t_rev,
            status="success",
            verdict=review_verdict,
            summary=review_summary,
            input_tokens=review_tokens // 2,
            output_tokens=review_tokens // 4,
            cache_read_tokens=review_tokens // 4,
            total_tokens=review_tokens,
            duration_seconds=review_dur,
        )

    if add_fix:
        t_fix = db.create_turn(
            task["id"],
            kind="fix",
            round_num=2,
            agent_provider=worker_provider,
            model=worker_model,
        )
        db.finish_turn(
            t_fix,
            status="success",
            summary=fix_summary,
            input_tokens=fix_tokens // 2,
            output_tokens=fix_tokens // 4,
            cache_read_tokens=fix_tokens // 4,
            total_tokens=fix_tokens,
            duration_seconds=fix_dur,
        )
    return int(task["id"])


def test_orthogonal_step_classification_and_failed_llm_accounting(tmp_path: Path) -> None:
    """Failed agent_response steps stay LLM time and are tracked orthogonally as failed."""
    assert classify_step_type("agent_response", "") == "llm"
    assert classify_step_type("tool", "run_command") == "command"
    assert classify_step_type("tool", "read_file") == "read"
    assert classify_step_type("tool", "edit_file") == "edit"
    assert classify_step_type("tool", "manage_task") == "other"

    assert is_failed_step_state("ERROR") is True
    assert is_failed_step_state("failed") is True
    assert is_failed_step_state("CANCELLED") is True
    assert is_failed_step_state("DONE") is False

    assert _fmt_dur_brief(45.2) == "45s"
    assert _fmt_dur_brief(125.0) == "2m 5s"

    db = Database(tmp_path / "ortho.db")
    repo = db.add_repo("alpha", str(tmp_path / "alpha"))
    _seed_task_with_turns(
        db,
        repo["id"],
        1,
        impl_dur=120.0,
        impl_steps=[
            {
                "step_type": "agent_response",
                "label": "llm-ok",
                "state": "DONE",
                "duration_seconds": 20.0,
                "total_tokens": 500,
            },
            {
                "step_type": "agent_response",
                "label": "llm-timeout",
                "state": "ERROR",
                "duration_seconds": 90.0,
                "total_tokens": 100,
            },
            {
                "step_type": "tool",
                "tool_name": "run_command",
                "label": "pytest",
                "state": "DONE",
                "duration_seconds": 10.0,
            },
        ],
    )

    data = db.get_analytics(days=None)
    comp = data["composition"]
    tc = comp["turn_composition"]
    fs = comp["failed_summary"]

    # Orthogonal accounting: 20s + 90s = 110s LLM, 10s tool (NOT 20s LLM / 100s tool!)
    assert tc["llm_duration_seconds"] == 110.0
    assert tc["tool_duration_seconds"] == 10.0
    assert tc["failed_step_count"] == 1
    assert tc["failed_duration_seconds"] == 90.0
    assert tc["failed_duration_pct"] == 75.0

    # by_step_type has no "error" bucket; llm bucket carries failed_count=1
    types = {row["category"]: row for row in comp["by_step_type"]}
    assert "error" not in types
    assert types["llm"]["failed_count"] == 1
    assert types["llm"]["failed_duration_seconds"] == 90.0
    assert types["command"]["failed_count"] == 0

    assert fs["failed_step_count"] == 1
    assert fs["top_step_key"] == "agent_response"
    assert fs["top_repo_name"] == "alpha"
    assert fs["top_model"] == "worker-a"
    assert fs["by_type"][0]["type"] == "llm"

    # Phase matrix carries failed_step_count orthogonally
    impl_phase = next(p for p in comp["phase_tool_matrix"] if p["kind"] == "implement")
    assert impl_phase["failed_step_count"] == 1
    assert impl_phase["failed_duration_seconds"] == 90.0
    assert all(c["category"] != "error" for c in impl_phase["categories"])

    # Optimization report includes deterministic bottlenecks and failed steps line
    md = "\n".join(format_analytics_sections(data))
    assert "## Top Bottlenecks (Deterministic)" in md
    assert "Failed Steps (orthogonal)" in md


def test_autonomy_outcomes_pairings_and_outliers(tmp_path: Path) -> None:
    """Verify touchless rate, outcomes over time, pairings, repo/model autonomy, and outliers."""
    db = Database(tmp_path / "auto.db")
    empty = db.get_analytics(days=None)
    assert empty["autonomy"]["total_tasks"] == 0
    assert empty["autonomy"]["avg_shipped_tokens"] == 0
    assert empty["autonomy"]["avg_shipped_duration_seconds"] == 0.0
    assert empty["pairings"] == []
    assert empty["escalated_tasks"] == []
    assert empty["failed_steps"] == []
    assert empty["insights"] == []

    ra = db.add_repo("alpha", str(tmp_path / "alpha"))
    rb = db.add_repo("beta", str(tmp_path / "beta"))

    # Task 1: touchless approved (round 1, no guidance, no chat, no rework)
    _seed_task_with_turns(
        db, ra["id"], 1, status="approved", round_num=1,
        worker_model="w1", reviewer_model="r1",
    )
    # Task 2: shipped round 1, NOT touchless (has user message)
    _seed_task_with_turns(
        db, ra["id"], 2, status="done", round_num=1, user_message="Use helper",
        worker_model="w1", reviewer_model="r1",
    )
    # Task 3: reworked shipped (round 2, fix turn + failed step inside implement)
    _seed_task_with_turns(
        db, ra["id"], 3, status="approved", round_num=2,
        worker_model="w1", reviewer_model="r1",
        review_verdict="REQUEST_CHANGES", review_summary="Add test coverage",
        add_fix=True, fix_tokens=800, fix_dur=12.0,
        impl_steps=[
            {
                "tool_name": "run_command",
                "label": "pytest",
                "state": "ERROR",
                "duration_seconds": 4.0,
            }
        ],
    )
    # Task 4: escalated / needs_human on beta with different pairing (no review)
    _seed_task_with_turns(
        db, rb["id"], 4, status="needs_human", round_num=1,
        error_message="Turn timed out",
        worker_provider="claude", worker_model="sonnet",
        add_review=False,
    )
    # Task 5: cancelled / other outcome on beta with zero shipped tasks on claude
    _seed_task_with_turns(
        db, rb["id"], 5, status="cancelled", round_num=1,
        worker_provider="claude", worker_model="sonnet",
        add_review=False,
    )
    # Task 6: failed task with both implement & review turns to cover escalated pairing count
    _seed_task_with_turns(
        db, rb["id"], 6, status="failed", round_num=1,
        worker_provider="agy", worker_model="w2",
        reviewer_provider="agy", reviewer_model="r2",
    )

    data = db.get_analytics(days=None)
    auto = data["autonomy"]
    assert auto["total_tasks"] == 6
    assert auto["shipped_count"] == 3
    assert auto["escalated_count"] == 2
    assert auto["finished_tasks"] == 5
    assert auto["touchless_count"] == 1
    assert auto["first_pass_shipped_count"] == 2
    assert auto["touchless_rate_pct"] == 20.0
    assert auto["first_pass_rate_pct"] == 66.7
    assert auto["escalation_rate_pct"] == 40.0
    assert auto["first_pass_failed_duration_seconds"] == 4.0
    assert auto["rework_and_failure_drag_seconds"] == 16.0

    # Daily outcomes stacked onto over_time
    ot = data["over_time"]
    assert len(ot) >= 1
    assert sum(p["first_pass_tasks"] for p in ot) == 2
    assert sum(p["reworked_tasks"] for p in ot) == 1
    assert sum(p["escalated_tasks"] for p in ot) == 2
    assert sum(p["other_tasks"] for p in ot) == 1

    # Repo primary rework cause comes from full rework aggregation
    by_repo = {r["repo_name"]: r for r in data["by_repo"]}
    assert by_repo["alpha"]["primary_rework_cause"] == "review_changes"
    assert by_repo["alpha"]["touchless_count"] == 1
    assert by_repo["beta"]["escalated_count"] == 2
    assert by_repo["beta"]["primary_rework_cause"] == ""

    # Model autonomy handles 0 shipped tasks cleanly
    by_model = {m["model"]: m for m in data["by_model"]}
    assert by_model["sonnet"]["shipped_count"] == 0
    assert by_model["sonnet"]["tokens_per_shipped_task"] == 0
    assert by_model["w1"]["failed_step_count"] == 1

    # Pairings only include tasks with both implement and review turns, sorted by task_count desc
    assert len(data["pairings"]) == 2
    pair = data["pairings"][0]
    assert pair["worker_model"] == "w1"
    assert pair["reviewer_model"] == "r1"
    assert pair["task_count"] == 3
    assert pair["shipped_count"] == 3
    assert pair["first_pass_count"] == 2
    assert data["pairings"][1]["escalated_count"] == 1

    # Outliers include escalated/failed tasks and failed step
    assert len(data["escalated_tasks"]) == 2
    assert any(t["error_message"] == "Turn timed out" for t in data["escalated_tasks"])
    assert len(data["failed_steps"]) == 1
    assert data["failed_steps"][0]["state"] == "ERROR"


def test_bottleneck_rules_engine_all_triggers_and_non_triggers() -> None:
    """Exercise trigger (high/medium) and non-trigger paths for all 6 deterministic rules."""
    clean: dict[str, Any] = {
        "summary": {"total_turns": 10, "cache_hit_pct": 85.0, "avg_task_tokens": 1000},
        "composition": {
            "failed_summary": {"failed_step_count": 1, "failed_duration_pct": 2.0}
        },
        "rework_attribution": {"total_rework_turns": 0, "causes": []},
        "token_io": {
            "rework_pct": 5.0,
            "duplicate_tool_call_count": 1,
            "duplicate_tool_wasted_seconds": 5.0,
        },
        "by_repo": [
            {
                "repo_id": 1,
                "repo_name": "ok",
                "task_count": 5,
                "rework_pct": 5.0,
                "escalation_rate_pct": 0.0,
            }
        ],
        "pairings": [
            {
                "worker_model": "a", "reviewer_model": "b", "task_count": 5,
                "shipped_count": 5, "first_pass_rate_pct": 90.0, "avg_task_tokens": 900,
                "avg_rounds": 1.1, "rework_pct": 5.0,
            }
        ],
        "by_model": [],
    }
    assert build_bottleneck_insights(clean) == []
    assert _rule_failed_step_drag(clean) is None
    assert _rule_dominant_rework_cause(clean) is None
    assert _rule_repo_hotspot(clean) is None
    assert _rule_model_or_pair_underperformance(clean) is None
    assert _rule_cache_hit_degradation(clean) is None
    assert _rule_duplicate_tool_churn(clean) is None

    # All 6 rules triggered simultaneously -> capped at top 5
    noisy: dict[str, Any] = {
        "summary": {"total_turns": 12, "cache_hit_pct": 40.0, "avg_task_tokens": 1000},
        "composition": {
            "failed_summary": {
                "failed_step_count": 12,
                "failed_duration_pct": 45.0,
                "failed_duration_seconds": 300.0,
                "top_step_key": "agent_response",
                "top_repo_name": "alpha",
                "top_model": "m1",
            }
        },
        "rework_attribution": {
            "total_rework_turns": 5,
            "causes": [
                {
                    "cause": "checks_and_tests",
                    "label": "Local Checks & Tests",
                    "turn_count": 5,
                    "task_count": 3,
                    "total_tokens": 4000,
                    "pct_rework_tokens": 80.0,
                }
            ],
        },
        "token_io": {
            "rework_pct": 35.0,
            "duplicate_tool_call_count": 22,
            "duplicate_tool_wasted_seconds": 210.0,
        },
        "by_repo": [
            {
                "repo_id": 1,
                "repo_name": "hot-repo",
                "task_count": 4,
                "finished_tasks": 4,
                "rework_pct": 42.0,
                "escalation_rate_pct": 10.0,
                "primary_rework_cause_label": "Local Checks & Tests",
            }
        ],
        "pairings": [
            {
                "worker_model": "m1", "reviewer_model": "m2", "task_count": 4,
                "shipped_count": 4, "first_pass_rate_pct": 25.0, "avg_task_tokens": 2000,
                "avg_rounds": 2.5, "rework_pct": 45.0,
            }
        ],
        "by_model": [],
    }
    top = build_bottleneck_insights(noisy)
    assert len(top) == 5
    assert all(item["severity"] == "high" for item in top)
    assert top[0]["impact_score"] >= top[-1]["impact_score"]

    # Model fallback branch when pairings lack >= 3 tasks (both non-trigger and trigger)
    model_only = {
        "summary": {"total_turns": 10, "cache_hit_pct": 55.0, "avg_task_tokens": 1000},
        "pairings": [],
        "by_model": [
            {
                "model": "slow-m", "task_count": 4, "shipped_count": 4,
                "first_pass_approval_rate_pct": 50.0, "rework_pct": 30.0,
                "tokens_per_shipped_task": 1800,
            }
        ],
    }
    m_insight = _rule_model_or_pair_underperformance(model_only)
    assert m_insight is not None
    assert m_insight["severity"] == "medium"
    assert m_insight["action"] == {"tab": "models"}

    c_insight = _rule_cache_hit_degradation(model_only)
    assert c_insight is not None
    assert c_insight["severity"] == "medium"

    assert (
        _rule_model_or_pair_underperformance({"summary": {}, "pairings": [], "by_model": []})
        is None
    )


def test_analytics_4tab_page_and_xss_escaping(tmp_path: Path) -> None:
    """Verify 4-tab markers, API payload keys, and XSS escaping on /analytics."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    db = Database(tmp_path / "web.db")
    evil_repo = db.add_repo('<script>alert("x")</script>', str(repo_dir))
    _seed_task_with_turns(db, evil_repo["id"], 1, worker_model='<img src=x onerror=alert(1)>')

    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    coord = Coordinator(db, agents=agents, task_providers=providers)
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        r_page = client.get("/analytics?tab=models&days=0")
        assert r_page.status_code == 200
        for marker in (
            'id="tab-overview"',
            'id="tab-repos"',
            'id="tab-models"',
            'id="tab-audit"',
            'id="insights-card"',
            'id="pairings-card"',
            'id="outlier-tasks-card"',
            'id="composition-card"',
            'id="comparison-card"',
            'id="rework-causes-card"',
            'id="metric-outcomes-btn"',
            'id="metric-tasks-btn"',
            'id="export-menu"',
            "escHtml(",
        ):
            assert marker in r_page.text
        assert '<script>alert("x")</script>' not in r_page.text

        r_api = client.get("/api/analytics?days=0")
        assert r_api.status_code == 200
        payload = r_api.json()
        for key in ("autonomy", "pairings", "escalated_tasks", "failed_steps", "insights"):
            assert key in payload
        assert "by_step_type" in payload["composition"]
        assert "failed_summary" in payload["composition"]
