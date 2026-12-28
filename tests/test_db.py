"""Tests for SQLite Database persistence, legacy migration, and KPI aggregations."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from atc.config import (
    ASSETS_DIR,
    PACKAGE_DIR,
    REVIEW_SCHEMA_PATH,
    WORKER_SCHEMA_PATH,
    resolve_db_path,
)
from atc.db import Database


def test_bundled_assets_and_portable_db_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert WORKER_SCHEMA_PATH.is_file()
    assert REVIEW_SCHEMA_PATH.is_file()
    assert (ASSETS_DIR / "atc.svg").is_file()
    assert PACKAGE_DIR in WORKER_SCHEMA_PATH.parents
    assert PACKAGE_DIR in ASSETS_DIR.parents

    monkeypatch.delenv("ATC_DB", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    assert resolve_db_path() == (tmp_path / "xdg" / "atc" / "atc.db")

    monkeypatch.setenv("ATC_DB", str(tmp_path / "custom.db"))
    assert resolve_db_path() == (tmp_path / "custom.db").resolve()


def test_schema_and_settings_roundtrip(tmp_path: Path) -> None:
    db = Database(tmp_path / "atc.db")
    settings = db.get_settings()
    assert settings["runner_enabled"] == "false"
    assert settings["default_agent"] == "agy"
    assert settings["default_task_provider"] == "github"
    assert settings["quota_group"] == "Gemini Models"
    assert settings["ci_checks_enabled"] == "true"
    assert settings["ci_timeout_sec"] == "600"
    assert settings["ci_poll_interval_sec"] == "15"
    assert settings["fix_resume_max_age_sec"] == "300"
    assert settings["sandbox_mode"] == "off"
    assert settings["sandbox_network"] == "agents-only"
    assert settings["sandbox_image"] == "python:3.12-slim"
    assert settings["sandbox_env_allowlist"] == ""

    db.set_setting("runner_enabled", "true")
    updated = db.update_settings(
        {"min_5h_pct": "25", "ci_checks_enabled": "false", "unknown_key": "ignored"}
    )
    assert updated["runner_enabled"] == "true"
    assert updated["min_5h_pct"] == "25"
    assert updated["ci_checks_enabled"] == "false"
    assert "unknown_key" not in updated


def test_repo_crud_with_providers(tmp_path: Path) -> None:
    db = Database(tmp_path / "atc.db")
    repo = db.add_repo(
        "alpha",
        str(tmp_path / "alpha"),
        task_provider="github",
        task_providers=["github", "local", "github"],
        agent_provider="agy",
        review_agent_provider="claude",
        worker_model="claude-opus-5-5-high",
        review_model="gemini-4-neon-high",
        quota_group="Claude and GPT models",
        max_rounds=4,
        max_open_prs=3,
    )
    assert repo["task_provider"] == "github"
    assert repo["task_providers"] == ["github", "local"]
    assert repo["agent_provider"] == "agy"
    assert repo["review_agent_provider"] == "claude"
    assert repo["worker_model"] == "claude-opus-5-5-high"
    assert repo["review_model"] == "gemini-4-neon-high"
    assert repo["quota_group"] == "Claude and GPT models"

    db.update_repo_poll_stats(repo["id"], open_prs_count=2, queued_issues_count=5)
    fetched = db.get_repo(repo["id"])
    assert fetched is not None
    assert fetched["open_prs_count"] == 2
    assert fetched["queued_issues_count"] == 5

    db.update_repo(
        repo["id"],
        enabled=False,
        task_providers=["local"],
        review_agent_provider="",
        worker_model="gemini-4-neon-medium",
    )
    fetched2 = db.get_repo(repo["id"])
    assert fetched2 is not None
    assert fetched2["enabled"] == 0
    assert fetched2["task_providers"] == ["local"]
    assert fetched2["task_provider"] == "local"
    assert fetched2["review_agent_provider"] == ""
    assert fetched2["worker_model"] == "gemini-4-neon-medium"

    t = db.create_task(repo["id"], 9, source_provider="local", issue_title="Local item")
    assert t["source_provider"] == "local"

    assert db.delete_repo(repo["id"]) is True
    assert db.list_repos() == []


def test_legacy_db_migration(tmp_path: Path) -> None:
    """Pointing atc Database at a legacy SQLite DB upgrades columns without data loss."""
    legacy_path = tmp_path / "runner.db"
    conn = sqlite3.connect(str(legacy_path))
    conn.executescript(
        """
        CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE repos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            path TEXT NOT NULL UNIQUE,
            enabled INTEGER NOT NULL DEFAULT 1,
            queue_label TEXT NOT NULL DEFAULT 'auto-ready',
            in_progress_label TEXT NOT NULL DEFAULT 'auto-in-progress',
            pr_open_label TEXT NOT NULL DEFAULT 'auto-pr-open',
            needs_human_label TEXT NOT NULL DEFAULT 'auto-needs-human',
            max_rounds INTEGER NOT NULL DEFAULT 3,
            max_open_prs INTEGER NOT NULL DEFAULT 5,
            last_polled_at TEXT,
            open_prs_count INTEGER NOT NULL DEFAULT 0,
            queued_issues_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE TABLE tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            repo_id INTEGER NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
            issue_number INTEGER NOT NULL,
            issue_title TEXT NOT NULL DEFAULT '',
            issue_url TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            phase TEXT NOT NULL,
            round INTEGER NOT NULL DEFAULT 1,
            max_rounds INTEGER NOT NULL DEFAULT 3,
            worker_conv_id TEXT NOT NULL DEFAULT '',
            pr_number INTEGER NOT NULL DEFAULT 0,
            pr_url TEXT NOT NULL DEFAULT '',
            branch TEXT NOT NULL DEFAULT '',
            worktree_dir TEXT NOT NULL DEFAULT '',
            last_verdict TEXT NOT NULL DEFAULT '',
            last_summary TEXT NOT NULL DEFAULT '',
            blocking_issues_json TEXT NOT NULL DEFAULT '[]',
            error_message TEXT NOT NULL DEFAULT '',
            started_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            finished_at TEXT
        );
        CREATE TABLE turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
            kind TEXT NOT NULL,
            round INTEGER NOT NULL DEFAULT 1,
            conversation_id TEXT NOT NULL DEFAULT '',
            model TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            verdict TEXT NOT NULL DEFAULT '',
            summary TEXT NOT NULL DEFAULT '',
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            thinking_tokens INTEGER NOT NULL DEFAULT 0,
            cache_read_tokens INTEGER NOT NULL DEFAULT 0,
            total_tokens INTEGER NOT NULL DEFAULT 0,
            num_turns INTEGER NOT NULL DEFAULT 0,
            duration_seconds REAL NOT NULL DEFAULT 0.0,
            error_message TEXT NOT NULL DEFAULT '',
            started_at TEXT NOT NULL,
            finished_at TEXT
        );
        INSERT INTO repos (name, path, created_at)
            VALUES ('alpha', '/repos/alpha', '2026-12-17T00:00:00Z');
        INSERT INTO tasks (repo_id, issue_number, status, phase, started_at, updated_at)
            VALUES (1, 42, 'approved', 'done', '2026-12-17T00:00:00Z', '2026-12-17T00:05:00Z');
        INSERT INTO turns (task_id, kind, round, status, total_tokens, started_at)
            VALUES (1, 'implement', 1, 'success', 5000, '2026-12-17T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()

    db = Database(legacy_path)
    repos = db.list_repos()
    assert len(repos) == 1
    assert repos[0]["task_provider"] == "github"
    assert repos[0]["task_providers"] == ["github"]
    assert repos[0]["agent_provider"] == "agy"
    assert repos[0]["worker_model"] == ""
    assert repos[0]["quota_group"] == ""

    tasks = db.list_tasks()
    assert len(tasks) == 1
    assert tasks[0]["issue_number"] == 42
    assert tasks[0]["source_provider"] == "github"
    assert tasks[0]["total_tokens"] == 5000

    turns = db.list_turns(1)
    assert turns[0]["agent_provider"] == "agy"


def test_turn_steps_start_offset_migration(tmp_path: Path) -> None:
    """Upgrading an existing DB with turn_steps lacking start_offset_seconds preserves rows."""
    db_path = tmp_path / "older_steps.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE repos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            path TEXT NOT NULL UNIQUE,
            enabled INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );
        CREATE TABLE tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            repo_id INTEGER NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
            issue_number INTEGER NOT NULL,
            status TEXT NOT NULL,
            phase TEXT NOT NULL,
            started_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
            kind TEXT NOT NULL,
            round INTEGER NOT NULL DEFAULT 1,
            status TEXT NOT NULL,
            started_at TEXT NOT NULL
        );
        CREATE TABLE turn_steps (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            turn_id INTEGER NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
            task_id INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
            step_index INTEGER NOT NULL,
            step_type TEXT NOT NULL,
            tool_name TEXT NOT NULL DEFAULT '',
            label TEXT NOT NULL DEFAULT '',
            state TEXT NOT NULL DEFAULT 'DONE',
            duration_seconds REAL NOT NULL DEFAULT 0.0,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            thinking_tokens INTEGER NOT NULL DEFAULT 0,
            cache_read_tokens INTEGER NOT NULL DEFAULT 0,
            total_tokens INTEGER NOT NULL DEFAULT 0,
            recorded_at TEXT NOT NULL,
            UNIQUE(turn_id, step_index)
        );
        INSERT INTO repos (name, path, created_at)
            VALUES ('alpha', '/tmp/alpha', '2026-12-17T00:00:00Z');
        INSERT INTO tasks (repo_id, issue_number, status, phase, started_at, updated_at)
            VALUES (1, 1, 'approved', 'done', '2026-12-17T00:00:00Z', '2026-12-17T00:02:00Z');
        INSERT INTO turns (task_id, kind, round, status, started_at)
            VALUES (1, 'implement', 1, 'success', '2026-12-17T00:00:00Z');
        INSERT INTO turn_steps (
            turn_id, task_id, step_index, step_type, tool_name, label,
            duration_seconds, recorded_at
        ) VALUES (1, 1, 1, 'tool', 'run_command', 'pytest', 4.2, '2026-12-17T00:00:10Z');
        """
    )
    conn.commit()
    conn.close()

    db = Database(db_path)
    with db.connect() as c:
        cols = {row["name"] for row in c.execute("PRAGMA table_info(turn_steps)").fetchall()}
        task_cols = {row["name"] for row in c.execute("PRAGMA table_info(tasks)").fetchall()}
    assert "start_offset_seconds" in cols
    assert "human_guidance" in task_cols

    steps = db.list_turn_steps(1)
    assert len(steps) == 1
    assert steps[0]["label"] == "pytest"
    assert steps[0]["start_offset_seconds"] is None


def test_task_messages_crud_and_audit(tmp_path: Path) -> None:
    db = Database(tmp_path / "msgs.db")
    repo = db.add_repo("alpha", str(tmp_path / "alpha"))
    task = db.create_task(repo["id"], 10, issue_title="Chat follow-up", status="approved")
    turn_id = db.create_turn(task["id"], kind="followup", round_num=1)

    m1 = db.add_task_message(task["id"], role="user", content="Why did CI fail?", mode="chat")
    m2 = db.add_task_message(
        task["id"],
        role="assistant",
        content="Python 3.13 changed Path.resolve() on loops.",
        turn_id=turn_id,
        mode="chat",
    )

    assert m1["id"] < m2["id"]
    assert m1["turn_id"] is None
    assert m2["turn_id"] == turn_id
    assert m2["mode"] == "chat"

    msgs = db.list_task_messages(task["id"])
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert [m["content"] for m in msgs] == [
        "Why did CI fail?",
        "Python 3.13 changed Path.resolve() on loops.",
    ]

    audit = db.get_task_audit(task["id"])
    assert audit is not None
    assert len(audit["messages"]) == 2
    assert audit["messages"][1]["content"] == "Python 3.13 changed Path.resolve() on loops."


def test_stage_migration_progress_and_done_kpi(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_stage.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE repos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            path TEXT NOT NULL UNIQUE,
            enabled INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );
        CREATE TABLE tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            repo_id INTEGER NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
            issue_number INTEGER NOT NULL,
            issue_title TEXT NOT NULL DEFAULT '',
            issue_url TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            phase TEXT NOT NULL,
            round INTEGER NOT NULL DEFAULT 1,
            max_rounds INTEGER NOT NULL DEFAULT 3,
            worker_conv_id TEXT NOT NULL DEFAULT '',
            pr_number INTEGER NOT NULL DEFAULT 0,
            pr_url TEXT NOT NULL DEFAULT '',
            branch TEXT NOT NULL DEFAULT '',
            worktree_dir TEXT NOT NULL DEFAULT '',
            last_verdict TEXT NOT NULL DEFAULT '',
            last_summary TEXT NOT NULL DEFAULT '',
            blocking_issues_json TEXT NOT NULL DEFAULT '[]',
            error_message TEXT NOT NULL DEFAULT '',
            started_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            finished_at TEXT
        );
        CREATE TABLE turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
            kind TEXT NOT NULL,
            round INTEGER NOT NULL DEFAULT 1,
            conversation_id TEXT NOT NULL DEFAULT '',
            model TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            verdict TEXT NOT NULL DEFAULT '',
            summary TEXT NOT NULL DEFAULT '',
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            thinking_tokens INTEGER NOT NULL DEFAULT 0,
            cache_read_tokens INTEGER NOT NULL DEFAULT 0,
            total_tokens INTEGER NOT NULL DEFAULT 0,
            num_turns INTEGER NOT NULL DEFAULT 0,
            duration_seconds REAL NOT NULL DEFAULT 0.0,
            error_message TEXT NOT NULL DEFAULT '',
            started_at TEXT NOT NULL,
            finished_at TEXT
        );
        INSERT INTO repos (name, path, created_at)
            VALUES ('alpha', '/tmp/alpha', '2026-12-17T00:00:00Z');
        INSERT INTO tasks (repo_id, issue_number, status, phase, started_at, updated_at)
            VALUES (1, 26, 'needs_human', 'implement',
                    '2026-12-17T00:00:00Z', '2026-12-17T00:02:00Z');
        INSERT INTO turns (task_id, kind, round, status, started_at)
            VALUES (1, 'implement', 1, 'success', '2026-12-17T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()

    db = Database(db_path)
    with db.connect() as c:
        task_cols = {row["name"] for row in c.execute("PRAGMA table_info(tasks)").fetchall()}
    assert "stage" in task_cols
    assert "last_review_summary" in task_cols
    assert "last_review_blocking_json" in task_cols
    assert "last_reviewed_sha" in task_cols

    # Record steps for the legacy task with empty stage so get_task_audit replays them
    db.record_turn_step(
        1, 1, step_index=1, step_type="tool", tool_name="read_file", label="src/x.py"
    )
    db.record_turn_step(
        1, 1, step_index=2, step_type="tool", tool_name="edit_file", label="src/x.py"
    )
    db.record_turn_step(
        1, 1, step_index=3, step_type="tool", tool_name="run_command", label="uv run pytest"
    )

    legacy_task = db.get_task(1)
    assert legacy_task is not None
    assert legacy_task["progress"]["current_stage"] == "triage"

    audit = db.get_task_audit(1)
    assert audit is not None
    assert audit["task"]["progress"]["current_stage"] == "test"

    # KPI done_count tracks manually-done tasks separately from approved_count
    approved = db.create_task(1, 27, status="approved", phase="done")
    assert approved["stage"] == "done"
    assert approved["progress"]["percent"] == 100

    manual_done = db.create_task(1, 28, status="done", phase="done")
    assert manual_done["stage"] == "done"
    assert manual_done["progress"]["detail"] == "Done · Marked manually"

    kpis = db.get_kpi_stats()
    assert kpis["approved_count"] == 1
    assert kpis["done_count"] == 1
    assert kpis["needs_human_count"] == 1

    # last_review_* roundtrip and corrupt JSON fallback
    updated = db.update_task(
        approved["id"],
        last_review_summary="Needs test for edge case",
        last_review_blocking=["Add test for empty input"],
        last_reviewed_sha="abcdef1234567890",
    )
    assert updated is not None
    assert updated["last_review_summary"] == "Needs test for edge case"
    assert updated["last_review_blocking"] == ["Add test for empty input"]
    assert updated["last_reviewed_sha"] == "abcdef1234567890"

    corrupt = db.update_task(approved["id"], last_review_blocking_json="{not-json")
    assert corrupt is not None
    assert corrupt["last_review_blocking"] == []


def test_classify_canceled_step_and_audit_review_session_escalation(tmp_path: Path) -> None:
    assert Database._classify_step_category("tool", "run_command", "CANCELED") == "error"
    assert Database._classify_step_category("tool", "run_command", "CANCELLED") == "error"

    db = Database(tmp_path / "esc.db")
    repo = db.add_repo("alpha", str(tmp_path / "alpha"))
    task = db.create_task(repo["id"], 51, issue_title="Review abort", status="failed")
    db.update_task(
        task["id"],
        phase="review",
        pr_number=57,
        worker_conv_id="worker-conv-1",
        error_message="Review round 1 failed: missing structured output",
    )
    tid = db.create_turn(
        task["id"],
        kind="review",
        round_num=1,
        agent_provider="agy",
        conversation_id="review-conv-99",
    )
    db.finish_turn(tid, status="error", conversation_id="review-conv-99", error_message="aborted")

    audit = db.get_task_audit(task["id"])
    assert audit is not None
    assert audit["escalation"]["actions"][0]["label"] == "Inspect failed review session"
    assert audit["escalation"]["actions"][0]["command"] == "agy --resume review-conv-99"


def test_repo_max_concurrent_tasks_migration_and_find_exclusions(tmp_path: Path) -> None:
    db_path = tmp_path / "conc_legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE repos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            path TEXT NOT NULL UNIQUE,
            enabled INTEGER NOT NULL DEFAULT 1,
            queue_label TEXT NOT NULL DEFAULT 'auto-ready',
            in_progress_label TEXT NOT NULL DEFAULT 'auto-in-progress',
            pr_open_label TEXT NOT NULL DEFAULT 'auto-pr-open',
            needs_human_label TEXT NOT NULL DEFAULT 'auto-needs-human',
            max_rounds INTEGER NOT NULL DEFAULT 3,
            max_open_prs INTEGER NOT NULL DEFAULT 5,
            last_polled_at TEXT,
            open_prs_count INTEGER NOT NULL DEFAULT 0,
            queued_issues_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        INSERT INTO repos (name, path, created_at)
            VALUES ('legacy', '/repos/legacy', '2026-12-17T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()

    db = Database(db_path)
    legacy = db.list_repos()[0]
    assert legacy["max_concurrent_tasks"] == 1

    r2 = db.add_repo("beta", "/repos/beta", max_concurrent_tasks=3)
    assert r2["max_concurrent_tasks"] == 3
    r2_upd = db.update_repo(r2["id"], max_concurrent_tasks=0)
    assert r2_upd is not None
    assert r2_upd["max_concurrent_tasks"] == 1
    r2_upd = db.update_repo(r2["id"], max_concurrent_tasks=2)
    assert r2_upd is not None
    assert r2_upd["max_concurrent_tasks"] == 2

    t_res_1 = db.create_task(legacy["id"], 1, status="reviewing", phase="review")
    t_res_2 = db.create_task(r2["id"], 2, status="implementing", phase="implement")
    t_q_1 = db.create_task(legacy["id"], 3, status="queued", phase="implement")
    t_q_2 = db.create_task(r2["id"], 4, status="queued", phase="implement")

    assert db.find_resumable_task()["id"] == t_res_1["id"]  # type: ignore[index]
    assert (
        db.find_resumable_task(exclude_task_ids=[t_res_1["id"]])["id"]  # type: ignore[index]
        == t_res_2["id"]
    )
    assert (
        db.find_resumable_task(exclude_repo_ids=[legacy["id"]])["id"]  # type: ignore[index]
        == t_res_2["id"]
    )
    assert (
        db.find_resumable_task(exclude_task_ids=[t_res_1["id"], t_res_2["id"]]) is None
    )

    assert db.find_queued_task()["id"] == t_q_1["id"]  # type: ignore[index]
    assert (
        db.find_queued_task(exclude_task_ids=[t_q_1["id"]])["id"]  # type: ignore[index]
        == t_q_2["id"]
    )
    assert (
        db.find_queued_task(exclude_repo_ids=[legacy["id"]])["id"]  # type: ignore[index]
        == t_q_2["id"]
    )
    assert db.find_queued_task(exclude_task_ids=[t_q_1["id"], t_q_2["id"]]) is None


def test_artifact_columns_pending_questions_and_awaiting_status_guard(tmp_path: Path) -> None:
    db = Database(tmp_path / "artifacts.db")
    repo = db.add_repo("alpha", str(tmp_path), artifact_mode="plan")
    assert repo["artifact_mode"] == "plan"
    updated_repo = db.update_repo(repo["id"], artifact_mode="auto")
    assert updated_repo is not None and updated_repo["artifact_mode"] == "auto"

    task = db.create_task(repo["id"], 99, artifact_mode="plan", artifact_type="plan")
    assert task["artifact_mode"] == "plan"
    assert task["artifact_type"] == "plan"
    assert task["pending_questions"] == []

    # Valid JSON list via pending_questions kwarg
    qs = [{"id": "q1", "question": "Proceed?"}]
    updated = db.update_task(
        task["id"],
        status="awaiting_input",
        pending_questions=qs,
        plan_markdown="## Plan",
        plan_status="pending_approval",
    )
    assert updated is not None
    assert updated["pending_questions"] == qs
    assert db.has_active_task_for_issue(repo["id"], 99) is True

    # awaiting_approval also prevents duplicate pickup
    db.update_task(task["id"], status="awaiting_approval")
    assert db.has_active_task_for_issue(repo["id"], 99) is True

    # Malformed pending_questions_json decodes safely to []
    with db.connect() as conn:
        conn.execute(
            "UPDATE tasks SET pending_questions_json = ? WHERE id = ?",
            ("{bad-json", task["id"]),
        )
    decoded = db.get_task(task["id"])
    assert decoded is not None and decoded["pending_questions"] == []

    # KPI count tracks awaiting_human_count
    db.update_task(task["id"], status="awaiting_input")
    assert db.get_kpi_stats()["awaiting_human_count"] == 1
