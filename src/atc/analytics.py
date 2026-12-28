"""Waterfalls, token I/O diagnostics, analytics rollups, exports, KPI stats, and reports."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any

from atc.analytics_insights import (
    STEP_TYPE_LABELS,
    STEP_TYPE_ORDER,
    build_bottleneck_insights,
    classify_step_type,
    compute_audit_outliers,
    compute_autonomy_summary,
    compute_failed_step_summary,
    compute_over_time_outcomes,
    compute_repo_and_model_autonomy,
    compute_worker_reviewer_pairings,
    is_failed_step_state,
)
from atc.escalation import analyze_escalation
from atc.progress import build_task_progress
from atc.turn_diagnostics import FAILED_STEP_STATES

NON_DUPLICATE_TOOLS: frozenset[str] = frozenset(
    {
        "update_steps",
        "manage_task",
        "edit_file",
        "write_file",
        "replace_file_content",
        "multi_replace_file_content",
        "exit_plan_mode",
    }
)

STEP_CATEGORY_ORDER: tuple[str, ...] = ("llm", "command", "read", "edit", "error", "other")

STEP_CATEGORY_LABELS: dict[str, str] = {
    "llm": "LLM Reasoning",
    "command": "Commands & Tests",
    "read": "File Reads & Search",
    "edit": "File Edits",
    "error": "Failed Steps",
    "other": "Other Tools",
}

REWORK_CAUSE_LABELS: dict[str, str] = {
    "review_changes": "Code Review Findings",
    "ci_failure": "Remote CI Failure",
    "checks_and_tests": "Local Checks & Tests",
    "merge_conflict": "Merge Conflict / Base Sync",
    "human_guidance": "Human Retry / Guidance",
    "turn_error": "Agent Turn Error",
    "other": "Other Rework",
}

_MERGE_CONFLICT_SIGNALS: tuple[str, ...] = (
    "merge conflict",
    "conflict marker",
    "merge_head",
    "failed to prepare merge",
    "resolve conflicts",
)
_CI_FAILURE_SIGNALS: tuple[str, ...] = (
    "ci checks failed",
    "ci failure",
    "github actions",
    "remote ci",
    "workflow failed",
)
_CHECKS_AND_TESTS_SIGNALS: tuple[str, ...] = (
    "automated checks failed",
    "pre-push",
    "pre-commit",
    "pytest",
    "ruff",
    "diff-cover",
    "make check",
    "tests failed",
    "unit tests",
    "lint",
)
_READ_TOOL_KEYS: tuple[str, ...] = (
    "read",
    "view",
    "grep",
    "find",
    "list",
    "search",
    "glob",
    "outline",
)
_EDIT_TOOL_KEYS: tuple[str, ...] = ("edit", "write", "replace", "patch", "create")

_REWORK_TURN_SQL = "(tu.kind = 'fix' OR (tu.kind = 'review' AND tu.round > 1))"
_FIRST_PASS_TURN_SQL = "(tu.kind = 'implement' OR (tu.kind = 'review' AND tu.round = 1))"


def pct(part: float, total: float) -> float:
    """Return rounded percentage `part / total * 100`, or 0.0 when `total <= 0`."""
    return round((part / total) * 100.0, 1) if total > 0 else 0.0


def model_sql_expr(alias: str = "tu") -> str:
    """SQL expression normalizing empty model values to `<provider> (default)`."""
    return f"COALESCE(NULLIF({alias}.model, ''), {alias}.agent_provider || ' (default)')"


def classify_step_category(step_type: str, tool_name: str, state: str) -> str:
    """Map a turn step into one of the canonical composition categories."""
    if state.upper() in FAILED_STEP_STATES:
        return "error"
    if step_type == "agent_response":
        return "llm"
    tl = tool_name.lower()
    if tl in ("run_command", "bash", "shell", "execute"):
        return "command"
    if any(k in tl for k in _READ_TOOL_KEYS):
        return "read"
    if any(k in tl for k in _EDIT_TOOL_KEYS):
        return "edit"
    return "other"


def analytics_where(
    *,
    repo_id: int | None = None,
    model: str | None = None,
    days: int | None = None,
    task_id: int | None = None,
    start_iso: str | None = None,
    end_iso: str | None = None,
    now: datetime | None = None,
) -> tuple[str, list[Any]]:
    """Build parameterized SQL WHERE clause and bound params for analytics queries."""
    clauses: list[str] = []
    params: list[Any] = []
    if repo_id is not None:
        clauses.append("t.repo_id = ?")
        params.append(repo_id)
    if task_id is not None:
        clauses.append("t.id = ?")
        params.append(task_id)
    if model:
        clauses.append(f"{model_sql_expr('tu')} = ?")
        params.append(model)
    if start_iso is not None:
        clauses.append("tu.started_at >= ?")
        params.append(start_iso)
    elif days is not None and days > 0:
        ref = now or datetime.now(UTC)
        cutoff = (ref - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        clauses.append("tu.started_at >= ?")
        params.append(cutoff)
    if end_iso is not None:
        clauses.append("tu.started_at < ?")
        params.append(end_iso)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


def compute_delta(current: float, previous: float) -> dict[str, Any]:
    """Compute absolute delta, percent change, and direction between two metrics."""
    diff = round(current - previous, 2)
    direction = "flat" if diff == 0 else ("up" if diff > 0 else "down")
    if previous == 0:
        pct_val: float | None = 0.0 if current == 0 else None
    else:
        pct_val = round(((current - previous) / abs(previous)) * 100.0, 1)
    return {"abs": diff, "pct": pct_val, "direction": direction}


def _parse_json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [str(item) for item in data if str(item).strip()]


def _has_any(text: str, signals: tuple[str, ...]) -> bool:
    return any(sig in text for sig in signals)


def compute_composition_breakdown(
    conn: sqlite3.Connection,
    where_sql: str,
    params: list[Any],
    *,
    total_tasks: int,
    total_turns: int,
    total_tokens: int,
    total_duration_seconds: float,
) -> dict[str, Any]:
    """Compute phase/step-category/round share of time and tokens."""
    step_rows = conn.execute(
        f"""
        SELECT
            tu.kind AS kind,
            ts.step_type AS step_type,
            ts.tool_name AS tool_name,
            ts.state AS state,
            COUNT(ts.id) AS step_count,
            COALESCE(SUM(ts.total_tokens), 0) AS total_tokens,
            COALESCE(SUM(ts.duration_seconds), 0.0) AS total_duration_seconds
        FROM turn_steps ts
        JOIN turns tu ON tu.id = ts.turn_id
        JOIN tasks t ON t.id = ts.task_id
        {where_sql}
        GROUP BY tu.kind, ts.step_type, ts.tool_name, ts.state
        """,
        params,
    ).fetchall()

    phase_rows = conn.execute(
        f"""
        SELECT
            tu.kind AS kind,
            COUNT(tu.id) AS turn_count,
            COUNT(DISTINCT t.id) AS task_count,
            COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
            COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
        FROM turns tu
        JOIN tasks t ON t.id = tu.task_id
        {where_sql}
        GROUP BY tu.kind
        ORDER BY total_tokens DESC, total_duration_seconds DESC
        """,
        params,
    ).fetchall()

    round_rows = conn.execute(
        f"""
        SELECT
            tu.round AS round,
            COUNT(tu.id) AS turn_count,
            COUNT(DISTINCT t.id) AS task_count,
            COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
            COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
        FROM turns tu
        JOIN tasks t ON t.id = tu.task_id
        {where_sql}
        GROUP BY tu.round
        ORDER BY tu.round ASC
        """,
        params,
    ).fetchall()

    split_row = conn.execute(
        f"""
        SELECT
            COALESCE(
                SUM(CASE WHEN {_FIRST_PASS_TURN_SQL} THEN tu.duration_seconds ELSE 0.0 END),
                0.0
            ) AS first_pass_duration_seconds,
            COALESCE(
                SUM(CASE WHEN {_REWORK_TURN_SQL} THEN tu.duration_seconds ELSE 0.0 END),
                0.0
            ) AS rework_duration_seconds
        FROM turns tu
        JOIN tasks t ON t.id = tu.task_id
        {where_sql}
        """,
        params,
    ).fetchone()

    cat_acc: dict[str, dict[str, Any]] = {}
    type_acc: dict[str, dict[str, Any]] = {}
    phase_cats: dict[str, dict[str, dict[str, Any]]] = {}
    phase_failed: dict[str, dict[str, Any]] = {}
    phase_tools: dict[str, dict[str, dict[str, Any]]] = {}
    phase_step_counts: dict[str, int] = {}
    phase_step_durs: dict[str, float] = {}
    total_steps = 0
    step_tok_sum = 0
    step_dur_sum = 0.0

    for r in step_rows:
        kind = str(r["kind"])
        step_type = str(r["step_type"])
        tool_name = str(r["tool_name"])
        state = str(r["state"])
        count = int(r["step_count"] or 0)
        tok = int(r["total_tokens"] or 0)
        dur = float(r["total_duration_seconds"] or 0.0)
        cat = classify_step_category(step_type, tool_name, state)
        stype = classify_step_type(step_type, tool_name)
        is_failed = is_failed_step_state(state)

        total_steps += count
        step_tok_sum += tok
        step_dur_sum += dur
        phase_step_counts[kind] = phase_step_counts.get(kind, 0) + count
        phase_step_durs[kind] = phase_step_durs.get(kind, 0.0) + dur

        cb = cat_acc.setdefault(
            cat,
            {"step_count": 0, "total_tokens": 0, "total_duration_seconds": 0.0},
        )
        cb["step_count"] += count
        cb["total_tokens"] += tok
        cb["total_duration_seconds"] += dur

        tb = type_acc.setdefault(
            stype,
            {
                "step_count": 0,
                "failed_count": 0,
                "total_tokens": 0,
                "total_duration_seconds": 0.0,
                "failed_duration_seconds": 0.0,
            },
        )
        tb["step_count"] += count
        tb["total_tokens"] += tok
        tb["total_duration_seconds"] += dur
        if is_failed:
            tb["failed_count"] += count
            tb["failed_duration_seconds"] += dur
            pf = phase_failed.setdefault(
                kind, {"failed_step_count": 0, "failed_duration_seconds": 0.0}
            )
            pf["failed_step_count"] += count
            pf["failed_duration_seconds"] += dur

        pc = phase_cats.setdefault(kind, {}).setdefault(
            stype, {"step_count": 0, "duration_seconds": 0.0}
        )
        pc["step_count"] += count
        pc["duration_seconds"] += dur

        step_key = f"tool:{tool_name}" if tool_name else step_type
        pt = phase_tools.setdefault(kind, {}).setdefault(
            step_key, {"step_count": 0, "duration_seconds": 0.0}
        )
        pt["step_count"] += count
        pt["duration_seconds"] += dur

    by_step_category = [
        {
            "category": cat,
            "label": STEP_CATEGORY_LABELS[cat],
            "step_count": cat_acc[cat]["step_count"],
            "total_tokens": cat_acc[cat]["total_tokens"],
            "total_duration_seconds": round(cat_acc[cat]["total_duration_seconds"], 2),
            "avg_duration_seconds": round(
                cat_acc[cat]["total_duration_seconds"] / cat_acc[cat]["step_count"], 2
            ),
            "pct_tokens": pct(float(cat_acc[cat]["total_tokens"]), float(step_tok_sum)),
            "pct_duration": pct(cat_acc[cat]["total_duration_seconds"], step_dur_sum),
            "pct_steps": pct(float(cat_acc[cat]["step_count"]), float(total_steps)),
        }
        for cat in sorted(
            cat_acc.keys(),
            key=lambda c: (
                -cat_acc[c]["total_duration_seconds"],
                -cat_acc[c]["total_tokens"],
                STEP_CATEGORY_ORDER.index(c),
            ),
        )
    ]

    by_step_type = [
        {
            "category": stype,
            "label": STEP_TYPE_LABELS[stype],
            "step_count": type_acc[stype]["step_count"],
            "failed_count": type_acc[stype]["failed_count"],
            "total_tokens": type_acc[stype]["total_tokens"],
            "total_duration_seconds": round(type_acc[stype]["total_duration_seconds"], 2),
            "failed_duration_seconds": round(type_acc[stype]["failed_duration_seconds"], 2),
            "avg_duration_seconds": round(
                type_acc[stype]["total_duration_seconds"] / type_acc[stype]["step_count"], 2
            ),
            "pct_tokens": pct(float(type_acc[stype]["total_tokens"]), float(step_tok_sum)),
            "pct_duration": pct(type_acc[stype]["total_duration_seconds"], step_dur_sum),
            "pct_steps": pct(float(type_acc[stype]["step_count"]), float(total_steps)),
        }
        for stype in sorted(
            type_acc.keys(),
            key=lambda c: (
                -type_acc[c]["total_duration_seconds"],
                -type_acc[c]["total_tokens"],
                STEP_TYPE_ORDER.index(c),
            ),
        )
    ]

    failed_summary = compute_failed_step_summary(
        conn,
        where_sql,
        params,
        total_steps=total_steps,
        total_step_duration=step_dur_sum,
    )

    phase_tool_matrix: list[dict[str, Any]] = []
    for r in phase_rows:
        kind = str(r["kind"])
        p_turns = int(r["turn_count"] or 0)
        p_tasks = int(r["task_count"] or 0)
        p_tok = int(r["total_tokens"] or 0)
        p_dur = float(r["total_duration_seconds"] or 0.0)
        p_steps = phase_step_counts.get(kind, 0)
        p_step_dur = phase_step_durs.get(kind, 0.0)
        pf = phase_failed.get(kind, {"failed_step_count": 0, "failed_duration_seconds": 0.0})

        categories = sorted(
            [
                {
                    "category": stype,
                    "label": STEP_TYPE_LABELS[stype],
                    "step_count": vals["step_count"],
                    "duration_seconds": round(vals["duration_seconds"], 2),
                    "pct_phase_duration": pct(vals["duration_seconds"], p_step_dur),
                }
                for stype, vals in phase_cats.get(kind, {}).items()
            ],
            key=lambda x: (-x["duration_seconds"], -x["step_count"]),
        )
        top_tools = sorted(
            [
                {
                    "step_key": key,
                    "step_count": vals["step_count"],
                    "duration_seconds": round(vals["duration_seconds"], 2),
                    "pct_phase_duration": pct(vals["duration_seconds"], p_step_dur),
                }
                for key, vals in phase_tools.get(kind, {}).items()
            ],
            key=lambda x: (-x["duration_seconds"], -x["step_count"]),
        )[:3]

        phase_tool_matrix.append(
            {
                "kind": kind,
                "turn_count": p_turns,
                "task_count": p_tasks,
                "step_count": p_steps,
                "failed_step_count": int(pf["failed_step_count"]),
                "failed_duration_seconds": round(float(pf["failed_duration_seconds"]), 2),
                "total_tokens": p_tok,
                "total_duration_seconds": round(p_dur, 1),
                "pct_tokens": pct(float(p_tok), float(total_tokens)),
                "pct_duration": pct(p_dur, total_duration_seconds),
                "avg_turns_per_task": round(p_turns / p_tasks, 2) if p_tasks > 0 else 0.0,
                "avg_steps_per_turn": round(p_steps / p_turns, 1) if p_turns > 0 else 0.0,
                "categories": categories,
                "top_tools": top_tools,
            }
        )

    by_round = [
        {
            "round": int(r["round"]),
            "turn_count": int(r["turn_count"] or 0),
            "task_count": int(r["task_count"] or 0),
            "total_tokens": int(r["total_tokens"] or 0),
            "total_duration_seconds": round(float(r["total_duration_seconds"] or 0.0), 1),
            "pct_tokens": pct(float(r["total_tokens"] or 0), float(total_tokens)),
            "pct_duration": pct(float(r["total_duration_seconds"] or 0.0), total_duration_seconds),
        }
        for r in round_rows
    ]

    first_pass_dur = float(split_row["first_pass_duration_seconds"] or 0.0)
    rework_dur = float(split_row["rework_duration_seconds"] or 0.0)
    llm_dur = type_acc.get("llm", {}).get("total_duration_seconds", 0.0)
    tool_dur = max(0.0, step_dur_sum - llm_dur)

    return {
        "by_step_category": by_step_category,
        "by_step_type": by_step_type,
        "failed_summary": failed_summary,
        "phase_tool_matrix": phase_tool_matrix,
        "by_round": by_round,
        "turn_composition": {
            "avg_turns_per_task": round(total_turns / total_tasks, 2) if total_tasks > 0 else 0.0,
            "avg_steps_per_turn": round(total_steps / total_turns, 1) if total_turns > 0 else 0.0,
            "avg_steps_per_task": round(total_steps / total_tasks, 1) if total_tasks > 0 else 0.0,
            "first_pass_duration_seconds": round(first_pass_dur, 1),
            "rework_duration_seconds": round(rework_dur, 1),
            "rework_duration_pct": pct(rework_dur, first_pass_dur + rework_dur),
            "llm_duration_seconds": round(llm_dur, 2),
            "tool_duration_seconds": round(tool_dur, 2),
            "llm_duration_pct": pct(llm_dur, step_dur_sum),
            "tool_duration_pct": pct(tool_dur, step_dur_sum),
            "failed_step_count": failed_summary["failed_step_count"],
            "failed_duration_seconds": failed_summary["failed_duration_seconds"],
            "failed_duration_pct": failed_summary["failed_duration_pct"],
        },
    }


def classify_rework_cause(
    turn: dict[str, Any],
    prev_turn: dict[str, Any] | None,
    task: dict[str, Any],
    *,
    prev_cause: str | None = None,
) -> str:
    """Attribute a rework turn (`fix` or round > 1 `review`) to a primary cause."""
    prev_kind = str(prev_turn.get("kind") or "") if prev_turn else ""
    prev_status = str(prev_turn.get("status") or "") if prev_turn else ""
    prev_verdict = str(prev_turn.get("verdict") or "") if prev_turn else ""
    prev_err = str(prev_turn.get("error_message") or "") if prev_turn else ""
    prev_summary = str(prev_turn.get("summary") or "") if prev_turn else ""

    blocking = _parse_json_list(task.get("blocking_issues_json")) + _parse_json_list(
        task.get("last_review_blocking_json")
    )
    task_err = str(task.get("error_message") or "")
    guidance = str(task.get("human_guidance") or "").strip()
    diag_text = "\n".join([prev_err, prev_summary, task_err, *blocking]).lower()

    if prev_turn and (prev_status == "error" or prev_err) and prev_verdict != "REQUEST_CHANGES":
        if _has_any(diag_text, _MERGE_CONFLICT_SIGNALS):
            return "merge_conflict"
        if _has_any(diag_text, _CI_FAILURE_SIGNALS):
            return "ci_failure"
        if _has_any(diag_text, _CHECKS_AND_TESTS_SIGNALS):
            return "checks_and_tests"
        return "turn_error"

    if prev_turn and prev_kind == "review" and prev_verdict == "REQUEST_CHANGES":
        review_text = "\n".join([prev_summary, *blocking]).lower()
        if _has_any(review_text, _MERGE_CONFLICT_SIGNALS):
            return "merge_conflict"
        if _has_any(review_text, _CI_FAILURE_SIGNALS):
            return "ci_failure"
        return "review_changes"

    if str(turn.get("kind") or "") == "review" and int(turn.get("round") or 0) > 1 and prev_cause:
        return prev_cause

    if _has_any(diag_text, _MERGE_CONFLICT_SIGNALS):
        return "merge_conflict"
    if _has_any(diag_text, _CI_FAILURE_SIGNALS):
        return "ci_failure"
    if _has_any(diag_text, _CHECKS_AND_TESTS_SIGNALS):
        return "checks_and_tests"
    if guidance:
        return "human_guidance"
    if str(task.get("last_verdict") or "") == "REQUEST_CHANGES" or blocking:
        return "review_changes"
    return "other"


def compute_rework_attribution(
    conn: sqlite3.Connection,
    where_sql: str,
    params: list[Any],
) -> dict[str, Any]:
    """Attribute rework turns, tokens, and duration to root causes."""
    rework_where = (
        f"{where_sql} AND {_REWORK_TURN_SQL}" if where_sql else f"WHERE {_REWORK_TURN_SQL}"
    )
    rework_rows = conn.execute(
        f"""
        SELECT
            tu.id,
            tu.task_id,
            tu.kind,
            tu.round,
            tu.status,
            tu.verdict,
            tu.summary,
            tu.error_message,
            tu.total_tokens,
            tu.duration_seconds,
            tu.started_at
        FROM turns tu
        JOIN tasks t ON t.id = tu.task_id
        {rework_where}
        ORDER BY tu.started_at DESC, tu.id DESC
        """,
        params,
    ).fetchall()

    if not rework_rows:
        return {
            "total_rework_turns": 0,
            "total_rework_tasks": 0,
            "total_rework_tokens": 0,
            "total_rework_duration_seconds": 0.0,
            "causes": [],
            "recent_rework_tasks": [],
            "repo_primary_causes": {},
        }

    task_ids = sorted({int(r["task_id"]) for r in rework_rows})
    placeholders = ",".join("?" for _ in task_ids)

    task_rows = conn.execute(
        f"""
        SELECT
            t.id,
            t.repo_id,
            r.name AS repo_name,
            t.issue_number,
            t.issue_title,
            t.status,
            t.round,
            t.last_verdict,
            t.blocking_issues_json,
            t.last_review_blocking_json,
            t.error_message,
            t.human_guidance
        FROM tasks t
        JOIN repos r ON r.id = t.repo_id
        WHERE t.id IN ({placeholders})
        """,
        task_ids,
    ).fetchall()
    tasks_by_id = {int(r["id"]): dict(r) for r in task_rows}

    all_turn_rows = conn.execute(
        f"""
        SELECT
            id,
            task_id,
            kind,
            round,
            status,
            verdict,
            summary,
            error_message,
            total_tokens
        FROM turns
        WHERE task_id IN ({placeholders})
        ORDER BY task_id ASC, id ASC
        """,
        task_ids,
    ).fetchall()
    cause_by_turn_id: dict[int, str] = {}
    task_total_tok_from_turns: dict[int, int] = {}
    last_turn_by_task: dict[int, dict[str, Any]] = {}
    last_rework_cause_by_task: dict[int, str] = {}
    for tr in all_turn_rows:
        td = dict(tr)
        tid = int(td["task_id"])
        turn_id = int(td["id"])
        prev_turn = last_turn_by_task.get(tid)
        if td["kind"] == "fix" or (td["kind"] == "review" and int(td["round"] or 0) > 1):
            cause = classify_rework_cause(
                td,
                prev_turn,
                tasks_by_id[tid],
                prev_cause=last_rework_cause_by_task.get(tid),
            )
            cause_by_turn_id[turn_id] = cause
            last_rework_cause_by_task[tid] = cause
        last_turn_by_task[tid] = td
        task_total_tok_from_turns[tid] = task_total_tok_from_turns.get(tid, 0) + int(
            td["total_tokens"] or 0
        )

    total_rework_tokens = 0
    total_rework_duration = 0.0
    cause_acc: dict[str, dict[str, Any]] = {}
    repo_cause_acc: dict[int, dict[str, list[float]]] = {}
    task_rework: dict[int, dict[str, Any]] = {}

    for rw in rework_rows:
        rd = dict(rw)
        turn_id = int(rd["id"])
        task_id = int(rd["task_id"])
        task = tasks_by_id[task_id]
        cause = cause_by_turn_id[turn_id]
        tok = int(rd["total_tokens"] or 0)
        dur = float(rd["duration_seconds"] or 0.0)
        total_rework_tokens += tok
        total_rework_duration += dur
        rc = repo_cause_acc.setdefault(int(task["repo_id"]), {}).setdefault(cause, [0.0, 0.0])
        rc[0] += float(tok)
        rc[1] += dur

        entry = cause_acc.setdefault(
            cause,
            {
                "turn_count": 0,
                "task_ids": set(),
                "total_tokens": 0,
                "total_duration_seconds": 0.0,
                "sample_tasks": [],
                "sample_seen": set(),
            },
        )
        entry["turn_count"] += 1
        entry["task_ids"].add(task_id)
        entry["total_tokens"] += tok
        entry["total_duration_seconds"] += dur
        if task_id not in entry["sample_seen"] and len(entry["sample_tasks"]) < 3:
            entry["sample_seen"].add(task_id)
            entry["sample_tasks"].append(
                {
                    "task_id": task_id,
                    "repo_name": str(task["repo_name"]),
                    "issue_number": int(task["issue_number"]),
                    "issue_title": str(task["issue_title"]),
                }
            )

        tr_entry = task_rework.setdefault(
            task_id,
            {
                "task_id": task_id,
                "repo_name": str(task["repo_name"]),
                "issue_number": int(task["issue_number"]),
                "issue_title": str(task["issue_title"]),
                "status": str(task["status"]),
                "round": int(task["round"]),
                "cause": cause,
                "cause_label": REWORK_CAUSE_LABELS[cause],
                "rework_tokens": 0,
                "rework_duration_seconds": 0.0,
                "last_started_at": str(rd["started_at"] or ""),
            },
        )
        tr_entry["rework_tokens"] += tok
        tr_entry["rework_duration_seconds"] += dur

    causes = sorted(
        [
            {
                "cause": cause,
                "label": REWORK_CAUSE_LABELS[cause],
                "turn_count": data["turn_count"],
                "task_count": len(data["task_ids"]),
                "total_tokens": data["total_tokens"],
                "total_duration_seconds": round(data["total_duration_seconds"], 1),
                "pct_rework_tokens": pct(float(data["total_tokens"]), float(total_rework_tokens)),
                "pct_rework_duration": pct(data["total_duration_seconds"], total_rework_duration),
                "sample_tasks": data["sample_tasks"],
            }
            for cause, data in cause_acc.items()
        ],
        key=lambda x: (-x["total_tokens"], -x["total_duration_seconds"], x["cause"]),
    )

    recent_rework_tasks = sorted(
        [
            {
                "task_id": t["task_id"],
                "repo_name": t["repo_name"],
                "issue_number": t["issue_number"],
                "issue_title": t["issue_title"],
                "status": t["status"],
                "round": t["round"],
                "cause": t["cause"],
                "cause_label": t["cause_label"],
                "rework_tokens": t["rework_tokens"],
                "rework_duration_seconds": round(t["rework_duration_seconds"], 1),
                "rework_pct": pct(
                    float(t["rework_tokens"]),
                    float(task_total_tok_from_turns.get(t["task_id"], t["rework_tokens"])),
                ),
            }
            for t in task_rework.values()
        ],
        key=lambda t: (
            task_rework[t["task_id"]]["last_started_at"],
            t["rework_tokens"],
        ),
        reverse=True,
    )[:8]

    repo_primary_causes: dict[int, dict[str, str]] = {}
    for rid, cmap in repo_cause_acc.items():
        top_cause = max(cmap, key=lambda c: (cmap[c][0], cmap[c][1], c))
        repo_primary_causes[rid] = {"cause": top_cause, "label": REWORK_CAUSE_LABELS[top_cause]}

    return {
        "total_rework_turns": len(rework_rows),
        "total_rework_tasks": len(task_ids),
        "total_rework_tokens": total_rework_tokens,
        "total_rework_duration_seconds": round(total_rework_duration, 1),
        "causes": causes,
        "recent_rework_tasks": recent_rework_tasks,
        "repo_primary_causes": repo_primary_causes,
    }


def compute_slice_summary(
    conn: sqlite3.Connection,
    where_sql: str,
    params: list[Any],
) -> dict[str, Any]:
    """Compute standardized KPI metrics for an arbitrary filtered analytics slice."""
    row = conn.execute(
        f"""
        SELECT
            COUNT(DISTINCT t.id) AS total_tasks,
            COUNT(DISTINCT CASE WHEN t.status = 'approved' THEN t.id END) AS approved_count,
            COUNT(
                DISTINCT CASE WHEN t.status = 'approved' AND t.round = 1 THEN t.id END
            ) AS first_pass_approved_count,
            COUNT(tu.id) AS total_turns,
            COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
            COALESCE(SUM(tu.output_tokens), 0) AS output_tokens,
            COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
            COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
            COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
            COALESCE(
                SUM(CASE WHEN {_FIRST_PASS_TURN_SQL} THEN tu.total_tokens ELSE 0 END),
                0
            ) AS first_pass_tokens,
            COALESCE(
                SUM(CASE WHEN {_REWORK_TURN_SQL} THEN tu.total_tokens ELSE 0 END),
                0
            ) AS rework_tokens,
            COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
        FROM turns tu
        JOIN tasks t ON t.id = tu.task_id
        {where_sql}
        """,
        params,
    ).fetchone()

    total_tasks = int(row["total_tasks"] or 0)
    approved_count = int(row["approved_count"] or 0)
    first_pass_approved = int(row["first_pass_approved_count"] or 0)
    inp = int(row["input_tokens"] or 0)
    out = int(row["output_tokens"] or 0)
    thinking = int(row["thinking_tokens"] or 0)
    cache_read = int(row["cache_read_tokens"] or 0)
    total_tokens = int(row["total_tokens"] or 0)
    first_pass_tokens = int(row["first_pass_tokens"] or 0)
    rework_tokens = int(row["rework_tokens"] or 0)
    total_duration = float(row["total_duration_seconds"] or 0.0)

    return {
        "total_tasks": total_tasks,
        "approved_count": approved_count,
        "first_pass_approved_count": first_pass_approved,
        "total_turns": int(row["total_turns"] or 0),
        "input_tokens": inp,
        "output_tokens": out,
        "thinking_tokens": thinking,
        "cache_read_tokens": cache_read,
        "total_tokens": total_tokens,
        "first_pass_tokens": first_pass_tokens,
        "rework_tokens": rework_tokens,
        "total_duration_seconds": round(total_duration, 1),
        "avg_task_tokens": round(total_tokens / total_tasks) if total_tasks > 0 else 0,
        "avg_task_duration_seconds": round(total_duration / total_tasks, 1)
        if total_tasks > 0
        else 0.0,
        "cache_hit_pct": pct(float(cache_read), float(inp + cache_read)),
        "rework_pct": pct(float(rework_tokens), float(first_pass_tokens + rework_tokens)),
        "first_pass_approval_rate_pct": pct(float(first_pass_approved), float(approved_count)),
        "thinking_share_of_output_pct": pct(float(thinking), float(out + thinking)),
        "tokens_per_second": round(total_tokens / total_duration, 1) if total_duration > 0 else 0.0,
    }


def _compute_deltas(
    current: dict[str, Any], previous: dict[str, Any], keys: tuple[str, ...]
) -> dict[str, dict[str, Any]]:
    return {k: compute_delta(float(current[k]), float(previous[k])) for k in keys}


_PERIOD_DELTA_KEYS: tuple[str, ...] = (
    "total_tasks",
    "total_tokens",
    "avg_task_tokens",
    "total_duration_seconds",
    "avg_task_duration_seconds",
    "cache_hit_pct",
    "rework_pct",
    "first_pass_approval_rate_pct",
)

_COMPARE_DELTA_KEYS: tuple[str, ...] = (
    *_PERIOD_DELTA_KEYS,
    "tokens_per_second",
)


def compute_period_comparison(
    conn: sqlite3.Connection,
    *,
    repo_id: int | None,
    model: str | None,
    days: int | None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compare the active finite window against the immediately preceding window."""
    if days is None or days <= 0:
        return {
            "available": False,
            "reason": "Select a finite time window (7d, 30d, 90d) to compare "
            "against the prior period.",
            "window_days": 0,
            "has_previous_data": False,
            "current": None,
            "previous": None,
            "deltas": {},
        }

    ref = now or datetime.now(UTC)
    cur_start = (ref - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    prev_start = (ref - timedelta(days=days * 2)).strftime("%Y-%m-%dT%H:%M:%SZ")

    cur_where, cur_params = analytics_where(
        repo_id=repo_id, model=model, start_iso=cur_start, now=ref
    )
    prev_where, prev_params = analytics_where(
        repo_id=repo_id, model=model, start_iso=prev_start, end_iso=cur_start, now=ref
    )

    current = compute_slice_summary(conn, cur_where, cur_params)
    previous = compute_slice_summary(conn, prev_where, prev_params)
    return {
        "available": True,
        "reason": "",
        "window_days": days,
        "has_previous_data": previous["total_turns"] > 0,
        "current": current,
        "previous": previous,
        "deltas": _compute_deltas(current, previous, _PERIOD_DELTA_KEYS),
    }


def compute_repo_and_model_efficiency(
    conn: sqlite3.Connection,
    where_sql: str,
    params: list[Any],
) -> tuple[dict[int, dict[str, float]], dict[tuple[str, str], dict[str, float]]]:
    """Compute cache-hit, rework, and first-pass approval rates per repo and per model."""
    mexpr = model_sql_expr("tu")
    repo_rows = conn.execute(
        f"""
        SELECT
            t.repo_id AS repo_id,
            COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
            COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
            COALESCE(
                SUM(CASE WHEN {_FIRST_PASS_TURN_SQL} THEN tu.total_tokens ELSE 0 END), 0
            ) AS first_pass_tokens,
            COALESCE(
                SUM(CASE WHEN {_REWORK_TURN_SQL} THEN tu.total_tokens ELSE 0 END), 0
            ) AS rework_tokens,
            COUNT(DISTINCT CASE WHEN t.status = 'approved' THEN t.id END) AS approved_count,
            COUNT(
                DISTINCT CASE WHEN t.status = 'approved' AND t.round = 1 THEN t.id END
            ) AS first_pass_approved_count
        FROM turns tu
        JOIN tasks t ON t.id = tu.task_id
        {where_sql}
        GROUP BY t.repo_id
        """,
        params,
    ).fetchall()

    model_rows = conn.execute(
        f"""
        SELECT
            {mexpr} AS model_label,
            tu.agent_provider AS agent_provider,
            COALESCE(
                SUM(CASE WHEN {_FIRST_PASS_TURN_SQL} THEN tu.total_tokens ELSE 0 END), 0
            ) AS first_pass_tokens,
            COALESCE(
                SUM(CASE WHEN {_REWORK_TURN_SQL} THEN tu.total_tokens ELSE 0 END), 0
            ) AS rework_tokens,
            COUNT(DISTINCT CASE WHEN t.status = 'approved' THEN t.id END) AS approved_count,
            COUNT(
                DISTINCT CASE WHEN t.status = 'approved' AND t.round = 1 THEN t.id END
            ) AS first_pass_approved_count
        FROM turns tu
        JOIN tasks t ON t.id = tu.task_id
        {where_sql}
        GROUP BY model_label, tu.agent_provider
        """,
        params,
    ).fetchall()

    repo_eff: dict[int, dict[str, float]] = {}
    for r in repo_rows:
        fp = float(r["first_pass_tokens"] or 0)
        rw = float(r["rework_tokens"] or 0)
        repo_eff[int(r["repo_id"])] = {
            "cache_hit_pct": pct(
                float(r["cache_read_tokens"] or 0),
                float(int(r["input_tokens"] or 0) + int(r["cache_read_tokens"] or 0)),
            ),
            "rework_pct": pct(rw, fp + rw),
            "first_pass_approval_rate_pct": pct(
                float(r["first_pass_approved_count"] or 0),
                float(r["approved_count"] or 0),
            ),
        }

    model_eff: dict[tuple[str, str], dict[str, float]] = {}
    for r in model_rows:
        fp = float(r["first_pass_tokens"] or 0)
        rw = float(r["rework_tokens"] or 0)
        model_eff[(str(r["model_label"]), str(r["agent_provider"]))] = {
            "rework_pct": pct(rw, fp + rw),
            "first_pass_approval_rate_pct": pct(
                float(r["first_pass_approved_count"] or 0),
                float(r["approved_count"] or 0),
            ),
        }

    return repo_eff, model_eff


def enrich_analytics(
    conn: sqlite3.Connection,
    base: dict[str, Any],
    *,
    repo_id: int | None = None,
    model: str | None = None,
    days: int | None = 30,
    now: datetime | None = None,
    where_sql: str | None = None,
    params: list[Any] | None = None,
) -> dict[str, Any]:
    """Attach composition profiling, rework attribution, and period trend comparisons."""
    ref = now or datetime.now(UTC)
    if where_sql is None or params is None:
        where_sql, params = analytics_where(repo_id=repo_id, model=model, days=days, now=ref)
    summary = base["summary"]

    base["composition"] = compute_composition_breakdown(
        conn,
        where_sql,
        params,
        total_tasks=int(summary["total_tasks"]),
        total_turns=int(summary["total_turns"]),
        total_tokens=int(summary["total_tokens"]),
        total_duration_seconds=float(summary["total_duration_seconds"]),
    )
    base["rework_attribution"] = compute_rework_attribution(conn, where_sql, params)
    base["period_comparison"] = compute_period_comparison(
        conn, repo_id=repo_id, model=model, days=days, now=ref
    )
    base["autonomy"] = compute_autonomy_summary(
        conn,
        where_sql,
        params,
        total_duration_seconds=float(summary["total_duration_seconds"]),
        rework_duration_seconds=float(
            base["composition"]["turn_composition"]["rework_duration_seconds"]
        ),
    )

    outcomes_by_date = compute_over_time_outcomes(conn, where_sql, params)
    empty_outcomes = {
        "first_pass_tasks": 0,
        "reworked_tasks": 0,
        "escalated_tasks": 0,
        "other_tasks": 0,
    }
    for point in base.get("over_time", []):
        point.update(outcomes_by_date.get(str(point["date"]), empty_outcomes))

    repo_eff, model_eff = compute_repo_and_model_efficiency(conn, where_sql, params)
    repo_auto, model_auto = compute_repo_and_model_autonomy(
        conn,
        where_sql,
        params,
        repo_primary_causes=base["rework_attribution"].get("repo_primary_causes", {}),
    )
    default_repo_eff = {
        "cache_hit_pct": 0.0,
        "rework_pct": 0.0,
        "first_pass_approval_rate_pct": 0.0,
    }
    default_model_eff = {
        "rework_pct": 0.0,
        "first_pass_approval_rate_pct": 0.0,
    }
    for r in base.get("by_repo", []):
        rid = int(r["repo_id"])
        r.update(repo_eff.get(rid, default_repo_eff))
        if rid in repo_auto:
            r.update(repo_auto[rid])
    for m in base.get("by_model", []):
        mkey = (str(m["model"]), str(m["agent_provider"]))
        m.update(model_eff.get(mkey, default_model_eff))
        if mkey in model_auto:
            m.update(model_auto[mkey])

    base["pairings"] = compute_worker_reviewer_pairings(conn, where_sql, params)
    outliers = compute_audit_outliers(conn, where_sql, params)
    base["escalated_tasks"] = outliers["escalated_tasks"]
    base["failed_steps"] = outliers["failed_steps"]
    base["insights"] = build_bottleneck_insights(base)

    return base


def _build_compare_side(
    conn: sqlite3.Connection,
    *,
    side_id: str,
    label: str,
    repo_id: int | None,
    model: str | None,
    days: int | None,
) -> dict[str, Any]:
    where_sql, params = analytics_where(repo_id=repo_id, model=model, days=days)
    summary = compute_slice_summary(conn, where_sql, params)
    phase_rows = conn.execute(
        f"""
        SELECT
            tu.kind AS kind,
            COUNT(tu.id) AS turn_count,
            COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
            COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
        FROM turns tu
        JOIN tasks t ON t.id = tu.task_id
        {where_sql}
        GROUP BY tu.kind
        ORDER BY total_tokens DESC, total_duration_seconds DESC
        """,
        params,
    ).fetchall()
    composition = compute_composition_breakdown(
        conn,
        where_sql,
        params,
        total_tasks=int(summary["total_tasks"]),
        total_turns=int(summary["total_turns"]),
        total_tokens=int(summary["total_tokens"]),
        total_duration_seconds=float(summary["total_duration_seconds"]),
    )
    return {
        "id": side_id,
        "label": label,
        "filters": {"repo_id": repo_id, "model": model or "", "days": days or 0},
        "summary": summary,
        "by_phase": [
            {
                "kind": str(r["kind"]),
                "turn_count": int(r["turn_count"] or 0),
                "total_tokens": int(r["total_tokens"] or 0),
                "total_duration_seconds": round(float(r["total_duration_seconds"] or 0.0), 1),
                "pct_tokens": pct(float(r["total_tokens"] or 0), float(summary["total_tokens"])),
                "pct_duration": pct(
                    float(r["total_duration_seconds"] or 0.0),
                    float(summary["total_duration_seconds"]),
                ),
            }
            for r in phase_rows
        ],
        "by_step_category": composition["by_step_category"],
    }


def _parse_window_side(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid window days value: {raw}") from exc
    if val <= 0:
        raise ValueError("Window comparison days must be a positive integer")
    return val


def compare_analytics(
    db: Any,
    *,
    dimension: str = "window",
    left: str | None = None,
    right: str | None = None,
    repo_id: int | None = None,
    model: str | None = None,
    days: int | None = 30,
) -> dict[str, Any]:
    """Compare two analytics slices across time windows, models, or repositories."""
    if dimension not in ("window", "model", "repo"):
        raise ValueError("dimension must be 'window', 'model', or 'repo'")

    with db.connect() as conn:
        if dimension == "window":
            left_days = _parse_window_side(left) if left and left.strip() else 7
            right_days = _parse_window_side(right) if right and right.strip() else 30
            side_left = _build_compare_side(
                conn,
                side_id=str(left_days),
                label=f"Last {left_days}d",
                repo_id=repo_id,
                model=model,
                days=left_days,
            )
            side_right = _build_compare_side(
                conn,
                side_id=str(right_days),
                label=f"Last {right_days}d",
                repo_id=repo_id,
                model=model,
                days=right_days,
            )
        elif dimension == "model":
            mexpr = model_sql_expr("tu")
            available = [
                str(r["model_label"])
                for r in conn.execute(
                    f"SELECT DISTINCT {mexpr} AS model_label FROM turns tu ORDER BY model_label"
                ).fetchall()
            ]
            left_model = (
                left.strip() if left and left.strip() else (available[0] if available else "")
            )
            right_model = (
                right.strip()
                if right and right.strip()
                else (available[1] if len(available) > 1 else "")
            )
            side_left = _build_compare_side(
                conn,
                side_id=left_model,
                label=left_model or "(none)",
                repo_id=repo_id,
                model=left_model or "__atc_no_model__",
                days=days,
            )
            side_right = _build_compare_side(
                conn,
                side_id=right_model,
                label=right_model or "(none)",
                repo_id=repo_id,
                model=right_model or "__atc_no_model__",
                days=days,
            )
        else:
            repos = db.list_repos()
            if left and left.strip():
                try:
                    left_repo_id: int | None = int(left)
                except ValueError as exc:
                    raise ValueError(f"Invalid repo ID: {left}") from exc
                left_repo = db.get_repo(left_repo_id)
                if not left_repo:
                    raise LookupError(f"Repository not found: {left_repo_id}")
                left_label = str(left_repo["name"])
            else:
                left_repo_id = int(repos[0]["id"]) if repos else None
                left_label = str(repos[0]["name"]) if repos else "(none)"

            if right and right.strip():
                try:
                    right_repo_id: int | None = int(right)
                except ValueError as exc:
                    raise ValueError(f"Invalid repo ID: {right}") from exc
                right_repo = db.get_repo(right_repo_id)
                if not right_repo:
                    raise LookupError(f"Repository not found: {right_repo_id}")
                right_label = str(right_repo["name"])
            else:
                right_repo_id = int(repos[1]["id"]) if len(repos) > 1 else None
                right_label = str(repos[1]["name"]) if len(repos) > 1 else "(none)"

            side_left = _build_compare_side(
                conn,
                side_id=str(left_repo_id) if left_repo_id is not None else "",
                label=left_label,
                repo_id=left_repo_id if left_repo_id is not None else -1,
                model=model,
                days=days,
            )
            side_right = _build_compare_side(
                conn,
                side_id=str(right_repo_id) if right_repo_id is not None else "",
                label=right_label,
                repo_id=right_repo_id if right_repo_id is not None else -1,
                model=model,
                days=days,
            )

    return {
        "dimension": dimension,
        "left": side_left,
        "right": side_right,
        "deltas": _compute_deltas(side_left["summary"], side_right["summary"], _COMPARE_DELTA_KEYS),
    }


def format_analytics_sections(analytics: dict[str, Any]) -> list[str]:
    """Render Markdown sections for bottlenecks, composition, period trends, and rework causes."""
    lines: list[str] = []
    insights = analytics.get("insights") or []
    if insights:
        lines.extend(["", "## Top Bottlenecks (Deterministic)"])
        for item in insights:
            lines.append(
                f"- **[{str(item['severity']).upper()}] {item['title']}** "
                f"({item['metric_label']}) — {item['knob']}"
            )

    comp = analytics.get("composition") or {}
    cats = comp.get("by_step_type") or comp.get("by_step_category") or []
    tc = comp.get("turn_composition") or {}
    fs = comp.get("failed_summary") or {}
    if cats:
        lines.extend(["", "## Task Composition"])
        lines.append(
            f"- **Time Split**: LLM {tc['llm_duration_pct']}% ({tc['llm_duration_seconds']:.1f}s) "
            f"· Tools {tc['tool_duration_pct']}% ({tc['tool_duration_seconds']:.1f}s) "
            f"· Avg {tc['avg_turns_per_task']} turns/task · {tc['avg_steps_per_turn']} steps/turn"
        )
        if int(fs.get("failed_step_count") or 0) > 0:
            lines.append(
                f"- **Failed Steps (orthogonal)**: {fs['failed_step_count']} step(s), "
                f"{fs['failed_duration_seconds']:.1f}s ({fs['failed_duration_pct']}% of step time)"
            )
        for c in cats:
            lines.append(
                f"- `{c['category']}` ({c['step_count']} steps): "
                f"{c['total_duration_seconds']:.1f}s ({c['pct_duration']}%) · "
                f"{c['total_tokens']:,} tok ({c['pct_tokens']}%)"
            )

    pc = analytics.get("period_comparison") or {}
    if pc.get("available") and pc.get("has_previous_data"):
        d = pc["deltas"]
        lines.extend(["", f"## Period-over-Period Trend ({pc['window_days']}d vs prior)"])
        lines.append(
            f"- **Total Tokens**: {d['total_tokens']['direction']} "
            f"({d['total_tokens']['abs']:+,}, {d['total_tokens']['pct']}%)"
        )
        lines.append(
            f"- **Avg Tokens/Task**: {d['avg_task_tokens']['direction']} "
            f"({d['avg_task_tokens']['abs']:+,}, {d['avg_task_tokens']['pct']}%)"
        )
        lines.append(
            f"- **Cache Hit %**: {d['cache_hit_pct']['abs']:+.1f}pp · "
            f"**Rework %**: {d['rework_pct']['abs']:+.1f}pp"
        )

    rw = analytics.get("rework_attribution") or {}
    causes = rw.get("causes") or []
    if causes:
        lines.extend(["", "## Rework-Cause Attribution"])
        for c in causes:
            lines.append(
                f"- **{c['label']}** ({c['turn_count']} turn(s), {c['task_count']} task(s)): "
                f"{c['total_tokens']:,} tok ({c['pct_rework_tokens']}%) · "
                f"{c['total_duration_seconds']:.1f}s ({c['pct_rework_duration']}%)"
            )

    return lines


def parse_iso_ts(ts: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    if not ts:
        return None
    raw = str(ts).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def build_io_breakdown(
    inp: int,
    cache_read: int,
    out: int,
    thinking: int,
    total_tokens: int,
) -> dict[str, Any]:
    """Compute token I/O shares, cache hit rate, and thinking ratio."""
    context_total = inp + cache_read
    io_volume = inp + cache_read + out + thinking
    out_total = out + thinking
    return {
        "input_tokens": inp,
        "cache_read_tokens": cache_read,
        "output_tokens": out,
        "thinking_tokens": thinking,
        "total_tokens": total_tokens,
        "total_context_tokens": context_total,
        "cache_hit_pct": pct(float(cache_read), float(context_total)),
        "uncached_input_pct": pct(float(inp), float(context_total)),
        "thinking_share_of_output_pct": pct(float(thinking), float(out_total)),
        "pct_input": pct(float(inp), float(io_volume)),
        "pct_cache_read": pct(float(cache_read), float(io_volume)),
        "pct_output": pct(float(out), float(io_volume)),
        "pct_thinking": pct(float(thinking), float(io_volume)),
    }


def build_turn_step_waterfall(
    turn: dict[str, Any], steps: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute per-step waterfall offsets, categories, and bottleneck flags for a turn."""
    turn_dur = float(turn.get("duration_seconds") or 0.0)
    if not steps:
        return [], {
            "waterfall_span_seconds": round(turn_dur, 2),
            "waterfall_timing_mode": "estimated",
            "sum_step_duration_seconds": 0.0,
            "parallelism_ratio": 1.0,
        }

    has_exact = any(
        float(st.get("duration_seconds") or 0.0) > 0
        and st.get("start_offset_seconds") is not None
        for st in steps
    )
    turn_start_dt = parse_iso_ts(turn.get("started_at"))
    rec_deltas: list[float | None] = []
    for st in steps:
        rec_dt = parse_iso_ts(st.get("recorded_at"))
        if turn_start_dt and rec_dt:
            rec_deltas.append(max(0.0, (rec_dt - turn_start_dt).total_seconds()))
        else:
            rec_deltas.append(None)

    pos_deltas = [d for d in rec_deltas if d is not None and d > 0]
    if has_exact:
        timing_mode = "exact"
    elif turn_dur > 0 and pos_deltas and max(pos_deltas) >= 1.5:
        timing_mode = "reconstructed"
    else:
        timing_mode = "estimated"

    offsets: list[tuple[float, float]] = []
    cursor = 0.0
    for idx, st in enumerate(steps):
        dur = max(0.0, float(st.get("duration_seconds") or 0.0))
        if timing_mode == "exact" and st.get("start_offset_seconds") is not None:
            start_off = max(0.0, float(st["start_offset_seconds"]))
            end_off = start_off + dur
        elif timing_mode == "reconstructed" and rec_deltas[idx] is not None:
            end_off = max(dur, float(rec_deltas[idx]))
            start_off = max(0.0, end_off - dur)
        else:
            start_off = cursor
            end_off = start_off + dur
        cursor = max(cursor, end_off)
        offsets.append((round(start_off, 3), round(end_off, 3)))

    max_end = max((end for _, end in offsets), default=0.0)
    span_seconds = max(turn_dur, max_end)
    sum_step_dur = sum(max(0.0, float(st.get("duration_seconds") or 0.0)) for st in steps)
    parallelism = round(sum_step_dur / span_seconds, 2) if span_seconds > 0 else 1.0

    # Flag up to top 3 bottleneck steps per turn.
    ranked = sorted(
        range(len(steps)),
        key=lambda i: float(steps[i].get("duration_seconds") or 0.0),
        reverse=True,
    )
    bottleneck_indices: set[int] = set()
    for idx in ranked[:3]:
        dur = float(steps[idx].get("duration_seconds") or 0.0)
        pct_turn = float(steps[idx].get("pct_turn_duration") or 0.0)
        if dur >= 3.0 and (pct_turn >= 12.0 or dur >= 5.0):
            bottleneck_indices.add(idx)

    enriched_steps: list[dict[str, Any]] = []
    for idx, st in enumerate(steps):
        dur = max(0.0, float(st.get("duration_seconds") or 0.0))
        start_off, end_off = offsets[idx]
        if span_seconds > 0:
            pct_start = round((start_off / span_seconds) * 100.0, 2)
            pct_width = round((dur / span_seconds) * 100.0, 2)
            if pct_start + pct_width > 100.0:
                pct_width = round(max(0.0, 100.0 - pct_start), 2)
        else:
            pct_start = 0.0
            pct_width = 0.0
        enriched_steps.append(
            {
                **st,
                "start_offset_seconds": round(start_off, 2),
                "end_offset_seconds": round(end_off, 2),
                "pct_start": pct_start,
                "pct_width": pct_width,
                "category": classify_step_category(
                    str(st.get("step_type") or ""),
                    str(st.get("tool_name") or ""),
                    str(st.get("state") or ""),
                ),
                "is_bottleneck": idx in bottleneck_indices,
                "is_duplicate": False,
            }
        )

    return enriched_steps, {
        "waterfall_span_seconds": round(span_seconds, 2),
        "waterfall_timing_mode": timing_mode,
        "sum_step_duration_seconds": round(sum_step_dur, 2),
        "parallelism_ratio": parallelism,
    }


def build_task_waterfall(
    task: dict[str, Any], enriched_turns: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compute turn-level Gantt offsets across a task's full lifecycle."""
    if not enriched_turns:
        return {
            "total_span_seconds": 0.0,
            "active_duration_seconds": 0.0,
            "overhead_seconds": 0.0,
            "turns": [],
        }

    t0 = parse_iso_ts(task.get("started_at")) or parse_iso_ts(
        enriched_turns[0].get("started_at")
    )
    start_dts = [parse_iso_ts(t.get("started_at")) for t in enriched_turns]
    valid_starts = [dt for dt in start_dts if dt is not None]
    spread = (
        (max(valid_starts) - min(valid_starts)).total_seconds()
        if len(valid_starts) >= 2
        else 0.0
    )
    active_duration = sum(
        max(0.0, float(t.get("duration_seconds") or 0.0)) for t in enriched_turns
    )
    use_timestamps = (
        t0 is not None and len(valid_starts) == len(enriched_turns) and spread >= 1.0
    )

    raw_turns: list[tuple[float, float]] = []
    cursor = 0.0
    for idx, turn in enumerate(enriched_turns):
        dur = max(0.0, float(turn.get("duration_seconds") or 0.0))
        if use_timestamps and t0 is not None and start_dts[idx] is not None:
            start_off = max(0.0, (start_dts[idx] - t0).total_seconds())
            fin_dt = parse_iso_ts(turn.get("finished_at"))
            if fin_dt is not None:
                actual_wall = max(0.0, (fin_dt - start_dts[idx]).total_seconds())
                # Guard against historical `--resume` rows whose cumulative duration
                # spans earlier turns in the same conversation.
                if actual_wall >= 1.0 and dur > actual_wall + 5.0:
                    wall_dur = actual_wall
                else:
                    wall_dur = max(dur, actual_wall)
            else:
                wall_dur = dur
            end_off = start_off + wall_dur
        else:
            start_off = cursor
            end_off = start_off + dur
        cursor = max(cursor, end_off)
        raw_turns.append((round(start_off, 2), round(end_off, 2)))

    total_span = max(active_duration, max((e for _, e in raw_turns), default=0.0))
    wf_turns: list[dict[str, Any]] = []
    for idx, turn in enumerate(enriched_turns):
        start_off, end_off = raw_turns[idx]
        span_dur = max(0.0, end_off - start_off)
        if total_span > 0:
            pct_start = round((start_off / total_span) * 100.0, 2)
            pct_width = round((span_dur / total_span) * 100.0, 2)
            if pct_start + pct_width > 100.0:
                pct_width = round(max(0.0, 100.0 - pct_start), 2)
        else:
            pct_start = 0.0
            pct_width = 0.0
        wf_turns.append(
            {
                "id": int(turn["id"]),
                "kind": str(turn.get("kind") or "other"),
                "round": int(turn.get("round") or 1),
                "model_label": str(turn.get("model_label") or ""),
                "status": str(turn.get("status") or ""),
                "duration_seconds": round(float(turn.get("duration_seconds") or 0.0), 2),
                "total_tokens": int(turn.get("total_tokens") or 0),
                "start_offset_seconds": start_off,
                "end_offset_seconds": end_off,
                "pct_start": pct_start,
                "pct_width": pct_width,
            }
        )

    return {
        "total_span_seconds": round(total_span, 2),
        "active_duration_seconds": round(active_duration, 2),
        "overhead_seconds": round(max(0.0, total_span - active_duration), 2),
        "turns": wf_turns,
    }


def build_task_diagnostics(
    task: dict[str, Any],
    enriched_turns: list[dict[str, Any]],
    task_waterfall: dict[str, Any],
) -> dict[str, Any]:
    """Compute token I/O health, rework tax, duplicate calls, input spikes, and findings."""
    inp = int(task.get("input_tokens") or 0)
    out = int(task.get("output_tokens") or 0)
    thinking = int(task.get("thinking_tokens") or 0)
    cache_read = int(task.get("cache_read_tokens") or 0)
    total_tokens = int(task.get("total_tokens") or 0)
    io_breakdown = build_io_breakdown(inp, cache_read, out, thinking, total_tokens)

    first_pass_tokens = sum(
        int(t.get("total_tokens") or 0)
        for t in enriched_turns
        if t.get("kind") == "implement"
        or (t.get("kind") == "review" and int(t.get("round") or 1) == 1)
    )
    rework_tokens = sum(
        int(t.get("total_tokens") or 0)
        for t in enriched_turns
        if t.get("kind") == "fix"
        or (t.get("kind") == "review" and int(t.get("round") or 1) > 1)
    )
    rework = {
        "first_pass_tokens": first_pass_tokens,
        "rework_tokens": rework_tokens,
        "rework_pct": pct(float(rework_tokens), float(first_pass_tokens + rework_tokens)),
        "rounds_used": int(task.get("round") or 1),
    }

    duplicate_tool_calls: list[dict[str, Any]] = []
    input_spikes_all: list[dict[str, Any]] = []
    all_steps: list[dict[str, Any]] = []

    for turn in enriched_turns:
        tid = int(turn["id"])
        tkind = str(turn.get("kind") or "")
        tround = int(turn.get("round") or 1)
        tsteps = turn.get("steps") or []

        # Duplicate tool-call detection within the same turn.
        prev_llm_end = 0.0
        effective_durs: dict[int, float] = {}
        for st_pos, st in enumerate(tsteps):
            dur = float(st.get("duration_seconds") or 0.0)
            if st.get("step_type") == "agent_response":
                end_off = float(st.get("end_offset_seconds") or 0.0)
                if end_off > prev_llm_end:
                    prev_llm_end = end_off
            else:
                start_off = st.get("start_offset_seconds")
                end_off = st.get("end_offset_seconds")
                if (
                    start_off is not None
                    and end_off is not None
                    and float(end_off) > float(start_off)
                    and prev_llm_end > float(start_off)
                ):
                    dur = max(0.0, float(end_off) - prev_llm_end)
                effective_durs[st_pos] = dur

        groups: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
        for st_pos, st in enumerate(tsteps):
            tname = str(st.get("tool_name") or "")
            lbl = str(st.get("label") or "")
            if tname and lbl and tname.lower() not in NON_DUPLICATE_TOOLS:
                groups.setdefault((tname, lbl), []).append((st_pos, st))
        for (tname, lbl), grp in groups.items():
            if len(grp) >= 2:
                for _, dup_step in grp[1:]:
                    dup_step["is_duplicate"] = True
                wasted = round(
                    sum(effective_durs.get(pos, 0.0) for pos, _ in grp[1:]), 2
                )
                duplicate_tool_calls.append(
                    {
                        "turn_id": tid,
                        "turn_kind": tkind,
                        "round": tround,
                        "tool_name": tname,
                        "label": lbl,
                        "count": len(grp),
                        "wasted_duration_seconds": wasted,
                    }
                )

        # Input-spike attribution: map each subsequent LLM turn back to preceding tools.
        preceding_tools: list[dict[str, Any]] = []
        llm_seen = 0
        for st in tsteps:
            all_steps.append(
                {
                    "turn_id": tid,
                    "turn_kind": tkind,
                    "round": tround,
                    "step_index": int(st.get("step_index") or 0),
                    "step_type": str(st.get("step_type") or ""),
                    "tool_name": str(st.get("tool_name") or ""),
                    "label": str(st.get("label") or ""),
                    "duration_seconds": round(float(st.get("duration_seconds") or 0.0), 2),
                    "total_tokens": int(st.get("total_tokens") or 0),
                }
            )
            if st.get("step_type") == "agent_response":
                llm_seen += 1
                st_inp = int(st.get("input_tokens") or 0)
                if llm_seen > 1 and preceding_tools and st_inp > 0:
                    input_spikes_all.append(
                        {
                            "turn_id": tid,
                            "turn_kind": tkind,
                            "round": tround,
                            "step_index": int(st.get("step_index") or 0),
                            "input_tokens": st_inp,
                            "cache_read_tokens": int(st.get("cache_read_tokens") or 0),
                            "preceding_tools": list(preceding_tools),
                        }
                    )
                preceding_tools = []
            elif st.get("tool_name"):
                preceding_tools.append(
                    {
                        "step_index": int(st.get("step_index") or 0),
                        "tool_name": str(st.get("tool_name") or ""),
                        "label": str(st.get("label") or ""),
                        "duration_seconds": round(float(st.get("duration_seconds") or 0.0), 2),
                    }
                )

    duplicate_tool_calls.sort(
        key=lambda d: (d["wasted_duration_seconds"], d["count"]), reverse=True
    )
    large_spikes = [s for s in input_spikes_all if s["input_tokens"] >= 3000]
    spikes_selected = large_spikes if large_spikes else input_spikes_all
    spikes_selected.sort(key=lambda s: s["input_tokens"], reverse=True)
    input_spikes = spikes_selected[:8]

    slowest_turn = None
    if enriched_turns:
        top_t = max(enriched_turns, key=lambda t: float(t.get("duration_seconds") or 0.0))
        slowest_turn = {
            "id": int(top_t["id"]),
            "kind": str(top_t.get("kind") or ""),
            "round": int(top_t.get("round") or 1),
            "duration_seconds": round(float(top_t.get("duration_seconds") or 0.0), 2),
            "pct_duration": float(top_t.get("pct_duration") or 0.0),
            "total_tokens": int(top_t.get("total_tokens") or 0),
        }

    slowest_steps = sorted(
        all_steps,
        key=lambda s: (s["duration_seconds"], s["total_tokens"]),
        reverse=True,
    )[:5]

    bottlenecks = {
        "slowest_turn": slowest_turn,
        "slowest_steps": slowest_steps,
        "wall_clock_seconds": task_waterfall["total_span_seconds"],
        "active_duration_seconds": task_waterfall["active_duration_seconds"],
        "overhead_seconds": task_waterfall["overhead_seconds"],
    }

    recommendations: list[str] = []
    if duplicate_tool_calls:
        extra_calls = sum(d["count"] - 1 for d in duplicate_tool_calls)
        wasted_s = round(sum(d["wasted_duration_seconds"] for d in duplicate_tool_calls), 1)
        top_dup = duplicate_tool_calls[0]
        recommendations.append(
            f"Eliminate {extra_calls} duplicate tool call(s) within turns "
            f"(e.g. {top_dup['tool_name']} `{top_dup['label'][:60]}`), "
            f"saving ~{wasted_s}s and avoiding redundant context re-ingestion."
        )
    if rework["rework_pct"] >= 25.0:
        recommendations.append(
            f"Rework tax is {rework['rework_pct']}% ({rework['rework_tokens']:,} tokens in "
            "fix / multi-round review turns). Tighten worker pre-PR checks so PRs pass round 1."
        )
    if total_tokens >= 10000 and io_breakdown["cache_hit_pct"] < 40.0:
        recommendations.append(
            f"Cache hit rate is {io_breakdown['cache_hit_pct']}%. Keep system/skill prompts "
            "stable and avoid mid-turn context resets."
        )
    if thinking >= 2000 and io_breakdown["thinking_share_of_output_pct"] >= 60.0:
        recommendations.append(
            f"Thinking accounts for {io_breakdown['thinking_share_of_output_pct']}% of "
            f"generated output ({thinking:,} tok). Consider lowering effort on routine tasks."
        )
    if input_spikes and input_spikes[0]["input_tokens"] >= 10000:
        top_sp = input_spikes[0]
        tools_str = ", ".join(
            f"{t['tool_name']}({t['label'][:36]})" for t in top_sp["preceding_tools"][:3]
        )
        recommendations.append(
            f"Large uncached input spike ({top_sp['input_tokens']:,} tok at step "
            f"{top_sp['step_index']}) after {tools_str}. Bound command output or read "
            "targeted line ranges."
        )
    slow_tools = [
        s
        for s in slowest_steps
        if s["step_type"] != "agent_response" and s["duration_seconds"] >= 30.0
    ]
    if slow_tools:
        st0 = slow_tools[0]
        recommendations.append(
            f"Slow tool step ({st0['tool_name']}: {st0['duration_seconds']:.1f}s on "
            f"`{st0['label'][:60]}`). Run targeted checks while iterating and full suite once."
        )

    return {
        "io_breakdown": io_breakdown,
        "rework": rework,
        "duplicate_tool_calls": duplicate_tool_calls,
        "input_spikes": input_spikes,
        "bottlenecks": bottlenecks,
        "recommendations": recommendations,
    }


def aggregate_duplicate_tool_rows(
    rows: list[sqlite3.Row],
) -> tuple[int, float, list[dict[str, Any]]]:
    """Aggregate same-turn repeated `(tool_name, label)` rows across analytics turns."""
    by_turn_key: dict[tuple[int, str, str], list[float]] = {}
    for r in rows:
        tname = str(r["tool_name"])
        if tname.lower() in NON_DUPLICATE_TOOLS:
            continue
        key = (int(r["turn_id"]), tname, str(r["label"]))
        by_turn_key.setdefault(key, []).append(float(r["duration_seconds"] or 0.0))

    extra_total = 0
    wasted_total = 0.0
    agg: dict[tuple[str, str], dict[str, Any]] = {}
    for (_turn_id, tname, lbl), durs in by_turn_key.items():
        if len(durs) < 2:
            continue
        extra = len(durs) - 1
        wasted = sum(durs[1:])
        extra_total += extra
        wasted_total += wasted
        entry = agg.setdefault(
            (tname, lbl),
            {
                "tool_name": tname,
                "label": lbl,
                "extra_calls": 0,
                "affected_turns": 0,
                "wasted_duration_seconds": 0.0,
            },
        )
        entry["extra_calls"] += extra
        entry["affected_turns"] += 1
        entry["wasted_duration_seconds"] += wasted

    top = sorted(
        [
            {
                **item,
                "wasted_duration_seconds": round(item["wasted_duration_seconds"], 2),
            }
            for item in agg.values()
        ],
        key=lambda x: (x["wasted_duration_seconds"], x["extra_calls"]),
        reverse=True,
    )[:8]
    return extra_total, round(wasted_total, 2), top


def _serialize_task_summary_row(r: sqlite3.Row) -> dict[str, Any]:
    return {
        "task_id": int(r["task_id"]),
        "repo_name": str(r["repo_name"]),
        "issue_number": int(r["issue_number"]),
        "issue_title": str(r["issue_title"]),
        "status": str(r["status"]),
        "round": int(r["round"]),
        "started_at": str(r["started_at"]),
        "total_tokens": int(r["total_tokens"]),
        "thinking_tokens": int(r["thinking_tokens"]),
        "total_duration_seconds": round(float(r["total_duration_seconds"]), 1),
    }


def get_task_audit(db: Any, task_id: int) -> dict[str, Any] | None:
    """Return complete spend & duration audit breakdown for a single task."""
    task = db.get_task(task_id)
    if not task:
        return None

    turns = db.list_turns(task_id)
    steps = db.list_turn_steps(task_id)
    steps_by_turn: dict[int, list[dict[str, Any]]] = {}
    for st in steps:
        steps_by_turn.setdefault(int(st["turn_id"]), []).append(st)

    total_tokens = int(task.get("total_tokens") or 0)
    total_duration = float(task.get("total_duration_seconds") or 0.0)

    phase_acc: dict[str, dict[str, Any]] = {}
    enriched_turns: list[dict[str, Any]] = []
    for turn in turns:
        tid = int(turn["id"])
        t_tok = int(turn.get("total_tokens") or 0)
        t_dur = float(turn.get("duration_seconds") or 0.0)
        model_label = turn.get("model") or f"{turn.get('agent_provider') or 'agy'} (default)"
        t_steps = steps_by_turn.get(tid, [])
        for st in t_steps:
            st["pct_turn_tokens"] = pct(float(st.get("total_tokens") or 0), float(t_tok))
            st["pct_turn_duration"] = pct(float(st.get("duration_seconds") or 0), t_dur)

        wf_steps, wf_meta = build_turn_step_waterfall(turn, t_steps)
        enriched = {
            **turn,
            "model_label": model_label,
            "steps": wf_steps,
            "pct_tokens": pct(float(t_tok), float(total_tokens)),
            "pct_duration": pct(t_dur, total_duration),
            **wf_meta,
        }
        enriched_turns.append(enriched)

        kind = str(turn.get("kind") or "other")
        bucket = phase_acc.setdefault(
            kind,
            {
                "kind": kind,
                "turn_count": 0,
                "total_tokens": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "thinking_tokens": 0,
                "cache_read_tokens": 0,
                "total_duration_seconds": 0.0,
            },
        )
        bucket["turn_count"] += 1
        bucket["total_tokens"] += t_tok
        bucket["input_tokens"] += int(turn.get("input_tokens") or 0)
        bucket["output_tokens"] += int(turn.get("output_tokens") or 0)
        bucket["thinking_tokens"] += int(turn.get("thinking_tokens") or 0)
        bucket["cache_read_tokens"] += int(turn.get("cache_read_tokens") or 0)
        bucket["total_duration_seconds"] += t_dur

    by_phase = [
        {
            **b,
            "total_duration_seconds": round(b["total_duration_seconds"], 2),
            "pct_tokens": pct(float(b["total_tokens"]), float(total_tokens)),
            "pct_duration": pct(b["total_duration_seconds"], total_duration),
        }
        for b in phase_acc.values()
    ]

    step_acc: dict[tuple[str, str], dict[str, Any]] = {}
    step_total_tok = sum(int(s.get("total_tokens") or 0) for s in steps)
    step_total_dur = sum(float(s.get("duration_seconds") or 0.0) for s in steps)
    for st in steps:
        stype = str(st.get("step_type") or "")
        tname = str(st.get("tool_name") or "")
        dur = float(st.get("duration_seconds") or 0.0)
        key = (stype, tname)
        sb = step_acc.setdefault(
            key,
            {
                "step_key": f"tool:{tname}" if tname else stype,
                "step_type": stype,
                "tool_name": tname,
                "step_count": 0,
                "total_tokens": 0,
                "thinking_tokens": 0,
                "total_duration_seconds": 0.0,
                "max_duration_seconds": 0.0,
            },
        )
        sb["step_count"] += 1
        sb["total_tokens"] += int(st.get("total_tokens") or 0)
        sb["thinking_tokens"] += int(st.get("thinking_tokens") or 0)
        sb["total_duration_seconds"] += dur
        sb["max_duration_seconds"] = max(sb["max_duration_seconds"], dur)

    by_step_type = sorted(
        [
            {
                **sb,
                "total_duration_seconds": round(sb["total_duration_seconds"], 2),
                "avg_duration_seconds": round(
                    sb["total_duration_seconds"] / sb["step_count"], 2
                )
                if sb["step_count"] > 0
                else 0.0,
                "max_duration_seconds": round(sb["max_duration_seconds"], 2),
                "pct_tokens": pct(float(sb["total_tokens"]), float(step_total_tok)),
                "pct_duration": pct(sb["total_duration_seconds"], step_total_dur),
            }
            for sb in step_acc.values()
        ],
        key=lambda x: (x["total_duration_seconds"], x["total_tokens"]),
        reverse=True,
    )

    task_waterfall = build_task_waterfall(task, enriched_turns)
    diagnostics = build_task_diagnostics(task, enriched_turns, task_waterfall)
    if not task.get("stage") and steps:
        task["progress"] = build_task_progress(task, steps=steps)

    return {
        "task": task,
        "turns": enriched_turns,
        "messages": db.list_task_messages(task_id),
        "by_phase": by_phase,
        "by_step_type": by_step_type,
        "task_waterfall": task_waterfall,
        "diagnostics": diagnostics,
        "escalation": analyze_escalation(task, turns=enriched_turns),
    }


def get_analytics(
    db: Any,
    *,
    repo_id: int | None = None,
    model: str | None = None,
    days: int | None = 30,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Return multi-dimensional spend & duration analytics."""
    ref_now = now or datetime.now(UTC)
    where_sql, params = analytics_where(
        repo_id=repo_id, model=model, days=days, now=ref_now
    )
    model_expr = model_sql_expr("tu")

    with db.connect() as conn:
        conn.execute("BEGIN")
        model_rows = conn.execute(
            f"""
            SELECT DISTINCT {model_expr} AS model_label
            FROM turns tu
            ORDER BY model_label ASC
            """
        ).fetchall()

        summary_row = conn.execute(
            f"""
            SELECT
                COUNT(DISTINCT t.id) AS total_tasks,
                COUNT(DISTINCT CASE WHEN t.status = 'approved' THEN t.id END) AS approved_count,
                COUNT(
                    DISTINCT CASE WHEN t.status = 'approved' AND t.round = 1 THEN t.id END
                ) AS first_pass_approved_count,
                COUNT(tu.id) AS total_turns,
                COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
                COALESCE(SUM(tu.output_tokens), 0) AS output_tokens,
                COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
                COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
                COALESCE(
                    SUM(
                        CASE WHEN tu.kind = 'implement'
                            OR (tu.kind = 'review' AND tu.round = 1)
                        THEN tu.total_tokens ELSE 0 END
                    ),
                    0
                ) AS first_pass_tokens,
                COALESCE(
                    SUM(
                        CASE WHEN tu.kind = 'fix'
                            OR (tu.kind = 'review' AND tu.round > 1)
                        THEN tu.total_tokens ELSE 0 END
                    ),
                    0
                ) AS rework_tokens,
                COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
            FROM turns tu
            JOIN tasks t ON t.id = tu.task_id
            {where_sql}
            """,
            params,
        ).fetchone()

        step_count_row = conn.execute(
            f"""
            SELECT COUNT(ts.id) AS total_steps
            FROM turn_steps ts
            JOIN turns tu ON tu.id = ts.turn_id
            JOIN tasks t ON t.id = ts.task_id
            {where_sql}
            """,
            params,
        ).fetchone()

        phase_rows = conn.execute(
            f"""
            SELECT
                tu.kind AS kind,
                COUNT(tu.id) AS turn_count,
                COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
                COALESCE(SUM(tu.output_tokens), 0) AS output_tokens,
                COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
                COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
                COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
            FROM turns tu
            JOIN tasks t ON t.id = tu.task_id
            {where_sql}
            GROUP BY tu.kind
            ORDER BY total_tokens DESC, total_duration_seconds DESC
            """,
            params,
        ).fetchall()

        step_type_rows = conn.execute(
            f"""
            SELECT
                ts.step_type AS step_type,
                ts.tool_name AS tool_name,
                COUNT(ts.id) AS step_count,
                COALESCE(SUM(ts.total_tokens), 0) AS total_tokens,
                COALESCE(SUM(ts.thinking_tokens), 0) AS thinking_tokens,
                COALESCE(SUM(ts.duration_seconds), 0.0) AS total_duration_seconds,
                COALESCE(AVG(ts.duration_seconds), 0.0) AS avg_duration_seconds,
                COALESCE(MAX(ts.duration_seconds), 0.0) AS max_duration_seconds
            FROM turn_steps ts
            JOIN turns tu ON tu.id = ts.turn_id
            JOIN tasks t ON t.id = ts.task_id
            {where_sql}
            GROUP BY ts.step_type, ts.tool_name
            ORDER BY total_duration_seconds DESC, total_tokens DESC
            """,
            params,
        ).fetchall()

        repo_rows = conn.execute(
            f"""
            SELECT
                r.id AS repo_id,
                r.name AS repo_name,
                COUNT(DISTINCT t.id) AS task_count,
                COUNT(DISTINCT CASE WHEN t.status = 'approved' THEN t.id END) AS approved_count,
                COUNT(tu.id) AS turn_count,
                COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
                COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
                COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
            FROM turns tu
            JOIN tasks t ON t.id = tu.task_id
            JOIN repos r ON r.id = t.repo_id
            {where_sql}
            GROUP BY r.id
            ORDER BY total_tokens DESC, total_duration_seconds DESC
            """,
            params,
        ).fetchall()

        by_model_rows = conn.execute(
            f"""
            SELECT
                {model_expr} AS model_label,
                tu.agent_provider AS agent_provider,
                COUNT(tu.id) AS turn_count,
                COUNT(DISTINCT t.id) AS task_count,
                COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
                COALESCE(SUM(tu.output_tokens), 0) AS output_tokens,
                COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
                COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
                COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
            FROM turns tu
            JOIN tasks t ON t.id = tu.task_id
            {where_sql}
            GROUP BY model_label, tu.agent_provider
            ORDER BY total_tokens DESC, total_duration_seconds DESC
            """,
            params,
        ).fetchall()

        over_time_rows = conn.execute(
            f"""
            SELECT
                substr(tu.started_at, 1, 10) AS date,
                COUNT(tu.id) AS turn_count,
                COUNT(DISTINCT t.id) AS task_count,
                COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
                COALESCE(SUM(tu.output_tokens), 0) AS output_tokens,
                COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
                COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
                COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
            FROM turns tu
            JOIN tasks t ON t.id = tu.task_id
            {where_sql}
            GROUP BY date
            ORDER BY date ASC
            """,
            params,
        ).fetchall()

        heaviest_task_rows = conn.execute(
            f"""
            SELECT
                t.id AS task_id,
                r.name AS repo_name,
                t.issue_number AS issue_number,
                t.issue_title AS issue_title,
                t.status AS status,
                t.round AS round,
                t.started_at AS started_at,
                COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
                COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
            FROM turns tu
            JOIN tasks t ON t.id = tu.task_id
            JOIN repos r ON r.id = t.repo_id
            {where_sql}
            GROUP BY t.id
            ORDER BY total_tokens DESC, total_duration_seconds DESC
            LIMIT 15
            """,
            params,
        ).fetchall()

        slowest_task_rows = conn.execute(
            f"""
            SELECT
                t.id AS task_id,
                r.name AS repo_name,
                t.issue_number AS issue_number,
                t.issue_title AS issue_title,
                t.status AS status,
                t.round AS round,
                t.started_at AS started_at,
                COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
                COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
            FROM turns tu
            JOIN tasks t ON t.id = tu.task_id
            JOIN repos r ON r.id = t.repo_id
            {where_sql}
            GROUP BY t.id
            ORDER BY total_duration_seconds DESC, total_tokens DESC
            LIMIT 15
            """,
            params,
        ).fetchall()

        tool_step_where = (
            f"{where_sql} AND ts.tool_name != '' AND ts.label != ''"
            if where_sql
            else "WHERE ts.tool_name != '' AND ts.label != ''"
        )
        tool_step_rows = conn.execute(
            f"""
            SELECT
                ts.turn_id AS turn_id,
                ts.tool_name AS tool_name,
                ts.label AS label,
                ts.duration_seconds AS duration_seconds
            FROM turn_steps ts
            JOIN turns tu ON tu.id = ts.turn_id
            JOIN tasks t ON t.id = ts.task_id
            {tool_step_where}
            ORDER BY ts.turn_id ASC, ts.step_index ASC
            """,
            params,
        ).fetchall()

        slowest_step_rows = conn.execute(
            f"""
            SELECT
                ts.id AS step_id,
                ts.task_id AS task_id,
                r.name AS repo_name,
                t.issue_number AS issue_number,
                tu.kind AS turn_kind,
                tu.round AS round,
                {model_expr} AS model_label,
                ts.step_index AS step_index,
                ts.step_type AS step_type,
                ts.tool_name AS tool_name,
                ts.label AS label,
                ts.duration_seconds AS duration_seconds,
                ts.total_tokens AS total_tokens,
                ts.thinking_tokens AS thinking_tokens,
                ts.recorded_at AS recorded_at
            FROM turn_steps ts
            JOIN turns tu ON tu.id = ts.turn_id
            JOIN tasks t ON t.id = ts.task_id
            JOIN repos r ON r.id = t.repo_id
            {where_sql}
            ORDER BY ts.duration_seconds DESC, ts.total_tokens DESC
            LIMIT 15
            """,
            params,
        ).fetchall()

        total_tasks = int(summary_row["total_tasks"] or 0)
        approved_count = int(summary_row["approved_count"] or 0)
        first_pass_approved = int(summary_row["first_pass_approved_count"] or 0)
        total_tokens = int(summary_row["total_tokens"] or 0)
        total_duration = float(summary_row["total_duration_seconds"] or 0.0)
        inp = int(summary_row["input_tokens"] or 0)
        out = int(summary_row["output_tokens"] or 0)
        thinking = int(summary_row["thinking_tokens"] or 0)
        cache_read = int(summary_row["cache_read_tokens"] or 0)
        first_pass_tokens = int(summary_row["first_pass_tokens"] or 0)
        rework_tokens = int(summary_row["rework_tokens"] or 0)

        io_breakdown = build_io_breakdown(inp, cache_read, out, thinking, total_tokens)
        dup_count, dup_wasted, top_repeated_tools = aggregate_duplicate_tool_rows(
            tool_step_rows
        )

        step_sum_tok = sum(int(r["total_tokens"] or 0) for r in step_type_rows)
        step_sum_dur = sum(float(r["total_duration_seconds"] or 0.0) for r in step_type_rows)

        result = {
            "filters": {"repo_id": repo_id, "model": model or "", "days": days or 0},
            "available_models": [str(r["model_label"]) for r in model_rows],
            "summary": {
                "total_tasks": total_tasks,
                "approved_count": approved_count,
                "total_turns": int(summary_row["total_turns"] or 0),
                "total_steps": int(step_count_row["total_steps"] or 0),
                "input_tokens": inp,
                "output_tokens": out,
                "thinking_tokens": thinking,
                "cache_read_tokens": cache_read,
                "total_tokens": total_tokens,
                "cache_hit_pct": io_breakdown["cache_hit_pct"],
                "total_duration_seconds": round(total_duration, 1),
                "avg_task_tokens": round(total_tokens / total_tasks) if total_tasks > 0 else 0,
                "avg_task_duration_seconds": round(total_duration / total_tasks, 1)
                if total_tasks > 0
                else 0.0,
            },
            "token_io": {
                "pct_input": io_breakdown["pct_input"],
                "pct_cache_read": io_breakdown["pct_cache_read"],
                "pct_output": io_breakdown["pct_output"],
                "pct_thinking": io_breakdown["pct_thinking"],
                "thinking_share_of_output_pct": io_breakdown["thinking_share_of_output_pct"],
                "first_pass_tokens": first_pass_tokens,
                "rework_tokens": rework_tokens,
                "rework_pct": pct(
                    float(rework_tokens), float(first_pass_tokens + rework_tokens)
                ),
                "first_pass_approval_rate_pct": pct(
                    float(first_pass_approved), float(approved_count)
                ),
                "duplicate_tool_call_count": dup_count,
                "duplicate_tool_wasted_seconds": dup_wasted,
                "top_repeated_tools": top_repeated_tools,
            },
            "by_phase": [
                {
                    "kind": r["kind"],
                    "turn_count": int(r["turn_count"]),
                    "input_tokens": int(r["input_tokens"]),
                    "output_tokens": int(r["output_tokens"]),
                    "thinking_tokens": int(r["thinking_tokens"]),
                    "cache_read_tokens": int(r["cache_read_tokens"]),
                    "total_tokens": int(r["total_tokens"]),
                    "total_duration_seconds": round(float(r["total_duration_seconds"]), 1),
                    "avg_tokens": round(int(r["total_tokens"]) / int(r["turn_count"]))
                    if int(r["turn_count"]) > 0
                    else 0,
                    "avg_duration_seconds": round(
                        float(r["total_duration_seconds"]) / int(r["turn_count"]), 1
                    )
                    if int(r["turn_count"]) > 0
                    else 0.0,
                    "pct_tokens": pct(float(r["total_tokens"]), float(total_tokens)),
                    "pct_duration": pct(
                        float(r["total_duration_seconds"]), total_duration
                    ),
                }
                for r in phase_rows
            ],
            "by_step_type": [
                {
                    "step_key": f"tool:{r['tool_name']}"
                    if r["tool_name"]
                    else str(r["step_type"]),
                    "step_type": str(r["step_type"]),
                    "tool_name": str(r["tool_name"]),
                    "step_count": int(r["step_count"]),
                    "total_tokens": int(r["total_tokens"]),
                    "thinking_tokens": int(r["thinking_tokens"]),
                    "total_duration_seconds": round(float(r["total_duration_seconds"]), 2),
                    "avg_duration_seconds": round(float(r["avg_duration_seconds"]), 2),
                    "max_duration_seconds": round(float(r["max_duration_seconds"]), 2),
                    "pct_tokens": pct(float(r["total_tokens"]), float(step_sum_tok)),
                    "pct_duration": pct(float(r["total_duration_seconds"]), step_sum_dur),
                }
                for r in step_type_rows
            ],
            "by_repo": [
                {
                    "repo_id": int(r["repo_id"]),
                    "repo_name": str(r["repo_name"]),
                    "task_count": int(r["task_count"]),
                    "approved_count": int(r["approved_count"]),
                    "turn_count": int(r["turn_count"]),
                    "total_tokens": int(r["total_tokens"]),
                    "thinking_tokens": int(r["thinking_tokens"]),
                    "cache_read_tokens": int(r["cache_read_tokens"]),
                    "total_duration_seconds": round(float(r["total_duration_seconds"]), 1),
                    "avg_task_tokens": round(int(r["total_tokens"]) / int(r["task_count"]))
                    if int(r["task_count"]) > 0
                    else 0,
                    "avg_task_duration_seconds": round(
                        float(r["total_duration_seconds"]) / int(r["task_count"]), 1
                    )
                    if int(r["task_count"]) > 0
                    else 0.0,
                }
                for r in repo_rows
            ],
            "by_model": [
                {
                    "model": str(r["model_label"]),
                    "agent_provider": str(r["agent_provider"]),
                    "turn_count": int(r["turn_count"]),
                    "task_count": int(r["task_count"]),
                    "input_tokens": int(r["input_tokens"]),
                    "output_tokens": int(r["output_tokens"]),
                    "thinking_tokens": int(r["thinking_tokens"]),
                    "cache_read_tokens": int(r["cache_read_tokens"]),
                    "total_tokens": int(r["total_tokens"]),
                    "cache_hit_pct": pct(
                        float(r["cache_read_tokens"]),
                        float(int(r["input_tokens"]) + int(r["cache_read_tokens"])),
                    ),
                    "total_duration_seconds": round(float(r["total_duration_seconds"]), 1),
                    "avg_turn_tokens": round(int(r["total_tokens"]) / int(r["turn_count"]))
                    if int(r["turn_count"]) > 0
                    else 0,
                    "avg_turn_duration_seconds": round(
                        float(r["total_duration_seconds"]) / int(r["turn_count"]), 1
                    )
                    if int(r["turn_count"]) > 0
                    else 0.0,
                    "tokens_per_second": round(
                        int(r["total_tokens"]) / float(r["total_duration_seconds"]), 1
                    )
                    if float(r["total_duration_seconds"]) > 0
                    else 0.0,
                }
                for r in by_model_rows
            ],
            "over_time": [
                {
                    "date": str(r["date"]),
                    "turn_count": int(r["turn_count"]),
                    "task_count": int(r["task_count"]),
                    "input_tokens": int(r["input_tokens"]),
                    "output_tokens": int(r["output_tokens"]),
                    "thinking_tokens": int(r["thinking_tokens"]),
                    "cache_read_tokens": int(r["cache_read_tokens"]),
                    "total_tokens": int(r["total_tokens"]),
                    "total_duration_seconds": round(float(r["total_duration_seconds"]), 1),
                }
                for r in over_time_rows
            ],
            "heaviest_tasks": [
                _serialize_task_summary_row(r) for r in heaviest_task_rows
            ],
            "slowest_tasks": [
                _serialize_task_summary_row(r) for r in slowest_task_rows
            ],
            "slowest_steps": [
                {
                    "step_id": int(r["step_id"]),
                    "task_id": int(r["task_id"]),
                    "repo_name": str(r["repo_name"]),
                    "issue_number": int(r["issue_number"]),
                    "turn_kind": str(r["turn_kind"]),
                    "round": int(r["round"]),
                    "model": str(r["model_label"]),
                    "step_index": int(r["step_index"]),
                    "step_type": str(r["step_type"]),
                    "tool_name": str(r["tool_name"]),
                    "label": str(r["label"]),
                    "duration_seconds": round(float(r["duration_seconds"]), 2),
                    "total_tokens": int(r["total_tokens"]),
                    "thinking_tokens": int(r["thinking_tokens"]),
                    "recorded_at": str(r["recorded_at"]),
                }
                for r in slowest_step_rows
            ],
        }
        return enrich_analytics(
            conn,
            result,
            repo_id=repo_id,
            model=model,
            days=days,
            now=ref_now,
            where_sql=where_sql,
            params=params,
        )


def export_audit_rows(
    db: Any,
    *,
    scope: str = "steps",
    repo_id: int | None = None,
    model: str | None = None,
    days: int | None = None,
    task_id: int | None = None,
) -> list[dict[str, Any]]:
    """Return flat auditable rows (`steps` or `turns`) for CSV/JSON export."""
    where_sql, params = analytics_where(
        repo_id=repo_id, model=model, days=days, task_id=task_id
    )
    model_expr = model_sql_expr("tu")

    with db.connect() as conn:
        if scope == "turns":
            rows = conn.execute(
                f"""
                SELECT
                    t.id AS task_id,
                    r.name AS repo_name,
                    t.issue_number AS issue_number,
                    t.status AS task_status,
                    tu.id AS turn_id,
                    tu.kind AS turn_kind,
                    tu.round AS round,
                    tu.agent_provider AS agent_provider,
                    {model_expr} AS model,
                    tu.status AS status,
                    tu.verdict AS verdict,
                    tu.duration_seconds AS duration_seconds,
                    tu.input_tokens AS input_tokens,
                    tu.output_tokens AS output_tokens,
                    tu.thinking_tokens AS thinking_tokens,
                    tu.cache_read_tokens AS cache_read_tokens,
                    tu.total_tokens AS total_tokens,
                    tu.num_turns AS num_turns,
                    tu.started_at AS started_at,
                    tu.finished_at AS finished_at
                FROM turns tu
                JOIN tasks t ON t.id = tu.task_id
                JOIN repos r ON r.id = t.repo_id
                {where_sql}
                ORDER BY tu.id ASC
                """,
                params,
            ).fetchall()
            return [dict(r) for r in rows]

        rows = conn.execute(
            f"""
            SELECT
                t.id AS task_id,
                r.name AS repo_name,
                t.issue_number AS issue_number,
                t.status AS task_status,
                tu.id AS turn_id,
                tu.kind AS turn_kind,
                tu.round AS round,
                tu.agent_provider AS agent_provider,
                {model_expr} AS model,
                ts.step_index AS step_index,
                ts.step_type AS step_type,
                ts.tool_name AS tool_name,
                ts.label AS label,
                ts.state AS state,
                ts.duration_seconds AS duration_seconds,
                ts.start_offset_seconds AS start_offset_seconds,
                ts.input_tokens AS input_tokens,
                ts.output_tokens AS output_tokens,
                ts.thinking_tokens AS thinking_tokens,
                ts.cache_read_tokens AS cache_read_tokens,
                ts.total_tokens AS total_tokens,
                ts.recorded_at AS recorded_at
            FROM turn_steps ts
            JOIN turns tu ON tu.id = ts.turn_id
            JOIN tasks t ON t.id = ts.task_id
            JOIN repos r ON r.id = t.repo_id
            {where_sql}
            ORDER BY tu.id ASC, ts.step_index ASC
            """,
            params,
        ).fetchall()
        return [dict(r) for r in rows]


def format_task_optimization_report(audit: dict[str, Any]) -> str:
    """Format a Markdown optimization brief for a single task audit."""
    task = audit["task"]
    diag = audit["diagnostics"]
    io = diag["io_breakdown"]
    rework = diag["rework"]
    bn = diag["bottlenecks"]

    lines: list[str] = [
        f"# ATC Task Optimization Brief — Task #{task['id']} "
        f"({task['repo_name']}#{task['issue_number']})",
        f"- **Title**: {task.get('issue_title') or '-'}",
        f"- **Status**: `{task['status']}` · **Rounds**: {rework['rounds_used']} / "
        f"{task.get('max_rounds', 3)} · **Model**: "
        f"{audit['turns'][0]['model_label'] if audit['turns'] else 'n/a'}",
        "",
        "## Token I/O & Rework",
        f"- **Total Tokens**: {io['total_tokens']:,} "
        f"(Input {io['input_tokens']:,} · Output {io['output_tokens']:,} · "
        f"Thinking {io['thinking_tokens']:,} · Cache Read {io['cache_read_tokens']:,})",
        f"- **Cache Hit %**: {io['cache_hit_pct']}% · "
        f"**Thinking Share of Output**: {io['thinking_share_of_output_pct']}%",
        f"- **Rework Tax**: {rework['rework_pct']}% ({rework['rework_tokens']:,} tokens in "
        f"fix / extra-review turns vs {rework['first_pass_tokens']:,} first-pass)",
        "",
        "## Execution Bottlenecks",
        f"- **Wall-Clock Span**: {bn['wall_clock_seconds']:.1f}s "
        f"(Active turns: {bn['active_duration_seconds']:.1f}s · "
        f"Overhead/gaps: {bn['overhead_seconds']:.1f}s)",
    ]
    if bn.get("slowest_turn"):
        st = bn["slowest_turn"]
        lines.append(
            f"- **Slowest Turn**: #{st['id']} `{st['kind']}` r{st['round']} — "
            f"{st['duration_seconds']:.1f}s ({st['pct_duration']}% of task), "
            f"{st['total_tokens']:,} tok"
        )
    if bn.get("slowest_steps"):
        lines.append("- **Slowest Steps**:")
        for s in bn["slowest_steps"]:
            kind = s["tool_name"] or s["step_type"]
            lines.append(
                f"  - Turn #{s['turn_id']} (`{s['turn_kind']}` r{s['round']}) "
                f"step {s['step_index']} `{kind}`: {s['duration_seconds']:.2f}s "
                f"({s['total_tokens']:,} tok) — `{s['label'][:90]}`"
            )
    if diag["duplicate_tool_calls"]:
        lines.extend(["", "## Duplicate Tool Calls (Same Turn)"])
        for d in diag["duplicate_tool_calls"][:10]:
            lines.append(
                f"- Turn #{d['turn_id']} (`{d['turn_kind']}` r{d['round']}): "
                f"`{d['tool_name']}` ×{d['count']} (~{d['wasted_duration_seconds']:.2f}s "
                f"wasted) — `{d['label'][:80]}`"
            )
    if diag["input_spikes"]:
        lines.extend(["", "## Large Input Spikes"])
        for sp in diag["input_spikes"][:6]:
            tools = ", ".join(
                f"{t['tool_name']}({t['label'][:35]})" for t in sp["preceding_tools"][:4]
            )
            lines.append(
                f"- Turn #{sp['turn_id']} step {sp['step_index']}: "
                f"{sp['input_tokens']:,} uncached input tok "
                f"(cache read {sp['cache_read_tokens']:,}) after: {tools}"
            )
    if diag["recommendations"]:
        lines.extend(["", "## Findings & Next Actions"])
        for rec in diag["recommendations"]:
            lines.append(f"- {rec}")
    return "\n".join(lines) + "\n"


def format_analytics_optimization_report(analytics: dict[str, Any]) -> str:
    """Format a Markdown optimization brief for an analytics window."""
    f = analytics["filters"]
    s = analytics["summary"]
    io = analytics["token_io"]
    days_label = f"last {f['days']}d" if f["days"] else "all time"
    lines: list[str] = [
        f"# ATC Token I/O & Bottleneck Optimization Brief ({days_label})",
        f"- **Filters**: repo_id={f['repo_id'] or 'all'}, model={f['model'] or 'all'}",
        f"- **Tasks**: {s['total_tasks']} ({s['approved_count']} approved · "
        f"{io['first_pass_approval_rate_pct']}% first-pass approval) · "
        f"{s['total_turns']} turns · {s['total_steps']} steps",
        f"- **Spend & Time**: {s['total_tokens']:,} total tok "
        f"(avg {s['avg_task_tokens']:,}/task) · {s['total_duration_seconds']:.1f}s "
        f"(avg {s['avg_task_duration_seconds']:.1f}s/task)",
        "",
        "## Token I/O Health",
        f"- **Composition**: Input {io['pct_input']}% ({s['input_tokens']:,}) · "
        f"Cache Read {io['pct_cache_read']}% ({s['cache_read_tokens']:,}) · "
        f"Output {io['pct_output']}% ({s['output_tokens']:,}) · "
        f"Thinking {io['pct_thinking']}% ({s['thinking_tokens']:,})",
        f"- **Cache Hit %**: {s['cache_hit_pct']}% · "
        f"**Thinking Share of Output**: {io['thinking_share_of_output_pct']}%",
        f"- **Rework Tax**: {io['rework_pct']}% ({io['rework_tokens']:,} rework tok vs "
        f"{io['first_pass_tokens']:,} first-pass tok)",
        f"- **Same-Turn Duplicate Tool Calls**: {io['duplicate_tool_call_count']} extra "
        f"call(s) (~{io['duplicate_tool_wasted_seconds']:.1f}s wasted)",
    ]
    if analytics.get("by_phase"):
        lines.extend(["", "## By Phase"])
        for p in analytics["by_phase"]:
            lines.append(
                f"- `{p['kind']}` ({p['turn_count']} turns): {p['total_tokens']:,} tok "
                f"({p['pct_tokens']}%) · {p['total_duration_seconds']:.1f}s "
                f"({p['pct_duration']}%)"
            )
    if analytics.get("slowest_tasks"):
        lines.extend(["", "## Slowest Tasks"])
        for t in analytics["slowest_tasks"][:5]:
            lines.append(
                f"- Task #{t['task_id']} ({t['repo_name']}#{t['issue_number']}, "
                f"`{t['status']}`, r{t['round']}): {t['total_duration_seconds']:.1f}s · "
                f"{t['total_tokens']:,} tok"
            )
    if analytics.get("slowest_steps"):
        lines.extend(["", "## Slowest Individual Steps"])
        for st in analytics["slowest_steps"][:8]:
            kind = st["tool_name"] or st["step_type"]
            lines.append(
                f"- {st['repo_name']}#{st['issue_number']} `{st['turn_kind']}` r{st['round']} "
                f"`{kind}`: {st['duration_seconds']:.2f}s ({st['total_tokens']:,} tok) — "
                f"`{st['label'][:80]}`"
            )
    if io.get("top_repeated_tools"):
        lines.extend(["", "## Top Repeated Tool Calls (Same Turn)"])
        for rt in io["top_repeated_tools"][:8]:
            lines.append(
                f"- `{rt['tool_name']}`: {rt['extra_calls']} extra call(s) across "
                f"{rt['affected_turns']} turn(s) (~{rt['wasted_duration_seconds']:.1f}s) — "
                f"`{rt['label'][:80]}`"
            )
    lines.extend(format_analytics_sections(analytics))
    return "\n".join(lines) + "\n"


def build_optimization_report(
    db: Any,
    *,
    repo_id: int | None = None,
    model: str | None = None,
    days: int | None = 30,
    task_id: int | None = None,
) -> str | None:
    """Render a concise Markdown optimization brief for a single task or analytics window."""
    if task_id is not None:
        audit = db.get_task_audit(task_id)
        if not audit:
            return None
        return format_task_optimization_report(audit)
    analytics = db.get_analytics(repo_id=repo_id, model=model, days=days)
    return format_analytics_optimization_report(analytics)


def get_kpi_stats(db: Any) -> dict[str, Any]:
    """Return overall task counts, token totals, cache hit rate, and per-repo breakdown."""
    with db.connect() as conn:
        task_counts = conn.execute(
            """
            SELECT
                COUNT(*) AS total_tasks,
                SUM(CASE WHEN status = 'approved' THEN 1 ELSE 0 END) AS approved_count,
                SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done_count,
                SUM(CASE WHEN status = 'needs_human' THEN 1 ELSE 0 END) AS needs_human_count,
                SUM(
                    CASE WHEN status IN ('awaiting_input', 'awaiting_approval')
                    THEN 1 ELSE 0 END
                ) AS awaiting_human_count,
                SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed_count,
                SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_count,
                SUM(
                    CASE WHEN status IN (
                        'queued', 'implementing', 'reviewing', 'fixing', 'waiting_quota'
                    ) THEN 1 ELSE 0 END
                ) AS active_count,
                AVG(CASE WHEN status = 'approved' THEN round END) AS avg_rounds_approved
            FROM tasks
            """
        ).fetchone()

        token_totals = conn.execute(
            """
            SELECT
                COUNT(*) AS total_turns,
                COALESCE(SUM(input_tokens), 0) AS input_tokens,
                COALESCE(SUM(output_tokens), 0) AS output_tokens,
                COALESCE(SUM(thinking_tokens), 0) AS thinking_tokens,
                COALESCE(SUM(cache_read_tokens), 0) AS cache_read_tokens,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(
                    SUM(
                        CASE WHEN kind = 'implement' OR (kind = 'review' AND round = 1)
                        THEN total_tokens ELSE 0 END
                    ),
                    0
                ) AS first_pass_tokens,
                COALESCE(
                    SUM(
                        CASE WHEN kind = 'fix' OR (kind = 'review' AND round > 1)
                        THEN total_tokens ELSE 0 END
                    ),
                    0
                ) AS rework_tokens,
                COALESCE(SUM(duration_seconds), 0.0) AS duration_seconds
            FROM turns
            """
        ).fetchone()

        per_repo_rows = conn.execute(
            """
            SELECT
                r.id AS repo_id,
                r.name AS repo_name,
                COUNT(DISTINCT t.id) AS total_tasks,
                SUM(CASE WHEN t.status = 'approved' THEN 1 ELSE 0 END) AS approved_count,
                COALESCE(SUM(tu.total_tokens), 0) AS total_tokens
            FROM repos r
            LEFT JOIN tasks t ON t.repo_id = r.id
            LEFT JOIN turns tu ON tu.task_id = t.id
            GROUP BY r.id
            ORDER BY r.id ASC
            """
        ).fetchall()

    inp = int(token_totals["input_tokens"] or 0)
    cache_read = int(token_totals["cache_read_tokens"] or 0)
    cache_denom = inp + cache_read
    cache_hit_pct = pct(float(cache_read), float(cache_denom))
    total_tasks = int(task_counts["total_tasks"] or 0)
    total_tokens = int(token_totals["total_tokens"] or 0)
    first_pass_tokens = int(token_totals["first_pass_tokens"] or 0)
    rework_tokens = int(token_totals["rework_tokens"] or 0)
    rework_denom = first_pass_tokens + rework_tokens
    rework_pct = pct(float(rework_tokens), float(rework_denom))

    return {
        "total_tasks": total_tasks,
        "approved_count": int(task_counts["approved_count"] or 0),
        "done_count": int(task_counts["done_count"] or 0),
        "needs_human_count": int(task_counts["needs_human_count"] or 0),
        "awaiting_human_count": int(task_counts["awaiting_human_count"] or 0),
        "failed_count": int(task_counts["failed_count"] or 0),
        "cancelled_count": int(task_counts["cancelled_count"] or 0),
        "active_count": int(task_counts["active_count"] or 0),
        "avg_rounds_approved": (
            round(float(task_counts["avg_rounds_approved"]), 2)
            if task_counts["avg_rounds_approved"] is not None
            else 0.0
        ),
        "total_turns": int(token_totals["total_turns"] or 0),
        "input_tokens": inp,
        "output_tokens": int(token_totals["output_tokens"] or 0),
        "thinking_tokens": int(token_totals["thinking_tokens"] or 0),
        "cache_read_tokens": cache_read,
        "total_tokens": total_tokens,
        "avg_task_tokens": round(total_tokens / total_tasks) if total_tasks > 0 else 0,
        "rework_tokens": rework_tokens,
        "rework_pct": rework_pct,
        "cache_hit_pct": cache_hit_pct,
        "duration_seconds": round(float(token_totals["duration_seconds"] or 0.0), 1),
        "per_repo": [
            {
                "repo_id": int(r["repo_id"]),
                "repo_name": r["repo_name"],
                "total_tasks": int(r["total_tasks"] or 0),
                "approved_count": int(r["approved_count"] or 0),
                "total_tokens": int(r["total_tokens"] or 0),
            }
            for r in per_repo_rows
        ],
    }
