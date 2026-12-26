"""Task-composition profiling, rework attribution, and cross-run analytics comparisons."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any

from atc.turn_diagnostics import FAILED_STEP_STATES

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
    phase_cats: dict[str, dict[str, dict[str, Any]]] = {}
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

        pc = phase_cats.setdefault(kind, {}).setdefault(
            cat, {"step_count": 0, "duration_seconds": 0.0}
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

    phase_tool_matrix: list[dict[str, Any]] = []
    for r in phase_rows:
        kind = str(r["kind"])
        p_turns = int(r["turn_count"] or 0)
        p_tasks = int(r["task_count"] or 0)
        p_tok = int(r["total_tokens"] or 0)
        p_dur = float(r["total_duration_seconds"] or 0.0)
        p_steps = phase_step_counts.get(kind, 0)
        p_step_dur = phase_step_durs.get(kind, 0.0)

        categories = sorted(
            [
                {
                    "category": cat,
                    "label": STEP_CATEGORY_LABELS[cat],
                    "step_count": vals["step_count"],
                    "duration_seconds": round(vals["duration_seconds"], 2),
                    "pct_phase_duration": pct(vals["duration_seconds"], p_step_dur),
                }
                for cat, vals in phase_cats.get(kind, {}).items()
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
    llm_dur = cat_acc.get("llm", {}).get("total_duration_seconds", 0.0)
    tool_dur = max(0.0, step_dur_sum - llm_dur)

    return {
        "by_step_category": by_step_category,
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

    return {
        "total_rework_turns": len(rework_rows),
        "total_rework_tasks": len(task_ids),
        "total_rework_tokens": total_rework_tokens,
        "total_rework_duration_seconds": round(total_rework_duration, 1),
        "causes": causes,
        "recent_rework_tasks": recent_rework_tasks,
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

    repo_eff, model_eff = compute_repo_and_model_efficiency(conn, where_sql, params)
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
        r.update(repo_eff.get(int(r["repo_id"]), default_repo_eff))
    for m in base.get("by_model", []):
        m.update(model_eff.get((str(m["model"]), str(m["agent_provider"])), default_model_eff))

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
    """Render Markdown sections for task composition, period trends, and rework causes."""
    lines: list[str] = []
    comp = analytics.get("composition") or {}
    cats = comp.get("by_step_category") or []
    tc = comp.get("turn_composition") or {}
    if cats:
        lines.extend(["", "## Task Composition"])
        lines.append(
            f"- **Time Split**: LLM {tc['llm_duration_pct']}% ({tc['llm_duration_seconds']:.1f}s) "
            f"· Tools {tc['tool_duration_pct']}% ({tc['tool_duration_seconds']:.1f}s) "
            f"· Avg {tc['avg_turns_per_task']} turns/task · {tc['avg_steps_per_turn']} steps/turn"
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
