"""Deterministic autonomy metrics, orthogonal step profiling, pairings, and bottleneck insights."""

from __future__ import annotations

import sqlite3
from typing import Any

from atc.turn_diagnostics import FAILED_STEP_STATES

STEP_TYPE_ORDER: tuple[str, ...] = ("llm", "command", "read", "edit", "other")

STEP_TYPE_LABELS: dict[str, str] = {
    "llm": "LLM Reasoning",
    "command": "Commands & Tests",
    "read": "File Reads & Search",
    "edit": "File Edits",
    "other": "Other Tools",
}

SHIPPED_STATUSES: tuple[str, ...] = ("approved", "done")
ESCALATED_STATUSES: tuple[str, ...] = ("needs_human", "failed")
FINISHED_STATUSES: tuple[str, ...] = (*SHIPPED_STATUSES, *ESCALATED_STATUSES)

REWORK_CAUSE_KNOBS: dict[str, str] = {
    "review_changes": "Tighten worker prompts/skills or align repo AGENTS.md with review criteria.",
    "ci_failure": "Run matching remote CI checks locally pre-review or inspect flaky workflows.",
    "checks_and_tests": "Stabilize slow/flaky local test/lint checks or document check commands.",
    "merge_conflict": "Reduce max open PRs or shorten task cycles to cut base-branch drift.",
    "human_guidance": "Clarify issue specs and acceptance criteria before queuing tasks.",
    "turn_error": "Check provider stability, turn timeouts, or model availability.",
    "other": "Inspect recent reworked tasks for recurring environment or prompt gaps.",
}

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

_FAILED_STATES_SORTED: tuple[str, ...] = tuple(sorted(FAILED_STEP_STATES))
_FAILED_SQL_PLACEHOLDERS = ",".join("?" for _ in _FAILED_STATES_SORTED)
_FIRST_PASS_TURN_SQL = "(tu.kind = 'implement' OR (tu.kind = 'review' AND tu.round = 1))"
_MODEL_SQL_EXPR = "COALESCE(NULLIF(tu.model, ''), tu.agent_provider || ' (default)')"


def _pct(part: float, total: float) -> float:
    return round((part / total) * 100.0, 1) if total > 0 else 0.0


def _append_clause(where_sql: str, clause: str) -> str:
    return f"{where_sql} AND {clause}" if where_sql else f"WHERE {clause}"


def classify_step_type(step_type: str, tool_name: str) -> str:
    """Classify a turn step strictly by operation type, independent of outcome state."""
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


def is_failed_step_state(state: str) -> bool:
    """Return True when a turn step state represents a failure or cancellation."""
    return state.upper() in FAILED_STEP_STATES


def compute_failed_step_summary(
    conn: sqlite3.Connection,
    where_sql: str,
    params: list[Any],
    *,
    total_steps: int,
    total_step_duration: float,
) -> dict[str, Any]:
    """Summarize failed/cancelled steps orthogonally from step operation types."""
    fail_where = _append_clause(where_sql, f"UPPER(ts.state) IN ({_FAILED_SQL_PLACEHOLDERS})")
    rows = conn.execute(
        f"""
        SELECT
            ts.step_type AS step_type,
            ts.tool_name AS tool_name,
            r.name AS repo_name,
            {_MODEL_SQL_EXPR} AS model_label,
            COUNT(ts.id) AS step_count,
            COALESCE(SUM(ts.duration_seconds), 0.0) AS total_duration_seconds,
            COALESCE(SUM(ts.total_tokens), 0) AS total_tokens
        FROM turn_steps ts
        JOIN turns tu ON tu.id = ts.turn_id
        JOIN tasks t ON t.id = ts.task_id
        JOIN repos r ON r.id = t.repo_id
        {fail_where}
        GROUP BY ts.step_type, ts.tool_name, r.name, model_label
        """,
        [*params, *_FAILED_STATES_SORTED],
    ).fetchall()

    failed_count = 0
    failed_dur = 0.0
    failed_tokens = 0
    by_type_acc: dict[str, dict[str, Any]] = {}
    by_key_dur: dict[str, float] = {}
    by_repo_dur: dict[str, float] = {}
    by_model_dur: dict[str, float] = {}

    for r in rows:
        count = int(r["step_count"] or 0)
        dur = float(r["total_duration_seconds"] or 0.0)
        tok = int(r["total_tokens"] or 0)
        stype = classify_step_type(str(r["step_type"]), str(r["tool_name"]))
        step_key = f"tool:{r['tool_name']}" if r["tool_name"] else str(r["step_type"])
        repo_name = str(r["repo_name"])
        model_label = str(r["model_label"])

        failed_count += count
        failed_dur += dur
        failed_tokens += tok

        bucket = by_type_acc.setdefault(
            stype,
            {"step_count": 0, "duration_seconds": 0.0, "total_tokens": 0},
        )
        bucket["step_count"] += count
        bucket["duration_seconds"] += dur
        bucket["total_tokens"] += tok

        by_key_dur[step_key] = by_key_dur.get(step_key, 0.0) + dur
        by_repo_dur[repo_name] = by_repo_dur.get(repo_name, 0.0) + dur
        by_model_dur[model_label] = by_model_dur.get(model_label, 0.0) + dur

    by_type = sorted(
        [
            {
                "type": stype,
                "label": STEP_TYPE_LABELS[stype],
                "step_count": vals["step_count"],
                "duration_seconds": round(vals["duration_seconds"], 2),
                "total_tokens": vals["total_tokens"],
                "pct_failed_duration": _pct(vals["duration_seconds"], failed_dur),
            }
            for stype, vals in by_type_acc.items()
        ],
        key=lambda x: (-x["duration_seconds"], -x["step_count"], STEP_TYPE_ORDER.index(x["type"])),
    )

    top_step_key = max(by_key_dur, key=lambda k: by_key_dur[k]) if by_key_dur else ""
    top_repo_name = max(by_repo_dur, key=lambda k: by_repo_dur[k]) if by_repo_dur else ""
    top_model = max(by_model_dur, key=lambda k: by_model_dur[k]) if by_model_dur else ""

    return {
        "failed_step_count": failed_count,
        "total_step_count": total_steps,
        "failed_step_pct": _pct(float(failed_count), float(total_steps)),
        "failed_duration_seconds": round(failed_dur, 2),
        "failed_duration_pct": _pct(failed_dur, total_step_duration),
        "failed_tokens": failed_tokens,
        "top_step_key": top_step_key,
        "top_repo_name": top_repo_name,
        "top_model": top_model,
        "by_type": by_type,
    }


def _fetch_task_autonomy_rows(
    conn: sqlite3.Connection,
    where_sql: str,
    params: list[Any],
) -> list[sqlite3.Row]:
    return conn.execute(
        f"""
        SELECT
            t.id AS task_id,
            t.repo_id AS repo_id,
            t.status AS status,
            t.round AS round,
            t.human_guidance AS human_guidance,
            EXISTS (
                SELECT 1 FROM task_messages m
                WHERE m.task_id = t.id AND m.role = 'user'
            ) AS has_user_message,
            EXISTS (
                SELECT 1 FROM turns tu2
                WHERE tu2.task_id = t.id
                  AND (
                      tu2.kind IN ('fix', 'followup')
                      OR (tu2.kind = 'review' AND tu2.round > 1)
                  )
            ) AS has_rework_or_followup,
            COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
            COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
        FROM turns tu
        JOIN tasks t ON t.id = tu.task_id
        {where_sql}
        GROUP BY t.id
        """,
        params,
    ).fetchall()


def _is_touchless_row(row: sqlite3.Row) -> bool:
    return (
        str(row["status"]) in SHIPPED_STATUSES
        and int(row["round"] or 1) == 1
        and not str(row["human_guidance"] or "").strip()
        and not int(row["has_user_message"] or 0)
        and not int(row["has_rework_or_followup"] or 0)
    )


def compute_autonomy_summary(
    conn: sqlite3.Connection,
    where_sql: str,
    params: list[Any],
    *,
    total_duration_seconds: float,
    rework_duration_seconds: float,
) -> dict[str, Any]:
    """Compute zero-LLM autonomy, quality, and non-double-counted drag metrics."""
    rows = _fetch_task_autonomy_rows(conn, where_sql, params)
    fp_fail_where = _append_clause(
        where_sql,
        f"{_FIRST_PASS_TURN_SQL} AND UPPER(ts.state) IN ({_FAILED_SQL_PLACEHOLDERS})",
    )
    fp_fail_row = conn.execute(
        f"""
        SELECT COALESCE(SUM(ts.duration_seconds), 0.0) AS dur
        FROM turn_steps ts
        JOIN turns tu ON tu.id = ts.turn_id
        JOIN tasks t ON t.id = ts.task_id
        {fp_fail_where}
        """,
        [*params, *_FAILED_STATES_SORTED],
    ).fetchone()
    fp_failed_dur = float(fp_fail_row["dur"] or 0.0)

    shipped_count = 0
    escalated_count = 0
    touchless_count = 0
    first_pass_shipped = 0
    shipped_tokens = 0
    shipped_duration = 0.0

    for r in rows:
        status = str(r["status"])
        rnd = int(r["round"] or 1)
        if status in SHIPPED_STATUSES:
            shipped_count += 1
            shipped_tokens += int(r["total_tokens"] or 0)
            shipped_duration += float(r["total_duration_seconds"] or 0.0)
            if rnd == 1:
                first_pass_shipped += 1
            if _is_touchless_row(r):
                touchless_count += 1
        elif status in ESCALATED_STATUSES:
            escalated_count += 1

    finished_tasks = shipped_count + escalated_count
    drag_seconds = min(total_duration_seconds, rework_duration_seconds + fp_failed_dur)

    return {
        "total_tasks": len(rows),
        "finished_tasks": finished_tasks,
        "shipped_count": shipped_count,
        "escalated_count": escalated_count,
        "touchless_count": touchless_count,
        "first_pass_shipped_count": first_pass_shipped,
        "touchless_rate_pct": _pct(float(touchless_count), float(finished_tasks)),
        "first_pass_rate_pct": _pct(float(first_pass_shipped), float(shipped_count)),
        "escalation_rate_pct": _pct(float(escalated_count), float(finished_tasks)),
        "avg_shipped_tokens": round(shipped_tokens / shipped_count) if shipped_count > 0 else 0,
        "avg_shipped_duration_seconds": (
            round(shipped_duration / shipped_count, 1) if shipped_count > 0 else 0.0
        ),
        "first_pass_failed_duration_seconds": round(fp_failed_dur, 2),
        "rework_and_failure_drag_seconds": round(drag_seconds, 1),
        "rework_and_failure_drag_pct": _pct(drag_seconds, total_duration_seconds),
    }


def compute_over_time_outcomes(
    conn: sqlite3.Connection,
    where_sql: str,
    params: list[Any],
) -> dict[str, dict[str, int]]:
    """Bucket each task's final outcome onto its earliest turn date in the slice."""
    rows = conn.execute(
        f"""
        SELECT
            t.id AS task_id,
            t.status AS status,
            t.round AS round,
            substr(MIN(tu.started_at), 1, 10) AS first_date
        FROM turns tu
        JOIN tasks t ON t.id = tu.task_id
        {where_sql}
        GROUP BY t.id
        """,
        params,
    ).fetchall()

    by_date: dict[str, dict[str, int]] = {}
    for r in rows:
        dt = str(r["first_date"])
        bucket = by_date.setdefault(
            dt,
            {
                "first_pass_tasks": 0,
                "reworked_tasks": 0,
                "escalated_tasks": 0,
                "other_tasks": 0,
            },
        )
        status = str(r["status"])
        if status in SHIPPED_STATUSES:
            key = "first_pass_tasks" if int(r["round"] or 1) == 1 else "reworked_tasks"
        elif status in ESCALATED_STATUSES:
            key = "escalated_tasks"
        else:
            key = "other_tasks"
        bucket[key] += 1
    return by_date


def compute_repo_and_model_autonomy(
    conn: sqlite3.Connection,
    where_sql: str,
    params: list[Any],
    *,
    repo_primary_causes: dict[int, dict[str, str]],
) -> tuple[dict[int, dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    """Compute per-repo and per-model autonomy, failure, and shipped-cost fields."""
    task_rows = _fetch_task_autonomy_rows(conn, where_sql, params)
    repo_acc: dict[int, dict[str, Any]] = {}
    for r in task_rows:
        rid = int(r["repo_id"])
        acc = repo_acc.setdefault(
            rid,
            {"shipped": 0, "escalated": 0, "touchless": 0, "first_pass_shipped": 0},
        )
        status = str(r["status"])
        if status in SHIPPED_STATUSES:
            acc["shipped"] += 1
            if int(r["round"] or 1) == 1:
                acc["first_pass_shipped"] += 1
            if _is_touchless_row(r):
                acc["touchless"] += 1
        elif status in ESCALATED_STATUSES:
            acc["escalated"] += 1

    repo_step_rows = conn.execute(
        f"""
        SELECT
            t.repo_id AS repo_id,
            SUM(
                CASE WHEN UPPER(ts.state) IN ({_FAILED_SQL_PLACEHOLDERS}) THEN 1 ELSE 0 END
            ) AS failed_step_count,
            COALESCE(
                SUM(
                    CASE WHEN UPPER(ts.state) IN ({_FAILED_SQL_PLACEHOLDERS})
                    THEN ts.duration_seconds ELSE 0.0 END
                ),
                0.0
            ) AS failed_duration_seconds
        FROM turn_steps ts
        JOIN turns tu ON tu.id = ts.turn_id
        JOIN tasks t ON t.id = ts.task_id
        {where_sql}
        GROUP BY t.repo_id
        """,
        [*_FAILED_STATES_SORTED, *_FAILED_STATES_SORTED, *params],
    ).fetchall()
    repo_fails = {
        int(r["repo_id"]): (
            int(r["failed_step_count"] or 0),
            round(float(r["failed_duration_seconds"] or 0.0), 2),
        )
        for r in repo_step_rows
    }

    repo_autonomy: dict[int, dict[str, Any]] = {}
    for rid, acc in repo_acc.items():
        finished = acc["shipped"] + acc["escalated"]
        fail_cnt, fail_dur = repo_fails.get(rid, (0, 0.0))
        cause_info = repo_primary_causes.get(rid, {"cause": "", "label": ""})
        repo_autonomy[rid] = {
            "shipped_count": acc["shipped"],
            "finished_tasks": finished,
            "escalated_count": acc["escalated"],
            "touchless_count": acc["touchless"],
            "first_pass_shipped_count": acc["first_pass_shipped"],
            "touchless_rate_pct": _pct(float(acc["touchless"]), float(finished)),
            "first_pass_rate_pct": _pct(float(acc["first_pass_shipped"]), float(acc["shipped"])),
            "escalation_rate_pct": _pct(float(acc["escalated"]), float(finished)),
            "failed_step_count": fail_cnt,
            "failed_step_duration_seconds": fail_dur,
            "primary_rework_cause": cause_info["cause"],
            "primary_rework_cause_label": cause_info["label"],
        }

    model_task_rows = conn.execute(
        f"""
        SELECT
            {_MODEL_SQL_EXPR} AS model_label,
            tu.agent_provider AS agent_provider,
            COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
            COUNT(
                DISTINCT CASE WHEN t.status IN ('approved', 'done') THEN t.id END
            ) AS shipped_count,
            COUNT(
                DISTINCT CASE WHEN t.status IN ('needs_human', 'failed') THEN t.id END
            ) AS escalated_count
        FROM turns tu
        JOIN tasks t ON t.id = tu.task_id
        {where_sql}
        GROUP BY model_label, tu.agent_provider
        """,
        params,
    ).fetchall()

    model_step_rows = conn.execute(
        f"""
        SELECT
            {_MODEL_SQL_EXPR} AS model_label,
            tu.agent_provider AS agent_provider,
            COUNT(ts.id) AS total_steps,
            SUM(
                CASE WHEN UPPER(ts.state) IN ({_FAILED_SQL_PLACEHOLDERS}) THEN 1 ELSE 0 END
            ) AS failed_step_count,
            COALESCE(
                SUM(
                    CASE WHEN UPPER(ts.state) IN ({_FAILED_SQL_PLACEHOLDERS})
                    THEN ts.duration_seconds ELSE 0.0 END
                ),
                0.0
            ) AS failed_duration_seconds
        FROM turn_steps ts
        JOIN turns tu ON tu.id = ts.turn_id
        JOIN tasks t ON t.id = ts.task_id
        {where_sql}
        GROUP BY model_label, tu.agent_provider
        """,
        [*_FAILED_STATES_SORTED, *_FAILED_STATES_SORTED, *params],
    ).fetchall()
    model_steps = {
        (str(r["model_label"]), str(r["agent_provider"])): (
            int(r["total_steps"] or 0),
            int(r["failed_step_count"] or 0),
            round(float(r["failed_duration_seconds"] or 0.0), 2),
        )
        for r in model_step_rows
    }

    model_autonomy: dict[tuple[str, str], dict[str, Any]] = {}
    for r in model_task_rows:
        key = (str(r["model_label"]), str(r["agent_provider"]))
        shipped = int(r["shipped_count"] or 0)
        tot_tok = int(r["total_tokens"] or 0)
        tot_steps, fail_cnt, fail_dur = model_steps.get(key, (0, 0, 0.0))
        model_autonomy[key] = {
            "shipped_count": shipped,
            "escalated_count": int(r["escalated_count"] or 0),
            "failed_step_count": fail_cnt,
            "failed_step_pct": _pct(float(fail_cnt), float(tot_steps)),
            "failed_step_duration_seconds": fail_dur,
            "tokens_per_shipped_task": round(tot_tok / shipped) if shipped > 0 else 0,
        }

    return repo_autonomy, model_autonomy


def compute_worker_reviewer_pairings(
    conn: sqlite3.Connection,
    where_sql: str,
    params: list[Any],
) -> list[dict[str, Any]]:
    """Aggregate task outcomes by primary worker (implement) -> reviewer pairing."""
    rows = conn.execute(
        f"""
        SELECT
            tu.id AS turn_id,
            tu.task_id AS task_id,
            tu.kind AS kind,
            tu.round AS round,
            tu.agent_provider AS agent_provider,
            {_MODEL_SQL_EXPR} AS model_label,
            tu.total_tokens AS total_tokens,
            tu.duration_seconds AS duration_seconds,
            t.status AS task_status,
            t.round AS task_round
        FROM turns tu
        JOIN tasks t ON t.id = tu.task_id
        {where_sql}
        ORDER BY tu.task_id ASC, tu.round ASC, tu.id ASC
        """,
        params,
    ).fetchall()

    tasks: dict[int, dict[str, Any]] = {}
    for r in rows:
        tid = int(r["task_id"])
        entry = tasks.setdefault(
            tid,
            {
                "status": str(r["task_status"]),
                "round": int(r["task_round"] or 1),
                "worker": None,
                "reviewer": None,
                "total_tokens": 0,
                "total_duration": 0.0,
                "first_pass_tokens": 0,
                "rework_tokens": 0,
            },
        )
        kind = str(r["kind"])
        rnd = int(r["round"] or 1)
        tok = int(r["total_tokens"] or 0)
        dur = float(r["duration_seconds"] or 0.0)
        entry["total_tokens"] += tok
        entry["total_duration"] += dur
        if kind == "implement" or (kind == "review" and rnd == 1):
            entry["first_pass_tokens"] += tok
        elif kind == "fix" or (kind == "review" and rnd > 1):
            entry["rework_tokens"] += tok

        if kind == "implement" and entry["worker"] is None:
            entry["worker"] = (str(r["agent_provider"]), str(r["model_label"]))
        elif kind == "review" and entry["reviewer"] is None:
            entry["reviewer"] = (str(r["agent_provider"]), str(r["model_label"]))

    pair_acc: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for entry in tasks.values():
        if entry["worker"] is None or entry["reviewer"] is None:
            continue
        w_prov, w_mod = entry["worker"]
        r_prov, r_mod = entry["reviewer"]
        key = (w_prov, w_mod, r_prov, r_mod)
        acc = pair_acc.setdefault(
            key,
            {
                "task_count": 0,
                "shipped_count": 0,
                "first_pass_count": 0,
                "escalated_count": 0,
                "sum_rounds": 0,
                "sum_tokens": 0,
                "sum_duration": 0.0,
                "first_pass_tokens": 0,
                "rework_tokens": 0,
            },
        )
        acc["task_count"] += 1
        acc["sum_rounds"] += entry["round"]
        acc["sum_tokens"] += entry["total_tokens"]
        acc["sum_duration"] += entry["total_duration"]
        acc["first_pass_tokens"] += entry["first_pass_tokens"]
        acc["rework_tokens"] += entry["rework_tokens"]
        if entry["status"] in SHIPPED_STATUSES:
            acc["shipped_count"] += 1
            if entry["round"] == 1:
                acc["first_pass_count"] += 1
        elif entry["status"] in ESCALATED_STATUSES:
            acc["escalated_count"] += 1

    pairings = [
        {
            "worker_provider": key[0],
            "worker_model": key[1],
            "reviewer_provider": key[2],
            "reviewer_model": key[3],
            "task_count": acc["task_count"],
            "shipped_count": acc["shipped_count"],
            "first_pass_count": acc["first_pass_count"],
            "first_pass_rate_pct": _pct(
                float(acc["first_pass_count"]), float(acc["shipped_count"])
            ),
            "escalated_count": acc["escalated_count"],
            "avg_rounds": round(acc["sum_rounds"] / acc["task_count"], 2),
            "avg_task_tokens": round(acc["sum_tokens"] / acc["task_count"]),
            "avg_task_duration_seconds": round(acc["sum_duration"] / acc["task_count"], 1),
            "rework_pct": _pct(
                float(acc["rework_tokens"]),
                float(acc["first_pass_tokens"] + acc["rework_tokens"]),
            ),
        }
        for key, acc in pair_acc.items()
    ]
    pairings.sort(key=lambda p: (-p["task_count"], -p["first_pass_rate_pct"], p["avg_task_tokens"]))
    return pairings


def compute_audit_outliers(
    conn: sqlite3.Connection,
    where_sql: str,
    params: list[Any],
) -> dict[str, list[dict[str, Any]]]:
    """Return escalated/failed tasks and failed individual steps for audit drill-down."""
    esc_where = _append_clause(where_sql, "t.status IN ('needs_human', 'failed')")
    esc_rows = conn.execute(
        f"""
        SELECT
            t.id AS task_id,
            r.name AS repo_name,
            t.issue_number AS issue_number,
            t.issue_title AS issue_title,
            t.status AS status,
            t.round AS round,
            t.started_at AS started_at,
            t.updated_at AS updated_at,
            t.error_message AS error_message,
            COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
            COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
            COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
        FROM turns tu
        JOIN tasks t ON t.id = tu.task_id
        JOIN repos r ON r.id = t.repo_id
        {esc_where}
        GROUP BY t.id
        ORDER BY t.updated_at DESC, t.id DESC
        LIMIT 15
        """,
        params,
    ).fetchall()

    fail_where = _append_clause(where_sql, f"UPPER(ts.state) IN ({_FAILED_SQL_PLACEHOLDERS})")
    fail_rows = conn.execute(
        f"""
        SELECT
            ts.id AS step_id,
            ts.task_id AS task_id,
            r.name AS repo_name,
            t.issue_number AS issue_number,
            tu.kind AS turn_kind,
            tu.round AS round,
            {_MODEL_SQL_EXPR} AS model_label,
            ts.step_index AS step_index,
            ts.step_type AS step_type,
            ts.tool_name AS tool_name,
            ts.state AS state,
            ts.label AS label,
            ts.duration_seconds AS duration_seconds,
            ts.total_tokens AS total_tokens,
            ts.thinking_tokens AS thinking_tokens,
            ts.recorded_at AS recorded_at
        FROM turn_steps ts
        JOIN turns tu ON tu.id = ts.turn_id
        JOIN tasks t ON t.id = ts.task_id
        JOIN repos r ON r.id = t.repo_id
        {fail_where}
        ORDER BY ts.duration_seconds DESC, ts.total_tokens DESC
        LIMIT 15
        """,
        [*params, *_FAILED_STATES_SORTED],
    ).fetchall()

    return {
        "escalated_tasks": [
            {
                "task_id": int(r["task_id"]),
                "repo_name": str(r["repo_name"]),
                "issue_number": int(r["issue_number"]),
                "issue_title": str(r["issue_title"]),
                "status": str(r["status"]),
                "round": int(r["round"]),
                "started_at": str(r["started_at"]),
                "error_message": str(r["error_message"] or ""),
                "total_tokens": int(r["total_tokens"] or 0),
                "thinking_tokens": int(r["thinking_tokens"] or 0),
                "total_duration_seconds": round(float(r["total_duration_seconds"] or 0.0), 1),
            }
            for r in esc_rows
        ],
        "failed_steps": [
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
                "state": str(r["state"]),
                "label": str(r["label"]),
                "duration_seconds": round(float(r["duration_seconds"] or 0.0), 2),
                "total_tokens": int(r["total_tokens"] or 0),
                "thinking_tokens": int(r["thinking_tokens"] or 0),
                "recorded_at": str(r["recorded_at"]),
            }
            for r in fail_rows
        ],
    }


def _fmt_dur_brief(seconds: float) -> str:
    sec = round(seconds)
    if sec < 60:
        return f"{sec}s"
    return f"{sec // 60}m {sec % 60}s"


def _rule_failed_step_drag(analytics: dict[str, Any]) -> dict[str, Any] | None:
    fs = (analytics.get("composition") or {}).get("failed_summary") or {}
    count = int(fs.get("failed_step_count") or 0)
    dur_pct = float(fs.get("failed_duration_pct") or 0.0)
    dur = float(fs.get("failed_duration_seconds") or 0.0)
    if count < 3 and dur_pct < 15.0:
        return None
    severity = "high" if (dur_pct >= 30.0 or count >= 10) else "medium"
    detail_parts = []
    if fs.get("top_repo_name"):
        detail_parts.append(f"top repo {fs['top_repo_name']}")
    if fs.get("top_model"):
        detail_parts.append(f"model {fs['top_model']}")
    where_note = f" ({', '.join(detail_parts)})" if detail_parts else ""
    return {
        "id": "failed_step_drag",
        "severity": severity,
        "impact_score": round(max(dur_pct, min(100.0, count * 3.0)), 1),
        "title": (
            f"{count} failed {fs.get('top_step_key') or 'step'} event(s) "
            f"consumed {_fmt_dur_brief(dur)} ({dur_pct}% of step time)"
        ),
        "metric_label": f"{dur_pct}% time drag · {count} failed",
        "detail": f"Failures are separated from step types{where_note}.",
        "knob": "Check turn timeouts, hung commands, or provider/model stability.",
        "action_label": "View failed steps",
        "action": {"tab": "audit", "focus": "failed_steps"},
    }


def _rule_dominant_rework_cause(analytics: dict[str, Any]) -> dict[str, Any] | None:
    rw = analytics.get("rework_attribution") or {}
    io = analytics.get("token_io") or {}
    causes = rw.get("causes") or []
    rw_turns = int(rw.get("total_rework_turns") or 0)
    rw_pct = float(io.get("rework_pct") or 0.0)
    if rw_turns <= 0 or not causes or (rw_pct < 15.0 and rw_turns < 3):
        return None
    top = causes[0]
    severity = "high" if rw_pct >= 30.0 else "medium"
    cause_key = str(top["cause"])
    return {
        "id": "dominant_rework_cause",
        "severity": severity,
        "impact_score": round(max(rw_pct, min(100.0, rw_turns * 4.0)), 1),
        "title": (
            f"{top['label']} drives {top['pct_rework_tokens']}% of rework "
            f"({rw_pct}% rework tax)"
        ),
        "metric_label": f"{int(top['turn_count'])} turns · {int(top['total_tokens']):,} tok",
        "detail": f"{int(top['task_count'])} task(s) hit {top['label']} rework loops.",
        "knob": REWORK_CAUSE_KNOBS.get(cause_key, REWORK_CAUSE_KNOBS["other"]),
        "action_label": "Inspect rework causes",
        "action": {"tab": "repos", "focus": "rework"},
    }


def _rule_repo_hotspot(analytics: dict[str, Any]) -> dict[str, Any] | None:
    candidates = [
        r
        for r in (analytics.get("by_repo") or [])
        if int(r.get("task_count") or 0) >= 3 or int(r.get("finished_tasks") or 0) >= 2
    ]
    flagged = [
        r
        for r in candidates
        if float(r.get("rework_pct") or 0.0) >= 25.0
        or float(r.get("escalation_rate_pct") or 0.0) >= 20.0
    ]
    if not flagged:
        return None
    worst = max(
        flagged,
        key=lambda r: (
            max(float(r.get("rework_pct") or 0.0), float(r.get("escalation_rate_pct") or 0.0)),
            int(r.get("task_count") or 0),
        ),
    )
    rw_pct = float(worst.get("rework_pct") or 0.0)
    esc_pct = float(worst.get("escalation_rate_pct") or 0.0)
    severity = "high" if (esc_pct >= 35.0 or rw_pct >= 40.0) else "medium"
    cause_lbl = str(worst.get("primary_rework_cause_label") or "Rework")
    return {
        "id": "repo_hotspot",
        "severity": severity,
        "impact_score": round(max(rw_pct, esc_pct), 1),
        "title": f"Repo {worst['repo_name']} shows elevated friction",
        "metric_label": f"{rw_pct}% rework · {esc_pct}% escalated",
        "detail": (
            f"{int(worst['task_count'])} tasks in slice; top rework cause: {cause_lbl}."
        ),
        "knob": "Tune repo AGENTS.md, local check hygiene, max_rounds, or model override.",
        "action_label": f"Focus {worst['repo_name']}",
        "action": {"tab": "repos", "repo_id": int(worst["repo_id"])},
    }


def _rule_model_or_pair_underperformance(analytics: dict[str, Any]) -> dict[str, Any] | None:
    global_avg = float((analytics.get("summary") or {}).get("avg_task_tokens") or 0.0)
    pair_cands = [p for p in (analytics.get("pairings") or []) if int(p["task_count"]) >= 3]
    if pair_cands:
        flagged_pairs = [
            p
            for p in pair_cands
            if (int(p["shipped_count"]) > 0 and float(p["first_pass_rate_pct"]) <= 60.0)
            or (
                len(pair_cands) >= 2
                and global_avg > 0
                and float(p["avg_task_tokens"]) >= 1.5 * global_avg
            )
        ]
        if flagged_pairs:
            worst = min(
                flagged_pairs,
                key=lambda p: (float(p["first_pass_rate_pct"]), -float(p["avg_task_tokens"])),
            )
            fp = float(worst["first_pass_rate_pct"])
            severity = "high" if fp <= 40.0 else "medium"
            return {
                "id": "model_or_pair_underperformance",
                "severity": severity,
                "impact_score": round(max(100.0 - fp, 20.0), 1),
                "title": (
                    f"Pair {worst['worker_model']} -> {worst['reviewer_model']} "
                    f"lags baseline ({fp}% first-pass)"
                ),
                "metric_label": (
                    f"{int(worst['task_count'])} tasks · "
                    f"{int(worst['avg_task_tokens']):,} avg tok"
                ),
                "detail": (
                    f"Avg {worst['avg_rounds']} rounds and {worst['rework_pct']}% rework tax."
                ),
                "knob": "Swap worker or reviewer model, or adjust reasoning effort.",
                "action_label": "Compare pairings",
                "action": {"tab": "models"},
            }

    model_cands = [
        m for m in (analytics.get("by_model") or []) if int(m.get("task_count") or 0) >= 3
    ]
    flagged_models = [
        m
        for m in model_cands
        if (
            int(m.get("shipped_count") or 0) > 0
            and float(m.get("first_pass_approval_rate_pct") or 0.0) <= 60.0
        )
        or (
            len(model_cands) >= 2
            and global_avg > 0
            and float(m.get("tokens_per_shipped_task") or 0.0) >= 1.5 * global_avg
        )
    ]
    if not flagged_models:
        return None
    worst_m = min(
        flagged_models,
        key=lambda m: (
            float(m.get("first_pass_approval_rate_pct") or 0.0),
            -float(m.get("tokens_per_shipped_task") or 0.0),
        ),
    )
    fp = float(worst_m.get("first_pass_approval_rate_pct") or 0.0)
    severity = "high" if fp <= 40.0 else "medium"
    return {
        "id": "model_or_pair_underperformance",
        "severity": severity,
        "impact_score": round(max(100.0 - fp, 20.0), 1),
        "title": f"Model {worst_m['model']} lags first-pass efficiency ({fp}%)",
        "metric_label": (
            f"{int(worst_m['task_count'])} tasks · {float(worst_m.get('rework_pct') or 0)}% rework"
        ),
        "detail": (
            f"Tokens/shipped: {int(worst_m.get('tokens_per_shipped_task') or 0):,} "
            f"(avg {int(global_avg):,})."
        ),
        "knob": "Benchmark an alternate model or effort setting in Models & Agents.",
        "action_label": "Compare models",
        "action": {"tab": "models"},
    }


def _rule_cache_hit_degradation(analytics: dict[str, Any]) -> dict[str, Any] | None:
    summary = analytics.get("summary") or {}
    turns = int(summary.get("total_turns") or 0)
    cache_pct = float(summary.get("cache_hit_pct") or 0.0)
    if turns < 5 or cache_pct >= 65.0:
        return None
    severity = "high" if cache_pct < 45.0 else "medium"
    return {
        "id": "cache_hit_degradation",
        "severity": severity,
        "impact_score": round(65.0 - cache_pct + 10.0, 1),
        "title": f"Cache hit rate dropped to {cache_pct}% across {turns} turns",
        "metric_label": f"{cache_pct}% cache hit (target >= 65%)",
        "detail": "More prompt tokens are being processed uncached, raising quota burn.",
        "knob": "Check fix_resume_max_age_sec, session resets, or unstable prompt prefixes.",
        "action_label": "Inspect token I/O",
        "action": {"tab": "audit", "focus": "token_io"},
    }


def _rule_duplicate_tool_churn(analytics: dict[str, Any]) -> dict[str, Any] | None:
    io = analytics.get("token_io") or {}
    dup_calls = int(io.get("duplicate_tool_call_count") or 0)
    wasted_sec = float(io.get("duplicate_tool_wasted_seconds") or 0.0)
    if dup_calls < 5 and wasted_sec < 60.0:
        return None
    severity = "high" if (wasted_sec >= 180.0 or dup_calls >= 20) else "medium"
    return {
        "id": "duplicate_tool_churn",
        "severity": severity,
        "impact_score": round(max(min(100.0, wasted_sec / 3.0), min(100.0, dup_calls * 2.0)), 1),
        "title": (
            f"{dup_calls} duplicate same-turn tool calls wasted {_fmt_dur_brief(wasted_sec)}"
        ),
        "metric_label": f"{dup_calls} extra calls · {_fmt_dur_brief(wasted_sec)}",
        "detail": "Identical read or command invocations repeated inside the same turn.",
        "knob": "Tighten skill instructions to avoid redundant file reads or full test reruns.",
        "action_label": "View repeated calls",
        "action": {"tab": "audit", "focus": "repeated_tools"},
    }


def build_bottleneck_insights(analytics: dict[str, Any]) -> list[dict[str, Any]]:
    """Run deterministic rules on analytics data and return the top 5 bottleneck cards."""
    rules = (
        _rule_failed_step_drag,
        _rule_dominant_rework_cause,
        _rule_repo_hotspot,
        _rule_model_or_pair_underperformance,
        _rule_cache_hit_degradation,
        _rule_duplicate_tool_churn,
    )
    insights = [item for rule in rules if (item := rule(analytics)) is not None]
    insights.sort(key=lambda x: (-float(x["impact_score"]), str(x["id"])))
    return insights[:5]
