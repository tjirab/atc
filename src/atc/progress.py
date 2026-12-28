"""Canonical 6-phase task progress stages and step/status inference helpers."""

from __future__ import annotations

import re
from typing import Any

PROGRESS_STAGES: tuple[dict[str, str], ...] = (
    {"key": "triage", "label": "Triaging"},
    {"key": "plan", "label": "Planning"},
    {"key": "implement", "label": "Implementing"},
    {"key": "test", "label": "Testing"},
    {"key": "review", "label": "Reviewing"},
    {"key": "done", "label": "Done"},
)
STAGE_KEYS: tuple[str, ...] = ("triage", "plan", "implement", "test", "review", "done")
STAGE_LABELS: dict[str, str] = {stage["key"]: stage["label"] for stage in PROGRESS_STAGES}

_TEST_CMD_RE = re.compile(
    r"(?:\bpytest\b|\bruff\b|\bmypy\b|\bpyright\b|\bflake8\b|\bpylint\b"
    r"|\bunittest\b|\btox\b|\bnox\b|\bjest\b|\bvitest\b|\bmocha\b|\beslint\b"
    r"|\btsc\b|\bpre-commit\b|\bcoverage\b|\bcargo\s+test\b|\bgo\s+test\b"
    r"|\bnpm\s+(?:run\s+)?test\b|\bpnpm\s+(?:run\s+)?test\b|\bmake\s+(?:check|test|lint)\b"
    r"|\bgit\s+push\b)",
    re.IGNORECASE,
)


def infer_step_stage(
    step_type: str,
    tool_name: str,
    label: str,
    *,
    current_stage: str,
    turn_kind: str,
    step_index: int = 0,
) -> str:
    """Infer the next canonical progress stage from a single agent step event."""
    if turn_kind == "review":
        return "review"
    if turn_kind == "followup":
        return current_stage if current_stage in STAGE_KEYS else "implement"

    cur = (
        current_stage
        if current_stage in STAGE_KEYS
        else ("implement" if turn_kind == "fix" else "triage")
    )
    tl = (tool_name or "").lower()
    ll = (label or "").lower()

    if any(k in tl for k in ("edit", "write", "replace", "patch", "create")):
        return "implement"

    if tl in ("run_command", "bash", "shell", "execute"):
        if _TEST_CMD_RE.search(ll):
            return "test"
        if cur == "triage" and step_index >= 2:
            return "plan"
        return cur

    if tl in ("update_steps", "exit_plan_mode", "plan") or step_type == "plan":
        return "plan" if cur == "triage" else cur

    if turn_kind == "implement" and cur == "triage" and step_index >= 2:
        return "plan"

    return cur


def infer_stage_from_task(
    task: dict[str, Any], steps: list[dict[str, Any]] | None = None
) -> str:
    """Determine the canonical progress stage for a task (with legacy fallback inference)."""
    status = str(task.get("status") or "")
    if status in ("approved", "done"):
        return "done"
    if status == "awaiting_approval":
        return "plan"

    persisted = str(task.get("stage") or "").strip()
    if persisted in STAGE_KEYS and persisted != "done":
        if status == "reviewing" and persisted not in ("test", "review"):
            return "review"
        return persisted

    phase = str(task.get("phase") or "")
    pr_number = int(task.get("pr_number") or 0)
    err = str(task.get("error_message") or "").lower()

    if (
        status == "queued"
        and phase == "implement"
        and pr_number == 0
        and not task.get("worktree_dir")
    ):
        return "triage"

    if phase == "done":
        return "done" if status in ("approved", "done") else "review"

    if phase == "review" or status == "reviewing":
        if "pre-review automated checks failed" in err:
            return "test"
        return "review"

    if "pre-push" in err or "git push failed" in err or "automated check" in err:
        return "test"

    if steps:
        turn_kind = "fix" if phase == "fix" else "implement"
        stage = "implement" if phase == "fix" else "triage"
        for step in steps:
            stage = infer_step_stage(
                str(step.get("step_type") or ""),
                str(step.get("tool_name") or ""),
                str(step.get("label") or ""),
                current_stage=stage,
                turn_kind=turn_kind,
                step_index=int(step.get("step_index") or 0),
            )
        return stage

    if (
        phase == "fix"
        or status == "fixing"
        or task.get("worktree_dir")
        or task.get("worker_conv_id")
    ):
        return "implement"

    return "triage"


def build_task_progress(
    task: dict[str, Any], steps: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Build the UI/API progress representation for a task across the 6 canonical stages."""
    status = str(task.get("status") or "")
    phase = str(task.get("phase") or "")
    round_num = int(task.get("round") or 1)
    max_rounds = int(task.get("max_rounds") or 3)

    current_stage = infer_stage_from_task(task, steps=steps)
    current_index = STAGE_KEYS.index(current_stage)
    current_label = STAGE_LABELS[current_stage]

    if status in ("approved", "done"):
        state = "completed"
    elif status in ("implementing", "reviewing", "fixing"):
        state = "active"
    elif status == "queued":
        state = "queued"
    elif status in ("waiting_quota", "awaiting_input", "awaiting_approval"):
        state = "paused"
    elif status == "cancelled":
        state = "cancelled"
    elif status in ("needs_human", "failed"):
        state = "halted"
    else:
        state = "queued"

    steps_list: list[dict[str, str]] = []
    for idx, spec in enumerate(PROGRESS_STAGES):
        if state == "completed" or idx < current_index:
            step_state = "completed"
        elif idx == current_index:
            step_state = state
        else:
            step_state = "pending"
        steps_list.append(
            {
                "key": spec["key"],
                "label": spec["label"],
                "state": step_state,
            }
        )

    if state == "completed":
        percent = 100
    elif state == "queued" and current_index == 0:
        percent = 0
    else:
        raw_pct = round(
            ((current_index + (0.5 if state == "active" else 0.0)) / len(STAGE_KEYS)) * 100
        )
        percent = max(0, min(99, raw_pct))

    if status == "approved":
        detail = "Done · PR approved"
    elif status == "done":
        if (
            str(task.get("artifact_type") or "") == "plan"
            and str(task.get("plan_status") or "") == "approved"
        ):
            detail = "Done · Plan approved"
        else:
            detail = "Done · Marked manually"
    elif status == "awaiting_input":
        detail = f"Awaiting input · {current_label}"
    elif status == "awaiting_approval":
        detail = "Awaiting plan approval · Planning"
    elif state == "halted":
        detail = f"Stopped at {current_label} · Round {round_num}/{max_rounds}"
    elif state == "cancelled":
        detail = f"Cancelled at {current_label}"
    elif state == "paused":
        detail = f"Waiting quota · {current_label}"
    elif state == "queued":
        detail = f"Queued · {current_label}"
    elif phase == "fix":
        detail = f"{current_label} · Fix round {round_num}/{max_rounds}"
    else:
        detail = f"{current_label} · Round {round_num}/{max_rounds}"

    return {
        "current_stage": current_stage,
        "current_label": current_label,
        "current_index": current_index,
        "total_stages": len(PROGRESS_STAGES),
        "percent": percent,
        "state": state,
        "detail": detail,
        "is_fixing": phase == "fix",
        "steps": steps_list,
    }
