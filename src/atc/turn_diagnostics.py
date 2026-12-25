"""Shared step-state constants and actionable turn-outcome diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from atc.agents.base import AgentTurnResult

FAILED_STEP_STATES: frozenset[str] = frozenset({"ERROR", "FAILED", "CANCELLED", "CANCELED"})
TERMINAL_STEP_STATES: frozenset[str] = frozenset({"DONE", *FAILED_STEP_STATES})
_COMPLETION_STEP_TYPES: frozenset[str] = frozenset({"finish", "agent_response"})


def _clip(text: str, limit: int = 240) -> str:
    """Collapse whitespace/newlines into a bounded single-line snippet."""
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"


def format_step_summary(step: dict[str, Any], *, label: str = "") -> str:
    """Format a concise single-line summary for a recorded step."""
    step_index = int(step.get("step_index") or 0)
    step_type = str(step.get("step_type") or "step")
    tool_name = str(step.get("tool_name") or step.get("tool") or "")
    state = str(step.get("state") or "").upper()
    head = tool_name or step_type
    detail = f"step {step_index} {head} [{state}]"
    if label and label != tool_name and label != step_type:
        detail += f": {_clip(label, 100)}"
    err_text = str(step.get("error") or "").strip()
    if err_text:
        detail += f" — {_clip(err_text, 160)}"
    return detail


@dataclass(slots=True)
class TurnStepTracker:
    """Tracks terminal steps seen during a single agent turn."""

    total_terminal_steps: int = 0
    saw_finish: bool = False
    last_step: dict[str, Any] | None = None
    failed_steps: list[str] = field(default_factory=list)
    _recorded_failed_indices: set[int] = field(default_factory=set)

    def record(self, step: dict[str, Any], *, label: str = "") -> None:
        """Record a step_update payload if it has reached a terminal state."""
        state = str(step.get("state") or "").upper()
        if state not in TERMINAL_STEP_STATES:
            return
        step_index = int(step.get("step_index") or 0)
        step_type = str(step.get("step_type") or "step")
        tool_name = str(step.get("tool_name") or step.get("tool") or "")
        error = str(step.get("error") or "").strip()
        self.total_terminal_steps += 1
        if step_type == "finish":
            self.saw_finish = True
        rec: dict[str, Any] = {
            "step_index": step_index,
            "step_type": step_type,
            "tool_name": tool_name,
            "label": label,
            "state": state,
            "error": error,
        }
        if self.last_step is None or step_index >= self.last_step["step_index"]:
            self.last_step = rec
        if state in FAILED_STEP_STATES and step_index not in self._recorded_failed_indices:
            self._recorded_failed_indices.add(step_index)
            self.failed_steps.append(format_step_summary(rec, label=label))

    def ended_mid_tool(self) -> bool:
        """Return True if the turn's last terminal step was a tool call with no finish/response."""
        if self.last_step is None or self.saw_finish:
            return False
        step_type = str(self.last_step["step_type"])
        if step_type in _COMPLETION_STEP_TYPES:
            return False
        return step_type in ("tool", "tool_call") or bool(self.last_step["tool_name"])

    def format_last_step(self) -> str:
        """Return a formatted summary of the last terminal step, or empty string."""
        if self.last_step is None:
            return ""
        return format_step_summary(self.last_step, label=str(self.last_step["label"]))


def _accept_edits_hint(
    *,
    agent_name: str,
    mode: str,
    skip_permissions: bool,
    tracker: TurnStepTracker,
) -> str:
    if (
        agent_name == "agy"
        and mode == "accept-edits"
        and not skip_permissions
        and (tracker.failed_steps or tracker.ended_mid_tool())
    ):
        return (
            "agy ran in --mode accept-edits without skip_permissions; headless approval prompts "
            "cancel/deny shell commands — switch mode to 'auto' in settings"
        )
    return ""


def diagnose_turn_outcome(
    *,
    result: AgentTurnResult,
    tracker: TurnStepTracker,
    schema_required: bool,
    resumed: bool,
    agent_name: str,
    mode: str,
    skip_permissions: bool,
) -> tuple[bool, str, bool]:
    """Validate a turn result and explain missing or stale structured output.

    Returns ``(is_valid, error_message, clear_structured_output)``.
    """
    if result.status != "SUCCESS":
        err = result.error.strip() or (
            f"{agent_name} exited with status={result.status}, rc={result.return_code}"
        )
        return False, err, False

    if (
        schema_required
        and resumed
        and result.structured_output is not None
        and tracker.ended_mid_tool()
    ):
        parts = ["resumed turn aborted before completion (ignoring stale structured output)"]
        if tracker.failed_steps:
            parts.append(f"last failed step: {tracker.failed_steps[-1]}")
        else:
            parts.append(f"aborted after {tracker.format_last_step()} without reaching finish")
        hint = _accept_edits_hint(
            agent_name=agent_name,
            mode=mode,
            skip_permissions=skip_permissions,
            tracker=tracker,
        )
        if hint:
            parts.append(hint)
        if result.stderr.strip():
            parts.append(f"stderr: {_clip(result.stderr, 240)}")
        return False, "; ".join(parts), True

    if schema_required and not result.structured_output:
        parts = [result.error.strip() or "missing structured output"]
        if tracker.failed_steps:
            parts.append(f"last failed step: {tracker.failed_steps[-1]}")
        elif tracker.ended_mid_tool():
            parts.append(f"turn aborted after {tracker.format_last_step()} without reaching finish")
        elif tracker.last_step is not None:
            parts.append(f"last step: {tracker.format_last_step()}")
        hint = _accept_edits_hint(
            agent_name=agent_name,
            mode=mode,
            skip_permissions=skip_permissions,
            tracker=tracker,
        )
        if hint:
            parts.append(hint)
        if result.stderr.strip():
            parts.append(f"stderr: {_clip(result.stderr, 240)}")
        if result.response_text.strip():
            parts.append(f"response: {_clip(result.response_text, 240)}")
        return False, "; ".join(parts), False

    return True, "", False


def diagnose_followup_outcome(
    *,
    result: AgentTurnResult,
    streamed_text: str,
    tracker: TurnStepTracker,
    agent_name: str,
    mode: str,
    skip_permissions: bool,
) -> tuple[str, str, str]:
    """Validate a conversational follow-up turn and produce actionable error text.

    Returns ``(turn_status, reply, turn_error)``.
    """
    raw_reply = result.response_text.strip() or streamed_text.strip()
    if result.status == "SUCCESS" and raw_reply:
        return "success", raw_reply, ""

    parts: list[str] = []
    base = result.error.strip()
    if base:
        parts.append(base)
    elif tracker.failed_steps:
        parts.append(
            f"Follow-up turn ended without a response after failed {tracker.failed_steps[-1]} "
            "(e.g. tool error or non-interactive permission denial)."
        )
    elif tracker.ended_mid_tool():
        parts.append(
            f"Follow-up turn ended without a response after {tracker.format_last_step()} "
            "(e.g. canceled command or non-interactive permission denial)."
        )
    else:
        parts.append("Follow-up turn returned no response text.")

    hint = _accept_edits_hint(
        agent_name=agent_name,
        mode=mode,
        skip_permissions=skip_permissions,
        tracker=tracker,
    )
    if hint and hint not in base:
        parts.append(hint)
    if result.stderr.strip():
        stderr_snippet = _clip(result.stderr, 240)
        if stderr_snippet not in base:
            parts.append(f"stderr: {stderr_snippet}")

    turn_error = "; ".join(parts)
    return "error", raw_reply or turn_error, turn_error
