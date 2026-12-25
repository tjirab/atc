"""Tests for TurnStepTracker and turn/follow-up outcome diagnostics."""

from __future__ import annotations

from atc.agents.base import AgentTurnResult, TokenUsage
from atc.turn_diagnostics import (
    FAILED_STEP_STATES,
    TERMINAL_STEP_STATES,
    TurnStepTracker,
    _clip,
    diagnose_followup_outcome,
    diagnose_turn_outcome,
    format_step_summary,
)


def _result(
    *,
    status: str = "SUCCESS",
    structured_output: dict[str, object] | None = None,
    response_text: str = "",
    error: str = "",
    stderr: str = "",
    return_code: int = 0,
) -> AgentTurnResult:
    return AgentTurnResult(
        status=status,
        conversation_id="conv-1",
        structured_output=structured_output,
        response_text=response_text,
        usage=TokenUsage(),
        duration_seconds=1.0,
        num_turns=1,
        error=error,
        return_code=return_code,
        stderr=stderr,
    )


def test_constants_and_clip_and_format_step_summary() -> None:
    assert "CANCELED" in FAILED_STEP_STATES
    assert "CANCELLED" in FAILED_STEP_STATES
    assert "DONE" in TERMINAL_STEP_STATES
    assert FAILED_STEP_STATES.issubset(TERMINAL_STEP_STATES)

    assert _clip("  hello   \n  world  ", limit=40) == "hello world"
    clipped = _clip("a" * 30, limit=10)
    assert clipped == "a" * 9 + "…"

    assert (
        format_step_summary(
            {"step_index": 3, "step_type": "tool", "tool_name": "run_command", "state": "error"},
            label="pytest -q",
        )
        == "step 3 run_command [ERROR]: pytest -q"
    )
    assert (
        format_step_summary(
            {
                "step_index": 4,
                "step_type": "run_command",
                "tool_name": "run_command",
                "state": "canceled",
                "error": "permission denied",
            },
            label="run_command",
        )
        == "step 4 run_command [CANCELED] — permission denied"
    )
    assert (
        format_step_summary(
            {"step_index": 5, "step_type": "agent_response", "state": "done"},
            label="agent_response",
        )
        == "step 5 agent_response [DONE]"
    )


def test_turn_step_tracker_states_ordering_and_mid_tool() -> None:
    tracker = TurnStepTracker()
    assert tracker.ended_mid_tool() is False
    assert tracker.format_last_step() == ""

    # Non-terminal step is ignored
    tracker.record(
        {"step_index": 1, "step_type": "tool", "tool_name": "run_command", "state": "RUNNING"}
    )
    assert tracker.total_terminal_steps == 0

    # Tool step finishes as DONE -> mid-tool
    tracker.record(
        {"step_index": 5, "step_type": "tool", "tool_name": "run_command", "state": "DONE"},
        label="which claude",
    )
    assert tracker.ended_mid_tool() is True
    assert tracker.format_last_step() == "step 5 run_command [DONE]: which claude"

    # Out-of-order lower index does not replace last_step, but failure is recorded once
    tracker.record(
        {"step_index": 3, "step_type": "tool", "tool_name": "run_command", "state": "CANCELED"},
        label="find .",
    )
    tracker.record(
        {"step_index": 3, "step_type": "tool", "tool_name": "run_command", "state": "CANCELED"},
        label="find .",
    )
    assert tracker.last_step is not None
    assert tracker.last_step["step_index"] == 5
    assert len(tracker.failed_steps) == 1
    assert "[CANCELED]" in tracker.failed_steps[0]

    # agent_response clears mid-tool
    tracker.record({"step_index": 6, "step_type": "agent_response", "state": "DONE"})
    assert tracker.ended_mid_tool() is False

    # finish prevents ended_mid_tool even if a higher-index tool appears
    tracker.record({"step_index": 7, "step_type": "finish", "state": "DONE"})
    tracker.record(
        {"step_index": 8, "step_type": "tool", "tool_name": "read_file", "state": "DONE"}
    )
    assert tracker.saw_finish is True
    assert tracker.ended_mid_tool() is False


def test_diagnose_turn_outcome_error_and_valid_paths() -> None:
    tracker = TurnStepTracker()

    ok, err, clear = diagnose_turn_outcome(
        result=_result(status="ERROR", error="boom"),
        tracker=tracker,
        schema_required=True,
        resumed=False,
        agent_name="agy",
        mode="auto",
        skip_permissions=False,
    )
    assert (ok, err, clear) == (False, "boom", False)

    ok2, err2, clear2 = diagnose_turn_outcome(
        result=_result(status="ERROR", error="", return_code=2),
        tracker=tracker,
        schema_required=True,
        resumed=False,
        agent_name="agy",
        mode="auto",
        skip_permissions=False,
    )
    assert ok2 is False
    assert err2 == "agy exited with status=ERROR, rc=2"
    assert clear2 is False

    # Valid schema turn and valid non-schema turn
    assert diagnose_turn_outcome(
        result=_result(status="SUCCESS", structured_output={"verdict": "APPROVE"}),
        tracker=tracker,
        schema_required=True,
        resumed=False,
        agent_name="agy",
        mode="auto",
        skip_permissions=False,
    ) == (True, "", False)
    assert diagnose_turn_outcome(
        result=_result(status="SUCCESS", structured_output=None),
        tracker=tracker,
        schema_required=False,
        resumed=False,
        agent_name="agy",
        mode="auto",
        skip_permissions=False,
    ) == (True, "", False)


def test_diagnose_turn_outcome_stale_resumed_output() -> None:
    # Failed step + accept-edits + stderr -> rejected and cleared
    failed_tracker = TurnStepTracker()
    failed_tracker.record(
        {"step_index": 12, "step_type": "tool", "tool_name": "run_command", "state": "ERROR"},
        label="pytest -q",
    )
    ok, err, clear = diagnose_turn_outcome(
        result=_result(
            status="SUCCESS",
            structured_output={"status": "done", "summary": "stale"},
            stderr="permission denied",
        ),
        tracker=failed_tracker,
        schema_required=True,
        resumed=True,
        agent_name="agy",
        mode="accept-edits",
        skip_permissions=False,
    )
    assert ok is False
    assert clear is True
    assert "ignoring stale structured output" in err
    assert "last failed step: step 12" in err
    assert "--mode accept-edits" in err
    assert "stderr: permission denied" in err

    # DONE tool abort in auto mode (no accept-edits hint, no stderr)
    done_tracker = TurnStepTracker()
    done_tracker.record(
        {"step_index": 20, "step_type": "tool", "tool_name": "run_command", "state": "DONE"},
        label="which claude",
    )
    ok2, err2, clear2 = diagnose_turn_outcome(
        result=_result(status="SUCCESS", structured_output={"status": "done"}),
        tracker=done_tracker,
        schema_required=True,
        resumed=True,
        agent_name="agy",
        mode="auto",
        skip_permissions=True,
    )
    assert ok2 is False
    assert clear2 is True
    assert "aborted after step 20" in err2
    assert "accept-edits" not in err2
    assert "stderr:" not in err2

    # Resumed turn ending on agent_response stays valid
    resp_tracker = TurnStepTracker()
    resp_tracker.record({"step_index": 5, "step_type": "agent_response", "state": "DONE"})
    assert diagnose_turn_outcome(
        result=_result(status="SUCCESS", structured_output={"status": "done"}),
        tracker=resp_tracker,
        schema_required=True,
        resumed=True,
        agent_name="agy",
        mode="auto",
        skip_permissions=False,
    ) == (True, "", False)


def test_diagnose_turn_outcome_missing_structured_output_variants() -> None:
    # 1) Failed step + accept-edits hint + stderr + response
    t_fail = TurnStepTracker()
    t_fail.record(
        {"step_index": 9, "step_type": "tool", "tool_name": "run_command", "state": "CANCELED"},
        label="gh api foo",
    )
    ok, err, clear = diagnose_turn_outcome(
        result=_result(
            status="SUCCESS",
            structured_output=None,
            error="denied actions: run_command",
            stderr="step canceled",
            response_text="Sorry, I could not run that.",
        ),
        tracker=t_fail,
        schema_required=True,
        resumed=False,
        agent_name="agy",
        mode="accept-edits",
        skip_permissions=False,
    )
    assert ok is False
    assert clear is False
    assert "denied actions: run_command" in err
    assert "last failed step: step 9" in err
    assert "--mode accept-edits" in err
    assert "stderr: step canceled" in err
    assert "response: Sorry, I could not run that." in err

    # 2) Mid-tool DONE abort (like Task #38)
    t_mid = TurnStepTracker()
    t_mid.record(
        {"step_index": 20, "step_type": "tool", "tool_name": "run_command", "state": "DONE"},
        label="which claude codex",
    )
    ok2, err2, _ = diagnose_turn_outcome(
        result=_result(status="SUCCESS", structured_output=None),
        tracker=t_mid,
        schema_required=True,
        resumed=False,
        agent_name="agy",
        mode="accept-edits",
        skip_permissions=False,
    )
    assert ok2 is False
    assert "missing structured output" in err2
    assert "turn aborted after step 20 run_command [DONE]: which claude codex" in err2
    assert "--mode accept-edits" in err2

    # 3) Non-tool last step (e.g. agent_response) without hint
    t_resp = TurnStepTracker()
    t_resp.record({"step_index": 2, "step_type": "agent_response", "state": "DONE"})
    ok3, err3, _ = diagnose_turn_outcome(
        result=_result(status="SUCCESS", structured_output=None),
        tracker=t_resp,
        schema_required=True,
        resumed=False,
        agent_name="agy",
        mode="auto",
        skip_permissions=False,
    )
    assert ok3 is False
    assert err3 == "missing structured output; last step: step 2 agent_response [DONE]"


def test_diagnose_followup_outcome_variants() -> None:
    empty = TurnStepTracker()

    # Success from response_text or streamed_text
    assert diagnose_followup_outcome(
        result=_result(status="SUCCESS", response_text="Done!"),
        streamed_text="",
        tracker=empty,
        agent_name="agy",
        mode="auto",
        skip_permissions=False,
    ) == ("success", "Done!", "")
    assert diagnose_followup_outcome(
        result=_result(status="SUCCESS", response_text=""),
        streamed_text="Streamed reply",
        tracker=empty,
        agent_name="agy",
        mode="auto",
        skip_permissions=False,
    ) == ("success", "Streamed reply", "")

    # Error with explicit message and stderr
    st, reply, err = diagnose_followup_outcome(
        result=_result(status="ERROR", error="cli failed", stderr="fatal details"),
        streamed_text="",
        tracker=empty,
        agent_name="agy",
        mode="auto",
        skip_permissions=False,
    )
    assert st == "error"
    assert reply == err
    assert err == "cli failed; stderr: fatal details"

    # Error with failed step and accept-edits hint
    t_fail = TurnStepTracker()
    t_fail.record(
        {"step_index": 4, "step_type": "tool", "tool_name": "run_command", "state": "ERROR"},
        label="pytest",
    )
    st2, reply2, err2 = diagnose_followup_outcome(
        result=_result(status="SUCCESS", response_text=""),
        streamed_text="",
        tracker=t_fail,
        agent_name="agy",
        mode="accept-edits",
        skip_permissions=False,
    )
    assert st2 == "error"
    assert "after failed step 4" in err2
    assert "--mode accept-edits" in err2
    assert reply2 == err2

    # Error ending mid-tool with DONE state
    t_mid = TurnStepTracker()
    t_mid.record(
        {"step_index": 7, "step_type": "tool", "tool_name": "run_command", "state": "DONE"},
        label="find .",
    )
    st3, _, err3 = diagnose_followup_outcome(
        result=_result(status="SUCCESS", response_text=""),
        streamed_text="",
        tracker=t_mid,
        agent_name="agy",
        mode="auto",
        skip_permissions=False,
    )
    assert st3 == "error"
    assert "after step 7 run_command [DONE]: find ." in err3

    # Error with no steps and no error text
    st4, _, err4 = diagnose_followup_outcome(
        result=_result(status="SUCCESS", response_text=""),
        streamed_text="",
        tracker=empty,
        agent_name="agy",
        mode="auto",
        skip_permissions=False,
    )
    assert st4 == "error"
    assert err4 == "Follow-up turn returned no response text."
