"""Unit tests for canonical 6-phase task progress stages and inference."""

from __future__ import annotations

from atc.progress import PROGRESS_STAGES, STAGE_KEYS, build_task_progress, infer_step_stage


def test_canonical_progress_stages() -> None:
    assert STAGE_KEYS == ("triage", "plan", "implement", "test", "review", "done")
    assert [s["label"] for s in PROGRESS_STAGES] == [
        "Triaging",
        "Planning",
        "Implementing",
        "Testing",
        "Reviewing",
        "Done",
    ]


def test_infer_step_stage_transitions() -> None:
    # Review turn always stays in review
    assert (
        infer_step_stage(
            "tool", "run_command", "uv run pytest", current_stage="triage", turn_kind="review"
        )
        == "review"
    )
    # Follow-up preserves valid current stage or defaults to implement
    assert (
        infer_step_stage(
            "tool", "read_file", "a.py", current_stage="review", turn_kind="followup"
        )
        == "review"
    )
    assert (
        infer_step_stage("tool", "read_file", "a.py", current_stage="", turn_kind="followup")
        == "implement"
    )

    # Initial implement step stays triage, step >= 2 moves to plan
    assert (
        infer_step_stage(
            "tool",
            "read_file",
            "README.md",
            current_stage="triage",
            turn_kind="implement",
            step_index=1,
        )
        == "triage"
    )
    assert (
        infer_step_stage(
            "tool",
            "read_file",
            "src/app.py",
            current_stage="triage",
            turn_kind="implement",
            step_index=2,
        )
        == "plan"
    )
    assert (
        infer_step_stage(
            "tool",
            "update_steps",
            "update_steps (0/3 done)",
            current_stage="triage",
            turn_kind="implement",
            step_index=1,
        )
        == "plan"
    )
    assert (
        infer_step_stage(
            "plan",
            "",
            "plan",
            current_stage="implement",
            turn_kind="implement",
            step_index=4,
        )
        == "implement"
    )

    # Non-test command in triage at step >= 2 moves to plan; otherwise preserves current stage
    assert (
        infer_step_stage(
            "tool",
            "run_command",
            "git status",
            current_stage="triage",
            turn_kind="implement",
            step_index=2,
        )
        == "plan"
    )
    assert (
        infer_step_stage(
            "tool",
            "run_command",
            "ls -la",
            current_stage="implement",
            turn_kind="implement",
            step_index=5,
        )
        == "implement"
    )

    # Editing tools transition to implement
    for tool in ("edit_file", "write_file", "replace_file_content"):
        assert (
            infer_step_stage(
                "tool",
                tool,
                "src/app.py",
                current_stage="plan",
                turn_kind="implement",
                step_index=3,
            )
            == "implement"
        )

    # Test/lint/push commands transition to test
    for cmd in (
        "uv run pytest -q",
        "uv run ruff check .",
        "npm test",
        "pnpm run test",
        "make check",
        "cargo test",
        "go test ./...",
        "git push origin feat/x",
    ):
        assert (
            infer_step_stage(
                "tool",
                "run_command",
                cmd,
                current_stage="implement",
                turn_kind="implement",
                step_index=6,
            )
            == "test"
        )

    # Fix turn defaults to implement when current_stage is invalid
    assert (
        infer_step_stage("agent_response", "", "", current_stage="", turn_kind="fix")
        == "implement"
    )


def test_build_task_progress_statuses_and_persisted_stage() -> None:
    queued = build_task_progress(
        {"status": "queued", "phase": "implement", "stage": "triage", "round": 1, "max_rounds": 3}
    )
    assert queued["current_stage"] == "triage"
    assert queued["current_index"] == 0
    assert queued["percent"] == 0
    assert queued["state"] == "queued"
    assert queued["detail"] == "Queued · Triaging"
    assert queued["steps"][0]["state"] == "queued"
    assert all(s["state"] == "pending" for s in queued["steps"][1:])

    implementing = build_task_progress(
        {
            "status": "implementing",
            "phase": "implement",
            "stage": "implement",
            "round": 1,
            "max_rounds": 3,
        }
    )
    assert implementing["current_stage"] == "implement"
    assert implementing["current_index"] == 2
    assert implementing["percent"] == 42
    assert implementing["state"] == "active"
    assert implementing["detail"] == "Implementing · Round 1/3"
    assert [s["state"] for s in implementing["steps"]] == [
        "completed",
        "completed",
        "active",
        "pending",
        "pending",
        "pending",
    ]

    fixing = build_task_progress(
        {
            "status": "fixing",
            "phase": "fix",
            "stage": "implement",
            "round": 2,
            "max_rounds": 3,
        }
    )
    assert fixing["is_fixing"] is True
    assert fixing["detail"] == "Implementing · Fix round 2/3"

    reviewing_override = build_task_progress(
        {
            "status": "reviewing",
            "phase": "review",
            "stage": "implement",
            "round": 1,
            "max_rounds": 3,
        }
    )
    assert reviewing_override["current_stage"] == "review"
    assert reviewing_override["percent"] == 75

    waiting_quota = build_task_progress(
        {
            "status": "waiting_quota",
            "phase": "review",
            "stage": "review",
            "round": 1,
            "max_rounds": 3,
        }
    )
    assert waiting_quota["state"] == "paused"
    assert waiting_quota["detail"] == "Waiting quota · Reviewing"

    approved = build_task_progress(
        {"status": "approved", "phase": "done", "stage": "done", "round": 1, "max_rounds": 3}
    )
    assert approved["current_stage"] == "done"
    assert approved["percent"] == 100
    assert approved["state"] == "completed"
    assert approved["detail"] == "Done · PR approved"
    assert all(s["state"] == "completed" for s in approved["steps"])

    manual_done = build_task_progress(
        {"status": "done", "phase": "done", "stage": "done", "round": 1, "max_rounds": 3}
    )
    assert manual_done["percent"] == 100
    assert manual_done["state"] == "completed"
    assert manual_done["detail"] == "Done · Marked manually"
    assert all(s["state"] == "completed" for s in manual_done["steps"])

    plan_done = build_task_progress(
        {
            "status": "done",
            "phase": "done",
            "stage": "done",
            "artifact_type": "plan",
            "plan_status": "approved",
            "round": 1,
            "max_rounds": 3,
        }
    )
    assert plan_done["state"] == "completed"
    assert plan_done["detail"] == "Done · Plan approved"

    awaiting_input = build_task_progress(
        {
            "status": "awaiting_input",
            "phase": "implement",
            "stage": "triage",
            "round": 1,
            "max_rounds": 3,
        }
    )
    assert awaiting_input["state"] == "paused"
    assert awaiting_input["detail"] == "Awaiting input · Triaging"

    awaiting_plan = build_task_progress(
        {
            "status": "awaiting_approval",
            "phase": "implement",
            "stage": "triage",
            "round": 1,
            "max_rounds": 3,
        }
    )
    assert awaiting_plan["current_stage"] == "plan"
    assert awaiting_plan["state"] == "paused"
    assert awaiting_plan["detail"] == "Awaiting plan approval · Planning"

    halted = build_task_progress(
        {
            "status": "needs_human",
            "phase": "implement",
            "stage": "test",
            "round": 1,
            "max_rounds": 3,
        }
    )
    assert halted["current_stage"] == "test"
    assert halted["state"] == "halted"
    assert halted["detail"] == "Stopped at Testing · Round 1/3"
    assert [s["state"] for s in halted["steps"]] == [
        "completed",
        "completed",
        "completed",
        "halted",
        "pending",
        "pending",
    ]

    cancelled = build_task_progress(
        {
            "status": "cancelled",
            "phase": "implement",
            "stage": "implement",
            "round": 1,
            "max_rounds": 3,
        }
    )
    assert cancelled["state"] == "cancelled"
    assert cancelled["detail"] == "Cancelled at Implementing"

    unknown = build_task_progress({"status": "mystery", "phase": "implement", "stage": "triage"})
    assert unknown["state"] == "queued"


def test_build_task_progress_legacy_fallbacks() -> None:
    # Legacy queued task with no stage
    assert (
        build_task_progress({"status": "queued", "phase": "implement", "stage": ""})[
            "current_stage"
        ]
        == "triage"
    )
    # Legacy phase=done but failed/needs_human
    assert (
        build_task_progress({"status": "needs_human", "phase": "done", "stage": ""})[
            "current_stage"
        ]
        == "review"
    )
    # Legacy pre-review check failure
    assert (
        build_task_progress(
            {
                "status": "needs_human",
                "phase": "review",
                "stage": "",
                "error_message": "Pre-review automated checks failed (pytest)",
            }
        )["current_stage"]
        == "test"
    )
    # Legacy review task without check error
    assert (
        build_task_progress({"status": "needs_human", "phase": "review", "stage": ""})[
            "current_stage"
        ]
        == "review"
    )
    # Legacy pre-push error
    assert (
        build_task_progress(
            {
                "status": "needs_human",
                "phase": "implement",
                "stage": "",
                "error_message": "git push failed: pre-push hook",
            }
        )["current_stage"]
        == "test"
    )
    # Legacy task with worktree dir / conv id
    assert (
        build_task_progress(
            {"status": "needs_human", "phase": "implement", "stage": "", "worktree_dir": "/wt"}
        )["current_stage"]
        == "implement"
    )
    # Legacy task replaying recorded steps
    replayed = build_task_progress(
        {"status": "needs_human", "phase": "implement", "stage": "", "worktree_dir": "/wt"},
        steps=[
            {"step_index": 1, "step_type": "tool", "tool_name": "read_file", "label": "a.py"},
            {"step_index": 2, "step_type": "tool", "tool_name": "edit_file", "label": "a.py"},
            {
                "step_index": 3,
                "step_type": "tool",
                "tool_name": "run_command",
                "label": "uv run pytest",
            },
        ],
    )
    assert replayed["current_stage"] == "test"
    # Legacy failed implement with no worktree/steps -> triage
    assert (
        build_task_progress(
            {
                "status": "failed",
                "phase": "implement",
                "stage": "",
                "error_message": "worktree error",
            }
        )["current_stage"]
        == "triage"
    )
