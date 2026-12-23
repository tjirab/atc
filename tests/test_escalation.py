"""Tests for escalation diagnostics, highlight extraction, and GitHub comment formatting."""

from __future__ import annotations

from pathlib import Path

import pytest

from atc.escalation import (
    analyze_escalation,
    extract_error_highlights,
    format_escalation_comment,
)


def test_extract_error_highlights_filters_noise_and_surfaces_root_causes() -> None:
    raw = (
        "=============================================\n"
        "Running pre-push validation checks...\n"
        "........................................................................ [  4%]\n"
        "...................................................................F.... [ 30%]\n"
        "warning: `VIRTUAL_ENV=/Users/dev/atc/.venv` does not match the project environment path "
        "`.venv` and will be ignored\n"
        "E   ModuleNotFoundError: No module named 'sqlmesh'\n"
        "FAILED packages/tff-core/tests/test_adapter.py::test_sqlmesh_adapter - "
        "ModuleNotFoundError\n"
        "================== 12 failed, 1660 passed, 2 errors in 7.11s ===================\n"
        "❌ Error: Unit tests failed. Push aborted.\n"
        "error: failed to push some refs to 'https://github.com/org/repo.git'\n"
    )
    highlights = extract_error_highlights(raw)
    assert any("ModuleNotFoundError: No module named 'sqlmesh'" in h for h in highlights)
    assert any("12 failed, 1660 passed" in h for h in highlights)
    assert any("Unit tests failed" in h for h in highlights)
    assert not any("VIRTUAL_ENV=" in h for h in highlights)
    assert not any("[  4%]" in h for h in highlights)
    assert not any(set(h) <= {"="} for h in highlights)

    # Fallback when no tier patterns match
    plain = "line one\nline two\nline three\nline four\nline five"
    fb = extract_error_highlights(plain)
    assert fb == ["line one", "line two", "line four", "line five"]
    assert extract_error_highlights("") == []


@pytest.mark.parametrize(
    ("status", "error_message", "expected_code"),
    [
        (
            "needs_human",
            "Auto-commit/push failed: git push failed: Running pre-push validation checks...\n"
            "E   ModuleNotFoundError: No module named 'sqlmesh'\n"
            "12 failed, 1660 passed in 7.11s",
            "git_push_hook_failed",
        ),
        (
            "needs_human",
            "Auto-commit/push failed: git push failed: Authentication failed for 'https://github.com/x'",
            "git_push_failed",
        ),
        (
            "needs_human",
            "Auto-commit/push failed: git commit failed: ruff check failed",
            "git_commit_failed",
        ),
        (
            "needs_human",
            "Auto-commit/push failed: No commits ahead of main for #5.",
            "no_changes",
        ),
        (
            "needs_human",
            "Automated checks failed on PR #9 after 3 rounds.",
            "checks_failed",
        ),
        (
            "needs_human",
            "CI checks failed on PR #9 (1 check(s) failed: test (3.13)).",
            "ci_checks_failed",
        ),
        (
            "needs_human",
            "PR #556 has merge conflicts with `main` (CI checks cannot run until resolved).",
            "pr_merge_conflict",
        ),
        (
            "needs_human",
            "Failed to prepare merge of `origin/main` into `feat/542`: git fetch failed",
            "pr_merge_conflict",
        ),
        (
            "needs_human",
            "Failed to commit/push fix round 2: "
            "Unresolved merge conflict markers remain in: manifest.py",
            "pr_merge_conflict",
        ),
        (
            "needs_human",
            "CI checks timed out on PR #9: CI checks timed out after 600s",
            "ci_checks_timeout",
        ),
        (
            "needs_human",
            "CI checks could not be verified on PR #9: gh api failed",
            "ci_checks_timeout",
        ),
        (
            "needs_human",
            "Automated review did not approve PR #9 after 3 rounds.",
            "review_rounds_exhausted",
        ),
        (
            "needs_human",
            "Draft PR creation failed: HTTP 403",
            "pr_creation_failed",
        ),
        (
            "failed",
            "Failed to provision worktree: git worktree add failed",
            "worktree_failed",
        ),
        (
            "needs_human",
            "Worker reported blocked during fix round 2: missing API key",
            "worker_blocked",
        ),
        (
            "failed",
            "Review round 1 failed: missing structured output",
            "review_agent_error",
        ),
        (
            "failed",
            "Worker failed during implementation: CLI timeout",
            "agent_error",
        ),
        (
            "cancelled",
            "Cancelled by user",
            "cancelled",
        ),
        (
            "needs_human",
            "Unexpected condition occurred",
            "unknown",
        ),
        (
            "needs_human",
            "Automated checks failed on PR #22 after 3 rounds.\n"
            "FAILED test_merge_conflict - PR #556 has merge conflicts",
            "checks_failed",
        ),
        (
            "needs_human",
            "Automated review did not approve PR #22 after 3 rounds.\n"
            "**Summary**: False-positive merge conflict matching",
            "review_rounds_exhausted",
        ),
        (
            "needs_human",
            "CI checks failed on PR #22 (1 check(s) failed: test).\nFAILED test_merge_conflict",
            "ci_checks_failed",
        ),
        (
            "needs_human",
            "Worker reported blocked during fix round 1: unsure about merge conflict fixture",
            "worker_blocked",
        ),
    ],
)
def test_analyze_escalation_classification_and_ctas(
    tmp_path: Path, status: str, error_message: str, expected_code: str
) -> None:
    wt = tmp_path / "wt"
    wt.mkdir()
    task = {
        "id": 15,
        "issue_number": 548,
        "issue_url": "https://github.com/org/repo/issues/548",
        "pr_number": 0 if expected_code != "review_rounds_exhausted" else 9,
        "pr_url": "" if expected_code != "review_rounds_exhausted" else "https://github.com/org/repo/pull/9",
        "status": status,
        "phase": "implement",
        "round": 1,
        "max_rounds": 3,
        "branch": "chore/548-demo",
        "worktree_dir": str(wt),
        "worker_conv_id": "conv-1234",
        "agent_provider": "agy",
        "blocking_issues": (
            ["Existing blocking note"] if expected_code == "review_rounds_exhausted" else []
        ),
        "error_message": error_message,
    }
    diag = analyze_escalation(task)
    assert diag is not None
    assert diag["code"] == expected_code
    assert diag["severity"] == ("warn" if status == "cancelled" else "danger")
    assert diag["title"]
    assert diag["why"]
    assert diag["retry_behavior"]
    cmds = [a["command"] for a in diag["actions"] if a["kind"] == "command"]
    assert "agy --resume conv-1234" in cmds
    assert f"cd {wt}" in cmds
    if expected_code == "pr_merge_conflict":
        wt_action = next(a for a in diag["actions"] if a["label"] == "Open task worktree locally")
        assert "without rebasing" in wt_action["description"]


def test_analyze_escalation_returns_none_for_active_or_approved() -> None:
    assert analyze_escalation({"status": "approved"}) is None
    assert analyze_escalation({"status": "running"}) is None
    assert analyze_escalation({"status": "queued"}) is None


def test_format_escalation_comment_is_structured_and_bounded() -> None:
    huge_tail = "\n".join(f"noise line {i}" for i in range(900))
    reason = (
        "Auto-commit/push failed: git push failed: Running pre-push validation checks...\n"
        f"{huge_tail}\n"
        "E   ModuleNotFoundError: No module named 'sqlmesh'\n"
        "12 failed, 1660 passed in 7.11s\n"
        "```tick fence test```"
    )
    task = {
        "id": 15,
        "issue_number": 548,
        "pr_number": 0,
        "status": "needs_human",
        "phase": "implement",
        "round": 1,
        "max_rounds": 3,
        "branch": "chore/548-demo",
        "worktree_dir": "/tmp/wt-548",
        "worker_conv_id": "conv-548",
        "agent_provider": "agy",
    }
    comment = format_escalation_comment(task, reason)
    assert "### Action Needed: Git push blocked by pre-push checks/tests" in comment
    assert "**Key Highlights**:" in comment
    assert "ModuleNotFoundError: No module named 'sqlmesh'" in comment
    assert "**Next Steps**:" in comment
    assert "agy --resume conv-548" in comment
    assert "<details><summary>Error details</summary>" in comment
    assert "````" in comment  # backtick-safe fencing
    assert len(comment) < 5500
