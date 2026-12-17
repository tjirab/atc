"""Prompt builders for worker implementation, fresh review, and fix rounds."""

from __future__ import annotations


def build_worker_prompt(item_id: str | int) -> str:
    """Build the `/process-task` prompt with unattended draft-PR guardrails."""
    return (
        f"/process-task {item_id}\n\n"
        "Unattended runner overrides (mandatory):\n"
        "1. Follow /process-task in an isolated git worktree, running the repository's own "
        "configured checks (check Makefile / pyproject.toml / package.json for actual lint, "
        "typecheck, test, and coverage commands).\n"
        "2. Open the pull request as a DRAFT using `gh pr create --draft ...` "
        "(never merge or push directly to main).\n"
        "3. If blocked by missing credentials, ambiguous requirements, or unresolvable test "
        "failures, set `status` to \"blocked\" and explain why in `summary`.\n"
        "4. Return absolute `worktree_dir`, `branch`, `pr_number`, and `pr_url` in the final "
        "JSON response.\n"
    )


def build_review_prompt(review_id: str | int, queue_label: str) -> str:
    """Build the fresh `/review` prompt forbidding code edits and self-feeding labels."""
    return (
        f"/review {review_id}\n\n"
        "Unattended runner overrides (mandatory):\n"
        "1. Run the repository's own automated checks (inspect Makefile / pyproject.toml / "
        "package.json if scripts differ from the skill template).\n"
        "2. Do NOT edit code, create commits, push, or merge the PR.\n"
        "3. For any non-blocking follow-up GitHub issues you create with `gh issue create`, "
        f"do NOT attach the '{queue_label}' label so the queue does not self-feed.\n"
        "4. Set `verdict` to \"APPROVE\" ONLY if all blocking checks pass and "
        "`blocking_issues` is empty; otherwise set \"REQUEST_CHANGES\" with concrete, "
        "actionable items in `blocking_issues`.\n"
    )


def build_fix_prompt(
    review_id: str | int,
    round_num: int,
    review_summary: str,
    blocking_issues: list[str],
) -> str:
    """Build the resumed-worker fix prompt from reviewer findings."""
    bullets = "\n".join(f"- {item}" for item in blocking_issues)
    return (
        f"Automated /review round {round_num} for PR #{review_id} returned REQUEST_CHANGES.\n\n"
        f"Review summary: {review_summary}\n\n"
        "Address ALL of the following blocking issues in the existing worktree:\n"
        f"{bullets}\n\n"
        "After fixing:\n"
        "1. Re-run the repository's lint, tests, and diff-coverage checks until all pass.\n"
        "2. Commit and push to the existing PR branch (keep the PR in draft; never merge or "
        "push to main).\n"
        "3. Return the updated JSON summary with `status` (\"done\" or \"blocked\"), "
        "`pr_number`, `pr_url`, `branch`, `worktree_dir`, and `summary`.\n"
    )
