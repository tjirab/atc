"""Prompt builders and built-in skill loaders for worker, review, and fix turns."""

from __future__ import annotations

import re

from atc.config import SKILLS_DIR

_FRONTMATTER_RE = re.compile(r"\A---\r?\n.*?\r?\n---\r?\n*", re.DOTALL)


def load_builtin_skill(name: str) -> str:
    """Read a bundled `SKILL.md` file and strip its leading YAML frontmatter."""
    skill_path = SKILLS_DIR / name / "SKILL.md"
    raw = skill_path.read_text(encoding="utf-8")
    return _FRONTMATTER_RE.sub("", raw, count=1).strip()


def build_worker_prompt(item_id: str | int, *, command: str = "") -> str:
    """Build the worker implementation prompt with unattended draft-PR guardrails."""
    prefix = command.strip()
    overrides = (
        "Unattended runner overrides (mandatory):\n"
        "1. Implement the task in an isolated git worktree, running the repository's own "
        "configured checks (check Makefile / pyproject.toml / package.json for actual lint, "
        "typecheck, test, and coverage commands).\n"
        "2. Open the pull request as a DRAFT using `gh pr create --draft ...` "
        "(never merge or push directly to main).\n"
        "3. If blocked by missing credentials, ambiguous requirements, or unresolvable test "
        "failures, set `status` to \"blocked\" and explain why in `summary`.\n"
        "4. Return absolute `worktree_dir`, `branch`, `pr_number`, and `pr_url` in the final "
        "JSON response.\n"
    )
    if prefix:
        return f"{prefix} {item_id}\n\n{overrides}"

    workflow = load_builtin_skill("process-task")
    return (
        f"Implement task/issue #{item_id} following the workflow below.\n\n"
        f"{overrides}\n"
        f"{workflow}\n"
    )


def build_review_prompt(
    review_id: str | int,
    queue_label: str,
    *,
    command: str = "",
) -> str:
    """Build the fresh code-review prompt forbidding code edits and self-feeding labels."""
    prefix = command.strip()
    overrides = (
        "Unattended runner overrides (mandatory):\n"
        "1. Run the repository's own automated checks (inspect Makefile / pyproject.toml / "
        "package.json if scripts differ from any default template).\n"
        "2. Do NOT edit code, create commits, push, or merge the PR.\n"
        "3. For any non-blocking follow-up issues you create, "
        f"do NOT attach the '{queue_label}' label so the queue does not self-feed.\n"
        "4. Set `verdict` to \"APPROVE\" ONLY if all blocking checks pass and "
        "`blocking_issues` is empty; otherwise set \"REQUEST_CHANGES\" with concrete, "
        "actionable items in `blocking_issues`.\n"
    )
    if prefix:
        return f"{prefix} {review_id}\n\n{overrides}"

    workflow = load_builtin_skill("review")
    return (
        f"Conduct a rigorous, objective code review of PR #{review_id} "
        "following the workflow below.\n\n"
        f"{overrides}\n"
        f"{workflow}\n"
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
        f"Automated review round {round_num} for PR #{review_id} returned REQUEST_CHANGES.\n\n"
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
