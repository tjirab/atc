"""Prompt builders and built-in skill loaders for worker, review, and fix turns."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from atc.config import SKILLS_DIR

if TYPE_CHECKING:
    from atc.providers.base import ReviewContext, WorkItem
    from atc.workflow import CheckResult, MergePrepResult

_FRONTMATTER_RE = re.compile(r"\A---\r?\n.*?\r?\n---\r?\n*", re.DOTALL)
_CONFLICT_BASE_RE = re.compile(r"has merge conflicts with `([^`]+)`")
_MAX_ISSUE_BODY_CHARS = 12_000


def load_builtin_skill(name: str) -> str:
    """Read a bundled `SKILL.md` file and strip its leading YAML frontmatter."""
    skill_path = SKILLS_DIR / name / "SKILL.md"
    raw = skill_path.read_text(encoding="utf-8")
    return _FRONTMATTER_RE.sub("", raw, count=1).strip()


def _format_work_item_section(item: WorkItem) -> str:
    labels_str = ", ".join(item.labels) if item.labels else "(none)"
    body = (item.body or "").strip()
    if len(body) > _MAX_ISSUE_BODY_CHARS:
        body = f"{body[:_MAX_ISSUE_BODY_CHARS]}\n\n... (issue body truncated)"
    return (
        f"## Pre-fetched Issue #{item.id}\n"
        f"- **Title**: {item.title}\n"
        f"- **URL**: {item.url or '-'}\n"
        f"- **Labels**: {labels_str}\n\n"
        f"{body or '(no description)'}\n"
    )


def _build_artifact_guidance(artifact_mode: str) -> str:
    mode = (artifact_mode or "auto").strip().lower()
    if mode == "plan":
        return (
            "\n## Output Artifact Policy (`plan`)\n"
            "Do NOT edit repository files or implement code yet. Research the codebase, "
            "refine requirements, and produce a complete, reviewable implementation plan:\n"
            "- Return `status`: `\"plan_ready\"`, `artifact_type`: `\"plan\"`, and the full "
            "Markdown plan in `plan_markdown`.\n"
            "- If critical requirements or decisions are ambiguous, return `status`: "
            "`\"needs_input\"` with concise structured `questions` (`id`, `question`, optional "
            "`context`, `options` with `label`/`description`, `recommended`, `allow_multiple`) "
            "so `atc` can ask the user in the dashboard GUI.\n"
        )
    if mode == "pr":
        return (
            "\n## Output Artifact Policy (`pr`)\n"
            "Target a pull request (`artifact_type`: `\"pr\"`, `status`: `\"done\"`). "
            "Only if genuinely blocked by ambiguous requirements or user decisions, return "
            "`status`: `\"needs_input\"` with structured `questions` (`id`, `question`, "
            "optional `context`, `options`, `recommended`, `allow_multiple`) so `atc` can ask "
            "the user in the dashboard GUI.\n"
        )
    return (
        "\n## Output Artifact Policy (`auto`)\n"
        "First refine the task and decide the right output artifact before editing code:\n"
        "1. **User Input Needed** (ambiguous/underspecified requirements, competing design "
        "choices, or missing product decisions): Do NOT guess or edit code. Return "
        "`status`: `\"needs_input\"` with concise structured `questions` (`id`, `question`, "
        "optional `context`, `options` with `label`/`description`, `recommended`, "
        "`allow_multiple`) so `atc` asks the user in the dashboard GUI.\n"
        "2. **Reviewable Plan** (issue asks for a plan/RFC/proposal, or involves high-risk / "
        "cross-cutting architecture changes that merit user approval first, unless a plan is "
        "already approved in Human Guidance): Do NOT edit repository files. Return "
        "`status`: `\"plan_ready\"`, `artifact_type`: `\"plan\"`, and the complete Markdown "
        "plan in `plan_markdown`.\n"
        "3. **Pull Request** (clear, well-scoped task, or approved plan in Human Guidance): "
        "Implement, verify, and return `status`: `\"done\"`, `artifact_type`: `\"pr\"`.\n"
    )


def build_worker_prompt(
    item_id: str | int,
    *,
    command: str = "",
    work_item: WorkItem | None = None,
    worktree_dir: Path | None = None,
    branch: str = "",
    default_branch: str = "main",
    auto_git: bool = False,
    human_guidance: str = "",
    artifact_mode: str = "auto",
) -> str:
    """Build the worker implementation prompt with unattended draft-PR guardrails."""
    prefix = command.strip()
    issue_block = f"\n{_format_work_item_section(work_item)}" if work_item else ""
    guidance_text = human_guidance.strip()
    guidance_block = f"\n## Human Guidance\n{guidance_text}\n" if guidance_text else ""
    artifact_block = _build_artifact_guidance(artifact_mode)

    if auto_git and worktree_dir is not None:
        overrides = (
            "Unattended runner overrides (mandatory):\n"
            f"1. Isolated worktree ALREADY provisioned and synced at `{worktree_dir}` "
            f"on branch `{branch}` (base `origin/{default_branch}`). Your working directory "
            "is already inside this worktree.\n"
            "2. Do NOT run `gh issue view`, `git fetch`, `git worktree add`, `uv sync`, "
            "`git commit`, `git push`, or `gh pr create` — `atc` handles all git and "
            "GitHub PR lifecycle steps automatically after you finish.\n"
            "3. Implement focused changes, write tests covering all new/modified lines "
            "(aim for 100% diff coverage), and run the repository's own lint/test checks "
            "until they pass. Read targeted line ranges for large files, run targeted tests "
            "while iterating, and run the full lint/test/diff-coverage suite at most once "
            "after all edits are complete (do not repeat full-suite runs if no files changed "
            "since the last green run).\n"
            "4. Before finishing, perform a security self-check on your changes: ensure "
            "untrusted paths, globs, or configs stay bounded within the project root (reject "
            "absolute paths, `..` traversal, and symlink escapes), subprocesses use argument "
            "arrays without `shell=True`, and no secrets are logged or committed.\n"
            "5. If blocked by missing credentials or unresolvable test failures, set "
            "`status` to \"blocked\" and explain why in `summary`. If blocked by ambiguous "
            "requirements or user decisions, set `status` to \"needs_input\" with `questions` "
            "so `atc` can ask the user in the GUI.\n"
            f"6. Return `worktree_dir` (`{worktree_dir}`), `branch` (`{branch}`), "
            "`pr_number` (`0`), `pr_url` (`\"\"`), a concise 1-2 sentence `summary` (for dashboard "
            "logs), `pr_title` and `commit_message` (conventional `<type>(<scope>): <summary>`, "
            "<=72 chars, do NOT include `(closes #N)` — `atc` adds `Closes #N` to the PR body), "
            "`pr_changes` (markdown bullets with file paths, identifiers, shell variables like "
            "`\"$VAR\"`, and template/workflow expressions like `${{ ... }}` in backticks), "
            "and `verification_notes` (exact lint/test/coverage commands and observed results).\n"
        )
        if prefix:
            return f"{prefix} {item_id}\n\n{overrides}{artifact_block}{guidance_block}{issue_block}"
        return (
            f"Implement task/issue #{item_id} inside the pre-provisioned worktree.\n\n"
            f"{overrides}{artifact_block}{guidance_block}\n"
            "Workflow:\n"
            "1. Inspect the relevant modules, tests, and check configuration "
            "(Makefile / pyproject.toml / package.json / .github/workflows/ / .githooks/).\n"
            "2. Decide the output artifact (`pr` vs. reviewable `plan`), or ask for input if "
            "requirements are ambiguous.\n"
            "3. When proceeding with a PR, write clean, surgical code changes and comprehensive "
            "tests, and run the repository's lint, audit, docs, typecheck, test, and "
            "diff-coverage checks.\n"
            "4. Leave the changes uncommitted (or committed on this feature branch) and "
            "return the structured JSON summary.\n"
            f"{issue_block}"
        )

    overrides = (
        "Unattended runner overrides (mandatory):\n"
        "1. Implement the task in an isolated git worktree, running the repository's own "
        "configured checks (check Makefile / pyproject.toml / package.json / "
        ".github/workflows/ / .githooks/ for actual lint, audit, docs, typecheck, test, "
        "and coverage commands).\n"
        "2. Open the pull request as a DRAFT using `gh pr create --draft ...` "
        "(never merge or push directly to main).\n"
        "3. Before finishing, perform a security self-check on your changes: ensure "
        "untrusted paths, globs, or configs stay bounded within the project root (reject "
        "absolute paths, `..` traversal, and symlink escapes), subprocesses use argument "
        "arrays without `shell=True`, and no secrets are logged or committed.\n"
        "4. Read targeted line ranges when inspecting large files, run targeted tests "
        "while iterating, and run the full lint/test/diff-coverage suite once after edits "
        "are complete.\n"
        "5. If blocked by missing credentials or unresolvable test failures, set `status` "
        "to \"blocked\" and explain why in `summary`. If blocked by ambiguous requirements "
        "or user decisions, set `status` to \"needs_input\" with `questions` so `atc` can "
        "ask the user in the GUI.\n"
        "6. Return absolute `worktree_dir`, `branch`, `pr_number`, and `pr_url` in the final "
        "JSON response.\n"
    )
    if prefix:
        return f"{prefix} {item_id}\n\n{overrides}{artifact_block}{guidance_block}{issue_block}"

    workflow = load_builtin_skill("process-task")
    return (
        f"Implement task/issue #{item_id} following the workflow below.\n\n"
        f"{overrides}{artifact_block}{guidance_block}\n"
        f"{workflow}\n"
        f"{issue_block}"
    )


def build_review_prompt(
    review_id: str | int,
    queue_label: str,
    *,
    command: str = "",
    pr_context: ReviewContext | None = None,
    check_result: CheckResult | None = None,
    issue_context: WorkItem | None = None,
    previous_review: dict[str, Any] | None = None,
) -> str:
    """Build the fresh code-review prompt forbidding code edits and self-feeding labels."""
    prefix = command.strip()
    extra_sections: list[str] = []
    prefetched = bool(pr_context or check_result)
    delta_diff = str(previous_review.get("delta_diff") or "").strip() if previous_review else ""
    has_delta_diff = bool(delta_diff)

    if pr_context:
        base_branch = str(pr_context.get("base_branch") or "main")
        files_list = "\n".join(f"- `{f}`" for f in (pr_context.get("files") or [])) or "- (none)"
        if has_delta_diff:
            diff_section = (
                "### PR Diff\n"
                "Full PR diff omitted because a delta diff since the previous review round is "
                f"included below; run `git diff origin/{base_branch}...HEAD` only if you need "
                "broader context.\n"
            )
        else:
            diff_section = f"### PR Diff\n```diff\n{pr_context.get('diff') or ''}\n```\n"
        extra_sections.append(
            "## Pre-fetched PR Context\n"
            f"- **PR**: #{pr_context.get('number', review_id)} — {pr_context.get('title', '')}\n"
            f"- **Branches**: `{pr_context.get('head_branch', '')}` -> `{base_branch}`\n"
            f"- **Files**:\n{files_list}\n\n"
            f"### PR Description\n{pr_context.get('body') or '(empty)'}\n\n"
            f"{diff_section}"
        )
    if previous_review:
        prev_round = previous_review.get("round") or 1
        prev_lines = [f"## Previous Review Context (Round {prev_round})"]
        prev_summary = str(previous_review.get("summary") or "").strip()
        if prev_summary:
            prev_lines.append(f"- **Previous Summary**: {prev_summary}")
        prev_blocking = [
            str(b).strip() for b in (previous_review.get("blocking_issues") or []) if str(b).strip()
        ]
        if prev_blocking:
            prev_lines.append("- **Previous Blocking Issues**:")
            prev_lines.extend(f"  - {b}" for b in prev_blocking)
        fix_summary = str(previous_review.get("fix_summary") or "").strip()
        if fix_summary:
            prev_lines.append(f"- **Worker Fix Summary**: {fix_summary}")
        if has_delta_diff:
            prev_lines.append(
                f"\n### Delta Diff Since Round {prev_round}\n```diff\n{delta_diff}\n```"
            )
        extra_sections.append("\n".join(prev_lines) + "\n")
    if issue_context:
        extra_sections.append(_format_work_item_section(issue_context))
    if check_result is not None:
        cmds = ", ".join(f"`{c}`" for c in check_result.commands)
        extra_sections.append(
            "## Pre-run Automated Checks\n"
            f"- **Commands**: {cmds}\n"
            f"- **Passed**: {check_result.passed} ({check_result.duration_seconds:.2f}s)\n\n"
            f"```\n{check_result.output}\n```\n"
        )

    context_block = ("\n" + "\n".join(extra_sections)) if extra_sections else ""
    followup_override = (
        "5. This is a follow-up review round: prioritize verifying that EVERY previous "
        "blocking issue is fully resolved and inspect the delta changes for regressions, "
        "security flaws, or test gaps; avoid re-reading untouched files that were already "
        "reviewed unless needed to confirm the fix.\n"
        if previous_review
        else ""
    )

    if prefetched:
        overrides = (
            "Unattended runner overrides (mandatory):\n"
            "1. PR metadata, diff, and repository automated checks have ALREADY been "
            "fetched/run below — do NOT re-run `gh pr view`, `gh pr diff`, `gh issue view`, "
            "or `make check` unless inspecting something omitted/truncated.\n"
            "2. Do NOT edit code, create commits, push, or merge the PR.\n"
            "3. Do NOT run `gh issue create` directly; return any non-blocking follow-up "
            "improvements in `non_blocking_issues` (`[{\"title\", \"body\"}]`) and `atc` "
            f"will create them cleanly without the '{queue_label}' label.\n"
            "4. Set `verdict` to \"APPROVE\" ONLY if all blocking checks pass and "
            "`blocking_issues` is empty; otherwise set \"REQUEST_CHANGES\" with concrete, "
            "actionable items in `blocking_issues`.\n"
            f"{followup_override}"
        )
    else:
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
            f"{followup_override}"
        )

    if prefix:
        return f"{prefix} {review_id}\n\n{overrides}{context_block}"

    if prefetched:
        checklist = (
            "Review Checklist (Four-Pillar Inspection):\n"
            "- **Security**: secrets/logs, injection/sanitization (no `shell=True`, parameterized "
            "SQL), unsafe deserialization, and path/glob/symlink boundaries.\n"
            "- **Performance**: algorithmic complexity, redundant I/O or allocations, "
            "concurrency/locking safety, and resource cleanup.\n"
            "- **Feature & Functional Coverage**: acceptance criteria completeness, "
            "CLI/API/UI consistency, error handling, and documentation parity.\n"
            "- **Test Coverage**: tests for changed code paths, edge cases, and failure paths.\n"
            "- **Strict Separation**: put merge-blocking defects in `blocking_issues` and "
            "optional follow-ups in `non_blocking_issues`. Keep feedback objective and concise.\n"
        )
        return (
            f"Conduct a rigorous, objective code review of PR #{review_id}.\n\n"
            f"{overrides}\n"
            f"{checklist}"
            f"{context_block}"
        )

    workflow = load_builtin_skill("review")
    return (
        f"Conduct a rigorous, objective code review of PR #{review_id} "
        "following the workflow below.\n\n"
        f"{overrides}\n"
        f"{workflow}\n"
        f"{context_block}"
    )


def build_followup_prompt(
    task: dict[str, Any],
    message: str,
    *,
    workdir: Path,
) -> str:
    """Build a conversational follow-up prompt for an existing task session."""
    repo_name = str(task.get("repo_name") or "repo")
    issue_number = int(task.get("issue_number") or 0)
    pr_number = int(task.get("pr_number") or 0)
    branch = str(task.get("branch") or "").strip() or "(current)"
    issue_title = str(task.get("issue_title") or "").strip()

    pr_line = f"- **Pull Request**: #{pr_number}\n" if pr_number > 0 else ""
    title_line = f"- **Title**: {issue_title}\n" if issue_title else ""

    return (
        f"You are continuing work on {repo_name}#{issue_number} inside `{workdir}`.\n\n"
        "## Task Context\n"
        f"- **Issue**: #{issue_number}\n"
        f"{title_line}"
        f"{pr_line}"
        f"- **Branch**: `{branch}`\n"
        f"- **Worktree**: `{workdir}`\n\n"
        "Guidelines:\n"
        "1. Respond directly and clearly in Markdown.\n"
        "2. Inspect or edit files inside this worktree and run checks if requested.\n"
        "3. Never merge a pull request or push directly to `main`/`master`.\n\n"
        "## Follow-Up Request\n"
        f"{message.strip()}\n"
    )


def build_fix_prompt(
    review_id: str | int,
    round_num: int,
    review_summary: str,
    blocking_issues: list[str],
    *,
    worktree_dir: Path | None = None,
    branch: str = "",
    auto_git: bool = False,
    issue_number: str | int | None = None,
    human_guidance: str = "",
    merge_prep: MergePrepResult | None = None,
    fresh_session: bool = False,
    issue_title: str = "",
    changed_files: list[str] | None = None,
) -> str:
    """Build the resumed-worker fix prompt from reviewer findings or hook failures."""
    pr_num = int(review_id or 0)
    guidance_text = human_guidance.strip()
    guidance_block = f"## Human Guidance\n{guidance_text}\n\n" if guidance_text else ""
    fresh_context_block = ""
    if fresh_session:
        fc_lines = ["## Task Context (Fresh Session)"]
        clean_title = issue_title.strip()
        if issue_number and clean_title:
            fc_lines.append(f"- **Issue**: #{issue_number} — {clean_title}")
        elif issue_number:
            fc_lines.append(f"- **Issue**: #{issue_number}")
        clean_files = [str(f).strip() for f in (changed_files or []) if str(f).strip()]
        if clean_files:
            fc_lines.append("- **Changed files on branch**:")
            fc_lines.extend(f"  - `{f}`" for f in clean_files)
        fc_lines.append(
            "This fix turn started in a fresh session to avoid a cold-cache re-prefill. "
            "Inspect only the files needed to address the blocking issues below."
        )
        fresh_context_block = "\n".join(fc_lines) + "\n\n"
    summary_lower = review_summary.strip().lower()
    is_merge_conflict = pr_num > 0 and summary_lower.startswith(
        f"pr #{pr_num} has merge conflicts"
    )
    base_match = _CONFLICT_BASE_RE.search(review_summary)
    conflict_base = (
        merge_prep.base_branch.strip()
        if merge_prep is not None and merge_prep.base_branch.strip()
        else (base_match.group(1).strip() if base_match else "main")
    )

    if merge_prep is not None and merge_prep.status == "conflicts":
        header = (
            f"PR #{review_id} has merge conflicts that block remote CI and merging "
            f"(round {round_num})."
        )
        if merge_prep.conflicted_files:
            files_block = "\n".join(f"- `{path}`" for path in merge_prep.conflicted_files)
        else:
            files_block = "- Inspect `git status` to identify any unmerged files."
        env_hint = (
            f"`atc` has ALREADY fetched `origin/{conflict_base}` and initiated the merge into "
            "this worktree (`MERGE_HEAD` is active).\n\n"
            f"Conflicted files:\n{files_block}\n\n"
            "Instructions:\n"
            "- Edit the conflicted files directly in the worktree to resolve all conflict markers "
            "(`<<<<<<<`, `=======`, `>>>>>>>`).\n"
            "- Do NOT run `git fetch`, `git merge`, `git rebase`, `git commit`, or `git push`.\n\n"
        )
    elif merge_prep is not None and merge_prep.status == "merged_cleanly":
        header = (
            f"PR #{review_id} was cleanly merged with `origin/{conflict_base}` "
            f"(round {round_num})."
        )
        env_hint = (
            f"`atc` has ALREADY fetched and cleanly merged `origin/{conflict_base}` into this "
            "worktree.\n"
            "- Do NOT run `git fetch`, `git merge`, `git rebase`, `git commit`, or `git push`.\n"
            "- Verify the repository tests/checks pass and apply any remaining guidance.\n\n"
        )
    elif merge_prep is not None and merge_prep.status == "already_up_to_date":
        header = (
            f"PR #{review_id} is already up to date with `origin/{conflict_base}` "
            f"(round {round_num})."
        )
        env_hint = (
            f"`atc` fetched `origin/{conflict_base}` and confirmed this branch is already up to "
            "date.\n"
            "- Do NOT run `git merge` or `git rebase`.\n"
            "- Apply any remaining guidance and verify the repository checks pass.\n\n"
        )
    elif pr_num > 0 and summary_lower.startswith("ci checks failed"):
        header = f"Remote CI checks failed on PR #{review_id} (round {round_num})."
        env_hint = (
            "Hint: If tests passed locally but failed in CI, check CI matrix differences "
            "(e.g. Python/Node version behavior, OS differences, strict typecheck/docs/build "
            "steps) shown in the CI logs above.\n\n"
        )
    elif is_merge_conflict:
        header = (
            f"PR #{review_id} has merge conflicts that block remote CI and merging "
            f"(round {round_num})."
        )
        env_hint = (
            "Hint: Resolve conflicts by fetching and merging the updated base branch "
            f"(`git fetch origin {conflict_base} && git merge origin/{conflict_base}`) "
            "rather than rebasing, so pushing stays fast-forward without rewriting pushed "
            "history.\n\n"
        )
    elif pr_num > 0 and guidance_text and not blocking_issues:
        header = f"Human follow-up request on PR #{review_id} (round {round_num})."
        env_hint = ""
    elif pr_num > 0:
        header = f"Automated review round {round_num} for PR #{review_id} returned REQUEST_CHANGES."
        env_hint = ""
    else:
        issue_ref = f"#{issue_number}" if issue_number else "#?"
        branch_ref = branch or "(current)"
        header = (
            f"Automated pre-PR commit/push checks (round {round_num}) for issue {issue_ref} "
            f"on branch `{branch_ref}` failed."
        )
        env_hint = (
            "Hint: If tests or hooks failed due to missing environment dependencies "
            "(e.g. `ModuleNotFoundError`), inspect `pyproject.toml`, `Makefile`, or git hook "
            "scripts and sync dependencies (e.g. `uv sync --all-extras --group dev`) or fix the "
            "root cause before finishing.\n\n"
        )

    bullets = "\n".join(f"- {item}" for item in blocking_issues)
    issues_block = (
        "Address ALL of the following blocking issues:\n"
        f"{bullets}\n\n"
        if bullets
        else "Apply the human guidance above and verify the repository checks pass.\n\n"
    )
    include_summary = bool(review_summary) and (bool(blocking_issues) or not guidance_text)
    summary_line = f"Review summary: {review_summary}\n\n" if include_summary else ""

    if auto_git and worktree_dir is not None:
        if merge_prep is not None:
            git_step = (
                "2. Do NOT run `git fetch`, `git merge`, `git rebase`, `git commit`, or "
                "`git push` — `atc` will verify conflict markers are resolved, finalize the "
                "merge commit, and push automatically.\n"
            )
        elif is_merge_conflict:
            git_step = (
                "2. Do NOT run `git rebase` or `git push` — completing a merge commit locally "
                "is fine, and `atc` will commit any remaining changes and push automatically.\n"
            )
        else:
            git_step = (
                "2. Do NOT run `git commit` or `git push` — `atc` will commit and push "
                "automatically.\n"
            )
        return (
            f"{header}\n\n"
            f"{summary_line}"
            f"{guidance_block}"
            f"{fresh_context_block}"
            f"You are working inside `{worktree_dir}` on branch `{branch}`. "
            f"{issues_block}"
            f"{env_hint}"
            "After fixing:\n"
            "1. Run targeted tests while iterating, then run the repository's full lint, test, "
            "and diff-coverage checks once after edits are complete (avoid repeating full-suite "
            "runs if unchanged).\n"
            f"{git_step}"
            "3. Return the updated JSON summary with `status` (\"done\", \"blocked\", or "
            "\"needs_input\" with `questions` if a user decision is required), "
            "`pr_number`, `pr_url`, `branch`, `worktree_dir`, `summary`, and optional "
            "`commit_message`.\n"
        )
    return (
        f"{header}\n\n"
        f"{summary_line}"
        f"{guidance_block}"
        f"{fresh_context_block}"
        f"{issues_block}"
        f"{env_hint}"
        "After fixing:\n"
        "1. Re-run the repository's lint, tests, and diff-coverage checks until all pass.\n"
        "2. Commit and push to the existing PR branch (keep the PR in draft; never merge or "
        "push to main).\n"
        "3. Return the updated JSON summary with `status` (\"done\", \"blocked\", or "
        "\"needs_input\" with `questions` if a user decision is required), "
        "`pr_number`, `pr_url`, `branch`, `worktree_dir`, and `summary`.\n"
    )
