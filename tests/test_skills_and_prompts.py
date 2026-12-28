"""Tests for bundled generalized skills, prompt defaults, and CLI skill/provider commands."""

from __future__ import annotations

from pathlib import Path

import pytest

from atc.cli import _resolve_skills_target, main
from atc.config import DEFAULT_SETTINGS, SKILLS_DIR
from atc.prompts import (
    build_fix_prompt,
    build_review_prompt,
    build_worker_prompt,
    load_builtin_skill,
)
from atc.workflow import MergePrepResult

FORBIDDEN_PERSONAL_STRINGS = (
    "tff#",
    "setup-worktree.sh",
    "MAX_FORK_WORKERS",
    "--cov=packages",
    "parse_sql_with_cache",
    "get_cached_ast",
    "scripts/audit.py",
)


@pytest.mark.parametrize("skill_name", ["process-task", "review"])
def test_builtin_skills_are_generalized_and_strip_frontmatter(skill_name: str) -> None:
    raw = (SKILLS_DIR / skill_name / "SKILL.md").read_text(encoding="utf-8")
    assert raw.startswith("---\n")

    body = load_builtin_skill(skill_name)
    assert body
    assert not body.startswith("---")
    for forbidden in FORBIDDEN_PERSONAL_STRINGS:
        assert forbidden not in raw
        assert forbidden not in body


def test_default_settings_use_builtin_prompts() -> None:
    assert DEFAULT_SETTINGS["worker_command"] == ""
    assert DEFAULT_SETTINGS["review_command"] == ""


def test_prompt_builders_embed_builtin_or_delegate_to_custom_command() -> None:
    worker_default = build_worker_prompt(42)
    assert "Implement task/issue #42 following the workflow below." in worker_default
    assert "Unattended runner overrides (mandatory):" in worker_default
    assert "Step 1: Parse Input & Resolve Target" in worker_default

    worker_custom = build_worker_prompt(42, command="/my-task")
    assert worker_custom.startswith("/my-task 42\n\n")
    assert "Step 1: Parse Input & Resolve Target" not in worker_custom

    review_default = build_review_prompt(99, "auto-ready")
    assert "Conduct a rigorous, objective code review of PR #99 following the workflow below." in (
        review_default
    )
    assert "do NOT attach the 'auto-ready' label" in review_default
    assert "Four-Pillar Inspection" in review_default

    review_custom = build_review_prompt(99, "auto-ready", command="/my-review")
    assert review_custom.startswith("/my-review 99\n\n")
    assert "Four-Pillar Inspection" not in review_custom


def test_auto_git_and_prefetched_prompts(tmp_path: Path) -> None:
    from atc.providers.base import WorkItem
    from atc.workflow import CheckResult

    item = WorkItem(
        id="7",
        title="Improve live panel",
        url="https://github.com/o/r/issues/7",
        body="Details here\n" + ("x" * 12_500),
        labels=["enhancement"],
    )
    worker_auto = build_worker_prompt(
        7,
        work_item=item,
        worktree_dir=tmp_path,
        branch="feat/7-improve-live-panel",
        default_branch="main",
        auto_git=True,
    )
    assert "ALREADY provisioned and synced" in worker_auto
    assert "Do NOT run `gh issue view`" in worker_auto
    assert "at most once after all edits are complete" in worker_auto
    assert "do not repeat full-suite runs if no files changed" in worker_auto
    assert "pr_title" in worker_auto
    assert "pr_changes" in worker_auto
    assert "verification_notes" in worker_auto
    assert "do NOT include `(closes #N)`" in worker_auto
    assert "Pre-fetched Issue #7" in worker_auto
    assert "Details here" in worker_auto
    assert "issue body truncated" in worker_auto

    worker_auto_cmd = build_worker_prompt(
        7,
        command="/process-task",
        work_item=item,
        worktree_dir=tmp_path,
        branch="feat/7-improve-live-panel",
        auto_git=True,
    )
    assert worker_auto_cmd.startswith("/process-task 7\n\n")
    assert "Do NOT run `gh issue view`" in worker_auto_cmd

    chk = CheckResult(passed=True, commands=["make check"], output="ok", duration_seconds=1.2)
    rev_pre = build_review_prompt(
        8,
        "auto-ready",
        pr_context={
            "number": 8,
            "title": "feat: panel",
            "head_branch": "feat/7",
            "base_branch": "main",
            "files": ["src/atc/web.py"],
            "body": "Closes #7",
            "diff": "+pass",
        },
        check_result=chk,
        issue_context=item,
    )
    assert "Pre-fetched PR Context" in rev_pre
    assert "Pre-run Automated Checks" in rev_pre
    assert "non_blocking_issues" in rev_pre

    fix_auto = build_fix_prompt(
        8, 1, "Missing test", ["Add test"], worktree_dir=tmp_path, branch="feat/7", auto_git=True
    )
    assert "Do NOT run `git commit` or `git push`" in fix_auto
    assert "Run targeted tests while iterating" in fix_auto
    assert "avoid repeating full-suite runs if unchanged" in fix_auto

    fix_ci = build_fix_prompt(
        8,
        1,
        "CI checks failed on PR #8 (1 check(s) failed: test (3.13)).",
        ["CI check `CI: test (3.13)` failed [FAILURE]"],
        worktree_dir=tmp_path,
        branch="feat/7",
        auto_git=True,
    )
    assert "Remote CI checks failed on PR #8 (round 1)." in fix_ci
    assert "CI matrix differences" in fix_ci

    fix_conflict_auto = build_fix_prompt(
        556,
        2,
        "PR #556 has merge conflicts with `main` (CI checks cannot run until resolved).",
        ["PR #556 has merge conflicts with `main` so remote CI workflows cannot run."],
        worktree_dir=tmp_path,
        branch="feat/542-symlinks",
        auto_git=True,
    )
    assert "PR #556 has merge conflicts that block remote CI and merging (round 2)." in (
        fix_conflict_auto
    )
    assert "rather than rebasing" in fix_conflict_auto
    assert "Do NOT run `git rebase` or `git push`" in fix_conflict_auto

    fix_conflict_manual = build_fix_prompt(
        556,
        2,
        "PR #556 has merge conflicts with `develop` (CI checks cannot run until resolved).",
        ["PR #556 has merge conflicts with `develop` so remote CI workflows cannot run."],
        auto_git=False,
    )
    assert "PR #556 has merge conflicts that block remote CI and merging (round 2)." in (
        fix_conflict_manual
    )
    assert "git fetch origin develop && git merge origin/develop" in fix_conflict_manual
    assert "Commit and push to the existing PR branch" in fix_conflict_manual

    fix_prepped_conflicts = build_fix_prompt(
        556,
        1,
        "PR #556 has merge conflicts with `main` (CI checks cannot run until resolved).",
        ["Resolve conflicts"],
        worktree_dir=tmp_path,
        branch="feat/542-symlinks",
        auto_git=True,
        merge_prep=MergePrepResult(
            status="conflicts",
            base_branch="main",
            conflicted_files=["manifest.py", "tests/test_bruin.py"],
        ),
    )
    assert (
        "`atc` has ALREADY fetched `origin/main` and initiated the merge" in fix_prepped_conflicts
    )
    assert "- `manifest.py`" in fix_prepped_conflicts
    assert "- `tests/test_bruin.py`" in fix_prepped_conflicts
    assert "Do NOT run `git fetch`, `git merge`, `git rebase`, `git commit`, or `git push`" in (
        fix_prepped_conflicts
    )

    fix_prepped_conflicts_empty = build_fix_prompt(
        556,
        1,
        "",
        [],
        worktree_dir=tmp_path,
        branch="feat/542-symlinks",
        auto_git=True,
        human_guidance="Resolve the merge conflict",
        merge_prep=MergePrepResult(status="conflicts", base_branch="main", conflicted_files=[]),
    )
    assert "Inspect `git status` to identify any unmerged files." in fix_prepped_conflicts_empty

    fix_prepped_clean = build_fix_prompt(
        556,
        1,
        "",
        [],
        worktree_dir=tmp_path,
        branch="feat/542-symlinks",
        auto_git=True,
        human_guidance="Resolve the merge conflict",
        merge_prep=MergePrepResult(status="merged_cleanly", base_branch="main"),
    )
    assert "PR #556 was cleanly merged with `origin/main` (round 1)." in fix_prepped_clean
    assert "Do NOT run `git fetch`, `git merge`, `git rebase`, `git commit`, or `git push`" in (
        fix_prepped_clean
    )

    fix_prepped_uptodate = build_fix_prompt(
        556,
        1,
        "",
        [],
        worktree_dir=tmp_path,
        branch="feat/542-symlinks",
        auto_git=True,
        human_guidance="Resolve the merge conflict",
        merge_prep=MergePrepResult(status="already_up_to_date", base_branch="main"),
    )
    assert "PR #556 is already up to date with `origin/main` (round 1)." in fix_prepped_uptodate
    assert "Do NOT run `git merge` or `git rebase`." in fix_prepped_uptodate

    fix_ci_stale_with_merge_prep = build_fix_prompt(
        556,
        1,
        "CI checks failed on PR #556 (1 check(s) failed).",
        ["CI check failed"],
        worktree_dir=tmp_path,
        branch="feat/542-symlinks",
        auto_git=True,
        human_guidance="Resolve the merge conflict",
        merge_prep=MergePrepResult(
            status="conflicts",
            base_branch="main",
            conflicted_files=["manifest.py"],
        ),
    )
    assert "PR #556 has merge conflicts that block remote CI and merging (round 1)." in (
        fix_ci_stale_with_merge_prep
    )
    assert "- `manifest.py`" in fix_ci_stale_with_merge_prep
    assert "Remote CI checks failed" not in fix_ci_stale_with_merge_prep

    fix_review_mentioning_conflict = build_fix_prompt(
        22,
        1,
        "Review feedback about merge conflict detection in prompts.py",
        ["Anchor the check"],
        worktree_dir=tmp_path,
        branch="fix/pr-conflict",
        auto_git=True,
    )
    assert "Automated review round 1 for PR #22 returned REQUEST_CHANGES." in (
        fix_review_mentioning_conflict
    )
    assert "merge conflicts that block remote CI" not in fix_review_mentioning_conflict
    assert "rather than rebasing" not in fix_review_mentioning_conflict
    assert "Do NOT run `git commit` or `git push`" in fix_review_mentioning_conflict

    worker_guided = build_worker_prompt(
        7,
        work_item=item,
        worktree_dir=tmp_path,
        branch="feat/7-improve-live-panel",
        auto_git=True,
        human_guidance="Run uv sync --all-extras first.",
    )
    assert "## Human Guidance" in worker_guided
    assert "Run uv sync --all-extras first." in worker_guided

    fix_pre_pr = build_fix_prompt(
        0,
        1,
        "Auto-commit/push failed",
        ["Automated `git push` failed:\nModuleNotFoundError: No module named 'sqlmesh'"],
        worktree_dir=tmp_path,
        branch="chore/548-demo",
        auto_git=True,
        issue_number=548,
        human_guidance="Sync all extras before testing.",
    )
    assert "issue #548" in fix_pre_pr
    assert "chore/548-demo" in fix_pre_pr
    assert "ModuleNotFoundError" in fix_pre_pr
    assert "## Human Guidance" in fix_pre_pr
    assert "Sync all extras before testing." in fix_pre_pr

    fix_guidance_only = build_fix_prompt(
        0,
        1,
        "",
        [],
        worktree_dir=tmp_path,
        branch="chore/548-demo",
        auto_git=True,
        issue_number=548,
        human_guidance="Re-run with extras",
    )
    assert "Apply the human guidance above" in fix_guidance_only

    from atc.prompts import build_followup_prompt

    fix_pr_human = build_fix_prompt(
        556,
        2,
        "Previously approved summary",
        [],
        worktree_dir=tmp_path,
        branch="feat/542-symlinks",
        auto_git=True,
        issue_number=542,
        human_guidance="Please also guard Windows symlink errors.",
    )
    assert "Human follow-up request on PR #556 (round 2)." in fix_pr_human
    assert "REQUEST_CHANGES" not in fix_pr_human
    assert "Previously approved summary" not in fix_pr_human
    assert "Please also guard Windows symlink errors." in fix_pr_human

    followup_prompt = build_followup_prompt(
        {
            "repo_name": "tff",
            "issue_number": 542,
            "issue_title": "Bound symlinked pipeline",
            "pr_number": 556,
            "branch": "feat/542-symlinks",
        },
        "Explain why test (3.13) failed in CI.",
        workdir=tmp_path,
    )
    assert "tff#542" in followup_prompt
    assert "#556" in followup_prompt
    assert "Never merge a pull request" in followup_prompt
    assert "Explain why test (3.13) failed in CI." in followup_prompt


def test_cli_list_providers_marks_claude_and_codex_experimental(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main(["list-providers"])
    assert rc == 0
    out = capsys.readouterr().out
    lines = {
        line.strip().split()[1]: line
        for line in out.splitlines()
        if line.strip().startswith("-")
    }
    assert "agy" in lines and "experimental" not in lines["agy"]
    assert "claude" in lines and "experimental" in lines["claude"]
    assert "codex" in lines and "experimental" in lines["codex"]


def test_cli_install_skills_respects_existing_and_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "skills"

    rc1 = main(["install-skills", "--target", str(target)])
    assert rc1 == 0
    out1 = capsys.readouterr().out
    assert "Installed process-task" in out1
    assert "Installed review" in out1

    proc_skill = target / "process-task" / "SKILL.md"
    rev_skill = target / "review" / "SKILL.md"
    assert proc_skill.is_file()
    assert rev_skill.is_file()

    proc_skill.write_text("custom local edit", encoding="utf-8")

    rc2 = main(["install-skills", "--target", str(target)])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "Skipped process-task" in out2
    assert "Skipped review" in out2
    assert proc_skill.read_text(encoding="utf-8") == "custom local edit"

    rc3 = main(["install-skills", "--target", str(target), "--force"])
    assert rc3 == 0
    out3 = capsys.readouterr().out
    assert "Installed process-task" in out3
    assert "Installed review" in out3
    assert "Process Task" in proc_skill.read_text(encoding="utf-8")


def test_resolve_skills_target_presets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert _resolve_skills_target("project", None) == (tmp_path / ".agents" / "skills").resolve()
    custom_dir = tmp_path / "custom"
    assert _resolve_skills_target("agy", str(custom_dir)) == custom_dir.resolve()


def test_worker_security_hygiene_and_lean_incremental_review_and_fresh_fix_prompts(
    tmp_path: Path,
) -> None:
    from atc.workflow import CheckResult

    # Worker (auto_git and non-auto_git) includes security self-check & iteration hygiene
    w_auto = build_worker_prompt(
        10,
        worktree_dir=tmp_path,
        branch="feat/10-sec",
        default_branch="main",
        auto_git=True,
    )
    assert "security self-check" in w_auto
    assert ".github/workflows/" in w_auto
    assert ".githooks/" in w_auto
    assert "targeted line ranges" in w_auto

    w_manual = build_worker_prompt(10, auto_git=False)
    assert "security self-check" in w_manual
    assert ".github/workflows/" in w_manual
    assert ".githooks/" in w_manual
    assert "targeted line ranges" in w_manual

    # Prefetched review omits bulky SKILL.md gh commands and uses concise checklist
    chk = CheckResult(passed=True, commands=["make check"], output="ok", duration_seconds=0.8)
    pr_ctx = {
        "number": 55,
        "title": "feat: tighten glob handling",
        "head_branch": "feat/10-sec",
        "base_branch": "main",
        "files": ["src/parser.py"],
        "body": "Closes #10",
        "diff": "+safe_match()",
    }
    rev_lean = build_review_prompt(55, "auto-ready", pr_context=pr_ctx, check_result=chk)
    assert "Review Checklist (Four-Pillar Inspection):" in rev_lean
    assert "gh pr view <pr>" not in rev_lean
    assert "+safe_match()" in rev_lean

    # Previous review WITH delta_diff omits full PR diff and includes delta + follow-up override
    rev_delta = build_review_prompt(
        55,
        "auto-ready",
        pr_context=pr_ctx,
        check_result=chk,
        previous_review={
            "round": 1,
            "summary": "Found path traversal bug",
            "blocking_issues": ["Reject .. in ignore_patterns"],
            "fix_summary": "Added strict sanitization",
            "delta_diff": "+if '..' in parts: raise ValueError",
        },
    )
    assert "Full PR diff omitted" in rev_delta
    assert "+safe_match()" not in rev_delta
    assert "## Previous Review Context (Round 1)" in rev_delta
    assert "Found path traversal bug" in rev_delta
    assert "Reject .. in ignore_patterns" in rev_delta
    assert "Added strict sanitization" in rev_delta
    assert "### Delta Diff Since Round 1" in rev_delta
    assert "+if '..' in parts: raise ValueError" in rev_delta
    assert "follow-up review round" in rev_delta

    # Previous review WITHOUT delta_diff retains full PR diff
    rev_no_delta = build_review_prompt(
        55,
        "auto-ready",
        pr_context=pr_ctx,
        check_result=chk,
        previous_review={
            "round": 1,
            "summary": "Previous summary",
            "blocking_issues": ["Fix edge case"],
            "delta_diff": "",
        },
    )
    assert "+safe_match()" in rev_no_delta
    assert "Full PR diff omitted" not in rev_no_delta
    assert "### Delta Diff Since Round 1" not in rev_no_delta

    # Fresh fix prompt includes issue context and changed files list
    fix_fresh = build_fix_prompt(
        55,
        1,
        "Path traversal",
        ["Bound globs"],
        worktree_dir=tmp_path,
        branch="feat/10-sec",
        auto_git=True,
        issue_number=10,
        fresh_session=True,
        issue_title="Tighten glob handling",
        changed_files=["src/parser.py", "tests/test_parser.py"],
    )
    assert "## Task Context (Fresh Session)" in fix_fresh
    assert "#10 — Tighten glob handling" in fix_fresh
    assert "- `src/parser.py`" in fix_fresh
    assert "- `tests/test_parser.py`" in fix_fresh
    assert "cold-cache re-prefill" in fix_fresh

    fix_fresh_no_title = build_fix_prompt(
        55,
        1,
        "Path traversal",
        ["Bound globs"],
        issue_number=10,
        fresh_session=True,
    )
    assert "- **Issue**: #10\n" in fix_fresh_no_title


def test_worker_prompt_artifact_modes_and_cli_artifact_mode(tmp_path: Path) -> None:
    auto_prompt = build_worker_prompt(1, artifact_mode="auto")
    assert "Output Artifact Policy (`auto`)" in auto_prompt
    assert "needs_input" in auto_prompt
    assert "plan_ready" in auto_prompt

    plan_prompt = build_worker_prompt(1, artifact_mode="plan")
    assert "Output Artifact Policy (`plan`)" in plan_prompt
    assert "Do NOT edit repository files" in plan_prompt

    pr_prompt = build_worker_prompt(1, artifact_mode="pr")
    assert "Output Artifact Policy (`pr`)" in pr_prompt
    assert 'Target a pull request (`artifact_type`: `"pr"`' in pr_prompt

    fix_prompt = build_fix_prompt(
        5, 1, "Review feedback", ["Change X"], worktree_dir=tmp_path, branch="fix/5", auto_git=True
    )
    assert '"needs_input"' in fix_prompt

    # CLI add-repo / edit-repo --artifact-mode valid & invalid
    db_path = tmp_path / "cli.db"
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    assert (
        main(
            [
                "add-repo",
                str(repo_dir),
                "--provider",
                "local",
                "--artifact-mode",
                "plan",
                "--db",
                str(db_path),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "edit-repo",
                "1",
                "--artifact-mode",
                "pr",
                "--db",
                str(db_path),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "add-repo",
                str(repo_dir),
                "--provider",
                "local",
                "--artifact-mode",
                "invalid",
                "--db",
                str(db_path),
            ]
        )
        == 1
    )
    assert (
        main(
            [
                "edit-repo",
                "1",
                "--artifact-mode",
                "invalid",
                "--db",
                str(db_path),
            ]
        )
        == 1
    )
