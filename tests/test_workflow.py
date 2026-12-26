"""Tests for pure-Python worktree provisioning, repo checks, and commit/push helpers."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from atc.workflow import (
    CheckResult,
    CommitPushResult,
    _build_subprocess_env,
    _run_cmd,
    _tail,
    bootstrap_worktree_deps,
    commit_and_push_worktree,
    compute_worktree_base_dir,
    compute_worktree_dir,
    derive_branch_name,
    detect_check_commands,
    detect_default_branch,
    format_commit_message,
    format_pr_body,
    format_pr_title,
    get_git_diff_between,
    get_head_sha,
    is_git_repo,
    is_merge_in_progress,
    is_recoverable_commit_push_error,
    is_worktree_dirty,
    list_changed_files,
    list_git_worktrees,
    list_unmerged_files,
    prepare_base_merge,
    provision_worktree,
    prune_worktree_metadata,
    remove_worktree,
    run_repo_checks,
    update_pr_body_verification,
)


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _init_repo_with_remote(tmp_path: Path) -> tuple[Path, Path]:
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)

    repo = tmp_path / "myrepo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "chore: initial commit")
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-u", "origin", "main")
    _git(remote, "symbolic-ref", "HEAD", "refs/heads/main")
    _git(repo, "fetch", "origin")
    _git(repo, "remote", "set-head", "origin", "main")
    return repo, remote


def test_branch_naming_worktree_path_and_tail_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert derive_branch_name(42, "Fix crash on startup!", ["Bug"]) == "fix/42-fix-crash-on-startup"
    assert derive_branch_name(7, "Update README", ["docs"]) == "chore/7-update-readme"
    assert derive_branch_name(9, "Add theme switcher") == "feat/9-add-theme-switcher"
    assert derive_branch_name(10, "!!!") == "feat/10-task"
    assert (
        derive_branch_name(
            34,
            "chore(ci): improve synthesized dpf-check.yml safety and tff base-branch diff support",
            ["enhancement"],
        )
        == "chore/34-improve-synthesized-dpf-check-yml-safety"
    )
    assert derive_branch_name(5, "fix(auth): handle token expiry") == "fix/5-handle-token-expiry"
    assert derive_branch_name(6, "docs: update quickstart") == "chore/6-update-quickstart"
    assert (
        derive_branch_name(8, "feat: " + ("a" * 60))
        == f"feat/8-{'a' * 40}"
    )

    repo = tmp_path / "atc"
    repo.mkdir()
    assert is_git_repo(repo) is False
    (repo / ".git").mkdir()
    assert is_git_repo(repo) is True

    monkeypatch.setenv("AGENT_WORKTREES_DIR", str(tmp_path / "wt-root"))
    wt_env = compute_worktree_dir(repo, "feat/9-demo")
    assert wt_env == (tmp_path / "wt-root" / "atc-feat-9-demo").resolve()

    monkeypatch.delenv("AGENT_WORKTREES_DIR", raising=False)
    wt_default = compute_worktree_dir(repo, "feat/9-demo")
    assert wt_default == (tmp_path / "agent-worktrees" / "atc-feat-9-demo").resolve()
    assert compute_worktree_dir(repo, "feat/9-demo", base_dir=tmp_path / "custom") == (
        tmp_path / "custom" / "atc-feat-9-demo"
    ).resolve()

    assert _tail("short", limit=10) == "short"
    assert "truncated" in _tail("x" * 50, limit=10)


async def test_run_cmd_timeout_and_cancel(tmp_path: Path) -> None:
    rc, out = await _run_cmd(
        ["python3", "-c", "import time; time.sleep(5)"],
        cwd=tmp_path,
        timeout_seconds=0.05,
    )
    assert rc == 124
    assert "timed out" in out

    task = asyncio.create_task(
        _run_cmd(["python3", "-c", "import time; time.sleep(5)"], cwd=tmp_path, timeout_seconds=5.0)
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_provision_worktree_commit_push_and_guards(tmp_path: Path) -> None:
    repo, remote = _init_repo_with_remote(tmp_path)
    assert await detect_default_branch(repo) == "main"

    # Provision fresh worktree
    wt = await provision_worktree(
        repo,
        "feat/1-demo",
        base_dir=tmp_path / "worktrees",
        sync_deps=False,
    )
    assert wt.default_branch == "main"
    assert wt.worktree_dir.is_dir()
    assert wt.synced is False

    # Reusing existing worktree succeeds idempotently
    wt_reused = await provision_worktree(
        repo,
        "feat/1-demo",
        base_dir=tmp_path / "worktrees",
        sync_deps=True,
    )
    assert wt_reused.worktree_dir == wt.worktree_dir
    assert wt_reused.synced is True

    # Guard against protected branches
    bad = await commit_and_push_worktree(
        wt.worktree_dir,
        branch="main",
        default_branch="main",
        commit_message="bad",
    )
    assert bad.error and "protected branch" in bad.error

    # Clean worktree with no commits ahead reports has_changes_ahead=False
    empty_res = await commit_and_push_worktree(
        wt.worktree_dir,
        branch="feat/1-demo",
        default_branch="main",
        commit_message="feat: empty",
    )
    assert empty_res.committed is False
    assert empty_res.has_changes_ahead is False
    assert empty_res.pushed is False

    # Modify a file, commit, and push to bare remote
    _git(wt.worktree_dir, "config", "user.email", "dev@example.com")
    _git(wt.worktree_dir, "config", "user.name", "Dev")
    (wt.worktree_dir / "feature.py").write_text("VALUE = 1\n", encoding="utf-8")
    pushed_res = await commit_and_push_worktree(
        wt.worktree_dir,
        branch="feat/1-demo",
        default_branch="main",
        commit_message="feat: add feature",
        push=True,
    )
    assert pushed_res.error == ""
    assert pushed_res.committed is True
    assert pushed_res.has_changes_ahead is True
    assert pushed_res.pushed is True
    assert pushed_res.commit_sha

    remote_branches = _git(remote, "branch", "--list")
    assert "feat/1-demo" in remote_branches

    # Re-provisioning when worktree dir was removed but local branch exists
    shutil.rmtree(wt.worktree_dir)
    _git(repo, "worktree", "prune")
    wt_existing_branch = await provision_worktree(
        repo,
        "feat/1-demo",
        base_dir=tmp_path / "worktrees",
        sync_deps=False,
    )
    assert (wt_existing_branch.worktree_dir / "feature.py").is_file()


async def test_provision_worktree_failure_and_local_only_repo(tmp_path: Path) -> None:
    # Repo without origin remote falls back to main / HEAD
    repo = tmp_path / "localonly"
    repo.mkdir()
    _git(repo, "init", "-b", "trunk")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")
    (repo / "a.txt").write_text("hi\n", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-m", "init")

    assert await detect_default_branch(repo) == "main"
    wt = await provision_worktree(repo, "feat/2-local", base_dir=tmp_path / "wt", sync_deps=False)
    assert wt.worktree_dir.is_dir()

    # Invalid repo fails provision_worktree cleanly
    bad_repo = tmp_path / "notgit"
    bad_repo.mkdir()
    with pytest.raises(RuntimeError, match="git worktree add failed"):
        await provision_worktree(bad_repo, "feat/3-fail", base_dir=tmp_path / "wt", sync_deps=False)

    # commit_and_push_worktree handles non-git dir gracefully
    bad_cp = await commit_and_push_worktree(
        bad_repo, branch="feat/x", default_branch="main", commit_message="x"
    )
    assert bad_cp.error and "git status failed" in bad_cp.error

    # Pushing to a repo without origin returns error=None, pushed=False when push=True
    (wt.worktree_dir / "b.txt").write_text("yo\n", encoding="utf-8")
    cp_no_origin = await commit_and_push_worktree(
        wt.worktree_dir, branch="feat/2-local", default_branch="trunk", commit_message="feat: b"
    )
    assert cp_no_origin.committed is True
    assert cp_no_origin.has_changes_ahead is True
    assert cp_no_origin.pushed is False


async def test_bootstrap_deps_and_detect_check_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[str]] = []

    async def fake_run_cmd(args: list[str], *, cwd: Path, timeout_seconds: float = 120.0):
        seen.append(args)
        return 0, "ok"

    monkeypatch.setattr("atc.workflow._run_cmd", fake_run_cmd)
    monkeypatch.setattr(shutil, "which", lambda tool: f"/usr/bin/{tool}")

    # uv with dev dependency-groups
    d_uv = tmp_path / "uv_proj"
    d_uv.mkdir()
    (d_uv / "pyproject.toml").write_text(
        "[project]\nname='x'\n[dependency-groups]\ndev=['pytest','ruff']\n",
        encoding="utf-8",
    )
    ok, cmd, _ = await bootstrap_worktree_deps(d_uv)
    assert ok is True and cmd == "uv sync --group dev"
    assert detect_check_commands(d_uv) == [
        ["uv", "run", "ruff", "check", "."],
        ["uv", "run", "pytest", "-v"],
    ]

    # uv without dev group
    d_uv2 = tmp_path / "uv_plain"
    d_uv2.mkdir()
    (d_uv2 / "uv.lock").write_text("", encoding="utf-8")
    ok2, cmd2, _ = await bootstrap_worktree_deps(d_uv2)
    assert ok2 is True and cmd2 == "uv sync"

    # pnpm
    d_pnpm = tmp_path / "pnpm_proj"
    d_pnpm.mkdir()
    (d_pnpm / "pnpm-lock.yaml").write_text("", encoding="utf-8")
    (d_pnpm / "package.json").write_text(
        json.dumps({"scripts": {"lint": "eslint .", "test": "vitest"}}),
        encoding="utf-8",
    )
    ok3, cmd3, _ = await bootstrap_worktree_deps(d_pnpm)
    assert ok3 is True and cmd3 == "pnpm install --frozen-lockfile"
    assert detect_check_commands(d_pnpm) == [["pnpm", "run", "lint"], ["pnpm", "test"]]

    # npm + invalid json fallback
    d_npm = tmp_path / "npm_proj"
    d_npm.mkdir()
    (d_npm / "package.json").write_text("{bad json", encoding="utf-8")
    ok4, cmd4, _ = await bootstrap_worktree_deps(d_npm)
    assert ok4 is True and cmd4 == "npm install"
    assert detect_check_commands(d_npm) == []

    # go & cargo & Makefile
    d_go = tmp_path / "go_proj"
    d_go.mkdir()
    (d_go / "go.mod").write_text("module demo\n", encoding="utf-8")
    assert (await bootstrap_worktree_deps(d_go))[1] == "go mod download"
    assert detect_check_commands(d_go) == [["go", "vet", "./..."], ["go", "test", "./..."]]

    d_rs = tmp_path / "rs_proj"
    d_rs.mkdir()
    (d_rs / "Cargo.toml").write_text("[package]\nname='demo'\n", encoding="utf-8")
    assert (await bootstrap_worktree_deps(d_rs))[1] == "cargo fetch"
    assert detect_check_commands(d_rs) == [["cargo", "test"]]

    d_mk = tmp_path / "mk_proj"
    d_mk.mkdir()
    (d_mk / "Makefile").write_text("check:\n\techo ok\n", encoding="utf-8")
    assert detect_check_commands(d_mk) == [["make", "check"]]


async def test_run_repo_checks_and_format_pr_body(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert await run_repo_checks(empty_dir) is None

    pass_dir = tmp_path / "pass_mk"
    pass_dir.mkdir()
    (pass_dir / "Makefile").write_text("check:\n\t@echo all good\n", encoding="utf-8")
    res_pass = await run_repo_checks(pass_dir)
    assert res_pass is not None
    assert res_pass.passed is True
    assert res_pass.commands == ["make check"]
    assert "all good" in res_pass.output

    fail_dir = tmp_path / "fail_mk"
    fail_dir.mkdir()
    (fail_dir / "Makefile").write_text("check:\n\t@echo boom && exit 1\n", encoding="utf-8")
    res_fail = await run_repo_checks(fail_dir)
    assert res_fail is not None
    assert res_fail.passed is False
    assert res_fail.failed_command == "make check"

    # PR body with template & check_result
    tpl_dir = pass_dir / ".github"
    tpl_dir.mkdir()
    (tpl_dir / "pull_request_template.md").write_text("- [x] Tested\n", encoding="utf-8")
    body = format_pr_body(pass_dir, issue_id=42, summary="Implemented X", check_result=res_pass)
    assert "## Summary" in body
    assert "## Verification" in body
    assert "- [x] Tested" in body
    assert "Closes #42" in body


async def test_detect_default_branch_plain_and_commit_push_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fail_stage = ""

    async def fake_run_cmd(args: list[str], *, cwd: Path, timeout_seconds: float = 120.0):
        sub = args[3] if len(args) > 3 else ""
        if sub == "symbolic-ref":
            return 0, "develop"
        if sub == "status":
            return 0, " M file.py"
        if sub == "add":
            return (1, "add err") if fail_stage == "add" else (0, "")
        if sub == "commit":
            return (1, "commit err") if fail_stage == "commit" else (0, "")
        if sub == "rev-parse":
            return 0, "deadbeef"
        if sub == "remote":
            return 0, "origin"
        if sub == "show-ref":
            return 0, ""
        if sub == "rev-list":
            return 0, "1"
        if sub == "push":
            return (1, "push err") if fail_stage == "push" else (0, "")
        return 0, ""

    monkeypatch.setattr("atc.workflow._run_cmd", fake_run_cmd)
    assert await detect_default_branch(tmp_path) == "develop"

    for stage, expected in (
        ("add", "git add failed: add err"),
        ("commit", "git commit failed: commit err"),
        ("push", "git push failed: push err"),
    ):
        fail_stage = stage
        res = await commit_and_push_worktree(
            tmp_path, branch="feat/1-x", default_branch="main", commit_message="feat: x", push=True
        )
        assert res.error == expected


async def test_pr_metadata_formatting_verification_updates_and_head_sha(tmp_path: Path) -> None:
    # format_pr_title strips closing refs, prevents double-prefixing, and truncates cleanly
    assert (
        format_pr_title(
            "chore(ci): harden dpf-check.yml (closes #34)\n\nignored second line",
            fallback_prefix="chore",
            fallback_title="ignored",
        )
        == "chore(ci): harden dpf-check.yml"
    )
    assert (
        format_pr_title(
            "",
            fallback_prefix="chore",
            fallback_title="chore(ci): harden synthesized workflow, fixes #12",
        )
        == "chore(ci): harden synthesized workflow"
    )
    assert (
        format_pr_title(
            "",
            fallback_prefix="feat",
            fallback_title="Add dark mode resolves #9",
        )
        == "feat: Add dark mode"
    )
    assert (
        format_pr_title(
            "",
            fallback_prefix="fix",
            fallback_title="",
        )
        == "fix: update"
    )
    long_title = format_pr_title(
        "feat(ui): " + " ".join(["component"] * 12),
        fallback_prefix="feat",
        fallback_title="x",
        max_len=50,
    )
    assert len(long_title) <= 50
    assert not long_title.endswith((" ", ",", ";", ":", "-"))

    # Single huge token fallback truncation
    assert (
        len(format_pr_title("x" * 90, fallback_prefix="feat", fallback_title="x", max_len=30))
        == 30
    )

    # format_commit_message keeps multi-line body and strips (closes #N) from <=72 char subject
    cm = format_commit_message(
        "feat(api): add paginated export (closes #19)\n\nIncludes CSV and JSON.",
        fallback_prefix="feat",
        fallback_title="ignored",
    )
    assert cm == "feat(api): add paginated export\n\nIncludes CSV and JSON."
    cm_fallback = format_commit_message(
        "",
        fallback_prefix="chore",
        fallback_title="chore(ci): bump dependencies closes #4",
    )
    assert cm_fallback == "chore(ci): bump dependencies"

    # format_pr_body with bullets, verification notes, and PASS/FAIL check results
    fail_chk = CheckResult(
        passed=False,
        commands=["uv run ruff check .", "uv run pytest -v"],
        output="boom",
        duration_seconds=3.4,
        failed_command="uv run pytest -v",
    )
    pass_chk = CheckResult(
        passed=True,
        commands=["uv run ruff check .", "uv run pytest -v"],
        output="ok",
        duration_seconds=2.1,
    )
    repo_dir = tmp_path / "repo"
    (repo_dir / ".github").mkdir(parents=True)
    (repo_dir / ".github" / "pull_request_template.md").write_text(
        "- [x] Ready\n", encoding="utf-8"
    )

    body_fail = format_pr_body(
        repo_dir,
        issue_id=34,
        summary="Ignored when changes given",
        changes=["- Updated `dpf_check_workflow.yml.j2`", "* Added unit tests", ""],
        verification_notes=["- `uv run pytest -v`: 294 passed, 1 skipped"],
        check_result=fail_chk,
    )
    assert "## Summary\n\n- Updated `dpf_check_workflow.yml.j2`\n- Added unit tests" in body_fail
    assert (
        "- Automated checks: **FAIL** (3.4s) — `uv run ruff check .`, `uv run pytest -v`"
        in body_fail
    )
    assert "- Failed command: `uv run pytest -v`" in body_fail
    assert "- `uv run pytest -v`: 294 passed, 1 skipped" in body_fail
    assert "## Checklist\n\n- [x] Ready" in body_fail
    assert body_fail.endswith("Closes #34\n")

    # update_pr_body_verification replaces FAIL lines with PASS while preserving custom notes
    body_pass = update_pr_body_verification(body_fail, pass_chk)
    assert "**PASS** (2.1s)" in body_pass
    assert "**FAIL**" not in body_pass
    assert "Failed command" not in body_pass
    assert "- `uv run pytest -v`: 294 passed, 1 skipped" in body_pass
    assert "## Checklist\n\n- [x] Ready" in body_pass
    assert body_pass.endswith("Closes #34\n")

    # update_pr_body_verification inserts section into bodies without ## Verification
    assert "## Verification" in update_pr_body_verification("", pass_chk)
    no_ver_checklist = "## Summary\n\n- Did A\n\n## Checklist\n\n- [ ] Check\n\nCloses #5\n"
    inserted_before_checklist = update_pr_body_verification(no_ver_checklist, pass_chk)
    assert inserted_before_checklist.index("## Verification") < inserted_before_checklist.index(
        "## Checklist"
    )
    no_ver_closes = "## Summary\n\n- Did A\n\nCloses #5\n"
    inserted_before_closes = update_pr_body_verification(no_ver_closes, pass_chk)
    assert inserted_before_closes.index("## Verification") < inserted_before_closes.index(
        "Closes #5"
    )
    plain_body = "## Summary\n\n- Did A"
    appended = update_pr_body_verification(plain_body, pass_chk)
    assert appended.startswith("## Summary\n\n- Did A\n\n## Verification\n\n")

    # get_head_sha on non-git vs git directory
    assert await get_head_sha(tmp_path) == ""
    git_repo, _ = _init_repo_with_remote(tmp_path / "git_sha_test")
    sha = await get_head_sha(git_repo)
    assert len(sha) == 40


async def test_run_cmd_strips_foreign_virtual_env_and_push_error_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    foreign_venv = tmp_path / "atc-venv"
    foreign_venv.mkdir()
    target_dir = tmp_path / "target-repo"
    target_dir.mkdir()
    local_venv = target_dir / ".venv"
    local_venv.mkdir()

    monkeypatch.setenv("VIRTUAL_ENV", str(foreign_venv))
    assert _build_subprocess_env(target_dir) is not None
    assert "VIRTUAL_ENV" not in (_build_subprocess_env(target_dir) or {})

    rc, out = await _run_cmd(
        ["python3", "-c", "import os; print(os.environ.get('VIRTUAL_ENV', 'UNSET'))"],
        cwd=target_dir,
    )
    assert rc == 0 and out == "UNSET"

    monkeypatch.setenv("VIRTUAL_ENV", str(local_venv))
    assert _build_subprocess_env(target_dir) is None

    # Failing pre-push hook sets error_stage='git_push' and truncates huge output via _tail
    repo, remote = _init_repo_with_remote(tmp_path / "hook-repo")
    wt = await provision_worktree(
        repo, "feat/99-hook-test", base_dir=tmp_path / "wt-hook", sync_deps=False
    )
    _git(wt.worktree_dir, "config", "user.email", "dev@example.com")
    _git(wt.worktree_dir, "config", "user.name", "Dev")
    (wt.worktree_dir / "mod.py").write_text("X = 1\n", encoding="utf-8")

    hooks_dir = repo / ".git" / "hooks"
    hooks_dir.mkdir(exist_ok=True)
    hook_file = hooks_dir / "pre-push"
    hook_file.write_text(
        "#!/bin/sh\n"
        "python3 -c \"print('noise\\n' * 900); "
        "print('ModuleNotFoundError: No module named foo')\"\n"
        "exit 1\n",
        encoding="utf-8",
    )
    hook_file.chmod(0o755)

    res = await commit_and_push_worktree(
        wt.worktree_dir,
        branch="feat/99-hook-test",
        default_branch="main",
        commit_message="feat: add mod",
        push=True,
    )
    assert res.error_stage == "git_push"
    assert "truncated" in res.error
    assert "ModuleNotFoundError: No module named foo" in res.error
    assert is_recoverable_commit_push_error(res) is True

    auth_err = CommitPushResult(
        committed=True,
        commit_sha="abc",
        pushed=False,
        has_changes_ahead=True,
        error="git push failed: fatal: Authentication failed for 'https://github.com/x'",
        error_stage="git_push",
    )
    assert is_recoverable_commit_push_error(auth_err) is False
    assert (
        is_recoverable_commit_push_error(
            CommitPushResult(
                committed=False,
                commit_sha="",
                pushed=False,
                has_changes_ahead=False,
                error="git commit failed: pre-commit failed",
                error_stage="git_commit",
            )
        )
        is True
    )
    assert (
        is_recoverable_commit_push_error(
            CommitPushResult(
                committed=False,
                commit_sha="",
                pushed=False,
                has_changes_ahead=False,
                error="protected branch",
                error_stage="protected_branch",
            )
        )
        is False
    )


async def test_commit_and_push_after_merge_conflict_resolution(tmp_path: Path) -> None:
    repo, remote = _init_repo_with_remote(tmp_path / "merge-repo")

    # Create feature branch off initial commit and push it
    wt = await provision_worktree(
        repo, "feat/556-merge-test", base_dir=tmp_path / "wt-merge", sync_deps=False
    )
    _git(wt.worktree_dir, "config", "user.email", "dev@example.com")
    _git(wt.worktree_dir, "config", "user.name", "Dev")
    (wt.worktree_dir / "shared.txt").write_text("feature line\n", encoding="utf-8")
    res_init = await commit_and_push_worktree(
        wt.worktree_dir,
        branch="feat/556-merge-test",
        default_branch="main",
        commit_message="feat: feature change",
        push=True,
    )
    assert res_init.pushed is True

    # Advance main with a conflicting edit on shared.txt and push to origin/main
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")
    (repo / "shared.txt").write_text("main line\n", encoding="utf-8")
    _git(repo, "add", "shared.txt")
    _git(repo, "commit", "-m", "chore: advance main")
    _git(repo, "push", "origin", "main")

    # (a) Merge origin/main leaving resolved state uncommitted (MERGE_HEAD present)
    _git(wt.worktree_dir, "fetch", "origin", "main")
    merge_proc = subprocess.run(
        ["git", "-C", str(wt.worktree_dir), "merge", "origin/main"],
        capture_output=True,
        text=True,
    )
    assert merge_proc.returncode != 0
    (wt.worktree_dir / "shared.txt").write_text("merged line\n", encoding="utf-8")
    _git(wt.worktree_dir, "add", "shared.txt")

    res_a = await commit_and_push_worktree(
        wt.worktree_dir,
        branch="feat/556-merge-test",
        default_branch="main",
        commit_message="fix: resolve merge conflict",
        push=True,
    )
    assert res_a.error == ""
    assert res_a.committed is True
    assert res_a.pushed is True
    assert res_a.has_changes_ahead is True

    # (b) Advance main again cleanly and commit merge locally before commit_and_push_worktree
    (repo / "other.txt").write_text("another main file\n", encoding="utf-8")
    _git(repo, "add", "other.txt")
    _git(repo, "commit", "-m", "chore: another main change")
    _git(repo, "push", "origin", "main")

    _git(wt.worktree_dir, "fetch", "origin", "main")
    _git(wt.worktree_dir, "merge", "--no-edit", "origin/main")

    res_b = await commit_and_push_worktree(
        wt.worktree_dir,
        branch="feat/556-merge-test",
        default_branch="main",
        commit_message="fix: merge origin/main",
        push=True,
    )
    assert res_b.error == ""
    assert res_b.committed is False
    assert res_b.pushed is True
    assert res_b.has_changes_ahead is True
    assert _git(wt.worktree_dir, "rev-parse", "HEAD") == _git(
        wt.worktree_dir, "rev-parse", "origin/feat/556-merge-test"
    )


async def test_prepare_base_merge_and_conflict_marker_guards(tmp_path: Path) -> None:
    repo, _remote = _init_repo_with_remote(tmp_path / "prep-repo")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")

    wt = await provision_worktree(
        repo, "feat/20-merge-prep", base_dir=tmp_path / "wt-prep", sync_deps=False
    )
    _git(wt.worktree_dir, "config", "user.email", "dev@example.com")
    _git(wt.worktree_dir, "config", "user.name", "Dev")
    (wt.worktree_dir / "shared.txt").write_text("feature line\n", encoding="utf-8")
    init_cp = await commit_and_push_worktree(
        wt.worktree_dir,
        branch="feat/20-merge-prep",
        default_branch="main",
        commit_message="feat: add shared.txt",
        push=True,
    )
    assert init_cp.pushed is True

    # 1) Protected branch guards (both branch arg and checked-out HEAD)
    err_arg = await prepare_base_merge(
        wt.worktree_dir, branch="main", base_branch="main"
    )
    assert err_arg.status == "error"
    assert "protected branch" in err_arg.error

    err_checked_out = await prepare_base_merge(
        repo, branch="feat/20-merge-prep", base_branch="main"
    )
    assert err_checked_out.status == "error"
    assert "checked-out protected branch" in err_checked_out.error

    # 2) Already up to date
    up_to_date = await prepare_base_merge(
        wt.worktree_dir, branch="feat/20-merge-prep", base_branch="main"
    )
    assert up_to_date.status == "already_up_to_date"
    assert await is_merge_in_progress(wt.worktree_dir) is False

    # 3) Advance main in a non-conflicting file -> merged_cleanly
    (repo / "clean.txt").write_text("from main\n", encoding="utf-8")
    _git(repo, "add", "clean.txt")
    _git(repo, "commit", "-m", "chore: clean main change")
    _git(repo, "push", "origin", "main")

    clean_res = await prepare_base_merge(
        wt.worktree_dir, branch="feat/20-merge-prep", base_branch="main"
    )
    assert clean_res.status == "merged_cleanly"
    assert await is_merge_in_progress(wt.worktree_dir) is False
    assert (wt.worktree_dir / "clean.txt").read_text(encoding="utf-8") == "from main\n"

    # Push clean merge so remote feature branch stays in sync
    push_clean = await commit_and_push_worktree(
        wt.worktree_dir,
        branch="feat/20-merge-prep",
        default_branch="main",
        commit_message="ignored",
        push=True,
    )
    assert push_clean.pushed is True

    # 4) Advance main with conflicting edit on shared.txt -> conflicts + MERGE_HEAD active
    (repo / "shared.txt").write_text("main line\n", encoding="utf-8")
    _git(repo, "add", "shared.txt")
    _git(repo, "commit", "-m", "chore: conflict on shared.txt")
    _git(repo, "push", "origin", "main")

    conflict_res = await prepare_base_merge(
        wt.worktree_dir, branch="feat/20-merge-prep", base_branch="main"
    )
    assert conflict_res.status == "conflicts"
    assert conflict_res.conflicted_files == ["shared.txt"]
    assert await is_merge_in_progress(wt.worktree_dir) is True
    assert await list_unmerged_files(wt.worktree_dir) == ["shared.txt"]

    # Re-entering prepare_base_merge while MERGE_HEAD is active is idempotent
    re_prep = await prepare_base_merge(
        wt.worktree_dir, branch="feat/20-merge-prep", base_branch="main"
    )
    assert re_prep.status == "conflicts"
    assert re_prep.conflicted_files == ["shared.txt"]

    # 5) commit_and_push_worktree refuses to commit while conflict markers remain
    marker_cp = await commit_and_push_worktree(
        wt.worktree_dir,
        branch="feat/20-merge-prep",
        default_branch="main",
        commit_message="fix: merge main",
        push=True,
    )
    assert marker_cp.committed is False
    assert marker_cp.error_stage == "git_commit"
    assert "Unresolved merge conflict markers remain in: shared.txt" in marker_cp.error
    assert is_recoverable_commit_push_error(marker_cp) is True

    # 6) Once agent edits file to remove markers (without running git add),
    #    commit_and_push_worktree stages, creates a 2-parent merge commit, and pushes.
    (wt.worktree_dir / "shared.txt").write_text("resolved both\n", encoding="utf-8")
    resolved_cp = await commit_and_push_worktree(
        wt.worktree_dir,
        branch="feat/20-merge-prep",
        default_branch="main",
        commit_message="fix: merge main into feat/20-merge-prep",
        push=True,
    )
    assert resolved_cp.error == ""
    assert resolved_cp.committed is True
    assert resolved_cp.pushed is True
    assert await is_merge_in_progress(wt.worktree_dir) is False
    parents = _git(wt.worktree_dir, "rev-list", "--parents", "-n", "1", "HEAD").split()
    assert len(parents) == 3  # commit + 2 merge parents

    # 7) MERGE_HEAD active with clean/empty `git status --porcelain` (pre-staged merge)
    (repo / "staged_only.txt").write_text("main staged\n", encoding="utf-8")
    _git(repo, "add", "staged_only.txt")
    _git(repo, "commit", "-m", "chore: staged_only main")
    _git(repo, "push", "origin", "main")
    _git(wt.worktree_dir, "fetch", "origin", "main")
    _git(wt.worktree_dir, "merge", "--no-commit", "--no-ff", "origin/main")
    # Unstage all diffs? No, --no-commit leaves staged; test empty porcelain via commit --no-commit
    # actually `git status --porcelain` is non-empty with staged files, so also verify
    # a no-op `--no-commit` merge where index == HEAD (e.g. after resolving to ours)
    (wt.worktree_dir / "staged_only.txt").unlink()
    _git(wt.worktree_dir, "rm", "--cached", "staged_only.txt")
    assert _git(wt.worktree_dir, "status", "--porcelain") == ""
    assert await is_merge_in_progress(wt.worktree_dir) is True
    no_diff_merge_cp = await commit_and_push_worktree(
        wt.worktree_dir,
        branch="feat/20-merge-prep",
        default_branch="main",
        commit_message="chore: complete empty merge",
        push=True,
    )
    assert no_diff_merge_cp.error == ""
    assert no_diff_merge_cp.committed is True
    assert no_diff_merge_cp.pushed is True

    # 8) Non-conflict merge error (untracked file colliding with incoming main file)
    (repo / "collide.txt").write_text("main collide\n", encoding="utf-8")
    _git(repo, "add", "collide.txt")
    _git(repo, "commit", "-m", "chore: add collide.txt")
    _git(repo, "push", "origin", "main")
    (wt.worktree_dir / "collide.txt").write_text("local untracked\n", encoding="utf-8")

    dirty_err = await prepare_base_merge(
        wt.worktree_dir, branch="feat/20-merge-prep", base_branch="main"
    )
    assert dirty_err.status == "error"
    assert "git merge origin/main failed" in dirty_err.error

    # 9) Local-only repo: missing base branch returns error; broken origin fetch returns error
    local_repo = tmp_path / "local-no-origin"
    local_repo.mkdir()
    _git(local_repo, "init", "-b", "trunk")
    _git(local_repo, "config", "user.email", "dev@example.com")
    _git(local_repo, "config", "user.name", "Dev")
    (local_repo / "a.txt").write_text("1\n", encoding="utf-8")
    _git(local_repo, "add", "a.txt")
    _git(local_repo, "commit", "-m", "init")
    _git(local_repo, "checkout", "-b", "feat/local")

    missing_base = await prepare_base_merge(
        local_repo, branch="feat/local", base_branch="nonexistent"
    )
    assert missing_base.status == "error"
    assert "does not exist locally" in missing_base.error

    _git(wt.worktree_dir, "remote", "set-url", "origin", str(tmp_path / "missing-remote.git"))
    fetch_err = await prepare_base_merge(
        wt.worktree_dir, branch="feat/20-merge-prep", base_branch="main"
    )
    assert fetch_err.status == "error"
    assert "git fetch origin main failed" in fetch_err.error

    # 10) Invalid base_branch names are rejected before invoking git fetch/merge
    for bad_base in ("--upload-pack=evil", "main bad", "bad..name"):
        bad_res = await prepare_base_merge(
            wt.worktree_dir, branch="feat/20-merge-prep", base_branch=bad_base
        )
        assert bad_res.status == "error"
        assert "Invalid base branch name" in bad_res.error

    # 11) Non-git directory fails git rev-parse HEAD cleanly
    not_git = tmp_path / "not-a-git-repo"
    not_git.mkdir()
    nongit_res = await prepare_base_merge(not_git, branch="feat/x", base_branch="main")
    assert nongit_res.status == "error"
    assert "git rev-parse HEAD failed" in nongit_res.error

    # 12) Local-only repo (no origin) cleanly merges refs/heads/<base> when base advances
    _git(local_repo, "checkout", "trunk")
    (local_repo / "trunk_only.txt").write_text("from trunk\n", encoding="utf-8")
    _git(local_repo, "add", "trunk_only.txt")
    _git(local_repo, "commit", "-m", "chore: advance trunk")
    _git(local_repo, "checkout", "feat/local")
    local_clean = await prepare_base_merge(
        local_repo, branch="feat/local", base_branch="trunk"
    )
    assert local_clean.status == "merged_cleanly"
    assert (local_repo / "trunk_only.txt").read_text(encoding="utf-8") == "from trunk\n"

    # 13) Delete/modify conflict where unmerged file is deleted skips conflict-marker scan cleanly
    _git(local_repo, "checkout", "trunk")
    (local_repo / "delmod.txt").write_text("base\n", encoding="utf-8")
    _git(local_repo, "add", "delmod.txt")
    _git(local_repo, "commit", "-m", "chore: add delmod")
    _git(local_repo, "checkout", "-b", "feat/delmod")
    (local_repo / "delmod.txt").write_text("modified on feature\n", encoding="utf-8")
    _git(local_repo, "add", "delmod.txt")
    _git(local_repo, "commit", "-m", "feat: modify delmod")
    _git(local_repo, "checkout", "trunk")
    _git(local_repo, "rm", "delmod.txt")
    _git(local_repo, "commit", "-m", "chore: delete delmod on trunk")
    _git(local_repo, "checkout", "feat/delmod")

    delmod_prep = await prepare_base_merge(
        local_repo, branch="feat/delmod", base_branch="trunk"
    )
    assert delmod_prep.status == "conflicts"
    assert delmod_prep.conflicted_files == ["delmod.txt"]
    (local_repo / "delmod.txt").unlink()
    delmod_cp = await commit_and_push_worktree(
        local_repo,
        branch="feat/delmod",
        default_branch="trunk",
        commit_message="fix: accept deletion of delmod.txt",
        push=False,
    )
    assert delmod_cp.error == ""
    assert delmod_cp.committed is True


def test_format_pr_body_extracts_checklist_from_multisection_template(tmp_path: Path) -> None:
    # 1) Full multi-section PR template (matching tjirab/tff layout)
    full_repo = tmp_path / "full_repo"
    (full_repo / ".github").mkdir(parents=True)
    (full_repo / ".github" / "pull_request_template.md").write_text(
        "## Summary\n\n"
        "<!-- Concise description of the changes introduced by this pull request. -->\n\n"
        "## Motivation & Context\n\n"
        "<!-- Problem statement, architectural justification, or feature driver. -->\n\n"
        "## Structural Changes\n\n"
        "<!-- Itemized list of functional, architectural, and structural modifications. -->\n"
        "- \n\n"
        "## Verification & Quality Gates\n\n"
        "<!-- Validation checklist enforcing automated testing, linter checks. -->\n"
        "- [ ] Automated Test Suite: `uv run pytest`\n"
        "- [ ] Linter & Formatter: `uv run ruff check .`\n"
        "- [ ] Diff Test Coverage (100%): `uv run diff-cover coverage.xml`\n\n"
        "## Traceability\n\n"
        "<!-- Link related issues or architectural decisions (e.g. Closes #123). -->\n"
        "- Closes #\n",
        encoding="utf-8",
    )
    fail_chk = CheckResult(
        passed=False,
        commands=["uv run ruff check .", "uv run pytest -v"],
        output="boom",
        duration_seconds=4.2,
        failed_command="uv run pytest -v",
    )
    pass_chk = CheckResult(
        passed=True,
        commands=["uv run ruff check .", "uv run pytest -v"],
        output="ok",
        duration_seconds=3.1,
    )

    body = format_pr_body(
        full_repo,
        issue_id=526,
        summary="Fallback summary",
        changes=["- Updated `health.py`", "**Breaking**: none"],
        verification_notes=["**Manual**: verified locally", "uv run ty check — PASS"],
        check_result=fail_chk,
    )
    assert body.count("## Summary") == 1
    assert "## Motivation & Context" not in body
    assert "## Structural Changes" not in body
    assert "## Traceability" not in body
    assert "<!--" not in body
    assert "- Closes #" not in body
    assert "- **Breaking**: none" in body
    assert "- **Manual**: verified locally" in body
    assert (
        "## Checklist\n\n"
        "- [ ] Automated Test Suite: `uv run pytest`\n"
        "- [ ] Linter & Formatter: `uv run ruff check .`\n"
        "- [ ] Diff Test Coverage (100%): `uv run diff-cover coverage.xml`\n\n"
        "Closes #526\n"
    ) in body

    updated = update_pr_body_verification(body, pass_chk)
    assert "**PASS** (3.1s)" in updated
    assert "**FAIL**" not in updated
    assert "- **Manual**: verified locally" in updated
    assert (
        "## Checklist\n\n"
        "- [ ] Automated Test Suite: `uv run pytest`\n"
        "- [ ] Linter & Formatter: `uv run ruff check .`\n"
        "- [ ] Diff Test Coverage (100%): `uv run diff-cover coverage.xml`\n\n"
        "Closes #526\n"
    ) in updated

    # 2) Non-checklist checkbox section excluded while checklist section is kept
    mixed_repo = tmp_path / "mixed_repo"
    (mixed_repo / ".github").mkdir(parents=True)
    (mixed_repo / ".github" / "PULL_REQUEST_TEMPLATE.md").write_text(
        "## Type of Change\n\n"
        "- [ ] Bug fix\n"
        "- [ ] New feature\n\n"
        "## Checklist\n\n"
        "- [ ] Tests pass\n",
        encoding="utf-8",
    )
    mixed_body = format_pr_body(mixed_repo, issue_id=7, summary="Fix X")
    assert "Bug fix" not in mixed_body
    assert "New feature" not in mixed_body
    assert "## Checklist\n\n- [ ] Tests pass\n\nCloses #7\n" in mixed_body

    # 3) Multi-section template with no checklist sections omits ## Checklist
    no_check_repo = tmp_path / "no_check_repo"
    (no_check_repo / ".github").mkdir(parents=True)
    (no_check_repo / ".github" / "pull_request_template.md").write_text(
        "## Description\n\nDescribe changes.\n\n## Related Issues\n\n- Closes #\n",
        encoding="utf-8",
    )
    no_check_body = format_pr_body(no_check_repo, issue_id=8, summary="Clean docs")
    assert "## Checklist" not in no_check_body
    assert no_check_body == "## Summary\n\nClean docs\n\nCloses #8\n"

    # 4) Comments, code fences (backticks & tildes), empty checkboxes, and nested normalization
    edge_repo = tmp_path / "edge_repo"
    (edge_repo / ".github").mkdir(parents=True)
    (edge_repo / ".github" / "pull_request_template.md").write_text(
        "<!--\n- [ ] ignored inside comment\n-->\n"
        "## Checklist\n\n"
        "```markdown\n"
        "- [ ] ignored inside backtick fence\n"
        "```\n"
        "~~~markdown\n"
        "- [ ] ignored inside tilde fence\n"
        "~~~\n"
        "- [ ] \n"
        "  * [X] Top item\n"
        "    + [ ] Nested item\n",
        encoding="utf-8",
    )
    edge_body = format_pr_body(edge_repo, issue_id=9, summary="Edge cases")
    assert "ignored inside comment" not in edge_body
    assert "ignored inside backtick fence" not in edge_body
    assert "ignored inside tilde fence" not in edge_body
    assert (
        "## Checklist\n\n"
        "- [x] Top item\n"
        "  - [ ] Nested item\n\n"
        "Closes #9\n"
    ) in edge_body

    # 5) Empty/bullet-only changes fall back to summary and preserve bold markdown
    bold_repo = tmp_path / "bold_repo"
    bold_repo.mkdir()
    bold_body = format_pr_body(
        bold_repo,
        issue_id=10,
        summary="Fallback",
        changes=["-", "  *  ", "**Note**: keep bold", "- **Item**: keep nested bold"],
    )
    assert bold_body == (
        "## Summary\n\n"
        "- **Note**: keep bold\n"
        "- **Item**: keep nested bold\n\n"
        "Closes #10\n"
    )


async def test_detect_uv_sync_workspace_and_extras(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_run_cmd(args: list[str], *, cwd: Path, timeout_seconds: float = 120.0):
        return 0, "ok"

    monkeypatch.setattr("atc.workflow._run_cmd", fake_run_cmd)
    monkeypatch.setattr(shutil, "which", lambda tool: f"/usr/bin/{tool}")

    # 1) Single package with optional-dependencies + dependency-groups dev
    single = tmp_path / "single"
    single.mkdir()
    (single / "pyproject.toml").write_text(
        '[project]\nname = "demo"\n[project.optional-dependencies]\nextra = ["foo"]\n'
        '[dependency-groups]\ndev = ["pytest"]\n',
        encoding="utf-8",
    )
    ok, cmd, _ = await bootstrap_worktree_deps(single)
    assert ok is True and cmd == "uv sync --all-extras --group dev"

    # 2) Workspace with member optional-dependencies + root dev group
    ws = tmp_path / "ws"
    (ws / "packages" / "core").mkdir(parents=True)
    (ws / "packages" / "bad").mkdir(parents=True)
    (ws / "pyproject.toml").write_text(
        '[project]\nname = "root"\n[dependency-groups]\ndev = ["pytest"]\n'
        '[tool.uv.workspace]\nmembers = [123, "../escape", "/abs/path", "packages/*"]\n',
        encoding="utf-8",
    )
    (ws / "packages" / "bad" / "pyproject.toml").write_text("{not toml", encoding="utf-8")
    (ws / "packages" / "core" / "pyproject.toml").write_text(
        '[project]\nname = "core"\n[project.optional-dependencies]\nsqlmesh = ["sqlmesh"]\n',
        encoding="utf-8",
    )
    ok_ws, cmd_ws, _ = await bootstrap_worktree_deps(ws)
    assert ok_ws is True and cmd_ws == "uv sync --all-packages --all-extras --group dev"

    # 2b) Workspace symlink escape pointing outside root does NOT enable --all-extras
    outside = tmp_path / "outside_pkg"
    outside.mkdir()
    (outside / "pyproject.toml").write_text(
        '[project]\nname = "outside"\n[project.optional-dependencies]\nsecret = ["evil"]\n',
        encoding="utf-8",
    )
    ws_escape = tmp_path / "ws_escape"
    (ws_escape / "packages").mkdir(parents=True)
    (ws_escape / "pyproject.toml").write_text(
        '[project]\nname = "root"\n[tool.uv.workspace]\nmembers = ["packages/*"]\n',
        encoding="utf-8",
    )
    (ws_escape / "packages" / "link").symlink_to(outside)
    ok_esc, cmd_esc, _ = await bootstrap_worktree_deps(ws_escape)
    assert ok_esc is True and cmd_esc == "uv sync --all-packages"

    # 3) Malformed root pyproject.toml falls back safely (with and without dev group)
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "pyproject.toml").write_text(
        "[dependency-groups]\ndev = [broken\n", encoding="utf-8"
    )
    ok_br, cmd_br, _ = await bootstrap_worktree_deps(broken)
    assert ok_br is True and cmd_br == "uv sync --group dev"

    broken_nodev = tmp_path / "broken_nodev"
    broken_nodev.mkdir()
    (broken_nodev / "pyproject.toml").write_text(
        "[project]\nname = [broken\n", encoding="utf-8"
    )
    ok_bn, cmd_bn, _ = await bootstrap_worktree_deps(broken_nodev)
    assert ok_bn is True and cmd_bn == "uv sync"


async def test_git_diff_between_and_list_changed_files(tmp_path: Path) -> None:
    repo, _remote = _init_repo_with_remote(tmp_path / "diff-repo")
    _git(repo, "checkout", "-b", "feat/42-diff")
    (repo / "a.txt").write_text("line1\n", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-m", "feat: add a")
    sha1 = _git(repo, "rev-parse", "HEAD")

    (repo / "a.txt").write_text("line1\n" + ("x" * 200) + "\n", encoding="utf-8")
    (repo / "b.txt").write_text("second\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "feat: update a and add b")
    sha2 = _git(repo, "rev-parse", "HEAD")

    # Invalid / identical / unknown SHAs return empty string
    assert await get_git_diff_between(repo, "not-a-sha", sha2) == ""
    assert await get_git_diff_between(repo, sha1, "not-a-sha") == ""
    assert await get_git_diff_between(repo, sha1, sha1) == ""
    assert await get_git_diff_between(repo, "000000000000", sha2) == ""

    delta = await get_git_diff_between(repo, sha1, sha2)
    assert "second" in delta
    assert "truncated" not in delta

    truncated = await get_git_diff_between(repo, sha1, sha2, max_chars=80)
    assert "delta diff truncated at 80 chars" in truncated

    # list_changed_files against origin/main and invalid branch
    assert await list_changed_files(repo, "main") == ["a.txt", "b.txt"]
    assert await list_changed_files(repo, "bad branch") == []
    assert await list_changed_files(repo, "nonexistent") == []

    # list_changed_files falls back to local branch ref when origin/<branch> is absent
    local_only = tmp_path / "local-diff"
    local_only.mkdir()
    _git(local_only, "init", "-b", "trunk")
    _git(local_only, "config", "user.email", "dev@example.com")
    _git(local_only, "config", "user.name", "Dev")
    (local_only / "init.txt").write_text("hi\n", encoding="utf-8")
    _git(local_only, "add", ".")
    _git(local_only, "commit", "-m", "init")
    _git(local_only, "checkout", "-b", "feat/local")
    assert await list_changed_files(local_only, "trunk") == []
    (local_only / "added.txt").write_text("new\n", encoding="utf-8")
    _git(local_only, "add", ".")
    _git(local_only, "commit", "-m", "add")
    assert await list_changed_files(local_only, "trunk") == ["added.txt"]


async def test_workflow_sandbox_wrapping_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """bootstrap_worktree_deps, run_repo_checks, and commit_and_push_worktree honor sandbox."""
    from atc.sandbox import SandboxConfig, SandboxUnavailableError

    repo, _remote = _init_repo_with_remote(tmp_path / "sb-repo")
    (repo / "Makefile").write_text("check:\n\t@echo ok\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "chore: add makefile and pyproject")
    _git(repo, "checkout", "-b", "feat/54-sb")
    (repo / "new.txt").write_text("hello\n", encoding="utf-8")

    # 1) Unavailable sandbox fails closed everywhere
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    unavail = SandboxConfig(mode="docker")

    with pytest.raises(SandboxUnavailableError):
        await bootstrap_worktree_deps(repo, sandbox=unavail)

    check_res = await run_repo_checks(repo, sandbox=unavail)
    assert check_res is not None
    assert check_res.passed is False
    assert "unavailable" in check_res.output

    cp_res = await commit_and_push_worktree(
        repo,
        branch="feat/54-sb",
        default_branch="main",
        commit_message="feat: test",
        push=False,
        sandbox=unavail,
    )
    assert cp_res.committed is False
    assert cp_res.error_stage == "sandbox"
    assert "unavailable" in cp_res.error
    assert is_recoverable_commit_push_error(cp_res) is False

    # 2) Available sandbox wraps _run_cmd calls (with git_dir_writable=True on git commit)
    monkeypatch.setattr(
        shutil, "which", lambda name: f"/usr/bin/{name}" if name in {"docker", "uv"} else None
    )
    docker_cfg = SandboxConfig(mode="docker", network="agents-only", image="python:3.12-slim")
    seen_calls: list[tuple[tuple[str, ...], str | None]] = []
    orig_exec = asyncio.create_subprocess_exec

    class _FakeProc:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return b"ok\n", b""

    async def fake_exec(*args: str, **kwargs):
        if args[0] == "docker":
            seen_calls.append((args, kwargs.get("env")))
            return _FakeProc()
        return await orig_exec(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    ok_dep, cmd_dep, _ = await bootstrap_worktree_deps(repo, sandbox=docker_cfg)
    assert ok_dep is True and cmd_dep == "uv sync"
    assert seen_calls[-1][0][0] == "docker"
    assert "--network" in seen_calls[-1][0]

    ok_chk = await run_repo_checks(repo, sandbox=docker_cfg)
    assert ok_chk is not None and ok_chk.passed is True
    assert seen_calls[-1][0][0] == "docker"

    cp_ok = await commit_and_push_worktree(
        repo,
        branch="feat/54-sb",
        default_branch="main",
        commit_message="feat: wrapped commit",
        push=False,
        sandbox=docker_cfg,
    )
    assert cp_ok.committed is True
    assert seen_calls[-1][0][0] == "docker"
    assert "commit" in seen_calls[-1][0]


async def test_list_dirty_prune_and_remove_worktree_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    non_git = tmp_path / "plain"
    non_git.mkdir()
    assert await list_git_worktrees(non_git) == []
    assert await prune_worktree_metadata(non_git) is False
    res_non_git = await remove_worktree(non_git, tmp_path / "agent-worktrees" / "x")
    assert res_non_git.status == "skipped_unsafe"
    assert res_non_git.to_dict()["status"] == "skipped_unsafe"

    repo, _ = _init_repo_with_remote(tmp_path)
    wt_root = tmp_path / "agent-worktrees"
    assert compute_worktree_base_dir(repo, base_dir=wt_root) == wt_root.resolve()

    # Provision two worktrees
    s_clean = await provision_worktree(
        repo, "feat/1-clean", base_dir=wt_root, sync_deps=False
    )
    s_dirty = await provision_worktree(
        repo, "feat/2-dirty", base_dir=wt_root, sync_deps=False
    )
    s_lock = await provision_worktree(
        repo, "feat/3-lock", base_dir=wt_root, sync_deps=False
    )

    # Lock feat/3-lock
    _git(repo, "worktree", "lock", str(s_lock.worktree_dir))

    # list_git_worktrees parses main, clean, dirty, locked
    listed = await list_git_worktrees(repo)
    by_branch = {w.branch: w for w in listed}
    assert by_branch["main"].is_main is True
    assert by_branch["feat/1-clean"].locked is False
    assert by_branch["feat/3-lock"].locked is True

    # Symlink refusal (checked before resolve)
    link_path = wt_root / "myrepo-link"
    link_path.symlink_to(s_clean.worktree_dir)
    res_sym = await remove_worktree(repo, link_path, base_dir=wt_root)
    assert res_sym.status == "skipped_unsafe"
    assert "symlink" in res_sym.reason.lower()
    link_path.unlink()

    # Primary repo refusal
    res_main = await remove_worktree(repo, repo, base_dir=wt_root)
    assert res_main.status == "skipped_unsafe"
    assert "primary" in res_main.reason.lower()

    # Outside allowed root refusal & root itself refusal
    outside = tmp_path / "outside-wt"
    outside.mkdir()
    assert (await remove_worktree(repo, outside, base_dir=wt_root)).status == "skipped_unsafe"
    assert (await remove_worktree(repo, wt_root, base_dir=wt_root)).status == "skipped_unsafe"

    # Unregistered directory inside wt_root refusal
    unreg = wt_root / "myrepo-unregistered"
    unreg.mkdir()
    res_unreg = await remove_worktree(repo, unreg, base_dir=wt_root)
    assert res_unreg.status == "skipped_unsafe"
    assert "not a registered" in res_unreg.reason.lower()

    # Active paths refusal (even with force=True)
    res_act = await remove_worktree(
        repo,
        s_clean.worktree_dir,
        active_paths={s_clean.worktree_dir},
        base_dir=wt_root,
        force=True,
    )
    assert res_act.status == "skipped_active"

    # Current working directory refusal (even with force=True)
    monkeypatch.chdir(s_clean.worktree_dir)
    res_cwd = await remove_worktree(repo, s_clean.worktree_dir, base_dir=wt_root, force=True)
    assert res_cwd.status == "skipped_active"
    monkeypatch.chdir(tmp_path)

    # Dry-run clean worktree
    res_dry_clean = await remove_worktree(
        repo, s_clean.worktree_dir, base_dir=wt_root, dry_run=True
    )
    assert res_dry_clean.status == "would_remove"
    assert res_dry_clean.reason == "Would remove clean worktree"
    assert s_clean.worktree_dir.exists()

    # Clean removal succeeds
    res_rm = await remove_worktree(repo, s_clean.worktree_dir, base_dir=wt_root)
    assert res_rm.status == "removed"
    assert res_rm.branch == "feat/1-clean"
    assert not s_clean.worktree_dir.exists()

    # Already-missing dry-run and non-dry-run prune
    res_miss_dry = await remove_worktree(
        repo, s_clean.worktree_dir, base_dir=wt_root, dry_run=True
    )
    assert res_miss_dry.status == "already_missing"
    res_miss = await remove_worktree(repo, s_clean.worktree_dir, base_dir=wt_root)
    assert res_miss.status == "already_missing"

    # Dirty worktree: uncommitted change skipped unless force=True
    (s_dirty.worktree_dir / "wip.txt").write_text("dirty\n", encoding="utf-8")
    dirty, dirty_reason = await is_worktree_dirty(s_dirty.worktree_dir)
    assert dirty is True
    assert "uncommitted" in dirty_reason
    res_dirty = await remove_worktree(repo, s_dirty.worktree_dir, base_dir=wt_root)
    assert res_dirty.status == "skipped_dirty"
    assert s_dirty.worktree_dir.exists()

    res_dry_force = await remove_worktree(
        repo, s_dirty.worktree_dir, base_dir=wt_root, force=True, dry_run=True
    )
    assert res_dry_force.status == "would_remove"
    assert res_dry_force.reason == "Would force-remove worktree"

    res_force_dirty = await remove_worktree(
        repo, s_dirty.worktree_dir, base_dir=wt_root, force=True
    )
    assert res_force_dirty.status == "removed"
    assert not s_dirty.worktree_dir.exists()

    # Locked worktree skipped unless force=True (uses double --force)
    res_locked = await remove_worktree(repo, s_lock.worktree_dir, base_dir=wt_root)
    assert res_locked.status == "skipped_locked"
    res_force_lock = await remove_worktree(
        repo, s_lock.worktree_dir, base_dir=wt_root, force=True
    )
    assert res_force_lock.status == "removed"
    assert not s_lock.worktree_dir.exists()

    # Prunable worktree parsed in list_git_worktrees
    s_prune = await provision_worktree(
        repo, "feat/4-prune", base_dir=wt_root, sync_deps=False
    )
    shutil.rmtree(s_prune.worktree_dir)
    listed_prune = await list_git_worktrees(repo)
    prune_entry = next(w for w in listed_prune if w.branch == "feat/4-prune")
    assert prune_entry.prunable is True
    assert await prune_worktree_metadata(repo) is True


async def test_worktree_cleanup_error_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _ = _init_repo_with_remote(tmp_path)
    wt_root = tmp_path / "agent-worktrees"
    setup = await provision_worktree(repo, "feat/5-err", base_dir=wt_root, sync_deps=False)

    import atc.workflow as wf

    orig_run = wf._run_cmd

    async def fail_status(args: list[str], **kwargs):
        if "status" in args:
            return 128, "fatal: bad index"
        return await orig_run(args, **kwargs)

    monkeypatch.setattr(wf, "_run_cmd", fail_status)
    dirty, reason = await is_worktree_dirty(setup.worktree_dir)
    assert dirty is True
    assert "git status failed" in reason

    async def fail_list(args: list[str], **kwargs):
        if "list" in args:
            return 1, "boom"
        return await orig_run(args, **kwargs)

    monkeypatch.setattr(wf, "_run_cmd", fail_list)
    assert await list_git_worktrees(repo) == []

    async def fake_merge_in_progress(_path: Path) -> bool:
        return True

    async def ok_status(args: list[str], **kwargs):
        if "status" in args:
            return 0, ""
        return await orig_run(args, **kwargs)

    monkeypatch.setattr(wf, "_run_cmd", ok_status)
    monkeypatch.setattr(wf, "is_merge_in_progress", fake_merge_in_progress)
    dirty_m, reason_m = await is_worktree_dirty(setup.worktree_dir)
    assert dirty_m is True
    assert reason_m == "merge in progress"

    monkeypatch.setattr(wf, "is_merge_in_progress", lambda _p: asyncio.sleep(0, result=False))

    async def fail_remove(args: list[str], **kwargs):
        if "remove" in args:
            return 1, "permission denied"
        return await orig_run(args, **kwargs)

    monkeypatch.setattr(wf, "_run_cmd", fail_remove)
    res_err = await remove_worktree(repo, setup.worktree_dir, base_dir=wt_root)
    assert res_err.status == "error"
    assert "permission denied" in res_err.reason

    # Parser handles blank line & stanza without trailing fields cleanly
    async def custom_list(args: list[str], **kwargs):
        if "list" in args:
            return (
                0,
                f"worktree {setup.worktree_dir}\nHEAD abcdef\n\n"
                f"worktree {repo}\nHEAD 123456\nbranch refs/heads/main\n",
            )
        return await orig_run(args, **kwargs)

    monkeypatch.setattr(wf, "_run_cmd", custom_list)
    parsed = await list_git_worktrees(repo)
    assert len(parsed) == 2
    assert parsed[0].head == "abcdef"
    assert parsed[1].is_main is True




