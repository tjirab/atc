"""Tests for pure-Python worktree provisioning, repo checks, and commit/push helpers."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from atc.workflow import (
    _run_cmd,
    _tail,
    bootstrap_worktree_deps,
    commit_and_push_worktree,
    compute_worktree_dir,
    derive_branch_name,
    detect_check_commands,
    detect_default_branch,
    format_pr_body,
    is_git_repo,
    provision_worktree,
    run_repo_checks,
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
