"""Tests for opt-in OS/container sandboxing (src/atc/sandbox.py) and CLI sandbox flags."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from atc import cli
from atc.config import DEFAULT_SETTINGS
from atc.db import Database
from atc.sandbox import (
    DEFAULT_SANDBOX_IMAGE,
    SENSITIVE_HOME_DIRS,
    SENSITIVE_HOME_FILES,
    SandboxConfig,
    SandboxError,
    SandboxUnavailableError,
    _escape_sbpl_string,
    _validate_mount_path,
    build_sandbox_env,
    build_seatbelt_profile,
    detect_sandbox_backends,
    is_sensitive_host_path,
    parse_env_allowlist,
    resolve_backend,
    resolve_sandbox_config,
    resolve_worktree_git_common_dir,
    validate_sandbox_image,
    validate_sandbox_mode,
    validate_sandbox_network,
    wrap_command,
)


def _mock_bins(monkeypatch: pytest.MonkeyPatch, available: set[str]) -> None:
    def fake_which(name: str) -> str | None:
        return f"/usr/bin/{name}" if name in available else None

    monkeypatch.setattr(shutil, "which", fake_which)


def test_validation_helpers() -> None:
    assert validate_sandbox_mode("  SEATBELT ") == "seatbelt"
    assert validate_sandbox_mode("", allow_empty=True) == ""
    with pytest.raises(ValueError, match="Invalid sandbox mode"):
        validate_sandbox_mode("")
    with pytest.raises(ValueError, match="Invalid sandbox mode"):
        validate_sandbox_mode("chroot")

    assert validate_sandbox_network("  Agents-Only ") == "agents-only"
    assert validate_sandbox_network("", allow_empty=True) == ""
    with pytest.raises(ValueError, match="Invalid sandbox network"):
        validate_sandbox_network("")
    with pytest.raises(ValueError, match="Invalid sandbox network"):
        validate_sandbox_network("bridge")

    assert validate_sandbox_image("ghcr.io/org/dev:1.2") == "ghcr.io/org/dev:1.2"
    assert validate_sandbox_image("", allow_empty=True) == ""
    with pytest.raises(ValueError, match="must not be empty"):
        validate_sandbox_image("   ")
    with pytest.raises(ValueError, match="Invalid sandbox image"):
        validate_sandbox_image("--privileged")
    with pytest.raises(ValueError, match="Invalid sandbox image"):
        validate_sandbox_image("bad image\nname")

    assert parse_env_allowlist(None) == ()
    assert parse_env_allowlist("  ,  ") == ()
    assert parse_env_allowlist("FOO, BAR , FOO, _BAZ_2") == ("FOO", "BAR", "_BAZ_2")
    with pytest.raises(ValueError, match="Invalid environment variable name"):
        parse_env_allowlist("GOOD,1BAD")


def test_sandbox_config_network_and_resolution() -> None:
    cfg_off = SandboxConfig(mode="off", network="agents-only")
    assert cfg_off.enabled is False
    assert cfg_off.allows_network("agent") is True
    assert cfg_off.allows_network("workflow") is False

    cfg_none = SandboxConfig(mode="docker", network="none")
    assert cfg_none.enabled is True
    assert cfg_none.allows_network("agent") is False
    assert cfg_none.allows_network("workflow") is False

    cfg_host = SandboxConfig(mode="docker", network="host")
    assert cfg_host.allows_network("agent") is True
    assert cfg_host.allows_network("workflow") is True

    resolved_default = resolve_sandbox_config({})
    assert resolved_default == SandboxConfig(
        mode="off",
        network="agents-only",
        image=DEFAULT_SANDBOX_IMAGE,
        env_allowlist=(),
    )

    settings = {
        **DEFAULT_SETTINGS,
        "sandbox_mode": "seatbelt",
        "sandbox_network": "none",
        "sandbox_image": "python:3.13-slim",
        "sandbox_env_allowlist": "CUSTOM_TOKEN, EXTRA_FLAG",
    }
    inherited = resolve_sandbox_config(settings, {})
    assert inherited.mode == "seatbelt"
    assert inherited.network == "none"
    assert inherited.image == "python:3.13-slim"
    assert inherited.env_allowlist == ("CUSTOM_TOKEN", "EXTRA_FLAG")

    overridden = resolve_sandbox_config(
        settings,
        {
            "sandbox_mode": "off",
            "sandbox_network": "host",
            "sandbox_image": "alpine:3.20",
        },
    )
    assert overridden.mode == "off"
    assert overridden.network == "host"
    assert overridden.image == "alpine:3.20"
    assert overridden.env_allowlist == ("CUSTOM_TOKEN", "EXTRA_FLAG")


def test_detect_and_resolve_backend_across_platforms(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_bins(monkeypatch, {"sandbox-exec", "docker"})
    darwin = {b["name"]: b for b in detect_sandbox_backends(platform="darwin")}
    assert darwin["seatbelt"]["available"] is True
    assert darwin["bwrap"]["available"] is False
    assert "unsupported platform 'darwin'" in darwin["bwrap"]["reason"]
    assert darwin["docker"]["available"] is True
    assert darwin["podman"]["available"] is False
    assert "not found on PATH" in darwin["podman"]["reason"]

    assert resolve_backend(SandboxConfig(mode="off"), platform="darwin") == "off"
    assert resolve_backend(SandboxConfig(mode="auto"), platform="darwin") == "seatbelt"
    assert resolve_backend(SandboxConfig(mode="docker"), platform="darwin") == "docker"

    with pytest.raises(SandboxUnavailableError, match="Available alternatives: seatbelt, docker"):
        resolve_backend(SandboxConfig(mode="podman"), platform="darwin")

    _mock_bins(monkeypatch, {"bwrap", "podman"})
    linux = {b["name"]: b for b in detect_sandbox_backends(platform="linux")}
    assert linux["seatbelt"]["available"] is False
    assert linux["bwrap"]["available"] is True
    assert resolve_backend(SandboxConfig(mode="auto"), platform="linux") == "bwrap"

    _mock_bins(monkeypatch, {"docker"})
    assert resolve_backend(SandboxConfig(mode="auto"), platform="linux") == "docker"
    assert resolve_backend(SandboxConfig(mode="auto"), platform="win32") == "docker"

    _mock_bins(monkeypatch, set())
    with pytest.raises(SandboxUnavailableError, match="No sandbox backend available"):
        resolve_backend(SandboxConfig(mode="auto"), platform="linux")
    with pytest.raises(SandboxUnavailableError, match="No alternative sandbox runtimes detected"):
        resolve_backend(SandboxConfig(mode="docker"), platform="darwin")


def test_sensitive_host_path_and_symlink_blocking(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    assert is_sensitive_host_path(home, home_dir=home) is True

    for rel in SENSITIVE_HOME_DIRS:
        target = home / rel
        target.mkdir(parents=True, exist_ok=True)
        nested = target / "secret_file"
        nested.write_text("secret", encoding="utf-8")
        assert is_sensitive_host_path(target, home_dir=home) is True
        assert is_sensitive_host_path(nested, home_dir=home) is True

    for rel in SENSITIVE_HOME_FILES:
        target = home / rel
        target.write_text("secret", encoding="utf-8")
        assert is_sensitive_host_path(target, home_dir=home) is True

    safe = tmp_path / "repo"
    safe.mkdir()
    assert is_sensitive_host_path(safe, home_dir=home) is False

    symlink_escape = safe / "ssh-link"
    symlink_escape.symlink_to(home / ".ssh")
    assert is_sensitive_host_path(symlink_escape, home_dir=home) is True


def test_mount_and_sbpl_validation(tmp_path: Path) -> None:
    valid = tmp_path / "ok"
    valid.mkdir()
    assert _validate_mount_path(valid) == valid.resolve()

    colon_path = tmp_path / "dir:with:colon"
    colon_path.mkdir()
    assert _validate_mount_path(colon_path, forbid_colon=False) == colon_path.resolve()
    with pytest.raises(SandboxError, match="containing ':'"):
        _validate_mount_path(colon_path, forbid_colon=True)

    with pytest.raises(SandboxError, match="control characters"):
        _validate_mount_path(Path("bad\npath"))
    with pytest.raises(SandboxError, match="control characters"):
        _escape_sbpl_string("bad\x00value")
    assert _escape_sbpl_string('a\\b"c') == 'a\\\\b\\"c'


def test_resolve_worktree_git_common_dir(tmp_path: Path) -> None:
    # Missing .git
    empty = tmp_path / "empty"
    empty.mkdir()
    assert resolve_worktree_git_common_dir(empty) is None

    # Normal repo (.git directory)
    normal = tmp_path / "normal"
    (normal / ".git").mkdir(parents=True)
    assert resolve_worktree_git_common_dir(normal) is None

    # Malformed .git file
    malformed = tmp_path / "malformed"
    malformed.mkdir()
    (malformed / ".git").write_text("not a gitdir pointer\n", encoding="utf-8")
    assert resolve_worktree_git_common_dir(malformed) is None

    # Empty gitdir value
    empty_ptr = tmp_path / "empty_ptr"
    empty_ptr.mkdir()
    (empty_ptr / ".git").write_text("gitdir:   \n", encoding="utf-8")
    assert resolve_worktree_git_common_dir(empty_ptr) is None

    # Missing gitdir target
    missing_ptr = tmp_path / "missing_ptr"
    missing_ptr.mkdir()
    (missing_ptr / ".git").write_text("gitdir: /nonexistent/path/wt\n", encoding="utf-8")
    assert resolve_worktree_git_common_dir(missing_ptr) is None

    # Linked worktree with relative gitdir + commondir
    common_git = tmp_path / "main-repo" / ".git"
    wt_gitdir = common_git / "worktrees" / "wt1"
    wt_gitdir.mkdir(parents=True)
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    wt = tmp_path / "wt1"
    wt.mkdir()
    (wt / ".git").write_text("gitdir: ../main-repo/.git/worktrees/wt1\n", encoding="utf-8")
    assert resolve_worktree_git_common_dir(wt) == common_git.resolve()

    # Linked worktree without commondir falls back to gitdir
    wt_nocommon_git = tmp_path / "nocommon" / "gitdir"
    wt_nocommon_git.mkdir(parents=True)
    wt2 = tmp_path / "wt2"
    wt2.mkdir()
    (wt2 / ".git").write_text(f"gitdir: {wt_nocommon_git}\n", encoding="utf-8")
    assert resolve_worktree_git_common_dir(wt2) == wt_nocommon_git.resolve()

    # Linked worktree where commondir target does not exist falls back to gitdir
    wt_bad_common = tmp_path / "badcommon" / "gitdir"
    wt_bad_common.mkdir(parents=True)
    (wt_bad_common / "commondir").write_text("/nonexistent-common\n", encoding="utf-8")
    wt3 = tmp_path / "wt3"
    wt3.mkdir()
    (wt3 / ".git").write_text(f"gitdir: {wt_bad_common}\n", encoding="utf-8")
    assert resolve_worktree_git_common_dir(wt3) == wt_bad_common.resolve()


def test_sandbox_oserror_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # .git read OSError
    wt_dot = tmp_path / "wt_dot"
    wt_dot.mkdir()
    dot_git = wt_dot / ".git"
    dot_git.write_text("gitdir: x\n", encoding="utf-8")

    # commondir read OSError
    wt_cd = tmp_path / "wt_cd"
    wt_cd.mkdir()
    gitdir = tmp_path / "gitdir"
    gitdir.mkdir()
    commondir = gitdir / "commondir"
    commondir.write_text("../..\n", encoding="utf-8")
    (wt_cd / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")

    orig_read_text = Path.read_text

    def failing_read_text(self: Path, *args, **kwargs) -> str:
        if self in (dot_git, commondir):
            raise OSError("unreadable")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", failing_read_text)
    assert resolve_worktree_git_common_dir(wt_dot) is None
    assert resolve_worktree_git_common_dir(wt_cd) == gitdir.resolve()

    # VIRTUAL_ENV resolve OSError inside build_sandbox_env
    orig_resolve = Path.resolve

    def failing_resolve(self: Path, *args, **kwargs) -> Path:
        if self.name == "bad-venv":
            raise OSError("broken symlink loop")
        return orig_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", failing_resolve)
    env = build_sandbox_env(
        SandboxConfig(mode="seatbelt"),
        workdir=wt_dot,
        base_env={"VIRTUAL_ENV": str(tmp_path / "bad-venv")},
    )
    assert "VIRTUAL_ENV" not in env


def test_build_sandbox_env_scrubs_secrets_and_applies_allowlist(tmp_path: Path) -> None:
    wt = tmp_path / "wt"
    wt_venv = wt / ".venv"
    wt_venv.mkdir(parents=True)
    foreign_venv = tmp_path / "foreign-venv"
    foreign_venv.mkdir()

    base_env = {
        "PATH": "/custom/bin:/usr/bin",
        "LANG": "en_US.UTF-8",
        "HOME": "/Users/alice",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "AZURE_CLIENT_SECRET": "az-secret",
        "GH_TOKEN": "gh-secret",
        "GITHUB_TOKEN": "github-secret",
        "SSH_AUTH_SOCK": "/tmp/ssh.sock",
        "KUBECONFIG": "/Users/alice/.kube/config",
        "MY_CUSTOM_FLAG": "allowed-value",
        "VIRTUAL_ENV": str(foreign_venv),
    }
    cfg = SandboxConfig(mode="seatbelt", env_allowlist=("MY_CUSTOM_FLAG", "MISSING_KEY"))
    env_ro = build_sandbox_env(cfg, workdir=wt, git_dir_writable=False, base_env=base_env)
    assert env_ro["PATH"] == "/custom/bin:/usr/bin"
    assert env_ro["LANG"] == "en_US.UTF-8"
    assert env_ro["HOME"] == "/tmp"
    assert env_ro["TMPDIR"] == "/tmp"
    assert env_ro["GIT_OPTIONAL_LOCKS"] == "0"
    assert env_ro["MY_CUSTOM_FLAG"] == "allowed-value"
    assert "MISSING_KEY" not in env_ro
    assert "VIRTUAL_ENV" not in env_ro
    for secret_key in (
        "AWS_SECRET_ACCESS_KEY",
        "AZURE_CLIENT_SECRET",
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "SSH_AUTH_SOCK",
        "KUBECONFIG",
    ):
        assert secret_key not in env_ro

    base_in_wt = {**base_env, "VIRTUAL_ENV": str(wt_venv)}
    env_rw = build_sandbox_env(cfg, workdir=wt, git_dir_writable=True, base_env=base_in_wt)
    assert env_rw["VIRTUAL_ENV"] == str(wt_venv)
    assert "GIT_OPTIONAL_LOCKS" not in env_rw


def test_wrap_command_all_backends_and_error_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    wt_root = tmp_path / "agent-worktrees"
    wt = wt_root / "repo-feat-1"
    common_git = tmp_path / "repo" / ".git"
    wt_gitdir = common_git / "worktrees" / "repo-feat-1"
    wt_gitdir.mkdir(parents=True)
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    wt.mkdir(parents=True)
    (wt / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")

    schema_file = tmp_path / "worker.schema.json"
    schema_file.write_text("{}", encoding="utf-8")
    extra_dir = tmp_path / "schemas"
    extra_dir.mkdir()
    inside_wt = wt / "local.json"
    inside_wt.write_text("{}", encoding="utf-8")
    inside_git = common_git / "config"
    inside_git.write_text("", encoding="utf-8")
    missing_extra = tmp_path / "does-not-exist.json"

    base_env = {"PATH": "/usr/bin:/bin", "AWS_SECRET_ACCESS_KEY": "should-be-dropped"}

    with pytest.raises(ValueError, match="empty command"):
        wrap_command([], workdir=wt, sandbox=SandboxConfig(mode="off"))

    # Off mode returns unwrapped command
    off = wrap_command(["echo", "hi"], workdir=wt, sandbox=SandboxConfig(mode="off"))
    assert off.backend == "off"
    assert off.args == ["echo", "hi"]
    assert off.network_allowed is True

    # Sensitive workdir / extra_ro_paths / symlink escape rejected
    _mock_bins(monkeypatch, {"sandbox-exec", "bwrap", "docker", "podman"})
    with pytest.raises(SandboxError, match="sensitive host path"):
        wrap_command(
            ["echo", "hi"],
            workdir=home / ".ssh",
            sandbox=SandboxConfig(mode="seatbelt"),
            platform="darwin",
            home_dir=home,
        )
    with pytest.raises(SandboxError, match="sensitive host path"):
        wrap_command(
            ["echo", "hi"],
            workdir=wt,
            sandbox=SandboxConfig(mode="seatbelt"),
            extra_ro_paths=[home / ".ssh"],
            platform="darwin",
            home_dir=home,
        )

    # Seatbelt: workflow mode denies network, blocks $HOME + sibling worktrees + sensitive paths
    sb_wf = wrap_command(
        ["pytest"],
        workdir=wt,
        sandbox=SandboxConfig(mode="seatbelt", network="agents-only"),
        purpose="workflow",
        git_dir_writable=False,
        extra_ro_paths=[schema_file, schema_file, extra_dir, inside_wt, inside_git, missing_extra],
        base_env=base_env,
        platform="darwin",
        home_dir=home,
    )
    assert sb_wf.backend == "seatbelt"
    assert sb_wf.network_allowed is False
    assert sb_wf.args[:2] == ["sandbox-exec", "-p"]
    assert sb_wf.args[-2:] == ["--", "pytest"]
    profile = sb_wf.args[2]
    assert "(deny network*)" in profile
    assert f'(deny file-read* (subpath "{home.resolve()}"))' in profile
    assert f'(deny file-read* (subpath "{wt_root.resolve()}"))' in profile
    assert f'(literal "{schema_file.resolve()}")' in profile
    assert f'(subpath "{extra_dir.resolve()}")' in profile
    assert profile.splitlines()[-1].startswith("(deny file-read* file-write*")
    assert str(home.resolve() / ".ssh") in profile.splitlines()[-1]
    assert str(home.resolve() / ".netrc") in profile.splitlines()[-1]
    assert str(common_git.resolve()) not in profile.split("(deny file-read*")[0]
    assert sb_wf.env is not None and "AWS_SECRET_ACCESS_KEY" not in sb_wf.env

    # Seatbelt: agent mode allows network, git_dir_writable=True allows write to common_git_dir
    sb_agent = wrap_command(
        ["agy"],
        workdir=wt,
        sandbox=SandboxConfig(mode="seatbelt", network="agents-only"),
        purpose="agent",
        git_dir_writable=True,
        base_env=base_env,
        platform="darwin",
        home_dir=home,
    )
    assert sb_agent.network_allowed is True
    assert "(deny network*)" not in sb_agent.args[2]
    assert str(common_git.resolve()) in sb_agent.args[2].split("(deny file-read*")[0]

    # Seatbelt helper directly with default home_dir
    direct_profile = build_seatbelt_profile(
        worktree_dir=wt.resolve(),
        common_git_dir=None,
        git_dir_writable=False,
        ro_paths=(),
        allow_network=False,
        home_dir=home,
    )
    assert "(deny network*)" in direct_profile

    # Bubblewrap: workflow (no network, ro git common dir) and agent (network, rw git common dir)
    bw_wf = wrap_command(
        ["pytest"],
        workdir=wt,
        sandbox=SandboxConfig(mode="bwrap", network="agents-only"),
        purpose="workflow",
        git_dir_writable=False,
        extra_ro_paths=[schema_file],
        base_env=base_env,
        platform="linux",
        home_dir=home,
    )
    assert bw_wf.backend == "bwrap"
    assert bw_wf.network_allowed is False
    assert "--unshare-net" in bw_wf.args
    assert "--clearenv" in bw_wf.args
    assert "--ro-bind" in bw_wf.args
    assert str(common_git.resolve()) in bw_wf.args
    assert str(schema_file.resolve()) in bw_wf.args
    assert bw_wf.args[-2:] == ["--", "pytest"]

    bw_agent = wrap_command(
        ["git", "commit"],
        workdir=wt,
        sandbox=SandboxConfig(mode="bwrap", network="host"),
        purpose="workflow",
        git_dir_writable=True,
        base_env=base_env,
        platform="linux",
        home_dir=home,
    )
    assert bw_agent.network_allowed is True
    assert "--unshare-net" not in bw_agent.args
    assert "--bind" in bw_agent.args
    assert common_git.resolve() in bw_agent.rw_mounts

    # Docker & Podman
    dk_wf = wrap_command(
        ["make", "check"],
        workdir=wt,
        sandbox=SandboxConfig(mode="docker", network="none", image="custom:1"),
        purpose="workflow",
        git_dir_writable=False,
        extra_ro_paths=[schema_file],
        base_env=base_env,
        platform="linux",
        home_dir=home,
    )
    assert dk_wf.backend == "docker"
    assert dk_wf.env is None
    assert "--cap-drop=ALL" in dk_wf.args
    assert "--security-opt=no-new-privileges" in dk_wf.args
    assert "--network" in dk_wf.args and "none" in dk_wf.args
    assert f"{wt.resolve()}:{wt.resolve()}:rw" in dk_wf.args
    assert f"{common_git.resolve()}:{common_git.resolve()}:ro" in dk_wf.args
    assert f"{schema_file.resolve()}:{schema_file.resolve()}:ro" in dk_wf.args
    assert not any("AWS_SECRET_ACCESS_KEY" in a for a in dk_wf.args)
    assert dk_wf.args[-3:] == ["custom:1", "make", "check"]

    pm_rw = wrap_command(
        ["git", "commit", "-m", "msg"],
        workdir=wt,
        sandbox=SandboxConfig(mode="podman", network="host", image="py:3.12"),
        purpose="workflow",
        git_dir_writable=True,
        base_env=base_env,
        platform="linux",
        home_dir=home,
    )
    assert pm_rw.backend == "podman"
    assert pm_rw.network_allowed is True
    assert "--network" not in pm_rw.args
    assert f"{common_git.resolve()}:{common_git.resolve()}:rw" in pm_rw.args


def test_cli_sandbox_flags_and_diagnostics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "atc.db"
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    _mock_bins(monkeypatch, {"docker"})

    # list-providers includes sandbox backends
    assert cli.main(["list-providers"]) == 0
    out_prov = capsys.readouterr().out
    assert "Sandbox Backends:" in out_prov
    assert "docker" in out_prov

    # Invalid sandbox flag rejected
    assert (
        cli.main(
            [
                "add-repo",
                str(repo_dir),
                "--provider",
                "local",
                "--sandbox-mode",
                "invalid",
                "--db",
                str(db_path),
            ]
        )
        == 1
    )
    assert "Invalid sandbox mode" in capsys.readouterr().err

    # Valid add-repo with sandbox flags
    assert (
        cli.main(
            [
                "add-repo",
                str(repo_dir),
                "--provider",
                "local",
                "--sandbox-mode",
                "docker",
                "--sandbox-network",
                "none",
                "--sandbox-image",
                "python:3.12-slim",
                "--db",
                str(db_path),
            ]
        )
        == 0
    )
    capsys.readouterr()

    db = Database(db_path)
    repos = db.list_repos()
    assert repos[0]["sandbox_mode"] == "docker"
    assert repos[0]["sandbox_network"] == "none"
    assert repos[0]["sandbox_image"] == "python:3.12-slim"

    # list-repos displays sandbox override
    assert cli.main(["list-repos", "--db", str(db_path)]) == 0
    assert "sandbox=docker" in capsys.readouterr().out

    # edit-repo invalid sandbox flag rejected
    assert (
        cli.main(
            [
                "edit-repo",
                str(repos[0]["id"]),
                "--sandbox-network",
                "bogus",
                "--db",
                str(db_path),
            ]
        )
        == 1
    )
    assert "Invalid sandbox network" in capsys.readouterr().err

    # edit-repo valid sandbox override
    assert (
        cli.main(
            [
                "edit-repo",
                str(repos[0]["id"]),
                "--sandbox-mode",
                "podman",
                "--sandbox-network",
                "agents-only",
                "--sandbox-image",
                "python:3.13-slim",
                "--db",
                str(db_path),
            ]
        )
        == 0
    )
    capsys.readouterr()
    updated = db.get_repo(repos[0]["id"])
    assert updated is not None
    assert updated["sandbox_mode"] == "podman"
    assert updated["sandbox_network"] == "agents-only"
    assert updated["sandbox_image"] == "python:3.13-slim"
