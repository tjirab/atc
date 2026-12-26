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
    assert is_sensitive_host_path(home.parent, home_dir=home) is True
    assert is_sensitive_host_path(Path("/"), home_dir=home) is True

    for rel in SENSITIVE_HOME_DIRS:
        target = home / rel
        target.mkdir(parents=True, exist_ok=True)
        nested = target / "secret_file"
        nested.write_text("secret", encoding="utf-8")
        assert is_sensitive_host_path(target, home_dir=home) is True
        assert is_sensitive_host_path(nested, home_dir=home) is True

    assert is_sensitive_host_path(home / ".config", home_dir=home) is True

    for rel in SENSITIVE_HOME_FILES:
        target = home / rel
        target.write_text("secret", encoding="utf-8")
        assert is_sensitive_host_path(target, home_dir=home) is True

    repo_in_home = home / "projects" / "repo"
    repo_in_home.mkdir(parents=True)
    assert is_sensitive_host_path(repo_in_home, home_dir=home) is False

    safe = tmp_path / "repo"
    safe.mkdir()
    assert is_sensitive_host_path(safe, home_dir=home) is False

    symlink_escape = safe / "ssh-link"
    symlink_escape.symlink_to(home / ".ssh")
    assert is_sensitive_host_path(symlink_escape, home_dir=home) is True

    config_link = safe / "config-link"
    config_link.symlink_to(home / ".config")
    assert is_sensitive_host_path(config_link, home_dir=home) is True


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


def _init_fake_git_dir(path: Path) -> Path:
    (path / "objects").mkdir(parents=True, exist_ok=True)
    (path / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    return path


def test_resolve_worktree_git_common_dir(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".config" / "gh").mkdir(parents=True)

    # Missing .git
    empty = tmp_path / "empty"
    empty.mkdir()
    assert resolve_worktree_git_common_dir(empty, home_dir=home) is None

    # Normal repo (.git directory)
    normal = tmp_path / "normal"
    _init_fake_git_dir(normal / ".git")
    assert resolve_worktree_git_common_dir(normal, home_dir=home) is None

    # Symlinked .git rejected
    sym_wt = tmp_path / "sym_wt"
    sym_wt.mkdir()
    (sym_wt / ".git").symlink_to(home / ".ssh")
    with pytest.raises(SandboxError, match="symlinked worktree .git"):
        resolve_worktree_git_common_dir(sym_wt, home_dir=home)

    # Malformed .git file
    malformed = tmp_path / "malformed"
    malformed.mkdir()
    (malformed / ".git").write_text("not a gitdir pointer\n", encoding="utf-8")
    with pytest.raises(SandboxError, match="malformed worktree .git"):
        resolve_worktree_git_common_dir(malformed, home_dir=home)

    # Empty and multiline .git files
    empty_file = tmp_path / "empty_file"
    empty_file.mkdir()
    (empty_file / ".git").write_text("   \n", encoding="utf-8")
    with pytest.raises(SandboxError, match="invalid worktree .git content"):
        resolve_worktree_git_common_dir(empty_file, home_dir=home)

    multiline = tmp_path / "multiline"
    multiline.mkdir()
    (multiline / ".git").write_text("gitdir: /a\nextra\n", encoding="utf-8")
    with pytest.raises(SandboxError, match="invalid worktree .git content"):
        resolve_worktree_git_common_dir(multiline, home_dir=home)

    # Empty gitdir value
    empty_ptr = tmp_path / "empty_ptr"
    empty_ptr.mkdir()
    (empty_ptr / ".git").write_text("gitdir:   \n", encoding="utf-8")
    with pytest.raises(SandboxError, match="empty gitdir pointer"):
        resolve_worktree_git_common_dir(empty_ptr, home_dir=home)

    # Symlinked gitdir target
    real_gitdir = _init_fake_git_dir(tmp_path / "real-gitdir")
    sym_target = tmp_path / "sym-gitdir-target"
    sym_target.symlink_to(real_gitdir)
    sym_ptr = tmp_path / "sym_ptr"
    sym_ptr.mkdir()
    (sym_ptr / ".git").write_text(f"gitdir: {sym_target}\n", encoding="utf-8")
    with pytest.raises(SandboxError, match="symlinked worktree gitdir target"):
        resolve_worktree_git_common_dir(sym_ptr, home_dir=home)

    # Sensitive gitdir targets rejected
    for sensitive in (home / ".ssh", home, Path("/"), home / ".config"):
        forged_wt = tmp_path / f"forged-{sensitive.name or 'root'}"
        forged_wt.mkdir()
        (forged_wt / ".git").write_text(f"gitdir: {sensitive}\n", encoding="utf-8")
        with pytest.raises(SandboxError, match="sensitive host path in worktree gitdir"):
            resolve_worktree_git_common_dir(forged_wt, home_dir=home)

    # Missing gitdir target
    missing_ptr = tmp_path / "missing_ptr"
    missing_ptr.mkdir()
    (missing_ptr / ".git").write_text("gitdir: /nonexistent/path/wt\n", encoding="utf-8")
    with pytest.raises(SandboxError, match="missing worktree gitdir directory"):
        resolve_worktree_git_common_dir(missing_ptr, home_dir=home)

    # gitdir inside worktree rejected
    self_wt = tmp_path / "self_wt"
    inside_gd = _init_fake_git_dir(self_wt / "fake-gitdir")
    (self_wt / ".git").write_text(f"gitdir: {inside_gd}\n", encoding="utf-8")
    with pytest.raises(SandboxError, match="worktree gitdir inside worktree"):
        resolve_worktree_git_common_dir(self_wt, home_dir=home)

    # Missing back-pointer (e.g., unrelated repo .git)
    unrelated_git = _init_fake_git_dir(tmp_path / "unrelated" / ".git")
    no_bp_wt = tmp_path / "no_bp_wt"
    no_bp_wt.mkdir()
    (no_bp_wt / ".git").write_text(f"gitdir: {unrelated_git}\n", encoding="utf-8")
    with pytest.raises(SandboxError, match="without gitdir back-pointer"):
        resolve_worktree_git_common_dir(no_bp_wt, home_dir=home)

    # Symlinked back-pointer rejected
    sym_bp_gd = _init_fake_git_dir(tmp_path / "sym_bp_gd")
    sym_bp_wt = tmp_path / "sym_bp_wt"
    sym_bp_wt.mkdir()
    (sym_bp_wt / ".git").write_text(f"gitdir: {sym_bp_gd}\n", encoding="utf-8")
    bp_target = tmp_path / "bp-target"
    bp_target.write_text(f"{(sym_bp_wt / '.git').resolve()}\n", encoding="utf-8")
    (sym_bp_gd / "gitdir").symlink_to(bp_target)
    with pytest.raises(SandboxError, match="symlinked worktree gitdir back-pointer"):
        resolve_worktree_git_common_dir(sym_bp_wt, home_dir=home)

    # Mismatched back-pointer rejected
    other_wt = tmp_path / "other_wt"
    other_wt.mkdir()
    bad_bp_gd = _init_fake_git_dir(tmp_path / "bad_bp_gd")
    (bad_bp_gd / "gitdir").write_text(f"{(other_wt / '.git').resolve()}\n", encoding="utf-8")
    bad_bp_wt = tmp_path / "bad_bp_wt"
    bad_bp_wt.mkdir()
    (bad_bp_wt / ".git").write_text(f"gitdir: {bad_bp_gd}\n", encoding="utf-8")
    with pytest.raises(SandboxError, match="back-pointer does not match"):
        resolve_worktree_git_common_dir(bad_bp_wt, home_dir=home)

    # Valid linked worktree with relative gitdir, relative back-pointer, and commondir
    common_git = _init_fake_git_dir(tmp_path / "main-repo" / ".git")
    wt_gitdir = common_git / "worktrees" / "wt1"
    wt_gitdir.mkdir(parents=True)
    wt = tmp_path / "wt1"
    wt.mkdir()
    (wt / ".git").write_text("gitdir: ../main-repo/.git/worktrees/wt1\n", encoding="utf-8")
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    (wt_gitdir / "gitdir").write_text("../../../../wt1/.git\n", encoding="utf-8")
    assert resolve_worktree_git_common_dir(wt, home_dir=home) == common_git.resolve()

    # Valid linked worktree without commondir (gitdir itself is valid git metadata)
    wt_nocommon_git = _init_fake_git_dir(tmp_path / "nocommon" / "gitdir")
    wt2 = tmp_path / "wt2"
    wt2.mkdir()
    (wt2 / ".git").write_text(f"gitdir: {wt_nocommon_git}\n", encoding="utf-8")
    (wt_nocommon_git / "gitdir").write_text(f"{(wt2 / '.git').resolve()}\n", encoding="utf-8")
    assert resolve_worktree_git_common_dir(wt2, home_dir=home) == wt_nocommon_git.resolve()

    # Missing HEAD or objects/ or symlinked HEAD/objects rejected
    wt_no_meta_gd = tmp_path / "nometa" / "gitdir"
    wt_no_meta_gd.mkdir(parents=True)
    wt_no_meta = tmp_path / "wt_no_meta"
    wt_no_meta.mkdir()
    (wt_no_meta / ".git").write_text(f"gitdir: {wt_no_meta_gd}\n", encoding="utf-8")
    (wt_no_meta_gd / "gitdir").write_text(f"{(wt_no_meta / '.git').resolve()}\n", encoding="utf-8")
    with pytest.raises(SandboxError, match="without HEAD/objects"):
        resolve_worktree_git_common_dir(wt_no_meta, home_dir=home)

    (wt_no_meta_gd / "HEAD").symlink_to(common_git / "HEAD")
    (wt_no_meta_gd / "objects").symlink_to(common_git / "objects")
    with pytest.raises(SandboxError, match="without HEAD/objects"):
        resolve_worktree_git_common_dir(wt_no_meta, home_dir=home)

    # Symlinked commondir file rejected
    sym_cd_gd = tmp_path / "sym_cd_gd"
    sym_cd_gd.mkdir()
    wt_sym_cd = tmp_path / "wt_sym_cd"
    wt_sym_cd.mkdir()
    (wt_sym_cd / ".git").write_text(f"gitdir: {sym_cd_gd}\n", encoding="utf-8")
    (sym_cd_gd / "gitdir").write_text(f"{(wt_sym_cd / '.git').resolve()}\n", encoding="utf-8")
    cd_file_target = tmp_path / "cd-file-target"
    cd_file_target.write_text(f"{common_git}\n", encoding="utf-8")
    (sym_cd_gd / "commondir").symlink_to(cd_file_target)
    with pytest.raises(SandboxError, match="symlinked worktree commondir"):
        resolve_worktree_git_common_dir(wt_sym_cd, home_dir=home)

    # Symlinked commondir target rejected
    sym_cd_dir = tmp_path / "sym-cd-dir"
    sym_cd_dir.symlink_to(common_git)
    (sym_cd_gd / "commondir").unlink()
    (sym_cd_gd / "commondir").write_text(f"{sym_cd_dir}\n", encoding="utf-8")
    with pytest.raises(SandboxError, match="symlinked worktree commondir target"):
        resolve_worktree_git_common_dir(wt_sym_cd, home_dir=home)

    # Sensitive commondir target rejected
    (sym_cd_gd / "commondir").write_text(f"{home / '.ssh'}\n", encoding="utf-8")
    with pytest.raises(SandboxError, match="sensitive host path in worktree commondir"):
        resolve_worktree_git_common_dir(wt_sym_cd, home_dir=home)

    # Missing commondir target rejected
    (sym_cd_gd / "commondir").write_text("/nonexistent-common\n", encoding="utf-8")
    with pytest.raises(SandboxError, match="missing worktree commondir directory"):
        resolve_worktree_git_common_dir(wt_sym_cd, home_dir=home)

    # Crafted commondir outside <common>/worktrees/ rejected
    (sym_cd_gd / "commondir").write_text(f"{common_git}\n", encoding="utf-8")
    with pytest.raises(SandboxError, match="outside commondir worktrees/"):
        resolve_worktree_git_common_dir(wt_sym_cd, home_dir=home)

    # common_git_dir containing worktree rejected
    nested_wt = common_git / "nested-wt"
    nested_wt.mkdir()
    nested_gd = common_git / "worktrees" / "nested-wt"
    nested_gd.mkdir(parents=True)
    (nested_wt / ".git").write_text(f"gitdir: {nested_gd}\n", encoding="utf-8")
    (nested_gd / "commondir").write_text("../..\n", encoding="utf-8")
    (nested_gd / "gitdir").write_text(f"{(nested_wt / '.git').resolve()}\n", encoding="utf-8")
    with pytest.raises(SandboxError, match="common dir containing worktree"):
        resolve_worktree_git_common_dir(nested_wt, home_dir=home)


def test_sandbox_oserror_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()

    # .git read OSError
    wt_dot = tmp_path / "wt_dot"
    wt_dot.mkdir()
    dot_git = wt_dot / ".git"
    dot_git.write_text("gitdir: x\n", encoding="utf-8")

    # commondir read OSError
    wt_cd = tmp_path / "wt_cd"
    wt_cd.mkdir()
    gitdir = _init_fake_git_dir(tmp_path / "gitdir")
    commondir = gitdir / "commondir"
    commondir.write_text("../..\n", encoding="utf-8")
    (wt_cd / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    (gitdir / "gitdir").write_text(f"{(wt_cd / '.git').resolve()}\n", encoding="utf-8")

    orig_read_text = Path.read_text

    def failing_read_text(self: Path, *args, **kwargs) -> str:
        if self in (dot_git.resolve(), commondir.resolve()):
            raise OSError("unreadable")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", failing_read_text)
    with pytest.raises(SandboxError, match="Failed to read worktree .git"):
        resolve_worktree_git_common_dir(wt_dot, home_dir=home)
    with pytest.raises(SandboxError, match="Failed to read worktree commondir"):
        resolve_worktree_git_common_dir(wt_cd, home_dir=home)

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
    (home / ".config" / "gcloud").mkdir(parents=True)
    wt_root = tmp_path / "agent-worktrees"
    wt = wt_root / "repo-feat-1"
    common_git = _init_fake_git_dir(tmp_path / "repo" / ".git")
    wt_gitdir = common_git / "worktrees" / "repo-feat-1"
    wt_gitdir.mkdir(parents=True)
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    wt.mkdir(parents=True)
    (wt / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    (wt_gitdir / "gitdir").write_text(f"{(wt / '.git').resolve()}\n", encoding="utf-8")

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

    # Sensitive workdir / extra_ro_paths / ancestors / symlink escape rejected
    _mock_bins(monkeypatch, {"sandbox-exec", "bwrap", "docker", "podman"})
    for bad_path in (home / ".ssh", Path("/"), home.parent, home / ".config"):
        with pytest.raises(SandboxError, match="sensitive host path"):
            wrap_command(
                ["echo", "hi"],
                workdir=bad_path,
                sandbox=SandboxConfig(mode="seatbelt"),
                platform="darwin",
                home_dir=home,
            )
        with pytest.raises(SandboxError, match="sensitive host path"):
            wrap_command(
                ["echo", "hi"],
                workdir=wt,
                sandbox=SandboxConfig(mode="docker"),
                extra_ro_paths=[bad_path],
                platform="linux",
                home_dir=home,
            )

    # Forged .git / commondir / symlinked .git rejected across backends (including rw git dir)
    forged_wt = tmp_path / "forged-wrap-wt"
    forged_wt.mkdir()
    unrelated_git = _init_fake_git_dir(tmp_path / "unrelated-wrap" / ".git")
    forged_gd = tmp_path / "forged-wrap-gd"
    forged_gd.mkdir()
    (forged_gd / "commondir").write_text(f"{home / '.ssh'}\n", encoding="utf-8")
    (forged_gd / "gitdir").write_text(f"{(forged_wt / '.git').resolve()}\n", encoding="utf-8")

    for mode, plat in (("seatbelt", "darwin"), ("bwrap", "linux"), ("docker", "linux")):
        for dot_git_content in (
            f"gitdir: {home / '.ssh'}\n",
            f"gitdir: {home}\n",
            f"gitdir: {unrelated_git}\n",
            f"gitdir: {forged_gd}\n",
        ):
            (forged_wt / ".git").write_text(dot_git_content, encoding="utf-8")
            with pytest.raises(SandboxError):
                wrap_command(
                    ["git", "commit", "-m", "msg"],
                    workdir=forged_wt,
                    sandbox=SandboxConfig(mode=mode),
                    git_dir_writable=True,
                    platform=plat,
                    home_dir=home,
                )
        (forged_wt / ".git").unlink()
        (forged_wt / ".git").symlink_to(home / ".ssh")
        with pytest.raises(SandboxError, match="symlinked worktree .git"):
            wrap_command(
                ["git", "commit", "-m", "msg"],
                workdir=forged_wt,
                sandbox=SandboxConfig(mode=mode),
                git_dir_writable=True,
                platform=plat,
                home_dir=home,
            )
        (forged_wt / ".git").unlink()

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
