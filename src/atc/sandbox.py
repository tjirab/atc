"""Optional OS- and container-level sandboxing for per-worktree subprocess execution."""

from __future__ import annotations

import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

VALID_SANDBOX_MODES: tuple[str, ...] = ("off", "auto", "seatbelt", "bwrap", "docker", "podman")
VALID_SANDBOX_NETWORKS: tuple[str, ...] = ("none", "agents-only", "host")
DEFAULT_SANDBOX_IMAGE = "python:3.12-slim"

_IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:@-]{0,254}$")
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DEFAULT_PATH = "/usr/local/bin:/usr/bin:/bin"

SAFE_BASE_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "TZ",
        "USER",
        "LOGNAME",
        "SHELL",
        "NO_COLOR",
        "FORCE_COLOR",
        "CI",
        "GIT_AUTHOR_NAME",
        "GIT_AUTHOR_EMAIL",
        "GIT_COMMITTER_NAME",
        "GIT_COMMITTER_EMAIL",
    }
)

SENSITIVE_HOME_DIRS: tuple[str, ...] = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    ".azure",
    ".config/gcloud",
    ".config/gh",
    ".docker",
)

SENSITIVE_HOME_FILES: tuple[str, ...] = (
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".git-credentials",
)

_BWRAP_SYSTEM_RO_PATHS: tuple[str, ...] = (
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/etc/ssl",
    "/etc/ca-certificates",
    "/etc/hosts",
    "/etc/passwd",
    "/etc/group",
)


class SandboxError(RuntimeError):
    """Base error raised when a sandboxed command cannot be safely prepared."""


class SandboxUnavailableError(SandboxError):
    """Raised when the requested sandbox runtime is unavailable on the host."""


@dataclass(frozen=True, slots=True)
class SandboxConfig:
    """Normalized sandbox configuration resolved from global and per-repo settings."""

    mode: str = "off"
    network: str = "agents-only"
    image: str = DEFAULT_SANDBOX_IMAGE
    env_allowlist: tuple[str, ...] = ()

    @property
    def enabled(self) -> bool:
        """Return True when sandboxing is enabled (mode != 'off')."""
        return self.mode != "off"

    def allows_network(self, purpose: Literal["agent", "workflow"]) -> bool:
        """Return True if outbound network access is allowed for `purpose`."""
        if self.network == "none":
            return False
        if self.network == "host":
            return True
        return purpose == "agent"


@dataclass(frozen=True, slots=True)
class WrappedCommand:
    """Command invocation transformed to execute inside a sandbox backend."""

    args: list[str]
    env: dict[str, str] | None
    cwd: Path
    backend: str
    network_allowed: bool
    ro_mounts: tuple[Path, ...] = ()
    rw_mounts: tuple[Path, ...] = ()


def validate_sandbox_mode(value: str, *, allow_empty: bool = False) -> str:
    """Validate and normalize a sandbox mode value."""
    cleaned = value.strip().lower()
    if not cleaned:
        if allow_empty:
            return ""
        raise ValueError(f"Invalid sandbox mode ''; expected one of {VALID_SANDBOX_MODES}")
    if cleaned not in VALID_SANDBOX_MODES:
        raise ValueError(f"Invalid sandbox mode '{value}'; expected one of {VALID_SANDBOX_MODES}")
    return cleaned


def validate_sandbox_network(value: str, *, allow_empty: bool = False) -> str:
    """Validate and normalize a sandbox network policy value."""
    cleaned = value.strip().lower()
    if not cleaned:
        if allow_empty:
            return ""
        raise ValueError(f"Invalid sandbox network ''; expected one of {VALID_SANDBOX_NETWORKS}")
    if cleaned not in VALID_SANDBOX_NETWORKS:
        raise ValueError(
            f"Invalid sandbox network '{value}'; expected one of {VALID_SANDBOX_NETWORKS}"
        )
    return cleaned


def validate_sandbox_image(value: str, *, allow_empty: bool = False) -> str:
    """Validate a container image reference for docker/podman backends."""
    cleaned = value.strip()
    if not cleaned:
        if allow_empty:
            return ""
        raise ValueError("Sandbox image must not be empty")
    if not _IMAGE_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid sandbox image '{value}'; must match {_IMAGE_RE.pattern}"
        )
    return cleaned


def parse_env_allowlist(raw: str | None) -> tuple[str, ...]:
    """Parse and validate a comma-separated environment variable allowlist."""
    if not raw or not raw.strip():
        return ()
    seen: list[str] = []
    for part in raw.split(","):
        name = part.strip()
        if not name:
            continue
        if not _ENV_NAME_RE.fullmatch(name):
            raise ValueError(f"Invalid environment variable name in allowlist: '{name}'")
        if name not in seen:
            seen.append(name)
    return tuple(seen)


def resolve_sandbox_config(
    settings: dict[str, str],
    repo: dict[str, Any] | None = None,
) -> SandboxConfig:
    """Resolve effective SandboxConfig with per-repo values overriding global settings."""
    repo_mode = str((repo or {}).get("sandbox_mode") or "").strip()
    repo_network = str((repo or {}).get("sandbox_network") or "").strip()
    repo_image = str((repo or {}).get("sandbox_image") or "").strip()

    raw_mode = repo_mode or str(settings.get("sandbox_mode") or "").strip() or "off"
    raw_network = (
        repo_network or str(settings.get("sandbox_network") or "").strip() or "agents-only"
    )
    raw_image = (
        repo_image or str(settings.get("sandbox_image") or "").strip() or DEFAULT_SANDBOX_IMAGE
    )

    return SandboxConfig(
        mode=validate_sandbox_mode(raw_mode),
        network=validate_sandbox_network(raw_network),
        image=validate_sandbox_image(raw_image),
        env_allowlist=parse_env_allowlist(settings.get("sandbox_env_allowlist")),
    )


def detect_sandbox_backends(*, platform: str | None = None) -> list[dict[str, Any]]:
    """Probe host sandbox backends and return availability status and diagnostics."""
    plat = platform if platform is not None else sys.platform
    backends: list[dict[str, Any]] = []

    if plat == "darwin":
        seatbelt_bin = shutil.which("sandbox-exec")
        backends.append(
            {
                "name": "seatbelt",
                "display_name": "macOS Seatbelt (sandbox-exec)",
                "available": seatbelt_bin is not None,
                "binary": seatbelt_bin or "",
                "reason": "" if seatbelt_bin else "sandbox-exec not found on PATH",
            }
        )
    else:
        backends.append(
            {
                "name": "seatbelt",
                "display_name": "macOS Seatbelt (sandbox-exec)",
                "available": False,
                "binary": "",
                "reason": f"unsupported platform '{plat}' (macOS only)",
            }
        )

    if plat.startswith("linux"):
        bwrap_bin = shutil.which("bwrap")
        backends.append(
            {
                "name": "bwrap",
                "display_name": "Linux bubblewrap (bwrap)",
                "available": bwrap_bin is not None,
                "binary": bwrap_bin or "",
                "reason": "" if bwrap_bin else "bwrap not found on PATH",
            }
        )
    else:
        backends.append(
            {
                "name": "bwrap",
                "display_name": "Linux bubblewrap (bwrap)",
                "available": False,
                "binary": "",
                "reason": f"unsupported platform '{plat}' (Linux only)",
            }
        )

    for name, display in (
        ("docker", "Docker container (docker)"),
        ("podman", "Podman container (podman)"),
    ):
        binary = shutil.which(name)
        backends.append(
            {
                "name": name,
                "display_name": display,
                "available": binary is not None,
                "binary": binary or "",
                "reason": "" if binary else f"{name} not found on PATH",
            }
        )

    return backends


def resolve_backend(config: SandboxConfig, *, platform: str | None = None) -> str:
    """Resolve the active sandbox backend name, failing closed when unavailable."""
    if not config.enabled:
        return "off"

    plat = platform if platform is not None else sys.platform
    probed = {b["name"]: b for b in detect_sandbox_backends(platform=plat)}

    if config.mode == "auto":
        order = (
            ("seatbelt", "docker", "podman")
            if plat == "darwin"
            else ("bwrap", "docker", "podman")
            if plat.startswith("linux")
            else ("docker", "podman")
        )
        for candidate in order:
            if probed[candidate]["available"]:
                return candidate
        details = "; ".join(f"{name}: {probed[name]['reason']}" for name in order)
        raise SandboxUnavailableError(
            "No sandbox backend available for sandbox_mode='auto' "
            f"({details}). Install a supported sandbox runtime or set sandbox_mode=off."
        )

    selected = probed[config.mode]
    if selected["available"]:
        return config.mode

    alternatives = [name for name, info in probed.items() if info["available"]]
    alt_note = (
        f" Available alternatives: {', '.join(alternatives)}."
        if alternatives
        else " No alternative sandbox runtimes detected."
    )
    raise SandboxUnavailableError(
        f"Requested sandbox backend '{config.mode}' is unavailable: {selected['reason']}."
        f"{alt_note} Install '{config.mode}' or set sandbox_mode=off."
    )


def is_sensitive_host_path(path: Path, *, home_dir: Path | None = None) -> bool:
    """Return True if `path` targets `$HOME`, its ancestors, or sensitive host paths."""
    resolved = path.resolve()
    home = (home_dir or Path.home()).resolve()
    if home.is_relative_to(resolved):
        return True
    for rel in (*SENSITIVE_HOME_DIRS, *SENSITIVE_HOME_FILES):
        target = (home / rel).resolve()
        if resolved.is_relative_to(target) or target.is_relative_to(resolved):
            return True
    return False


def _validate_mount_path(path: Path, *, forbid_colon: bool = False) -> Path:
    resolved = path.resolve()
    text = str(resolved)
    if any(ch in text for ch in ("\x00", "\n", "\r")):
        raise SandboxError(f"Refusing to mount path with control characters: {text!r}")
    if forbid_colon and ":" in text:
        raise SandboxError(f"Refusing to mount path containing ':' in container backend: {text}")
    return resolved


def _escape_sbpl_string(value: str) -> str:
    if any(ch in value for ch in ("\x00", "\n", "\r")):
        raise SandboxError(f"Refusing to embed control characters in SBPL profile: {value!r}")
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _read_git_pointer_file(path: Path, *, label: str) -> str:
    if path.is_symlink():
        raise SandboxError(f"Refusing symlinked {label}: {path}")
    try:
        content = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError as exc:
        raise SandboxError(f"Failed to read {label} {path}: {exc}") from exc
    if not content or any(ch in content for ch in ("\x00", "\n", "\r")):
        raise SandboxError(f"Refusing invalid {label} content in {path}")
    return content


def _is_git_metadata_dir(path: Path) -> bool:
    head = path / "HEAD"
    objects = path / "objects"
    return (
        not head.is_symlink()
        and head.is_file()
        and not objects.is_symlink()
        and objects.is_dir()
    )


def _verify_worktree_backpointer(gitdir_resolved: Path, dot_git: Path) -> None:
    backptr_file = gitdir_resolved / "gitdir"
    if not backptr_file.is_symlink() and not backptr_file.is_file():
        raise SandboxError(
            f"Refusing worktree gitdir without gitdir back-pointer: {gitdir_resolved}"
        )
    raw_backptr = _read_git_pointer_file(backptr_file, label="worktree gitdir back-pointer")
    backptr_path = Path(raw_backptr)
    if not backptr_path.is_absolute():
        backptr_path = gitdir_resolved / backptr_path
    if backptr_path.resolve() != dot_git:
        raise SandboxError(
            f"Refusing worktree gitdir whose back-pointer does not match {dot_git}: "
            f"{gitdir_resolved}"
        )


def resolve_worktree_git_common_dir(
    worktree_path: Path,
    *,
    home_dir: Path | None = None,
) -> Path | None:
    """Resolve and validate the shared git metadata dir for a linked git worktree."""
    worktree_resolved = worktree_path.resolve()
    dot_git = worktree_resolved / ".git"
    if dot_git.is_symlink():
        raise SandboxError(f"Refusing symlinked worktree .git: {dot_git}")
    if not dot_git.is_file():
        return None
    content = _read_git_pointer_file(dot_git, label="worktree .git")
    if not content.startswith("gitdir:"):
        raise SandboxError(f"Refusing malformed worktree .git file: {dot_git}")
    raw_gitdir = content.removeprefix("gitdir:").strip()
    if not raw_gitdir:
        raise SandboxError(f"Refusing empty gitdir pointer in worktree .git: {dot_git}")
    gitdir_path = Path(raw_gitdir)
    if not gitdir_path.is_absolute():
        gitdir_path = worktree_resolved / gitdir_path
    if gitdir_path.is_symlink():
        raise SandboxError(f"Refusing symlinked worktree gitdir target: {gitdir_path}")
    gitdir_resolved = gitdir_path.resolve()
    if is_sensitive_host_path(gitdir_resolved, home_dir=home_dir):
        raise SandboxError(
            f"Refusing sensitive host path in worktree gitdir: {gitdir_resolved}"
        )
    if not gitdir_resolved.is_dir():
        raise SandboxError(f"Refusing missing worktree gitdir directory: {gitdir_resolved}")
    if gitdir_resolved.is_relative_to(worktree_resolved):
        raise SandboxError(
            f"Refusing worktree gitdir inside worktree: {gitdir_resolved}"
        )
    _verify_worktree_backpointer(gitdir_resolved, dot_git)

    commondir_file = gitdir_resolved / "commondir"
    if commondir_file.is_symlink() or commondir_file.is_file():
        raw_common = _read_git_pointer_file(commondir_file, label="worktree commondir")
        common_path = Path(raw_common)
        if not common_path.is_absolute():
            common_path = gitdir_resolved / common_path
        if common_path.is_symlink():
            raise SandboxError(f"Refusing symlinked worktree commondir target: {common_path}")
        common_resolved = common_path.resolve()
        if is_sensitive_host_path(common_resolved, home_dir=home_dir):
            raise SandboxError(
                f"Refusing sensitive host path in worktree commondir: {common_resolved}"
            )
        if not common_resolved.is_dir():
            raise SandboxError(
                f"Refusing missing worktree commondir directory: {common_resolved}"
            )
        if gitdir_resolved.parent != common_resolved / "worktrees":
            raise SandboxError(
                f"Refusing worktree gitdir outside commondir worktrees/: {gitdir_resolved}"
            )
    else:
        common_resolved = gitdir_resolved

    if worktree_resolved.is_relative_to(common_resolved):
        raise SandboxError(
            f"Refusing worktree git common dir containing worktree: {common_resolved}"
        )
    if not _is_git_metadata_dir(common_resolved):
        raise SandboxError(
            f"Refusing invalid git metadata dir without HEAD/objects: {common_resolved}"
        )
    return common_resolved


def build_sandbox_env(
    config: SandboxConfig,
    *,
    workdir: Path,
    git_dir_writable: bool = False,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Construct a scrubbed allowlisted environment for sandboxed execution."""
    source_env = os.environ if base_env is None else base_env
    env: dict[str, str] = {}
    for key in SAFE_BASE_ENV_KEYS:
        if key in source_env:
            env[key] = source_env[key]

    env.setdefault("PATH", _DEFAULT_PATH)
    env["HOME"] = "/tmp"
    env["TMPDIR"] = "/tmp"
    env["XDG_CACHE_HOME"] = "/tmp/.cache"
    env["XDG_CONFIG_HOME"] = "/tmp/.config"

    if not git_dir_writable:
        env["GIT_OPTIONAL_LOCKS"] = "0"

    venv = source_env.get("VIRTUAL_ENV")
    if venv:
        try:
            if Path(venv).resolve().is_relative_to(workdir.resolve()):
                env["VIRTUAL_ENV"] = venv
        except OSError:
            pass

    for key in config.env_allowlist:
        if key in source_env:
            env[key] = source_env[key]

    return env


def build_seatbelt_profile(
    *,
    worktree_dir: Path,
    common_git_dir: Path | None,
    git_dir_writable: bool,
    ro_paths: tuple[Path, ...],
    allow_network: bool,
    home_dir: Path | None = None,
) -> str:
    """Build a macOS Seatbelt SBPL profile isolating reads, writes, and network."""
    home = (home_dir or Path.home()).resolve()
    esc = _escape_sbpl_string

    lines: list[str] = [
        "(version 1)",
        "(allow default)",
    ]
    if not allow_network:
        lines.append("(deny network*)")

    # Write isolation: allow only worktree, optional writable git common dir, temp, and /dev.
    write_targets = [
        f'(subpath "{esc(str(worktree_dir))}")',
        '(subpath "/tmp")',
        '(subpath "/private/tmp")',
        '(subpath "/private/var/folders")',
        '(literal "/dev/null")',
        '(literal "/dev/zero")',
        '(literal "/dev/tty")',
        '(regex #"^/dev/fd/")',
    ]
    if common_git_dir is not None and git_dir_writable:
        write_targets.append(f'(subpath "{esc(str(common_git_dir))}")')

    lines.append("(deny file-write*)")
    lines.append(f"(allow file-write* {' '.join(write_targets)})")

    # Read isolation: block $HOME (and sibling worktrees) except metadata and explicit mounts.
    lines.append(f'(deny file-read* (subpath "{esc(str(home))}"))')
    lines.append(f'(allow file-read-metadata (subpath "{esc(str(home))}"))')
    if worktree_dir.parent.name == "agent-worktrees":
        parent_esc = esc(str(worktree_dir.parent))
        lines.append(f'(deny file-read* (subpath "{parent_esc}"))')
        lines.append(f'(allow file-read-metadata (subpath "{parent_esc}"))')

    read_targets = [f'(subpath "{esc(str(worktree_dir))}")']
    if common_git_dir is not None:
        read_targets.append(f'(subpath "{esc(str(common_git_dir))}")')
    for ro_path in ro_paths:
        kind = "subpath" if ro_path.is_dir() else "literal"
        read_targets.append(f'({kind} "{esc(str(ro_path))}")')
    lines.append(f"(allow file-read* {' '.join(read_targets)})")

    # Last rules take highest precedence in SBPL: always deny sensitive host paths.
    sensitive_rules = [
        f'(subpath "{esc(str(home / rel))}")' for rel in SENSITIVE_HOME_DIRS
    ] + [
        f'(literal "{esc(str(home / rel))}")' for rel in SENSITIVE_HOME_FILES
    ]
    lines.append(f"(deny file-read* file-write* {' '.join(sensitive_rules)})")

    return "\n".join(lines)


def _wrap_seatbelt(
    args: list[str],
    *,
    worktree_dir: Path,
    common_git_dir: Path | None,
    git_dir_writable: bool,
    ro_paths: tuple[Path, ...],
    allow_network: bool,
    scrubbed_env: dict[str, str],
    home_dir: Path | None,
) -> WrappedCommand:
    profile = build_seatbelt_profile(
        worktree_dir=worktree_dir,
        common_git_dir=common_git_dir,
        git_dir_writable=git_dir_writable,
        ro_paths=ro_paths,
        allow_network=allow_network,
        home_dir=home_dir,
    )
    rw_mounts = (worktree_dir, common_git_dir) if (common_git_dir and git_dir_writable) else (
        worktree_dir,
    )
    ro_mounts = (
        (common_git_dir, *ro_paths) if (common_git_dir and not git_dir_writable) else ro_paths
    )
    return WrappedCommand(
        args=["sandbox-exec", "-p", profile, "--", *args],
        env=scrubbed_env,
        cwd=worktree_dir,
        backend="seatbelt",
        network_allowed=allow_network,
        ro_mounts=ro_mounts,
        rw_mounts=rw_mounts,
    )


def _wrap_bwrap(
    args: list[str],
    *,
    worktree_dir: Path,
    common_git_dir: Path | None,
    git_dir_writable: bool,
    ro_paths: tuple[Path, ...],
    allow_network: bool,
    scrubbed_env: dict[str, str],
) -> WrappedCommand:
    cmd: list[str] = [
        "bwrap",
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
    ]
    if not allow_network:
        cmd.append("--unshare-net")
    cmd.extend(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"])

    sys_paths = list(_BWRAP_SYSTEM_RO_PATHS)
    if allow_network:
        sys_paths.append("/etc/resolv.conf")
    for sys_path in sys_paths:
        if os.path.exists(sys_path):
            cmd.extend(["--ro-bind", sys_path, sys_path])

    wt_str = str(worktree_dir)
    cmd.extend(["--bind", wt_str, wt_str])

    rw_mounts: list[Path] = [worktree_dir]
    ro_mounts: list[Path] = []
    if common_git_dir is not None:
        cg_str = str(common_git_dir)
        bind_flag = "--bind" if git_dir_writable else "--ro-bind"
        cmd.extend([bind_flag, cg_str, cg_str])
        if git_dir_writable:
            rw_mounts.append(common_git_dir)
        else:
            ro_mounts.append(common_git_dir)

    for ro_path in ro_paths:
        ro_str = str(ro_path)
        cmd.extend(["--ro-bind", ro_str, ro_str])
        ro_mounts.append(ro_path)

    cmd.extend(["--chdir", wt_str, "--clearenv"])
    for key, value in sorted(scrubbed_env.items()):
        cmd.extend(["--setenv", key, value])
    cmd.extend(["--", *args])

    return WrappedCommand(
        args=cmd,
        env=scrubbed_env,
        cwd=worktree_dir,
        backend="bwrap",
        network_allowed=allow_network,
        ro_mounts=tuple(ro_mounts),
        rw_mounts=tuple(rw_mounts),
    )


def _wrap_container(
    backend: str,
    args: list[str],
    *,
    image: str,
    worktree_dir: Path,
    common_git_dir: Path | None,
    git_dir_writable: bool,
    ro_paths: tuple[Path, ...],
    allow_network: bool,
    scrubbed_env: dict[str, str],
) -> WrappedCommand:
    wt_str = str(worktree_dir)
    cmd: list[str] = [
        backend,
        "run",
        "--rm",
        "--init",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
    ]
    if not allow_network:
        cmd.extend(["--network", "none"])
    cmd.extend(["--workdir", wt_str, "-v", f"{wt_str}:{wt_str}:rw"])

    rw_mounts: list[Path] = [worktree_dir]
    ro_mounts: list[Path] = []
    if common_git_dir is not None:
        cg_str = str(common_git_dir)
        mode = "rw" if git_dir_writable else "ro"
        cmd.extend(["-v", f"{cg_str}:{cg_str}:{mode}"])
        if git_dir_writable:
            rw_mounts.append(common_git_dir)
        else:
            ro_mounts.append(common_git_dir)

    for ro_path in ro_paths:
        ro_str = str(ro_path)
        cmd.extend(["-v", f"{ro_str}:{ro_str}:ro"])
        ro_mounts.append(ro_path)

    for key, value in sorted(scrubbed_env.items()):
        cmd.extend(["-e", f"{key}={value}"])

    cmd.append(image)
    cmd.extend(args)

    # Return env=None for the host docker/podman CLI so it can reach its daemon socket;
    # the container itself receives only the explicit `-e` scrubbed environment above.
    return WrappedCommand(
        args=cmd,
        env=None,
        cwd=worktree_dir,
        backend=backend,
        network_allowed=allow_network,
        ro_mounts=tuple(ro_mounts),
        rw_mounts=tuple(rw_mounts),
    )


def wrap_command(
    args: list[str],
    *,
    workdir: Path,
    sandbox: SandboxConfig | None,
    purpose: Literal["agent", "workflow"] = "workflow",
    git_dir_writable: bool = False,
    extra_ro_paths: list[Path] | tuple[Path, ...] | None = None,
    base_env: dict[str, str] | None = None,
    platform: str | None = None,
    home_dir: Path | None = None,
) -> WrappedCommand:
    """Wrap `args` to execute inside the configured sandbox backend, failing closed."""
    if not args:
        raise ValueError("Cannot wrap an empty command")

    if sandbox is None or not sandbox.enabled:
        return WrappedCommand(
            args=list(args),
            env=base_env,
            cwd=workdir,
            backend="off",
            network_allowed=True,
        )

    backend = resolve_backend(sandbox, platform=platform)
    forbid_colon = backend in ("docker", "podman")

    worktree_resolved = _validate_mount_path(workdir, forbid_colon=forbid_colon)
    if is_sensitive_host_path(worktree_resolved, home_dir=home_dir):
        raise SandboxError(f"Refusing to mount sensitive host path as workdir: {worktree_resolved}")

    common_git_dir = resolve_worktree_git_common_dir(worktree_resolved, home_dir=home_dir)
    if common_git_dir is not None:
        common_git_dir = _validate_mount_path(common_git_dir, forbid_colon=forbid_colon)

    ro_paths: list[Path] = []
    seen_ro: set[Path] = set()
    for raw_path in extra_ro_paths or ():
        if not raw_path.exists():
            continue
        resolved = _validate_mount_path(raw_path, forbid_colon=forbid_colon)
        if is_sensitive_host_path(resolved, home_dir=home_dir):
            raise SandboxError(f"Refusing to mount sensitive host path: {resolved}")
        if resolved.is_relative_to(worktree_resolved):
            continue
        if common_git_dir is not None and resolved.is_relative_to(common_git_dir):
            continue
        if resolved not in seen_ro:
            seen_ro.add(resolved)
            ro_paths.append(resolved)

    allow_network = sandbox.allows_network(purpose)
    scrubbed_env = build_sandbox_env(
        sandbox,
        workdir=worktree_resolved,
        git_dir_writable=git_dir_writable,
        base_env=base_env,
    )
    ro_tuple = tuple(ro_paths)

    if backend == "seatbelt":
        return _wrap_seatbelt(
            args,
            worktree_dir=worktree_resolved,
            common_git_dir=common_git_dir,
            git_dir_writable=git_dir_writable,
            ro_paths=ro_tuple,
            allow_network=allow_network,
            scrubbed_env=scrubbed_env,
            home_dir=home_dir,
        )
    if backend == "bwrap":
        return _wrap_bwrap(
            args,
            worktree_dir=worktree_resolved,
            common_git_dir=common_git_dir,
            git_dir_writable=git_dir_writable,
            ro_paths=ro_tuple,
            allow_network=allow_network,
            scrubbed_env=scrubbed_env,
        )
    return _wrap_container(
        backend,
        args,
        image=sandbox.image,
        worktree_dir=worktree_resolved,
        common_git_dir=common_git_dir,
        git_dir_writable=git_dir_writable,
        ro_paths=ro_tuple,
        allow_network=allow_network,
        scrubbed_env=scrubbed_env,
    )
