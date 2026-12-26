"""Version-controlled per-repository `.atc.toml` schema, validation, and precedence resolver."""

from __future__ import annotations

import json
import ntpath
import re
import shlex
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from atc.config import DEFAULT_REPO_VALUES, REPO_CONFIG_FILENAME

SUPPORTED_SCHEMA_VERSIONS: frozenset[int] = frozenset({1})
MAX_REPO_CONFIG_BYTES = 65_536
DEFAULT_CHECK_TIMEOUT_SEC = 300.0
VALID_AGY_MODES: frozenset[str] = frozenset({"auto", "accept-edits", "plan"})
_DURATION_RE = re.compile(r"^[1-9][0-9]*[smh]$")
_CONTROL_CHAR_CHARS = ("\x00", "\r", "\n")

_FORBIDDEN_SHELL_EXECUTABLES: frozenset[str] = frozenset(
    {
        "sh",
        "bash",
        "zsh",
        "dash",
        "fish",
        "ksh",
        "csh",
        "tcsh",
        "cmd",
        "cmd.exe",
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
    }
)

FORBIDDEN_KEYS: frozenset[str] = frozenset(
    {
        "skip_permissions",
        "db",
        "db_path",
        "atc_db",
        "database",
        "runner_enabled",
        "auto_worktree",
        "worker_command",
        "review_command",
        "host",
        "port",
        "poll_interval_sec",
        "min_5h_pct",
        "min_weekly_pct",
        "trust_repo_checks",
        "trusted_check_commands",
        "allow_check_commands",
        "allowed_check_commands",
        "api_key",
        "api_keys",
        "token",
        "tokens",
        "secret",
        "secrets",
        "password",
        "passwords",
        "credentials",
        "env",
        "environment",
    }
)

STRICTLY_LOCAL_SETTINGS: frozenset[str] = frozenset(
    {
        "runner_enabled",
        "skip_permissions",
        "auto_worktree",
        "worker_command",
        "review_command",
        "min_5h_pct",
        "min_weekly_pct",
        "poll_interval_sec",
        "allowed_check_commands",
    }
)

LOCAL_OVERRIDE_REPO_FIELDS: frozenset[str] = frozenset(
    {
        "task_providers",
        "agent_provider",
        "review_agent_provider",
        "worker_model",
        "review_model",
        "worker_effort",
        "review_effort",
        "quota_group",
        "queue_label",
        "in_progress_label",
        "pr_open_label",
        "needs_human_label",
        "max_rounds",
        "max_open_prs",
    }
)

LOCAL_OVERRIDE_SETTING_FIELDS: frozenset[str] = frozenset(
    {
        "ci_checks_enabled",
        "ci_timeout_sec",
        "ci_poll_interval_sec",
        "worker_timeout",
        "review_timeout",
        "agy_mode",
        "review_agy_mode",
        "fix_agy_mode",
        "fix_resume_max_age_sec",
    }
)

LOCAL_OVERRIDE_FIELDS: frozenset[str] = (
    LOCAL_OVERRIDE_REPO_FIELDS | LOCAL_OVERRIDE_SETTING_FIELDS | {"check_timeout_sec"}
)

_EMPTY_DEFAULT_STRING_REPO_FIELDS: frozenset[str] = frozenset(
    {
        "review_agent_provider",
        "worker_model",
        "review_model",
        "worker_effort",
        "review_effort",
        "quota_group",
    }
)

_ALLOWED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {"schema_version", "labels", "workflow", "agents", "review", "checks"}
)
_ALLOWED_LABEL_KEYS: frozenset[str] = frozenset(
    {"queue", "in_progress", "pr_open", "needs_human"}
)
_ALLOWED_WORKFLOW_KEYS: frozenset[str] = frozenset(
    {"max_rounds", "max_open_prs", "task_providers"}
)
_ALLOWED_AGENT_KEYS: frozenset[str] = frozenset(
    {
        "worker",
        "review",
        "worker_model",
        "review_model",
        "worker_effort",
        "review_effort",
        "quota_group",
    }
)
_ALLOWED_REVIEW_KEYS: frozenset[str] = frozenset(
    {
        "ci_checks_enabled",
        "ci_timeout_sec",
        "ci_poll_interval_sec",
        "worker_timeout",
        "review_timeout",
        "agy_mode",
        "review_agy_mode",
        "fix_agy_mode",
        "fix_resume_max_age_sec",
    }
)
_ALLOWED_CHECK_KEYS: frozenset[str] = frozenset({"commands", "timeout_sec"})


class RepoConfigError(ValueError):
    """Raised when a repository `.atc.toml` file fails parsing or validation."""

    def __init__(self, errors: list[str] | str) -> None:
        if isinstance(errors, str):
            self.errors = [errors]
        else:
            self.errors = list(errors)
        message = "; ".join(self.errors) if self.errors else "Invalid repository config"
        super().__init__(message)


@dataclass(frozen=True)
class RepoConfig:
    """Validated repository-level defaults loaded from `.atc.toml`."""

    schema_version: int = 1
    queue_label: str | None = None
    in_progress_label: str | None = None
    pr_open_label: str | None = None
    needs_human_label: str | None = None
    max_rounds: int | None = None
    max_open_prs: int | None = None
    task_providers: tuple[str, ...] | None = None
    agent_provider: str | None = None
    review_agent_provider: str | None = None
    worker_model: str | None = None
    review_model: str | None = None
    worker_effort: str | None = None
    review_effort: str | None = None
    quota_group: str | None = None
    ci_checks_enabled: bool | None = None
    ci_timeout_sec: int | None = None
    ci_poll_interval_sec: int | None = None
    worker_timeout: str | None = None
    review_timeout: str | None = None
    agy_mode: str | None = None
    review_agy_mode: str | None = None
    fix_agy_mode: str | None = None
    fix_resume_max_age_sec: int | None = None
    check_commands: tuple[tuple[str, ...], ...] | None = None
    check_timeout_sec: float | None = None


@dataclass(frozen=True)
class RepoConfigLoadResult:
    """Non-raising result of inspecting a repository's `.atc.toml`."""

    path: Path | None
    exists: bool
    config: RepoConfig | None
    error: str | None = None
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResolvedRepoRuntime:
    """Effective runtime configuration after applying local > `.atc.toml` > global precedence."""

    repo: dict[str, Any]
    settings: dict[str, str]
    check_commands: list[list[str]] | None
    check_timeout_sec: float
    untrusted_check_commands: list[list[str]]
    config_path: Path | None
    config_error: str | None
    sources: dict[str, str] = field(default_factory=dict)


def _has_control_chars(value: str) -> bool:
    return any(ch in value for ch in _CONTROL_CHAR_CHARS)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_section_keys(
    section_name: str,
    section: dict[str, Any],
    allowed: frozenset[str],
    errors: list[str],
) -> None:
    for key in section:
        lowered = key.lower()
        prefix = f"{section_name}.{key}" if section_name else key
        if lowered in FORBIDDEN_KEYS:
            errors.append(
                f"Forbidden key '{prefix}': host-specific and sensitive settings must stay local"
            )
        elif key not in allowed:
            errors.append(f"Unknown key '{prefix}'")


def _validate_non_empty_str(
    label: str, value: Any, errors: list[str]
) -> str | None:
    if not isinstance(value, str):
        errors.append(f"'{label}' must be a string")
        return None
    if _has_control_chars(value):
        errors.append(f"'{label}' must not contain control characters or newlines")
        return None
    stripped = value.strip()
    if not stripped:
        errors.append(f"'{label}' must not be empty")
        return None
    return stripped


def _validate_optional_str(
    label: str, value: Any, errors: list[str]
) -> str | None:
    if not isinstance(value, str):
        errors.append(f"'{label}' must be a string")
        return None
    if _has_control_chars(value):
        errors.append(f"'{label}' must not contain control characters or newlines")
        return None
    return value.strip()


def _validate_bounded_int(
    label: str, value: Any, *, minimum: int, errors: list[str]
) -> int | None:
    if not _is_int(value):
        errors.append(f"'{label}' must be an integer")
        return None
    if value < minimum:
        errors.append(f"'{label}' must be >= {minimum}")
        return None
    return value


def _validate_duration(label: str, value: Any, errors: list[str]) -> str | None:
    if not isinstance(value, str):
        errors.append(f"'{label}' must be a duration string (e.g. '20m', '30s', '1h')")
        return None
    stripped = value.strip()
    if not _DURATION_RE.match(stripped):
        errors.append(f"'{label}' must match <positive-int><s|m|h> (e.g. '20m', '30s', '1h')")
        return None
    return stripped


def _validate_agy_mode(label: str, value: Any, errors: list[str]) -> str | None:
    if not isinstance(value, str):
        errors.append(f"'{label}' must be a string")
        return None
    stripped = value.strip()
    if stripped not in VALID_AGY_MODES:
        allowed = ", ".join(sorted(VALID_AGY_MODES))
        errors.append(f"'{label}' must be one of: {allowed}")
        return None
    return stripped


def is_safe_relative_exec_path(executable: str, repo_root: Path | None = None) -> str | None:
    """Validate a path-like executable stays relative and bounded within `repo_root`.

    Returns an error string if unsafe, or `None` when safe.
    """
    if executable.startswith("/") or ntpath.isabs(executable) or re.match(
        r"^[A-Za-z]:", executable
    ):
        return f"must not use an absolute path ('{executable}')"
    parts = Path(executable.replace("\\", "/")).parts
    if ".." in parts:
        return f"must not contain '..' path traversal ('{executable}')"
    if repo_root is not None:
        root_resolved = repo_root.resolve()
        candidate = root_resolved / executable
        try:
            resolved = candidate.resolve()
        except OSError:
            return f"failed to resolve executable path '{executable}'"
        if not resolved.is_relative_to(root_resolved):
            return f"executable symlink escapes repository root ('{executable}')"
    return None


def _validate_check_command(
    index: int, raw_cmd: Any, *, repo_root: Path | None, errors: list[str]
) -> tuple[str, ...] | None:
    label = f"checks.commands[{index}]"
    if isinstance(raw_cmd, str):
        errors.append(f"'{label}' must be an argv list of strings, not a shell command string")
        return None
    if not isinstance(raw_cmd, list) or not raw_cmd:
        errors.append(f"'{label}' must be a non-empty list of strings")
        return None

    args: list[str] = []
    for arg_idx, arg in enumerate(raw_cmd):
        if not isinstance(arg, str):
            errors.append(f"'{label}[{arg_idx}]' must be a string")
            return None
        if _has_control_chars(arg):
            errors.append(f"'{label}[{arg_idx}]' must not contain control characters or newlines")
            return None
        if not arg:
            errors.append(f"'{label}[{arg_idx}]' must not be empty")
            return None
        args.append(arg)

    exe = args[0]
    exe_basename = ntpath.basename(exe.replace("\\", "/")).lower()
    if exe_basename in _FORBIDDEN_SHELL_EXECUTABLES:
        errors.append(f"'{label}' must not invoke shell interpreter '{exe}'")
        return None

    if "/" in exe or "\\" in exe:
        path_err = is_safe_relative_exec_path(exe, repo_root=repo_root)
        if path_err:
            errors.append(f"'{label}' {path_err}")
            return None

    return tuple(args)


def _get_table(
    data: dict[str, Any], name: str, errors: list[str]
) -> dict[str, Any] | None:
    if name not in data:
        return None
    raw = data[name]
    if not isinstance(raw, dict):
        errors.append(f"'[{name}]' must be a TOML table")
        return None
    return raw


def validate_repo_config(
    data: dict[str, Any],
    *,
    repo_root: Path | None = None,
) -> RepoConfig:
    """Validate parsed `.atc.toml` mapping and return a typed `RepoConfig`."""
    errors: list[str] = []
    _validate_section_keys("", data, _ALLOWED_TOP_LEVEL_KEYS, errors)

    schema_version = 1
    if "schema_version" in data:
        raw_version = data["schema_version"]
        if not _is_int(raw_version):
            errors.append("'schema_version' must be an integer")
        elif raw_version not in SUPPORTED_SCHEMA_VERSIONS:
            supported = ", ".join(str(v) for v in sorted(SUPPORTED_SCHEMA_VERSIONS))
            errors.append(f"Unsupported 'schema_version': {raw_version} (supported: {supported})")
        else:
            schema_version = raw_version

    queue_label: str | None = None
    in_progress_label: str | None = None
    pr_open_label: str | None = None
    needs_human_label: str | None = None
    labels = _get_table(data, "labels", errors)
    if labels is not None:
        _validate_section_keys("labels", labels, _ALLOWED_LABEL_KEYS, errors)
        if "queue" in labels:
            queue_label = _validate_non_empty_str("labels.queue", labels["queue"], errors)
        if "in_progress" in labels:
            in_progress_label = _validate_non_empty_str(
                "labels.in_progress", labels["in_progress"], errors
            )
        if "pr_open" in labels:
            pr_open_label = _validate_non_empty_str("labels.pr_open", labels["pr_open"], errors)
        if "needs_human" in labels:
            needs_human_label = _validate_non_empty_str(
                "labels.needs_human", labels["needs_human"], errors
            )

    max_rounds: int | None = None
    max_open_prs: int | None = None
    task_providers: tuple[str, ...] | None = None
    workflow = _get_table(data, "workflow", errors)
    if workflow is not None:
        _validate_section_keys("workflow", workflow, _ALLOWED_WORKFLOW_KEYS, errors)
        if "max_rounds" in workflow:
            max_rounds = _validate_bounded_int(
                "workflow.max_rounds", workflow["max_rounds"], minimum=1, errors=errors
            )
        if "max_open_prs" in workflow:
            max_open_prs = _validate_bounded_int(
                "workflow.max_open_prs", workflow["max_open_prs"], minimum=0, errors=errors
            )
        if "task_providers" in workflow:
            raw_tps = workflow["task_providers"]
            if not isinstance(raw_tps, list) or not raw_tps:
                errors.append("'workflow.task_providers' must be a non-empty list of strings")
            else:
                deduped: list[str] = []
                valid = True
                for idx, item in enumerate(raw_tps):
                    cleaned = _validate_non_empty_str(
                        f"workflow.task_providers[{idx}]", item, errors
                    )
                    if cleaned is None:
                        valid = False
                    elif cleaned not in deduped:
                        deduped.append(cleaned)
                if valid:
                    task_providers = tuple(deduped)

    agent_provider: str | None = None
    review_agent_provider: str | None = None
    worker_model: str | None = None
    review_model: str | None = None
    worker_effort: str | None = None
    review_effort: str | None = None
    quota_group: str | None = None
    agents = _get_table(data, "agents", errors)
    if agents is not None:
        _validate_section_keys("agents", agents, _ALLOWED_AGENT_KEYS, errors)
        if "worker" in agents:
            agent_provider = _validate_non_empty_str("agents.worker", agents["worker"], errors)
        if "review" in agents:
            review_agent_provider = _validate_optional_str(
                "agents.review", agents["review"], errors
            )
        if "worker_model" in agents:
            worker_model = _validate_optional_str(
                "agents.worker_model", agents["worker_model"], errors
            )
        if "review_model" in agents:
            review_model = _validate_optional_str(
                "agents.review_model", agents["review_model"], errors
            )
        if "worker_effort" in agents:
            worker_effort = _validate_optional_str(
                "agents.worker_effort", agents["worker_effort"], errors
            )
        if "review_effort" in agents:
            review_effort = _validate_optional_str(
                "agents.review_effort", agents["review_effort"], errors
            )
        if "quota_group" in agents:
            quota_group = _validate_optional_str(
                "agents.quota_group", agents["quota_group"], errors
            )

    ci_checks_enabled: bool | None = None
    ci_timeout_sec: int | None = None
    ci_poll_interval_sec: int | None = None
    worker_timeout: str | None = None
    review_timeout: str | None = None
    agy_mode: str | None = None
    review_agy_mode: str | None = None
    fix_agy_mode: str | None = None
    fix_resume_max_age_sec: int | None = None
    review = _get_table(data, "review", errors)
    if review is not None:
        _validate_section_keys("review", review, _ALLOWED_REVIEW_KEYS, errors)
        if "ci_checks_enabled" in review:
            raw_ci = review["ci_checks_enabled"]
            if not isinstance(raw_ci, bool):
                errors.append("'review.ci_checks_enabled' must be a boolean")
            else:
                ci_checks_enabled = raw_ci
        if "ci_timeout_sec" in review:
            ci_timeout_sec = _validate_bounded_int(
                "review.ci_timeout_sec", review["ci_timeout_sec"], minimum=10, errors=errors
            )
        if "ci_poll_interval_sec" in review:
            ci_poll_interval_sec = _validate_bounded_int(
                "review.ci_poll_interval_sec",
                review["ci_poll_interval_sec"],
                minimum=1,
                errors=errors,
            )
        if "worker_timeout" in review:
            worker_timeout = _validate_duration(
                "review.worker_timeout", review["worker_timeout"], errors
            )
        if "review_timeout" in review:
            review_timeout = _validate_duration(
                "review.review_timeout", review["review_timeout"], errors
            )
        if "agy_mode" in review:
            agy_mode = _validate_agy_mode("review.agy_mode", review["agy_mode"], errors)
        if "review_agy_mode" in review:
            review_agy_mode = _validate_agy_mode(
                "review.review_agy_mode", review["review_agy_mode"], errors
            )
        if "fix_agy_mode" in review:
            fix_agy_mode = _validate_agy_mode(
                "review.fix_agy_mode", review["fix_agy_mode"], errors
            )
        if "fix_resume_max_age_sec" in review:
            fix_resume_max_age_sec = _validate_bounded_int(
                "review.fix_resume_max_age_sec",
                review["fix_resume_max_age_sec"],
                minimum=0,
                errors=errors,
            )

    check_commands: tuple[tuple[str, ...], ...] | None = None
    check_timeout_sec: float | None = None
    checks = _get_table(data, "checks", errors)
    if checks is not None:
        _validate_section_keys("checks", checks, _ALLOWED_CHECK_KEYS, errors)
        if "commands" in checks:
            raw_cmds = checks["commands"]
            if not isinstance(raw_cmds, list) or not raw_cmds:
                errors.append("'checks.commands' must be a non-empty list of argv lists")
            else:
                parsed_cmds: list[tuple[str, ...]] = []
                valid_cmds = True
                for idx, entry in enumerate(raw_cmds):
                    validated = _validate_check_command(
                        idx, entry, repo_root=repo_root, errors=errors
                    )
                    if validated is None:
                        valid_cmds = False
                    else:
                        parsed_cmds.append(validated)
                if valid_cmds:
                    check_commands = tuple(parsed_cmds)
        if "timeout_sec" in checks:
            raw_timeout = checks["timeout_sec"]
            if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)):
                errors.append("'checks.timeout_sec' must be a number between 1 and 3600")
            elif raw_timeout < 1 or raw_timeout > 3600:
                errors.append("'checks.timeout_sec' must be between 1 and 3600")
            else:
                check_timeout_sec = float(raw_timeout)

    if errors:
        raise RepoConfigError(errors)

    return RepoConfig(
        schema_version=schema_version,
        queue_label=queue_label,
        in_progress_label=in_progress_label,
        pr_open_label=pr_open_label,
        needs_human_label=needs_human_label,
        max_rounds=max_rounds,
        max_open_prs=max_open_prs,
        task_providers=task_providers,
        agent_provider=agent_provider,
        review_agent_provider=review_agent_provider,
        worker_model=worker_model,
        review_model=review_model,
        worker_effort=worker_effort,
        review_effort=review_effort,
        quota_group=quota_group,
        ci_checks_enabled=ci_checks_enabled,
        ci_timeout_sec=ci_timeout_sec,
        ci_poll_interval_sec=ci_poll_interval_sec,
        worker_timeout=worker_timeout,
        review_timeout=review_timeout,
        agy_mode=agy_mode,
        review_agy_mode=review_agy_mode,
        fix_agy_mode=fix_agy_mode,
        fix_resume_max_age_sec=fix_resume_max_age_sec,
        check_commands=check_commands,
        check_timeout_sec=check_timeout_sec,
    )


def validate_local_overrides(overrides: dict[str, Any]) -> dict[str, Any]:
    """Validate keys of a per-repo `local_overrides` mapping."""
    if not isinstance(overrides, dict):
        raise RepoConfigError("local_overrides must be an object/dict")
    errors: list[str] = []
    cleaned: dict[str, Any] = {}
    for key, value in overrides.items():
        if not isinstance(key, str):
            errors.append(f"local_overrides key must be a string, got {type(key).__name__}")
            continue
        lowered = key.lower()
        if lowered in FORBIDDEN_KEYS:
            errors.append(
                f"Forbidden override key '{key}': host-specific and sensitive settings "
                "cannot be stored in repo local_overrides"
            )
            continue
        if key not in LOCAL_OVERRIDE_FIELDS:
            errors.append(f"Unknown local_overrides key '{key}'")
            continue
        cleaned[key] = value
    if errors:
        raise RepoConfigError(errors)
    return cleaned


def load_repo_config(repo_root: Path) -> RepoConfig | None:
    """Load and validate `<repo_root>/.atc.toml`, returning `None` if absent."""
    root_resolved = repo_root.resolve()
    config_path = root_resolved / REPO_CONFIG_FILENAME
    if not config_path.exists() and not config_path.is_symlink():
        return None

    try:
        resolved = config_path.resolve()
    except OSError as exc:
        raise RepoConfigError(f"Failed to resolve {REPO_CONFIG_FILENAME}: {exc}") from exc

    if not resolved.is_relative_to(root_resolved):
        raise RepoConfigError(
            f"{REPO_CONFIG_FILENAME} symlink escapes repository root ({resolved})"
        )
    if not resolved.exists():
        raise RepoConfigError(f"{REPO_CONFIG_FILENAME} is a broken symlink")
    if not resolved.is_file():
        raise RepoConfigError(f"{REPO_CONFIG_FILENAME} must be a regular file")

    size = resolved.stat().st_size
    if size > MAX_REPO_CONFIG_BYTES:
        raise RepoConfigError(
            f"{REPO_CONFIG_FILENAME} exceeds maximum allowed size "
            f"({size} > {MAX_REPO_CONFIG_BYTES} bytes)"
        )

    try:
        raw_text = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise RepoConfigError(f"Failed to read {REPO_CONFIG_FILENAME}: {exc}") from exc

    try:
        parsed = tomllib.loads(raw_text)
    except tomllib.TOMLDecodeError as exc:
        raise RepoConfigError(f"Invalid TOML syntax in {REPO_CONFIG_FILENAME}: {exc}") from exc

    return validate_repo_config(parsed, repo_root=root_resolved)


def inspect_repo_config(repo_root: Path) -> RepoConfigLoadResult:
    """Inspect `<repo_root>/.atc.toml` without raising on validation errors."""
    config_path = repo_root / REPO_CONFIG_FILENAME
    exists = config_path.exists() or config_path.is_symlink()
    if not exists:
        return RepoConfigLoadResult(path=None, exists=False, config=None)
    try:
        cfg = load_repo_config(repo_root)
    except RepoConfigError as exc:
        return RepoConfigLoadResult(
            path=config_path,
            exists=True,
            config=None,
            error=str(exc),
            errors=tuple(exc.errors),
        )
    return RepoConfigLoadResult(path=config_path, exists=True, config=cfg)


def parse_allowed_check_commands(raw: str) -> list[tuple[str, ...]]:
    """Parse local `allowed_check_commands` setting (JSON array or newline-separated)."""
    text = (raw or "").strip()
    if not text:
        return []

    if text.startswith(("[", "{")):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return []
        if not isinstance(data, list):
            return []
        result: list[tuple[str, ...]] = []
        for entry in data:
            if isinstance(entry, list) and entry and all(isinstance(x, str) and x for x in entry):
                result.append(tuple(entry))
            elif isinstance(entry, str) and entry.strip():
                try:
                    parts = shlex.split(entry)
                except ValueError:
                    continue
                if parts:
                    result.append(tuple(parts))
        return result

    commands: list[tuple[str, ...]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            parts = shlex.split(stripped)
        except ValueError:
            continue
        if parts:
            commands.append(tuple(parts))
    return commands


def are_check_commands_trusted(
    commands: tuple[tuple[str, ...], ...] | list[list[str]],
    *,
    trust_repo_checks: bool,
    allowed_check_commands: str,
) -> tuple[bool, list[list[str]]]:
    """Return `(trusted, untrusted_commands)` for `.atc.toml` check commands."""
    cmd_lists = [list(c) for c in commands]
    if trust_repo_checks:
        return True, []
    allowed = set(parse_allowed_check_commands(allowed_check_commands))
    untrusted = [cmd for cmd in cmd_lists if tuple(cmd) not in allowed]
    return len(untrusted) == 0, untrusted


def _is_non_default_repo_value(field_name: str, value: Any) -> bool:
    if field_name not in DEFAULT_REPO_VALUES:
        return False
    default = DEFAULT_REPO_VALUES[field_name]
    if field_name == "task_providers":
        return list(value or []) != list(default)  # type: ignore[arg-type]
    return value != default


def _stringify_setting_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def resolve_repo_runtime(
    repo: dict[str, Any],
    settings: dict[str, str],
    *,
    config_result: RepoConfigLoadResult | None = None,
) -> ResolvedRepoRuntime:
    """Resolve effective repo fields, settings, and checks with strict precedence.

    Precedence: local overrides > `.atc.toml` > global defaults.
    `STRICTLY_LOCAL_SETTINGS` are always kept verbatim from local `settings`.
    """
    repo_path_str = str(repo.get("path") or "").strip()
    if config_result is not None:
        loaded = config_result
    elif repo_path_str:
        loaded = inspect_repo_config(Path(repo_path_str))
    else:
        loaded = RepoConfigLoadResult(path=None, exists=False, config=None)

    cfg = loaded.config  # None when absent or invalid (no partial application)
    raw_overrides = repo.get("local_overrides")
    local_overrides: dict[str, Any] = (
        dict(raw_overrides) if isinstance(raw_overrides, dict) else {}
    )

    eff_repo = dict(repo)
    sources: dict[str, str] = {}

    # --- Repo-level fields ---
    for field_name in sorted(LOCAL_OVERRIDE_REPO_FIELDS):
        repo_val = repo.get(field_name)
        cfg_val = getattr(cfg, field_name) if cfg is not None else None
        if cfg_val is not None and field_name == "task_providers":
            cfg_val = list(cfg_val)

        if field_name in local_overrides and local_overrides[field_name] is not None:
            eff_repo[field_name] = local_overrides[field_name]
            sources[field_name] = "local"
        elif field_name in _EMPTY_DEFAULT_STRING_REPO_FIELDS:
            if str(repo_val or "").strip():
                eff_repo[field_name] = repo_val
                sources[field_name] = "local"
            elif cfg_val is not None:
                eff_repo[field_name] = cfg_val
                sources[field_name] = "repo_config"
            else:
                eff_repo[field_name] = ""
                sources[field_name] = "default"
        elif repo_val is not None and _is_non_default_repo_value(field_name, repo_val):
            eff_repo[field_name] = repo_val
            sources[field_name] = "local"
        elif cfg_val is not None:
            eff_repo[field_name] = cfg_val
            sources[field_name] = "repo_config"
        else:
            eff_repo[field_name] = (
                repo_val if repo_val is not None else DEFAULT_REPO_VALUES[field_name]
            )
            sources[field_name] = "default"

    # Keep primary task_provider synced with effective task_providers
    eff_providers = eff_repo.get("task_providers") or [
        str(eff_repo.get("task_provider") or "github")
    ]
    eff_repo["task_providers"] = list(eff_providers)
    eff_repo["task_provider"] = str(eff_providers[0])

    # --- Runtime settings (strictly local keys always win unconditionally) ---
    eff_settings = dict(settings)
    for key in STRICTLY_LOCAL_SETTINGS:
        sources[key] = "local"

    for key in sorted(LOCAL_OVERRIDE_SETTING_FIELDS):
        cfg_val = getattr(cfg, key) if cfg is not None else None
        if key in local_overrides and local_overrides[key] is not None:
            eff_settings[key] = _stringify_setting_value(local_overrides[key])
            sources[key] = "local"
        elif cfg_val is not None:
            eff_settings[key] = _stringify_setting_value(cfg_val)
            sources[key] = "repo_config"
        else:
            sources[key] = "default"

    # --- Check timeout & trust-gated check commands ---
    if "check_timeout_sec" in local_overrides and local_overrides["check_timeout_sec"] is not None:
        check_timeout_sec = float(local_overrides["check_timeout_sec"])
        sources["check_timeout_sec"] = "local"
    elif cfg is not None and cfg.check_timeout_sec is not None:
        check_timeout_sec = float(cfg.check_timeout_sec)
        sources["check_timeout_sec"] = "repo_config"
    else:
        check_timeout_sec = DEFAULT_CHECK_TIMEOUT_SEC
        sources["check_timeout_sec"] = "default"

    check_commands: list[list[str]] | None = None
    untrusted_check_commands: list[list[str]] = []
    if cfg is not None and cfg.check_commands is not None:
        trusted, untrusted = are_check_commands_trusted(
            cfg.check_commands,
            trust_repo_checks=bool(repo.get("trust_repo_checks", False)),
            allowed_check_commands=str(settings.get("allowed_check_commands") or ""),
        )
        if trusted:
            check_commands = [list(c) for c in cfg.check_commands]
            sources["check_commands"] = "repo_config"
        else:
            untrusted_check_commands = untrusted
            sources["check_commands"] = "untrusted"
    else:
        sources["check_commands"] = "default"

    return ResolvedRepoRuntime(
        repo=eff_repo,
        settings=eff_settings,
        check_commands=check_commands,
        check_timeout_sec=check_timeout_sec,
        untrusted_check_commands=untrusted_check_commands,
        config_path=loaded.path,
        config_error=loaded.error,
        sources=sources,
    )


def summarize_repo_runtime(runtime: ResolvedRepoRuntime) -> dict[str, Any]:
    """Return JSON-serializable summary of effective config and `.atc.toml` status."""
    eff_repo = runtime.repo
    eff_settings = runtime.settings
    effective: dict[str, Any] = {
        field_name: eff_repo.get(field_name)
        for field_name in sorted(LOCAL_OVERRIDE_REPO_FIELDS)
    }
    for key in sorted(LOCAL_OVERRIDE_SETTING_FIELDS):
        effective[key] = eff_settings.get(key)
    effective["check_timeout_sec"] = runtime.check_timeout_sec
    effective["check_commands"] = runtime.check_commands

    return {
        "effective": effective,
        "repo_config": {
            "present": runtime.config_path is not None,
            "path": str(runtime.config_path) if runtime.config_path is not None else "",
            "valid": runtime.config_path is not None and runtime.config_error is None,
            "error": runtime.config_error or "",
            "untrusted_check_commands": runtime.untrusted_check_commands,
            "sources": runtime.sources,
        },
    }
