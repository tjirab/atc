"""Configuration constants and cross-platform path resolution for atc."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PACKAGE_DIR / "assets"
SKILLS_DIR = PACKAGE_DIR / "skills"
WORKER_SCHEMA_PATH = PACKAGE_DIR / "schemas" / "worker.schema.json"
REVIEW_SCHEMA_PATH = PACKAGE_DIR / "schemas" / "review.schema.json"


def default_db_path() -> Path:
    """Return the OS-appropriate default SQLite database path."""
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "atc" / "atc.db"
    state_home = os.environ.get("XDG_STATE_HOME")
    base = Path(state_home).expanduser() if state_home else (Path.home() / ".local" / "state")
    return base / "atc" / "atc.db"


DEFAULT_DB_PATH = default_db_path()

DEFAULT_SETTINGS: dict[str, str] = {
    "runner_enabled": "false",
    "default_agent": "agy",
    "default_review_agent": "",
    "default_task_provider": "github",
    "worker_command": "",
    "review_command": "",
    "quota_group": "Gemini Models",
    "min_5h_pct": "20",
    "min_weekly_pct": "15",
    "poll_interval_sec": "300",
    "max_concurrent_tasks": "1",
    "worker_model": "",
    "review_model": "",
    "worker_effort": "",
    "review_effort": "",
    "agy_mode": "auto",
    "review_agy_mode": "auto",
    "fix_agy_mode": "auto",
    "fix_resume_max_age_sec": "300",
    "auto_worktree": "true",
    "auto_cleanup_worktrees": "true",
    "worktree_stale_days": "14",
    "skip_permissions": "false",
    "worker_timeout": "30m",
    "review_timeout": "20m",
    "ci_checks_enabled": "true",
    "ci_timeout_sec": "600",
    "ci_poll_interval_sec": "15",
    "default_artifact_mode": "auto",
    "sandbox_mode": "off",
    "sandbox_network": "agents-only",
    "sandbox_image": "python:3.12-slim",
    "sandbox_env_allowlist": "",
}

RUNNER_LABEL_SPECS: dict[str, tuple[str, str]] = {
    "queue_label": ("0E8A16", "Ready for unattended atc pickup"),
    "in_progress_label": ("FBCA04", "Currently being processed by atc"),
    "pr_open_label": ("1D76DB", "PR passed automated review and awaits human merge"),
    "needs_human_label": ("D93F0B", "Automated coordinator blocked or exhausted review rounds"),
}


def resolve_db_path(cli_db: str | Path | None = None) -> Path:
    """Return the configured SQLite database path."""
    if cli_db:
        return Path(cli_db).expanduser().resolve()
    env_db = os.environ.get("ATC_DB")
    if env_db:
        return Path(env_db).expanduser().resolve()
    return default_db_path()
