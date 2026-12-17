"""Configuration constants and path resolution for atc."""

from __future__ import annotations

import os
from pathlib import Path


def find_project_root() -> Path:
    """Resolve the repository root containing schemas and assets."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "schemas" / "worker.schema.json").is_file():
            return parent
    return Path.cwd()


PROJECT_ROOT = find_project_root()
ASSETS_DIR = PROJECT_ROOT / "assets"
WORKER_SCHEMA_PATH = PROJECT_ROOT / "schemas" / "worker.schema.json"
REVIEW_SCHEMA_PATH = PROJECT_ROOT / "schemas" / "review.schema.json"

DEFAULT_DB_PATH = Path.home() / ".local" / "state" / "atc" / "atc.db"

DEFAULT_SETTINGS: dict[str, str] = {
    "runner_enabled": "false",
    "default_agent": "agy",
    "default_review_agent": "",
    "default_task_provider": "github",
    "quota_group": "Gemini Models",
    "min_5h_pct": "20",
    "min_weekly_pct": "15",
    "poll_interval_sec": "300",
    "worker_model": "",
    "review_model": "",
    "worker_effort": "",
    "review_effort": "",
    "agy_mode": "auto",
    "skip_permissions": "false",
    "worker_timeout": "30m",
    "review_timeout": "20m",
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
    return DEFAULT_DB_PATH
