"""SQLite persistence layer (WAL mode) for atc with legacy schema migration."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from atc.config import DEFAULT_REPO_VALUES, DEFAULT_SETTINGS
from atc.escalation import analyze_escalation
from atc.progress import build_task_progress
from atc.repo_config import (
    _EMPTY_DEFAULT_STRING_REPO_FIELDS,
    LOCAL_OVERRIDE_REPO_FIELDS,
)
from atc.turn_diagnostics import FAILED_STEP_STATES

RESUMABLE_STATUSES = ("implementing", "reviewing", "fixing", "waiting_quota")
ACTIVE_TASK_STATUSES = ("queued", "implementing", "reviewing", "fixing", "waiting_quota")
NON_DUPLICATE_TOOLS: frozenset[str] = frozenset(
    {
        "update_steps",
        "manage_task",
        "edit_file",
        "write_file",
        "replace_file_content",
        "multi_replace_file_content",
        "exit_plan_mode",
    }
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Database:
    """Thread-safe SQLite wrapper using short-lived connections in WAL mode."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a short-lived WAL-mode connection and commit/rollback cleanly."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create tables, indexes, migrate legacy columns, and seed default settings."""
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS repos (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    path TEXT NOT NULL UNIQUE,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    task_provider TEXT NOT NULL DEFAULT 'github',
                    task_providers_json TEXT NOT NULL DEFAULT '',
                    agent_provider TEXT NOT NULL DEFAULT 'agy',
                    review_agent_provider TEXT NOT NULL DEFAULT '',
                    worker_model TEXT NOT NULL DEFAULT '',
                    review_model TEXT NOT NULL DEFAULT '',
                    worker_effort TEXT NOT NULL DEFAULT '',
                    review_effort TEXT NOT NULL DEFAULT '',
                    quota_group TEXT NOT NULL DEFAULT '',
                    queue_label TEXT NOT NULL DEFAULT 'auto-ready',
                    in_progress_label TEXT NOT NULL DEFAULT 'auto-in-progress',
                    pr_open_label TEXT NOT NULL DEFAULT 'auto-pr-open',
                    needs_human_label TEXT NOT NULL DEFAULT 'auto-needs-human',
                    max_rounds INTEGER NOT NULL DEFAULT 3,
                    max_open_prs INTEGER NOT NULL DEFAULT 5,
                    trust_repo_checks INTEGER NOT NULL DEFAULT 0,
                    local_overrides_json TEXT NOT NULL DEFAULT '{}',
                    last_polled_at TEXT,
                    open_prs_count INTEGER NOT NULL DEFAULT 0,
                    queued_issues_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repo_id INTEGER NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
                    source_provider TEXT NOT NULL DEFAULT 'github',
                    issue_number INTEGER NOT NULL,
                    issue_title TEXT NOT NULL DEFAULT '',
                    issue_url TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    stage TEXT NOT NULL DEFAULT '',
                    round INTEGER NOT NULL DEFAULT 1,
                    max_rounds INTEGER NOT NULL DEFAULT 3,
                    worker_conv_id TEXT NOT NULL DEFAULT '',
                    pr_number INTEGER NOT NULL DEFAULT 0,
                    pr_url TEXT NOT NULL DEFAULT '',
                    branch TEXT NOT NULL DEFAULT '',
                    worktree_dir TEXT NOT NULL DEFAULT '',
                    last_verdict TEXT NOT NULL DEFAULT '',
                    last_summary TEXT NOT NULL DEFAULT '',
                    blocking_issues_json TEXT NOT NULL DEFAULT '[]',
                    last_review_summary TEXT NOT NULL DEFAULT '',
                    last_review_blocking_json TEXT NOT NULL DEFAULT '[]',
                    last_reviewed_sha TEXT NOT NULL DEFAULT '',
                    error_message TEXT NOT NULL DEFAULT '',
                    human_guidance TEXT NOT NULL DEFAULT '',
                    started_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    finished_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_tasks_repo_status ON tasks(repo_id, status);
                CREATE INDEX IF NOT EXISTS idx_tasks_updated ON tasks(updated_at DESC);

                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    kind TEXT NOT NULL,
                    round INTEGER NOT NULL DEFAULT 1,
                    agent_provider TEXT NOT NULL DEFAULT 'agy',
                    conversation_id TEXT NOT NULL DEFAULT '',
                    model TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    verdict TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    thinking_tokens INTEGER NOT NULL DEFAULT 0,
                    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    num_turns INTEGER NOT NULL DEFAULT 0,
                    duration_seconds REAL NOT NULL DEFAULT 0.0,
                    error_message TEXT NOT NULL DEFAULT '',
                    started_at TEXT NOT NULL,
                    finished_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_turns_task_id ON turns(task_id);

                CREATE TABLE IF NOT EXISTS turn_steps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    turn_id INTEGER NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
                    task_id INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    step_index INTEGER NOT NULL,
                    step_type TEXT NOT NULL,
                    tool_name TEXT NOT NULL DEFAULT '',
                    label TEXT NOT NULL DEFAULT '',
                    state TEXT NOT NULL DEFAULT 'DONE',
                    duration_seconds REAL NOT NULL DEFAULT 0.0,
                    start_offset_seconds REAL,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    thinking_tokens INTEGER NOT NULL DEFAULT 0,
                    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    recorded_at TEXT NOT NULL,
                    UNIQUE(turn_id, step_index)
                );

                CREATE INDEX IF NOT EXISTS idx_turn_steps_turn_id ON turn_steps(turn_id);
                CREATE INDEX IF NOT EXISTS idx_turn_steps_task_id ON turn_steps(task_id);
                CREATE INDEX IF NOT EXISTS idx_turn_steps_recorded ON turn_steps(recorded_at);

                CREATE TABLE IF NOT EXISTS task_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    turn_id INTEGER REFERENCES turns(id) ON DELETE SET NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'chat',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_task_messages_task_id ON task_messages(task_id, id);
                """
            )
            self._ensure_columns(conn)
            for key, value in DEFAULT_SETTINGS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                    (key, value),
                )

    def _ensure_columns(self, conn: sqlite3.Connection) -> None:
        """Idempotently add columns when upgrading an older atc SQLite database."""
        migrations: dict[str, list[tuple[str, str]]] = {
            "repos": [
                ("task_provider", "TEXT NOT NULL DEFAULT 'github'"),
                ("task_providers_json", "TEXT NOT NULL DEFAULT ''"),
                ("agent_provider", "TEXT NOT NULL DEFAULT 'agy'"),
                ("review_agent_provider", "TEXT NOT NULL DEFAULT ''"),
                ("worker_model", "TEXT NOT NULL DEFAULT ''"),
                ("review_model", "TEXT NOT NULL DEFAULT ''"),
                ("worker_effort", "TEXT NOT NULL DEFAULT ''"),
                ("review_effort", "TEXT NOT NULL DEFAULT ''"),
                ("quota_group", "TEXT NOT NULL DEFAULT ''"),
                ("trust_repo_checks", "INTEGER NOT NULL DEFAULT 0"),
                ("local_overrides_json", "TEXT NOT NULL DEFAULT '{}'"),
            ],
            "tasks": [
                ("source_provider", "TEXT NOT NULL DEFAULT 'github'"),
                ("human_guidance", "TEXT NOT NULL DEFAULT ''"),
                ("stage", "TEXT NOT NULL DEFAULT ''"),
                ("last_review_summary", "TEXT NOT NULL DEFAULT ''"),
                ("last_review_blocking_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("last_reviewed_sha", "TEXT NOT NULL DEFAULT ''"),
            ],
            "turns": [
                ("agent_provider", "TEXT NOT NULL DEFAULT 'agy'"),
            ],
            "turn_steps": [
                ("start_offset_seconds", "REAL"),
            ],
        }
        for table, cols in migrations.items():
            existing = {
                row["name"]
                for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for col_name, col_def in cols:
                if col_name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")

    # --- Settings ---

    def get_settings(self) -> dict[str, str]:
        """Return all settings merged with defaults."""
        result = dict(DEFAULT_SETTINGS)
        with self.connect() as conn:
            for row in conn.execute("SELECT key, value FROM settings"):
                result[row["key"]] = row["value"]
        return result

    def set_setting(self, key: str, value: str) -> None:
        """Upsert a single setting."""
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, str(value)),
            )

    def update_settings(self, updates: dict[str, Any]) -> dict[str, str]:
        """Upsert multiple known settings and return the updated dict."""
        with self.connect() as conn:
            for key, value in updates.items():
                if key in DEFAULT_SETTINGS:
                    conn.execute(
                        """
                        INSERT INTO settings (key, value) VALUES (?, ?)
                        ON CONFLICT(key) DO UPDATE SET value = excluded.value
                        """,
                        (key, str(value)),
                    )
        return self.get_settings()

    # --- Repos ---

    def _decode_repo_row(self, row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        raw_json = item.get("task_providers_json") or ""
        providers: list[str] = []
        if raw_json:
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, list):
                    providers = [str(p) for p in parsed if p]
            except json.JSONDecodeError:
                providers = []
        if not providers:
            providers = [str(item.get("task_provider") or "github")]
        item["task_providers"] = providers
        item["trust_repo_checks"] = bool(item.get("trust_repo_checks", 0))
        raw_overrides = item.get("local_overrides_json") or ""
        overrides: dict[str, Any] = {}
        if raw_overrides:
            try:
                parsed_ov = json.loads(raw_overrides)
                if isinstance(parsed_ov, dict):
                    overrides = parsed_ov
            except json.JSONDecodeError:
                overrides = {}
        item["local_overrides"] = overrides
        return item

    def _normalize_task_providers(
        self, task_providers: list[str] | None, fallback: str = "github"
    ) -> list[str]:
        if not task_providers:
            return [fallback]
        seen: list[str] = []
        for p in task_providers:
            name = str(p).strip()
            if name and name not in seen:
                seen.append(name)
        return seen or [fallback]

    def list_repos(self) -> list[dict[str, Any]]:
        """Return all configured repositories ordered by id."""
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM repos ORDER BY id ASC").fetchall()
        return [self._decode_repo_row(row) for row in rows]

    def get_repo(self, repo_id: int) -> dict[str, Any] | None:
        """Fetch a repository by id."""
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM repos WHERE id = ?", (repo_id,)).fetchone()
        return self._decode_repo_row(row) if row else None

    def add_repo(
        self,
        name: str,
        path: str,
        *,
        enabled: bool = True,
        task_provider: str = "github",
        task_providers: list[str] | None = None,
        agent_provider: str = "agy",
        review_agent_provider: str = "",
        worker_model: str = "",
        review_model: str = "",
        worker_effort: str = "",
        review_effort: str = "",
        quota_group: str = "",
        queue_label: str = "auto-ready",
        in_progress_label: str = "auto-in-progress",
        pr_open_label: str = "auto-pr-open",
        needs_human_label: str = "auto-needs-human",
        max_rounds: int = 3,
        max_open_prs: int = 5,
        trust_repo_checks: bool = False,
        local_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Insert a repository and return its row."""
        now = utc_now_iso()
        providers = self._normalize_task_providers(task_providers, fallback=task_provider)
        primary_provider = providers[0]
        providers_json = json.dumps(providers)
        overrides_json = json.dumps(local_overrides or {})
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO repos (
                    name, path, enabled, task_provider, task_providers_json,
                    agent_provider, review_agent_provider,
                    worker_model, review_model, worker_effort, review_effort, quota_group,
                    queue_label, in_progress_label, pr_open_label, needs_human_label,
                    max_rounds, max_open_prs, trust_repo_checks, local_overrides_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name,
                    path,
                    1 if enabled else 0,
                    primary_provider,
                    providers_json,
                    agent_provider,
                    review_agent_provider,
                    worker_model,
                    review_model,
                    worker_effort,
                    review_effort,
                    quota_group,
                    queue_label,
                    in_progress_label,
                    pr_open_label,
                    needs_human_label,
                    max_rounds,
                    max_open_prs,
                    1 if trust_repo_checks else 0,
                    overrides_json,
                    now,
                ),
            )
            repo_id = int(cur.lastrowid)
        repo = self.get_repo(repo_id)
        assert repo is not None
        return repo

    def update_repo(self, repo_id: int, **fields: Any) -> dict[str, Any] | None:
        """Update allowed fields on a repository."""
        allowed = {
            "name",
            "enabled",
            "task_provider",
            "task_providers_json",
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
            "trust_repo_checks",
            "local_overrides_json",
        }
        explicit_overrides = fields.pop("local_overrides", None)
        explicit_providers: list[str] | None = None
        if "task_providers" in fields and fields["task_providers"] is not None:
            providers = self._normalize_task_providers(fields.pop("task_providers"))
            explicit_providers = providers
            fields["task_provider"] = providers[0]
            fields["task_providers_json"] = json.dumps(providers)
        elif "task_provider" in fields and fields["task_provider"] is not None:
            providers = [str(fields["task_provider"])]
            explicit_providers = providers
            fields["task_providers_json"] = json.dumps(providers)

        touched_override_field = explicit_overrides is not None or explicit_providers is not None
        if not touched_override_field:
            touched_override_field = any(
                k in LOCAL_OVERRIDE_REPO_FIELDS and v is not None for k, v in fields.items()
            )
        if touched_override_field:
            existing = self.get_repo(repo_id)
            if existing is not None:
                stored_ov: dict[str, Any] = dict(existing.get("local_overrides") or {})
                if isinstance(explicit_overrides, dict):
                    for ov_key, ov_val in explicit_overrides.items():
                        if ov_val is None:
                            stored_ov.pop(ov_key, None)
                            if (
                                ov_key in LOCAL_OVERRIDE_REPO_FIELDS
                                and ov_key in DEFAULT_REPO_VALUES
                                and fields.get(ov_key) is None
                            ):
                                if ov_key == "task_providers" and explicit_providers is None:
                                    default_tps = list(DEFAULT_REPO_VALUES["task_providers"])  # type: ignore[arg-type]
                                    fields["task_provider"] = default_tps[0]
                                    fields["task_providers_json"] = json.dumps(default_tps)
                                elif ov_key != "task_providers":
                                    fields[ov_key] = DEFAULT_REPO_VALUES[ov_key]
                        else:
                            stored_ov[ov_key] = ov_val
                if explicit_providers is not None:
                    stored_ov["task_providers"] = explicit_providers
                for key in LOCAL_OVERRIDE_REPO_FIELDS:
                    if key == "task_providers":
                        continue
                    val = fields.get(key)
                    if val is None:
                        continue
                    if (
                        isinstance(explicit_overrides, dict)
                        and key in explicit_overrides
                        and explicit_overrides[key] is None
                    ):
                        continue
                    if key in _EMPTY_DEFAULT_STRING_REPO_FIELDS and not str(val).strip():
                        stored_ov.pop(key, None)
                    else:
                        stored_ov[key] = val
                fields["local_overrides_json"] = json.dumps(stored_ov)

        updates: list[str] = []
        params: list[Any] = []
        for key, value in fields.items():
            if key not in allowed or value is None:
                continue
            if key in ("enabled", "trust_repo_checks"):
                value = 1 if value else 0
            updates.append(f"{key} = ?")
            params.append(value)

        if updates:
            params.append(repo_id)
            with self.connect() as conn:
                conn.execute(f"UPDATE repos SET {', '.join(updates)} WHERE id = ?", params)
        return self.get_repo(repo_id)

    def delete_repo(self, repo_id: int) -> bool:
        """Delete a repository and its cascaded tasks/turns."""
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM repos WHERE id = ?", (repo_id,))
        return cur.rowcount > 0

    def update_repo_poll_stats(
        self, repo_id: int, open_prs_count: int, queued_issues_count: int
    ) -> None:
        """Persist latest provider poll counts for a repository."""
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE repos
                SET last_polled_at = ?, open_prs_count = ?, queued_issues_count = ?
                WHERE id = ?
                """,
                (utc_now_iso(), open_prs_count, queued_issues_count, repo_id),
            )

    # --- Tasks ---

    def create_task(
        self,
        repo_id: int,
        issue_number: int,
        *,
        source_provider: str = "github",
        issue_title: str = "",
        issue_url: str = "",
        status: str = "queued",
        phase: str = "implement",
        stage: str = "",
        round_num: int = 1,
        max_rounds: int = 3,
    ) -> dict[str, Any]:
        """Insert a task row and return the enriched task dict."""
        now = utc_now_iso()
        resolved_stage = stage or (
            "review"
            if phase == "review"
            else (
                "done"
                if status in ("approved", "done")
                else ("implement" if phase == "fix" else "triage")
            )
        )
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO tasks (
                    repo_id, source_provider, issue_number, issue_title, issue_url,
                    status, phase, stage, round, max_rounds, started_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    repo_id,
                    source_provider,
                    issue_number,
                    issue_title,
                    issue_url,
                    status,
                    phase,
                    resolved_stage,
                    round_num,
                    max_rounds,
                    now,
                    now,
                ),
            )
            task_id = int(cur.lastrowid)
        task = self.get_task(task_id)
        assert task is not None
        return task

    def get_task(self, task_id: int) -> dict[str, Any] | None:
        """Fetch a single task joined with repo metadata and summed turn tokens."""
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT
                    t.*,
                    r.name AS repo_name,
                    r.path AS repo_path,
                    r.task_provider AS task_provider,
                    r.agent_provider AS agent_provider,
                    r.review_agent_provider AS review_agent_provider,
                    COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(tu.output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                    COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
                    COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
                FROM tasks t
                JOIN repos r ON r.id = t.repo_id
                LEFT JOIN turns tu ON tu.task_id = t.id
                WHERE t.id = ?
                GROUP BY t.id
                """,
                (task_id,),
            ).fetchone()
        if not row:
            return None
        return self._decode_task_row(row)

    def _decode_task_row(self, row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        try:
            item["blocking_issues"] = json.loads(item.get("blocking_issues_json") or "[]")
        except json.JSONDecodeError:
            item["blocking_issues"] = []
        try:
            item["last_review_blocking"] = json.loads(
                item.get("last_review_blocking_json") or "[]"
            )
        except json.JSONDecodeError:
            item["last_review_blocking"] = []
        if item.get("status") in ("needs_human", "failed", "cancelled"):
            esc = analyze_escalation(item)
            item["escalation_title"] = esc["title"] if esc else ""
        else:
            item["escalation_title"] = ""
        item["progress"] = build_task_progress(item)
        return item

    def update_task(self, task_id: int, **fields: Any) -> dict[str, Any] | None:
        """Update allowed fields on a task."""
        allowed = {
            "issue_title",
            "issue_url",
            "status",
            "phase",
            "stage",
            "round",
            "max_rounds",
            "worker_conv_id",
            "pr_number",
            "pr_url",
            "branch",
            "worktree_dir",
            "last_verdict",
            "last_summary",
            "blocking_issues_json",
            "last_review_summary",
            "last_review_blocking_json",
            "last_reviewed_sha",
            "error_message",
            "human_guidance",
            "finished_at",
        }
        updates: list[str] = ["updated_at = ?"]
        params: list[Any] = [utc_now_iso()]

        if "blocking_issues" in fields:
            fields["blocking_issues_json"] = json.dumps(fields.pop("blocking_issues"))
        if "last_review_blocking" in fields:
            fields["last_review_blocking_json"] = json.dumps(fields.pop("last_review_blocking"))

        for key, value in fields.items():
            if key not in allowed:
                continue
            updates.append(f"{key} = ?")
            params.append(value)

        params.append(task_id)
        with self.connect() as conn:
            conn.execute(f"UPDATE tasks SET {', '.join(updates)} WHERE id = ?", params)
        return self.get_task(task_id)

    def list_tasks(
        self,
        *,
        repo_id: int | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List tasks ordered newest-first with summed token metrics."""
        clauses: list[str] = []
        params: list[Any] = []
        if repo_id is not None:
            clauses.append("t.repo_id = ?")
            params.append(repo_id)
        if status:
            clauses.append("t.status = ?")
            params.append(status)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)

        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    t.*,
                    r.name AS repo_name,
                    r.path AS repo_path,
                    r.task_provider AS task_provider,
                    r.agent_provider AS agent_provider,
                    r.review_agent_provider AS review_agent_provider,
                    COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(tu.output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                    COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
                    COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
                FROM tasks t
                JOIN repos r ON r.id = t.repo_id
                LEFT JOIN turns tu ON tu.task_id = t.id
                {where}
                GROUP BY t.id
                ORDER BY t.id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [self._decode_task_row(row) for row in rows]

    def find_resumable_task(self) -> dict[str, Any] | None:
        """Return the oldest unfinished in-flight task belonging to an enabled repo."""
        placeholders = ",".join("?" for _ in RESUMABLE_STATUSES)
        with self.connect() as conn:
            row = conn.execute(
                f"""
                SELECT t.id
                FROM tasks t
                JOIN repos r ON r.id = t.repo_id
                WHERE r.enabled = 1 AND t.status IN ({placeholders})
                ORDER BY t.id ASC
                LIMIT 1
                """,
                RESUMABLE_STATUSES,
            ).fetchone()
        return self.get_task(int(row["id"])) if row else None

    def find_queued_task(self) -> dict[str, Any] | None:
        """Return the oldest manually queued task belonging to an enabled repo."""
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT t.id
                FROM tasks t
                JOIN repos r ON r.id = t.repo_id
                WHERE r.enabled = 1 AND t.status = 'queued'
                ORDER BY t.id ASC
                LIMIT 1
                """
            ).fetchone()
        return self.get_task(int(row["id"])) if row else None

    def has_active_task_for_issue(self, repo_id: int, issue_number: int) -> bool:
        """Return True if an active or queued task already exists for this issue."""
        placeholders = ",".join("?" for _ in ACTIVE_TASK_STATUSES)
        with self.connect() as conn:
            row = conn.execute(
                f"""
                SELECT 1
                FROM tasks
                WHERE repo_id = ? AND issue_number = ? AND status IN ({placeholders})
                LIMIT 1
                """,
                (repo_id, issue_number, *ACTIVE_TASK_STATUSES),
            ).fetchone()
        return row is not None

    # --- Turns ---

    def create_turn(
        self,
        task_id: int,
        *,
        kind: str,
        round_num: int,
        agent_provider: str = "agy",
        model: str = "",
        conversation_id: str = "",
    ) -> int:
        """Insert a running turn record and return its id."""
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO turns (
                    task_id, kind, round, agent_provider, conversation_id, model, status, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'running', ?)
                """,
                (task_id, kind, round_num, agent_provider, conversation_id, model, utc_now_iso()),
            )
            return int(cur.lastrowid)

    def finish_turn(
        self,
        turn_id: int,
        *,
        status: str,
        conversation_id: str = "",
        verdict: str = "",
        summary: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
        thinking_tokens: int = 0,
        cache_read_tokens: int = 0,
        total_tokens: int = 0,
        num_turns: int = 0,
        duration_seconds: float = 0.0,
        error_message: str = "",
    ) -> None:
        """Finalize a turn with status, verdict, and token metrics."""
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE turns
                SET status = ?,
                    conversation_id = CASE WHEN ? != '' THEN ? ELSE conversation_id END,
                    verdict = ?,
                    summary = ?,
                    input_tokens = ?,
                    output_tokens = ?,
                    thinking_tokens = ?,
                    cache_read_tokens = ?,
                    total_tokens = ?,
                    num_turns = ?,
                    duration_seconds = ?,
                    error_message = ?,
                    finished_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    conversation_id,
                    conversation_id,
                    verdict,
                    summary,
                    input_tokens,
                    output_tokens,
                    thinking_tokens,
                    cache_read_tokens,
                    total_tokens,
                    num_turns,
                    duration_seconds,
                    error_message,
                    utc_now_iso(),
                    turn_id,
                ),
            )

    def list_turns(self, task_id: int) -> list[dict[str, Any]]:
        """List all turns for a task in chronological order."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM turns WHERE task_id = ? ORDER BY id ASC", (task_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    # --- Task Messages (Follow-up Conversation) ---

    def add_task_message(
        self,
        task_id: int,
        *,
        role: str,
        content: str,
        turn_id: int | None = None,
        mode: str = "chat",
    ) -> dict[str, Any]:
        """Insert a task follow-up conversation message and return the stored row."""
        created_at = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO task_messages (task_id, turn_id, role, content, mode, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (task_id, turn_id, role, content, mode, created_at),
            )
            msg_id = int(cur.lastrowid)
            row = conn.execute("SELECT * FROM task_messages WHERE id = ?", (msg_id,)).fetchone()
        assert row is not None
        return dict(row)

    def list_task_messages(self, task_id: int) -> list[dict[str, Any]]:
        """List all conversation messages for a task in chronological order."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM task_messages WHERE task_id = ? ORDER BY id ASC",
                (task_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    # --- Turn Steps & Audit Analytics ---

    def record_turn_step(
        self,
        turn_id: int,
        task_id: int,
        *,
        step_index: int,
        step_type: str,
        tool_name: str = "",
        label: str = "",
        state: str = "DONE",
        duration_seconds: float = 0.0,
        start_offset_seconds: float | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        thinking_tokens: int = 0,
        cache_read_tokens: int = 0,
        total_tokens: int = 0,
    ) -> None:
        """Idempotently record or update a single execution step within a turn."""
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO turn_steps (
                    turn_id, task_id, step_index, step_type, tool_name, label, state,
                    duration_seconds, start_offset_seconds, input_tokens, output_tokens,
                    thinking_tokens, cache_read_tokens, total_tokens, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(turn_id, step_index) DO UPDATE SET
                    step_type = excluded.step_type,
                    tool_name = excluded.tool_name,
                    label = excluded.label,
                    state = excluded.state,
                    duration_seconds = excluded.duration_seconds,
                    start_offset_seconds = COALESCE(
                        excluded.start_offset_seconds, turn_steps.start_offset_seconds
                    ),
                    input_tokens = excluded.input_tokens,
                    output_tokens = excluded.output_tokens,
                    thinking_tokens = excluded.thinking_tokens,
                    cache_read_tokens = excluded.cache_read_tokens,
                    total_tokens = excluded.total_tokens,
                    recorded_at = excluded.recorded_at
                """,
                (
                    turn_id,
                    task_id,
                    step_index,
                    step_type,
                    tool_name,
                    label,
                    state,
                    duration_seconds,
                    start_offset_seconds,
                    input_tokens,
                    output_tokens,
                    thinking_tokens,
                    cache_read_tokens,
                    total_tokens,
                    utc_now_iso(),
                ),
            )

    def list_turn_steps(self, task_id: int) -> list[dict[str, Any]]:
        """List all recorded steps for a task ordered by turn and step_index."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM turn_steps
                WHERE task_id = ?
                ORDER BY turn_id ASC, step_index ASC
                """,
                (task_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _model_sql_expr(alias: str = "tu") -> str:
        return f"COALESCE(NULLIF({alias}.model, ''), {alias}.agent_provider || ' (default)')"

    @staticmethod
    def _pct(part: float, total: float) -> float:
        return round((part / total) * 100.0, 1) if total > 0 else 0.0

    @staticmethod
    def _parse_iso_ts(ts: str | None) -> datetime | None:
        if not ts:
            return None
        raw = str(ts).strip()
        if not raw:
            return None
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            return None
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @staticmethod
    def _classify_step_category(step_type: str, tool_name: str, state: str) -> str:
        if state.upper() in FAILED_STEP_STATES:
            return "error"
        if step_type == "agent_response":
            return "llm"
        tl = tool_name.lower()
        if tl in ("run_command", "bash", "shell", "execute"):
            return "command"
        read_keys = ("read", "view", "grep", "find", "list", "search", "glob", "outline")
        if any(k in tl for k in read_keys):
            return "read"
        if any(k in tl for k in ("edit", "write", "replace", "patch", "create")):
            return "edit"
        return "other"

    @classmethod
    def _build_io_breakdown(
        cls,
        inp: int,
        cache_read: int,
        out: int,
        thinking: int,
        total_tokens: int,
    ) -> dict[str, Any]:
        context_total = inp + cache_read
        io_volume = inp + cache_read + out + thinking
        out_total = out + thinking
        return {
            "input_tokens": inp,
            "cache_read_tokens": cache_read,
            "output_tokens": out,
            "thinking_tokens": thinking,
            "total_tokens": total_tokens,
            "total_context_tokens": context_total,
            "cache_hit_pct": cls._pct(float(cache_read), float(context_total)),
            "uncached_input_pct": cls._pct(float(inp), float(context_total)),
            "thinking_share_of_output_pct": cls._pct(float(thinking), float(out_total)),
            "pct_input": cls._pct(float(inp), float(io_volume)),
            "pct_cache_read": cls._pct(float(cache_read), float(io_volume)),
            "pct_output": cls._pct(float(out), float(io_volume)),
            "pct_thinking": cls._pct(float(thinking), float(io_volume)),
        }

    def _build_turn_step_waterfall(
        self, turn: dict[str, Any], steps: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Compute per-step waterfall offsets, categories, and bottleneck flags for a turn."""
        turn_dur = float(turn.get("duration_seconds") or 0.0)
        if not steps:
            return [], {
                "waterfall_span_seconds": round(turn_dur, 2),
                "waterfall_timing_mode": "estimated",
                "sum_step_duration_seconds": 0.0,
                "parallelism_ratio": 1.0,
            }

        has_exact = any(
            float(st.get("duration_seconds") or 0.0) > 0
            and st.get("start_offset_seconds") is not None
            for st in steps
        )
        turn_start_dt = self._parse_iso_ts(turn.get("started_at"))
        rec_deltas: list[float | None] = []
        for st in steps:
            rec_dt = self._parse_iso_ts(st.get("recorded_at"))
            if turn_start_dt and rec_dt:
                rec_deltas.append(max(0.0, (rec_dt - turn_start_dt).total_seconds()))
            else:
                rec_deltas.append(None)

        pos_deltas = [d for d in rec_deltas if d is not None and d > 0]
        if has_exact:
            timing_mode = "exact"
        elif turn_dur > 0 and pos_deltas and max(pos_deltas) >= 1.5:
            timing_mode = "reconstructed"
        else:
            timing_mode = "estimated"

        offsets: list[tuple[float, float]] = []
        cursor = 0.0
        for idx, st in enumerate(steps):
            dur = max(0.0, float(st.get("duration_seconds") or 0.0))
            if timing_mode == "exact" and st.get("start_offset_seconds") is not None:
                start_off = max(0.0, float(st["start_offset_seconds"]))
                end_off = start_off + dur
            elif timing_mode == "reconstructed" and rec_deltas[idx] is not None:
                end_off = max(dur, float(rec_deltas[idx]))
                start_off = max(0.0, end_off - dur)
            else:
                start_off = cursor
                end_off = start_off + dur
            cursor = max(cursor, end_off)
            offsets.append((round(start_off, 3), round(end_off, 3)))

        max_end = max((end for _, end in offsets), default=0.0)
        span_seconds = max(turn_dur, max_end)
        sum_step_dur = sum(max(0.0, float(st.get("duration_seconds") or 0.0)) for st in steps)
        parallelism = round(sum_step_dur / span_seconds, 2) if span_seconds > 0 else 1.0

        # Flag up to top 3 bottleneck steps per turn.
        ranked = sorted(
            range(len(steps)),
            key=lambda i: float(steps[i].get("duration_seconds") or 0.0),
            reverse=True,
        )
        bottleneck_indices: set[int] = set()
        for idx in ranked[:3]:
            dur = float(steps[idx].get("duration_seconds") or 0.0)
            pct_turn = float(steps[idx].get("pct_turn_duration") or 0.0)
            if dur >= 3.0 and (pct_turn >= 12.0 or dur >= 5.0):
                bottleneck_indices.add(idx)

        enriched_steps: list[dict[str, Any]] = []
        for idx, st in enumerate(steps):
            dur = max(0.0, float(st.get("duration_seconds") or 0.0))
            start_off, end_off = offsets[idx]
            if span_seconds > 0:
                pct_start = round((start_off / span_seconds) * 100.0, 2)
                pct_width = round((dur / span_seconds) * 100.0, 2)
                if pct_start + pct_width > 100.0:
                    pct_width = round(max(0.0, 100.0 - pct_start), 2)
            else:
                pct_start = 0.0
                pct_width = 0.0
            enriched_steps.append(
                {
                    **st,
                    "start_offset_seconds": round(start_off, 2),
                    "end_offset_seconds": round(end_off, 2),
                    "pct_start": pct_start,
                    "pct_width": pct_width,
                    "category": self._classify_step_category(
                        str(st.get("step_type") or ""),
                        str(st.get("tool_name") or ""),
                        str(st.get("state") or ""),
                    ),
                    "is_bottleneck": idx in bottleneck_indices,
                    "is_duplicate": False,
                }
            )

        return enriched_steps, {
            "waterfall_span_seconds": round(span_seconds, 2),
            "waterfall_timing_mode": timing_mode,
            "sum_step_duration_seconds": round(sum_step_dur, 2),
            "parallelism_ratio": parallelism,
        }

    def _build_task_waterfall(
        self, task: dict[str, Any], enriched_turns: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Compute turn-level Gantt offsets across a task's full lifecycle."""
        if not enriched_turns:
            return {
                "total_span_seconds": 0.0,
                "active_duration_seconds": 0.0,
                "overhead_seconds": 0.0,
                "turns": [],
            }

        t0 = self._parse_iso_ts(task.get("started_at")) or self._parse_iso_ts(
            enriched_turns[0].get("started_at")
        )
        start_dts = [self._parse_iso_ts(t.get("started_at")) for t in enriched_turns]
        valid_starts = [dt for dt in start_dts if dt is not None]
        spread = (
            (max(valid_starts) - min(valid_starts)).total_seconds()
            if len(valid_starts) >= 2
            else 0.0
        )
        active_duration = sum(
            max(0.0, float(t.get("duration_seconds") or 0.0)) for t in enriched_turns
        )
        use_timestamps = (
            t0 is not None and len(valid_starts) == len(enriched_turns) and spread >= 1.0
        )

        raw_turns: list[tuple[float, float]] = []
        cursor = 0.0
        for idx, turn in enumerate(enriched_turns):
            dur = max(0.0, float(turn.get("duration_seconds") or 0.0))
            if use_timestamps and t0 is not None and start_dts[idx] is not None:
                start_off = max(0.0, (start_dts[idx] - t0).total_seconds())
                fin_dt = self._parse_iso_ts(turn.get("finished_at"))
                if fin_dt is not None:
                    actual_wall = max(0.0, (fin_dt - start_dts[idx]).total_seconds())
                    # Guard against historical `--resume` rows whose cumulative duration
                    # spans earlier turns in the same conversation.
                    if actual_wall >= 1.0 and dur > actual_wall + 5.0:
                        wall_dur = actual_wall
                    else:
                        wall_dur = max(dur, actual_wall)
                else:
                    wall_dur = dur
                end_off = start_off + wall_dur
            else:
                start_off = cursor
                end_off = start_off + dur
            cursor = max(cursor, end_off)
            raw_turns.append((round(start_off, 2), round(end_off, 2)))

        total_span = max(active_duration, max((e for _, e in raw_turns), default=0.0))
        wf_turns: list[dict[str, Any]] = []
        for idx, turn in enumerate(enriched_turns):
            start_off, end_off = raw_turns[idx]
            span_dur = max(0.0, end_off - start_off)
            if total_span > 0:
                pct_start = round((start_off / total_span) * 100.0, 2)
                pct_width = round((span_dur / total_span) * 100.0, 2)
                if pct_start + pct_width > 100.0:
                    pct_width = round(max(0.0, 100.0 - pct_start), 2)
            else:
                pct_start = 0.0
                pct_width = 0.0
            wf_turns.append(
                {
                    "id": int(turn["id"]),
                    "kind": str(turn.get("kind") or "other"),
                    "round": int(turn.get("round") or 1),
                    "model_label": str(turn.get("model_label") or ""),
                    "status": str(turn.get("status") or ""),
                    "duration_seconds": round(float(turn.get("duration_seconds") or 0.0), 2),
                    "total_tokens": int(turn.get("total_tokens") or 0),
                    "start_offset_seconds": start_off,
                    "end_offset_seconds": end_off,
                    "pct_start": pct_start,
                    "pct_width": pct_width,
                }
            )

        return {
            "total_span_seconds": round(total_span, 2),
            "active_duration_seconds": round(active_duration, 2),
            "overhead_seconds": round(max(0.0, total_span - active_duration), 2),
            "turns": wf_turns,
        }

    def _build_task_diagnostics(
        self,
        task: dict[str, Any],
        enriched_turns: list[dict[str, Any]],
        task_waterfall: dict[str, Any],
    ) -> dict[str, Any]:
        """Compute token I/O health, rework tax, duplicate calls, input spikes, and findings."""
        inp = int(task.get("input_tokens") or 0)
        out = int(task.get("output_tokens") or 0)
        thinking = int(task.get("thinking_tokens") or 0)
        cache_read = int(task.get("cache_read_tokens") or 0)
        total_tokens = int(task.get("total_tokens") or 0)
        io_breakdown = self._build_io_breakdown(inp, cache_read, out, thinking, total_tokens)

        first_pass_tokens = sum(
            int(t.get("total_tokens") or 0)
            for t in enriched_turns
            if t.get("kind") == "implement"
            or (t.get("kind") == "review" and int(t.get("round") or 1) == 1)
        )
        rework_tokens = sum(
            int(t.get("total_tokens") or 0)
            for t in enriched_turns
            if t.get("kind") == "fix"
            or (t.get("kind") == "review" and int(t.get("round") or 1) > 1)
        )
        rework = {
            "first_pass_tokens": first_pass_tokens,
            "rework_tokens": rework_tokens,
            "rework_pct": self._pct(float(rework_tokens), float(first_pass_tokens + rework_tokens)),
            "rounds_used": int(task.get("round") or 1),
        }

        duplicate_tool_calls: list[dict[str, Any]] = []
        input_spikes_all: list[dict[str, Any]] = []
        all_steps: list[dict[str, Any]] = []

        for turn in enriched_turns:
            tid = int(turn["id"])
            tkind = str(turn.get("kind") or "")
            tround = int(turn.get("round") or 1)
            tsteps = turn.get("steps") or []

            # Duplicate tool-call detection within the same turn.
            prev_llm_end = 0.0
            effective_durs: dict[int, float] = {}
            for st_pos, st in enumerate(tsteps):
                dur = float(st.get("duration_seconds") or 0.0)
                if st.get("step_type") == "agent_response":
                    end_off = float(st.get("end_offset_seconds") or 0.0)
                    if end_off > prev_llm_end:
                        prev_llm_end = end_off
                else:
                    start_off = st.get("start_offset_seconds")
                    end_off = st.get("end_offset_seconds")
                    if (
                        start_off is not None
                        and end_off is not None
                        and float(end_off) > float(start_off)
                        and prev_llm_end > float(start_off)
                    ):
                        dur = max(0.0, float(end_off) - prev_llm_end)
                    effective_durs[st_pos] = dur

            groups: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
            for st_pos, st in enumerate(tsteps):
                tname = str(st.get("tool_name") or "")
                lbl = str(st.get("label") or "")
                if tname and lbl and tname.lower() not in NON_DUPLICATE_TOOLS:
                    groups.setdefault((tname, lbl), []).append((st_pos, st))
            for (tname, lbl), grp in groups.items():
                if len(grp) >= 2:
                    for _, dup_step in grp[1:]:
                        dup_step["is_duplicate"] = True
                    wasted = round(
                        sum(effective_durs.get(pos, 0.0) for pos, _ in grp[1:]), 2
                    )
                    duplicate_tool_calls.append(
                        {
                            "turn_id": tid,
                            "turn_kind": tkind,
                            "round": tround,
                            "tool_name": tname,
                            "label": lbl,
                            "count": len(grp),
                            "wasted_duration_seconds": wasted,
                        }
                    )

            # Input-spike attribution: map each subsequent LLM turn back to preceding tools.
            preceding_tools: list[dict[str, Any]] = []
            llm_seen = 0
            for st in tsteps:
                all_steps.append(
                    {
                        "turn_id": tid,
                        "turn_kind": tkind,
                        "round": tround,
                        "step_index": int(st.get("step_index") or 0),
                        "step_type": str(st.get("step_type") or ""),
                        "tool_name": str(st.get("tool_name") or ""),
                        "label": str(st.get("label") or ""),
                        "duration_seconds": round(float(st.get("duration_seconds") or 0.0), 2),
                        "total_tokens": int(st.get("total_tokens") or 0),
                    }
                )
                if st.get("step_type") == "agent_response":
                    llm_seen += 1
                    st_inp = int(st.get("input_tokens") or 0)
                    if llm_seen > 1 and preceding_tools and st_inp > 0:
                        input_spikes_all.append(
                            {
                                "turn_id": tid,
                                "turn_kind": tkind,
                                "round": tround,
                                "step_index": int(st.get("step_index") or 0),
                                "input_tokens": st_inp,
                                "cache_read_tokens": int(st.get("cache_read_tokens") or 0),
                                "preceding_tools": list(preceding_tools),
                            }
                        )
                    preceding_tools = []
                elif st.get("tool_name"):
                    preceding_tools.append(
                        {
                            "step_index": int(st.get("step_index") or 0),
                            "tool_name": str(st.get("tool_name") or ""),
                            "label": str(st.get("label") or ""),
                            "duration_seconds": round(float(st.get("duration_seconds") or 0.0), 2),
                        }
                    )

        duplicate_tool_calls.sort(
            key=lambda d: (d["wasted_duration_seconds"], d["count"]), reverse=True
        )
        large_spikes = [s for s in input_spikes_all if s["input_tokens"] >= 3000]
        spikes_selected = large_spikes if large_spikes else input_spikes_all
        spikes_selected.sort(key=lambda s: s["input_tokens"], reverse=True)
        input_spikes = spikes_selected[:8]

        slowest_turn = None
        if enriched_turns:
            top_t = max(enriched_turns, key=lambda t: float(t.get("duration_seconds") or 0.0))
            slowest_turn = {
                "id": int(top_t["id"]),
                "kind": str(top_t.get("kind") or ""),
                "round": int(top_t.get("round") or 1),
                "duration_seconds": round(float(top_t.get("duration_seconds") or 0.0), 2),
                "pct_duration": float(top_t.get("pct_duration") or 0.0),
                "total_tokens": int(top_t.get("total_tokens") or 0),
            }

        slowest_steps = sorted(
            all_steps,
            key=lambda s: (s["duration_seconds"], s["total_tokens"]),
            reverse=True,
        )[:5]

        bottlenecks = {
            "slowest_turn": slowest_turn,
            "slowest_steps": slowest_steps,
            "wall_clock_seconds": task_waterfall["total_span_seconds"],
            "active_duration_seconds": task_waterfall["active_duration_seconds"],
            "overhead_seconds": task_waterfall["overhead_seconds"],
        }

        recommendations: list[str] = []
        if duplicate_tool_calls:
            extra_calls = sum(d["count"] - 1 for d in duplicate_tool_calls)
            wasted_s = round(sum(d["wasted_duration_seconds"] for d in duplicate_tool_calls), 1)
            top_dup = duplicate_tool_calls[0]
            recommendations.append(
                f"Eliminate {extra_calls} duplicate tool call(s) within turns "
                f"(e.g. {top_dup['tool_name']} `{top_dup['label'][:60]}`), "
                f"saving ~{wasted_s}s and avoiding redundant context re-ingestion."
            )
        if rework["rework_pct"] >= 25.0:
            recommendations.append(
                f"Rework tax is {rework['rework_pct']}% ({rework['rework_tokens']:,} tokens in "
                "fix / multi-round review turns). Tighten worker pre-PR checks so PRs pass round 1."
            )
        if total_tokens >= 10000 and io_breakdown["cache_hit_pct"] < 40.0:
            recommendations.append(
                f"Cache hit rate is {io_breakdown['cache_hit_pct']}%. Keep system/skill prompts "
                "stable and avoid mid-turn context resets."
            )
        if thinking >= 2000 and io_breakdown["thinking_share_of_output_pct"] >= 60.0:
            recommendations.append(
                f"Thinking accounts for {io_breakdown['thinking_share_of_output_pct']}% of "
                f"generated output ({thinking:,} tok). Consider lowering effort on routine tasks."
            )
        if input_spikes and input_spikes[0]["input_tokens"] >= 10000:
            top_sp = input_spikes[0]
            tools_str = ", ".join(
                f"{t['tool_name']}({t['label'][:36]})" for t in top_sp["preceding_tools"][:3]
            )
            recommendations.append(
                f"Large uncached input spike ({top_sp['input_tokens']:,} tok at step "
                f"{top_sp['step_index']}) after {tools_str}. Bound command output or read "
                "targeted line ranges."
            )
        slow_tools = [
            s
            for s in slowest_steps
            if s["step_type"] != "agent_response" and s["duration_seconds"] >= 30.0
        ]
        if slow_tools:
            st0 = slow_tools[0]
            recommendations.append(
                f"Slow tool step ({st0['tool_name']}: {st0['duration_seconds']:.1f}s on "
                f"`{st0['label'][:60]}`). Run targeted checks while iterating and full suite once."
            )

        return {
            "io_breakdown": io_breakdown,
            "rework": rework,
            "duplicate_tool_calls": duplicate_tool_calls,
            "input_spikes": input_spikes,
            "bottlenecks": bottlenecks,
            "recommendations": recommendations,
        }

    @staticmethod
    def _aggregate_duplicate_tool_rows(
        rows: list[sqlite3.Row],
    ) -> tuple[int, float, list[dict[str, Any]]]:
        """Aggregate same-turn repeated `(tool_name, label)` rows across analytics turns."""
        by_turn_key: dict[tuple[int, str, str], list[float]] = {}
        for r in rows:
            tname = str(r["tool_name"])
            if tname.lower() in NON_DUPLICATE_TOOLS:
                continue
            key = (int(r["turn_id"]), tname, str(r["label"]))
            by_turn_key.setdefault(key, []).append(float(r["duration_seconds"] or 0.0))

        extra_total = 0
        wasted_total = 0.0
        agg: dict[tuple[str, str], dict[str, Any]] = {}
        for (_turn_id, tname, lbl), durs in by_turn_key.items():
            if len(durs) < 2:
                continue
            extra = len(durs) - 1
            wasted = sum(durs[1:])
            extra_total += extra
            wasted_total += wasted
            entry = agg.setdefault(
                (tname, lbl),
                {
                    "tool_name": tname,
                    "label": lbl,
                    "extra_calls": 0,
                    "affected_turns": 0,
                    "wasted_duration_seconds": 0.0,
                },
            )
            entry["extra_calls"] += extra
            entry["affected_turns"] += 1
            entry["wasted_duration_seconds"] += wasted

        top = sorted(
            [
                {
                    **item,
                    "wasted_duration_seconds": round(item["wasted_duration_seconds"], 2),
                }
                for item in agg.values()
            ],
            key=lambda x: (x["wasted_duration_seconds"], x["extra_calls"]),
            reverse=True,
        )[:8]
        return extra_total, round(wasted_total, 2), top

    @staticmethod
    def _serialize_task_summary_row(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "task_id": int(r["task_id"]),
            "repo_name": str(r["repo_name"]),
            "issue_number": int(r["issue_number"]),
            "issue_title": str(r["issue_title"]),
            "status": str(r["status"]),
            "round": int(r["round"]),
            "started_at": str(r["started_at"]),
            "total_tokens": int(r["total_tokens"]),
            "thinking_tokens": int(r["thinking_tokens"]),
            "total_duration_seconds": round(float(r["total_duration_seconds"]), 1),
        }

    def _analytics_where(
        self,
        *,
        repo_id: int | None = None,
        model: str | None = None,
        days: int | None = None,
        task_id: int | None = None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if repo_id is not None:
            clauses.append("t.repo_id = ?")
            params.append(repo_id)
        if task_id is not None:
            clauses.append("t.id = ?")
            params.append(task_id)
        if model:
            clauses.append(f"{self._model_sql_expr('tu')} = ?")
            params.append(model)
        if days is not None and days > 0:
            cutoff = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
            clauses.append("tu.started_at >= ?")
            params.append(cutoff)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where_sql, params

    def get_task_audit(self, task_id: int) -> dict[str, Any] | None:
        """Return complete spend & duration audit breakdown for a single task."""
        task = self.get_task(task_id)
        if not task:
            return None

        turns = self.list_turns(task_id)
        steps = self.list_turn_steps(task_id)
        steps_by_turn: dict[int, list[dict[str, Any]]] = {}
        for st in steps:
            steps_by_turn.setdefault(int(st["turn_id"]), []).append(st)

        total_tokens = int(task.get("total_tokens") or 0)
        total_duration = float(task.get("total_duration_seconds") or 0.0)

        phase_acc: dict[str, dict[str, Any]] = {}
        enriched_turns: list[dict[str, Any]] = []
        for turn in turns:
            tid = int(turn["id"])
            t_tok = int(turn.get("total_tokens") or 0)
            t_dur = float(turn.get("duration_seconds") or 0.0)
            model_label = turn.get("model") or f"{turn.get('agent_provider') or 'agy'} (default)"
            t_steps = steps_by_turn.get(tid, [])
            for st in t_steps:
                st["pct_turn_tokens"] = self._pct(float(st.get("total_tokens") or 0), float(t_tok))
                st["pct_turn_duration"] = self._pct(float(st.get("duration_seconds") or 0), t_dur)

            wf_steps, wf_meta = self._build_turn_step_waterfall(turn, t_steps)
            enriched = {
                **turn,
                "model_label": model_label,
                "steps": wf_steps,
                "pct_tokens": self._pct(float(t_tok), float(total_tokens)),
                "pct_duration": self._pct(t_dur, total_duration),
                **wf_meta,
            }
            enriched_turns.append(enriched)

            kind = str(turn.get("kind") or "other")
            bucket = phase_acc.setdefault(
                kind,
                {
                    "kind": kind,
                    "turn_count": 0,
                    "total_tokens": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "thinking_tokens": 0,
                    "cache_read_tokens": 0,
                    "total_duration_seconds": 0.0,
                },
            )
            bucket["turn_count"] += 1
            bucket["total_tokens"] += t_tok
            bucket["input_tokens"] += int(turn.get("input_tokens") or 0)
            bucket["output_tokens"] += int(turn.get("output_tokens") or 0)
            bucket["thinking_tokens"] += int(turn.get("thinking_tokens") or 0)
            bucket["cache_read_tokens"] += int(turn.get("cache_read_tokens") or 0)
            bucket["total_duration_seconds"] += t_dur

        by_phase = [
            {
                **b,
                "total_duration_seconds": round(b["total_duration_seconds"], 2),
                "pct_tokens": self._pct(float(b["total_tokens"]), float(total_tokens)),
                "pct_duration": self._pct(b["total_duration_seconds"], total_duration),
            }
            for b in phase_acc.values()
        ]

        step_acc: dict[tuple[str, str], dict[str, Any]] = {}
        step_total_tok = sum(int(s.get("total_tokens") or 0) for s in steps)
        step_total_dur = sum(float(s.get("duration_seconds") or 0.0) for s in steps)
        for st in steps:
            stype = str(st.get("step_type") or "")
            tname = str(st.get("tool_name") or "")
            dur = float(st.get("duration_seconds") or 0.0)
            key = (stype, tname)
            sb = step_acc.setdefault(
                key,
                {
                    "step_key": f"tool:{tname}" if tname else stype,
                    "step_type": stype,
                    "tool_name": tname,
                    "step_count": 0,
                    "total_tokens": 0,
                    "thinking_tokens": 0,
                    "total_duration_seconds": 0.0,
                    "max_duration_seconds": 0.0,
                },
            )
            sb["step_count"] += 1
            sb["total_tokens"] += int(st.get("total_tokens") or 0)
            sb["thinking_tokens"] += int(st.get("thinking_tokens") or 0)
            sb["total_duration_seconds"] += dur
            sb["max_duration_seconds"] = max(sb["max_duration_seconds"], dur)

        by_step_type = sorted(
            [
                {
                    **sb,
                    "total_duration_seconds": round(sb["total_duration_seconds"], 2),
                    "avg_duration_seconds": round(
                        sb["total_duration_seconds"] / sb["step_count"], 2
                    )
                    if sb["step_count"] > 0
                    else 0.0,
                    "max_duration_seconds": round(sb["max_duration_seconds"], 2),
                    "pct_tokens": self._pct(float(sb["total_tokens"]), float(step_total_tok)),
                    "pct_duration": self._pct(sb["total_duration_seconds"], step_total_dur),
                }
                for sb in step_acc.values()
            ],
            key=lambda x: (x["total_duration_seconds"], x["total_tokens"]),
            reverse=True,
        )

        task_waterfall = self._build_task_waterfall(task, enriched_turns)
        diagnostics = self._build_task_diagnostics(task, enriched_turns, task_waterfall)
        if not task.get("stage") and steps:
            task["progress"] = build_task_progress(task, steps=steps)

        return {
            "task": task,
            "turns": enriched_turns,
            "messages": self.list_task_messages(task_id),
            "by_phase": by_phase,
            "by_step_type": by_step_type,
            "task_waterfall": task_waterfall,
            "diagnostics": diagnostics,
            "escalation": analyze_escalation(task, turns=enriched_turns),
        }

    def get_analytics(
        self,
        *,
        repo_id: int | None = None,
        model: str | None = None,
        days: int | None = 30,
    ) -> dict[str, Any]:
        """Return multi-dimensional spend & duration analytics."""
        where_sql, params = self._analytics_where(repo_id=repo_id, model=model, days=days)
        model_expr = self._model_sql_expr("tu")

        with self.connect() as conn:
            model_rows = conn.execute(
                f"""
                SELECT DISTINCT {model_expr} AS model_label
                FROM turns tu
                ORDER BY model_label ASC
                """
            ).fetchall()

            summary_row = conn.execute(
                f"""
                SELECT
                    COUNT(DISTINCT t.id) AS total_tasks,
                    COUNT(DISTINCT CASE WHEN t.status = 'approved' THEN t.id END) AS approved_count,
                    COUNT(
                        DISTINCT CASE WHEN t.status = 'approved' AND t.round = 1 THEN t.id END
                    ) AS first_pass_approved_count,
                    COUNT(tu.id) AS total_turns,
                    COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(tu.output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                    COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
                    COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
                    COALESCE(
                        SUM(
                            CASE WHEN tu.kind = 'implement'
                                OR (tu.kind = 'review' AND tu.round = 1)
                            THEN tu.total_tokens ELSE 0 END
                        ),
                        0
                    ) AS first_pass_tokens,
                    COALESCE(
                        SUM(
                            CASE WHEN tu.kind = 'fix'
                                OR (tu.kind = 'review' AND tu.round > 1)
                            THEN tu.total_tokens ELSE 0 END
                        ),
                        0
                    ) AS rework_tokens,
                    COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
                FROM turns tu
                JOIN tasks t ON t.id = tu.task_id
                {where_sql}
                """,
                params,
            ).fetchone()

            step_count_row = conn.execute(
                f"""
                SELECT COUNT(ts.id) AS total_steps
                FROM turn_steps ts
                JOIN turns tu ON tu.id = ts.turn_id
                JOIN tasks t ON t.id = ts.task_id
                {where_sql}
                """,
                params,
            ).fetchone()

            phase_rows = conn.execute(
                f"""
                SELECT
                    tu.kind AS kind,
                    COUNT(tu.id) AS turn_count,
                    COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(tu.output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                    COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
                    COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
                FROM turns tu
                JOIN tasks t ON t.id = tu.task_id
                {where_sql}
                GROUP BY tu.kind
                ORDER BY total_tokens DESC, total_duration_seconds DESC
                """,
                params,
            ).fetchall()

            step_type_rows = conn.execute(
                f"""
                SELECT
                    ts.step_type AS step_type,
                    ts.tool_name AS tool_name,
                    COUNT(ts.id) AS step_count,
                    COALESCE(SUM(ts.total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(ts.thinking_tokens), 0) AS thinking_tokens,
                    COALESCE(SUM(ts.duration_seconds), 0.0) AS total_duration_seconds,
                    COALESCE(AVG(ts.duration_seconds), 0.0) AS avg_duration_seconds,
                    COALESCE(MAX(ts.duration_seconds), 0.0) AS max_duration_seconds
                FROM turn_steps ts
                JOIN turns tu ON tu.id = ts.turn_id
                JOIN tasks t ON t.id = ts.task_id
                {where_sql}
                GROUP BY ts.step_type, ts.tool_name
                ORDER BY total_duration_seconds DESC, total_tokens DESC
                """,
                params,
            ).fetchall()

            repo_rows = conn.execute(
                f"""
                SELECT
                    r.id AS repo_id,
                    r.name AS repo_name,
                    COUNT(DISTINCT t.id) AS task_count,
                    COUNT(DISTINCT CASE WHEN t.status = 'approved' THEN t.id END) AS approved_count,
                    COUNT(tu.id) AS turn_count,
                    COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                    COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
                    COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
                FROM turns tu
                JOIN tasks t ON t.id = tu.task_id
                JOIN repos r ON r.id = t.repo_id
                {where_sql}
                GROUP BY r.id
                ORDER BY total_tokens DESC, total_duration_seconds DESC
                """,
                params,
            ).fetchall()

            by_model_rows = conn.execute(
                f"""
                SELECT
                    {model_expr} AS model_label,
                    tu.agent_provider AS agent_provider,
                    COUNT(tu.id) AS turn_count,
                    COUNT(DISTINCT t.id) AS task_count,
                    COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(tu.output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                    COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
                    COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
                FROM turns tu
                JOIN tasks t ON t.id = tu.task_id
                {where_sql}
                GROUP BY model_label, tu.agent_provider
                ORDER BY total_tokens DESC, total_duration_seconds DESC
                """,
                params,
            ).fetchall()

            over_time_rows = conn.execute(
                f"""
                SELECT
                    substr(tu.started_at, 1, 10) AS date,
                    COUNT(tu.id) AS turn_count,
                    COUNT(DISTINCT t.id) AS task_count,
                    COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(tu.output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                    COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
                    COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
                FROM turns tu
                JOIN tasks t ON t.id = tu.task_id
                {where_sql}
                GROUP BY date
                ORDER BY date ASC
                """,
                params,
            ).fetchall()

            heaviest_task_rows = conn.execute(
                f"""
                SELECT
                    t.id AS task_id,
                    r.name AS repo_name,
                    t.issue_number AS issue_number,
                    t.issue_title AS issue_title,
                    t.status AS status,
                    t.round AS round,
                    t.started_at AS started_at,
                    COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                    COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
                FROM turns tu
                JOIN tasks t ON t.id = tu.task_id
                JOIN repos r ON r.id = t.repo_id
                {where_sql}
                GROUP BY t.id
                ORDER BY total_tokens DESC, total_duration_seconds DESC
                LIMIT 15
                """,
                params,
            ).fetchall()

            slowest_task_rows = conn.execute(
                f"""
                SELECT
                    t.id AS task_id,
                    r.name AS repo_name,
                    t.issue_number AS issue_number,
                    t.issue_title AS issue_title,
                    t.status AS status,
                    t.round AS round,
                    t.started_at AS started_at,
                    COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                    COALESCE(SUM(tu.duration_seconds), 0.0) AS total_duration_seconds
                FROM turns tu
                JOIN tasks t ON t.id = tu.task_id
                JOIN repos r ON r.id = t.repo_id
                {where_sql}
                GROUP BY t.id
                ORDER BY total_duration_seconds DESC, total_tokens DESC
                LIMIT 15
                """,
                params,
            ).fetchall()

            tool_step_where = (
                f"{where_sql} AND ts.tool_name != '' AND ts.label != ''"
                if where_sql
                else "WHERE ts.tool_name != '' AND ts.label != ''"
            )
            tool_step_rows = conn.execute(
                f"""
                SELECT
                    ts.turn_id AS turn_id,
                    ts.tool_name AS tool_name,
                    ts.label AS label,
                    ts.duration_seconds AS duration_seconds
                FROM turn_steps ts
                JOIN turns tu ON tu.id = ts.turn_id
                JOIN tasks t ON t.id = ts.task_id
                {tool_step_where}
                ORDER BY ts.turn_id ASC, ts.step_index ASC
                """,
                params,
            ).fetchall()

            slowest_step_rows = conn.execute(
                f"""
                SELECT
                    ts.id AS step_id,
                    ts.task_id AS task_id,
                    r.name AS repo_name,
                    t.issue_number AS issue_number,
                    tu.kind AS turn_kind,
                    tu.round AS round,
                    {model_expr} AS model_label,
                    ts.step_index AS step_index,
                    ts.step_type AS step_type,
                    ts.tool_name AS tool_name,
                    ts.label AS label,
                    ts.duration_seconds AS duration_seconds,
                    ts.total_tokens AS total_tokens,
                    ts.thinking_tokens AS thinking_tokens,
                    ts.recorded_at AS recorded_at
                FROM turn_steps ts
                JOIN turns tu ON tu.id = ts.turn_id
                JOIN tasks t ON t.id = ts.task_id
                JOIN repos r ON r.id = t.repo_id
                {where_sql}
                ORDER BY ts.duration_seconds DESC, ts.total_tokens DESC
                LIMIT 15
                """,
                params,
            ).fetchall()

        total_tasks = int(summary_row["total_tasks"] or 0)
        approved_count = int(summary_row["approved_count"] or 0)
        first_pass_approved = int(summary_row["first_pass_approved_count"] or 0)
        total_tokens = int(summary_row["total_tokens"] or 0)
        total_duration = float(summary_row["total_duration_seconds"] or 0.0)
        inp = int(summary_row["input_tokens"] or 0)
        out = int(summary_row["output_tokens"] or 0)
        thinking = int(summary_row["thinking_tokens"] or 0)
        cache_read = int(summary_row["cache_read_tokens"] or 0)
        first_pass_tokens = int(summary_row["first_pass_tokens"] or 0)
        rework_tokens = int(summary_row["rework_tokens"] or 0)

        io_breakdown = self._build_io_breakdown(inp, cache_read, out, thinking, total_tokens)
        dup_count, dup_wasted, top_repeated_tools = self._aggregate_duplicate_tool_rows(
            tool_step_rows
        )

        step_sum_tok = sum(int(r["total_tokens"] or 0) for r in step_type_rows)
        step_sum_dur = sum(float(r["total_duration_seconds"] or 0.0) for r in step_type_rows)

        return {
            "filters": {"repo_id": repo_id, "model": model or "", "days": days or 0},
            "available_models": [str(r["model_label"]) for r in model_rows],
            "summary": {
                "total_tasks": total_tasks,
                "approved_count": approved_count,
                "total_turns": int(summary_row["total_turns"] or 0),
                "total_steps": int(step_count_row["total_steps"] or 0),
                "input_tokens": inp,
                "output_tokens": out,
                "thinking_tokens": thinking,
                "cache_read_tokens": cache_read,
                "total_tokens": total_tokens,
                "cache_hit_pct": io_breakdown["cache_hit_pct"],
                "total_duration_seconds": round(total_duration, 1),
                "avg_task_tokens": round(total_tokens / total_tasks) if total_tasks > 0 else 0,
                "avg_task_duration_seconds": round(total_duration / total_tasks, 1)
                if total_tasks > 0
                else 0.0,
            },
            "token_io": {
                "pct_input": io_breakdown["pct_input"],
                "pct_cache_read": io_breakdown["pct_cache_read"],
                "pct_output": io_breakdown["pct_output"],
                "pct_thinking": io_breakdown["pct_thinking"],
                "thinking_share_of_output_pct": io_breakdown["thinking_share_of_output_pct"],
                "first_pass_tokens": first_pass_tokens,
                "rework_tokens": rework_tokens,
                "rework_pct": self._pct(
                    float(rework_tokens), float(first_pass_tokens + rework_tokens)
                ),
                "first_pass_approval_rate_pct": self._pct(
                    float(first_pass_approved), float(approved_count)
                ),
                "duplicate_tool_call_count": dup_count,
                "duplicate_tool_wasted_seconds": dup_wasted,
                "top_repeated_tools": top_repeated_tools,
            },
            "by_phase": [
                {
                    "kind": r["kind"],
                    "turn_count": int(r["turn_count"]),
                    "input_tokens": int(r["input_tokens"]),
                    "output_tokens": int(r["output_tokens"]),
                    "thinking_tokens": int(r["thinking_tokens"]),
                    "cache_read_tokens": int(r["cache_read_tokens"]),
                    "total_tokens": int(r["total_tokens"]),
                    "total_duration_seconds": round(float(r["total_duration_seconds"]), 1),
                    "avg_tokens": round(int(r["total_tokens"]) / int(r["turn_count"]))
                    if int(r["turn_count"]) > 0
                    else 0,
                    "avg_duration_seconds": round(
                        float(r["total_duration_seconds"]) / int(r["turn_count"]), 1
                    )
                    if int(r["turn_count"]) > 0
                    else 0.0,
                    "pct_tokens": self._pct(float(r["total_tokens"]), float(total_tokens)),
                    "pct_duration": self._pct(float(r["total_duration_seconds"]), total_duration),
                }
                for r in phase_rows
            ],
            "by_step_type": [
                {
                    "step_key": f"tool:{r['tool_name']}" if r["tool_name"] else str(r["step_type"]),
                    "step_type": str(r["step_type"]),
                    "tool_name": str(r["tool_name"]),
                    "step_count": int(r["step_count"]),
                    "total_tokens": int(r["total_tokens"]),
                    "thinking_tokens": int(r["thinking_tokens"]),
                    "total_duration_seconds": round(float(r["total_duration_seconds"]), 2),
                    "avg_duration_seconds": round(float(r["avg_duration_seconds"]), 2),
                    "max_duration_seconds": round(float(r["max_duration_seconds"]), 2),
                    "pct_tokens": self._pct(float(r["total_tokens"]), float(step_sum_tok)),
                    "pct_duration": self._pct(float(r["total_duration_seconds"]), step_sum_dur),
                }
                for r in step_type_rows
            ],
            "by_repo": [
                {
                    "repo_id": int(r["repo_id"]),
                    "repo_name": str(r["repo_name"]),
                    "task_count": int(r["task_count"]),
                    "approved_count": int(r["approved_count"]),
                    "turn_count": int(r["turn_count"]),
                    "total_tokens": int(r["total_tokens"]),
                    "thinking_tokens": int(r["thinking_tokens"]),
                    "cache_read_tokens": int(r["cache_read_tokens"]),
                    "total_duration_seconds": round(float(r["total_duration_seconds"]), 1),
                    "avg_task_tokens": round(int(r["total_tokens"]) / int(r["task_count"]))
                    if int(r["task_count"]) > 0
                    else 0,
                    "avg_task_duration_seconds": round(
                        float(r["total_duration_seconds"]) / int(r["task_count"]), 1
                    )
                    if int(r["task_count"]) > 0
                    else 0.0,
                }
                for r in repo_rows
            ],
            "by_model": [
                {
                    "model": str(r["model_label"]),
                    "agent_provider": str(r["agent_provider"]),
                    "turn_count": int(r["turn_count"]),
                    "task_count": int(r["task_count"]),
                    "input_tokens": int(r["input_tokens"]),
                    "output_tokens": int(r["output_tokens"]),
                    "thinking_tokens": int(r["thinking_tokens"]),
                    "cache_read_tokens": int(r["cache_read_tokens"]),
                    "total_tokens": int(r["total_tokens"]),
                    "cache_hit_pct": self._pct(
                        float(r["cache_read_tokens"]),
                        float(int(r["input_tokens"]) + int(r["cache_read_tokens"])),
                    ),
                    "total_duration_seconds": round(float(r["total_duration_seconds"]), 1),
                    "avg_turn_tokens": round(int(r["total_tokens"]) / int(r["turn_count"]))
                    if int(r["turn_count"]) > 0
                    else 0,
                    "avg_turn_duration_seconds": round(
                        float(r["total_duration_seconds"]) / int(r["turn_count"]), 1
                    )
                    if int(r["turn_count"]) > 0
                    else 0.0,
                    "tokens_per_second": round(
                        int(r["total_tokens"]) / float(r["total_duration_seconds"]), 1
                    )
                    if float(r["total_duration_seconds"]) > 0
                    else 0.0,
                }
                for r in by_model_rows
            ],
            "over_time": [
                {
                    "date": str(r["date"]),
                    "turn_count": int(r["turn_count"]),
                    "task_count": int(r["task_count"]),
                    "input_tokens": int(r["input_tokens"]),
                    "output_tokens": int(r["output_tokens"]),
                    "thinking_tokens": int(r["thinking_tokens"]),
                    "cache_read_tokens": int(r["cache_read_tokens"]),
                    "total_tokens": int(r["total_tokens"]),
                    "total_duration_seconds": round(float(r["total_duration_seconds"]), 1),
                }
                for r in over_time_rows
            ],
            "heaviest_tasks": [
                self._serialize_task_summary_row(r) for r in heaviest_task_rows
            ],
            "slowest_tasks": [
                self._serialize_task_summary_row(r) for r in slowest_task_rows
            ],
            "slowest_steps": [
                {
                    "step_id": int(r["step_id"]),
                    "task_id": int(r["task_id"]),
                    "repo_name": str(r["repo_name"]),
                    "issue_number": int(r["issue_number"]),
                    "turn_kind": str(r["turn_kind"]),
                    "round": int(r["round"]),
                    "model": str(r["model_label"]),
                    "step_index": int(r["step_index"]),
                    "step_type": str(r["step_type"]),
                    "tool_name": str(r["tool_name"]),
                    "label": str(r["label"]),
                    "duration_seconds": round(float(r["duration_seconds"]), 2),
                    "total_tokens": int(r["total_tokens"]),
                    "thinking_tokens": int(r["thinking_tokens"]),
                    "recorded_at": str(r["recorded_at"]),
                }
                for r in slowest_step_rows
            ],
        }

    def export_audit_rows(
        self,
        *,
        scope: str = "steps",
        repo_id: int | None = None,
        model: str | None = None,
        days: int | None = None,
        task_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return flat auditable rows (`steps` or `turns`) for CSV/JSON export."""
        where_sql, params = self._analytics_where(
            repo_id=repo_id, model=model, days=days, task_id=task_id
        )
        model_expr = self._model_sql_expr("tu")

        with self.connect() as conn:
            if scope == "turns":
                rows = conn.execute(
                    f"""
                    SELECT
                        t.id AS task_id,
                        r.name AS repo_name,
                        t.issue_number AS issue_number,
                        t.status AS task_status,
                        tu.id AS turn_id,
                        tu.kind AS turn_kind,
                        tu.round AS round,
                        tu.agent_provider AS agent_provider,
                        {model_expr} AS model,
                        tu.status AS status,
                        tu.verdict AS verdict,
                        tu.duration_seconds AS duration_seconds,
                        tu.input_tokens AS input_tokens,
                        tu.output_tokens AS output_tokens,
                        tu.thinking_tokens AS thinking_tokens,
                        tu.cache_read_tokens AS cache_read_tokens,
                        tu.total_tokens AS total_tokens,
                        tu.num_turns AS num_turns,
                        tu.started_at AS started_at,
                        tu.finished_at AS finished_at
                    FROM turns tu
                    JOIN tasks t ON t.id = tu.task_id
                    JOIN repos r ON r.id = t.repo_id
                    {where_sql}
                    ORDER BY tu.id ASC
                    """,
                    params,
                ).fetchall()
                return [dict(r) for r in rows]

            rows = conn.execute(
                f"""
                SELECT
                    t.id AS task_id,
                    r.name AS repo_name,
                    t.issue_number AS issue_number,
                    t.status AS task_status,
                    tu.id AS turn_id,
                    tu.kind AS turn_kind,
                    tu.round AS round,
                    tu.agent_provider AS agent_provider,
                    {model_expr} AS model,
                    ts.step_index AS step_index,
                    ts.step_type AS step_type,
                    ts.tool_name AS tool_name,
                    ts.label AS label,
                    ts.state AS state,
                    ts.duration_seconds AS duration_seconds,
                    ts.start_offset_seconds AS start_offset_seconds,
                    ts.input_tokens AS input_tokens,
                    ts.output_tokens AS output_tokens,
                    ts.thinking_tokens AS thinking_tokens,
                    ts.cache_read_tokens AS cache_read_tokens,
                    ts.total_tokens AS total_tokens,
                    ts.recorded_at AS recorded_at
                FROM turn_steps ts
                JOIN turns tu ON tu.id = ts.turn_id
                JOIN tasks t ON t.id = ts.task_id
                JOIN repos r ON r.id = t.repo_id
                {where_sql}
                ORDER BY tu.id ASC, ts.step_index ASC
                """,
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def build_optimization_report(
        self,
        *,
        repo_id: int | None = None,
        model: str | None = None,
        days: int | None = 30,
        task_id: int | None = None,
    ) -> str | None:
        """Render a concise Markdown optimization brief for a single task or analytics window."""
        if task_id is not None:
            audit = self.get_task_audit(task_id)
            if not audit:
                return None
            return self._format_task_optimization_report(audit)
        analytics = self.get_analytics(repo_id=repo_id, model=model, days=days)
        return self._format_analytics_optimization_report(analytics)

    @staticmethod
    def _format_task_optimization_report(audit: dict[str, Any]) -> str:
        task = audit["task"]
        diag = audit["diagnostics"]
        io = diag["io_breakdown"]
        rework = diag["rework"]
        bn = diag["bottlenecks"]

        lines: list[str] = [
            f"# ATC Task Optimization Brief — Task #{task['id']} "
            f"({task['repo_name']}#{task['issue_number']})",
            f"- **Title**: {task.get('issue_title') or '-'}",
            f"- **Status**: `{task['status']}` · **Rounds**: {rework['rounds_used']} / "
            f"{task.get('max_rounds', 3)} · **Model**: "
            f"{audit['turns'][0]['model_label'] if audit['turns'] else 'n/a'}",
            "",
            "## Token I/O & Rework",
            f"- **Total Tokens**: {io['total_tokens']:,} "
            f"(Input {io['input_tokens']:,} · Output {io['output_tokens']:,} · "
            f"Thinking {io['thinking_tokens']:,} · Cache Read {io['cache_read_tokens']:,})",
            f"- **Cache Hit %**: {io['cache_hit_pct']}% · "
            f"**Thinking Share of Output**: {io['thinking_share_of_output_pct']}%",
            f"- **Rework Tax**: {rework['rework_pct']}% ({rework['rework_tokens']:,} tokens in "
            f"fix / extra-review turns vs {rework['first_pass_tokens']:,} first-pass)",
            "",
            "## Execution Bottlenecks",
            f"- **Wall-Clock Span**: {bn['wall_clock_seconds']:.1f}s "
            f"(Active turns: {bn['active_duration_seconds']:.1f}s · "
            f"Overhead/gaps: {bn['overhead_seconds']:.1f}s)",
        ]
        if bn.get("slowest_turn"):
            st = bn["slowest_turn"]
            lines.append(
                f"- **Slowest Turn**: #{st['id']} `{st['kind']}` r{st['round']} — "
                f"{st['duration_seconds']:.1f}s ({st['pct_duration']}% of task), "
                f"{st['total_tokens']:,} tok"
            )
        if bn.get("slowest_steps"):
            lines.append("- **Slowest Steps**:")
            for s in bn["slowest_steps"]:
                kind = s["tool_name"] or s["step_type"]
                lines.append(
                    f"  - Turn #{s['turn_id']} (`{s['turn_kind']}` r{s['round']}) "
                    f"step {s['step_index']} `{kind}`: {s['duration_seconds']:.2f}s "
                    f"({s['total_tokens']:,} tok) — `{s['label'][:90]}`"
                )
        if diag["duplicate_tool_calls"]:
            lines.extend(["", "## Duplicate Tool Calls (Same Turn)"])
            for d in diag["duplicate_tool_calls"][:10]:
                lines.append(
                    f"- Turn #{d['turn_id']} (`{d['turn_kind']}` r{d['round']}): "
                    f"`{d['tool_name']}` ×{d['count']} (~{d['wasted_duration_seconds']:.2f}s "
                    f"wasted) — `{d['label'][:80]}`"
                )
        if diag["input_spikes"]:
            lines.extend(["", "## Large Input Spikes"])
            for sp in diag["input_spikes"][:6]:
                tools = ", ".join(
                    f"{t['tool_name']}({t['label'][:35]})" for t in sp["preceding_tools"][:4]
                )
                lines.append(
                    f"- Turn #{sp['turn_id']} step {sp['step_index']}: "
                    f"{sp['input_tokens']:,} uncached input tok "
                    f"(cache read {sp['cache_read_tokens']:,}) after: {tools}"
                )
        if diag["recommendations"]:
            lines.extend(["", "## Findings & Next Actions"])
            for rec in diag["recommendations"]:
                lines.append(f"- {rec}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def _format_analytics_optimization_report(analytics: dict[str, Any]) -> str:
        f = analytics["filters"]
        s = analytics["summary"]
        io = analytics["token_io"]
        days_label = f"last {f['days']}d" if f["days"] else "all time"
        lines: list[str] = [
            f"# ATC Token I/O & Bottleneck Optimization Brief ({days_label})",
            f"- **Filters**: repo_id={f['repo_id'] or 'all'}, model={f['model'] or 'all'}",
            f"- **Tasks**: {s['total_tasks']} ({s['approved_count']} approved · "
            f"{io['first_pass_approval_rate_pct']}% first-pass approval) · "
            f"{s['total_turns']} turns · {s['total_steps']} steps",
            f"- **Spend & Time**: {s['total_tokens']:,} total tok "
            f"(avg {s['avg_task_tokens']:,}/task) · {s['total_duration_seconds']:.1f}s "
            f"(avg {s['avg_task_duration_seconds']:.1f}s/task)",
            "",
            "## Token I/O Health",
            f"- **Composition**: Input {io['pct_input']}% ({s['input_tokens']:,}) · "
            f"Cache Read {io['pct_cache_read']}% ({s['cache_read_tokens']:,}) · "
            f"Output {io['pct_output']}% ({s['output_tokens']:,}) · "
            f"Thinking {io['pct_thinking']}% ({s['thinking_tokens']:,})",
            f"- **Cache Hit %**: {s['cache_hit_pct']}% · "
            f"**Thinking Share of Output**: {io['thinking_share_of_output_pct']}%",
            f"- **Rework Tax**: {io['rework_pct']}% ({io['rework_tokens']:,} rework tok vs "
            f"{io['first_pass_tokens']:,} first-pass tok)",
            f"- **Same-Turn Duplicate Tool Calls**: {io['duplicate_tool_call_count']} extra "
            f"call(s) (~{io['duplicate_tool_wasted_seconds']:.1f}s wasted)",
        ]
        if analytics.get("by_phase"):
            lines.extend(["", "## By Phase"])
            for p in analytics["by_phase"]:
                lines.append(
                    f"- `{p['kind']}` ({p['turn_count']} turns): {p['total_tokens']:,} tok "
                    f"({p['pct_tokens']}%) · {p['total_duration_seconds']:.1f}s "
                    f"({p['pct_duration']}%)"
                )
        if analytics.get("slowest_tasks"):
            lines.extend(["", "## Slowest Tasks"])
            for t in analytics["slowest_tasks"][:5]:
                lines.append(
                    f"- Task #{t['task_id']} ({t['repo_name']}#{t['issue_number']}, "
                    f"`{t['status']}`, r{t['round']}): {t['total_duration_seconds']:.1f}s · "
                    f"{t['total_tokens']:,} tok"
                )
        if analytics.get("slowest_steps"):
            lines.extend(["", "## Slowest Individual Steps"])
            for st in analytics["slowest_steps"][:8]:
                kind = st["tool_name"] or st["step_type"]
                lines.append(
                    f"- {st['repo_name']}#{st['issue_number']} `{st['turn_kind']}` r{st['round']} "
                    f"`{kind}`: {st['duration_seconds']:.2f}s ({st['total_tokens']:,} tok) — "
                    f"`{st['label'][:80]}`"
                )
        if io.get("top_repeated_tools"):
            lines.extend(["", "## Top Repeated Tool Calls (Same Turn)"])
            for rt in io["top_repeated_tools"][:8]:
                lines.append(
                    f"- `{rt['tool_name']}`: {rt['extra_calls']} extra call(s) across "
                    f"{rt['affected_turns']} turn(s) (~{rt['wasted_duration_seconds']:.1f}s) — "
                    f"`{rt['label'][:80]}`"
                )
        return "\n".join(lines) + "\n"

    # --- KPI & Aggregates ---

    def get_kpi_stats(self) -> dict[str, Any]:
        """Return overall task counts, token totals, cache hit rate, and per-repo breakdown."""
        with self.connect() as conn:
            task_counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_tasks,
                    SUM(CASE WHEN status = 'approved' THEN 1 ELSE 0 END) AS approved_count,
                    SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done_count,
                    SUM(CASE WHEN status = 'needs_human' THEN 1 ELSE 0 END) AS needs_human_count,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed_count,
                    SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_count,
                    SUM(
                        CASE WHEN status IN (
                            'queued', 'implementing', 'reviewing', 'fixing', 'waiting_quota'
                        ) THEN 1 ELSE 0 END
                    ) AS active_count,
                    AVG(CASE WHEN status = 'approved' THEN round END) AS avg_rounds_approved
                FROM tasks
                """
            ).fetchone()

            token_totals = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_turns,
                    COALESCE(SUM(input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(thinking_tokens), 0) AS thinking_tokens,
                    COALESCE(SUM(cache_read_tokens), 0) AS cache_read_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(duration_seconds), 0.0) AS duration_seconds
                FROM turns
                """
            ).fetchone()

            per_repo_rows = conn.execute(
                """
                SELECT
                    r.id AS repo_id,
                    r.name AS repo_name,
                    COUNT(DISTINCT t.id) AS total_tasks,
                    SUM(CASE WHEN t.status = 'approved' THEN 1 ELSE 0 END) AS approved_count,
                    COALESCE(SUM(tu.total_tokens), 0) AS total_tokens
                FROM repos r
                LEFT JOIN tasks t ON t.repo_id = r.id
                LEFT JOIN turns tu ON tu.task_id = t.id
                GROUP BY r.id
                ORDER BY r.id ASC
                """
            ).fetchall()

        inp = int(token_totals["input_tokens"] or 0)
        cache_read = int(token_totals["cache_read_tokens"] or 0)
        cache_denom = inp + cache_read
        cache_hit_pct = round((cache_read / cache_denom) * 100.0, 1) if cache_denom > 0 else 0.0

        return {
            "total_tasks": int(task_counts["total_tasks"] or 0),
            "approved_count": int(task_counts["approved_count"] or 0),
            "done_count": int(task_counts["done_count"] or 0),
            "needs_human_count": int(task_counts["needs_human_count"] or 0),
            "failed_count": int(task_counts["failed_count"] or 0),
            "cancelled_count": int(task_counts["cancelled_count"] or 0),
            "active_count": int(task_counts["active_count"] or 0),
            "avg_rounds_approved": (
                round(float(task_counts["avg_rounds_approved"]), 2)
                if task_counts["avg_rounds_approved"] is not None
                else 0.0
            ),
            "total_turns": int(token_totals["total_turns"] or 0),
            "input_tokens": inp,
            "output_tokens": int(token_totals["output_tokens"] or 0),
            "thinking_tokens": int(token_totals["thinking_tokens"] or 0),
            "cache_read_tokens": cache_read,
            "total_tokens": int(token_totals["total_tokens"] or 0),
            "cache_hit_pct": cache_hit_pct,
            "duration_seconds": round(float(token_totals["duration_seconds"] or 0.0), 1),
            "per_repo": [
                {
                    "repo_id": int(r["repo_id"]),
                    "repo_name": r["repo_name"],
                    "total_tasks": int(r["total_tasks"] or 0),
                    "approved_count": int(r["approved_count"] or 0),
                    "total_tokens": int(r["total_tokens"] or 0),
                }
                for r in per_repo_rows
            ],
        }
