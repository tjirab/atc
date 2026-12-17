"""SQLite persistence layer (WAL mode) for atc with legacy schema migration."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from atc.config import DEFAULT_SETTINGS

RESUMABLE_STATUSES = ("implementing", "reviewing", "fixing", "waiting_quota")
ACTIVE_TASK_STATUSES = ("queued", "implementing", "reviewing", "fixing", "waiting_quota")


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
                    error_message TEXT NOT NULL DEFAULT '',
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
                """
            )
            self._ensure_columns(conn)
            for key, value in DEFAULT_SETTINGS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                    (key, value),
                )

    def _ensure_columns(self, conn: sqlite3.Connection) -> None:
        """Idempotently add extensibility columns when upgrading an agy-runner DB."""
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
            ],
            "tasks": [
                ("source_provider", "TEXT NOT NULL DEFAULT 'github'"),
            ],
            "turns": [
                ("agent_provider", "TEXT NOT NULL DEFAULT 'agy'"),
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
    ) -> dict[str, Any]:
        """Insert a repository and return its row."""
        now = utc_now_iso()
        providers = self._normalize_task_providers(task_providers, fallback=task_provider)
        primary_provider = providers[0]
        providers_json = json.dumps(providers)
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO repos (
                    name, path, enabled, task_provider, task_providers_json,
                    agent_provider, review_agent_provider,
                    worker_model, review_model, worker_effort, review_effort, quota_group,
                    queue_label, in_progress_label, pr_open_label, needs_human_label,
                    max_rounds, max_open_prs, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
        }
        if "task_providers" in fields and fields["task_providers"] is not None:
            providers = self._normalize_task_providers(fields.pop("task_providers"))
            fields["task_provider"] = providers[0]
            fields["task_providers_json"] = json.dumps(providers)
        elif "task_provider" in fields and fields["task_provider"] is not None:
            fields["task_providers_json"] = json.dumps([str(fields["task_provider"])])

        updates: list[str] = []
        params: list[Any] = []
        for key, value in fields.items():
            if key not in allowed or value is None:
                continue
            if key == "enabled":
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
        round_num: int = 1,
        max_rounds: int = 3,
    ) -> dict[str, Any]:
        """Insert a task row and return the enriched task dict."""
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO tasks (
                    repo_id, source_provider, issue_number, issue_title, issue_url,
                    status, phase, round, max_rounds, started_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    repo_id,
                    source_provider,
                    issue_number,
                    issue_title,
                    issue_url,
                    status,
                    phase,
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
        return item

    def update_task(self, task_id: int, **fields: Any) -> dict[str, Any] | None:
        """Update allowed fields on a task."""
        allowed = {
            "issue_title",
            "issue_url",
            "status",
            "phase",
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
            "error_message",
            "finished_at",
        }
        updates: list[str] = ["updated_at = ?"]
        params: list[Any] = [utc_now_iso()]

        if "blocking_issues" in fields:
            fields["blocking_issues_json"] = json.dumps(fields.pop("blocking_issues"))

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
                    duration_seconds, input_tokens, output_tokens, thinking_tokens,
                    cache_read_tokens, total_tokens, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(turn_id, step_index) DO UPDATE SET
                    step_type = excluded.step_type,
                    tool_name = excluded.tool_name,
                    label = excluded.label,
                    state = excluded.state,
                    duration_seconds = excluded.duration_seconds,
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

            enriched = {
                **turn,
                "model_label": model_label,
                "steps": t_steps,
                "pct_tokens": self._pct(float(t_tok), float(total_tokens)),
                "pct_duration": self._pct(t_dur, total_duration),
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
                },
            )
            sb["step_count"] += 1
            sb["total_tokens"] += int(st.get("total_tokens") or 0)
            sb["thinking_tokens"] += int(st.get("thinking_tokens") or 0)
            sb["total_duration_seconds"] += float(st.get("duration_seconds") or 0.0)

        by_step_type = sorted(
            [
                {
                    **sb,
                    "total_duration_seconds": round(sb["total_duration_seconds"], 2),
                    "pct_tokens": self._pct(float(sb["total_tokens"]), float(step_total_tok)),
                    "pct_duration": self._pct(sb["total_duration_seconds"], step_total_dur),
                }
                for sb in step_acc.values()
            ],
            key=lambda x: (x["total_duration_seconds"], x["total_tokens"]),
            reverse=True,
        )

        return {
            "task": task,
            "turns": enriched_turns,
            "by_phase": by_phase,
            "by_step_type": by_step_type,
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
                    COUNT(tu.id) AS total_turns,
                    COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(tu.output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(tu.thinking_tokens), 0) AS thinking_tokens,
                    COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
                    COALESCE(SUM(tu.total_tokens), 0) AS total_tokens,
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
        total_tokens = int(summary_row["total_tokens"] or 0)
        total_duration = float(summary_row["total_duration_seconds"] or 0.0)
        inp = int(summary_row["input_tokens"] or 0)
        cache_read = int(summary_row["cache_read_tokens"] or 0)
        cache_denom = inp + cache_read

        step_sum_tok = sum(int(r["total_tokens"] or 0) for r in step_type_rows)
        step_sum_dur = sum(float(r["total_duration_seconds"] or 0.0) for r in step_type_rows)

        return {
            "filters": {"repo_id": repo_id, "model": model or "", "days": days or 0},
            "available_models": [str(r["model_label"]) for r in model_rows],
            "summary": {
                "total_tasks": total_tasks,
                "approved_count": int(summary_row["approved_count"] or 0),
                "total_turns": int(summary_row["total_turns"] or 0),
                "total_steps": int(step_count_row["total_steps"] or 0),
                "input_tokens": inp,
                "output_tokens": int(summary_row["output_tokens"] or 0),
                "thinking_tokens": int(summary_row["thinking_tokens"] or 0),
                "cache_read_tokens": cache_read,
                "total_tokens": total_tokens,
                "cache_hit_pct": round((cache_read / cache_denom) * 100.0, 1)
                if cache_denom > 0
                else 0.0,
                "total_duration_seconds": round(total_duration, 1),
                "avg_task_tokens": round(total_tokens / total_tasks) if total_tasks > 0 else 0,
                "avg_task_duration_seconds": round(total_duration / total_tasks, 1)
                if total_tasks > 0
                else 0.0,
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
                {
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
                for r in heaviest_task_rows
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

    # --- KPI & Aggregates ---

    def get_kpi_stats(self) -> dict[str, Any]:
        """Return overall task counts, token totals, cache hit rate, and per-repo breakdown."""
        with self.connect() as conn:
            task_counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_tasks,
                    SUM(CASE WHEN status = 'approved' THEN 1 ELSE 0 END) AS approved_count,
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
