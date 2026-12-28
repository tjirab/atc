"""SQLite persistence layer (WAL mode) for atc with legacy schema migration."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from atc.analytics import (
    NON_DUPLICATE_TOOLS as NON_DUPLICATE_TOOLS,
)
from atc.analytics import (
    build_optimization_report as _build_optimization_report,
)
from atc.analytics import (
    classify_step_category as _classify_step_category,
)
from atc.analytics import (
    compare_analytics as _compare_analytics,
)
from atc.analytics import (
    export_audit_rows as _export_audit_rows,
)
from atc.analytics import (
    get_analytics as _get_analytics,
)
from atc.analytics import (
    get_kpi_stats as _get_kpi_stats,
)
from atc.analytics import (
    get_task_audit as _get_task_audit,
)
from atc.analytics import (
    parse_iso_ts as _parse_iso_ts,
)
from atc.config import DEFAULT_SETTINGS
from atc.escalation import analyze_escalation
from atc.progress import build_task_progress

RESUMABLE_STATUSES = ("implementing", "reviewing", "fixing", "waiting_quota")
ACTIVE_TASK_STATUSES = ("queued", "implementing", "reviewing", "fixing", "waiting_quota")
AWAITING_HUMAN_STATUSES = ("awaiting_input", "awaiting_approval")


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
                    artifact_mode TEXT NOT NULL DEFAULT '',
                    sandbox_mode TEXT NOT NULL DEFAULT '',
                    sandbox_network TEXT NOT NULL DEFAULT '',
                    sandbox_image TEXT NOT NULL DEFAULT '',
                    queue_label TEXT NOT NULL DEFAULT 'auto-ready',
                    in_progress_label TEXT NOT NULL DEFAULT 'auto-in-progress',
                    pr_open_label TEXT NOT NULL DEFAULT 'auto-pr-open',
                    needs_human_label TEXT NOT NULL DEFAULT 'auto-needs-human',
                    max_rounds INTEGER NOT NULL DEFAULT 3,
                    max_open_prs INTEGER NOT NULL DEFAULT 5,
                    max_concurrent_tasks INTEGER NOT NULL DEFAULT 1,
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
                    artifact_mode TEXT NOT NULL DEFAULT '',
                    artifact_type TEXT NOT NULL DEFAULT '',
                    plan_markdown TEXT NOT NULL DEFAULT '',
                    plan_status TEXT NOT NULL DEFAULT '',
                    pending_questions_json TEXT NOT NULL DEFAULT '[]',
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
                ("artifact_mode", "TEXT NOT NULL DEFAULT ''"),
                ("sandbox_mode", "TEXT NOT NULL DEFAULT ''"),
                ("sandbox_network", "TEXT NOT NULL DEFAULT ''"),
                ("sandbox_image", "TEXT NOT NULL DEFAULT ''"),
                ("max_concurrent_tasks", "INTEGER NOT NULL DEFAULT 1"),
            ],
            "tasks": [
                ("source_provider", "TEXT NOT NULL DEFAULT 'github'"),
                ("human_guidance", "TEXT NOT NULL DEFAULT ''"),
                ("stage", "TEXT NOT NULL DEFAULT ''"),
                ("last_review_summary", "TEXT NOT NULL DEFAULT ''"),
                ("last_review_blocking_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("last_reviewed_sha", "TEXT NOT NULL DEFAULT ''"),
                ("artifact_mode", "TEXT NOT NULL DEFAULT ''"),
                ("artifact_type", "TEXT NOT NULL DEFAULT ''"),
                ("plan_markdown", "TEXT NOT NULL DEFAULT ''"),
                ("plan_status", "TEXT NOT NULL DEFAULT ''"),
                ("pending_questions_json", "TEXT NOT NULL DEFAULT '[]'"),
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
        artifact_mode: str = "",
        sandbox_mode: str = "",
        sandbox_network: str = "",
        sandbox_image: str = "",
        queue_label: str = "auto-ready",
        in_progress_label: str = "auto-in-progress",
        pr_open_label: str = "auto-pr-open",
        needs_human_label: str = "auto-needs-human",
        max_rounds: int = 3,
        max_open_prs: int = 5,
        max_concurrent_tasks: int = 1,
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
                    artifact_mode, sandbox_mode, sandbox_network, sandbox_image,
                    queue_label, in_progress_label, pr_open_label, needs_human_label,
                    max_rounds, max_open_prs, max_concurrent_tasks, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    artifact_mode,
                    sandbox_mode,
                    sandbox_network,
                    sandbox_image,
                    queue_label,
                    in_progress_label,
                    pr_open_label,
                    needs_human_label,
                    max_rounds,
                    max_open_prs,
                    max(1, int(max_concurrent_tasks)),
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
            "artifact_mode",
            "sandbox_mode",
            "sandbox_network",
            "sandbox_image",
            "queue_label",
            "in_progress_label",
            "pr_open_label",
            "needs_human_label",
            "max_rounds",
            "max_open_prs",
            "max_concurrent_tasks",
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
            elif key == "max_concurrent_tasks":
                value = max(1, int(value))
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
        artifact_mode: str = "",
        artifact_type: str = "",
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
                    status, phase, stage, round, max_rounds, artifact_mode, artifact_type,
                    started_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    artifact_mode,
                    artifact_type,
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
        try:
            parsed_questions = json.loads(item.get("pending_questions_json") or "[]")
            item["pending_questions"] = (
                parsed_questions if isinstance(parsed_questions, list) else []
            )
        except json.JSONDecodeError:
            item["pending_questions"] = []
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
            "artifact_mode",
            "artifact_type",
            "plan_markdown",
            "plan_status",
            "pending_questions_json",
            "finished_at",
        }
        updates: list[str] = ["updated_at = ?"]
        params: list[Any] = [utc_now_iso()]

        if "blocking_issues" in fields:
            fields["blocking_issues_json"] = json.dumps(fields.pop("blocking_issues"))
        if "last_review_blocking" in fields:
            fields["last_review_blocking_json"] = json.dumps(fields.pop("last_review_blocking"))
        if "pending_questions" in fields:
            fields["pending_questions_json"] = json.dumps(fields.pop("pending_questions"))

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

    def find_resumable_task(
        self,
        *,
        exclude_task_ids: Collection[int] = (),
        exclude_repo_ids: Collection[int] = (),
    ) -> dict[str, Any] | None:
        """Return the oldest unfinished in-flight task belonging to an enabled repo."""
        placeholders = ",".join("?" for _ in RESUMABLE_STATUSES)
        clauses = ["r.enabled = 1", f"t.status IN ({placeholders})"]
        params: list[Any] = list(RESUMABLE_STATUSES)
        if exclude_task_ids:
            excl_t = ",".join("?" for _ in exclude_task_ids)
            clauses.append(f"t.id NOT IN ({excl_t})")
            params.extend(int(tid) for tid in exclude_task_ids)
        if exclude_repo_ids:
            excl_r = ",".join("?" for _ in exclude_repo_ids)
            clauses.append(f"t.repo_id NOT IN ({excl_r})")
            params.extend(int(rid) for rid in exclude_repo_ids)
        with self.connect() as conn:
            row = conn.execute(
                f"""
                SELECT t.id
                FROM tasks t
                JOIN repos r ON r.id = t.repo_id
                WHERE {' AND '.join(clauses)}
                ORDER BY t.id ASC
                LIMIT 1
                """,
                params,
            ).fetchone()
        return self.get_task(int(row["id"])) if row else None

    def find_queued_task(
        self,
        *,
        exclude_task_ids: Collection[int] = (),
        exclude_repo_ids: Collection[int] = (),
    ) -> dict[str, Any] | None:
        """Return the oldest manually queued task belonging to an enabled repo."""
        clauses = ["r.enabled = 1", "t.status = 'queued'"]
        params: list[Any] = []
        if exclude_task_ids:
            excl_t = ",".join("?" for _ in exclude_task_ids)
            clauses.append(f"t.id NOT IN ({excl_t})")
            params.extend(int(tid) for tid in exclude_task_ids)
        if exclude_repo_ids:
            excl_r = ",".join("?" for _ in exclude_repo_ids)
            clauses.append(f"t.repo_id NOT IN ({excl_r})")
            params.extend(int(rid) for rid in exclude_repo_ids)
        with self.connect() as conn:
            row = conn.execute(
                f"""
                SELECT t.id
                FROM tasks t
                JOIN repos r ON r.id = t.repo_id
                WHERE {' AND '.join(clauses)}
                ORDER BY t.id ASC
                LIMIT 1
                """,
                params,
            ).fetchone()
        return self.get_task(int(row["id"])) if row else None

    def has_active_task_for_issue(self, repo_id: int, issue_number: int) -> bool:
        """Return True if an active, queued, or awaiting-human task exists for this issue."""
        open_statuses = (*ACTIVE_TASK_STATUSES, *AWAITING_HUMAN_STATUSES)
        placeholders = ",".join("?" for _ in open_statuses)
        with self.connect() as conn:
            row = conn.execute(
                f"""
                SELECT 1
                FROM tasks
                WHERE repo_id = ? AND issue_number = ? AND status IN ({placeholders})
                LIMIT 1
                """,
                (repo_id, issue_number, *open_statuses),
            ).fetchone()
        return row is not None

    def list_tasks_with_worktrees(self, *, repo_id: int | None = None) -> list[dict[str, Any]]:
        """Return tasks that record a non-empty `worktree_dir`, ordered oldest-first."""
        clauses = ["t.worktree_dir != ''"]
        params: list[Any] = []
        if repo_id is not None:
            clauses.append("t.repo_id = ?")
            params.append(repo_id)
        where = f"WHERE {' AND '.join(clauses)}"
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    t.*,
                    r.name AS repo_name,
                    r.path AS repo_path,
                    r.task_provider AS task_provider,
                    r.agent_provider AS agent_provider,
                    r.review_agent_provider AS review_agent_provider
                FROM tasks t
                JOIN repos r ON r.id = t.repo_id
                {where}
                ORDER BY t.id ASC
                """,
                params,
            ).fetchall()
        return [self._decode_task_row(row) for row in rows]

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

    # --- Analytics, Audit & Reports (delegated to atc.analytics) ---

    @staticmethod
    def _parse_iso_ts(ts: str | None) -> datetime | None:
        return _parse_iso_ts(ts)

    @staticmethod
    def _classify_step_category(step_type: str, tool_name: str, state: str) -> str:
        return _classify_step_category(step_type, tool_name, state)

    def get_task_audit(self, task_id: int) -> dict[str, Any] | None:
        """Return complete spend & duration audit breakdown for a single task."""
        return _get_task_audit(self, task_id)

    def get_analytics(
        self,
        *,
        repo_id: int | None = None,
        model: str | None = None,
        days: int | None = 30,
    ) -> dict[str, Any]:
        """Return multi-dimensional spend & duration analytics."""
        return _get_analytics(
            self,
            repo_id=repo_id,
            model=model,
            days=days,
            now=datetime.now(UTC),
        )

    def compare_analytics(
        self,
        *,
        dimension: str = "window",
        left: str | None = None,
        right: str | None = None,
        repo_id: int | None = None,
        model: str | None = None,
        days: int | None = 30,
    ) -> dict[str, Any]:
        """Compare two analytics slices across time windows, models, or repositories."""
        return _compare_analytics(
            self,
            dimension=dimension,
            left=left,
            right=right,
            repo_id=repo_id,
            model=model,
            days=days,
        )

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
        return _export_audit_rows(
            self,
            scope=scope,
            repo_id=repo_id,
            model=model,
            days=days,
            task_id=task_id,
        )

    def build_optimization_report(
        self,
        *,
        repo_id: int | None = None,
        model: str | None = None,
        days: int | None = 30,
        task_id: int | None = None,
    ) -> str | None:
        """Render a concise Markdown optimization brief for a single task or analytics window."""
        return _build_optimization_report(
            self,
            repo_id=repo_id,
            model=model,
            days=days,
            task_id=task_id,
        )

    def get_kpi_stats(self) -> dict[str, Any]:
        """Return overall task counts, token totals, cache hit rate, and per-repo breakdown."""
        return _get_kpi_stats(self)
