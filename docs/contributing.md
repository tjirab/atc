# Contributing & Plugin Guide

Thank you for contributing to `atc`. This guide covers local development, quality expectations, and how to extend `atc` with new agent or task provider plugins.

---

## Local Development Setup

### Prerequisites
- Python `>=3.11`
- [`uv`](https://docs.astral.sh/uv/)
- `git`
- Optional for live integration: `gh` (GitHub CLI), `agy` (Antigravity CLI), `claude`, `codex`, `cursor-agent`, or `grok`

### Install & Run
```bash
git clone https://github.com/tjirab/atc.git
cd atc
uv sync --group dev

# Run lint, parallel tests, and 100% diff coverage
make check

# Start the localhost dashboard and coordinator daemon
uv run atc serve
```

---

## Development Workflow

1. **Use an isolated git worktree** off `origin/main` so concurrent tasks never collide:
   ```bash
   git fetch origin main
   git worktree add -b feat/my-change ../agent-worktrees/atc-feat-my-change origin/main
   ```
2. **Keep changes modular**: Do not grow `src/atc/coordinator.py` or `src/atc/db.py` with new features — place new logic in cohesive helper modules (see [architecture.md](architecture.md)).
3. **Write thorough tests**: Target **100% diff test coverage** for all new and modified code paths, including edge cases and error handling.
4. **Run security self-checks**: Follow the mandatory invariants in [../SECURITY.md](../SECURITY.md) (no `shell=True`, parameterized SQL, `escHtml()` + `http(s)://` URL checks, bounded paths/symlinks, zero leaked secrets).
5. **Run verification**:
   ```bash
   make test      # uv run pytest -n auto -v
   make coverage  # parallel tests + coverage + 100% diff coverage
   make check     # uv run ruff check . && make coverage
   ```
6. **Commit & open a PR**: Use conventional commits (`<type>(<scope>): <summary>`), fill out `.github/pull_request_template.md`, and leave the PR open for human review (never merge directly to `main`).

If you use AI coding agents on this repo, point them at [../AGENTS.md](../AGENTS.md).

---

## Writing an Agent Provider Plugin (`atc.agents`)

Agent providers execute worker, review, fix, and follow-up turns behind the `AgentProvider` protocol in `src/atc/agents/base.py`.

1. **Implement `AgentProvider`**:
   - `name: str` — unique plugin slug (e.g., `"cursor"`, `"grok"`)
   - `display_name: str` — human-readable label
   - `experimental: bool` — optional flag displayed in the CLI and dashboard
   - `def is_available(self) -> bool` — check whether the CLI/SDK is installed
   - `async def list_models(self) -> list[dict[str, str]]` — return `[{'id': ..., 'label': ...}]`
   - `async def fetch_quota(self, quota_group: str) -> QuotaReport | None` — return `None` if no quota API exists
   - `async def run_turn(self, request: AgentTurnRequest, on_event: EventCallback | None = None) -> AgentTurnResult`

2. **Handle subprocesses cleanly**:
   - Use `asyncio.create_subprocess_exec` with argument lists (never `shell=True`).
   - Pass `**subprocess_session_kwargs()` and call `await terminate_process_group(proc)` on `asyncio.CancelledError` or timeout.
   - Emit `init`, `step_update` (when supported), and `result` events to `on_event` so live telemetry and waterfalls work.
   - Extract structured JSON matching `request.schema_path` and populate `TokenUsage` + `is_quota_error`.

3. **Register via entry point** in `pyproject.toml`:
   ```toml
   [project.entry-points."atc.agents"]
   my_agent = "my_pkg.agent:MyAgentProvider"
   ```

4. **Test**: Add unit tests covering availability detection, model listing, command construction, stream/JSON parsing, quota error detection, cancellation cleanup, and error paths.

---

## Writing a Task Provider Plugin (`atc.task_providers`)

Task providers connect `atc` to issue trackers and pull/merge request systems behind `TaskProvider` in `src/atc/providers/base.py`.

1. **Implement core `TaskProvider` methods**:
   - `name: str`, `display_name: str`
   - `async def validate_workspace(self, path: str | Path) -> Path`
   - `async def count_open_reviews(self, workspace: Path) -> int`
   - `async def list_queued_items(self, workspace: Path, queue_filter: str, limit: int = 20) -> list[WorkItem]`
   - `async def get_item(self, workspace: Path, item_id: str) -> WorkItem`
   - `async def transition_item(self, workspace: Path, item_id: str, remove_tag: str | None, add_tag: str | None) -> None`
   - `async def mark_review_ready(self, workspace: Path, review_id: str) -> None`
   - `async def post_comment(self, workspace: Path, target_kind: str, target_id: str, body: str) -> None`
   - `async def init_tags(self, workspace: Path, tags: dict[str, tuple[str, str]]) -> None`

2. **Implement optional capability protocols** defined in `src/atc/providers/base.py` as supported by your backend (`phases/` and `ci_gate.py` check them via `isinstance(...)`, so partial providers only implement what they support):
   - `DraftReviewProvider`: `async def create_draft_review(self, workspace: Path, *, branch: str, base_branch: str, title: str, body: str) -> tuple[int, str]`
   - `ReviewContextProvider`: `async def get_review_context(self, workspace: Path, review_id: str, *, max_diff_chars: int = 50_000) -> ReviewContext`
   - `ReviewUpdateProvider`: `async def update_review(self, workspace: Path, review_id: str, *, title: str | None = None, body: str | None = None) -> None`
   - `FollowupItemProvider`: `async def create_followup_item(self, workspace: Path, *, title: str, body: str, labels: list[str] | None = None, excluded_labels: set[str] | None = None) -> str`
   - `CICheckProvider`: `async def get_review_checks(self, workspace: Path, review_id: str, *, expected_sha: str = "", include_failure_logs: bool = False) -> CICheckResult`

   Ensure `create_followup_item` always strips `excluded_labels` so automated queues never self-feed.

3. **Register via entry point** in `pyproject.toml`:
   ```toml
   [project.entry-points."atc.task_providers"]
   my_provider = "my_pkg.provider:MyTaskProvider"
   ```

4. **Test**: Cover workspace validation, item listing/filtering, tag transitions, draft review creation/idempotency, CI status parsing, excluded-label stripping, and CLI/API failure handling.

---

## Documentation

User- and developer-facing docs live in `docs/` and are indexed in `mkdocs.yml`, while repository governance and agent playbooks (`SECURITY.md`, `AGENTS.md`) live at the repository root. Update relevant docs whenever you change CLI flags, settings, schemas, providers, or security behavior.
