<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/atc.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/atc-light.svg">
    <img src="assets/atc-light.svg" alt="atc logo" width="160">
  </picture>
</p>

# Agent Task Coordinator (`atc`)

An extensible multi-agent, multi-provider task automation daemon and localhost dashboard.

`atc` coordinates multiple local repositories against shared agent quotas, picks up queued work items, runs isolated implementation and independent code-review loops, tracks exact token spend and step-level duration, and lets you monitor or audit everything from `http://127.0.0.1:8787`.

---

## Quickstart

### 1. Install
```bash
git clone https://github.com/<owner>/atc.git
cd atc
uv sync --group dev
```

Or install globally as a CLI tool:
```bash
uv tool install .
```

### 2. Register or edit repositories
```bash
uv run atc add-repo ~/code/my-app
uv run atc add-repo ~/code/my-lib --provider github --provider local --worker-model claude-opus-5-5-high
uv run atc edit-repo 1 --worker-model gemini-4-neon-high --quota-group "Gemini Models"
uv run atc list-repos
uv run atc list-providers
```

Built-in plugins:
- **Agent Providers (`atc.agents`)**: `agy` (Antigravity CLI + live `agy models` & quota), `claude` (Claude Code CLI), `codex` (OpenAI Codex CLI).
- **Task Providers (`atc.task_providers`)**: `github` (GitHub Issues & PRs), `local` (`.atc/tasks.json` file queue).

Every registered repository can also be edited live in the dashboard (**Edit** on any repository card) to enable/disable multiple task providers, switch worker/review agents, or set per-repo model, effort, and quota-group overrides.

### 3. Start the dashboard & coordinator
```bash
uv run atc serve
# Opens on http://127.0.0.1:8787 (pass --autostart to begin polling immediately)
```

State is stored in SQLite (WAL mode) at:
- macOS / Linux: `${XDG_STATE_HOME:-~/.local/state}/atc/atc.db`
- Windows: `%LOCALAPPDATA%\atc\atc.db`
- Override anywhere via `--db` or `ATC_DB`.

---

## Extensibility: Plugins & Entry Points

`atc` separates orchestration (`Coordinator`) from execution (`AgentProvider`) and work tracking (`TaskProvider`), discovering plugins via Python `entry_points`:

### Adding an Agent Provider (`atc.agents`)
Implement `atc.agents.base.AgentProvider`:
- `name: str` and `display_name: str`
- `def is_available(self) -> bool`
- `async def list_models(self) -> list[dict[str, str]]`
- `async def fetch_quota(self, quota_group: str) -> QuotaReport | None` (return `None` if the backend has no quota API)
- `async def run_turn(self, request: AgentTurnRequest, on_event: EventCallback | None = None) -> AgentTurnResult`

Register it in your package's `pyproject.toml`:
```toml
[project.entry-points."atc.agents"]
my_agent = "my_pkg.agent:MyAgentProvider"
```

### Adding a Task Provider (`atc.task_providers`)
Implement `atc.providers.base.TaskProvider` (`validate_workspace`, `count_open_reviews`, `list_queued_items`, `get_item`, `transition_item`, `mark_review_ready`, `post_comment`, `init_tags`) and register it under `[project.entry-points."atc.task_providers"]`.

Each repository can specify multiple `task_providers`, its worker `agent_provider`, and an optional distinct `review_agent_provider` (e.g., implement with one agent and review with another).

---

## Development Checks

```bash
make check   # runs uv run ruff check . and uv run pytest -v
```
