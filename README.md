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
- **Agent Providers (`atc.agents`)**:
  - `agy` — Antigravity CLI with live `agy models` discovery & 5h/weekly quota gating (**primary / battle-tested**).
  - `claude` *(experimental)* — Claude Code CLI (`claude -p`), best-effort wrapper without live quota APIs.
  - `codex` *(experimental)* — OpenAI Codex CLI (`codex exec --json`), best-effort wrapper without live quota APIs.
  - `cursor` *(experimental)* — Cursor CLI (`cursor-agent` / `agent`), headless `stream-json` wrapper with model discovery, timeout/cancel cleanup, and no live quota API.
  - `grok` *(experimental)* — xAI Grok CLI (`grok` / `grok-cli`), headless JSON/NDJSON wrapper with model discovery, timeout/cancel cleanup, and no live quota API.
- **Task Providers (`atc.task_providers`)**: `github` (GitHub Issues & PRs), `azdo` (Azure DevOps Boards & Repos), `local` (`.atc/tasks.json` file queue).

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

## Built-in Workflows & Skills

`atc` bundles generalized [`process-task`](src/atc/skills/process-task/SKILL.md) and [`review`](src/atc/skills/review/SKILL.md) workflows inside the package:

- **Zero-setup unattended defaults**: When `worker_command` and `review_command` are left empty (the default), `atc` embeds the built-in `process-task` and `review` instructions directly into each worker/review prompt alongside mandatory draft-PR and non-edit guardrails.
- **Optional custom slash commands**: Set `worker_command` (e.g., `/process-task`) or `review_command` (e.g., `/review`) in the dashboard Settings to delegate to your own local slash commands/skills instead.
- **Install skills for interactive use**: Export the bundled `SKILL.md` files to your local agent skill directory or project:
  ```bash
  uv run atc install-skills                 # installs to ~/.gemini/config/skills (agy)
  uv run atc install-skills --agent claude  # installs to ~/.claude/skills
  uv run atc install-skills --agent project # installs to ./.agents/skills
  uv run atc install-skills --target /path/to/skills --force
  ```
  Existing files are skipped by default unless `--force` is passed.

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

## Documentation

- [Product Vision & Roadmap](docs/product.md)
- [Architecture](docs/architecture.md)
- [Security Policy & Threat Model](SECURITY.md)
- [Agent Engineering Playbook](AGENTS.md)
- [Contributing & Plugin Guide](docs/contributing.md)

---

## Development Checks

```bash
make test      # runs uv run pytest -n auto -v
make coverage  # runs parallel tests with coverage and enforces 100% diff coverage
make check     # runs lint, parallel tests, and 100% diff coverage
```

---

## License

[MIT](LICENSE) © 2026 Bart Schuijt
