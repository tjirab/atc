# atc (Agent Task Coordinator)

`atc` is an extensible multi-agent, multi-provider task automation coordinator with quota gating, isolated worktree execution, independent code review loops, execution waterfall & token I/O diagnostics, and a live localhost web dashboard.

## Architecture

- **Agent Providers (`atc.agents`)**: Pluggable execution backends implementing `AgentProvider`:
  - `agy` (primary / battle-tested, with live model discovery & quota gating)
  - `claude` *(experimental)* (best-effort CLI wrapper, no live quota API)
  - `codex` *(experimental)* (best-effort CLI wrapper, no live quota API)
  - `cursor` *(experimental)* (headless CLI wrapper with model discovery, no live quota API)
  - `grok` *(experimental)* (headless CLI wrapper with model discovery, no live quota API)
- **Task Providers (`atc.providers`)**: Pluggable issue/PR backends implementing `TaskProvider`:
  - `github` (GitHub Issues & PRs)
  - `azdo` (Azure DevOps Boards & Repos)
  - `local` (`.atc/tasks.json` local file queue)
- **Coordinator (`atc.coordinator`)**: Round-robin multi-repo scheduler with 5-hour/weekly quota gating, graceful draining pause, SSE live telemetry, execution waterfalls, token I/O analytics, and SQLite persistence.

## Built-in Workflows & Skills

`atc` ships generalized `process-task` and `review` workflows inside `atc.skills`:

- By default (`worker_command` and `review_command` empty), `atc` embeds those built-in workflows directly into unattended worker and review prompts.
- You can override either prompt in dashboard Settings with a custom slash command, or install the bundled skills for interactive use via:
  ```bash
  atc install-skills [--agent agy|claude|project] [--target PATH] [--force]
  ```

## Documentation

- [Product Vision & Roadmap](product.md) — positioning, four pillars, non-goals, capabilities, and roadmap
- [Architecture](architecture.md) — system diagram, deterministic vs. agent boundary, state machine, persistence, and plugin contracts
- [Contributing & Plugin Guide](contributing.md) — local setup, workflow standards, and adding agent/task providers

Repository-root governance & agent references:

- `SECURITY.md` — threat model, security invariants, hardening backlog, and vulnerability reporting
- `AGENTS.md` — operational playbook for AI coding agents working on `atc`

## License

Licensed under the [MIT License](../LICENSE).
