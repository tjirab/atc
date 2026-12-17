# atc (Agent Task Coordinator)

`atc` is an extensible multi-agent, multi-provider task automation coordinator with quota gating, isolated worktree execution, independent code review loops, and a live localhost web dashboard.

## Architecture

- **Agent Providers (`atc.agents`)**: Pluggable execution backends implementing `AgentProvider` (built-in: `agy`).
- **Task Providers (`atc.providers`)**: Pluggable issue/PR backends implementing `TaskProvider` (built-in: `github`).
- **Coordinator (`atc.coordinator`)**: Round-robin multi-repo scheduler with 5-hour/weekly quota gating, graceful draining pause, SSE live telemetry, and SQLite persistence.
