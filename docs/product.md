# Product Vision & Roadmap

> **`atc` is a local-first control plane and efficiency profiler for autonomous software engineering.**

`atc` decouples *where work lives* (GitHub, Azure DevOps, Jira, local queues) from *which agents execute and review it* (Antigravity `agy`, Claude Code, Codex, Cursor, Grok) across multiple repositories — while instrumenting every task down to step waterfalls, token I/O, and rework loops so engineers can spot and eliminate inefficiencies.

---

## Four Core Pillars

1. **N×M×K Connection Hub**
   Mix and match any task provider, worker agent, reviewer agent, and repository from a single CLI and localhost dashboard (for example, implement with one agent/model and run independent review with another).
2. **Deterministic Plumbing, Surgical AI**
   Pure Python (`src/atc/workflow.py`) owns git worktrees, dependency syncing, base-branch merge prep, repository-native checks, commits, pushes, and PR formatting. LLMs spend tokens strictly on reasoning, coding, and code review.
3. **Glass-Box Task Composition & Efficiency Profiling**
   Every task records step-level waterfalls, token I/O and cache-read breakdowns, duplicate-tool detection, and rework-round counts — exported as CSV/JSON or Markdown optimization reports so prompts, skills, models, and repo checks can be tuned with evidence.
4. **Quota-Aware & Human-Gated**
   Round-robin multi-repo scheduling gates execution against shared 5-hour and weekly agent quotas. Pull requests stay in draft until automated review and remote CI checks pass, escalations provide actionable recovery CTAs, and humans always own the final merge.

---

## Target Users & Evolution

| Horizon | Audience & Operating Model |
| :--- | :--- |
| **Today** | **Solo power-user / maintainer** orchestrating personal repositories (and individual day-to-day workstation workflows) from a local daemon (`http://127.0.0.1:8787`). |
| **Future** | **Federated Local teams** — each engineer in a small team runs `atc` locally on their own workstation, sharing version-controlled repository configuration (e.g., `.atc.toml`) and optionally exporting/comparing analytics without operating a multi-tenant cloud server. |

---

## Explicit Non-Goals

`atc` intentionally does **not**:

- Auto-merge pull requests or push directly to default/protected branches (`main`, `master`).
- Operate as a hosted multi-tenant SaaS control plane.
- Replace interactive IDE coding and exploratory pair-programming.
- Orchestrate deployments, releases, or cloud infrastructure.

---

## Current Capabilities Matrix

### Agent Providers (`atc.agents`)

| Provider | Status | Highlights |
| :--- | :--- | :--- |
| `agy` (Antigravity CLI) | **Primary** | Live `agy models` discovery, 5h/weekly quota gating, NDJSON step streaming, session resume, effort & mode controls |
| `claude` (Claude Code CLI) | Experimental | Best-effort `claude -p` wrapper; no live quota API, step streaming, `effort`, `add_dirs`, or per-turn timeout enforcement |
| `codex` (OpenAI Codex CLI) | Experimental | Best-effort `codex exec --json` wrapper; no live quota API, step streaming, `effort`, `add_dirs`, or per-turn timeout enforcement |
| `cursor` (Cursor CLI) | Experimental | Headless `cursor-agent`/`agent -p --output-format stream-json` wrapper with model discovery and timeout/cancel cleanup; no live quota API, `effort`, `add_dirs`, or granular `step_update` streaming |
| `grok` (xAI Grok CLI) | Experimental | Headless `grok`/`grok-cli -p --output-format json` wrapper with model discovery and timeout/cancel cleanup; no live quota API, `add_dirs`, or granular `step_update` streaming |

### Task Providers (`atc.task_providers`)

| Provider | Capabilities |
| :--- | :--- |
| `github` | GitHub Issues & PRs via `gh` CLI + `git`: queue polling, label transitions, draft PR creation/updates, remote CI check gating, merge-conflict detection, anti-self-feeding follow-up issue creation |
| `azdo` | Azure DevOps Boards & Repos via `az` CLI + `git`: work item polling/tag transitions, draft PR creation/updates, policy/status CI check gating, merge-conflict detection, anti-self-feeding follow-up work item creation |
| `local` | File-backed queue at `<workspace>/.atc/tasks.json` for offline or local-only workflows |

### Platform Features

- **Execution & Lifecycle**: Isolated git worktrees, automatic toolchain dependency sync (`uv`, `pnpm`, `npm`, `go`, `cargo`), repo-native pre-review checks, deterministic base-branch merge prep, draft-to-ready promotion gated on automated review and remote CI checks.
- **Efficiency & Rework Reduction**: Delta-diff follow-up reviews (`last_reviewed_sha`), cache-aware fresh fix sessions (`fix_resume_max_age_sec`), pre-fetched PR/issue/check context, structured JSON outputs (`worker.schema.json`, `review.schema.json`).
- **Observability & Control**: Live SSE dashboard, light/dark/system theme, 6-stage canonical progress bar (`triage → plan → implement → test → review → done`), in-task follow-up chat, on-demand CI self-heal, manual mark-done, structured escalation diagnostics with CLI resume/worktree CTAs, execution waterfalls, token I/O diagnostics, CSV/JSON exports, and Markdown optimization reports.
- **Built-in Skills**: Bundled `process-task` and `review` workflows (`src/atc/skills/`) usable unattended or exported via `atc install-skills`.

---

## Prioritized Roadmap

1. **Security Hardening** — Fix stored XSS in `src/atc/templates/index.html`, add localhost `Host`/`Origin` validation against DNS rebinding and cross-tab CSRF, gate non-loopback `--host` binding behind explicit auth, redact secrets from outbound escalation comments, enforce `0600` DB file permissions, and scrub sensitive ambient cloud env vars in child processes (see [SECURITY.md](../SECURITY.md)).
2. **Core Modular Refactoring** *(completed)* — Decomposed `coordinator.py` and `db.py` into cohesive submodules, and formalized extended `TaskProvider` capabilities as `@runtime_checkable` protocols in `src/atc/providers/base.py` (see [architecture.md](architecture.md)).
3. **Parallel Multi-Repo / Multi-Task Execution & Worktree Lifecycle** — Move beyond a single active task to concurrent isolated workers across repositories, paired with automated post-merge and stale worktree cleanup.
4. **Agent Provider Expansion** — Bring `claude`, `codex`, `cursor`, and `grok` to full parity (graduating them from experimental).
5. **Task Provider Expansion** — Add **Jira** task provider (**Azure DevOps (`azdo`)** shipped).
6. **GUI & Analytics Evolution** — Deeper task-composition profiling, cross-run trend comparisons, bottleneck insights, and richer dashboard ergonomics.
7. **Sandboxed Execution & Federated Local Teams** — Optional container/OS-level sandboxing per worktree (`src/atc/sandbox.py`: `seatbelt`, `bwrap`, `docker`, `podman` shipped as opt-in) and version-controlled per-repository configuration (`.atc.toml`).
