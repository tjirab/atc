# Architecture

`atc` separates **deterministic orchestration** (git, worktrees, checks, PR lifecycle, scheduling, telemetry) from **agent reasoning** (implementation, code review, follow-up chat) and **work tracking** (GitHub, local JSON queue, future AzDO/Jira).

---

## System Overview

```mermaid
flowchart TD
    CLI["cli.py (atc CLI)"] --> App["web.py (FastAPI + Jinja2 + SSE)"]
    App --> UI["templates/ (Dashboard, Task Detail, Analytics)"]
    App --> Coord["coordinator.py (Coordinator Facade)"]
    Coord --> Events["events.py (EventBus)"]
    Coord --> Sched["scheduler.py (Scheduler Loop & Quota)"]
    Coord --> Phases["phases/ (Implement, Review, Fix, Turn Runner)"]
    Coord --> CIGate["ci_gate.py (Remote CI Gating)"]
    Coord --> Followup["followup.py (Follow-up Chat)"]
    CLI --> DB["db.py (SQLite WAL)"]
    DB --> Analytics["analytics.py (Waterfalls, Rollups, Reports)"]
    App --> DB
    Coord --> DB
    Coord --> Workflow["workflow.py (Worktrees, Checks, Merge Prep, Git/PR)"]
    Coord --> Cleanup["worktree_cleanup.py (Merged/Closed/Stale Pruning)"]
    Coord --> Prompts["prompts.py + skills/ + schemas/"]
    Coord --> Progress["progress.py (6-Stage Tracker)"]
    Coord --> Escalation["escalation.py (Diagnostics & CTAs)"]
    Coord --> Agents["agents/ (AgentRegistry)"]
    Coord --> Providers["providers/ (TaskProviderRegistry)"]
    Agents --> Agy["agy.py (Primary)"]
    Agents --> Claude["claude.py (Experimental)"]
    Agents --> Codex["codex.py (Experimental)"]
    Providers --> GH["github.py (gh CLI + git)"]
    Providers --> AzDO["azdo.py (az CLI + git)"]
    Providers --> Local["local.py (.atc/tasks.json)"]
```

---

## Module Map

| Module | Responsibility | Approx. Size |
| :--- | :--- | :--- |
| `src/atc/cli.py` | CLI commands: `serve`, `add-repo`, `edit-repo`, `list-repos`, `list-providers`, `install-skills`, `cleanup-worktrees` | ~380 LOC |
| `src/atc/config.py` | Cross-platform DB paths, `DEFAULT_SETTINGS`, label defaults, package asset paths | ~70 LOC |
| `src/atc/web.py` | FastAPI app, REST endpoints, CSV/JSON/Markdown exports, SSE `/events` stream | ~580 LOC |
| `src/atc/coordinator.py` | Thin `Coordinator` facade: provider resolution, lifecycle, controls, task state machine, delegators | ~915 LOC |
| `src/atc/events.py` | `EventBus` pub/sub ring buffer, `CoordinatorConflictError`, timestamp, step-label, and desktop notification helpers | ~120 LOC |
| `src/atc/scheduler.py` | `Scheduler`: background polling loop, quota gating, model discovery, round-robin task selection | ~325 LOC |
| `src/atc/workers.py` | `WorkerPool`: concurrent worker slots, global/per-repo limits, per-task cancellation, token tracking, per-repo git locks | ~290 LOC |
| `src/atc/ci_gate.py` | `CIGate`: remote CI polling, on-demand check/self-heal, CI and merge-conflict formatting helpers | ~325 LOC |
| `src/atc/followup.py` | `FollowupRunner`: streaming in-task follow-up chat and re-verification queuing | ~350 LOC |
| `src/atc/human_input.py` | `HumanInputHandler`: output artifact resolution (`auto`/`pr`/`plan`), structured user-input pausing/submission, and plan review/approval workflow | ~390 LOC |
| `src/atc/phases/` | Phase runners: `implement.py` (draft PR finalization), `review.py`, `fix.py` (cache-aware resume, merge prep), `turn_runner.py` (retries, step handler, escalation) | ~1,720 LOC |
| `src/atc/workflow.py` | Deterministic worktree provisioning, safe removal, dep sync, merge prep, repo checks, commit/push, PR body formatting | ~1,350 LOC |
| `src/atc/worktree_cleanup.py` | `WorktreeCleaner`: automated/manual pruning of done, merged/closed PR, and stale task worktrees | ~370 LOC |
| `src/atc/sandbox.py` | Optional OS/container sandboxing (`seatbelt`, `bwrap`, `docker`, `podman`), env scrubbing, fail-closed backend resolution | ~500 LOC |
| `src/atc/db.py` | SQLite WAL schema, idempotent column migrations, CRUD, thin analytics delegators | ~1,010 LOC |
| `src/atc/analytics.py` | Step/task waterfalls, token I/O diagnostics, duplicate-tool aggregation, rollups, exports, KPI stats, optimization reports | ~2,710 LOC |
| `src/atc/prompts.py` | Prompt builders for worker, review, fix, and follow-up turns; bundled skill loader | ~490 LOC |
| `src/atc/progress.py` | Canonical 6-stage progress model (`triage → plan → implement → test → review → done`) | ~215 LOC |
| `src/atc/escalation.py` | Error classification, highlight extraction, dashboard CTAs, bounded GitHub comments | ~465 LOC |
| `src/atc/agents/` | `AgentProvider` protocol, `entry_points` registry, `agy`, `claude`, `codex` wrappers | ~900 LOC |
| `src/atc/providers/` | `TaskProvider` protocol, `entry_points` registry, `github`, `azdo`, `local` implementations | ~1,650 LOC |
| `src/atc/schemas/` | JSON schemas (`worker.schema.json`, `review.schema.json`) constraining structured agent outputs | ~85 LOC |
| `src/atc/skills/` | Bundled `process-task` and `review` `SKILL.md` workflows | ~230 LOC |
| `src/atc/templates/` | Server-rendered Jinja2 + vanilla JS dashboard with theme switcher | 5 templates |

---

## Core Design Boundary: Deterministic Python vs. Agent Turns

When `auto_worktree` is enabled (the default), `atc` moves all mechanical git and tracker work out of LLM turns into `src/atc/workflow.py`:

| Owned by Python (`workflow.py` + `coordinator.py`) | Owned by Agent (`agy` / `claude` / `codex`) |
| :--- | :--- |
| Issue fetching (`get_item`) & branch slug derivation | Reading relevant code and planning the change |
| Worktree provisioning (`provision_worktree`) & dep sync (`bootstrap_worktree_deps`) | Implementing minimal edits & tests inside the worktree |
| Staging, committing, and pushing (`commit_and_push_worktree`) | Resolving merge conflict markers when `MERGE_HEAD` is active |
| Base-branch merge preparation (`prepare_base_merge`) | Returning structured JSON (`worker.schema.json` / `review.schema.json`) |
| Pre-review automated checks (`run_repo_checks`) | Objective 4-pillar code review against pre-fetched PR & delta diff |
| Draft PR creation, template checklist extraction, verification body refresh | Answering in-task follow-up chat messages |
| Remote CI polling (`get_review_checks`), promotion to ready, follow-up issue creation | Fixing blocking review findings or CI failures |

---

## Task Lifecycle & State Machine

```mermaid
stateDiagram-v2
    [*] --> queued
    queued --> implementing: pickup (quota ready)
    queued --> waiting_quota: quota below threshold
    implementing --> waiting_quota: quota exhausted mid-turn
    waiting_quota --> implementing: quota reset
    implementing --> awaiting_input: ambiguous task (needs_input)
    implementing --> awaiting_approval: plan artifact ready (plan_ready)
    awaiting_input --> queued: user submits answers
    awaiting_approval --> queued: user approves PR or requests revisions
    awaiting_approval --> done: user approves plan as final
    fixing --> awaiting_input: fix requires user decision
    implementing --> reviewing: draft PR opened / updated
    implementing --> needs_human: blocked / unrecoverable failure
    implementing --> failed: unexpected error
    reviewing --> approved: APPROVE + CI passed (or disabled/none)
    reviewing --> fixing: REQUEST_CHANGES / checks failed / CI failed / merge conflict
    reviewing --> needs_human: rounds exhausted / CI timeout
    fixing --> reviewing: fix pushed
    fixing --> needs_human: blocked / unrecoverable failure
    implementing --> cancelled: user cancel
    reviewing --> cancelled: user cancel
    fixing --> cancelled: user cancel
    needs_human --> fixing: retry with guidance / existing PR or worktree
    needs_human --> queued: retry from scratch
    failed --> queued: retry
    cancelled --> queued: retry
    queued --> done: mark done manually
    needs_human --> done: mark done manually
    failed --> done: mark done manually
    cancelled --> done: mark done manually
```

### Status vs. Phase vs. Progress Stage
- **`status`**: Durable task lifecycle state (`queued`, `implementing`, `reviewing`, `fixing`, `waiting_quota`, `approved`, `done`, `needs_human`, `failed`, `cancelled`).
- **`phase`**: Active coordinator loop phase (`implement`, `review`, `fix`, `done`).
- **`stage`** (`src/atc/progress.py`): 6 canonical UI progress stages inferred from tool calls and task state — `triage`, `plan`, `implement`, `test`, `review`, `done`.

### Key Efficiency & Recovery Mechanisms
- **Delta-diff re-reviews**: Subsequent review rounds pass `git diff <last_reviewed_sha>..HEAD` alongside previous blocking issues instead of re-sending the full PR diff.
- **Cache-aware fresh fix sessions**: `resolve_fix_resume_conv_id` (`src/atc/phases/fix.py`) starts a fresh worker session (with compact issue/file context) when the previous session is older than `fix_resume_max_age_sec` or exceeded `ORCHESTRATOR_FRESH_FIX_CONTEXT_TOKENS` (100k tokens), avoiding expensive cold-cache re-prefills.
- **Automated merge prep**: When a PR has merge conflicts or human guidance asks to sync the base branch, `prepare_base_merge` fetches and initiates the merge before invoking the fix turn; after the agent resolves conflict markers, `atc` verifies zero remaining markers, commits, and pushes.
- **CI check gating & self-heal**: After review approves, `CIGate.wait_for_ci_checks` (`src/atc/ci_gate.py`) polls remote checks before marking the draft PR ready. Failures feed trimmed job logs back into a fix round (subject to `max_rounds`).
- **In-task follow-up chat**: Persisted in `task_messages` and executed by `FollowupRunner` (`src/atc/followup.py`), allowing interactive inspection or follow-up edits inside the existing worktree (with optional `reverify`).
- **Escalations**: `escalate_needs_human` (`src/atc/phases/turn_runner.py`) classifies failures (`escalation.py`), extracts high-signal lines, records dashboard CTAs (`<agent> --resume <conv_id>`, `cd <worktree_dir>`, PR/issue links), and posts a bounded comment to the tracker.

---

## Persistence & Analytics (`src/atc/db.py` + `src/atc/analytics.py`)

SQLite runs in **WAL mode** with short-lived connections (`PRAGMA foreign_keys=ON`). Default location resolves cross-platform (`${XDG_STATE_HOME:-~/.local/state}/atc/atc.db` on POSIX, `%LOCALAPPDATA%\atc\atc.db` on Windows, overridable via `--db` or `ATC_DB`).

### Schema Tables
- `settings`: Key-value runtime configuration merged with `DEFAULT_SETTINGS`.
- `repos`: Registered workspaces, provider lists (`task_providers_json`), agent/review overrides, model/effort/quota settings, label specs, caps, and poll stats.
- `tasks`: One row per issue/task lifecycle including branch, worktree, PR reference, round counters, review checkpoints (`last_reviewed_sha`, `last_review_summary`, `last_review_blocking_json`), escalation text, and timestamps.
- `turns`: One row per worker/review/fix/followup agent execution with token breakdown, duration, model, status, and verdict.
- `turn_steps`: Per-step telemetry (`UNIQUE(turn_id, step_index)`) capturing tool name, label, duration, start offset, and token usage from streaming events.
- `task_messages`: Conversational follow-up chat transcript per task.

Schema upgrades are strictly **additive and idempotent** via `Database._ensure_columns`.

### Telemetry Pipeline
`step_update` NDJSON events → `turn_steps` → `atc.analytics` (`get_task_audit` / `get_analytics`: step waterfalls, token I/O & cache breakdowns, repeated tool detection, slowest steps, per-repo/model aggregates) → CSV/JSON exports (`/api/audit/export`) and Markdown optimization reports (`/api/audit/optimization-report`).

---

## Plugin Extension Contracts

Plugins are discovered via Python `entry_points`:

### Agent Providers (`atc.agents`)
Defined by `AgentProvider` in `src/atc/agents/base.py`:
- `name: str`, `display_name: str`
- `is_available() -> bool`
- `async list_models() -> list[dict[str, str]]`
- `async fetch_quota(quota_group: str) -> QuotaReport | None`
- `async run_turn(request: AgentTurnRequest, on_event: EventCallback | None = None) -> AgentTurnResult`

*Current parity gap*: `claude` and `codex` wrappers are marked `experimental = True` and do not yet implement `add_dirs`, `effort`, per-turn timeout enforcement, live quota APIs, or granular `step_update` streaming.

### Task Providers (`atc.task_providers`)
Defined by `TaskProvider` in `src/atc/providers/base.py`:
- Core protocol: `validate_workspace`, `count_open_reviews`, `list_queued_items`, `get_item`, `transition_item`, `mark_review_ready`, `post_comment`, `init_tags`
- Optional `@runtime_checkable` capability protocols (plus `ReviewContext` `TypedDict`):
  - `DraftReviewProvider` (`create_draft_review`)
  - `ReviewContextProvider` (`get_review_context -> ReviewContext`)
  - `ReviewUpdateProvider` (`update_review`)
  - `FollowupItemProvider` (`create_followup_item`)
  - `CICheckProvider` (`get_review_checks -> CICheckResult`)

`GitHubTaskProvider` and `AzureDevOpsTaskProvider` implement all five capability protocols; `LocalTaskProvider` implements the first four and intentionally omits `CICheckProvider`. Runtime callers in `src/atc/phases/` and `src/atc/ci_gate.py` narrow capabilities with `isinstance(provider, <CapabilityProtocol>)`.

---

## Known Structural Debt & Refactoring Direction

1. **Decompose `src/atc/coordinator.py`** *(completed)*: Extracted into `events.py` (`EventBus`), `scheduler.py` (`Scheduler`), `phases/` (`implement.py`, `review.py`, `fix.py`, `turn_runner.py`), `ci_gate.py` (`CIGate`), and `followup.py` (`FollowupRunner`), keeping `Coordinator` as a thin facade.
2. **Extract analytics from `src/atc/db.py`** *(completed)*: Kept `db.py` focused on schema, migrations, CRUD, and thin delegators; moved waterfall construction, token I/O diagnostics, duplicate-tool aggregation, analytics queries, exports, KPI stats, and Markdown report formatting into `src/atc/analytics.py`.
3. **Formalize `TaskProvider` protocol** *(completed)*: Extracted granular `@runtime_checkable` capability protocols (`DraftReviewProvider`, `ReviewContextProvider`, `ReviewUpdateProvider`, `FollowupItemProvider`, `CICheckProvider`) and `ReviewContext` in `src/atc/providers/base.py`, and replaced duck-typed `getattr`/`callable` checks across `phases/` and `ci_gate.py` with `isinstance(...)`.
4. **Worktree lifecycle cleanup** *(completed)*: Added safe worktree removal helpers in `workflow.py`, `WorktreeCleaner` in `worktree_cleanup.py`, automatic post-done/post-poll pruning (configurable via `auto_cleanup_worktrees` and `worktree_stale_days`), REST endpoints, dashboard actions, and `atc cleanup-worktrees`.
5. **Parallel multi-task execution** *(completed)*: Replaced the single `active_task_id` constraint with `WorkerPool` (`src/atc/workers.py`), configurable global and per-repo concurrency caps (`max_concurrent_tasks`), single-flight/lock-coordinated quota gating, per-task cancellation, and multi-worker dashboard/SSE tracking.
