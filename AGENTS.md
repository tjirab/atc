# AGENTS.md — Playbook for AI Coding Agents

Operational guidelines for AI coding agents working on `atc`. Read the deeper context as needed:
- [docs/product.md](docs/product.md) — product vision, pillars, non-goals, roadmap
- [docs/architecture.md](docs/architecture.md) — module map, state machine, plugin contracts, refactoring direction
- [SECURITY.md](SECURITY.md) — threat model, security invariants, hardening backlog
- [docs/contributing.md](docs/contributing.md) — setup and plugin authoring guides

---

## Repository Map

```text
src/atc/
  cli.py           # CLI entrypoints (serve, add-repo, edit-repo, list-repos, list-providers, install-skills, cleanup-worktrees)
  config.py        # OS paths, DEFAULT_SETTINGS, label specs
  web.py           # FastAPI routes, exports, SSE stream
  coordinator.py   # Thin Coordinator facade (provider resolution, controls, task state machine)
  events.py        # EventBus, CoordinatorConflictError, timestamps, step labels, desktop notify
  scheduler.py     # Scheduler loop, quota gating, model discovery, round-robin pickup
  ci_gate.py       # CIGate remote CI polling, self-heal, CI/conflict formatting helpers
  followup.py      # FollowupRunner streaming chat and re-verify queuing
  phases/          # Phase runners: implement.py, review.py, fix.py, turn_runner.py
  workflow.py      # Deterministic git worktree, dep sync, merge prep, checks, commit/push, PR body helpers
  worktree_cleanup.py # Automated/manual cleanup for done, merged, closed, and stale task worktrees
  db.py            # SQLite WAL persistence, migrations, CRUD, thin analytics delegators
  analytics.py     # Waterfalls, token I/O diagnostics, analytics rollups, exports, reports
  analytics_insights.py # Deterministic autonomy metrics, orthogonal step types, pairings, bottleneck rules
  progress.py      # 6-stage canonical progress tracker
  escalation.py    # Escalation classifier, CTAs, bounded GitHub comments
  prompts.py       # Worker/review/fix/followup prompt builders
  agents/          # AgentProvider protocol, registry, agy (primary), claude/codex (experimental)
  providers/       # TaskProvider protocol, registry, github, local
  schemas/         # worker.schema.json, review.schema.json
  skills/          # Bundled process-task and review SKILL.md files
  templates/       # Jinja2 + vanilla JS dashboard templates
tests/             # Pytest suite mirroring src/atc/ modules
```

When inspecting large files (`coordinator.py`, `db.py`, `workflow.py`), read targeted line ranges rather than whole files.

---

## Git Worktree & PR Workflow

- **Worktree isolation**: Always work in a dedicated git worktree off `origin/main` (e.g., `../agent-worktrees/atc-<branch-slug>`). Never edit directly on `main`.
- **Branch naming**: `feat/<summary>`, `fix/<summary>`, or `chore/<summary>`.
- **Conventional commits**: `<type>(<scope>): <summary>` with a subject ≤72 characters.
- **No auto-merge**: Never run `gh pr merge` or push directly to `main`. Open PRs for human review following [.github/pull_request_template.md](.github/pull_request_template.md).

---

## Verification Commands

Iterate with targeted tests while editing, then run the full suite once before finishing:

```bash
# Targeted test run while iterating
uv run pytest tests/test_<module>.py -v

# Quick full parallel test run (without diff-cover)
make test    # runs: uv run pytest -n auto -v

# Parallel tests with coverage + 100% diff coverage check
make coverage

# Full required check before committing / opening a PR
make check   # runs: uv run ruff check . && make coverage
```

---

## Code Quality & Modularity Rules

- **Python & typing**: Python `>=3.11`, `from __future__ import annotations`, explicit type annotations on functions and methods. Ruff rules: `E, F, I, UP, B, SIM` (line length `100`).
- **100% diff test coverage**: Cover every new and modified code path, edge case, and failure path with automated tests.
- **Modularization rule**: Do **not** grow `src/atc/coordinator.py` or `src/atc/db.py` further with new features. Extract cohesive helper modules or services (e.g., analytics, CI gating, phase runners) for new functionality, and factor out cohesive pieces opportunistically when modifying them.
- **Async & subprocess hygiene**: Never block the asyncio event loop with synchronous network calls or heavy I/O. Terminate child processes cleanly using `subprocess_session_kwargs()` and `terminate_process_group()` (`src/atc/agents/base.py`).

---

## Invariants & Sync Contracts

- **Database migrations**: Keep SQLite schema changes additive and idempotent in `Database._ensure_columns` (`src/atc/db.py`).
- **Cross-file contract parity**: When adding or renaming settings, JSON schema fields, CLI flags, or provider hooks, keep `config.py`, `schemas/*.json`, `prompts.py`, `templates/*.html`, `cli.py`, `web.py`, and docs synchronized.
- **Human-in-the-loop guardrails**:
  - Draft PRs remain draft until automated review and configured CI checks pass.
  - Never auto-merge PRs or push to `main`/`master`/default branch.
  - Never attach `queue_label` to auto-triaged non-blocking review issues.
- **PR template compatibility**: Keep [.github/pull_request_template.md](.github/pull_request_template.md) checkboxes under `## Checklist` so `atc.workflow._extract_template_checklist` parses them cleanly.

---

## Security Self-Check

Verify before finishing any change (full policy in [SECURITY.md](SECURITY.md)):

- [ ] Subprocesses use argument arrays (`create_subprocess_exec`) — never `shell=True`.
- [ ] SQLite queries use parameterized placeholders — never string interpolation.
- [ ] Dynamic HTML rendered in JS templates uses `escHtml(...)`, and external URLs allow only `http://` or `https://`.
- [ ] Untrusted paths, globs, and symlinks stay bounded within expected roots (`resolve()` + `is_relative_to()`).
- [ ] No secrets, API keys, or credentials are logged, committed, or posted in outbound comments.
