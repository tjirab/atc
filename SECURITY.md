# Security Policy & Threat Model

## Security Posture & Deployment Model

`atc` is a **local-first, single-user workstation daemon** that binds to `127.0.0.1` (default port `8787`) and operates on **privately owned, trusted repositories**.

- Formal multi-tenant hosting and enterprise compliance profiles are intentionally out of scope at this stage.
- **Note for work-laptop use**: If you run `atc` on a work machine alongside personal projects, keep state separated with a dedicated SQLite database (`ATC_DB=/path/to/work.db` or `--db`), restrict repositories to approved agent providers and models, and review error details posted to shared issue trackers for sensitive internal data.

---

## Threat Model & Trust Boundaries

| Boundary | Components | Primary Risks |
| :--- | :--- | :--- |
| **Browser ↔ Localhost Web Dashboard** | `src/atc/web.py`, `src/atc/templates/*.html` | Unauthenticated local HTTP API; stored XSS from untrusted issue/PR text rendered into HTML, cross-site CSRF from other browser tabs, and DNS rebinding attacks against `127.0.0.1`. |
| **External Trackers → Agent Prompts** | `src/atc/providers/`, `src/atc/prompts.py` | Indirect prompt injection embedded in issue titles, issue bodies, PR descriptions, review comments, or CI failure logs (especially relevant for future `azdo`/`jira` integrations or shared boards). |
| **Agent Subprocesses** | `src/atc/agents/*.py` | Unintended file edits, command execution, or credential access inside the task worktree (plus `--add-dir` pointing at the primary git repository root). `skip_permissions` (`--dangerously-skip-permissions` / `--dangerously-bypass-approvals-and-sandbox`) defaults to `false` and is strictly opt-in. |
| **Host Workflow Subprocesses** | `src/atc/workflow.py` | `bootstrap_worktree_deps` (`uv sync`, `npm install`, `pnpm install`, `go mod download`, `cargo fetch`), `run_repo_checks` (`make check`, `pytest`, etc.), and git hooks execute repository-controlled code directly on the host with the user's environment. |
| **Persistence & Outbound Telemetry** | `src/atc/db.py`, `src/atc/escalation.py` | Local SQLite DB stores task metadata, summaries, turn steps, chat transcripts, and error messages. `format_escalation_comment` posts bounded error tails (up to 4,000 chars) back to GitHub issues/PRs. |

---

## Sandboxing & Permissions Roadmap

### Current Baseline
- `skip_permissions` defaults to `false`; agents run using their native permission modes (`auto` / `accept-edits`).
- `workflow.py` strips a foreign `VIRTUAL_ENV` when invoking target repository commands so repos resolve their own environment.
- Subprocesses use argument arrays (`asyncio.create_subprocess_exec`) without `shell=True`, and agent subprocesses are isolated in POSIX process groups for clean termination.
- Protected-branch guards refuse automated commits, pushes, or base merges onto `main`, `master`, or the repository default branch.
- Workspace glob scans in `_detect_uv_sync_cmd` reject absolute paths, `..` traversal, and symlink escapes outside the worktree root.
- Dashboard templates escape dynamic fields with `escHtml(...)` and validate external link schemes (`http://`/`https://`) via `safeHttpUrl(...)` in JS and the `safe_http_url` Jinja2 filter (`src/atc/web_security.py`).
- `WebSecurityMiddleware` (`src/atc/web_security.py`, registered in `src/atc/web.py`) validates HTTP `Host` headers against loopback (or explicit `--allowed-host`) allowlists and rejects cross-site `Origin`, `Referer`, and `Sec-Fetch-Site` requests (`403`) to block DNS rebinding and CSRF without buffering SSE streams.
- `atc serve` (`src/atc/cli.py`) refuses binding `--host` to non-loopback addresses unless `--allow-remote` is passed together with a strong auth token (`ATC_AUTH_TOKEN` / `--auth-token`, >=16 chars) enforced via constant-time Bearer/Basic verification (`401` on failure).

### Optional Per-Worktree Sandboxing (`src/atc/sandbox.py`)
`atc` supports opt-in OS- and container-level isolation per task worktree (`sandbox_mode`: `off` [default], `auto`, `seatbelt`, `bwrap`, `docker`, `podman`), configurable globally or overridden per repository:
- **Minimal mounts**: Exposes only the isolated task worktree (read-write), linked git common metadata (`ro` by default; `rw` only during `git commit` hooks), and read-only schema files. Blocks `$HOME`, sibling worktrees under `agent-worktrees`, and sensitive host paths (`~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, `~/.azure`, `~/.config/gcloud`, `~/.config/gh`, `~/.docker`, `~/.netrc`, `~/.npmrc`, `~/.pypirc`, `~/.git-credentials`), including symlinks targeting them.
- **Scrubbed environment**: Builds a strict allowlist environment (`PATH`, locale, git identity, temp dirs redirected to `/tmp`, plus opt-in `sandbox_env_allowlist`), dropping ambient cloud/SSH/token variables and foreign `VIRTUAL_ENV`.
- **Network policy (`sandbox_network`)**: `agents-only` (default; outbound network allowed for agent turns, disabled for workflow dep/check/commit commands), `none` (offline for both), or `host` (full egress).
- **Fail-closed semantics**: If the requested sandbox runtime is unavailable (or a mount path is unsafe), `atc` refuses to run unsandboxed and escalates with actionable diagnostics (`sandbox_unavailable`).
- **Host boundary caveat**: `git push` runs on the host outside the sandbox to retain remote Git authentication; only `bootstrap_worktree_deps`, `run_repo_checks`, `git commit` hooks, and agent turns execute inside the sandbox.

### Planned Isolation Milestone
Further hardening for **parallel unattended execution** or **untrusted repositories** (e.g., daemon-side container network proxy policies and automated image pinning/verification).

---

## Mandatory Security Invariants

All changes to `atc` (by humans or AI agents) must preserve these invariants:

1. **No shell interpolation**: Always invoke subprocesses via `create_subprocess_exec` / argument lists without `shell=True`.
2. **Parameterized SQL only**: Use `?` placeholders for all SQLite queries in `src/atc/db.py`; never interpolate untrusted strings into SQL.
3. **Escape dynamic HTML & validate URLs**: Pass every dynamic value rendered via JavaScript/DOM templates through `escHtml(...)` and restrict external links to `http://` or `https://` before setting `href`.
4. **Bounded filesystem paths**: Validate untrusted paths, globs, and symlinks with `.resolve()` and `.is_relative_to(root)`; reject absolute paths and `..` traversal.
5. **Human-gated git lifecycle**: Never auto-merge PRs, never push directly to `main`/`master`/default branch, and never attach `queue_label` to auto-triaged review follow-up issues.
6. **Zero leaked secrets**: Never log, commit, store in templates, or post tokens, API keys, passwords, or private credentials.

---

## Known Security Hardening Backlog

The following gaps exist today and are tracked as high-priority hardening items:

1. **Outbound secret redaction (`src/atc/escalation.py`)**: Redact common token/credential patterns before `format_escalation_comment` posts up to 4,000 characters of raw error output to external trackers.
2. **Restrictive local DB permissions (`src/atc/db.py`)**: Set mode `0600` on `atc.db` (and WAL/SHM companions where applicable) and `0700` on the parent state directory.
3. **Child-process env scrubbing (`src/atc/workflow.py`, `src/atc/agents/*.py`)**: Strip sensitive ambient cloud/infrastructure variables (e.g., `AWS_*`, `AZURE_*`, `KUBECONFIG`, unrelated API tokens) from unattended check and agent subprocesses unless explicitly allowlisted.

---

## Supported Versions

Only the latest commit on `main` and the current `0.x` release line receive security fixes.

---

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for suspected security vulnerabilities.

Instead, report vulnerabilities privately via **GitHub Private Vulnerability Reporting**:

- [Open a Private Security Advisory](https://github.com/tjirab/atc/security/advisories/new) (or navigate to **Security → Advisories → Report a vulnerability** in this repository).

Please include:
- A concise description of the vulnerability and its impact.
- The affected component/file(s) and commit or version.
- Minimal reproduction steps or a proof of concept.

You will receive an acknowledgment and remediation status directly through the private advisory thread.
