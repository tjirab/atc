# Repository Configuration (`.atc.toml`)

Small teams using the **Federated Local** operating model can commit a `.atc.toml` file at the root of a repository to share safe workflow, label, agent, review, and check defaults across every engineer's local `atc` daemon — while keeping host-specific and sensitive settings strictly local.

---

## Precedence Rules

`atc` resolves every repository setting with a strict three-tier precedence order:

```text
local overrides (SQLite repo settings / CLI / dashboard)
  > .atc.toml (version-controlled at primary repo root)
    > global defaults (atc settings / built-in defaults)
```

- **Local-only settings always win**: Host-specific and sensitive settings (`skip_permissions`, `auto_worktree`, `runner_enabled`, `worker_command`, `review_command`, `min_5h_pct`, `min_weekly_pct`, `poll_interval_sec`, `allowed_check_commands`, DB paths, and credentials) can **never** be set or overridden by `.atc.toml`.
- **Fail-safe invalid config**: If `.atc.toml` fails parsing or validation, `atc` rejects the entire file (no partial application), logs a warning, surfaces the validation error in the dashboard/API, and falls back to local/global defaults.
- **Primary repo root only**: `.atc.toml` is always loaded from the registered repository root (`repo["path"]`), never from a task worktree branch.

---

## Annotated Example

```toml
schema_version = 1

[labels]
queue = "team-ready"
in_progress = "team-in-progress"
pr_open = "team-pr-open"
needs_human = "team-needs-human"

[workflow]
max_rounds = 4
max_open_prs = 3
task_providers = ["github"]

[agents]
worker = "agy"
review = "agy"
worker_model = "gemini-4-neon-high"
review_model = "claude-sonnet-4-5"
worker_effort = "high"
review_effort = "medium"
quota_group = "Gemini Models"

[review]
ci_checks_enabled = true
ci_timeout_sec = 900
ci_poll_interval_sec = 20
worker_timeout = "45m"
review_timeout = "25m"
agy_mode = "auto"
review_agy_mode = "accept-edits"
fix_agy_mode = "auto"
fix_resume_max_age_sec = 600

[checks]
commands = [
  ["make", "check"],
]
timeout_sec = 300
```

---

## Schema Reference

### Top Level
| Key | Type | Notes |
| :--- | :--- | :--- |
| `schema_version` | `int` | Optional, defaults to `1`. Supported: `1`. |

### `[labels]`
| Key | Type | Constraints |
| :--- | :--- | :--- |
| `queue` | `str` | Non-empty, no control chars/newlines |
| `in_progress` | `str` | Non-empty, no control chars/newlines |
| `pr_open` | `str` | Non-empty, no control chars/newlines |
| `needs_human` | `str` | Non-empty, no control chars/newlines |

### `[workflow]`
| Key | Type | Constraints |
| :--- | :--- | :--- |
| `max_rounds` | `int` | `>= 1` |
| `max_open_prs` | `int` | `>= 0` |
| `task_providers` | `list[str]` | Non-empty list of non-empty strings (deduplicated) |

### `[agents]`
| Key | Type | Constraints |
| :--- | :--- | :--- |
| `worker` | `str` | Non-empty agent provider name |
| `review` | `str` | Agent provider name (empty clears override) |
| `worker_model` | `str` | Recommended worker model id |
| `review_model` | `str` | Recommended review model id |
| `worker_effort` | `str` | Recommended worker effort |
| `review_effort` | `str` | Recommended review effort |
| `quota_group` | `str` | Recommended quota group |

### `[review]`
| Key | Type | Constraints |
| :--- | :--- | :--- |
| `ci_checks_enabled` | `bool` | `true` or `false` |
| `ci_timeout_sec` | `int` | `>= 10` |
| `ci_poll_interval_sec` | `int` | `>= 1` |
| `worker_timeout` | `str` | Duration matching `^[1-9][0-9]*[smh]$` (e.g. `"30m"`) |
| `review_timeout` | `str` | Duration matching `^[1-9][0-9]*[smh]$` (e.g. `"20m"`) |
| `agy_mode` | `str` | `"auto"`, `"accept-edits"`, or `"plan"` |
| `review_agy_mode` | `str` | `"auto"`, `"accept-edits"`, or `"plan"` |
| `fix_agy_mode` | `str` | `"auto"`, `"accept-edits"`, or `"plan"` |
| `fix_resume_max_age_sec` | `int` | `>= 0` |

### `[checks]`
| Key | Type | Constraints |
| :--- | :--- | :--- |
| `commands` | `list[list[str]]` | Non-empty list of argv lists (no shell strings, no shell interpreters, no absolute paths, no `..`, no symlink escapes) |
| `timeout_sec` | `int \| float` | `1 <= value <= 3600` |

---

## Security & Trust Model

1. **Forbidden keys**: Any occurrence of host-specific or sensitive keys (`skip_permissions`, `db`, `db_path`, `atc_db`, `database`, `runner_enabled`, `auto_worktree`, `worker_command`, `review_command`, `host`, `port`, `poll_interval_sec`, `min_5h_pct`, `min_weekly_pct`, `trust_repo_checks`, `trusted_check_commands`, `allow_check_commands`, `allowed_check_commands`, `api_key`, `api_keys`, `token`, `tokens`, `secret`, `secrets`, `password`, `passwords`, `credentials`, `env`, `environment`) fails validation at both top-level and section scope.
2. **Untrusted by default**: `[checks].commands` are **ignored** until explicitly trusted locally via either:
   - **Per-repo trust**: `atc add-repo <path> --trust-checks`, `atc edit-repo <id> --trust-checks` (revoke with `--no-trust-checks`), or the **Trust `.atc.toml` check commands** checkbox in the dashboard repository editor.
   - **Global exact-match allowlist**: Set `allowed_check_commands` in dashboard Settings (newline-separated commands or JSON array). Every command argv tuple in `[checks].commands` must match an allowlisted entry exactly.
3. **No shell interpolation**: Commands must be argv lists (`["uv", "run", "pytest", "-v"]`), never shell strings. Shell interpreters (`sh`, `bash`, `zsh`, `dash`, `fish`, `ksh`, `csh`, `tcsh`, `cmd`, `cmd.exe`, `powershell`, `powershell.exe`, `pwsh`, `pwsh.exe`) are rejected.
4. **Bounded paths & symlinks**: `.atc.toml` itself (max `65,536` bytes) and any relative executable path inside `[checks].commands` must resolve inside the repository root (`resolve()` + `is_relative_to()`), rejecting absolute paths, Windows drive paths, `..` traversal, and symlink escapes.

---

## CLI & API Usage

Validate a repository's `.atc.toml`:

```bash
uv run atc validate-config ~/code/my-app
```

Register a repository without shadowing `.atc.toml` defaults (only flags you explicitly pass become local overrides):

```bash
uv run atc add-repo ~/code/my-app
uv run atc add-repo ~/code/my-app --trust-checks
```

Grant or revoke trust for `.atc.toml` check commands on an existing repository:

```bash
uv run atc edit-repo 1 --trust-checks
uv run atc edit-repo 1 --no-trust-checks
```

Inspect effective resolved configuration and source attribution (`local`, `repo_config`, `default`, or `untrusted`) via the REST API:

```bash
curl http://127.0.0.1:8787/api/repos/1/config
```
