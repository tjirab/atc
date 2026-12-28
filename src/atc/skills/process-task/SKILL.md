---
name: process-task
description: >-
  Picks up and executes a GitHub issue or task description inside an isolated git worktree.
  Enables working on multiple changes concurrently by isolating branches in dedicated worktrees.
  Fetches issue details via `gh issue view`, provisions a worktree, plans, implements, runs the
  repository's configured checks, and opens a Pull Request.
---

# Process Task (`/process-task`)

End-to-end procedure for implementing a GitHub issue or task description inside an isolated **git worktree**, avoiding branch collisions and dirty workspace state across concurrent tasks.

---

## Core Principles

1. **Worktree Isolation**: Never check out feature branches directly in the primary repository checkout. Provision an isolated worktree under a dedicated worktree directory (default: `${AGENT_WORKTREES_DIR:-../agent-worktrees}/<repo>-<branch-slug>`).
2. **Issue Traceability**: When given an issue number or URL, query GitHub CLI (`gh issue view`) for title, body, and labels. Reference and close the issue in the resulting Pull Request (`Closes #<issue>`).
3. **Repository-Native Quality Gate**: Inspect the repository (`Makefile`, `pyproject.toml`, `package.json`, `Cargo.toml`, `go.mod`, or CI workflows) and pass its configured lint, typecheck, test, and coverage checks before pushing.
4. **Clean PR & Lifecycle Management**: Use conventional commit messages, honor `.github/pull_request_template.md` when present, and never merge or push directly to the default branch.

---

## Step-by-Step Procedure

### Step 1: Parse Input & Resolve Target

Determine whether the target is a GitHub issue or a freeform task description:

- **GitHub Issue Number or URL** (e.g., `42`, `#42`, or `https://github.com/owner/repo/issues/42`):
  ```bash
  gh issue view <issue> --json number,title,body,labels,assignees,url
  ```
  - Read the title, body, and labels to formulate requirements and acceptance criteria.
- **Task Description**:
  - Formulate task scope, title, and requirements directly from the description.

Choose a conventional branch name:
- Prefix:
  - `fix/` for bug fixes (or issues labeled `bug`)
  - `chore/` for tooling, dependencies, docs, or maintenance
  - `feat/` for new features or enhancements
- Format: `<prefix>/<issue-id>-<short-slug>` (or `<prefix>/<short-slug>` if no issue ID).

---

### Step 2: Provision Isolated Git Worktree

Detect the repository root and remote default branch (falling back to `main`), then create a worktree off it:

```bash
REPO_ROOT="$(git rev-parse --show-toplevel)"
REPO_NAME="$(basename "$REPO_ROOT")"
DEFAULT_BRANCH="$(git symbolic-ref --short refs/remotes/origin/HEAD 2>/dev/null | sed 's@^origin/@@' || echo main)"
BRANCH_SLUG="$(echo "<branch-name>" | tr '/' '-')"
WORKTREE_DIR="${AGENT_WORKTREES_DIR:-../agent-worktrees}/${REPO_NAME}-${BRANCH_SLUG}"

git fetch origin "$DEFAULT_BRANCH"
git worktree add -b "<branch-name>" "$WORKTREE_DIR" "origin/$DEFAULT_BRANCH"
```

Inside `$WORKTREE_DIR`, bootstrap dependencies based on the repository toolchain:
- Python (`uv`): `uv sync` (include dev/test groups if configured, e.g., `uv sync --group dev` or `uv sync --all-extras`)
- Python (`pip`/`poetry`): activate or install project dev dependencies
- Node (`pnpm` / `npm` / `yarn` / `bun`): `pnpm install` / `npm install` / `yarn install` / `bun install`
- Go: `go mod download`
- Rust: `cargo fetch`

**Perform all subsequent work (Steps 3 through 6) strictly inside `$WORKTREE_DIR`.**

---

### Step 3: Research, Refine Artifact & Plan

1. Inspect the relevant modules, tests, and configuration files inside `$WORKTREE_DIR`.
2. Decide the appropriate output artifact before editing code:
   - **Ask user input** when requirements are ambiguous, underspecified, or require product/design decisions.
   - **Reviewable plan** when the task explicitly asks for a plan/RFC/proposal or involves high-risk architectural changes needing approval before implementation.
   - **Pull request** when requirements are clear and well-scoped for direct implementation.
3. For non-trivial changes, outline:
   - Acceptance criteria and edge cases
   - Files to add or modify
   - Test strategy covering both normal and failure paths

---

### Step 4: Implement

1. Write focused, surgical changes that follow the repository's existing patterns, typing, and style conventions.
2. Avoid touching unrelated files or performing out-of-scope refactors.

---

### Step 5: Verify & Test

Run the repository's own configured checks inside `$WORKTREE_DIR` (inspect `Makefile`, `pyproject.toml`, `package.json`, `Cargo.toml`, `go.mod`, or `.github/workflows/`):

- **Lint & format**: e.g., `ruff check .`, `npm run lint`, `cargo clippy`
- **Typecheck**: e.g., `mypy`, `pyright`, `tsc --noEmit`
- **Tests & coverage**: e.g., `pytest`, `npm test`, `go test ./...`, `cargo test`

Ensure all configured checks and tests pass cleanly before committing.

---

### Step 6: Commit, Push & Open Pull Request

1. Stage and verify only intended changes are included (do not commit temporary plan files or build artifacts):
   ```bash
   git status
   git add <files>
   ```
2. Commit using a conventional commit message:
   ```bash
   git commit -m "<type>(<scope>): <summary>"
   ```
3. Push the branch to `origin`:
   ```bash
   git push -u origin "<branch-name>"
   ```
4. Open a Pull Request via `gh pr create`:
   - Fill out `.github/pull_request_template.md` if the repository provides one.
   - Include `Closes #<issue-number>` in the body when resolving a GitHub issue.
   - Never merge the Pull Request or push directly to the default branch.

---

### Step 7: Report Summary

Provide a concise final summary containing:
- **Pull Request**: PR number and URL
- **Branch & Worktree**: `<branch-name>` and absolute `$WORKTREE_DIR` path
- **Verification**: Commands run and observed pass/fail counts
- **Cleanup**: `git worktree remove "<worktree-path>"` once merged or closed
