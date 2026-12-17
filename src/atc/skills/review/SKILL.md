---
name: review
description: >-
  Conducts a rigorous, objective code review of a pull request, branch, or local diff across
  security, performance, feature coverage, and test coverage, separating blocking issues from
  non-blocking improvements.
---

# Code Review (`/review`)

Mandatory, objective code review procedure for pull requests, feature branches, and local diffs.

---

## Core Principles

1. **Objective, Technical Tone**:
   - Omit empty compliments and conversational filler.
   - Keep feedback factual, concise, verifiable, and actionable.
2. **Four-Pillar Inspection**:
   - **Security**: Secret/credential exposure, command/SQL/template injection, unsafe deserialization, path traversal, auth/permission boundaries.
   - **Performance**: Algorithmic complexity, redundant I/O or allocations, concurrency/locking safety, resource cleanup.
   - **Feature & Functional Coverage**: Requirement fulfillment, CLI/API/UI consistency, backward compatibility, error handling, documentation updates.
   - **Test Coverage**: Adequate unit/integration tests for all new/modified code paths, edge cases, and failure/error handling.
3. **Strict Separation of Blocking vs. Non-Blocking Findings**:
   - **Blocking Issues**: Correctness bugs, security vulnerabilities, missing requirements, failing checks/tests, or unguarded regressions that must be fixed before merge.
   - **Non-Blocking Improvements**: Minor cleanups, technical debt, secondary docs, or future enhancements that do not block merge.

---

## Step-by-Step Procedure

### Step 1: Identify Target & Inspect the Diff

1. Resolve the review target:
   - **Pull Request number or URL**:
     ```bash
     gh pr view <pr> --json number,title,body,headRefName,baseRefName,files
     gh pr diff <pr>
     ```
   - **Current branch or local diff**:
     - Check for an open PR (`gh pr view --json number,title,body,headRefName,baseRefName,files`) or inspect `git diff origin/main...HEAD` (or the repository's default branch).
2. Read the complete diff and inspect the surrounding context of every modified or added file.

---

### Step 2: Run Automated Verification

Inspect the repository's configuration (`Makefile`, `pyproject.toml`, `package.json`, `Cargo.toml`, `go.mod`, or `.github/workflows/`) and run its configured checks locally:

- Linter / formatter check
- Typecheck (if configured)
- Dependency or security audit (if configured)
- Full test suite and coverage check (if configured)

Record exact commands run and their observed results. Do not edit application code during review.

---

### Step 3: Deep Technical Inspection

#### A. Security
- **Secrets & Logs**: Ensure tokens, API keys, passwords, or private credentials are never logged, printed, or committed.
- **Injection & Sanitization**: Ensure shell commands use argument arrays (`exec`/subprocess without `shell=True`), SQL uses parameterized queries, and untrusted inputs are validated.
- **Deserialization & File Safety**: Ensure parsers avoid unsafe deserialization, file writes are safe, and filesystem paths stay bounded within expected roots.

#### B. Performance
- **Complexity & Data Structures**: Check for avoidable O(n^2) loops, repeated linear scans, or redundant disk/network calls.
- **Concurrency & Resource Cleanup**: Verify async/threaded code avoids blocking event loops, cleans up subprocesses/file handles, and handles cancellation or timeouts cleanly.

#### C. Feature & Functional Coverage
- **Requirement Completeness**: Verify all acceptance criteria from the linked issue/PR description are satisfied without unintended scope creep.
- **Interface & Error Handling**: Check CLI options, API contracts, UI states, and error paths (meaningful errors, non-zero exit codes, graceful recovery).
- **Documentation**: Verify relevant docs (`README.md`, user guides, inline docstrings) match the implemented behavior.

#### D. Test Coverage
- **Changed Code Coverage**: Confirm all new/modified branches and behaviors have targeted automated tests.
- **Edge Cases & Failure Paths**: Verify boundary values, invalid inputs, missing configs, and error conditions are tested.

---

### Step 4: Triage Non-Blocking Improvements (Optional)

When operating with GitHub issue triage enabled and non-blocking improvements are found:
1. Create a concise GitHub issue per non-blocking follow-up (`gh issue create --title "<type>(<scope>): <summary>" --body "..."`).
2. Never attach any automation/queue pickup label (such as `auto-ready`) to follow-up issues created during review so automated queues do not self-feed.
3. Record created issue links in the review report.

---

### Step 5: Deliver Structured Review Report

Summarize the review with:
- **Summary**: Target PR/branch, diff size, and exact validation commands + results
- **Security / Performance / Feature / Test Findings**: Concise technical observations
- **Blocking Issues**: Actionable items required before merge (or `None`)
- **Non-Blocking Improvements**: Optional follow-up items or triaged issue links (or `None`)
- **Verdict**: `APPROVE` (only when all checks pass and blocking issues are empty), `REQUEST_CHANGES`, or `COMMENT`
