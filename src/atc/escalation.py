"""Structured escalation diagnostics, error highlight extraction, and CTA formatting."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from atc.workflow import _tail

_DIVIDER_RE = re.compile(r"^[=\-_~*]{3,}$")
_PYTEST_DOTS_RE = re.compile(r"^[.FEssxX]+(?:\s+\[\s*\d+%\])?$")
_VIRTUAL_ENV_WARN_RE = re.compile(r"^warning:\s*`?VIRTUAL_ENV=", re.IGNORECASE)
_PR_MERGE_CONFLICT_RE = re.compile(r"^pr #\d+ has merge conflicts\b")

_TIER1_RE = re.compile(
    r"(?:^|\b)(?:ModuleNotFoundError|ImportError|SyntaxError|AssertionError|TypeError|RuntimeError):|^E\s{2,}\S"
)
_TIER2_RE = re.compile(
    r"(?:\b\d+\s+failed\b.*\bpassed\b|❌|\bError:\s+\S|^FAILED\s+\S|^ERROR\s+\S)"
)
_TIER3_RE = re.compile(r"(?:\berror:|\bfatal:|\bfailed:)", re.IGNORECASE)

_PUSH_HOOK_SIGNALS = (
    "pre-push",
    "pytest",
    "unit tests",
    "ruff",
    "lint",
    "error collecting",
    "modulenotfounderror",
    "importerror",
    "hook",
    "test session",
    "short test summary",
    "tests failed",
    "checks failed",
    "assertionerror",
    "syntaxerror",
)
_PUSH_REMOTE_SIGNALS = (
    "authentication failed",
    "permission denied",
    "could not read from remote",
    "could not resolve host",
    "repository not found",
    "failed to connect",
    "non-fast-forward",
    "protected branch hook declined",
)

_MAX_HIGHLIGHT_LEN = 220


def _clip_line(line: str, limit: int = _MAX_HIGHLIGHT_LEN) -> str:
    clean = " ".join(line.strip().split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"


def _is_noise_line(stripped: str) -> bool:
    if not stripped:
        return True
    if _DIVIDER_RE.match(stripped):
        return True
    if _PYTEST_DOTS_RE.match(stripped):
        return True
    return bool(_VIRTUAL_ENV_WARN_RE.match(stripped))


def extract_error_highlights(text: str, *, max_lines: int = 8) -> list[str]:
    """Extract high-signal failure lines from raw tool/hook/agent error output."""
    if not text or not text.strip():
        return []

    tier1: list[str] = []
    tier2: list[str] = []
    tier3: list[str] = []
    non_noise: list[str] = []

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if _is_noise_line(stripped):
            continue
        non_noise.append(stripped)
        if _TIER1_RE.search(stripped):
            tier1.append(stripped)
        elif _TIER2_RE.search(stripped):
            tier2.append(stripped)
        elif _TIER3_RE.search(stripped):
            tier3.append(stripped)

    ordered: list[str] = []
    seen: set[str] = set()
    for candidate in (*tier1, *tier2, *tier3):
        clipped = _clip_line(candidate)
        if clipped not in seen:
            seen.add(clipped)
            ordered.append(clipped)
            if len(ordered) >= max_lines:
                return ordered

    if ordered:
        return ordered

    fallback = non_noise if len(non_noise) <= 4 else [*non_noise[:2], *non_noise[-2:]]
    for line in fallback:
        clipped = _clip_line(line)
        if clipped not in seen:
            seen.add(clipped)
            ordered.append(clipped)
    return ordered[:max_lines]


def _classify_escalation(status: str, err_lower: str) -> str:
    if status == "cancelled":
        return "cancelled"
    if any(
        sig in err_lower
        for sig in (
            "sandbox backend",
            "sandbox_mode",
            "sandbox runtime",
            "refusing to mount sensitive host path",
        )
    ):
        return "sandbox_unavailable"
    first_line = err_lower.splitlines()[0].strip() if err_lower else ""
    if "git push failed" in err_lower:
        if any(sig in err_lower for sig in _PUSH_REMOTE_SIGNALS):
            return "git_push_failed"
        if any(sig in err_lower for sig in _PUSH_HOOK_SIGNALS):
            return "git_push_hook_failed"
        return "git_push_failed"
    if "git commit failed" in err_lower:
        return "git_commit_failed"
    if "no commits ahead" in err_lower:
        return "no_changes"
    if (
        _PR_MERGE_CONFLICT_RE.match(first_line)
        or "failed to prepare merge" in err_lower
        or "unresolved merge conflict markers remain" in err_lower
    ):
        return "pr_merge_conflict"
    if "ci checks failed" in err_lower:
        return "ci_checks_failed"
    if "ci checks timed out" in err_lower or "ci checks could not be verified" in err_lower:
        return "ci_checks_timeout"
    if "automated checks failed" in err_lower:
        return "checks_failed"
    if "automated review did not approve" in err_lower:
        return "review_rounds_exhausted"
    if "draft pr creation failed" in err_lower:
        return "pr_creation_failed"
    if "failed to provision worktree" in err_lower:
        return "worktree_failed"
    if "worker reported blocked" in err_lower or "worker could not complete" in err_lower:
        return "worker_blocked"
    if "review round" in err_lower and "failed" in err_lower:
        return "review_agent_error"
    if ("worker failed" in err_lower or "fix round" in err_lower) and "failed" in err_lower:
        return "agent_error"
    return "unknown"


def _build_title_and_why(
    code: str,
    task: dict[str, Any],
    error_message: str,
) -> tuple[str, str]:
    branch = str(task.get("branch") or "")
    pr_number = int(task.get("pr_number") or 0)
    issue_number = int(task.get("issue_number") or 0)
    round_num = int(task.get("round") or 1)
    max_rounds = int(task.get("max_rounds") or 3)
    branch_note = f" on branch `{branch}`" if branch else ""
    pr_note = f" on PR #{pr_number}" if pr_number > 0 else f" for issue #{issue_number}"

    mapping: dict[str, tuple[str, str]] = {
        "git_push_hook_failed": (
            "Git push blocked by pre-push checks/tests",
            f"The worker finished its changes{branch_note}, but `git push` was aborted by a "
            "repository pre-push hook (failing tests or missing environment dependencies). "
            "No PR was opened and ATC paused for your decision or retry.",
        ),
        "git_push_failed": (
            "Git push to remote failed",
            f"Changes were committed{branch_note}, but pushing to `origin` failed (e.g., remote "
            "auth, network, or branch protection). Verify git/remote access before retrying.",
        ),
        "git_commit_failed": (
            "Git commit blocked (pre-commit hook or git error)",
            f"Staging or committing changes{branch_note} failed (often due to a pre-commit hook "
            "or git configuration issue). ATC paused before pushing or opening a PR.",
        ),
        "no_changes": (
            "Worker finished without producing commits",
            f"The implementation turn{branch_note} completed without any commits ahead of the "
            "base branch, so no PR could be created. Check whether the issue is already resolved "
            "or needs clearer instructions.",
        ),
        "checks_failed": (
            f"Automated checks failed after {round_num}/{max_rounds} rounds",
            f"Pre-review repository checks{pr_note} still fail after exhausting the configured "
            f"review budget ({round_num}/{max_rounds} rounds). Review the failing check below.",
        ),
        "ci_checks_failed": (
            f"Remote CI checks failed after {round_num}/{max_rounds} rounds",
            f"Remote CI checks{pr_note} failed even though automated code review approved the "
            f"diff, and the {round_num}/{max_rounds} round budget is exhausted. Inspect the CI "
            "logs below or provide guidance to retry.",
        ),
        "pr_merge_conflict": (
            "Pull request has merge conflicts",
            f"PR #{pr_number or '?'} has merge conflicts with its base branch, which prevents "
            "remote CI workflows from running and blocks merging. Merge the latest base branch "
            f"into `{branch or 'the PR branch'}`, resolve conflicts, and retry.",
        ),
        "ci_checks_timeout": (
            "Remote CI checks timed out or could not be verified",
            f"ATC waited for remote CI checks{pr_note} before marking it ready for review, "
            "but checks timed out or could not be queried. Verify CI status and retry.",
        ),
        "review_rounds_exhausted": (
            f"Automated review did not approve after {max_rounds} rounds",
            f"PR #{pr_number or '?'} exhausted {max_rounds} automated review/fix rounds with "
            "unresolved blocking issues. Review the findings or provide guidance to retry.",
        ),
        "pr_creation_failed": (
            "Draft PR creation failed",
            f"Commits were pushed{branch_note}, but creating the draft PR via the task provider "
            "failed. Check `gh` authentication/permissions or network access, then retry.",
        ),
        "worktree_failed": (
            "Failed to provision isolated git worktree",
            f"ATC could not create or reuse the task worktree for issue #{issue_number}. Check "
            "disk space, git locks, or stale worktrees in the repository.",
        ),
        "sandbox_unavailable": (
            "Sandbox backend unavailable or refused mount",
            "ATC failed closed because the configured sandbox runtime is unavailable or refused "
            "an unsafe mount path. Install the required backend (`seatbelt`/`bwrap`/`docker`/"
            "`podman`), switch backends, or set `sandbox_mode=off` explicitly.",
        ),
        "worker_blocked": (
            "Agent reported it was blocked",
            f"The worker agent marked issue #{issue_number} as blocked instead of completing the "
            "change. Read its summary below and reply with guidance or resolve the blocker.",
        ),
        "review_agent_error": (
            f"Review agent failed in round {round_num}",
            f"The review turn{pr_note} exited with an execution or structured-output error. "
            "Retry to run a fresh review round.",
        ),
        "agent_error": (
            f"Agent turn failed during {task.get('phase') or 'execution'}",
            f"The worker turn{pr_note} failed before returning a valid structured result "
            "(CLI error, timeout, or missing output). Inspect the error details and retry.",
        ),
        "cancelled": (
            "Task cancelled by user",
            "Execution was manually cancelled before reaching completion. Retry to resume from "
            "the last saved checkpoint.",
        ),
    }
    if code in mapping:
        return mapping[code]

    first_line = _clip_line(error_message.splitlines()[0], 140) if error_message else ""
    why = (
        f"ATC paused execution{pr_note}: {first_line}"
        if first_line
        else f"ATC paused execution{pr_note} and requires human review before continuing."
    )
    return "Human intervention required", why


def _compute_retry_behavior(task: dict[str, Any]) -> str:
    pr_number = int(task.get("pr_number") or 0)
    worktree_dir = str(task.get("worktree_dir") or "")
    has_pr = pr_number > 0 and bool(worktree_dir)
    has_wt_session = bool(worktree_dir) and Path(worktree_dir).is_dir() and bool(
        task.get("worker_conv_id")
    )
    if has_pr:
        return (
            f"With guidance: resumes the worker in a fix round for PR #{pr_number}. "
            f"Without guidance: re-runs automated review on PR #{pr_number}."
        )
    if has_wt_session and (task.get("status") == "needs_human"):
        return (
            "Resumes the existing worker session in its worktree to resolve the failure "
            "(incorporating any guidance you provide above)."
        )
    if has_wt_session:
        return (
            "With guidance: resumes the worker in a fix round in the existing worktree. "
            "Without guidance: re-queues implementation from the last checkpoint."
        )
    return "Re-queues the implementation phase from the beginning."


def _build_actions(
    code: str,
    task: dict[str, Any],
    *,
    turns: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    actions: list[dict[str, str]] = []
    conv_id = str(task.get("worker_conv_id") or "").strip()
    agent = str(task.get("agent_provider") or "agy").strip() or "agy"
    worktree_dir = str(task.get("worktree_dir") or "").strip()
    branch = str(task.get("branch") or "").strip()
    pr_number = int(task.get("pr_number") or 0)
    pr_url = str(task.get("pr_url") or "").strip()
    issue_number = int(task.get("issue_number") or 0)
    issue_url = str(task.get("issue_url") or "").strip()

    if code == "review_agent_error" and turns:
        for turn in reversed(turns):
            if str(turn.get("kind") or "") != "review":
                continue
            review_conv_id = str(turn.get("conversation_id") or "").strip()
            if review_conv_id and review_conv_id != conv_id:
                review_agent = (
                    str(turn.get("agent_provider") or task.get("review_agent_provider") or agent)
                    .strip()
                    or agent
                )
                actions.append(
                    {
                        "kind": "command",
                        "label": "Inspect failed review session",
                        "description": (
                            "Resume the failed review conversation in your terminal "
                            "to inspect what happened."
                        ),
                        "command": f"{review_agent} --resume {review_conv_id}",
                        "url": "",
                    }
                )
                break

    if conv_id:
        actions.append(
            {
                "kind": "command",
                "label": "Resume agent session interactively",
                "description": (
                    "Continue the exact worker conversation in your terminal to fix or inspect."
                ),
                "command": f"{agent} --resume {conv_id}",
                "url": "",
            }
        )

    if worktree_dir:
        if code == "git_push_hook_failed":
            wt_desc = (
                f"Reproduce the failing hook/tests locally on branch `{branch or 'feature'}` "
                "(e.g. run `uv sync --all-extras && git push`), or add guidance and click Retry."
            )
        elif code == "git_push_failed":
            wt_desc = (
                f"Inspect git remote/auth state on branch `{branch or 'feature'}` and push "
                "manually, or fix credentials and click Retry."
            )
        elif code == "pr_merge_conflict":
            wt_desc = (
                f"Fetch and merge the latest base branch into `{branch or 'feature'}` to resolve "
                "conflicts (without rebasing), or click Retry."
            )
        else:
            wt_desc = (
                f"Inspect or edit files directly inside the task worktree ({branch or 'branch'})."
            )
        actions.append(
            {
                "kind": "command",
                "label": "Open task worktree locally",
                "description": wt_desc,
                "command": f"cd {worktree_dir}",
                "url": "",
            }
        )

    if pr_url:
        actions.append(
            {
                "kind": "link",
                "label": f"Open Pull Request #{pr_number}",
                "description": "Inspect the PR diff, checks, and review comments on the provider.",
                "command": "",
                "url": pr_url,
            }
        )

    if issue_url:
        actions.append(
            {
                "kind": "link",
                "label": f"Open Issue #{issue_number}",
                "description": "Review the original issue requirements and discussion.",
                "command": "",
                "url": issue_url,
            }
        )

    return actions


def analyze_escalation(
    task: dict[str, Any],
    *,
    turns: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Produce structured escalation diagnostics and CTAs for halted/escalated tasks."""
    status = str(task.get("status") or "")
    if status not in ("needs_human", "failed", "cancelled"):
        return None

    error_message = str(task.get("error_message") or "").strip()
    code = _classify_escalation(status, error_message.lower())
    severity = "warn" if code == "cancelled" else "danger"
    title, why = _build_title_and_why(code, task, error_message)

    highlights: list[str] = []
    seen: set[str] = set()
    raw_blocking = task.get("blocking_issues") or []
    if isinstance(raw_blocking, list):
        for item in raw_blocking:
            text = str(item or "").strip()
            if not text:
                continue
            item_highlights = extract_error_highlights(text, max_lines=4)
            candidates = item_highlights or [_clip_line(text)]
            for cand in candidates:
                if cand not in seen:
                    seen.add(cand)
                    highlights.append(cand)
                    if len(highlights) >= 8:
                        break
            if len(highlights) >= 8:
                break

    if len(highlights) < 8 and error_message:
        for hl in extract_error_highlights(error_message, max_lines=8):
            if hl not in seen:
                seen.add(hl)
                highlights.append(hl)
                if len(highlights) >= 8:
                    break

    return {
        "code": code,
        "severity": severity,
        "title": title,
        "why": why,
        "highlights": highlights,
        "raw_details": error_message,
        "raw_size_bytes": len(error_message.encode("utf-8")),
        "retry_behavior": _compute_retry_behavior(task),
        "actions": _build_actions(code, task, turns=turns),
    }


def _fence_block(text: str) -> str:
    fence = "```"
    while fence in text:
        fence += "`"
    return f"{fence}\n{text}\n{fence}"


def format_escalation_comment(task: dict[str, Any], reason: str) -> str:
    """Format a bounded, actionable Markdown escalation comment for GitHub Issues/PRs."""
    snapshot = {**task, "error_message": reason}
    if str(snapshot.get("status") or "") not in ("needs_human", "failed", "cancelled"):
        snapshot["status"] = "needs_human"

    diag = analyze_escalation(snapshot)
    if diag is None:
        return reason

    parts: list[str] = [f"### Action Needed: {diag['title']}", diag["why"]]

    if diag["highlights"]:
        bullets = "\n".join(f"- `{hl.replace('`', chr(39))}`" for hl in diag["highlights"])
        parts.append(f"**Key Highlights**:\n{bullets}")

    next_steps: list[str] = []
    branch = str(snapshot.get("branch") or "").strip()
    worktree_dir = str(snapshot.get("worktree_dir") or "").strip()
    conv_id = str(snapshot.get("worker_conv_id") or "").strip()
    agent = str(snapshot.get("agent_provider") or "agy").strip() or "agy"
    if branch:
        loc = f" (`{worktree_dir}`)" if worktree_dir else ""
        next_steps.append(f"- Inspect branch `{branch}`{loc} to reproduce or fix locally.")
    if conv_id:
        next_steps.append(f"- Resume the agent interactively: `{agent} --resume {conv_id}`")
    next_steps.append(
        "- Or open this task in the `atc` dashboard to add guidance and click **Retry Task**."
    )
    parts.append("**Next Steps**:\n" + "\n".join(next_steps))

    raw = str(diag["raw_details"] or "").strip()
    if raw:
        bounded = _tail(raw, 4000)
        if len(bounded) > 220 or "\n" in bounded:
            parts.append(
                "<details><summary>Error details</summary>\n\n"
                f"{_fence_block(bounded)}\n"
                "</details>"
            )

    return "\n\n".join(parts)
