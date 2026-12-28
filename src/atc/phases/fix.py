"""Fix phase runner, cache-aware resume selection, and conflict-guidance helpers."""

from __future__ import annotations

import contextlib
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from atc.db import Database
from atc.human_input import normalize_pending_questions
from atc.prompts import build_fix_prompt
from atc.providers import TaskProviderError, WorkItem
from atc.workflow import (
    MergePrepResult,
    detect_default_branch,
    format_commit_message,
    is_git_repo,
    is_merge_in_progress,
    is_recoverable_commit_push_error,
    list_changed_files,
)

if TYPE_CHECKING:
    from atc.coordinator import Coordinator

ORCHESTRATOR_FRESH_FIX_CONTEXT_TOKENS = 100_000

_CONFLICT_BASE_RE = re.compile(r"has merge conflicts with `([^`]+)`")
_CONFLICT_GUIDANCE_RE = re.compile(
    r"\b(?:resolve|fix|handle|address|clear|unblock)\b[^.!?\n]{0,40}\b(?:merge\s+)?conflicts?\b",
    re.IGNORECASE,
)
_NEGATED_MERGE_PREFIX_RE = re.compile(r"\b(?:do\s+not|don't|never)\s+$", re.IGNORECASE)


def extract_conflict_base_branch(summary: str) -> str:
    """Extract the base branch name from a merge-conflict summary line, if valid."""
    match = _CONFLICT_BASE_RE.search(summary or "")
    if not match:
        return ""
    candidate = match.group(1).strip()
    if not candidate or candidate.startswith("-") or any(ch.isspace() for ch in candidate):
        return ""
    return candidate


def guidance_requests_base_merge(guidance: str, base_branch: str) -> bool:
    """Return True when human guidance explicitly asks to resolve conflicts or merge base."""
    text = (guidance or "").strip()
    if not text:
        return False
    for match in _CONFLICT_GUIDANCE_RE.finditer(text):
        prefix = text[max(0, match.start() - 24) : match.start()]
        if not _NEGATED_MERGE_PREFIX_RE.search(prefix):
            return True
    base = base_branch.strip() or "main"
    branch_alts = "|".join(sorted({re.escape(b) for b in ("main", "master", base) if b}))
    merge_re = re.compile(
        rf"\b(?:merge|sync|update|pull)\b[^.!?\n]{{0,40}}\b(?:origin/)?(?:{branch_alts})\b",
        re.IGNORECASE,
    )
    for match in merge_re.finditer(text):
        prefix = text[max(0, match.start() - 24) : match.start()]
        if not _NEGATED_MERGE_PREFIX_RE.search(prefix):
            return True
    return False


def resolve_fix_resume_conv_id(
    coord: Coordinator,
    task_id: int,
    worker_conv_id: str,
    *,
    worker_model: str,
    settings: dict[str, str],
) -> tuple[str, str]:
    """Return `(resume_conv_id, fresh_reason)` deciding whether to reuse the worker cache."""
    if not worker_conv_id:
        return "", ""
    try:
        max_age_sec = int(settings.get("fix_resume_max_age_sec") or 300)
    except ValueError:
        max_age_sec = 300
    if max_age_sec <= 0:
        return worker_conv_id, ""

    worker_turns = [
        t
        for t in coord.db.list_turns(task_id)
        if t.get("kind") in ("implement", "fix") and t.get("finished_at")
    ]
    if not worker_turns:
        return worker_conv_id, ""

    last_turn = worker_turns[-1]
    fin_dt = Database._parse_iso_ts(str(last_turn.get("finished_at") or ""))
    if fin_dt is not None:
        age = (datetime.now(UTC) - fin_dt).total_seconds()
        if age > max_age_sec:
            return (
                "",
                f"previous worker session ended {int(age)}s ago (> {max_age_sec}s cache TTL)",
            )

    model_clean = worker_model.strip().lower()
    if not model_clean or "orchestrator" in model_clean:
        last_turn_id = int(last_turn["id"])
        peak_ctx = max(
            (
                int(s.get("input_tokens") or 0) + int(s.get("cache_read_tokens") or 0)
                for s in coord.db.list_turn_steps(task_id)
                if int(s["turn_id"]) == last_turn_id and s.get("step_type") == "agent_response"
            ),
            default=0,
        )
        if peak_ctx >= ORCHESTRATOR_FRESH_FIX_CONTEXT_TOKENS:
            return (
                "",
                f"previous worker context ({peak_ctx:,} tok) exceeds "
                f"{ORCHESTRATOR_FRESH_FIX_CONTEXT_TOKENS:,} on default/orchestrator model",
            )

    return worker_conv_id, ""


async def run_fix_phase(
    coord: Coordinator,
    task: dict[str, Any],
    repo: dict[str, Any],
) -> bool:
    """Run a fix round (merge prep, agent turn, commit/push, optional draft PR finalization)."""
    task_id = int(task["id"])
    issue_num = int(task["issue_number"])
    pr_number = int(task.get("pr_number") or 0)
    had_pr_before_fix = pr_number > 0
    pr_url = str(task.get("pr_url") or "")
    round_num = int(task["round"])
    max_rounds = int(task.get("max_rounds") or 1)
    worktree_path = Path(task["worktree_dir"])
    provider = coord.resolve_task_provider_for_task(task, repo)
    agent = coord.resolve_agent(repo, is_review=False)

    coord._mark_engine_running()
    coord.db.update_task(task_id, status="fixing", phase="fix", stage="implement")
    coord._broadcast_state()

    settings = coord.db.get_settings()
    repo_path = Path(repo["path"])
    repo_is_git = is_git_repo(repo_path)
    auto_git = settings.get("auto_worktree", "true") == "true" and repo_is_git
    branch = str(task.get("branch") or "")
    human_guidance = str(task.get("human_guidance") or "")
    last_summary = str(task.get("last_summary") or "")

    merge_prep: MergePrepResult | None = None
    if auto_git and pr_number > 0 and worktree_path.is_dir():
        merge_active = await is_merge_in_progress(worktree_path)
        summary_is_conflict = last_summary.strip().lower().startswith(
            f"pr #{pr_number} has merge conflicts"
        )
        base_branch = extract_conflict_base_branch(last_summary) or await detect_default_branch(
            repo_path
        )
        if (
            merge_active
            or summary_is_conflict
            or guidance_requests_base_merge(human_guidance, base_branch)
        ):
            merge_prep = await coord._prepare_base_merge(
                worktree_path,
                branch=branch,
                base_branch=base_branch,
            )
            if merge_prep.status == "error":
                await coord._escalate_needs_human(
                    task,
                    repo,
                    issue_num,
                    pr_number,
                    f"Failed to prepare merge of `origin/{base_branch}` into "
                    f"`{branch}`: {merge_prep.error}",
                    status="needs_human",
                    extra_fields={
                        "last_summary": last_summary,
                        "blocking_issues": [merge_prep.error],
                        "human_guidance": "",
                    },
                )
                return False
            if merge_prep.status == "conflicts":
                files_note = (
                    f" ({len(merge_prep.conflicted_files)} conflicted file(s))"
                    if merge_prep.conflicted_files
                    else ""
                )
                coord._record_log(
                    f"Prepared merge of origin/{merge_prep.base_branch} into {branch}"
                    f"{files_note}; handing conflicts to worker.",
                    task_id=task_id,
                )
            elif merge_prep.status == "merged_cleanly":
                coord._record_log(
                    f"Cleanly merged origin/{merge_prep.base_branch} into {branch}.",
                    task_id=task_id,
                )
            elif merge_prep.status == "already_up_to_date":
                coord._record_log(
                    f"Branch {branch} is already up to date with "
                    f"origin/{merge_prep.base_branch}.",
                    task_id=task_id,
                )

    worker_model, _ = coord.resolve_turn_model_and_effort(repo, is_review=False)
    fix_resume_conv_id, fresh_reason = coord._resolve_fix_resume_conv_id(
        task_id,
        task.get("worker_conv_id") or "",
        worker_model=worker_model,
        settings=settings,
    )
    changed_files: list[str] = []
    if fresh_reason:
        coord._record_log(
            f"Starting fresh fix session for task #{task_id} ({fresh_reason}).",
            task_id=task_id,
            update_activity=False,
        )
        if worktree_path.is_dir() and repo_is_git:
            base_for_diff = (
                merge_prep.base_branch
                if merge_prep is not None
                else await detect_default_branch(repo_path)
            )
            changed_files = await list_changed_files(worktree_path, base_for_diff)

    prompt = build_fix_prompt(
        pr_number,
        round_num,
        last_summary,
        task.get("blocking_issues") or [],
        worktree_dir=worktree_path if auto_git else None,
        branch=branch,
        auto_git=auto_git,
        issue_number=issue_num,
        human_guidance=human_guidance,
        merge_prep=merge_prep,
        fresh_session=bool(fresh_reason),
        issue_title=str(task.get("issue_title") or ""),
        changed_files=changed_files,
    )
    result = await coord._run_turn_with_retries(
        task_id=task_id,
        repo=repo,
        agent=agent,
        kind="fix",
        round_num=round_num,
        workdir=worktree_path,
        prompt=prompt,
        schema_path=coord.worker_schema_path,
        is_review=False,
        resume_conv_id=fix_resume_conv_id,
        add_dirs=([repo_path] if (repo_is_git and not coord.resolve_sandbox(repo).enabled) else []),
    )
    if result is None:
        return False

    if result.status != "SUCCESS" or not result.structured_output:
        await coord._escalate_needs_human(
            task,
            repo,
            issue_num,
            pr_number,
            f"Fix round {round_num} failed: {result.error or 'missing structured output'}",
            status="failed",
        )
        return False

    out = result.structured_output
    fix_status = str(out.get("status") or "")
    fix_summary = str(out.get("summary") or "")
    conv_id = result.conversation_id or task.get("worker_conv_id") or ""

    if fix_status == "needs_input":
        questions = normalize_pending_questions(out.get("questions"), fallback_summary=fix_summary)
        await coord._pause_for_input(
            task,
            repo,
            questions=questions,
            summary=fix_summary or "User input required during fix round.",
            conv_id=conv_id,
            branch=branch,
            worktree_dir=str(worktree_path),
            pr_number=pr_number,
            pr_url=pr_url,
            stage="implement",
        )
        return False

    if fix_status != "done":
        await coord._escalate_needs_human(
            task,
            repo,
            issue_num,
            pr_number,
            f"Worker reported blocked during fix round {round_num}: {fix_summary}",
            status="needs_human",
            extra_fields={
                "worker_conv_id": conv_id,
                "last_summary": fix_summary,
                "human_guidance": "",
            },
        )
        return False

    if auto_git and worktree_path.is_dir():
        default_branch = (
            merge_prep.base_branch
            if merge_prep is not None
            else await detect_default_branch(repo_path)
        )
        if merge_prep is not None and merge_prep.status == "conflicts":
            fallback_title = f"merge {merge_prep.base_branch} into {branch}"
        elif pr_number <= 0:
            fallback_title = str(task.get("issue_title") or f"Issue {issue_num}")
        else:
            fallback_title = f"address PR #{pr_number} review round {round_num}"
        commit_msg = format_commit_message(
            str(out.get("commit_message") or ""),
            fallback_prefix="fix",
            fallback_title=fallback_title,
        )
        coord.db.update_task(task_id, stage="test")
        coord._broadcast_state()
        sandbox = coord.resolve_sandbox(repo)
        sb_kwargs = {"sandbox": sandbox} if sandbox.enabled else {}
        cp_res = await coord._commit_and_push_worktree(
            worktree_path,
            branch=branch,
            default_branch=default_branch,
            commit_message=commit_msg,
            push=True,
            **sb_kwargs,
        )
        if cp_res.error:
            if is_recoverable_commit_push_error(cp_res) and (round_num + 1) < max_rounds:
                stage = cp_res.error_stage.replace("_", " ")
                blocking = [f"Automated `{stage}` failed:\n{cp_res.error}"]
                coord.db.update_task(
                    task_id,
                    status="fixing",
                    phase="fix",
                    stage="implement",
                    round=round_num + 1,
                    worker_conv_id=conv_id,
                    last_summary=f"Commit/push failed in fix round {round_num} ({stage}).",
                    blocking_issues=blocking,
                    human_guidance="",
                )
                coord._record_log(
                    f"Fix round {round_num} commit/push failed ({stage}); "
                    f"continuing to round {round_num + 1}/{max_rounds}.",
                    task_id=task_id,
                )
                return True

            await coord._escalate_needs_human(
                task,
                repo,
                issue_num,
                pr_number,
                f"Failed to commit/push fix round {round_num}: {cp_res.error}",
                status="needs_human",
                extra_fields={
                    "worker_conv_id": conv_id,
                    "last_summary": fix_summary,
                    "blocking_issues": [f"Automated commit/push failed:\n{cp_res.error}"],
                    "human_guidance": "",
                },
            )
            return False

        if pr_number <= 0:
            if not cp_res.has_changes_ahead:
                await coord._escalate_needs_human(
                    task,
                    repo,
                    issue_num,
                    0,
                    f"Auto-commit/push failed: No commits ahead of {default_branch} "
                    f"for #{issue_num}.",
                    status="needs_human",
                    extra_fields={
                        "worker_conv_id": conv_id,
                        "last_summary": fix_summary,
                        "human_guidance": "",
                    },
                )
                return False

            work_item: WorkItem | None = None
            with contextlib.suppress(TaskProviderError):
                work_item = await provider.get_item(repo_path, str(issue_num))
            issue_title = (
                work_item.title
                if work_item and work_item.title
                else str(task.get("issue_title") or f"Issue {issue_num}")
            )
            finalized = await coord._finalize_draft_pr(
                task=task,
                repo=repo,
                provider=provider,
                repo_path=repo_path,
                wt_path=worktree_path,
                issue_num=issue_num,
                issue_title=issue_title,
                branch=branch,
                default_branch=default_branch,
                commit_sha=cp_res.commit_sha,
                out=out,
                summary=fix_summary,
                conv_id=conv_id,
                w_status=fix_status,
            )
            if finalized is None:
                return False
            pr_number, pr_url = finalized

    if human_guidance or coord.db.list_task_messages(task_id):
        coord.db.add_task_message(
            task_id,
            role="assistant",
            content=fix_summary or f"Applied fix round {round_num} and pushed changes.",
            mode="verify",
        )

    next_round = (round_num + 1) if had_pr_before_fix else 1
    coord.db.update_task(
        task_id,
        status="reviewing",
        phase="review",
        stage="review",
        round=next_round,
        pr_number=pr_number,
        pr_url=pr_url,
        worker_conv_id=conv_id,
        last_summary=fix_summary,
        blocking_issues=[],
        human_guidance="",
    )
    return True
