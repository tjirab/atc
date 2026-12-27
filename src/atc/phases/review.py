"""Code review phase runner with pre-review checks, delta diffs, and CI gating."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from atc.ci_gate import (
    format_ci_blocking_issues,
    format_ci_failure_summary,
    merge_conflict_blocking_issue,
)
from atc.events import send_desktop_notification, utc_iso
from atc.prompts import build_review_prompt
from atc.providers import (
    FollowupItemProvider,
    ReviewContext,
    ReviewContextProvider,
    ReviewUpdateProvider,
    TaskProviderError,
    WorkItem,
)
from atc.workflow import (
    CheckResult,
    detect_default_branch,
    get_git_diff_between,
    get_head_sha,
    is_git_repo,
    is_merge_in_progress,
    update_pr_body_verification,
)

if TYPE_CHECKING:
    from atc.coordinator import Coordinator


async def run_review_phase(
    coord: Coordinator,
    task: dict[str, Any],
    repo: dict[str, Any],
) -> bool:
    """Run fresh code review. Return True if task reached a terminal state."""
    task_id = int(task["id"])
    issue_num = int(task["issue_number"])
    pr_number = int(task["pr_number"])
    round_num = int(task["round"])
    max_rounds = int(task["max_rounds"])
    repo_path = Path(repo["path"])
    worktree_path = Path(task["worktree_dir"])
    provider = coord.resolve_task_provider_for_task(task, repo)
    agent = coord.resolve_agent(repo, is_review=True)

    coord.engine_state = "running"
    coord.db.update_task(task_id, status="reviewing", phase="review")
    coord._broadcast_state()

    settings = coord.db.get_settings()
    review_cmd = settings.get("review_command", "")
    repo_is_git = is_git_repo(repo_path)
    auto_git = settings.get("auto_worktree", "true") == "true" and repo_is_git

    if worktree_path.is_dir() and repo_is_git and await is_merge_in_progress(worktree_path):
        base_branch = await detect_default_branch(repo_path)
        conflict_summary = (
            f"PR #{pr_number} has merge conflicts with `{base_branch}` "
            "(unresolved merge in worktree)."
        )
        conflict_blocking = [
            merge_conflict_blocking_issue(pr_number, base_branch, auto_git=auto_git)
        ]
        coord._record_log(conflict_summary, task_id=task_id)
        if round_num >= max_rounds:
            await coord._escalate_needs_human(
                task,
                repo,
                issue_num,
                pr_number,
                f"{conflict_summary}\n\n- {conflict_blocking[0]}",
                status="needs_human",
                extra_fields={
                    "last_verdict": "REQUEST_CHANGES",
                    "last_summary": conflict_summary,
                    "blocking_issues": conflict_blocking,
                },
            )
            return True
        coord.db.update_task(
            task_id,
            status="fixing",
            phase="fix",
            stage="implement",
            last_verdict="REQUEST_CHANGES",
            last_summary=conflict_summary,
            blocking_issues=conflict_blocking,
        )
        return False

    check_res: CheckResult | None = None
    head_sha = ""
    if worktree_path.is_dir():
        head_sha = await get_head_sha(worktree_path)
        cached = coord._last_check_results.get(task_id)
        if head_sha and cached is not None and cached[0] == head_sha:
            check_res = cached[1]
        else:
            coord.db.update_task(task_id, stage="test")
            coord._broadcast_state()
            sandbox = coord.resolve_sandbox(repo)
            sb_kwargs = {"sandbox": sandbox} if sandbox.enabled else {}
            check_res = await coord._run_repo_checks(worktree_path, **sb_kwargs)
            if check_res is not None and head_sha:
                coord._last_check_results[task_id] = (head_sha, check_res)
    if check_res is not None and not check_res.passed:
        summary = f"Pre-review automated checks failed ({check_res.failed_command})."
        blocking = [f"Automated check `{check_res.failed_command}` failed:\n{check_res.output}"]
        coord._record_log(
            f"Pre-review checks failed for PR #{pr_number}: {check_res.failed_command}",
            task_id=task_id,
        )
        if round_num >= max_rounds:
            comment = (
                f"Automated checks failed on PR #{pr_number} after {max_rounds} rounds.\n\n"
                f"**Summary**: {summary}\n\n"
                f"**Blocking Issues**:\n- {blocking[0]}"
            )
            await coord._escalate_needs_human(
                task,
                repo,
                issue_num,
                pr_number,
                comment,
                status="needs_human",
                extra_fields={
                    "last_verdict": "REQUEST_CHANGES",
                    "last_summary": summary,
                    "blocking_issues": blocking,
                },
            )
            return True
        coord.db.update_task(
            task_id,
            status="fixing",
            phase="fix",
            stage="implement",
            last_verdict="REQUEST_CHANGES",
            last_summary=summary,
            blocking_issues=blocking,
        )
        return False

    coord.db.update_task(task_id, stage="review")
    coord._broadcast_state()

    pr_context: ReviewContext | None = None
    if isinstance(provider, ReviewContextProvider):
        with contextlib.suppress(TaskProviderError):
            pr_context = await provider.get_review_context(repo_path, str(pr_number))

    if pr_context and (
        pr_context.get("mergeable") == "CONFLICTING"
        or pr_context.get("merge_state_status") == "DIRTY"
    ):
        base_branch = str(pr_context.get("base_branch") or "main").strip() or "main"
        conflict_summary = (
            f"PR #{pr_number} has merge conflicts with `{base_branch}` "
            "(CI checks cannot run until resolved)."
        )
        conflict_blocking = [
            merge_conflict_blocking_issue(pr_number, base_branch, auto_git=auto_git)
        ]
        coord._record_log(conflict_summary, task_id=task_id)
        if round_num >= max_rounds:
            await coord._escalate_needs_human(
                task,
                repo,
                issue_num,
                pr_number,
                f"{conflict_summary}\n\n- {conflict_blocking[0]}",
                status="needs_human",
                extra_fields={
                    "last_verdict": "REQUEST_CHANGES",
                    "last_summary": conflict_summary,
                    "blocking_issues": conflict_blocking,
                },
            )
            return True
        coord.db.update_task(
            task_id,
            status="fixing",
            phase="fix",
            stage="implement",
            last_verdict="REQUEST_CHANGES",
            last_summary=conflict_summary,
            blocking_issues=conflict_blocking,
        )
        return False

    if check_res is not None and pr_context and isinstance(provider, ReviewUpdateProvider):
        existing_body = str(pr_context.get("body") or "")
        updated_body = update_pr_body_verification(existing_body, check_res)
        if updated_body != existing_body:
            with contextlib.suppress(TaskProviderError):
                await provider.update_review(repo_path, str(pr_number), body=updated_body)
                pr_context["body"] = updated_body

    issue_context: WorkItem | None = None
    if pr_context or (settings.get("auto_worktree", "true") == "true" and repo_is_git):
        with contextlib.suppress(TaskProviderError):
            issue_context = await provider.get_item(repo_path, str(issue_num))

    previous_review: dict[str, Any] | None = None
    prev_rev_summary = str(task.get("last_review_summary") or "").strip()
    prev_rev_blocking = list(task.get("last_review_blocking") or [])
    if round_num > 1 and (prev_rev_summary or prev_rev_blocking):
        prev_sha = str(task.get("last_reviewed_sha") or "").strip()
        delta_diff = (
            await get_git_diff_between(worktree_path, prev_sha, head_sha or "HEAD")
            if (prev_sha and worktree_path.is_dir() and repo_is_git)
            else ""
        )
        previous_review = {
            "round": round_num - 1,
            "summary": prev_rev_summary,
            "blocking_issues": prev_rev_blocking,
            "fix_summary": str(task.get("last_summary") or "").strip(),
            "reviewed_sha": prev_sha,
            "delta_diff": delta_diff,
        }

    prompt = build_review_prompt(
        pr_number,
        repo["queue_label"],
        command=review_cmd,
        pr_context=pr_context,
        check_result=check_res,
        issue_context=issue_context,
        previous_review=previous_review,
    )
    result = await coord._run_turn_with_retries(
        task_id=task_id,
        repo=repo,
        agent=agent,
        kind="review",
        round_num=round_num,
        workdir=worktree_path,
        prompt=prompt,
        schema_path=coord.review_schema_path,
        is_review=True,
        resume_conv_id="",
        add_dirs=([repo_path] if (repo_is_git and not coord.resolve_sandbox(repo).enabled) else []),
    )
    if result is None:
        return True

    if result.status != "SUCCESS" or not result.structured_output:
        await coord._escalate_needs_human(
            task,
            repo,
            issue_num,
            pr_number,
            f"Review round {round_num} failed: {result.error or 'missing structured output'}",
            status="failed",
        )
        return True

    out = result.structured_output
    verdict = str(out.get("verdict") or "")
    blocking = [str(x) for x in (out.get("blocking_issues") or [])]
    summary = str(out.get("summary") or "")

    non_blocking = out.get("non_blocking_issues") or []
    if non_blocking and isinstance(provider, FollowupItemProvider):
        excluded = {
            str(repo.get(k) or "").strip()
            for k in (
                "queue_label",
                "in_progress_label",
                "pr_open_label",
                "needs_human_label",
            )
            if str(repo.get(k) or "").strip()
        }
        created_urls: list[str] = []
        for item in non_blocking:
            if not isinstance(item, dict):
                continue
            nb_title = str(item.get("title") or "").strip()
            nb_body = str(item.get("body") or "").strip()
            if not nb_title:
                continue
            with contextlib.suppress(TaskProviderError):
                url = await provider.create_followup_item(
                    repo_path,
                    title=nb_title,
                    body=nb_body or nb_title,
                    excluded_labels=excluded,
                )
                if url:
                    created_urls.append(url)
        if created_urls:
            coord._record_log(
                f"Triaged {len(created_urls)} non-blocking follow-up issue(s).",
                task_id=task_id,
            )

    coord._record_log(
        f"Review round {round_num}/{max_rounds} ({agent.name}): "
        f"verdict={verdict}, blocking={len(blocking)}",
        task_id=task_id,
    )

    if verdict == "APPROVE" and len(blocking) == 0:
        ci_res = await coord._wait_for_ci_checks(
            task_id=task_id,
            pr_number=pr_number,
            repo_path=repo_path,
            worktree_path=worktree_path,
            provider=provider,
        )
        if ci_res is not None:
            if ci_res.status == "failed":
                ci_summary = format_ci_failure_summary(pr_number, ci_res)
                ci_blocking = format_ci_blocking_issues(
                    ci_res, pr_number=pr_number, auto_git=auto_git
                )
                coord._record_log(ci_summary, task_id=task_id)
                if round_num >= max_rounds:
                    bullets = "\n".join(f"- {item}" for item in ci_blocking)
                    await coord._escalate_needs_human(
                        task,
                        repo,
                        issue_num,
                        pr_number,
                        f"{ci_summary}\n\n{bullets}",
                        status="needs_human",
                        extra_fields={
                            "last_verdict": "REQUEST_CHANGES",
                            "last_summary": ci_summary,
                            "last_review_summary": ci_summary,
                            "last_review_blocking": ci_blocking,
                            "last_reviewed_sha": head_sha,
                            "blocking_issues": ci_blocking,
                        },
                    )
                    return True
                coord.db.update_task(
                    task_id,
                    status="fixing",
                    phase="fix",
                    stage="implement",
                    last_verdict="REQUEST_CHANGES",
                    last_summary=ci_summary,
                    last_review_summary=ci_summary,
                    last_review_blocking=ci_blocking,
                    last_reviewed_sha=head_sha,
                    blocking_issues=ci_blocking,
                )
                return False
            if ci_res.status in ("pending", "error"):
                reason = (
                    f"CI checks timed out on PR #{pr_number}: {ci_res.summary}"
                    if ci_res.status == "pending"
                    else f"CI checks could not be verified on PR #{pr_number}: {ci_res.summary}"
                )
                await coord._escalate_needs_human(
                    task,
                    repo,
                    issue_num,
                    pr_number,
                    reason,
                    status="needs_human",
                    extra_fields={
                        "last_verdict": verdict,
                        "last_summary": reason,
                        "last_review_summary": reason,
                        "last_review_blocking": [reason],
                        "last_reviewed_sha": head_sha,
                        "blocking_issues": [reason],
                    },
                )
                return True
            if ci_res.status == "passed":
                coord._record_log(
                    f"CI checks passed on PR #{pr_number}: {ci_res.summary}",
                    task_id=task_id,
                )

        await provider.mark_review_ready(repo_path, str(pr_number))
        with contextlib.suppress(TaskProviderError):
            await provider.transition_item(
                repo_path, str(issue_num), repo["in_progress_label"], repo["pr_open_label"]
            )
        coord.db.update_task(
            task_id,
            status="approved",
            phase="done",
            stage="done",
            last_verdict=verdict,
            last_summary=summary,
            last_review_summary=summary,
            last_review_blocking=blocking,
            last_reviewed_sha=head_sha,
            blocking_issues=[],
            finished_at=utc_iso(),
        )
        send_desktop_notification(
            f"atc ({repo['name']})",
            f"PR #{pr_number} for #{issue_num} approved and ready",
        )
        coord._record_log(
            f"PR #{pr_number} marked ready for review ({task['pr_url']}).", task_id=task_id
        )
        return True

    if round_num >= max_rounds:
        bullets = "\n".join(f"- {item}" for item in blocking) or "- (none listed)"
        comment = (
            f"Automated review did not approve PR #{pr_number} after {max_rounds} rounds.\n\n"
            f"**Last Verdict**: `{verdict}`\n"
            f"**Summary**: {summary}\n\n"
            f"**Remaining Blocking Issues**:\n{bullets}"
        )
        await coord._escalate_needs_human(
            task,
            repo,
            issue_num,
            pr_number,
            comment,
            status="needs_human",
            extra_fields={
                "last_verdict": verdict,
                "last_summary": summary,
                "last_review_summary": summary,
                "last_review_blocking": blocking,
                "last_reviewed_sha": head_sha,
                "blocking_issues": blocking,
            },
        )
        return True

    coord.db.update_task(
        task_id,
        status="fixing",
        phase="fix",
        stage="implement",
        last_verdict=verdict,
        last_summary=summary,
        last_review_summary=summary,
        last_review_blocking=blocking,
        last_reviewed_sha=head_sha,
        blocking_issues=blocking,
    )
    return False
