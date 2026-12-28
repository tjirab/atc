"""Implementation phase runner and draft PR finalization helper."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from atc.human_input import normalize_pending_questions, resolve_artifact_mode
from atc.prompts import build_worker_prompt
from atc.providers import DraftReviewProvider, TaskProvider, TaskProviderError, WorkItem
from atc.workflow import (
    WorktreeSetup,
    derive_branch_name,
    format_commit_message,
    format_pr_body,
    format_pr_title,
    is_git_repo,
    is_recoverable_commit_push_error,
)

if TYPE_CHECKING:
    from atc.coordinator import Coordinator


async def run_implement_phase(
    coord: Coordinator,
    task: dict[str, Any],
    repo: dict[str, Any],
    *,
    manual: bool = False,
) -> bool:
    """Run the implementation phase for a task. Return True if ready to proceed."""
    task_id = int(task["id"])
    issue_num = int(task["issue_number"])
    repo_path = Path(repo["path"])
    provider = coord.resolve_task_provider_for_task(task, repo)
    agent = coord.resolve_agent(repo, is_review=False)
    qgroup = coord.resolve_quota_group(repo, is_review=False)

    if coord._stop_requested:
        return False
    if not manual:
        if not coord._is_enabled():
            return False
        if not await coord._ensure_quota_ready(agent.name, qgroup):
            coord.db.update_task(task_id, status="waiting_quota")
            return False

    coord._mark_engine_running()
    coord.db.update_task(task_id, status="implementing", phase="implement", stage="triage")
    coord._broadcast_state()

    with contextlib.suppress(TaskProviderError):
        await provider.transition_item(
            repo_path, str(issue_num), repo["queue_label"], repo["in_progress_label"]
        )

    settings = coord.db.get_settings()
    worker_cmd = settings.get("worker_command", "")
    auto_worktree = settings.get("auto_worktree", "true") == "true"
    repo_is_git = is_git_repo(repo_path)
    sandbox = coord.resolve_sandbox(repo)

    work_item: WorkItem | None = None
    with contextlib.suppress(TaskProviderError):
        work_item = await provider.get_item(repo_path, str(issue_num))

    issue_title = (
        work_item.title
        if work_item and work_item.title
        else str(task.get("issue_title") or f"Issue {issue_num}")
    )
    issue_labels = work_item.labels if work_item else []

    wt_setup: WorktreeSetup | None = None
    turn_workdir = repo_path
    turn_add_dirs: list[Path] = []
    default_branch = "main"

    human_guidance = str(task.get("human_guidance") or "")
    artifact_mode = resolve_artifact_mode(settings, repo, task)
    if auto_worktree and repo_is_git:
        branch_name = str(task.get("branch") or "") or derive_branch_name(
            issue_num, issue_title, issue_labels
        )
        try:
            sb_kwargs = {"sandbox": sandbox} if sandbox.enabled else {}
            wt_setup = await coord._provision_worktree(repo_path, branch_name, **sb_kwargs)
        except (RuntimeError, OSError) as exc:
            await coord._escalate_needs_human(
                task,
                repo,
                issue_num,
                int(task.get("pr_number") or 0),
                f"Failed to provision worktree: {exc}",
                status="failed",
            )
            return False
        coord.db.update_task(
            task_id,
            worktree_dir=str(wt_setup.worktree_dir),
            branch=wt_setup.branch,
        )
        coord._record_log(
            f"Provisioned worktree {wt_setup.worktree_dir.name} on branch {wt_setup.branch}",
            task_id=task_id,
        )
        turn_workdir = wt_setup.worktree_dir
        turn_add_dirs = [] if sandbox.enabled else [repo_path]
        default_branch = wt_setup.default_branch
        prompt = build_worker_prompt(
            issue_num,
            command=worker_cmd,
            work_item=work_item,
            worktree_dir=wt_setup.worktree_dir,
            branch=wt_setup.branch,
            default_branch=default_branch,
            auto_git=True,
            human_guidance=human_guidance,
            artifact_mode=artifact_mode,
        )
    else:
        prompt = build_worker_prompt(
            issue_num,
            command=worker_cmd,
            work_item=work_item,
            human_guidance=human_guidance,
            artifact_mode=artifact_mode,
        )

    coord._workers.set_workdir(task_id, turn_workdir)
    result = await coord._run_turn_with_retries(
        task_id=task_id,
        repo=repo,
        agent=agent,
        kind="implement",
        round_num=1,
        workdir=turn_workdir,
        prompt=prompt,
        schema_path=coord.worker_schema_path,
        is_review=False,
        resume_conv_id=task.get("worker_conv_id") or "",
        add_dirs=turn_add_dirs,
    )
    if result is None:
        return False

    if result.status != "SUCCESS" or not result.structured_output:
        err_detail = result.error or "missing structured output"
        await coord._escalate_needs_human(
            task,
            repo,
            issue_num,
            int(task.get("pr_number") or 0),
            f"Worker failed during implementation: {err_detail}",
            status="failed",
        )
        return False

    out = result.structured_output
    w_status = str(out.get("status") or "")
    artifact_type = str(out.get("artifact_type") or "").strip().lower()
    plan_markdown = str(out.get("plan_markdown") or "").strip()
    pr_number = int(out.get("pr_number") or 0)
    pr_url = str(out.get("pr_url") or "")
    branch = str(out.get("branch") or (wt_setup.branch if wt_setup else ""))
    raw_wt = str(out.get("worktree_dir") or (str(wt_setup.worktree_dir) if wt_setup else ""))
    summary = str(out.get("summary") or "")

    wt_path = Path(raw_wt)
    if raw_wt and not wt_path.is_absolute():
        wt_path = (repo_path / wt_path).resolve()

    if w_status == "needs_input":
        questions = normalize_pending_questions(out.get("questions"), fallback_summary=summary)
        await coord._pause_for_input(
            task,
            repo,
            questions=questions,
            summary=summary or "Additional user input required before continuing.",
            conv_id=result.conversation_id,
            branch=branch,
            worktree_dir=str(wt_path) if raw_wt else "",
            pr_number=pr_number,
            pr_url=pr_url,
            stage="triage",
        )
        return False

    if w_status == "plan_ready" or (
        w_status == "done" and artifact_type == "plan" and plan_markdown
    ):
        plan_body = plan_markdown or summary
        if not plan_body:
            await coord._escalate_needs_human(
                task,
                repo,
                issue_num,
                pr_number,
                f"Worker returned plan_ready without plan content for #{issue_num}.",
                status="needs_human",
                extra_fields={
                    "worker_conv_id": result.conversation_id,
                    "branch": branch,
                    "worktree_dir": str(wt_path) if raw_wt else "",
                    "last_summary": summary,
                    "human_guidance": "",
                },
            )
            return False
        await coord._pause_for_plan_approval(
            task,
            repo,
            plan_markdown=plan_body,
            summary=summary or "Implementation plan ready for review.",
            conv_id=result.conversation_id,
            branch=branch,
            worktree_dir=str(wt_path) if raw_wt else "",
        )
        return False

    if w_status != "done" or not raw_wt or not wt_path.is_dir():
        await coord._escalate_needs_human(
            task,
            repo,
            issue_num,
            pr_number,
            f"Worker could not complete #{issue_num} (status={w_status}, pr={pr_number}, "
            f"worktree='{raw_wt}'). Summary: {summary}",
            status="needs_human",
            extra_fields={
                "worker_conv_id": result.conversation_id,
                "pr_number": pr_number,
                "pr_url": pr_url,
                "branch": branch,
                "worktree_dir": str(wt_path) if raw_wt else "",
                "last_summary": summary,
            },
        )
        return False

    if wt_setup is not None and pr_number <= 0:
        prefix = branch.split("/", 1)[0] if "/" in branch else "feat"
        commit_msg = format_commit_message(
            str(out.get("commit_message") or out.get("pr_title") or ""),
            fallback_prefix=prefix,
            fallback_title=issue_title,
        )
        coord.db.update_task(task_id, stage="test")
        coord._broadcast_state()
        sb_kwargs = {"sandbox": sandbox} if sandbox.enabled else {}
        cp_res = await coord._commit_and_push_worktree(
            wt_path,
            branch=branch,
            default_branch=default_branch,
            commit_message=commit_msg,
            push=True,
            **sb_kwargs,
        )
        if cp_res.error:
            round_num = int(task.get("round") or 1)
            max_rounds = int(task.get("max_rounds") or 1)
            if is_recoverable_commit_push_error(cp_res) and round_num < max_rounds:
                stage = cp_res.error_stage.replace("_", " ")
                fix_summary = (
                    f"Auto-commit/push failed during `{stage}`; "
                    "handing back to worker to resolve."
                )
                blocking = [f"Automated `{stage}` failed:\n{cp_res.error}"]
                coord.db.update_task(
                    task_id,
                    status="fixing",
                    phase="fix",
                    stage="implement",
                    round=round_num,
                    worker_conv_id=result.conversation_id,
                    branch=branch,
                    worktree_dir=str(wt_path),
                    last_verdict="REQUEST_CHANGES",
                    last_summary=fix_summary,
                    blocking_issues=blocking,
                    human_guidance="",
                )
                coord._record_log(
                    f"Commit/push failed ({stage}, round {round_num}/{max_rounds}); "
                    "handing to worker agent to resolve.",
                    task_id=task_id,
                )
                return True

            await coord._escalate_needs_human(
                task,
                repo,
                issue_num,
                0,
                f"Auto-commit/push failed: {cp_res.error}",
                status="needs_human",
                extra_fields={
                    "worker_conv_id": result.conversation_id,
                    "branch": branch,
                    "worktree_dir": str(wt_path),
                    "last_summary": summary,
                    "blocking_issues": [f"Automated commit/push failed:\n{cp_res.error}"],
                    "human_guidance": "",
                },
            )
            return False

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
                    "worker_conv_id": result.conversation_id,
                    "branch": branch,
                    "worktree_dir": str(wt_path),
                    "last_summary": summary,
                    "human_guidance": "",
                },
            )
            return False

        finalized = await coord._finalize_draft_pr(
            task=task,
            repo=repo,
            provider=provider,
            repo_path=repo_path,
            wt_path=wt_path,
            issue_num=issue_num,
            issue_title=issue_title,
            branch=branch,
            default_branch=default_branch,
            commit_sha=cp_res.commit_sha,
            out=out,
            summary=summary,
            conv_id=result.conversation_id,
            w_status=w_status,
        )
        if finalized is None:
            return False
        pr_number, pr_url = finalized

    if pr_number <= 0:
        await coord._escalate_needs_human(
            task,
            repo,
            issue_num,
            pr_number,
            f"Worker could not complete #{issue_num} (status={w_status}, pr={pr_number}, "
            f"worktree='{raw_wt}'). Summary: {summary}",
            status="needs_human",
            extra_fields={
                "worker_conv_id": result.conversation_id,
                "pr_number": pr_number,
                "pr_url": pr_url,
                "branch": branch,
                "worktree_dir": str(wt_path),
                "last_summary": summary,
                "human_guidance": "",
            },
        )
        return False

    coord.db.update_task(
        task_id,
        status="reviewing",
        phase="review",
        stage="review",
        round=1,
        worker_conv_id=result.conversation_id,
        pr_number=pr_number,
        pr_url=pr_url,
        branch=branch,
        worktree_dir=str(wt_path),
        last_summary=summary,
        last_review_summary="",
        last_review_blocking=[],
        last_reviewed_sha="",
        artifact_type="pr",
        pending_questions=[],
        human_guidance="",
    )
    coord._workers.set_workdir(task_id, wt_path)
    coord._record_log(f"Implementation ready: PR #{pr_number} ({pr_url})", task_id=task_id)
    return True


async def finalize_draft_pr(
    coord: Coordinator,
    *,
    task: dict[str, Any],
    repo: dict[str, Any],
    provider: TaskProvider,
    repo_path: Path,
    wt_path: Path,
    issue_num: int,
    issue_title: str,
    branch: str,
    default_branch: str,
    commit_sha: str,
    out: dict[str, Any],
    summary: str,
    conv_id: str,
    w_status: str = "done",
) -> tuple[int, str] | None:
    """Run repo verification checks and create a draft PR via the task provider."""
    task_id = int(task["id"])
    coord.db.update_task(task_id, stage="test")
    coord._broadcast_state()
    sandbox = coord.resolve_sandbox(repo)
    sb_kwargs = {"sandbox": sandbox} if sandbox.enabled else {}
    check_res = await coord._run_repo_checks(wt_path, **sb_kwargs)
    if check_res is not None and commit_sha:
        coord._last_check_results[task_id] = (commit_sha, check_res)

    if not isinstance(provider, DraftReviewProvider):
        await coord._escalate_needs_human(
            task,
            repo,
            issue_num,
            0,
            f"Worker could not complete #{issue_num} (status={w_status}, pr=0, "
            f"worktree='{wt_path}'). Summary: {summary}",
            status="needs_human",
            extra_fields={
                "worker_conv_id": conv_id,
                "pr_number": 0,
                "pr_url": "",
                "branch": branch,
                "worktree_dir": str(wt_path),
                "last_summary": summary,
                "human_guidance": "",
            },
        )
        return None

    prefix = branch.split("/", 1)[0] if "/" in branch else "feat"
    pr_title = format_pr_title(
        str(out.get("pr_title") or out.get("commit_message") or ""),
        fallback_prefix=prefix,
        fallback_title=issue_title,
    )
    pr_changes = [str(x) for x in (out.get("pr_changes") or []) if isinstance(x, str)]
    verification_notes = [
        str(x) for x in (out.get("verification_notes") or []) if isinstance(x, str)
    ]
    pr_body = format_pr_body(
        wt_path,
        issue_id=issue_num,
        summary=summary,
        changes=pr_changes,
        verification_notes=verification_notes,
        check_result=check_res,
    )
    try:
        pr_number, pr_url = await provider.create_draft_review(
            repo_path,
            branch=branch,
            base_branch=default_branch,
            title=pr_title,
            body=pr_body,
        )
    except TaskProviderError as exc:
        await coord._escalate_needs_human(
            task,
            repo,
            issue_num,
            0,
            f"Draft PR creation failed: {exc}",
            status="needs_human",
            extra_fields={
                "worker_conv_id": conv_id,
                "branch": branch,
                "worktree_dir": str(wt_path),
                "last_summary": summary,
                "human_guidance": "",
            },
        )
        return None

    if int(pr_number or 0) <= 0:
        await coord._escalate_needs_human(
            task,
            repo,
            issue_num,
            0,
            f"Draft PR creation returned invalid PR number ({pr_number}) for #{issue_num}.",
            status="needs_human",
            extra_fields={
                "worker_conv_id": conv_id,
                "branch": branch,
                "worktree_dir": str(wt_path),
                "last_summary": summary,
                "human_guidance": "",
            },
        )
        return None

    return int(pr_number), str(pr_url or "")
