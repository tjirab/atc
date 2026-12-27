"""Turn execution loop, streaming step handler, retry policy, and escalation helper."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from atc.agents import AgentProvider, AgentTurnRequest, AgentTurnResult, TokenUsage
from atc.escalation import format_escalation_comment
from atc.events import extract_step_label, send_desktop_notification, utc_iso
from atc.progress import infer_step_stage
from atc.providers import TaskProviderError
from atc.turn_diagnostics import (
    TERMINAL_STEP_STATES,
    TurnStepTracker,
    diagnose_turn_outcome,
)

if TYPE_CHECKING:
    from atc.coordinator import Coordinator


def resolve_turn_mode(kind: str, settings: dict[str, str]) -> str:
    """Select per-phase agy execution mode (defaulting all phases to auto)."""
    if kind == "review":
        return settings.get("review_agy_mode") or settings.get("agy_mode") or "auto"
    if kind in ("fix", "followup"):
        return settings.get("fix_agy_mode") or settings.get("agy_mode") or "auto"
    return settings.get("agy_mode") or "auto"


def make_turn_event_handler(
    coord: Coordinator,
    *,
    task_id: int,
    turn_id: int,
    step_usages: dict[int, TokenUsage],
    turn_mono_start: float,
    step_first_seen: dict[int, float],
    turn_kind: str = "",
    initial_stage: str = "",
    on_text_delta: Callable[[int, str], Awaitable[None]] | None = None,
    step_tracker: TurnStepTracker | None = None,
) -> Callable[[dict[str, Any]], Awaitable[None]]:
    """Build an async stream-event callback for recording steps and publishing activity."""
    current_stage = [initial_stage]

    async def on_event(ev: dict[str, Any]) -> None:
        ev_type = ev.get("event")
        if ev_type == "init":
            cid = ev.get("conversation_id") or ""
            coord._set_activity(
                f"Session initialized ({cid[:8]})",
                task_id=task_id,
                publish=True,
                record=True,
            )
        elif ev_type == "step_update":
            step = ev.get("step_update") or {}
            step_index = int(step.get("step_index") or 0)
            step_type = str(step.get("step_type") or "step")
            state = str(step.get("state") or "")
            tool = str(step.get("tool_name") or step.get("tool") or "")
            duration = float(step.get("duration_seconds") or 0.0)
            now_offset = max(0.0, asyncio.get_running_loop().time() - turn_mono_start)
            step_first_seen.setdefault(step_index, now_offset)
            step_usage = TokenUsage()
            if isinstance(step.get("usage"), dict):
                step_usage = TokenUsage.from_dict(step["usage"])
                step_usages[step_index] = step_usage
                live_tokens = {
                    "input_tokens": sum(u.input_tokens for u in step_usages.values()),
                    "output_tokens": sum(u.output_tokens for u in step_usages.values()),
                    "thinking_tokens": sum(u.thinking_tokens for u in step_usages.values()),
                    "cache_read_tokens": sum(u.cache_read_tokens for u in step_usages.values()),
                    "total_tokens": sum(u.total_tokens for u in step_usages.values()),
                }
                coord._workers.set_turn_tokens(task_id, live_tokens)

            if on_text_delta is not None:
                delta = step.get("text_delta")
                if isinstance(delta, str) and delta:
                    await on_text_delta(step_index, delta)

            step_label = extract_step_label(step)
            if turn_kind in ("implement", "fix", "review"):
                next_stage = infer_step_stage(
                    step_type,
                    tool,
                    step_label,
                    current_stage=current_stage[0],
                    turn_kind=turn_kind,
                    step_index=step_index,
                )
                if next_stage != current_stage[0]:
                    current_stage[0] = next_stage
                    coord.db.update_task(task_id, stage=next_stage)
                    coord._broadcast_state()

            terminal = state.upper() in TERMINAL_STEP_STATES
            if terminal:
                if step_tracker is not None:
                    step_tracker.record(step, label=step_label)
                raw_start_offset = step.get("start_offset_seconds")
                if raw_start_offset is not None:
                    start_offset: float | None = max(0.0, float(raw_start_offset))
                elif duration > 0:
                    start_offset = (
                        round(max(0.0, now_offset - duration), 3)
                        if now_offset >= duration * 0.5
                        else None
                    )
                else:
                    start_offset = round(step_first_seen.get(step_index, now_offset), 3)

                coord.db.record_turn_step(
                    turn_id,
                    task_id,
                    step_index=step_index,
                    step_type=step_type,
                    tool_name=tool,
                    label=step_label,
                    state=state,
                    duration_seconds=duration,
                    start_offset_seconds=start_offset,
                    input_tokens=step_usage.input_tokens,
                    output_tokens=step_usage.output_tokens,
                    thinking_tokens=step_usage.thinking_tokens,
                    cache_read_tokens=step_usage.cache_read_tokens,
                    total_tokens=step_usage.total_tokens,
                )

            head = f"{step_type} ({tool})" if tool else step_type
            dur_tag = f" · {duration:.1f}s" if duration > 0 else ""
            has_ctx = terminal and step_label != (tool or step_type)
            ctx = f" {step_label[:70]}" if has_ctx else ""
            coord._set_activity(
                f"Step {step_index}: {head} [{state}{dur_tag}]{ctx}",
                task_id=task_id,
                publish=True,
                record=terminal,
                tokens=coord._workers.get_turn_tokens(task_id),
            )

    return on_event


async def run_turn_with_retries(
    coord: Coordinator,
    *,
    task_id: int,
    repo: dict[str, Any],
    agent: AgentProvider,
    kind: str,
    round_num: int,
    workdir: Path,
    prompt: str,
    schema_path: Path,
    is_review: bool,
    resume_conv_id: str,
    add_dirs: list[Path] | None = None,
) -> AgentTurnResult | None:
    """Execute an agent turn with quota-aware retries (up to 3 attempts)."""
    settings = coord.db.get_settings()
    model, effort = coord.resolve_turn_model_and_effort(repo, is_review=is_review)
    timeout = (
        settings.get("review_timeout") or "20m"
        if is_review
        else settings.get("worker_timeout") or "30m"
    )
    qgroup = coord.resolve_quota_group(repo, is_review=is_review)

    mode = coord._resolve_turn_mode(kind, settings)
    skip_perms = settings.get("skip_permissions") == "true"

    current_resume = resume_conv_id
    outcome: AgentTurnResult | None = None
    for attempt in range(1, 4):
        coord._workers.reset_turn_tokens(task_id)
        turn_id = coord.db.create_turn(
            task_id,
            kind=kind,
            round_num=round_num,
            agent_provider=agent.name,
            model=model,
            conversation_id=current_resume,
        )
        coord._record_log(
            f"Starting {kind} turn via {agent.name} (round {round_num}, attempt {attempt})...",
            task_id=task_id,
        )

        step_usages: dict[int, TokenUsage] = {}
        step_tracker = TurnStepTracker()
        turn_mono_start = asyncio.get_running_loop().time()
        step_first_seen: dict[int, float] = {}
        initial_stage = str((coord.db.get_task(task_id) or {}).get("stage") or "")
        on_event = coord._make_turn_event_handler(
            task_id=task_id,
            turn_id=turn_id,
            step_usages=step_usages,
            turn_mono_start=turn_mono_start,
            step_first_seen=step_first_seen,
            turn_kind=kind,
            initial_stage=initial_stage,
            step_tracker=step_tracker,
        )

        turn_resume_id = current_resume
        sandbox = coord.resolve_sandbox(repo)
        req = AgentTurnRequest(
            workdir=workdir,
            prompt=prompt,
            schema_path=schema_path,
            timeout=timeout,
            mode=mode,
            model=model,
            effort=effort,
            resume_conv_id=turn_resume_id,
            skip_permissions=skip_perms,
            add_dirs=[] if sandbox.enabled else list(add_dirs or []),
            sandbox=sandbox,
        )

        turn_task = asyncio.create_task(agent.run_turn(req, on_event=on_event))
        coord._workers.set_turn_task(task_id, turn_task)
        try:
            result = await turn_task
        except asyncio.CancelledError:
            toks = coord._workers.get_turn_tokens(task_id)
            coord.db.finish_turn(
                turn_id,
                status="cancelled",
                input_tokens=toks["input_tokens"],
                output_tokens=toks["output_tokens"],
                thinking_tokens=toks["thinking_tokens"],
                cache_read_tokens=toks["cache_read_tokens"],
                total_tokens=toks["total_tokens"],
                error_message="Cancelled",
            )
            raise
        finally:
            coord._workers.clear_turn_task(task_id)

        if result.conversation_id:
            current_resume = result.conversation_id
            if not is_review:
                coord.db.update_task(task_id, worker_conv_id=current_resume)

        is_valid, diag_error, clear_structured = diagnose_turn_outcome(
            result=result,
            tracker=step_tracker,
            schema_required=req.schema_path is not None,
            resumed=bool(turn_resume_id),
            agent_name=agent.name,
            mode=mode,
            skip_permissions=skip_perms,
        )
        if clear_structured:
            result.structured_output = None
        if not is_valid:
            result.error = diag_error
            result.status = "ERROR"

        verdict = ""
        summary = ""
        if isinstance(result.structured_output, dict):
            verdict = str(result.structured_output.get("verdict") or "")
            summary = str(result.structured_output.get("summary") or "")

        coord.db.finish_turn(
            turn_id,
            status="success" if is_valid else "error",
            conversation_id=result.conversation_id,
            verdict=verdict,
            summary=summary,
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            thinking_tokens=result.usage.thinking_tokens,
            cache_read_tokens=result.usage.cache_read_tokens,
            total_tokens=result.usage.total_tokens,
            num_turns=result.num_turns,
            duration_seconds=result.duration_seconds,
            error_message=diag_error if not is_valid else result.error,
        )
        coord._broadcast_state()

        outcome = result
        if is_valid:
            break

        if result.is_quota_error and attempt < 3:
            coord._record_log(
                f"Hit rate/quota limit during {kind} (attempt {attempt}/3); waiting...",
                task_id=task_id,
            )
            if not await coord._ensure_quota_ready(agent.name, qgroup):
                coord.db.update_task(task_id, status="waiting_quota")
                return None
            await coord._sleep_wakeable(120.0)
            if coord._stop_requested or not coord._is_enabled():
                return None
            continue

        break

    return outcome


async def escalate_needs_human(
    coord: Coordinator,
    task: dict[str, Any],
    repo: dict[str, Any],
    issue_number: int,
    pr_number: int,
    reason: str,
    *,
    status: str = "needs_human",
    extra_fields: dict[str, Any] | None = None,
) -> None:
    """Transition a task to `needs_human`/`failed`, post a bounded comment, and notify."""
    task_id = int(task["id"])
    repo_path = Path(repo["path"])
    provider = coord.resolve_task_provider_for_task(task, repo)
    with contextlib.suppress(TaskProviderError):
        await provider.transition_item(
            repo_path, str(issue_number), repo["in_progress_label"], repo["needs_human_label"]
        )
    task_snapshot = {
        **task,
        **(extra_fields or {}),
        "status": status,
        "error_message": reason,
        "pr_number": pr_number,
    }
    comment_body = format_escalation_comment(task_snapshot, reason)
    with contextlib.suppress(TaskProviderError):
        if pr_number > 0:
            await provider.post_comment(repo_path, "pr", str(pr_number), comment_body)
        else:
            await provider.post_comment(repo_path, "issue", str(issue_number), comment_body)

    fields: dict[str, Any] = {
        "status": status,
        "error_message": reason,
        "finished_at": utc_iso(),
    }
    if extra_fields:
        fields.update(extra_fields)
    coord.db.update_task(task_id, **fields)
    coord._record_log(f"Task #{task_id} flagged {status}: {reason[:120]}", task_id=task_id)
    send_desktop_notification(
        f"atc ({repo['name']})", f"Issue #{issue_number} needs human attention"
    )
