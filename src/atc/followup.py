"""In-task follow-up chat execution and re-verification queuing."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any

from atc.agents import AgentTurnRequest, TokenUsage
from atc.db import ACTIVE_TASK_STATUSES
from atc.events import CoordinatorConflictError
from atc.prompts import build_followup_prompt
from atc.turn_diagnostics import TurnStepTracker, diagnose_followup_outcome
from atc.workflow import is_git_repo

if TYPE_CHECKING:
    from atc.coordinator import Coordinator


class FollowupRunner:
    """Handles conversational follow-up turns and fix/review/CI re-verification."""

    def __init__(self, coord: Coordinator) -> None:
        self._coord = coord

    async def run_followup_chat(
        self,
        task: dict[str, Any],
        repo: dict[str, Any],
        workdir: Path,
        message: str,
        user_msg: dict[str, Any],
    ) -> None:
        """Execute a streaming follow-up chat turn inside the task worktree."""
        task_id = int(task["id"])
        repo_path = Path(str(repo["path"]))
        agent = self._coord.resolve_agent(repo, is_review=False)
        settings = self._coord.db.get_settings()
        model, effort = self._coord.resolve_turn_model_and_effort(repo, is_review=False)
        timeout = settings.get("worker_timeout") or "30m"
        mode = self._coord._resolve_turn_mode("followup", settings)
        skip_perms = settings.get("skip_permissions") == "true"
        resume_conv_id = str(task.get("worker_conv_id") or "")
        round_num = int(task.get("round") or 1)
        prev_engine_state = self._coord.engine_state

        self._coord._mark_engine_running()
        self._coord._workers.reset_turn_tokens(task_id)
        turn_id = self._coord.db.create_turn(
            task_id,
            kind="followup",
            round_num=round_num,
            agent_provider=agent.name,
            model=model,
            conversation_id=resume_conv_id,
        )
        self._coord._record_log(
            f"Starting follow-up chat via {agent.name} for task #{task_id}...",
            task_id=task_id,
        )
        self._coord._broadcast_state()
        self._coord.bus.publish(
            "followup_started",
            {"task_id": task_id, "turn_id": turn_id, "user_message": user_msg},
        )

        step_usages: dict[int, TokenUsage] = {}
        step_first_seen: dict[int, float] = {}
        turn_mono_start = asyncio.get_running_loop().time()
        streamed_chunks: list[str] = []

        async def on_text_delta(step_index: int, delta: str) -> None:
            streamed_chunks.append(delta)
            self._coord.bus.publish(
                "followup_delta",
                {
                    "task_id": task_id,
                    "turn_id": turn_id,
                    "step_index": step_index,
                    "text_delta": delta,
                },
            )

        step_tracker = TurnStepTracker()
        on_event = self._coord._make_turn_event_handler(
            task_id=task_id,
            turn_id=turn_id,
            step_usages=step_usages,
            turn_mono_start=turn_mono_start,
            step_first_seen=step_first_seen,
            on_text_delta=on_text_delta,
            step_tracker=step_tracker,
        )

        prompt = build_followup_prompt(task, message, workdir=workdir)
        sandbox = self._coord.resolve_sandbox(repo)
        add_dirs = (
            [repo_path]
            if (workdir != repo_path and is_git_repo(repo_path) and not sandbox.enabled)
            else []
        )
        req = AgentTurnRequest(
            workdir=workdir,
            prompt=prompt,
            schema_path=None,
            timeout=timeout,
            mode=mode,
            model=model,
            effort=effort,
            resume_conv_id=resume_conv_id,
            skip_permissions=skip_perms,
            add_dirs=add_dirs,
            sandbox=sandbox,
        )

        turn_task = asyncio.create_task(agent.run_turn(req, on_event=on_event))
        self._coord._workers.set_turn_task(task_id, turn_task)
        try:
            result = await turn_task
            if result.conversation_id:
                self._coord.db.update_task(task_id, worker_conv_id=result.conversation_id)
            turn_status, reply, turn_error = diagnose_followup_outcome(
                result=result,
                streamed_text="".join(streamed_chunks),
                tracker=step_tracker,
                agent_name=agent.name,
                mode=mode,
                skip_permissions=skip_perms,
            )
            self._coord.db.finish_turn(
                turn_id,
                status=turn_status,
                conversation_id=result.conversation_id,
                summary=reply[:400],
                input_tokens=result.usage.input_tokens,
                output_tokens=result.usage.output_tokens,
                thinking_tokens=result.usage.thinking_tokens,
                cache_read_tokens=result.usage.cache_read_tokens,
                total_tokens=result.usage.total_tokens,
                num_turns=result.num_turns,
                duration_seconds=result.duration_seconds,
                error_message=turn_error,
            )
            msg_role = "assistant" if turn_status == "success" else "system"
            saved_msg = self._coord.db.add_task_message(
                task_id,
                role=msg_role,
                content=reply,
                turn_id=turn_id,
                mode="chat",
            )
            self._coord.bus.publish(
                "followup_finished",
                {
                    "task_id": task_id,
                    "turn_id": turn_id,
                    "status": turn_status,
                    "message": saved_msg,
                    "error": turn_error,
                },
            )
            self._coord._record_log(
                f"Follow-up chat finished for task #{task_id} ({turn_status}).",
                task_id=task_id,
                update_activity=False,
            )
        except asyncio.CancelledError:
            toks = self._coord._workers.get_turn_tokens(task_id)
            self._coord.db.finish_turn(
                turn_id,
                status="cancelled",
                input_tokens=toks["input_tokens"],
                output_tokens=toks["output_tokens"],
                thinking_tokens=toks["thinking_tokens"],
                cache_read_tokens=toks["cache_read_tokens"],
                total_tokens=toks["total_tokens"],
                error_message="Cancelled",
            )
            if self._coord._workers.is_cancel_requested(task_id):
                cancel_msg = self._coord.db.add_task_message(
                    task_id,
                    role="system",
                    content="Follow-up cancelled by user.",
                    turn_id=turn_id,
                    mode="chat",
                )
                self._coord.bus.publish(
                    "followup_finished",
                    {
                        "task_id": task_id,
                        "turn_id": turn_id,
                        "status": "cancelled",
                        "message": cancel_msg,
                        "error": "Cancelled by user",
                    },
                )
                self._coord._record_log(
                    f"Follow-up chat cancelled for task #{task_id}.", task_id=task_id
                )
            else:
                raise
        except Exception as exc:
            err = str(exc)
            toks = self._coord._workers.get_turn_tokens(task_id)
            self._coord.db.finish_turn(
                turn_id,
                status="error",
                input_tokens=toks["input_tokens"],
                output_tokens=toks["output_tokens"],
                thinking_tokens=toks["thinking_tokens"],
                cache_read_tokens=toks["cache_read_tokens"],
                total_tokens=toks["total_tokens"],
                error_message=err,
            )
            err_msg = self._coord.db.add_task_message(
                task_id,
                role="system",
                content=f"Follow-up turn error: {err}",
                turn_id=turn_id,
                mode="chat",
            )
            self._coord.bus.publish(
                "followup_finished",
                {
                    "task_id": task_id,
                    "turn_id": turn_id,
                    "status": "error",
                    "message": err_msg,
                    "error": err,
                },
            )
            self._coord._record_log(
                f"Follow-up chat error for task #{task_id}: {err}",
                task_id=task_id,
                update_activity=False,
            )
        finally:
            self._coord._workers.clear_turn_task(task_id)
            self._coord._workers.finish_slot(task_id)
            self._coord._reconcile_engine_state(
                manual=True, prev_engine_state=prev_engine_state
            )
            self._coord._wake_event.set()
            self._coord._broadcast_state()

    async def followup_task(
        self, task_id: int, message: str, *, reverify: bool = False
    ) -> dict[str, Any]:
        """Send an in-task follow-up chat message or queue a fix+review+CI re-verification."""
        task = self._coord.db.get_task(task_id)
        if not task:
            raise LookupError(f"Task {task_id} not found")
        repo = self._coord.db.get_repo(int(task["repo_id"]))
        if not repo:
            raise ValueError(f"Repository for task {task_id} not found")
        clean_msg = message.strip()
        if not clean_msg:
            raise ValueError("Follow-up message cannot be empty")
        if task["status"] in ACTIVE_TASK_STATUSES or self._coord.is_task_active(task_id):
            raise CoordinatorConflictError(f"Task #{task_id} is currently {task['status']}")

        wt_str = str(task.get("worktree_dir") or "").strip()
        repo_path = Path(str(repo["path"]))
        if wt_str and Path(wt_str).is_dir():
            workdir = Path(wt_str)
        elif repo_path.is_dir():
            workdir = repo_path
        else:
            raise ValueError(
                f"Neither worktree nor repository directory exists for task #{task_id}"
            )

        settings = self._coord.db.get_settings()
        if not reverify:
            if not self._coord._workers.has_capacity(settings):
                raise CoordinatorConflictError(
                    "Concurrency limit reached; wait or cancel an active task first."
                )
            if self._coord._workers.is_workdir_active(workdir):
                raise CoordinatorConflictError(
                    "Another active task is currently using this workspace/worktree."
                )
            user_msg = self._coord.db.add_task_message(
                task_id, role="user", content=clean_msg, mode="chat"
            )
            slot = self._coord._workers.register_slot(
                task_id,
                int(task["repo_id"]),
                manual=True,
                kind="followup",
                workdir=workdir,
            )
            runner = asyncio.create_task(
                self._coord._run_followup_chat(task, repo, workdir, clean_msg, user_msg),
                name=f"atc-followup-{task_id}",
            )
            slot.runner_task = runner
            return {
                "task": self._coord.db.get_task(task_id),
                "user_message": user_msg,
                "mode": "chat",
                "running": True,
                "snapshot": self._coord.snapshot(),
            }

        if not self._coord._is_enabled() and (
            not self._coord._workers.has_capacity(settings)
            or self._coord._workers.is_workdir_active(workdir)
        ):
            raise CoordinatorConflictError(
                "Coordinator is paused and another turn is currently executing; "
                "wait for it to finish or cancel it first."
            )

        has_wt = bool(wt_str) and Path(wt_str).is_dir()
        pr_number = int(task["pr_number"] or 0)
        if pr_number > 0 and not has_wt:
            raise ValueError(
                f"Task #{task_id} has no local worktree directory to re-verify PR #{pr_number}"
            )

        user_msg = self._coord.db.add_task_message(
            task_id, role="user", content=clean_msg, mode="verify"
        )
        next_phase = "fix" if has_wt else "implement"
        max_rounds = int(task["max_rounds"] or 3)
        cur_round = int(task["round"] or 1)
        next_round = 1 if cur_round >= max_rounds else cur_round
        next_max_rounds = max(max_rounds, next_round + 1) if next_phase == "fix" else max_rounds
        next_blocking = (
            [] if task["status"] == "approved" else list(task.get("blocking_issues") or [])
        )

        updated = self._coord.db.update_task(
            task_id,
            status="queued",
            phase=next_phase,
            stage="implement" if next_phase == "fix" else "triage",
            round=next_round,
            max_rounds=next_max_rounds,
            error_message="",
            human_guidance=clean_msg,
            blocking_issues=next_blocking,
            finished_at=None,
        )
        assert updated is not None
        self._coord._record_log(
            f"Queued follow-up & re-verify for task #{task_id} "
            f"({updated['repo_name']}#{updated['issue_number']}) "
            f"at phase={next_phase}, round={next_round}",
            task_id=task_id,
            update_activity=False,
        )
        if self._coord._is_enabled():
            self._coord._wake_event.set()
        else:
            self._coord._launch_manual_task(updated)
        self._coord._broadcast_state()
        return {
            "task": updated,
            "user_message": user_msg,
            "mode": "verify",
            "running": True,
            "snapshot": self._coord.snapshot(),
        }
