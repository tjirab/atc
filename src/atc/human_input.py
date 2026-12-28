"""Output artifact resolution (PR vs. plan) and GUI human-input/approval workflow."""

from __future__ import annotations

import contextlib
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from atc.events import CoordinatorConflictError, send_desktop_notification, utc_iso
from atc.providers import TaskProviderError

if TYPE_CHECKING:
    from atc.coordinator import Coordinator

ARTIFACT_MODES: tuple[str, ...] = ("auto", "pr", "plan")
ARTIFACT_TYPES: tuple[str, ...] = ("pr", "plan")
PLAN_DECISIONS: tuple[str, ...] = ("approve", "revise", "approve_done")

_MAX_QUESTIONS = 10
_MAX_OPTIONS_PER_QUESTION = 10
_MAX_PLAN_CHARS = 100_000
_MAX_GUIDANCE_PLAN_CHARS = 30_000
_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def validate_artifact_mode(raw: str | None, *, allow_empty: bool = False) -> str:
    """Validate and normalize an artifact mode (`auto`, `pr`, or `plan`)."""
    val = str(raw or "").strip().lower()
    if not val and allow_empty:
        return ""
    if val in ARTIFACT_MODES:
        return val
    allowed = ", ".join(ARTIFACT_MODES)
    raise ValueError(f"Invalid artifact_mode {raw!r}; expected one of: {allowed}")


def resolve_artifact_mode(
    settings: dict[str, str],
    repo: dict[str, Any] | None = None,
    task: dict[str, Any] | None = None,
) -> str:
    """Resolve effective artifact mode: task override -> repo override -> global -> `auto`."""
    candidates: list[Any] = []
    if task is not None:
        candidates.append(task.get("artifact_mode"))
    if repo is not None:
        candidates.append(repo.get("artifact_mode"))
    candidates.append(settings.get("default_artifact_mode"))

    for raw in candidates:
        val = str(raw or "").strip().lower()
        if val in ARTIFACT_MODES:
            return val
    return "auto"


def _sanitize_question_id(raw_id: Any, index: int, seen: set[str]) -> str:
    cleaned = _SAFE_ID_RE.sub("_", str(raw_id or "").strip()).strip("_")
    base = cleaned[:40] if cleaned else f"q{index}"
    candidate = base
    suffix = 2
    while candidate in seen:
        candidate = f"{base}_{suffix}"
        suffix += 1
    seen.add(candidate)
    return candidate


def _normalize_options(raw_options: Any) -> list[dict[str, str]]:
    if not isinstance(raw_options, list):
        return []
    options: list[dict[str, str]] = []
    for entry in raw_options:
        if len(options) >= _MAX_OPTIONS_PER_QUESTION:
            break
        if isinstance(entry, str):
            label = entry.strip()
            if label:
                options.append({"label": label, "description": ""})
        elif isinstance(entry, dict):
            label = str(entry.get("label") or entry.get("name") or "").strip()
            if not label:
                continue
            desc = str(entry.get("description") or "").strip()
            options.append({"label": label, "description": desc})
    return options


def normalize_pending_questions(
    raw: Any, *, fallback_summary: str = ""
) -> list[dict[str, Any]]:
    """Normalize structured agent questions into a bounded, safe list for GUI rendering."""
    questions: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    if isinstance(raw, list):
        for idx, item in enumerate(raw, start=1):
            if len(questions) >= _MAX_QUESTIONS:
                break
            if isinstance(item, str):
                text = item.strip()
                if not text:
                    continue
                qid = _sanitize_question_id(None, idx, seen_ids)
                questions.append(
                    {
                        "id": qid,
                        "question": text,
                        "context": "",
                        "options": [],
                        "recommended": "",
                        "allow_multiple": False,
                    }
                )
            elif isinstance(item, dict):
                text = str(item.get("question") or "").strip()
                if not text:
                    continue
                qid = _sanitize_question_id(item.get("id"), idx, seen_ids)
                context = str(item.get("context") or "").strip()
                options = _normalize_options(item.get("options"))
                recommended = str(item.get("recommended") or "").strip()
                allow_multiple = bool(item.get("allow_multiple"))
                questions.append(
                    {
                        "id": qid,
                        "question": text,
                        "context": context,
                        "options": options,
                        "recommended": recommended,
                        "allow_multiple": allow_multiple,
                    }
                )

    if not questions and fallback_summary.strip():
        questions.append(
            {
                "id": "q1",
                "question": fallback_summary.strip(),
                "context": "",
                "options": [],
                "recommended": "",
                "allow_multiple": False,
            }
        )
    return questions


def format_questions_message(
    questions: list[dict[str, Any]], summary: str = ""
) -> str:
    """Format agent clarification questions as readable Markdown for `task_messages`."""
    parts: list[str] = ["**Input required before continuing**"]
    if summary.strip():
        parts.append(summary.strip())
    for idx, q in enumerate(questions, start=1):
        lines = [f"{idx}. **{q['question']}**"]
        if q.get("context"):
            lines.append(f"   {q['context']}")
        recommended = str(q.get("recommended") or "").strip()
        for opt in q.get("options") or []:
            label = opt["label"]
            rec_tag = " *(recommended)*" if recommended and label == recommended else ""
            desc = f": {opt['description']}" if opt.get("description") else ""
            lines.append(f"   - {label}{rec_tag}{desc}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _extract_answer_text(raw_val: Any) -> str:
    if isinstance(raw_val, str):
        return raw_val.strip()
    if isinstance(raw_val, list):
        items = [str(v).strip() for v in raw_val if str(v).strip()]
        return ", ".join(items)
    if isinstance(raw_val, dict):
        parts: list[str] = []
        selected = raw_val.get("selected")
        sel_text = _extract_answer_text(selected) if selected is not None else ""
        if sel_text:
            parts.append(sel_text)
        custom = str(raw_val.get("custom") or "").strip()
        if custom:
            parts.append(custom)
        return " — ".join(parts)
    return ""


def format_user_answers(
    questions: list[dict[str, Any]],
    answers: dict[str, Any] | None,
    note: str = "",
) -> str:
    """Format submitted GUI answers and optional note into Markdown guidance for the worker."""
    ans_map = answers if isinstance(answers, dict) else {}
    lines: list[str] = []
    handled_ids: set[str] = set()

    for q in questions:
        qid = str(q.get("id") or "")
        if qid not in ans_map:
            continue
        handled_ids.add(qid)
        val_text = _extract_answer_text(ans_map[qid])
        if val_text:
            lines.append(f"- **{q['question']}**: {val_text}")

    for qid, raw_val in ans_map.items():
        if qid in handled_ids:
            continue
        val_text = _extract_answer_text(raw_val)
        if val_text:
            lines.append(f"- **{qid}**: {val_text}")

    clean_note = note.strip()
    if not lines and not clean_note:
        raise ValueError("Please answer at least one question or provide guidance.")

    parts: list[str] = ["### User Decisions & Clarifications"]
    if lines:
        parts.append("\n".join(lines))
    if clean_note:
        parts.append(f"**Additional notes:**\n{clean_note}")
    return "\n\n".join(parts)


def format_plan_decision_guidance(
    plan_markdown: str,
    *,
    decision: str,
    feedback: str = "",
) -> str:
    """Build worker guidance for a user's plan approval or revision request."""
    clean_feedback = feedback.strip()
    clipped_plan = plan_markdown.strip()
    if len(clipped_plan) > _MAX_GUIDANCE_PLAN_CHARS:
        clipped_plan = (
            f"{clipped_plan[:_MAX_GUIDANCE_PLAN_CHARS]}\n\n... (plan truncated for prompt size)"
        )

    if decision == "approve":
        parts = [
            "The user **approved** your implementation plan. Proceed to implement the approved "
            "plan, add tests covering all changed lines, verify checks pass, and return "
            "`artifact_type: \"pr\"` and `status: \"done\"`. Do NOT ask for plan approval again "
            "unless a new blocker or contradiction requires a decision."
        ]
        if clean_feedback:
            parts.append(f"**User notes / adjustments:**\n{clean_feedback}")
        if clipped_plan:
            parts.append(f"### Approved Plan\n{clipped_plan}")
        return "\n\n".join(parts)

    parts = [
        "The user requested **revisions** to your plan before implementation. Update the plan "
        "according to the feedback below, do NOT edit repository code yet, and return "
        "`status: \"plan_ready\"`, `artifact_type: \"plan\"`, and the full updated Markdown "
        "in `plan_markdown`."
    ]
    if clean_feedback:
        parts.append(f"**Requested revisions:**\n{clean_feedback}")
    if clipped_plan:
        parts.append(f"### Previous Plan Draft\n{clipped_plan}")
    return "\n\n".join(parts)


class HumanInputHandler:
    """Coordinates pausing tasks for GUI input/plan review and resuming upon user response."""

    def __init__(self, coord: Coordinator) -> None:
        self._coord = coord

    async def pause_for_input(
        self,
        task: dict[str, Any],
        repo: dict[str, Any],
        *,
        questions: list[dict[str, Any]],
        summary: str,
        conv_id: str,
        branch: str = "",
        worktree_dir: str = "",
        pr_number: int = 0,
        pr_url: str = "",
        stage: str = "triage",
    ) -> None:
        """Pause a task in `awaiting_input` and notify the user in the dashboard."""
        task_id = int(task["id"])
        issue_num = int(task["issue_number"])
        self._coord.db.update_task(
            task_id,
            status="awaiting_input",
            stage=stage,
            pending_questions=questions,
            worker_conv_id=conv_id,
            branch=branch,
            worktree_dir=worktree_dir,
            pr_number=pr_number,
            pr_url=pr_url,
            last_summary=summary,
            error_message="",
            human_guidance="",
        )
        msg_body = format_questions_message(questions, summary=summary)
        self._coord.db.add_task_message(
            task_id, role="assistant", content=msg_body, mode="input_request"
        )
        self._coord._record_log(
            f"Task #{task_id} ({repo['name']}#{issue_num}) awaiting user input "
            f"({len(questions)} question(s)).",
            task_id=task_id,
        )
        send_desktop_notification(
            f"atc ({repo['name']})",
            f"Issue #{issue_num} needs your input in the dashboard",
        )
        self._coord._broadcast_state()

    async def pause_for_plan_approval(
        self,
        task: dict[str, Any],
        repo: dict[str, Any],
        *,
        plan_markdown: str,
        summary: str,
        conv_id: str,
        branch: str = "",
        worktree_dir: str = "",
    ) -> None:
        """Pause a task in `awaiting_approval` with a reviewable plan artifact."""
        task_id = int(task["id"])
        issue_num = int(task["issue_number"])
        clipped_plan = plan_markdown.strip()[:_MAX_PLAN_CHARS]
        self._coord.db.update_task(
            task_id,
            status="awaiting_approval",
            phase="implement",
            stage="plan",
            artifact_type="plan",
            plan_markdown=clipped_plan,
            plan_status="pending_approval",
            pending_questions=[],
            worker_conv_id=conv_id,
            branch=branch,
            worktree_dir=worktree_dir,
            last_summary=summary,
            error_message="",
            human_guidance="",
        )
        msg_content = (
            f"**Plan ready for review**\n\n{summary}\n\n---\n\n{clipped_plan}"
            if summary.strip()
            else f"**Plan ready for review**\n\n{clipped_plan}"
        )
        self._coord.db.add_task_message(
            task_id, role="assistant", content=msg_content, mode="plan"
        )
        self._coord._record_log(
            f"Task #{task_id} ({repo['name']}#{issue_num}) plan ready for user approval.",
            task_id=task_id,
        )
        send_desktop_notification(
            f"atc ({repo['name']})",
            f"Plan ready for review on issue #{issue_num}",
        )
        self._coord._broadcast_state()

    async def submit_user_input(
        self,
        task_id: int,
        *,
        answers: dict[str, Any] | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Persist user answers to pending questions and re-queue the task to resume."""
        task = self._coord.db.get_task(task_id)
        if not task:
            raise LookupError(f"Task {task_id} not found")
        if self._coord.is_task_active(task_id):
            raise CoordinatorConflictError(
                f"Task #{task_id} is currently running; wait or cancel it first."
            )
        if task["status"] != "awaiting_input":
            raise ValueError(
                f"Task #{task_id} is not awaiting user input (status={task['status']})"
            )

        questions = list(task.get("pending_questions") or [])
        formatted = format_user_answers(questions, answers, note=note)
        self._coord.db.add_task_message(
            task_id, role="user", content=formatted, mode="input"
        )

        has_pr = int(task.get("pr_number") or 0) > 0
        if has_pr or task.get("phase") == "fix":
            next_phase = "fix"
            next_stage = "implement"
        else:
            next_phase = "implement"
            next_stage = "plan"

        updated = self._coord.db.update_task(
            task_id,
            status="queued",
            phase=next_phase,
            stage=next_stage,
            pending_questions=[],
            human_guidance=formatted,
            error_message="",
            finished_at=None,
        )
        assert updated is not None
        self._coord._record_log(
            f"Received user input for task #{task_id} "
            f"({updated['repo_name']}#{updated['issue_number']}); re-queued at phase={next_phase}.",
            task_id=task_id,
            update_activity=False,
        )
        self._coord._wake_event.set()
        self._coord._broadcast_state()
        return updated

    async def review_plan(
        self,
        task_id: int,
        *,
        decision: str,
        feedback: str = "",
    ) -> dict[str, Any]:
        """Handle user decision on a proposed plan (`approve`, `revise`, or `approve_done`)."""
        task = self._coord.db.get_task(task_id)
        if not task:
            raise LookupError(f"Task {task_id} not found")
        if self._coord.is_task_active(task_id):
            raise CoordinatorConflictError(
                f"Task #{task_id} is currently running; wait or cancel it first."
            )
        if task["status"] != "awaiting_approval":
            raise ValueError(
                f"Task #{task_id} is not awaiting plan approval (status={task['status']})"
            )

        clean_decision = str(decision or "").strip().lower()
        if clean_decision not in PLAN_DECISIONS:
            allowed = ", ".join(PLAN_DECISIONS)
            raise ValueError(f"Invalid plan decision {decision!r}; expected one of: {allowed}")

        clean_feedback = feedback.strip()
        plan_md = str(task.get("plan_markdown") or "")

        if clean_decision == "revise":
            if not clean_feedback:
                raise ValueError("Please provide revision feedback before requesting changes.")
            self._coord.db.add_task_message(
                task_id,
                role="user",
                content=f"**Plan revision requested**\n\n{clean_feedback}",
                mode="plan",
            )
            guidance = format_plan_decision_guidance(
                plan_md, decision="revise", feedback=clean_feedback
            )
            updated = self._coord.db.update_task(
                task_id,
                status="queued",
                phase="implement",
                stage="plan",
                artifact_mode="plan",
                artifact_type="plan",
                plan_status="revision_requested",
                human_guidance=guidance,
                error_message="",
                finished_at=None,
            )
            assert updated is not None
            self._coord._record_log(
                f"Plan revision requested for task #{task_id} "
                f"({updated['repo_name']}#{updated['issue_number']}).",
                task_id=task_id,
                update_activity=False,
            )
            self._coord._wake_event.set()
            self._coord._broadcast_state()
            return updated

        if clean_decision == "approve":
            note_suffix = f"\n\n{clean_feedback}" if clean_feedback else ""
            self._coord.db.add_task_message(
                task_id,
                role="user",
                content=f"**Plan approved — proceed to PR implementation**{note_suffix}",
                mode="plan",
            )
            guidance = format_plan_decision_guidance(
                plan_md, decision="approve", feedback=clean_feedback
            )
            updated = self._coord.db.update_task(
                task_id,
                status="queued",
                phase="implement",
                stage="implement",
                artifact_mode="pr",
                artifact_type="pr",
                plan_status="approved",
                human_guidance=guidance,
                error_message="",
                finished_at=None,
            )
            assert updated is not None
            self._coord._record_log(
                f"Plan approved for task #{task_id} "
                f"({updated['repo_name']}#{updated['issue_number']}); queued PR implementation.",
                task_id=task_id,
                update_activity=False,
            )
            self._coord._wake_event.set()
            self._coord._broadcast_state()
            return updated

        # clean_decision == "approve_done"
        repo = self._coord.db.get_repo(int(task["repo_id"]))
        note_suffix = f": {clean_feedback}" if clean_feedback else ""
        summary = f"Plan approved by user{note_suffix}."
        self._coord.db.add_task_message(
            task_id,
            role="user",
            content=f"**Plan approved — marked task done**{note_suffix}",
            mode="plan",
        )
        updated = self._coord.db.update_task(
            task_id,
            status="done",
            phase="done",
            stage="done",
            artifact_type="plan",
            plan_status="approved",
            pending_questions=[],
            human_guidance="",
            error_message="",
            last_summary=summary,
            finished_at=utc_iso(),
        )
        assert updated is not None
        if repo:
            queue_key = str(repo["id"])
            if queue_key in self._coord.repo_queues:
                issue_num = int(task["issue_number"])
                self._coord.repo_queues[queue_key] = [
                    item
                    for item in self._coord.repo_queues[queue_key]
                    if int(item.get("number") or 0) != issue_num
                ]
        self._coord._record_log(
            f"Plan approved as final artifact for task #{task_id} "
            f"({updated['repo_name']}#{updated['issue_number']}).",
            task_id=task_id,
            update_activity=False,
        )
        self._coord._broadcast_state()

        if repo and Path(str(repo["path"])).is_dir():
            repo_path = Path(str(repo["path"]))
            labels_to_remove: list[str] = []
            for field in ("in_progress_label", "queue_label", "needs_human_label"):
                lbl = str(repo.get(field) or "").strip()
                if lbl and lbl not in labels_to_remove:
                    labels_to_remove.append(lbl)
            if labels_to_remove:
                with contextlib.suppress(KeyError):
                    provider = self._coord.resolve_task_provider_for_task(task, repo)
                    for lbl in labels_to_remove:
                        with contextlib.suppress(TaskProviderError):
                            await provider.transition_item(
                                repo_path, str(task["issue_number"]), lbl, None
                            )

        if (
            self._coord.db.get_settings().get("auto_cleanup_worktrees", "true") == "true"
            and str(task.get("worktree_dir") or "").strip()
        ):
            await self._coord._worktree_cleaner.cleanup_task_worktree(task_id, auto=True)
            updated = self._coord.db.get_task(task_id) or updated

        return updated
