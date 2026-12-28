"""Tests for output artifact resolution, question normalization, and HumanInputHandler."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from atc.agents import AgentRegistry, QuotaBucket, QuotaGroup, QuotaReport
from atc.coordinator import Coordinator
from atc.db import Database
from atc.events import CoordinatorConflictError
from atc.human_input import (
    _extract_answer_text,
    format_plan_decision_guidance,
    format_questions_message,
    format_user_answers,
    normalize_pending_questions,
    resolve_artifact_mode,
    validate_artifact_mode,
)
from atc.providers import TaskProviderError, TaskProviderRegistry, WorkItem


class _DummyAgent:
    name = "agy"
    display_name = "Dummy"

    def is_available(self) -> bool:
        return True

    async def list_models(self) -> list[dict[str, str]]:
        return []

    async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
        return QuotaReport(
            selected_group="Gemini Models",
            fetched_at="2026-12-28T12:00:00Z",
            groups=[
                QuotaGroup(
                    name="Gemini Models",
                    description="Gemini",
                    buckets=[
                        QuotaBucket("w", "Weekly", "weekly", 0.9, "2027-01-03T12:00:00Z"),
                        QuotaBucket("5h", "5h", "5h", 0.9, "2026-12-28T17:00:00Z"),
                    ],
                )
            ],
        )

    async def run_turn(self, request: Any, on_event: Any = None) -> Any:
        raise NotImplementedError


class _DummyProvider:
    name = "github"
    display_name = "Dummy"

    def __init__(self, *, fail_transition: bool = False) -> None:
        self.transitions: list[tuple[str, str | None, str | None]] = []
        self.fail_transition = fail_transition

    async def validate_workspace(self, path: str | Path) -> Path:
        return Path(path).resolve()

    async def count_open_reviews(self, workspace: Path) -> int:
        return 0

    async def list_queued_items(
        self, workspace: Path, queue_filter: str, limit: int = 20
    ) -> list[WorkItem]:
        return []

    async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
        return WorkItem(id=item_id, title=f"Issue {item_id}", url="https://example.com/i")

    async def transition_item(
        self, workspace: Path, item_id: str, remove_tag: str | None, add_tag: str | None
    ) -> None:
        if self.fail_transition:
            raise TaskProviderError("boom")
        self.transitions.append((item_id, remove_tag, add_tag))

    async def mark_review_ready(self, workspace: Path, review_id: str) -> None:
        return None

    async def post_comment(
        self, workspace: Path, target_kind: str, target_id: str, body: str
    ) -> None:
        return None

    async def init_tags(self, workspace: Path, tags: dict[str, tuple[str, str]]) -> None:
        return None


def _make_coord(
    tmp_path: Path, *, fail_transition: bool = False
) -> tuple[Coordinator, Database, dict[str, Any], _DummyProvider]:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(exist_ok=True)
    db = Database(tmp_path / "atc.db")
    repo = db.add_repo("alpha", str(repo_dir))
    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(_DummyAgent())
    provider = _DummyProvider(fail_transition=fail_transition)
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(provider)
    return Coordinator(db, agents=agents, task_providers=providers), db, repo, provider


def test_validate_and_resolve_artifact_mode() -> None:
    assert validate_artifact_mode("auto") == "auto"
    assert validate_artifact_mode(" PR ") == "pr"
    assert validate_artifact_mode("Plan") == "plan"
    assert validate_artifact_mode("", allow_empty=True) == ""
    assert validate_artifact_mode(None, allow_empty=True) == ""
    with pytest.raises(ValueError, match="Invalid artifact_mode"):
        validate_artifact_mode("")
    with pytest.raises(ValueError, match="Invalid artifact_mode"):
        validate_artifact_mode("rfc")

    # Precedence: task > repo > settings > default("auto")
    assert resolve_artifact_mode({}, None, None) == "auto"
    assert resolve_artifact_mode({"default_artifact_mode": "plan"}) == "plan"
    assert (
        resolve_artifact_mode({"default_artifact_mode": "plan"}, {"artifact_mode": "pr"}) == "pr"
    )
    assert (
        resolve_artifact_mode(
            {"default_artifact_mode": "pr"},
            {"artifact_mode": "pr"},
            {"artifact_mode": "plan"},
        )
        == "plan"
    )
    assert resolve_artifact_mode({"default_artifact_mode": "bogus"}) == "auto"


def test_normalize_pending_questions_variants_and_caps() -> None:
    # Non-list with fallback summary
    assert normalize_pending_questions("bad", fallback_summary="Need clarity") == [
        {
            "id": "q1",
            "question": "Need clarity",
            "context": "",
            "options": [],
            "recommended": "",
            "allow_multiple": False,
        }
    ]
    assert normalize_pending_questions(None) == []

    # Mixed dicts, duplicate/unsafe IDs, string items, blank skips, option types
    raw = [
        {"id": "auth mode!", "question": "Which auth?", "context": "Trade-off", "options": [
            {"label": "JWT", "description": "Stateless"},
            {"label": ""},
            "Session",
            123,
        ], "recommended": "JWT", "allow_multiple": True},
        {"id": "auth mode!", "question": "Duplicate id question", "options": "not-a-list"},
        {"id": "", "question": "   "},
        "  ",
        "Plain text question",
        42,
    ]
    qs = normalize_pending_questions(raw)
    assert [q["id"] for q in qs] == ["auth_mode", "auth_mode_2", "q5"]
    assert qs[0]["options"] == [
        {"label": "JWT", "description": "Stateless"},
        {"label": "Session", "description": ""},
    ]
    assert qs[0]["recommended"] == "JWT"
    assert qs[0]["allow_multiple"] is True
    assert qs[1]["options"] == []
    assert qs[2]["question"] == "Plain text question"

    # Question and option caps
    many_opts = [f"opt-{i}" for i in range(15)]
    many_qs = [{"id": f"q{i}", "question": f"Q{i}", "options": many_opts} for i in range(15)]
    capped = normalize_pending_questions(many_qs)
    assert len(capped) == 10
    assert len(capped[0]["options"]) == 10


def test_format_questions_and_answers_and_plan_guidance() -> None:
    questions = [
        {
            "id": "db",
            "question": "Which DB?",
            "context": "Affects migrations",
            "options": [
                {"label": "SQLite", "description": "Local file"},
                {"label": "Postgres", "description": ""},
            ],
            "recommended": "SQLite",
            "allow_multiple": False,
        }
    ]
    msg = format_questions_message(questions, summary="Need one decision")
    assert "Need one decision" in msg
    assert "1. **Which DB?**" in msg
    assert "SQLite *(recommended)*: Local file" in msg
    assert "   - Postgres" in msg

    assert _extract_answer_text(123) == ""
    assert _extract_answer_text([" A ", "", "B"]) == "A, B"
    assert _extract_answer_text({"selected": ["X", "Y"], "custom": "extra"}) == "X, Y — extra"

    formatted = format_user_answers(
        questions,
        {"db": {"selected": "SQLite", "custom": "WAL mode"}, "extra": "Yes", "blank": "   "},
        note="Keep it simple.",
    )
    assert "- **Which DB?**: SQLite — WAL mode" in formatted
    assert "- **extra**: Yes" in formatted
    assert "Keep it simple." in formatted

    # Unanswered question ID in answers map is skipped cleanly; note alone is valid
    note_only = format_user_answers(questions, {}, note="Go with defaults")
    assert "Go with defaults" in note_only

    with pytest.raises(ValueError, match="answer at least one question"):
        format_user_answers(questions, {"db": "  "}, note="  ")

    # Plan decision guidance: approve (with/without feedback & long truncation) + revise
    long_plan = "P" * 31_000
    approve_msg = format_plan_decision_guidance(long_plan, decision="approve", feedback="LGTM")
    assert "**approved**" in approve_msg
    assert "LGTM" in approve_msg
    assert "plan truncated for prompt size" in approve_msg

    approve_plain = format_plan_decision_guidance("## Steps", decision="approve")
    assert "User notes" not in approve_plain
    assert "### Approved Plan\n## Steps" in approve_plain

    revise_msg = format_plan_decision_guidance(
        "## Draft", decision="revise", feedback="Split step 2"
    )
    assert "**revisions**" in revise_msg
    assert "Split step 2" in revise_msg
    assert "### Previous Plan Draft\n## Draft" in revise_msg


async def test_human_input_pause_and_submit_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("atc.human_input.send_desktop_notification", lambda *_a, **_kw: None)
    coord, db, repo, _provider = _make_coord(tmp_path)
    task = db.create_task(repo["id"], 10, status="implementing", phase="implement")

    # Missing task, active conflict, wrong status
    with pytest.raises(LookupError):
        await coord.submit_task_input(9999, note="hi")
    with pytest.raises(ValueError, match="not awaiting user input"):
        await coord.submit_task_input(task["id"], note="hi")

    questions = normalize_pending_questions(
        [{"id": "scope", "question": "Include CLI?", "options": ["Yes", "No"]}]
    )
    await coord._pause_for_input(
        task,
        repo,
        questions=questions,
        summary="Clarify CLI scope",
        conv_id="conv-1",
        branch="feat/10",
        worktree_dir=str(tmp_path),
    )
    paused = db.get_task(task["id"])
    assert paused is not None
    assert paused["status"] == "awaiting_input"
    assert paused["pending_questions"] == questions
    assert db.list_task_messages(task["id"])[-1]["mode"] == "input_request"

    # Active conflict while task is flagged active in worker pool
    monkeypatch.setattr(coord, "is_task_active", lambda _tid: True)
    with pytest.raises(CoordinatorConflictError):
        await coord.submit_task_input(task["id"], answers={"scope": "Yes"})
    monkeypatch.setattr(coord, "is_task_active", lambda _tid: False)

    # Empty input raises ValueError
    with pytest.raises(ValueError, match="answer at least one question"):
        await coord.submit_task_input(task["id"], answers={}, note="")

    resumed = await coord.submit_task_input(task["id"], answers={"scope": "Yes"})
    assert resumed["status"] == "queued"
    assert resumed["phase"] == "implement"
    assert resumed["stage"] == "plan"
    assert resumed["pending_questions"] == []
    assert "Include CLI?" in resumed["human_guidance"]

    # Fix/PR path resumes at phase=fix, stage=implement
    fix_task = db.create_task(repo["id"], 11, status="fixing", phase="fix")
    db.update_task(fix_task["id"], pr_number=42)
    await coord._pause_for_input(
        db.get_task(fix_task["id"]) or fix_task,
        repo,
        questions=questions,
        summary="Fix decision",
        conv_id="conv-2",
        pr_number=42,
        stage="implement",
    )
    fix_resumed = await coord.submit_task_input(fix_task["id"], note="Keep existing API")
    assert fix_resumed["phase"] == "fix"
    assert fix_resumed["stage"] == "implement"


async def test_plan_approval_revise_approve_and_approve_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("atc.human_input.send_desktop_notification", lambda *_a, **_kw: None)
    coord, db, repo, provider = _make_coord(tmp_path)
    task = db.create_task(repo["id"], 20, status="implementing", phase="implement")

    # Errors: missing, wrong status
    with pytest.raises(LookupError):
        await coord.review_task_plan(9999, decision="approve")
    with pytest.raises(ValueError, match="not awaiting plan approval"):
        await coord.review_task_plan(task["id"], decision="approve")

    await coord._pause_for_plan_approval(
        task,
        repo,
        plan_markdown="## Step 1\nDo thing",
        summary="",
        conv_id="conv-plan",
        branch="feat/20",
        worktree_dir=str(tmp_path),
    )
    waiting = db.get_task(task["id"])
    assert waiting is not None
    assert waiting["status"] == "awaiting_approval"
    assert waiting["artifact_type"] == "plan"
    assert waiting["plan_status"] == "pending_approval"

    # Active conflict & invalid decision & revise without feedback
    monkeypatch.setattr(coord, "is_task_active", lambda _tid: True)
    with pytest.raises(CoordinatorConflictError):
        await coord.review_task_plan(task["id"], decision="approve")
    monkeypatch.setattr(coord, "is_task_active", lambda _tid: False)

    with pytest.raises(ValueError, match="Invalid plan decision"):
        await coord.review_task_plan(task["id"], decision="reject")
    with pytest.raises(ValueError, match="revision feedback"):
        await coord.review_task_plan(task["id"], decision="revise", feedback="  ")

    # Revise
    revised = await coord.review_task_plan(
        task["id"], decision="revise", feedback="Add rollback strategy"
    )
    assert revised["status"] == "queued"
    assert revised["artifact_mode"] == "plan"
    assert revised["plan_status"] == "revision_requested"
    assert "Add rollback strategy" in revised["human_guidance"]

    # Pause again & approve for PR implementation
    await coord._pause_for_plan_approval(
        revised,
        repo,
        plan_markdown="## Step 1\nDo thing with rollback",
        summary="Updated plan",
        conv_id="conv-plan",
        branch="feat/20",
        worktree_dir=str(tmp_path),
    )
    approved = await coord.review_task_plan(task["id"], decision="approve", feedback="Ship it")
    assert approved["status"] == "queued"
    assert approved["artifact_mode"] == "pr"
    assert approved["artifact_type"] == "pr"
    assert approved["plan_status"] == "approved"
    assert approved["stage"] == "implement"
    assert "Ship it" in approved["human_guidance"]

    # Pause again & approve_done (prunes queue cache, transitions labels, triggers cleanup)
    coord.repo_queues[str(repo["id"])] = [{"number": 20}, {"number": 21}]
    cleaned: list[int] = []

    async def fake_cleanup(tid: int, **kwargs: Any) -> Any:
        cleaned.append(tid)
        return None

    monkeypatch.setattr(coord._worktree_cleaner, "cleanup_task_worktree", fake_cleanup)
    await coord._pause_for_plan_approval(
        approved,
        repo,
        plan_markdown="## Final Plan",
        summary="Ready",
        conv_id="conv-plan",
        worktree_dir=str(tmp_path),
    )
    done = await coord.review_task_plan(task["id"], decision="approve_done", feedback="Good")
    assert done["status"] == "done"
    assert done["phase"] == "done"
    assert done["stage"] == "done"
    assert done["artifact_type"] == "plan"
    assert done["plan_status"] == "approved"
    assert coord.repo_queues[str(repo["id"])] == [{"number": 21}]
    assert len(provider.transitions) == 3
    assert cleaned == [task["id"]]
