"""Unit tests for `atc.phases` and remaining `Coordinator` facade edge branches."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from atc.agents import (
    AgentRegistry,
    AgentTurnRequest,
    AgentTurnResult,
    EventCallback,
    QuotaBucket,
    QuotaGroup,
    QuotaReport,
    TokenUsage,
)
from atc.coordinator import Coordinator
from atc.db import Database
from atc.phases import finalize_draft_pr, run_fix_phase, run_implement_phase, run_review_phase
from atc.providers import TaskProviderRegistry, WorkItem
from atc.workflow import CommitPushResult


def _quota() -> QuotaReport:
    return QuotaReport(
        selected_group="Gemini Models",
        fetched_at="2026-12-17T14:00:00Z",
        groups=[
            QuotaGroup(
                name="Gemini Models",
                description="Gemini",
                buckets=[
                    QuotaBucket("w", "Weekly", "weekly", 0.9, "2026-12-23T16:00:00Z"),
                    QuotaBucket("5h", "5h", "5h", 0.9, "2026-12-17T18:00:00Z"),
                ],
            )
        ],
    )


class _StubProvider:
    name = "github"
    display_name = "Stub"

    def __init__(self, *, draft_pr: tuple[int, str] = (0, "")) -> None:
        self.draft_pr = draft_pr
        self.created_followups: list[str] = []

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
        return None

    async def mark_review_ready(self, workspace: Path, review_id: str) -> None:
        return None

    async def post_comment(
        self, workspace: Path, target_kind: str, target_id: str, body: str
    ) -> None:
        return None

    async def init_tags(self, workspace: Path, tags: dict[str, tuple[str, str]]) -> None:
        return None

    async def create_draft_review(
        self,
        workspace: Path,
        *,
        branch: str,
        base_branch: str,
        title: str,
        body: str,
    ) -> tuple[int, str]:
        return self.draft_pr

    async def create_followup_item(
        self,
        workspace: Path,
        *,
        title: str,
        body: str,
        excluded_labels: set[str] | None = None,
    ) -> str:
        self.created_followups.append(title)
        return f"https://example.com/followup/{len(self.created_followups)}"


class _StubAgent:
    name = "agy"
    display_name = "Stub Agent"

    def __init__(self, outcomes: list[AgentTurnResult | BaseException]) -> None:
        self.outcomes = list(outcomes)

    def is_available(self) -> bool:
        return True

    async def list_models(self) -> list[dict[str, str]]:
        return []

    async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
        return _quota()

    async def run_turn(
        self, request: AgentTurnRequest, on_event: EventCallback | None = None
    ) -> AgentTurnResult:
        item = self.outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _make_env(
    tmp_path: Path,
    outcomes: list[AgentTurnResult | BaseException] | None = None,
    *,
    draft_pr: tuple[int, str] = (0, ""),
) -> tuple[Database, Coordinator, dict[str, object], Path, _StubProvider, _StubAgent]:
    repo_dir = tmp_path / "repo"
    wt_dir = tmp_path / "wt"
    repo_dir.mkdir(exist_ok=True)
    wt_dir.mkdir(exist_ok=True)
    db = Database(tmp_path / "atc.db")
    db.set_setting("runner_enabled", "true")
    db.set_setting("auto_worktree", "false")
    repo = db.add_repo(
        "repo",
        str(repo_dir),
        task_provider="github",
        agent_provider="agy",
        review_agent_provider="agy",
        max_rounds=3,
    )
    agent = _StubAgent(outcomes or [])
    provider = _StubProvider(draft_pr=draft_pr)
    agent_reg = AgentRegistry(load_builtins=False, load_entry_points=False)
    agent_reg.register(agent)
    tp_reg = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    tp_reg.register(provider)
    coord = Coordinator(db, agents=agent_reg, task_providers=tp_reg)
    return db, coord, repo, wt_dir, provider, agent


def _ok_worker(wt: str, *, pr: int = 0, status: str = "done") -> AgentTurnResult:
    return AgentTurnResult(
        status="SUCCESS",
        conversation_id="conv-1",
        structured_output={
            "status": status,
            "pr_number": pr,
            "pr_url": f"https://example.com/pr/{pr}" if pr else "",
            "branch": "feat/1-test",
            "worktree_dir": wt,
            "summary": "summary",
        },
        response_text="",
        usage=TokenUsage(10, 5, 0, 0, 15),
        duration_seconds=0.1,
        num_turns=1,
    )


def _quota_err() -> AgentTurnResult:
    return AgentTurnResult(
        status="ERROR",
        conversation_id="conv-q",
        structured_output=None,
        response_text="",
        usage=TokenUsage(),
        duration_seconds=0.1,
        num_turns=1,
        error="rate limit",
        is_quota_error=True,
    )


async def test_turn_runner_cancelled_and_quota_retry_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, coord, repo, wt_dir, _, agent = _make_env(tmp_path)
    task = db.create_task(int(repo["id"]), 1, status="implementing", phase="implement")  # type: ignore[arg-type]

    # 1) CancelledError records cancelled turn and re-raises
    agent.outcomes = [asyncio.CancelledError()]
    with pytest.raises(asyncio.CancelledError):
        await coord._run_turn_with_retries(
            task_id=task["id"],
            repo=repo,
            agent=agent,
            kind="implement",
            round_num=1,
            workdir=wt_dir,
            prompt="p",
            schema_path=coord.worker_schema_path,
            is_review=False,
            resume_conv_id="",
        )
    assert db.list_turns(task["id"])[-1]["status"] == "cancelled"

    async def fast_sleep(seconds: float) -> None:
        return None

    async def quota_ok(agent_name: str | None = None, qgroup: str | None = None) -> bool:
        return True

    async def quota_fail(agent_name: str | None = None, qgroup: str | None = None) -> bool:
        return False

    monkeypatch.setattr(coord, "_sleep_wakeable", fast_sleep)

    # 2) Quota error -> succeeds on attempt 2
    agent.outcomes = [_quota_err(), _ok_worker(str(wt_dir), pr=9)]
    monkeypatch.setattr(coord, "_ensure_quota_ready", quota_ok)
    res_ok = await coord._run_turn_with_retries(
        task_id=task["id"],
        repo=repo,
        agent=agent,
        kind="implement",
        round_num=1,
        workdir=wt_dir,
        prompt="p",
        schema_path=coord.worker_schema_path,
        is_review=False,
        resume_conv_id="",
    )
    assert res_ok is not None and res_ok.status == "SUCCESS"

    # 3) Quota error -> _ensure_quota_ready returns False -> waiting_quota and None
    agent.outcomes = [_quota_err()]
    monkeypatch.setattr(coord, "_ensure_quota_ready", quota_fail)
    res_wait = await coord._run_turn_with_retries(
        task_id=task["id"],
        repo=repo,
        agent=agent,
        kind="implement",
        round_num=1,
        workdir=wt_dir,
        prompt="p",
        schema_path=coord.worker_schema_path,
        is_review=False,
        resume_conv_id="",
    )
    assert res_wait is None
    assert (db.get_task(task["id"]) or {})["status"] == "waiting_quota"

    # 4) Quota error -> coordinator paused after sleep -> returns None
    monkeypatch.setattr(coord, "_ensure_quota_ready", quota_ok)

    async def pause_sleep(seconds: float) -> None:
        db.set_setting("runner_enabled", "false")

    monkeypatch.setattr(coord, "_sleep_wakeable", pause_sleep)
    agent.outcomes = [_quota_err()]
    res_paused = await coord._run_turn_with_retries(
        task_id=task["id"],
        repo=repo,
        agent=agent,
        kind="implement",
        round_num=1,
        workdir=wt_dir,
        prompt="p",
        schema_path=coord.worker_schema_path,
        is_review=False,
        resume_conv_id="",
    )
    assert res_paused is None

    # 5) Quota error on all 3 attempts -> returns final error result
    db.set_setting("runner_enabled", "true")
    monkeypatch.setattr(coord, "_sleep_wakeable", fast_sleep)
    agent.outcomes = [_quota_err(), _quota_err(), _quota_err()]
    res_exhausted = await coord._run_turn_with_retries(
        task_id=task["id"],
        repo=repo,
        agent=agent,
        kind="implement",
        round_num=1,
        workdir=wt_dir,
        prompt="p",
        schema_path=coord.worker_schema_path,
        is_review=False,
        resume_conv_id="",
    )
    assert res_exhausted is not None and res_exhausted.status == "ERROR"


async def test_implement_and_finalize_edge_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, coord, repo, wt_dir, provider, agent = _make_env(tmp_path, draft_pr=(0, ""))
    task = db.create_task(int(repo["id"]), 5, status="queued", phase="implement")  # type: ignore[arg-type]

    # 1) _run_turn_with_retries returns None -> returns False
    async def return_none(**kwargs: object) -> None:
        return None

    monkeypatch.setattr(coord, "_run_turn_with_retries", return_none)
    assert await run_implement_phase(coord, task, repo, manual=True) is False
    monkeypatch.undo()

    # 2) Worker error/missing structured output -> failed
    agent.outcomes = [
        AgentTurnResult(
            status="ERROR",
            conversation_id="c1",
            structured_output=None,
            response_text="",
            usage=TokenUsage(),
            duration_seconds=0.1,
            num_turns=1,
            error="boom",
        )
    ]
    assert await run_implement_phase(coord, task, repo, manual=True) is False
    assert (db.get_task(task["id"]) or {})["status"] == "failed"

    # 3) Relative worktree_dir resolved, pr_number=0 in non-auto-worktree mode -> needs_human
    (Path(str(repo["path"])) / "relwt").mkdir()
    agent.outcomes = [_ok_worker("relwt", pr=0)]
    assert await run_implement_phase(coord, task, repo, manual=True) is False
    updated = db.get_task(task["id"]) or {}
    assert updated["status"] == "needs_human"
    assert updated["worktree_dir"] == str((Path(str(repo["path"])) / "relwt").resolve())

    # 4) Worker reports status=blocked -> needs_human
    agent.outcomes = [_ok_worker(str(wt_dir), pr=0, status="blocked")]
    assert await run_implement_phase(coord, task, repo, manual=True) is False
    assert (db.get_task(task["id"]) or {})["status"] == "needs_human"

    # 5) finalize_draft_pr with invalid pr_number <= 0 -> escalates needs_human and returns None
    res = await finalize_draft_pr(
        coord,
        task=task,
        repo=repo,
        provider=provider,
        repo_path=Path(str(repo["path"])),
        wt_path=wt_dir,
        issue_num=5,
        issue_title="Test",
        branch="feat/5-test",
        default_branch="main",
        commit_sha="abc123",
        out={"pr_title": "feat: test"},
        summary="done",
        conv_id="conv-1",
    )
    assert res is None
    assert "invalid PR number" in (db.get_task(task["id"]) or {})["error_message"]


async def test_review_skips_invalid_non_blocking_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, coord, repo, wt_dir, provider, agent = _make_env(tmp_path)
    db.set_setting("ci_checks_enabled", "false")
    task = db.create_task(
        int(repo["id"]),  # type: ignore[arg-type]
        7,
        status="reviewing",
        phase="review",
    )
    task = (
        db.update_task(
            task["id"],
            pr_number=7,
            pr_url="https://example.com/pr/7",
            worktree_dir=str(wt_dir),
        )
        or task
    )
    agent.outcomes = [
        AgentTurnResult(
            status="SUCCESS",
            conversation_id="rev-1",
            structured_output={
                "verdict": "APPROVE",
                "summary": "LGTM",
                "blocking_issues": [],
                "non_blocking_issues": [
                    "not-a-dict",
                    {"title": "   ", "body": "empty title"},
                    {"title": "Valid follow-up", "body": "details"},
                ],
            },
            response_text="",
            usage=TokenUsage(5, 5, 0, 0, 10),
            duration_seconds=0.1,
            num_turns=1,
        )
    ]
    assert await run_review_phase(coord, task, repo) is True
    assert provider.created_followups == ["Valid follow-up"]

    # When _run_turn_with_retries returns None (e.g. quota wait), review phase returns True
    async def return_none(**kwargs: object) -> None:
        return None

    monkeypatch.setattr(coord, "_run_turn_with_retries", return_none)
    assert await run_review_phase(coord, task, repo) is True


async def test_fix_phase_edge_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, coord, repo, wt_dir, _, agent = _make_env(tmp_path)
    task = db.create_task(
        int(repo["id"]),  # type: ignore[arg-type]
        8,
        status="fixing",
        phase="fix",
    )
    task = (
        db.update_task(
            task["id"],
            pr_number=0,
            branch="feat/8-test",
            worktree_dir=str(wt_dir),
        )
        or task
    )

    # 1) _run_turn_with_retries returns None -> False
    async def return_none(**kwargs: object) -> None:
        return None

    monkeypatch.setattr(coord, "_run_turn_with_retries", return_none)
    assert await run_fix_phase(coord, task, repo) is False
    monkeypatch.undo()

    # 2) Worker reports blocked -> needs_human
    agent.outcomes = [_ok_worker(str(wt_dir), pr=0, status="blocked")]
    assert await run_fix_phase(coord, task, repo) is False
    assert (db.get_task(task["id"]) or {})["status"] == "needs_human"

    # 3) Pre-PR auto_git fix with no commits ahead -> needs_human
    db.set_setting("auto_worktree", "true")
    monkeypatch.setattr("atc.phases.fix.is_git_repo", lambda _p: True)

    async def fake_default_branch(_p: Path) -> str:
        return "main"

    monkeypatch.setattr("atc.phases.fix.detect_default_branch", fake_default_branch)

    async def cp_no_changes(*args: object, **kwargs: object) -> CommitPushResult:
        return CommitPushResult(
            committed=False, commit_sha="", pushed=False, has_changes_ahead=False
        )

    monkeypatch.setattr(coord, "_commit_and_push_worktree", cp_no_changes)
    agent.outcomes = [_ok_worker(str(wt_dir), pr=0, status="done")]
    assert await run_fix_phase(coord, task, repo) is False
    assert "No commits ahead" in (db.get_task(task["id"]) or {})["error_message"]

    # 4) Pre-PR auto_git fix where _finalize_draft_pr returns None -> False
    async def cp_with_changes(*args: object, **kwargs: object) -> CommitPushResult:
        return CommitPushResult(
            committed=True, commit_sha="deadbeef", pushed=True, has_changes_ahead=True
        )

    async def finalize_none(**kwargs: object) -> None:
        return None

    monkeypatch.setattr(coord, "_commit_and_push_worktree", cp_with_changes)
    monkeypatch.setattr(coord, "_finalize_draft_pr", finalize_none)
    agent.outcomes = [_ok_worker(str(wt_dir), pr=0, status="done")]
    assert await run_fix_phase(coord, task, repo) is False


async def test_coordinator_facade_edge_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, coord, repo, _, provider, _ = _make_env(tmp_path)

    # explicit quota_group on repo
    assert coord.resolve_quota_group({**repo, "quota_group": "Custom Group"}, is_review=False) == (
        "Custom Group"
    )

    # start() called twice hits early return
    await coord.start()
    first_task = coord._main_task
    await coord.start()
    assert coord._main_task is first_task
    await coord.stop()
    coord._stop_requested = False

    # set_runner_enabled(False) while _active_turn_task is active -> draining
    gate = asyncio.Event()

    async def waiter() -> None:
        await gate.wait()

    coord._active_turn_task = asyncio.create_task(waiter())
    snap = await coord.set_runner_enabled(False)
    assert snap["engine_state"] == "draining"
    gate.set()
    await coord._active_turn_task
    coord._active_turn_task = None

    # cancel_active_task when idle -> False
    assert await coord.cancel_active_task() is False

    # trigger_issue error branches and explicit provider_name
    with pytest.raises(ValueError, match="not found"):
        await coord.trigger_issue(9999, 1)
    queued = await coord.trigger_issue(int(repo["id"]), 55, provider_name=provider.name)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="already has an active task"):
        await coord.trigger_issue(int(repo["id"]), 55)  # type: ignore[arg-type]

    # retry_task error branches
    with pytest.raises(ValueError, match="not found"):
        await coord.retry_task(9999)
    with pytest.raises(ValueError, match="already queued"):
        await coord.retry_task(queued["id"])

    # _execute_task with deleted repo -> failed
    orphan = db.create_task(int(repo["id"]), 88, status="queued", phase="review")  # type: ignore[arg-type]
    orig_get_repo = db.get_repo
    monkeypatch.setattr(db, "get_repo", lambda _rid: None)
    await coord._execute_task(orphan)
    assert (db.get_task(orphan["id"]) or {})["status"] == "failed"
    monkeypatch.setattr(db, "get_repo", orig_get_repo)

    # _execute_task paused before fix phase
    fix_task = db.create_task(
        int(repo["id"]),  # type: ignore[arg-type]
        89,
        status="queued",
        phase="fix",
        round_num=1,
        max_rounds=3,
    )

    async def review_to_fix(t: dict[str, object], r: dict[str, object]) -> bool:
        db.update_task(fix_task["id"], phase="fix")
        db.set_setting("runner_enabled", "false")
        return False

    db.update_task(fix_task["id"], phase="review")
    db.set_setting("runner_enabled", "true")
    monkeypatch.setattr(coord, "_run_review_phase", review_to_fix)
    await coord._execute_task(db.get_task(fix_task["id"]) or fix_task)
    assert coord.engine_state == "paused"

    # _execute_task stops when _stop_requested is set inside fix check
    async def review_sets_stop(t: dict[str, object], r: dict[str, object]) -> bool:
        db.update_task(fix_task["id"], phase="fix")
        coord._stop_requested = True
        return False

    db.update_task(fix_task["id"], phase="review")
    db.set_setting("runner_enabled", "true")
    coord._stop_requested = False
    monkeypatch.setattr(coord, "_run_review_phase", review_sets_stop)
    await coord._execute_task(db.get_task(fix_task["id"]) or fix_task)
    coord._stop_requested = False

    # _execute_task re-raises unrequested CancelledError
    async def review_cancels(t: dict[str, object], r: dict[str, object]) -> bool:
        raise asyncio.CancelledError()

    db.update_task(fix_task["id"], phase="review")
    monkeypatch.setattr(coord, "_run_review_phase", review_cancels)
    with pytest.raises(asyncio.CancelledError):
        await coord._execute_task(db.get_task(fix_task["id"]) or fix_task)


async def test_implement_and_fix_handle_needs_input_and_plan_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("atc.human_input.send_desktop_notification", lambda *_a, **_kw: None)
    db, coord, repo, wt_dir, _provider, _agent = _make_env(tmp_path)

    def _mk_result(conv_id: str, output: dict[str, object]) -> AgentTurnResult:
        return AgentTurnResult(
            status="SUCCESS",
            conversation_id=conv_id,
            structured_output=output,
            response_text="",
            usage=TokenUsage(10, 5, 0, 0, 15),
            duration_seconds=0.1,
            num_turns=1,
        )

    # 1) implement -> needs_input
    t_input = db.create_task(repo["id"], 101, status="queued", phase="implement")

    async def turn_needs_input(**kwargs: object) -> AgentTurnResult:
        return _mk_result(
            "conv-in",
            {
                "status": "needs_input",
                "pr_number": 0,
                "pr_url": "",
                "branch": "feat/101",
                "worktree_dir": str(wt_dir),
                "summary": "Which cache backend?",
                "questions": [{"id": "cache", "question": "Redis or memory?"}],
            },
        )

    monkeypatch.setattr(coord, "_run_turn_with_retries", turn_needs_input)
    ok = await run_implement_phase(coord, t_input, repo)
    assert ok is False
    saved = db.get_task(t_input["id"])
    assert saved is not None and saved["status"] == "awaiting_input"
    assert saved["pending_questions"][0]["id"] == "cache"

    # 2) implement -> plan_ready with plan_markdown
    t_plan = db.create_task(repo["id"], 102, status="queued", phase="implement")

    async def turn_plan_ready(**kwargs: object) -> AgentTurnResult:
        return _mk_result(
            "conv-plan",
            {
                "status": "plan_ready",
                "artifact_type": "plan",
                "plan_markdown": "## Proposal\nStep 1",
                "pr_number": 0,
                "pr_url": "",
                "branch": "feat/102",
                "worktree_dir": str(wt_dir),
                "summary": "Plan ready",
            },
        )

    monkeypatch.setattr(coord, "_run_turn_with_retries", turn_plan_ready)
    assert await run_implement_phase(coord, t_plan, repo) is False
    saved_plan = db.get_task(t_plan["id"])
    assert saved_plan is not None and saved_plan["status"] == "awaiting_approval"
    assert saved_plan["plan_markdown"] == "## Proposal\nStep 1"

    # 3) implement -> done with artifact_type=plan and plan_markdown
    t_plan2 = db.create_task(repo["id"], 103, status="queued", phase="implement")

    async def turn_done_plan(**kwargs: object) -> AgentTurnResult:
        return _mk_result(
            "conv-plan2",
            {
                "status": "done",
                "artifact_type": "plan",
                "plan_markdown": "## Arch Plan",
                "pr_number": 0,
                "pr_url": "",
                "branch": "",
                "worktree_dir": str(wt_dir),
                "summary": "Plan complete",
            },
        )

    monkeypatch.setattr(coord, "_run_turn_with_retries", turn_done_plan)
    assert await run_implement_phase(coord, t_plan2, repo) is False
    saved_plan2 = db.get_task(t_plan2["id"])
    assert saved_plan2 is not None and saved_plan2["status"] == "awaiting_approval"

    # 4) implement -> plan_ready with empty plan and empty summary escalates
    t_empty = db.create_task(repo["id"], 104, status="queued", phase="implement")

    async def turn_empty_plan(**kwargs: object) -> AgentTurnResult:
        return _mk_result(
            "conv-empty",
            {
                "status": "plan_ready",
                "artifact_type": "plan",
                "plan_markdown": "   ",
                "pr_number": 0,
                "pr_url": "",
                "branch": "",
                "worktree_dir": "",
                "summary": "",
            },
        )

    monkeypatch.setattr(coord, "_run_turn_with_retries", turn_empty_plan)
    assert await run_implement_phase(coord, t_empty, repo) is False
    saved_empty = db.get_task(t_empty["id"])
    assert saved_empty is not None and saved_empty["status"] == "needs_human"
    assert "without plan content" in saved_empty["error_message"]

    # 5) fix -> needs_input
    t_fix = db.create_task(repo["id"], 105, status="fixing", phase="fix")
    db.update_task(t_fix["id"], worktree_dir=str(wt_dir), branch="feat/105", pr_number=7)

    async def fix_needs_input(**kwargs: object) -> AgentTurnResult:
        return _mk_result(
            "conv-fix",
            {
                "status": "needs_input",
                "pr_number": 7,
                "pr_url": "https://example.com/pr/7",
                "branch": "feat/105",
                "worktree_dir": str(wt_dir),
                "summary": "Pick error code",
                "questions": [{"id": "code", "question": "Return 400 or 422?"}],
            },
        )

    monkeypatch.setattr(coord, "_run_turn_with_retries", fix_needs_input)
    assert await run_fix_phase(coord, db.get_task(t_fix["id"]) or t_fix, repo) is False
    saved_fix = db.get_task(t_fix["id"])
    assert saved_fix is not None and saved_fix["status"] == "awaiting_input"
    assert saved_fix["stage"] == "implement"
