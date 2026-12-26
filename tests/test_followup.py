"""Unit tests for `atc.followup` (FollowupRunner chat and re-verify modes)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from atc.agents import (
    AgentRegistry,
    AgentTurnRequest,
    AgentTurnResult,
    EventCallback,
    QuotaReport,
    TokenUsage,
)
from atc.coordinator import Coordinator
from atc.db import Database
from atc.events import CoordinatorConflictError
from atc.followup import FollowupRunner
from atc.providers import TaskProviderRegistry, WorkItem


class _DummyProvider:
    name = "github"
    display_name = "Dummy"

    async def validate_workspace(self, path: str | Path) -> Path:
        return Path(path).resolve()

    async def count_open_reviews(self, workspace: Path) -> int:
        return 0

    async def list_queued_items(
        self, workspace: Path, queue_filter: str, limit: int = 20
    ) -> list[WorkItem]:
        return []

    async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
        return WorkItem(id=item_id, title=f"Issue {item_id}", url="")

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


class _ChatAgent:
    name = "agy"
    display_name = "Chat Agent"

    def is_available(self) -> bool:
        return True

    async def list_models(self) -> list[dict[str, str]]:
        return []

    async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
        return None

    async def run_turn(
        self, request: AgentTurnRequest, on_event: EventCallback | None = None
    ) -> AgentTurnResult:
        if on_event is not None:
            await on_event(
                {
                    "event": "step_update",
                    "step_update": {
                        "step_index": 0,
                        "step_type": "agent_response",
                        "state": "RUNNING",
                        "text_delta": "Hello from ",
                    },
                }
            )
        return AgentTurnResult(
            status="SUCCESS",
            conversation_id="conv-followup-1",
            structured_output=None,
            response_text="Hello from followup",
            usage=TokenUsage(10, 5, 0, 0, 15),
            duration_seconds=0.1,
            num_turns=1,
        )


def _setup(tmp_path: Path) -> tuple[Database, Coordinator, FollowupRunner, dict[str, object]]:
    repo_dir = tmp_path / "repo"
    wt_dir = tmp_path / "wt"
    repo_dir.mkdir()
    wt_dir.mkdir()
    db = Database(tmp_path / "atc.db")
    repo = db.add_repo("repo", str(repo_dir), task_provider="github", agent_provider="agy")
    agent_reg = AgentRegistry(load_builtins=False, load_entry_points=False)
    agent_reg.register(_ChatAgent())
    tp_reg = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    tp_reg.register(_DummyProvider())
    coord = Coordinator(db, agents=agent_reg, task_providers=tp_reg)
    return db, coord, FollowupRunner(coord), repo


async def test_followup_runner_chat_and_validation(tmp_path: Path) -> None:
    db, coord, runner, repo = _setup(tmp_path)
    wt_dir = tmp_path / "wt"
    task = db.create_task(
        int(repo["id"]),  # type: ignore[arg-type]
        1,
        status="needs_human",
        phase="fix",
    )
    db.update_task(task["id"], worktree_dir=str(wt_dir))

    with pytest.raises(LookupError):
        await runner.followup_task(9999, "hi")
    with pytest.raises(ValueError, match="empty"):
        await runner.followup_task(task["id"], "   ")

    res = await runner.followup_task(task["id"], "Explain the failure", reverify=False)
    assert res["mode"] == "chat"
    assert res["running"] is True
    assert coord._manual_task is not None
    await coord._manual_task

    msgs = db.list_task_messages(task["id"])
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"
    assert "Hello from followup" in msgs[1]["content"]

    db.update_task(task["id"], status="reviewing")
    with pytest.raises(CoordinatorConflictError):
        await runner.followup_task(task["id"], "again")

    # Wait briefly to ensure event loop cleanliness
    await asyncio.sleep(0)
