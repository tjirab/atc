"""Unit tests for `atc.ci_gate` (CIGate polling, failure formatting, and edge branches)."""

from __future__ import annotations

from pathlib import Path

import pytest

from atc.agents import AgentRegistry
from atc.ci_gate import (
    CIGate,
    format_ci_blocking_issues,
    format_ci_failure_summary,
    merge_conflict_blocking_issue,
)
from atc.coordinator import Coordinator
from atc.db import Database
from atc.providers import (
    CICheckItem,
    CICheckResult,
    TaskProviderError,
    TaskProviderRegistry,
    WorkItem,
)


class _CIStubProvider:
    name = "github"
    display_name = "CI Stub"

    def __init__(self, responses: list[CICheckResult | Exception]) -> None:
        self.responses = list(responses)
        self.calls: list[bool] = []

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

    async def get_review_checks(
        self,
        workspace: Path,
        review_id: str,
        *,
        expected_sha: str = "",
        include_failure_logs: bool = False,
    ) -> CICheckResult:
        self.calls.append(include_failure_logs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _make_coord(tmp_path: Path, provider: _CIStubProvider) -> tuple[Database, Coordinator, Path]:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    db = Database(tmp_path / "atc.db")
    db.add_repo("repo", str(repo_dir), task_provider="github", max_rounds=3)
    agent_reg = AgentRegistry(load_builtins=False, load_entry_points=False)
    tp_reg = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    tp_reg.register(provider)
    coord = Coordinator(db, agents=agent_reg, task_providers=tp_reg)
    return db, coord, repo_dir


def test_format_helpers_and_summary_fallback() -> None:
    msg_auto = merge_conflict_blocking_issue(12, "main", auto_git=True)
    assert "will prepare the merge" in msg_auto
    msg_manual = merge_conflict_blocking_issue(0, "develop", auto_git=False)
    assert "This PR has merge conflicts with `develop`" in msg_manual

    ci_conflict = CICheckResult(
        status="failed", summary="conflicts", merge_conflict=True, base_branch="main"
    )
    assert "merge conflicts with `main`" in format_ci_failure_summary(7, ci_conflict)
    assert format_ci_failure_summary(7, CICheckResult(status="failed", summary="1 failed")) == (
        "CI checks failed on PR #7 (1 failed)."
    )

    # Fallback to ci_res.summary when no checks exist and not a merge conflict
    fallback = format_ci_blocking_issues(
        CICheckResult(status="failed", summary="Remote check suite errored", failed_logs="boom")
    )
    assert fallback == ["Remote check suite errored", "CI failure logs:\nboom"]


async def test_wait_for_ci_checks_invalid_settings_and_error_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Invalid numeric settings fall back to defaults; failed log fetch error returns initial res
    provider = _CIStubProvider(
        [
            CICheckResult(
                status="failed",
                summary="lint failed",
                checks=[CICheckItem(name="lint", status="fail", conclusion="FAILURE")],
            ),
            TaskProviderError("log fetch failed"),
        ]
    )
    db, coord, repo_dir = _make_coord(tmp_path, provider)
    db.set_setting("ci_timeout_sec", "not-a-number")
    db.set_setting("ci_poll_interval_sec", "bad")
    gate = CIGate(coord)
    res = await gate.wait_for_ci_checks(
        task_id=1,
        pr_number=5,
        repo_path=repo_dir,
        worktree_path=tmp_path / "missing",
        provider=provider,
    )
    assert res is not None and res.status == "failed"
    assert provider.calls == [False, True]

    # 2) Pending timeout with a failing check fetches logs and flips status to "failed"
    provider2 = _CIStubProvider(
        [
            CICheckResult(
                status="pending",
                summary="1 fail, 1 running",
                checks=[
                    CICheckItem(name="unit", status="fail", conclusion="FAILURE"),
                    CICheckItem(name="e2e", status="pending", conclusion=""),
                ],
            ),
            CICheckResult(
                status="pending",
                summary="1 fail, 1 running",
                failed_logs="assert False",
                checks=[CICheckItem(name="unit", status="fail", conclusion="FAILURE")],
            ),
        ]
    )
    db.set_setting("ci_timeout_sec", "1")
    db.set_setting("ci_poll_interval_sec", "0")
    coord.task_providers.register(provider2)

    class _InstantLoop:
        def __init__(self) -> None:
            self.t = 0.0

        def time(self) -> float:
            val = self.t
            self.t += 2.0
            return val

    monkeypatch.setattr("atc.ci_gate.asyncio.get_running_loop", lambda: _InstantLoop())
    res2 = await gate.wait_for_ci_checks(
        task_id=1,
        pr_number=5,
        repo_path=repo_dir,
        worktree_path=tmp_path / "missing",
        provider=provider2,
    )
    assert res2 is not None and res2.status == "failed"
    assert res2.failed_logs == "assert False"

    # 3) Provider returning status="error" directly falls through cleanly
    provider3 = _CIStubProvider([CICheckResult(status="error", summary="API 502")])
    res3 = await gate.wait_for_ci_checks(
        task_id=1,
        pr_number=5,
        repo_path=repo_dir,
        worktree_path=tmp_path / "missing",
        provider=provider3,
    )
    assert res3 is not None and res3.status == "error"
    assert res3.summary == "API 502"


async def test_check_task_ci_handles_task_deleted_mid_flight(tmp_path: Path) -> None:
    provider = _CIStubProvider(
        [
            CICheckResult(
                status="failed",
                summary="build failed",
                checks=[CICheckItem(name="build", status="fail", conclusion="FAILURE")],
            )
        ]
    )
    db, coord, repo_dir = _make_coord(tmp_path, provider)
    repo = db.list_repos()[0]
    task = db.create_task(
        repo["id"],
        10,
        source_provider="github",
        status="approved",
        phase="done",
    )
    db.update_task(task["id"], pr_number=10, worktree_dir=str(repo_dir))

    orig_get_checks = provider.get_review_checks

    async def deleting_get_checks(
        workspace: Path,
        review_id: str,
        *,
        expected_sha: str = "",
        include_failure_logs: bool = False,
    ) -> CICheckResult:
        res = await orig_get_checks(
            workspace,
            review_id,
            expected_sha=expected_sha,
            include_failure_logs=include_failure_logs,
        )
        with db.connect() as conn:
            conn.execute("DELETE FROM tasks WHERE id = ?", (task["id"],))
        return res

    provider.get_review_checks = deleting_get_checks  # type: ignore[method-assign]
    gate = CIGate(coord)
    with pytest.raises(LookupError, match="not found"):
        await gate.check_task_ci(task["id"], auto_fix=True)
