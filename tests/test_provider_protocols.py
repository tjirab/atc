"""Tests for formalized TaskProvider capability protocols and signature parity."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from atc.agents import AgentRegistry
from atc.ci_gate import CIGate
from atc.coordinator import Coordinator
from atc.db import Database
from atc.providers import (
    AzureDevOpsTaskProvider,
    CICheckProvider,
    DraftReviewProvider,
    FollowupItemProvider,
    GitHubTaskProvider,
    LocalTaskProvider,
    ReviewContextProvider,
    ReviewUpdateProvider,
    TaskProvider,
    TaskProviderRegistry,
    WorkItem,
)

ALL_CAPABILITY_PROTOCOLS = (
    DraftReviewProvider,
    ReviewContextProvider,
    ReviewUpdateProvider,
    FollowupItemProvider,
    CICheckProvider,
)

PROTOCOL_METHODS: tuple[tuple[type[object], str], ...] = (
    (DraftReviewProvider, "create_draft_review"),
    (ReviewContextProvider, "get_review_context"),
    (ReviewUpdateProvider, "update_review"),
    (FollowupItemProvider, "create_followup_item"),
    (CICheckProvider, "get_review_checks"),
)


class _CoreOnlyProvider:
    """Minimal TaskProvider implementing none of the optional capability protocols."""

    name = "core"
    display_name = "Core Only"

    async def validate_workspace(self, path: str | Path) -> Path:
        return Path(path).resolve()

    async def count_open_reviews(self, workspace: Path) -> int:
        return 0

    async def list_queued_items(
        self, workspace: Path, queue_filter: str, limit: int = 20
    ) -> list[WorkItem]:
        return []

    async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
        return WorkItem(id=item_id, title="", url="")

    async def transition_item(
        self,
        workspace: Path,
        item_id: str,
        remove_tag: str | None,
        add_tag: str | None,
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


class _DisabledAttrsProvider(_CoreOnlyProvider):
    """Provider explicitly setting capability method names to None."""

    get_review_checks = None
    create_draft_review = None


def _signature_shape(fn: object) -> tuple[list[tuple[str, inspect._ParameterKind, object]], str]:
    sig = inspect.signature(fn)  # type: ignore[arg-type]
    params = [
        (name, param.kind, param.default)
        for name, param in sig.parameters.items()
        if name != "self"
    ]
    return params, str(sig.return_annotation)


def test_builtin_and_stub_protocol_conformance() -> None:
    gh = GitHubTaskProvider()
    azdo = AzureDevOpsTaskProvider()
    local = LocalTaskProvider()
    core = _CoreOnlyProvider()
    disabled = _DisabledAttrsProvider()

    for full_provider in (gh, azdo):
        assert isinstance(full_provider, TaskProvider)
        for proto in ALL_CAPABILITY_PROTOCOLS:
            assert isinstance(full_provider, proto)

    assert isinstance(local, TaskProvider)
    assert isinstance(local, DraftReviewProvider)
    assert isinstance(local, ReviewContextProvider)
    assert isinstance(local, ReviewUpdateProvider)
    assert isinstance(local, FollowupItemProvider)
    assert not isinstance(local, CICheckProvider)

    assert isinstance(core, TaskProvider)
    for proto in ALL_CAPABILITY_PROTOCOLS:
        assert not isinstance(core, proto)

    assert isinstance(disabled, TaskProvider)
    assert not isinstance(disabled, CICheckProvider)
    assert not isinstance(disabled, DraftReviewProvider)


def test_capability_protocol_signature_parity() -> None:
    full_providers: tuple[type[object], ...] = (GitHubTaskProvider, AzureDevOpsTaskProvider)
    for proto, method_name in PROTOCOL_METHODS:
        expected_params, expected_ret = _signature_shape(getattr(proto, method_name))
        for cls in full_providers:
            actual_params, actual_ret = _signature_shape(getattr(cls, method_name))
            assert actual_params == expected_params, (
                f"{cls.__name__}.{method_name} parameters mismatch"
            )
            assert actual_ret == expected_ret, (
                f"{cls.__name__}.{method_name} return annotation mismatch"
            )

        if proto is not CICheckProvider:
            local_params, local_ret = _signature_shape(getattr(LocalTaskProvider, method_name))
            assert local_params == expected_params, (
                f"LocalTaskProvider.{method_name} parameters mismatch"
            )
            assert local_ret == expected_ret, (
                f"LocalTaskProvider.{method_name} return annotation mismatch"
            )


async def test_ci_gate_rejects_local_provider_via_protocol(tmp_path: Path) -> None:
    repo_dir = tmp_path / "local-repo"
    repo_dir.mkdir()
    db = Database(tmp_path / "atc.db")
    repo = db.add_repo("local-repo", str(repo_dir), task_provider="local", max_rounds=2)
    task = db.create_task(
        repo["id"],
        1,
        source_provider="local",
        status="approved",
        phase="done",
    )
    db.update_task(task["id"], pr_number=1, worktree_dir=str(repo_dir))

    local = LocalTaskProvider()
    agent_reg = AgentRegistry(load_builtins=False, load_entry_points=False)
    tp_reg = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    tp_reg.register(local)
    coord = Coordinator(db, agents=agent_reg, task_providers=tp_reg)
    gate = CIGate(coord)

    assert (
        await gate.wait_for_ci_checks(
            task_id=task["id"],
            pr_number=1,
            repo_path=repo_dir,
            worktree_path=repo_dir,
            provider=local,
        )
        is None
    )

    with pytest.raises(ValueError, match="does not support CI checks"):
        await gate.check_task_ci(task["id"])
