"""Tests for LocalTaskProvider (`.atc/tasks.json`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from atc.providers import LocalTaskProvider, TaskProviderError


async def test_local_task_provider_lifecycle(tmp_path: Path) -> None:
    provider = LocalTaskProvider()
    ws = await provider.validate_workspace(tmp_path)
    assert ws == tmp_path.resolve()

    await provider.init_tags(ws, {"auto-ready": ("0E8A16", "Ready")})
    qfile = ws / ".atc" / "tasks.json"
    assert qfile.is_file()

    qfile.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "id": "101",
                        "title": "Refactor widget",
                        "url": "",
                        "state": "OPEN",
                        "labels": ["auto-ready"],
                    },
                    {
                        "id": "102",
                        "title": "Already open PR",
                        "url": "",
                        "state": "OPEN",
                        "labels": ["auto-pr-open"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    assert await provider.count_open_reviews(ws) == 1
    queued = await provider.list_queued_items(ws, "auto-ready")
    assert [item.id for item in queued] == ["101"]

    item = await provider.get_item(ws, "101")
    assert item.title == "Refactor widget"

    await provider.transition_item(ws, "101", "auto-ready", "auto-in-progress")
    assert await provider.list_queued_items(ws, "auto-ready") == []

    await provider.post_comment(ws, "issue", "101", "Review note")
    await provider.mark_review_ready(ws, "101")
    saved = json.loads(qfile.read_text(encoding="utf-8"))
    t101 = next(t for t in saved["tasks"] if t["id"] == "101")
    assert t101["labels"] == ["auto-in-progress"]
    assert t101["pr_ready"] is True
    assert t101["comments"] == [{"target_kind": "issue", "body": "Review note"}]

    with pytest.raises(TaskProviderError, match="not found"):
        await provider.get_item(ws, "999")

    # Extended methods: create_draft_review, get_review_context, create_followup_item
    pr_num, pr_url = await provider.create_draft_review(
        ws,
        branch="feat/101-widget",
        base_branch="main",
        title="feat: widget",
        body="Closes #101",
    )
    assert pr_num == 1
    assert pr_url == "local://pr/1"
    # Idempotent reuse by branch
    assert await provider.create_draft_review(
        ws, branch="feat/101-widget", base_branch="main", title="x", body="y"
    ) == (1, "local://pr/1")

    ctx = await provider.get_review_context(ws, "1")
    assert ctx["number"] == 1
    assert ctx["head_branch"] == "feat/101-widget"
    assert ctx["mergeable"] == ""
    assert ctx["merge_state_status"] == ""
    assert await provider.get_review_context(ws, "999") == {}

    await provider.update_review(ws, "1")  # no-op when both title and body are None
    await provider.update_review(ws, "1", title="feat: updated widget", body="## Summary\n\n- Ok")
    ctx_updated = await provider.get_review_context(ws, "1")
    assert ctx_updated["title"] == "feat: updated widget"
    assert ctx_updated["body"] == "## Summary\n\n- Ok"

    # Merge state fields are normalized to uppercase
    saved_with_merge = json.loads(qfile.read_text(encoding="utf-8"))
    for entry in saved_with_merge["tasks"]:
        if entry.get("pr_number") == 1:
            entry["mergeable"] = " conflicting "
            entry["merge_state_status"] = " dirty "
    qfile.write_text(json.dumps(saved_with_merge), encoding="utf-8")
    ctx_merge = await provider.get_review_context(ws, "1")
    assert ctx_merge["mergeable"] == "CONFLICTING"
    assert ctx_merge["merge_state_status"] == "DIRTY"

    fu_url = await provider.create_followup_item(
        ws,
        title="chore: clean up",
        body="Follow-up",
        labels=["auto-ready", "chore"],
        excluded_labels={"auto-ready"},
    )
    assert fu_url == "local://issue/103"
    fu_item = await provider.get_item(ws, "103")
    assert fu_item.body == "Follow-up"
    assert fu_item.labels == ["chore"]

    # get_review_state
    assert await provider.get_review_state(ws, "1") == "open"
    assert await provider.get_review_state(ws, "999") == "unknown"
    saved = json.loads(qfile.read_text(encoding="utf-8"))
    for entry in saved["tasks"]:
        if entry.get("pr_number") == 1:
            entry["state"] = "MERGED"
    qfile.write_text(json.dumps(saved), encoding="utf-8")
    assert await provider.get_review_state(ws, "1") == "merged"
    saved["tasks"][-1]["pr_number"] = 2
    saved["tasks"][-1]["state"] = "CLOSED"
    saved["tasks"].append({"id": "pr-3", "pr_number": 3, "state": "WEIRD"})
    qfile.write_text(json.dumps(saved), encoding="utf-8")
    assert await provider.get_review_state(ws, "2") == "closed"
    assert await provider.get_review_state(ws, "3") == "unknown"


async def test_local_get_review_state_prefers_pr_over_issue_id_collision(tmp_path: Path) -> None:
    provider = LocalTaskProvider()
    ws = await provider.validate_workspace(tmp_path)
    qfile = ws / ".atc" / "tasks.json"
    qfile.parent.mkdir(parents=True, exist_ok=True)

    # Closed issue "1" precedes open PR 1 -> must return "open"
    qfile.write_text(
        json.dumps(
            {
                "tasks": [
                    {"id": "1", "title": "Issue 1", "state": "CLOSED"},
                    {"id": "pr-1", "pr_number": 1, "title": "PR 1", "state": "OPEN"},
                    {"id": "4", "title": "Issue 4", "state": "OPEN"},
                    {"id": "pr-4", "title": "PR 4 without pr_number", "state": "CLOSED"},
                    {"id": "50", "title": "Standalone entry", "state": "CLOSED"},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert await provider.get_review_state(ws, "1") == "open"
    assert await provider.get_review_state(ws, "4") == "closed"
    assert await provider.get_review_state(ws, "50") == "closed"
    assert await provider.get_review_state(ws, "999") == "unknown"

    # Open issue "1" precedes merged PR 1 -> must return "merged"
    data = json.loads(qfile.read_text(encoding="utf-8"))
    data["tasks"][0]["state"] = "OPEN"
    data["tasks"][1]["state"] = "MERGED"
    qfile.write_text(json.dumps(data), encoding="utf-8")
    assert await provider.get_review_state(ws, "1") == "merged"

