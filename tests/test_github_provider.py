"""Unit tests for GitHubTaskProvider issue/PR pre-fetch, draft PR, and triage helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from atc.providers import GitHubTaskProvider, TaskProviderError


async def test_github_provider_extended_methods(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = GitHubTaskProvider()
    calls: list[tuple[str, ...]] = []

    async def fake_run(self, *args: str, cwd: Path | None = None) -> str:
        calls.append(args)
        if args[:3] == ("gh", "issue", "view"):
            return json.dumps(
                {
                    "number": 7,
                    "title": "Improve UI",
                    "body": "Full description",
                    "labels": [{"name": "enhancement"}, {"name": "auto-ready"}],
                    "url": "https://github.com/o/r/issues/7",
                    "state": "OPEN",
                }
            )
        if args[:3] == ("gh", "pr", "view") and "files" not in args[-1]:
            if getattr(fake_run, "existing", False):
                return json.dumps({"number": 12, "url": "https://github.com/o/r/pull/12"})
            if getattr(fake_run, "after_create_empty", False):
                return json.dumps({"number": 0, "url": ""})
            if getattr(fake_run, "after_create", False):
                return json.dumps({"number": 15, "url": "https://github.com/o/r/pull/15"})
            raise TaskProviderError("no PR found")
        if args[:3] == ("gh", "pr", "create"):
            if getattr(fake_run, "plain_out_empty", False):
                fake_run.after_create_empty = True
                return "Created"
            if getattr(fake_run, "plain_out", False):
                fake_run.after_create = True
                return "Created"
            return "https://github.com/o/r/pull/14"
        if args[:3] == ("gh", "pr", "view") and "files" in args[-1]:
            return json.dumps(
                {
                    "number": 14,
                    "title": "feat: improve UI",
                    "body": "Closes #7",
                    "headRefName": "feat/7-improve-ui",
                    "baseRefName": "main",
                    "url": "https://github.com/o/r/pull/14",
                    "files": [{"path": "src/atc/web.py"}],
                }
            )
        if args[:3] == ("gh", "pr", "diff"):
            return "diff --git a/x b/x\n" + ("+line\n" * 20)
        if args[:3] == ("gh", "issue", "create"):
            return "https://github.com/o/r/issues/99"
        return ""

    monkeypatch.setattr(GitHubTaskProvider, "_run", fake_run)

    item = await provider.get_item(tmp_path, "7")
    assert item.body == "Full description"
    assert item.labels == ["enhancement", "auto-ready"]

    # Create draft PR returning URL directly
    num, url = await provider.create_draft_review(
        tmp_path, branch="feat/7-improve-ui", base_branch="main", title="feat: ui", body="Closes #7"
    )
    assert (num, url) == (14, "https://github.com/o/r/pull/14")

    # Fallback lookup when `gh pr create` does not print URL
    fake_run.plain_out = True
    num2, url2 = await provider.create_draft_review(
        tmp_path, branch="feat/7-new", base_branch="main", title="feat: new", body="b"
    )
    assert (num2, url2) == (15, "https://github.com/o/r/pull/15")
    fake_run.plain_out = False
    fake_run.after_create = False

    # Fallback error when PR number cannot be determined
    fake_run.plain_out_empty = True
    with pytest.raises(TaskProviderError, match="Could not determine PR number"):
        await provider.create_draft_review(
            tmp_path, branch="feat/7-err", base_branch="main", title="feat: err", body="b"
        )
    fake_run.plain_out_empty = False
    fake_run.after_create_empty = False

    # Reuse existing open PR
    fake_run.existing = True
    assert await provider.create_draft_review(
        tmp_path, branch="feat/7-improve-ui", base_branch="main", title="t", body="b"
    ) == (12, "https://github.com/o/r/pull/12")
    fake_run.existing = False

    # Review context with diff truncation
    ctx = await provider.get_review_context(tmp_path, "14", max_diff_chars=30)
    assert ctx["number"] == 14
    assert ctx["files"] == ["src/atc/web.py"]
    assert "diff truncated at 30 chars" in ctx["diff"]

    # Followup issue strips excluded labels
    created_url = await provider.create_followup_item(
        tmp_path,
        title="perf: cache",
        body="Details",
        labels=["auto-ready", "enhancement"],
        excluded_labels={"auto-ready"},
    )
    assert created_url == "https://github.com/o/r/issues/99"
    issue_cmd = calls[-1]
    assert "auto-ready" not in issue_cmd
    assert "enhancement" in issue_cmd

    # update_review supports no-op, title-only, body-only, and both
    prev_len = len(calls)
    await provider.update_review(tmp_path, "14")
    assert len(calls) == prev_len

    await provider.update_review(tmp_path, "14", title="chore(ci): updated")
    assert calls[-1] == ("gh", "pr", "edit", "14", "--title", "chore(ci): updated")

    await provider.update_review(tmp_path, "14", body="## Verification\nPASS")
    assert calls[-1] == ("gh", "pr", "edit", "14", "--body", "## Verification\nPASS")

    await provider.update_review(tmp_path, "14", title="t", body="b")
    assert calls[-1] == ("gh", "pr", "edit", "14", "--title", "t", "--body", "b")
