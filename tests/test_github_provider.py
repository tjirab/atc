"""Unit tests for GitHubTaskProvider issue/PR pre-fetch, draft PR, and triage helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from atc.providers import GitHubTaskProvider, TaskProviderError
from atc.providers.github import _extract_ci_log_excerpt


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
    assert ctx["mergeable"] == ""
    assert ctx["merge_state_status"] == ""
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


def test_extract_ci_log_excerpt_strips_timestamps_and_cleanup() -> None:
    raw = (
        "\ufeff2026-12-19T17:19:09.9125992Z =================================== FAILURES ===\n"
        "2026-12-19T17:19:09.9142024Z FAILED test_bruin.py::test_loop - AssertionError\n"
        "2026-12-19T17:19:10.1563957Z Post job cleanup.\n"
        "2026-12-19T17:19:10.4485341Z Cleaning up orphan processes\n"
    )
    excerpt = _extract_ci_log_excerpt(raw)
    assert "2026-12-19T" not in excerpt
    assert "FAILED test_bruin.py::test_loop" in excerpt
    assert "Post job cleanup." not in excerpt
    assert "Cleaning up orphan processes" not in excerpt

    short = _extract_ci_log_excerpt("line1\nline2\nCleaning up orphan processes\n", limit=20)
    assert short == "line1\nline2"


async def test_github_provider_get_review_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = GitHubTaskProvider()
    calls: list[tuple[str, ...]] = []
    mode = "none"

    async def fake_run(self, *args: str, cwd: Path | None = None) -> str:
        calls.append(args)
        if args[:3] == ("gh", "pr", "view"):
            if mode == "bad_json":
                return "{not-json"
            if mode == "none":
                return json.dumps({"headRefOid": "abc12345", "statusCheckRollup": []})
            if mode == "sha_mismatch":
                return json.dumps(
                    {
                        "headRefOid": "oldsha000",
                        "statusCheckRollup": [
                            {
                                "__typename": "CheckRun",
                                "name": "test",
                                "status": "COMPLETED",
                                "conclusion": "SUCCESS",
                            }
                        ],
                    }
                )
            if mode == "passed":
                return json.dumps(
                    {
                        "headRefOid": "abc12345",
                        "statusCheckRollup": [
                            {
                                "__typename": "CheckRun",
                                "name": "test (3.12)",
                                "workflowName": "CI",
                                "status": "COMPLETED",
                                "conclusion": "SUCCESS",
                            },
                            {
                                "__typename": "CheckRun",
                                "name": "optional",
                                "workflowName": "CI",
                                "status": "COMPLETED",
                                "conclusion": "SKIPPED",
                            },
                            {
                                "__typename": "StatusContext",
                                "context": "docs/readthedocs",
                                "state": "SUCCESS",
                                "targetUrl": "https://rtd.example/556",
                            },
                        ],
                    }
                )
            if mode == "pending":
                return json.dumps(
                    {
                        "headRefOid": "abc12345",
                        "statusCheckRollup": [
                            {
                                "__typename": "CheckRun",
                                "name": "test (3.12)",
                                "status": "IN_PROGRESS",
                                "conclusion": "",
                            },
                            {
                                "__typename": "StatusContext",
                                "context": "docs/readthedocs",
                                "state": "PENDING",
                            },
                        ],
                    }
                )
            if mode == "failed_with_cancelled":
                return json.dumps(
                    {
                        "headRefOid": "abc12345",
                        "statusCheckRollup": [
                            {
                                "__typename": "CheckRun",
                                "name": "test (3.12)",
                                "workflowName": "CI",
                                "status": "COMPLETED",
                                "conclusion": "CANCELLED",
                                "detailsUrl": "https://github.com/o/r/actions/runs/100/job/201",
                            },
                            {
                                "__typename": "CheckRun",
                                "name": "test (3.13)",
                                "workflowName": "CI",
                                "status": "COMPLETED",
                                "conclusion": "FAILURE",
                                "detailsUrl": "https://github.com/o/r/actions/runs/100/job/202",
                            },
                            {
                                "__typename": "StatusContext",
                                "context": "external/lint",
                                "state": "FAILURE",
                                "targetUrl": "https://ci.example/9",
                            },
                        ],
                    }
                )
            if mode == "cancelled_only":
                return json.dumps(
                    {
                        "headRefOid": "abc12345",
                        "statusCheckRollup": [
                            {
                                "__typename": "CheckRun",
                                "name": "test (3.12)",
                                "workflowName": "CI",
                                "status": "COMPLETED",
                                "conclusion": "CANCELLED",
                                "detailsUrl": "https://github.com/o/r/actions/runs/100/job/203",
                            }
                        ],
                    }
                )
            if mode == "conflicting_with_rtd":
                return json.dumps(
                    {
                        "headRefOid": "abc12345",
                        "baseRefName": "main",
                        "mergeable": "CONFLICTING",
                        "mergeStateStatus": "DIRTY",
                        "statusCheckRollup": [
                            {
                                "__typename": "StatusContext",
                                "context": "docs/readthedocs.org:tff",
                                "state": "SUCCESS",
                                "targetUrl": "https://rtd.example/556",
                            }
                        ],
                    }
                )
            if mode == "dirty_only":
                return json.dumps(
                    {
                        "headRefOid": "abc12345",
                        "baseRefName": "develop",
                        "mergeable": "",
                        "mergeStateStatus": "DIRTY",
                        "statusCheckRollup": [],
                    }
                )
            if mode == "unknown_mergeable":
                return json.dumps(
                    {
                        "headRefOid": "abc12345",
                        "baseRefName": "main",
                        "mergeable": "UNKNOWN",
                        "mergeStateStatus": "UNKNOWN",
                        "statusCheckRollup": [
                            {
                                "__typename": "StatusContext",
                                "context": "docs/readthedocs.org:tff",
                                "state": "SUCCESS",
                            }
                        ],
                    }
                )
        if args[:2] == ("gh", "api"):
            if "203" in args[2]:
                raise TaskProviderError("api unavailable")
            return "2026-12-19T17:19:09Z FAILED test_bruin.py::test_loop\n"
        if args[:3] == ("gh", "run", "view"):
            return "2026-12-19T17:19:09Z Cancelled fallback log\n"
        return ""

    monkeypatch.setattr(GitHubTaskProvider, "_run", fake_run)

    # 1) Empty rollup -> none
    res_none = await provider.get_review_checks(tmp_path, "556", expected_sha="abc12345")
    assert res_none.status == "none"

    # 2) SHA mismatch -> pending
    mode = "sha_mismatch"
    res_sha = await provider.get_review_checks(tmp_path, "556", expected_sha="abc12345")
    assert res_sha.status == "pending"
    assert "sync" in res_sha.summary

    # 3) All passed
    mode = "passed"
    res_pass = await provider.get_review_checks(tmp_path, "556", expected_sha="abc12345")
    assert res_pass.status == "passed"
    assert len(res_pass.checks) == 3

    # 4) Pending
    mode = "pending"
    res_pend = await provider.get_review_checks(tmp_path, "556")
    assert res_pend.status == "pending"

    # 5) Failed + fail-fast cancelled: without logs skips gh api
    mode = "failed_with_cancelled"
    calls.clear()
    res_fail_nolog = await provider.get_review_checks(tmp_path, "556", include_failure_logs=False)
    assert res_fail_nolog.status == "failed"
    assert res_fail_nolog.failed_logs == ""
    assert not any(c[:2] == ("gh", "api") for c in calls)

    # 6) Failed + fail-fast cancelled: with logs fetches ONLY job 202 (FAILURE), NOT 201 (CANCELLED)
    calls.clear()
    res_fail_logs = await provider.get_review_checks(tmp_path, "556", include_failure_logs=True)
    assert res_fail_logs.status == "failed"
    api_calls = [c for c in calls if c[:2] == ("gh", "api")]
    assert len(api_calls) == 1
    assert "jobs/202/logs" in api_calls[0][2]
    assert "FAILED test_bruin.py::test_loop" in res_fail_logs.failed_logs
    assert res_fail_logs.checks[1].log_excerpt != ""

    # 7) Cancelled-only falls back to gh run view --log-failed when gh api fails
    mode = "cancelled_only"
    res_canc = await provider.get_review_checks(tmp_path, "556", include_failure_logs=True)
    assert res_canc.status == "failed"
    assert "Cancelled fallback log" in res_canc.failed_logs

    # 8) Invalid JSON raises TaskProviderError
    mode = "bad_json"
    with pytest.raises(TaskProviderError, match="Invalid JSON"):
        await provider.get_review_checks(tmp_path, "556")

    # 9) Merge conflict overrides passing StatusContext (e.g. Read the Docs)
    mode = "conflicting_with_rtd"
    res_conflict = await provider.get_review_checks(tmp_path, "556", expected_sha="abc12345")
    assert res_conflict.status == "failed"
    assert res_conflict.merge_conflict is True
    assert res_conflict.base_branch == "main"
    assert "merge conflicts" in res_conflict.summary
    assert res_conflict.checks[0].name == "Merge conflict with main"
    assert res_conflict.checks[0].status == "fail"
    assert res_conflict.checks[0].conclusion == "CONFLICTING"
    assert res_conflict.checks[1].name == "docs/readthedocs.org:tff"
    assert res_conflict.checks[1].status == "pass"

    # 10) mergeStateStatus == DIRTY also triggers conflict even with empty rollup
    mode = "dirty_only"
    res_dirty = await provider.get_review_checks(tmp_path, "556")
    assert res_dirty.status == "failed"
    assert res_dirty.merge_conflict is True
    assert res_dirty.base_branch == "develop"

    # 11) UNKNOWN mergeable waits when expected_sha is set, falls through otherwise
    mode = "unknown_mergeable"
    res_unk_wait = await provider.get_review_checks(tmp_path, "556", expected_sha="abc12345")
    assert res_unk_wait.status == "pending"
    assert "mergeability" in res_unk_wait.summary

    res_unk_nowait = await provider.get_review_checks(tmp_path, "556", expected_sha="")
    assert res_unk_nowait.status == "passed"


async def test_mark_review_ready_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = GitHubTaskProvider()
    mode = "already_ready"

    async def fake_run(self, *args: str, cwd: Path | None = None) -> str:
        if mode == "already_ready":
            raise TaskProviderError("Pull request #556 is not a draft")
        if mode == "already_ready_alt":
            raise TaskProviderError("Pull request is already ready for review")
        raise TaskProviderError("gh auth failed")

    monkeypatch.setattr(GitHubTaskProvider, "_run", fake_run)

    await provider.mark_review_ready(tmp_path, "556")
    mode = "already_ready_alt"
    await provider.mark_review_ready(tmp_path, "556")

    mode = "other_error"
    with pytest.raises(TaskProviderError, match="gh auth failed"):
        await provider.mark_review_ready(tmp_path, "556")


async def test_get_review_state_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = GitHubTaskProvider()
    payload = '{"state": "OPEN"}'

    async def fake_run(self, *args: str, cwd: Path | None = None) -> str:
        assert args == ("gh", "pr", "view", "42", "--json", "state")
        return payload

    monkeypatch.setattr(GitHubTaskProvider, "_run", fake_run)

    assert await provider.get_review_state(tmp_path, "42") == "open"
    payload = '{"state": "MERGED"}'
    assert await provider.get_review_state(tmp_path, "42") == "merged"
    payload = '{"state": "CLOSED"}'
    assert await provider.get_review_state(tmp_path, "42") == "closed"
    payload = '{"state": "DRAFT"}'
    assert await provider.get_review_state(tmp_path, "42") == "unknown"
    payload = "not-json"
    with pytest.raises(TaskProviderError, match="Invalid JSON"):
        await provider.get_review_state(tmp_path, "42")

