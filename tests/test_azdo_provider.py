"""Comprehensive unit tests for AzureDevOpsTaskProvider (`azdo`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from atc.cli import main as cli_main
from atc.providers import (
    AzureDevOpsTaskProvider,
    TaskProvider,
    TaskProviderError,
    TaskProviderRegistry,
)
from atc.providers.azdo import (
    AzdoContext,
    _bound_pr_description,
    _escape_wiql_literal,
    _extract_ci_log_excerpt,
    _extract_work_item_body,
    _normalize_merge_status,
    _normalize_work_item_state,
    _parse_azdo_tags,
    _parse_json,
    _pr_web_url,
    _redact_secrets,
    _safe_http_url,
    _strip_html,
    _strip_refs_heads,
    _validate_branch_name,
    _validate_numeric_id,
    _work_item_web_url,
    parse_azdo_remote_url,
)

REMOTE_HTTPS = "https://dev.azure.com/myorg/My%20Project/_git/my-repo"


class _FakeProc:
    def __init__(self, stdout: bytes = b"", stderr: bytes = b"", returncode: int = 0) -> None:
        self._stdout = stdout
        self._stderr = stderr
        self.returncode = returncode
        self.pid = 4242

    async def communicate(self) -> tuple[bytes, bytes]:
        return self._stdout, self._stderr


def test_protocol_registry_and_cli_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    provider = AzureDevOpsTaskProvider()
    assert isinstance(provider, TaskProvider)
    assert provider.name == "azdo"

    registry = TaskProviderRegistry(load_entry_points=False)
    assert registry.get("azdo").name == "azdo"

    assert cli_main(["list-providers"]) == 0
    out = capsys.readouterr().out
    assert "azdo" in out
    assert "Azure DevOps" in out

    repo_dir = tmp_path / "azdo-repo"
    repo_dir.mkdir()
    db_path = tmp_path / "atc.db"

    async def fake_validate(self: AzureDevOpsTaskProvider, path: str | Path) -> Path:
        return Path(path).resolve()

    monkeypatch.setattr(AzureDevOpsTaskProvider, "validate_workspace", fake_validate)
    rc = cli_main(["add-repo", str(repo_dir), "--provider", "azdo", "--db", str(db_path)])
    assert rc == 0
    add_out = capsys.readouterr().out
    assert "providers=['azdo']" in add_out


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "https://dev.azure.com/myorg/myproj/_git/myrepo",
            AzdoContext("https://dev.azure.com/myorg", "myproj", "myrepo"),
        ),
        (
            "https://user:s3cr3t@dev.azure.com/myorg/My%20Proj/_git/My%20Repo.git/",
            AzdoContext("https://dev.azure.com/myorg", "My Proj", "My Repo"),
        ),
        (
            "https://dev.azure.com/myorg/_git/solo-repo",
            AzdoContext("https://dev.azure.com/myorg", "solo-repo", "solo-repo"),
        ),
        (
            "git@ssh.dev.azure.com:v3/myorg/myproj/myrepo",
            AzdoContext("https://dev.azure.com/myorg", "myproj", "myrepo"),
        ),
        (
            "ssh://git@ssh.dev.azure.com:22/v3/myorg/My%20Proj/My%20Repo.GIT",
            AzdoContext("https://dev.azure.com/myorg", "My Proj", "My Repo"),
        ),
        (
            "https://myorg.visualstudio.com/DefaultCollection/myproj/_git/myrepo",
            AzdoContext("https://myorg.visualstudio.com", "myproj", "myrepo"),
        ),
        (
            "https://myorg.visualstudio.com/myproj/_git/myrepo.git",
            AzdoContext("https://myorg.visualstudio.com", "myproj", "myrepo"),
        ),
        (
            "https://pat@myorg.visualstudio.com/DefaultCollection/_git/myrepo",
            AzdoContext("https://myorg.visualstudio.com", "myrepo", "myrepo"),
        ),
        (
            "myorg@vs-ssh.visualstudio.com:v3/myorg/myproj/myrepo",
            AzdoContext("https://myorg.visualstudio.com", "myproj", "myrepo"),
        ),
        (
            "ssh://myorg@vs-ssh.visualstudio.com:22/v3/myorg/myproj/myrepo.git",
            AzdoContext("https://myorg.visualstudio.com", "myproj", "myrepo"),
        ),
    ],
)
def test_parse_azdo_remote_url_variants(url: str, expected: AzdoContext) -> None:
    assert parse_azdo_remote_url(url) == expected


def test_parse_azdo_remote_url_rejects_invalid_and_redacts_secrets() -> None:
    with pytest.raises(TaskProviderError, match="Not a supported Azure DevOps") as exc_info:
        parse_azdo_remote_url("https://user:supersecret@github.com/org/repo.git")
    assert "supersecret" not in str(exc_info.value)
    assert "<redacted>@" in str(exc_info.value)


def test_pure_helpers() -> None:
    redacted = _redact_secrets(
        "https://alice:pw@dev.azure.com Authorization: Bearer abc.def token=xyz pat:123"
    )
    assert "pw@" not in redacted
    assert "abc.def" not in redacted
    assert "xyz" not in redacted
    assert "123" not in redacted
    assert "<redacted>" in redacted

    assert _validate_numeric_id(" 42 ", kind="work item") == "42"
    for bad_id in ("", "0", "-5", "abc", "12;rm"):
        with pytest.raises(TaskProviderError, match="Invalid Azure DevOps"):
            _validate_numeric_id(bad_id, kind="work item")

    assert _validate_branch_name(" feat/42-cool ") == "feat/42-cool"
    for bad_branch in ("", "-flag", "a..b", "bad branch", "bad\nbranch"):
        with pytest.raises(TaskProviderError, match="Invalid branch name"):
            _validate_branch_name(bad_branch)

    assert _escape_wiql_literal("can't stop") == "can''t stop"
    with pytest.raises(TaskProviderError, match="Invalid control character"):
        _escape_wiql_literal("bad\nfilter")

    assert _parse_json("", "empty") is None
    with pytest.raises(TaskProviderError, match="Invalid JSON from test"):
        _parse_json("{bad", "test")

    assert _parse_azdo_tags("auto-ready; Bug ; ; ui") == ["auto-ready", "Bug", "ui"]
    assert _strip_html("<p>Hello <b>world</b><br/>line2</p><p>para2</p>") == (
        "Hello world\nline2\npara2"
    )
    assert _extract_work_item_body(
        {
            "System.Description": "<p>Desc</p>",
            "Microsoft.VSTS.Common.AcceptanceCriteria": "<ul><li>AC1</li></ul>",
        }
    ) == "Desc\n\n## Acceptance Criteria\nAC1"
    assert _extract_work_item_body({"Microsoft.VSTS.TCM.ReproSteps": "<div>Repro</div>"}) == "Repro"
    assert _extract_work_item_body({"Microsoft.VSTS.Common.AcceptanceCriteria": "Only AC"}) == (
        "Only AC"
    )
    assert _extract_work_item_body({}) == ""

    assert _normalize_work_item_state("Closed") == "CLOSED"
    assert _normalize_work_item_state("Active") == "OPEN"
    assert _strip_refs_heads("refs/heads/feat/x") == "feat/x"
    assert _strip_refs_heads("main") == "main"

    assert _normalize_merge_status("conflicts") == ("CONFLICTING", "DIRTY")
    assert _normalize_merge_status("succeeded") == ("MERGEABLE", "CLEAN")
    assert _normalize_merge_status("queued") == ("UNKNOWN", "UNKNOWN")
    assert _normalize_merge_status("rejectedByPolicy") == ("UNKNOWN", "BLOCKED")

    assert _bound_pr_description("short", limit=100) == "short"
    long_desc = _bound_pr_description("x" * 5000, limit=4000)
    assert len(long_desc) <= 4000
    assert "truncated for Azure DevOps PR description limit" in long_desc

    assert _safe_http_url("https://example.com/a") == "https://example.com/a"
    assert _safe_http_url("javascript:alert(1)") == ""
    assert _safe_http_url("") == ""

    ctx = AzdoContext("https://dev.azure.com/myorg", "My Project", "my-repo")
    assert (
        _work_item_web_url(ctx, 5, {"_links": {"html": {"href": "https://ok/5"}}})
        == "https://ok/5"
    )
    assert _work_item_web_url(ctx, 5) == (
        "https://dev.azure.com/myorg/My%20Project/_workitems/edit/5"
    )
    assert (
        _pr_web_url(ctx, 9, {"_links": {"web": {"href": "https://ok/pr/9"}}}) == "https://ok/pr/9"
    )
    assert _pr_web_url(ctx, 9) == (
        "https://dev.azure.com/myorg/My%20Project/_git/my-repo/pullrequest/9"
    )

    excerpt = _extract_ci_log_excerpt("\ufeff2026-12-26T10:00:00.123Z AssertionError: boom")
    assert "2026-12-26T" not in excerpt
    assert "AssertionError: boom" in excerpt


async def test_run_success_error_redaction_and_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = AzureDevOpsTaskProvider()

    async def fake_exec_ok(*args: str, **kwargs: Any) -> _FakeProc:
        return _FakeProc(stdout=b"  ok  \n", returncode=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_ok)
    assert await provider._run("echo", "ok", cwd=tmp_path) == "ok"

    async def fake_exec_fail(*args: str, **kwargs: Any) -> _FakeProc:
        return _FakeProc(stderr=b"auth failed token=secret123", returncode=1)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_fail)
    with pytest.raises(TaskProviderError, match="exited 1") as exc_info:
        await provider._run("az", "login")
    assert "secret123" not in str(exc_info.value)
    assert "token=<redacted>" in str(exc_info.value)

    terminated = False

    class _CancelProc:
        returncode = None
        pid = 999

        async def communicate(self) -> tuple[bytes, bytes]:
            raise asyncio.CancelledError

    async def fake_exec_cancel(*args: str, **kwargs: Any) -> _CancelProc:
        return _CancelProc()

    async def fake_terminate(proc: Any) -> None:
        nonlocal terminated
        terminated = True

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_cancel)
    monkeypatch.setattr("atc.providers.azdo.terminate_process_group", fake_terminate)
    with pytest.raises(asyncio.CancelledError):
        await provider._run("az", "boards", "query")
    assert terminated is True


async def test_validate_workspace_and_boards_methods(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = AzureDevOpsTaskProvider()
    missing = tmp_path / "missing"
    with pytest.raises(TaskProviderError, match="Directory does not exist"):
        await provider.validate_workspace(missing)

    calls: list[tuple[str, ...]] = []
    mode = "ok"

    async def fake_run(self: AzureDevOpsTaskProvider, *args: str, cwd: Path | None = None) -> str:
        calls.append(args)
        if args[-2:] == ("rev-parse", "--show-toplevel"):
            return str(tmp_path)
        if args[-2:] == ("get-url", "origin"):
            return "https://github.com/o/r.git" if mode == "non_azdo" else REMOTE_HTTPS
        if args[:4] == ("az", "repos", "pr", "list"):
            if mode == "bad_pr_list":
                return json.dumps({"unexpected": True})
            return json.dumps([{"pullRequestId": 1}, {"pullRequestId": 2}])
        if args[:3] == ("az", "boards", "query"):
            if mode == "bad_query":
                return json.dumps({"value": []})
            return json.dumps(
                [
                    "skip-non-dict",
                    {
                        "id": 10,
                        "fields": {
                            "System.Title": "Exact match",
                            "System.State": "New",
                            "System.Tags": "auto-ready; backend",
                        },
                    },
                    {
                        "id": 11,
                        "fields": {
                            "System.Title": "Substring false positive",
                            "System.State": "New",
                            "System.Tags": "auto-ready-2",
                        },
                    },
                    {
                        "fields": {
                            "System.Title": "Missing id",
                            "System.State": "New",
                            "System.Tags": "auto-ready",
                        }
                    },
                    {
                        "id": 12,
                        "fields": {
                            "System.Title": "Second exact match",
                            "System.State": "Active",
                            "System.Tags": "AUTO-READY",
                        },
                    },
                ]
            )
        if args[:4] == ("az", "boards", "work-item", "show"):
            if mode == "bad_item":
                return json.dumps(["not-a-dict"])
            return json.dumps(
                {
                    "id": 10,
                    "fields": {
                        "System.Title": "Build AzDO plugin",
                        "System.State": "Active",
                        "System.Description": "<p>Implement plugin</p>",
                        "Microsoft.VSTS.Common.AcceptanceCriteria": "<p>Tests pass</p>",
                        "System.Tags": "auto-ready; Backend",
                    },
                    "_links": {"html": {"href": "https://dev.azure.com/myorg/item/10"}},
                }
            )
        if args[:4] == ("az", "boards", "work-item", "update"):
            return "{}"
        if args[:4] == ("az", "boards", "work-item", "create"):
            if mode == "followup_no_id":
                return "{}"
            return json.dumps(
                {
                    "id": 77,
                    "_links": {"html": {"href": "https://dev.azure.com/myorg/item/77"}},
                }
            )
        return ""

    monkeypatch.setattr(AzureDevOpsTaskProvider, "_run", fake_run)

    ws = await provider.validate_workspace(tmp_path)
    assert ws == tmp_path.resolve()
    await provider.init_tags(ws, {"auto-ready": ("0E8A16", "Ready")})

    mode = "non_azdo"
    with pytest.raises(TaskProviderError, match="Not a supported Azure DevOps"):
        await provider.validate_workspace(tmp_path)
    mode = "ok"

    assert await provider.count_open_reviews(ws) == 2
    mode = "bad_pr_list"
    with pytest.raises(TaskProviderError, match="Expected JSON list from az repos pr list"):
        await provider.count_open_reviews(ws)
    mode = "ok"

    assert await provider.list_queued_items(ws, "   ") == []
    items = await provider.list_queued_items(ws, "auto-ready", limit=1)
    assert [i.id for i in items] == ["10"]
    assert items[0].labels == ["auto-ready", "backend"]

    items_all = await provider.list_queued_items(ws, "auto-ready", limit=10)
    assert [i.id for i in items_all] == ["10", "12"]

    mode = "bad_query"
    with pytest.raises(TaskProviderError, match="Expected JSON list from az boards query"):
        await provider.list_queued_items(ws, "auto-ready")
    mode = "ok"

    wi = await provider.get_item(ws, "10")
    assert wi.url == "https://dev.azure.com/myorg/item/10"
    assert "Implement plugin" in wi.body
    assert "## Acceptance Criteria\nTests pass" in wi.body
    assert wi.labels == ["auto-ready", "Backend"]

    mode = "bad_item"
    with pytest.raises(TaskProviderError, match="Expected JSON object from az boards work-item"):
        await provider.get_item(ws, "10")
    mode = "ok"

    # transition_item: no-op, swap tag, and duplicate add ignored
    prev_len = len(calls)
    await provider.transition_item(ws, "10", None, "   ")
    assert len(calls) == prev_len

    await provider.transition_item(ws, "10", "AUTO-READY", "auto-in-progress")
    update_cmd = calls[-1]
    assert "System.Tags=Backend; auto-in-progress" in update_cmd

    await provider.transition_item(ws, "10", None, "backend")
    assert "System.Tags=auto-ready; Backend" in calls[-1]

    # create_followup_item strips excluded labels (case-insensitive)
    fu_url = await provider.create_followup_item(
        ws,
        title="chore: follow-up",
        body="Details",
        labels=["AUTO-READY", "tech-debt"],
        excluded_labels={"auto-ready"},
    )
    assert fu_url == "https://dev.azure.com/myorg/item/77"
    fu_cmd = calls[-1]
    assert "System.Tags=tech-debt" in fu_cmd
    assert "AUTO-READY" not in fu_cmd

    # No tags left -> omits --fields; missing ID returns ""
    mode = "followup_no_id"
    assert (
        await provider.create_followup_item(
            ws,
            title="chore: empty",
            body="b",
            labels=["auto-ready"],
            excluded_labels={"auto-ready"},
        )
        == ""
    )
    assert "--fields" not in calls[-1]


async def test_pr_lifecycle_and_review_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = AzureDevOpsTaskProvider()
    calls: list[tuple[str, ...]] = []
    mode = "create_ok"
    diff_attempts = 0

    async def fake_run(self: AzureDevOpsTaskProvider, *args: str, cwd: Path | None = None) -> str:
        nonlocal diff_attempts
        calls.append(args)
        if args[-2:] == ("get-url", "origin"):
            return REMOTE_HTTPS
        if args[:4] == ("az", "repos", "pr", "list"):
            if mode == "existing":
                return json.dumps(
                    [
                        "skip",
                        {"pullRequestId": 0},
                        {
                            "pullRequestId": 21,
                            "_links": {"web": {"href": "https://dev.azure.com/myorg/pr/21"}},
                        },
                    ]
                )
            return "[]"
        if args[:4] == ("az", "repos", "pr", "create"):
            if mode == "create_bad_type":
                return "[]"
            if mode == "create_no_id":
                return json.dumps({"pullRequestId": 0})
            return json.dumps(
                {
                    "pullRequestId": 25,
                    "_links": {"web": {"href": "https://dev.azure.com/myorg/pr/25"}},
                }
            )
        if args[:4] == ("az", "repos", "pr", "update"):
            if mode == "not_draft":
                raise TaskProviderError("Pull request is not a draft")
            if mode == "already_published":
                raise TaskProviderError("Pull request is already published")
            if mode == "update_fail":
                raise TaskProviderError("permission denied")
            return "{}"
        if args[:4] == ("az", "repos", "pr", "show"):
            if mode == "show_bad_type":
                return "[]"
            src_ref = "" if mode == "no_head" else "refs/heads/feat/25-azdo"
            return json.dumps(
                {
                    "pullRequestId": 25,
                    "title": "feat: azdo",
                    "description": "Closes #10",
                    "sourceRefName": src_ref,
                    "targetRefName": "refs/heads/main",
                    "mergeStatus": "conflicts" if mode == "conflict" else "succeeded",
                }
            )
        if args[:4] == ("git", "-C", str(tmp_path), "diff"):
            if mode == "diff_retry":
                diff_attempts += 1
                if diff_attempts == 1:
                    raise TaskProviderError("unknown revision")
            if mode in ("diff_fail", "no_head"):
                raise TaskProviderError("unknown revision")
            if "--name-only" in args:
                return "src/atc/providers/azdo.py\n"
            return "diff --git a/x b/x\n" + ("+line\n" * 15)
        if args[:4] == ("git", "-C", str(tmp_path), "fetch"):
            return ""
        return ""

    monkeypatch.setattr(AzureDevOpsTaskProvider, "_run", fake_run)

    # Create draft PR
    pr_id, pr_url = await provider.create_draft_review(
        tmp_path,
        branch="feat/25-azdo",
        base_branch="main",
        title="feat: azdo",
        body="x" * 5000,
    )
    assert (pr_id, pr_url) == (25, "https://dev.azure.com/myorg/pr/25")
    create_cmd = calls[-1]
    desc_val = create_cmd[create_cmd.index("--description") + 1]
    assert len(desc_val) <= 4000

    # Reuse existing active PR
    mode = "existing"
    assert await provider.create_draft_review(
        tmp_path, branch="feat/25-azdo", base_branch="main", title="t", body="b"
    ) == (21, "https://dev.azure.com/myorg/pr/21")

    # Errors on invalid create payload
    mode = "create_bad_type"
    with pytest.raises(TaskProviderError, match="Expected JSON object from az repos pr create"):
        await provider.create_draft_review(
            tmp_path, branch="feat/x", base_branch="main", title="t", body="b"
        )
    mode = "create_no_id"
    with pytest.raises(TaskProviderError, match="Could not determine PR ID"):
        await provider.create_draft_review(
            tmp_path, branch="feat/x", base_branch="main", title="t", body="b"
        )
    mode = "create_ok"

    # update_review: no-op, title, body, both
    prev = len(calls)
    await provider.update_review(tmp_path, "25")
    assert len(calls) == prev
    await provider.update_review(tmp_path, "25", title="new title")
    assert "--title" in calls[-1] and "--description" not in calls[-1]
    await provider.update_review(tmp_path, "25", body="new body")
    assert "--description" in calls[-1] and "--title" not in calls[-1]
    await provider.update_review(tmp_path, "25", title="t", body="b")
    assert "--title" in calls[-1] and "--description" in calls[-1]

    # mark_review_ready idempotency & error propagation
    await provider.mark_review_ready(tmp_path, "25")
    assert "--draft" in calls[-1] and "false" in calls[-1]
    mode = "not_draft"
    await provider.mark_review_ready(tmp_path, "25")
    mode = "already_published"
    await provider.mark_review_ready(tmp_path, "25")
    mode = "update_fail"
    with pytest.raises(TaskProviderError, match="permission denied"):
        await provider.mark_review_ready(tmp_path, "25")

    # get_review_context: normal + truncation
    mode = "create_ok"
    ctx = await provider.get_review_context(tmp_path, "25", max_diff_chars=25)
    assert ctx["number"] == 25
    assert ctx["head_branch"] == "feat/25-azdo"
    assert ctx["base_branch"] == "main"
    assert ctx["files"] == ["src/atc/providers/azdo.py"]
    assert ctx["mergeable"] == "MERGEABLE"
    assert ctx["merge_state_status"] == "CLEAN"
    assert "diff truncated at 25 chars" in ctx["diff"]

    # Conflict mergeStatus
    mode = "conflict"
    ctx_conflict = await provider.get_review_context(tmp_path, "25")
    assert ctx_conflict["mergeable"] == "CONFLICTING"
    assert ctx_conflict["merge_state_status"] == "DIRTY"

    # Fetch-and-retry path
    mode = "diff_retry"
    diff_attempts = 0
    ctx_retry = await provider.get_review_context(tmp_path, "25")
    assert ctx_retry["files"] == ["src/atc/providers/azdo.py"]
    assert any("fetch" in c for c in calls)

    # Persistent git diff failure -> empty fallback
    mode = "diff_fail"
    ctx_empty = await provider.get_review_context(tmp_path, "25")
    assert ctx_empty["files"] == [] and ctx_empty["diff"] == ""

    # Empty head_branch skips fetch and returns empty fallback on failure
    mode = "no_head"
    ctx_no_head = await provider.get_review_context(tmp_path, "25")
    assert ctx_no_head["files"] == [] and ctx_no_head["diff"] == ""

    # Non-object PR show payload raises TaskProviderError
    mode = "show_bad_type"
    with pytest.raises(TaskProviderError, match="Expected JSON object from az repos pr show"):
        await provider.get_review_context(tmp_path, "25")


async def test_get_review_checks_and_failure_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = AzureDevOpsTaskProvider()
    mode = "none"

    async def fake_run(self: AzureDevOpsTaskProvider, *args: str, cwd: Path | None = None) -> str:
        if args[-2:] == ("get-url", "origin"):
            return REMOTE_HTTPS
        if args[:4] == ("az", "repos", "pr", "show"):
            if mode == "bad_pr":
                return "[]"
            if mode == "sha_mismatch":
                return json.dumps(
                    {
                        "targetRefName": "refs/heads/main",
                        "mergeStatus": "succeeded",
                        "lastMergeSourceCommit": {"commitId": "oldcommit000"},
                    }
                )
            if mode == "conflict":
                return json.dumps(
                    {
                        "targetRefName": "refs/heads/main",
                        "mergeStatus": "conflicts",
                        "lastMergeSourceCommit": {"commitId": "abc12345"},
                    }
                )
            if mode == "queued_merge":
                return json.dumps(
                    {
                        "targetRefName": "refs/heads/main",
                        "mergeStatus": "queued",
                        "lastMergeSourceCommit": {"commitId": "abc12345"},
                    }
                )
            return json.dumps(
                {
                    "targetRefName": "refs/heads/main",
                    "mergeStatus": "succeeded",
                    "lastMergeSourceCommit": {"commitId": "abc12345"},
                }
            )
        if args[:5] == ("az", "repos", "pr", "policy", "list"):
            if mode == "bad_policies":
                return "{}"
            if mode in ("none", "queued_merge"):
                return "[]"
            if mode == "passed":
                return json.dumps(
                    [
                        "skip",
                        {
                            "status": "approved",
                            "configuration": {
                                "isEnabled": False,
                                "isBlocking": True,
                                "type": {"id": "1", "displayName": "Disabled"},
                            },
                        },
                        {
                            "status": "approved",
                            "configuration": {
                                "isEnabled": True,
                                "isDeleted": False,
                                "isBlocking": False,
                                "type": {"id": "2", "displayName": "Optional"},
                            },
                        },
                        {
                            "status": "notApplicable",
                            "configuration": {
                                "isEnabled": True,
                                "isBlocking": True,
                                "type": {"id": "3", "displayName": "N/A"},
                            },
                        },
                        {
                            "status": "rejected",
                            "configuration": {
                                "isEnabled": True,
                                "isBlocking": True,
                                "type": {
                                    "id": "fa4e907d-c16b-4a4c-9dfa-4906e5d171dd",
                                    "displayName": "Minimum number of reviewers",
                                },
                            },
                        },
                        {
                            "status": "approved",
                            "context": {"buildId": 300},
                            "configuration": {
                                "isEnabled": True,
                                "isBlocking": True,
                                "settings": {"displayName": "CI Build"},
                                "type": {"id": "build-id", "displayName": "Build"},
                            },
                        },
                    ]
                )
            if mode == "pending_and_failed":
                return json.dumps(
                    [
                        {
                            "status": "running",
                            "configuration": {
                                "isEnabled": True,
                                "isBlocking": True,
                                "type": {"id": "b1", "displayName": "Build"},
                            },
                        },
                        {
                            "status": "rejected",
                            "configuration": {
                                "isEnabled": True,
                                "isBlocking": True,
                                "type": {"id": "b2", "displayName": "Status"},
                            },
                        },
                    ]
                )
            if mode in ("failed_logs", "failed_issues", "failed_tl_error", "failed_tl_raise"):
                return json.dumps(
                    [
                        {
                            "status": "rejected",
                            "context": {"buildId": 501},
                            "configuration": {
                                "isEnabled": True,
                                "isBlocking": True,
                                "settings": {"displayName": "Pytest Build"},
                                "type": {"id": "b1", "displayName": "Build"},
                            },
                        },
                        {
                            "status": "broken",
                            "configuration": {
                                "isEnabled": True,
                                "isBlocking": True,
                                "settings": {"displayName": "No Build Id"},
                                "type": {"id": "b2", "displayName": "Status"},
                            },
                        },
                    ]
                )
            return "[]"
        if "pullRequestStatuses" in args:
            if mode == "passed":
                return json.dumps(
                    {
                        "value": [
                            "skip",
                            {
                                "id": 1,
                                "state": "failed",
                                "context": {"genre": "ci", "name": "lint"},
                            },
                            {
                                "id": 2,
                                "state": "succeeded",
                                "context": {"genre": "ci", "name": "lint"},
                                "targetUrl": "https://ci.example/lint",
                            },
                            {
                                "id": 3,
                                "state": "notApplicable",
                                "context": {"genre": "", "name": "docs"},
                            },
                            {
                                "id": 4,
                                "state": "pending",
                                "context": {"genre": "ext", "name": "wait"},
                            },
                        ]
                    }
                )
            if mode == "conflict":
                return json.dumps(
                    [
                        {
                            "id": 1,
                            "state": "failed",
                            "context": {"genre": "ci", "name": "unit"},
                        }
                    ]
                )
            if mode == "failed_logs":
                raise TaskProviderError("statuses unavailable")
            return json.dumps({"value": []})
        if "timeline" in args:
            if mode == "failed_tl_raise":
                raise TaskProviderError("timeline unavailable")
            if mode == "failed_tl_error":
                return json.dumps(["bad-timeline"])
            if mode == "failed_issues":
                return json.dumps(
                    {
                        "records": [
                            "skip",
                            {
                                "result": "failed",
                                "issues": [{"message": "Build failed: exit code 2"}],
                            },
                        ]
                    }
                )
            return json.dumps(
                {
                    "records": [
                        {
                            "result": "failed",
                            "log": {"id": 9},
                        }
                    ]
                }
            )
        if "logs" in args:
            if mode == "failed_logs":
                return json.dumps(
                    {"value": ["2026-12-26T10:00:00Z FAILED test_x.py::test_y"]}
                )
            return "plain failure"
        return ""

    monkeypatch.setattr(AzureDevOpsTaskProvider, "_run", fake_run)

    # Error on invalid PR payload
    mode = "bad_pr"
    with pytest.raises(TaskProviderError, match="Expected JSON object from az repos pr show"):
        await provider.get_review_checks(tmp_path, "25")

    # SHA mismatch
    mode = "sha_mismatch"
    res_sha = await provider.get_review_checks(tmp_path, "25", expected_sha="abc12345")
    assert res_sha.status == "pending" and "sync" in res_sha.summary

    # Invalid policy list payload
    mode = "bad_policies"
    with pytest.raises(TaskProviderError, match="Expected JSON list from az repos pr policy list"):
        await provider.get_review_checks(tmp_path, "25")

    # No checks
    mode = "none"
    res_none = await provider.get_review_checks(tmp_path, "25", expected_sha="abc12345")
    assert res_none.status == "none"

    # Queued mergeStatus waits when expected_sha provided
    mode = "queued_merge"
    res_qm = await provider.get_review_checks(tmp_path, "25", expected_sha="abc12345")
    assert res_qm.status == "pending" and "mergeability" in res_qm.summary

    # Merge conflict prepends conflict item even with other statuses
    mode = "conflict"
    res_conflict = await provider.get_review_checks(tmp_path, "25", expected_sha="abc12345")
    assert res_conflict.status == "failed" and res_conflict.merge_conflict is True
    assert res_conflict.checks[0].name == "Merge conflict with main"

    # Policy filtering + status dedup (older failed ci/lint replaced by newer succeeded ci/lint)
    mode = "passed"
    res_mixed = await provider.get_review_checks(tmp_path, "25", expected_sha="abc12345")
    assert res_mixed.status == "pending"
    names = [c.name for c in res_mixed.checks]
    assert names == ["CI Build", "ci/lint", "docs", "ext/wait"]
    assert res_mixed.checks[1].status == "pass"

    # Pending + failed summary formatting
    mode = "pending_and_failed"
    res_pf = await provider.get_review_checks(tmp_path, "25")
    assert res_pf.status == "pending" and "1 failed" in res_pf.summary

    # Failed checks with JSON list build log + graceful status error tolerance
    mode = "failed_logs"
    res_fl = await provider.get_review_checks(tmp_path, "25", include_failure_logs=True)
    assert res_fl.status == "failed"
    assert "FAILED test_x.py::test_y" in res_fl.failed_logs
    assert res_fl.checks[0].log_excerpt != ""

    # Failed checks falling back to timeline issue messages
    mode = "failed_issues"
    res_fi = await provider.get_review_checks(tmp_path, "25", include_failure_logs=True)
    assert "Build failed: exit code 2" in res_fi.failed_logs

    # Non-dict timeline gracefully returns empty log excerpt
    mode = "failed_tl_error"
    res_te = await provider.get_review_checks(tmp_path, "25", include_failure_logs=True)
    assert res_te.status == "failed" and res_te.failed_logs == ""

    # Timeline command error gracefully returns empty log excerpt
    mode = "failed_tl_raise"
    res_tr = await provider.get_review_checks(tmp_path, "25", include_failure_logs=True)
    assert res_tr.status == "failed" and res_tr.failed_logs == ""

    # All passing checks branch
    async def fake_all_pass(
        self: AzureDevOpsTaskProvider, *args: str, cwd: Path | None = None
    ) -> str:
        if args[-2:] == ("get-url", "origin"):
            return REMOTE_HTTPS
        if args[:4] == ("az", "repos", "pr", "show"):
            return json.dumps(
                {
                    "targetRefName": "refs/heads/main",
                    "mergeStatus": "succeeded",
                    "lastMergeSourceCommit": {"commitId": "abc12345"},
                }
            )
        if args[:5] == ("az", "repos", "pr", "policy", "list"):
            return json.dumps(
                [
                    {
                        "status": "approved",
                        "configuration": {
                            "isEnabled": True,
                            "isBlocking": True,
                            "settings": {"displayName": "Build"},
                            "type": {"id": "b1", "displayName": "Build"},
                        },
                    }
                ]
            )
        return json.dumps([])

    monkeypatch.setattr(AzureDevOpsTaskProvider, "_run", fake_all_pass)
    res_ok = await provider.get_review_checks(tmp_path, "25", expected_sha="abc12345")
    assert res_ok.status == "passed"
    assert res_ok.summary == "1/1 checks passed"


async def test_post_comment_pr_and_work_item_cleans_tempfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = AzureDevOpsTaskProvider()
    calls: list[tuple[str, ...]] = []
    captured_payload: dict[str, Any] = {}
    captured_tmp_path: Path | None = None
    should_fail = False

    async def fake_run(self: AzureDevOpsTaskProvider, *args: str, cwd: Path | None = None) -> str:
        nonlocal captured_tmp_path
        calls.append(args)
        if args[-2:] == ("get-url", "origin"):
            return REMOTE_HTTPS
        if "--in-file" in args:
            captured_tmp_path = Path(args[args.index("--in-file") + 1])
            captured_payload.update(json.loads(captured_tmp_path.read_text(encoding="utf-8")))
            if should_fail:
                raise TaskProviderError("invoke failed")
        return "{}"

    monkeypatch.setattr(AzureDevOpsTaskProvider, "_run", fake_run)

    await provider.post_comment(tmp_path, "issue", "10", "Work item note")
    assert calls[-1][:4] == ("az", "boards", "work-item", "update")
    assert "--discussion" in calls[-1]

    await provider.post_comment(tmp_path, "pr", "25", "PR thread note")
    assert captured_payload == {
        "comments": [{"parentCommentId": 0, "content": "PR thread note", "commentType": 1}],
        "status": 1,
    }
    assert captured_tmp_path is not None and not captured_tmp_path.exists()

    should_fail = True
    with pytest.raises(TaskProviderError, match="invoke failed"):
        await provider.post_comment(tmp_path, "pr", "25", "Fails cleanly")
    assert captured_tmp_path is not None and not captured_tmp_path.exists()


async def test_azdo_get_review_state_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = AzureDevOpsTaskProvider()
    response = '{"status": "active"}'

    async def fake_run(self: AzureDevOpsTaskProvider, *args: str, cwd: Path | None = None) -> str:
        if args[-2:] == ("get-url", "origin"):
            return REMOTE_HTTPS
        return response

    monkeypatch.setattr(AzureDevOpsTaskProvider, "_run", fake_run)

    assert await provider.get_review_state(tmp_path, "25") == "open"
    response = '{"status": "completed"}'
    assert await provider.get_review_state(tmp_path, "25") == "merged"
    response = '{"status": "abandoned"}'
    assert await provider.get_review_state(tmp_path, "25") == "closed"
    response = '{"status": "other"}'
    assert await provider.get_review_state(tmp_path, "25") == "unknown"
    response = "[]"
    with pytest.raises(TaskProviderError, match="Expected JSON object"):
        await provider.get_review_state(tmp_path, "25")

