"""Comprehensive unit and integration tests for JiraTaskProvider."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import subprocess
import tomllib
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from atc.agents import AgentRegistry
from atc.cli import main as cli_main
from atc.coordinator import Coordinator
from atc.db import Database
from atc.escalation import analyze_escalation
from atc.prompts import build_followup_prompt
from atc.providers import (
    CICheckResult,
    JiraTaskProvider,
    LocalTaskProvider,
    TaskProviderError,
    TaskProviderRegistry,
    WorkItem,
    normalize_issue_ref,
)
from atc.providers.jira import (
    JiraConfig,
    _adf_to_text,
    _build_queue_jql,
    _detect_remote_kind,
    _format_jira_http_error,
    _is_jql_filter,
    _normalize_jira_key,
    _normalize_jira_state,
    _parse_status_transitions,
    _sanitize_error_text,
    _text_to_adf,
    _validate_base_url,
    load_jira_config,
)
from atc.web import create_app
from atc.workflow import CheckResult, format_pr_body, update_pr_body_verification

_JIRA_ENV_KEYS = (
    "ATC_JIRA_CONFIG",
    "JIRA_BASE_URL",
    "ATC_JIRA_BASE_URL",
    "JIRA_EMAIL",
    "JIRA_USER_EMAIL",
    "ATC_JIRA_EMAIL",
    "JIRA_API_TOKEN",
    "ATC_JIRA_API_TOKEN",
    "JIRA_PROJECT",
    "ATC_JIRA_PROJECT",
    "JIRA_JQL",
    "ATC_JIRA_JQL",
    "JIRA_ISSUE_TYPE",
    "ATC_JIRA_ISSUE_TYPE",
    "JIRA_API_VERSION",
    "ATC_JIRA_API_VERSION",
    "JIRA_AUTH_MODE",
    "ATC_JIRA_AUTH_MODE",
    "JIRA_REVIEW_PROVIDER",
    "ATC_JIRA_REVIEW_PROVIDER",
    "JIRA_STATUS_TRANSITIONS",
    "ATC_JIRA_STATUS_TRANSITIONS",
    "XDG_CONFIG_HOME",
)


@pytest.fixture(autouse=True)
def _clean_jira_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in _JIRA_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_config"))


def _init_git_repo(repo_dir: Path, remote_url: str | None = None) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main", str(repo_dir)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.name", "Test User"],
        check=True,
        capture_output=True,
    )
    (repo_dir / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "commit", "-m", "init"],
        check=True,
        capture_output=True,
    )
    if remote_url:
        subprocess.run(
            ["git", "-C", str(repo_dir), "remote", "add", "origin", remote_url],
            check=True,
            capture_output=True,
        )


def _write_json(path: Path, data: Any, *, mode: int | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    if mode is not None and os.name != "nt":
        path.chmod(mode)
    return path


class _FakeReviewBackend:
    def __init__(self, name: str = "github") -> None:
        self.name = name
        self.display_name = f"Fake {name}"
        self.open_reviews = 2
        self.marked_ready: list[str] = []
        self.comments: list[tuple[str, str, str]] = []
        self.updated: list[tuple[str, str | None, str | None]] = []
        self.draft_calls: list[dict[str, str]] = []
        self.ci_result = CICheckResult(status="passed", summary="All green")

    async def validate_workspace(self, path: str | Path) -> Path:
        return Path(path).resolve()

    async def count_open_reviews(self, workspace: Path) -> int:
        return self.open_reviews

    async def list_queued_items(
        self, workspace: Path, queue_filter: str, limit: int = 20
    ) -> list[WorkItem]:
        return []

    async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
        return WorkItem(id=item_id, title="t", url="")

    async def transition_item(
        self, workspace: Path, item_id: str, remove_tag: str | None, add_tag: str | None
    ) -> None:
        return None

    async def mark_review_ready(self, workspace: Path, review_id: str) -> None:
        self.marked_ready.append(review_id)

    async def post_comment(
        self, workspace: Path, target_kind: str, target_id: str, body: str
    ) -> None:
        self.comments.append((target_kind, target_id, body))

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
        self.draft_calls.append(
            {"branch": branch, "base_branch": base_branch, "title": title, "body": body}
        )
        return 77, f"https://{self.name}.example/pr/77"

    async def get_review_context(
        self, workspace: Path, review_id: str, *, max_diff_chars: int = 50_000
    ) -> dict[str, Any]:
        return {
            "number": int(review_id),
            "title": "PR title",
            "body": "PR body",
            "head_branch": "feat/PROJ-42-test",
            "base_branch": "main",
            "url": f"https://{self.name}.example/pr/{review_id}",
            "files": ["app.py"],
            "diff": "+line\n"[:max_diff_chars],
        }

    async def update_review(
        self,
        workspace: Path,
        review_id: str,
        *,
        title: str | None = None,
        body: str | None = None,
    ) -> None:
        self.updated.append((review_id, title, body))

    async def get_review_checks(
        self,
        workspace: Path,
        review_id: str,
        *,
        expected_sha: str = "",
        include_failure_logs: bool = False,
    ) -> CICheckResult:
        return self.ci_result


class _MinimalReviewBackend:
    """Backend without optional extended hooks."""

    name = "minimal"
    display_name = "Minimal"

    async def count_open_reviews(self, workspace: Path) -> int:
        return 0

    async def mark_review_ready(self, workspace: Path, review_id: str) -> None:
        return None

    async def post_comment(
        self, workspace: Path, target_kind: str, target_id: str, body: str
    ) -> None:
        return None


# --- Entry point, Registry & normalize_issue_ref ---


def test_entry_point_and_registry() -> None:
    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    ep = data["project"]["entry-points"]["atc.task_providers"]
    assert ep["jira"] == "atc.providers.jira:JiraTaskProvider"

    reg = TaskProviderRegistry(load_entry_points=False)
    provider = reg.get("jira")
    assert provider.name == "jira"
    assert isinstance(provider, JiraTaskProvider)


def test_normalize_issue_ref() -> None:
    assert normalize_issue_ref(42) == 42
    assert normalize_issue_ref("42") == 42
    assert normalize_issue_ref("#42") == 42
    assert normalize_issue_ref("  PROJ-123  ") == "PROJ-123"
    assert normalize_issue_ref("#PROJ-123") == "#PROJ-123"
    with pytest.raises(ValueError, match="Invalid issue identifier"):
        normalize_issue_ref(True)


# --- Configuration & Security ---


def test_config_precedence_and_secret_repr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "repo"
    _write_json(
        ws / ".atc" / "jira.json",
        {
            "base_url": "https://ws.atlassian.net/",
            "project": "WS",
            "jql": "issuetype = Story",
            "issue_type": "Story",
            "api_version": "3",
            "review_provider": "github",
            "status_transitions": {"auto-in-progress": "In Progress"},
        },
    )
    user_cfg = _write_json(
        tmp_path / "user-jira.json",
        {
            "base_url": "https://user.atlassian.net",
            "email": "user@example.com",
            "api_token": "super-secret-token",
            "project": "USER",
            "status_transitions": {"auto-ready": "To Do"},
        },
        mode=0o600,
    )
    monkeypatch.setenv("ATC_JIRA_CONFIG", str(user_cfg))

    cfg = load_jira_config(ws, require_auth=True)
    assert cfg.base_url == "https://ws.atlassian.net"
    assert cfg.project == "WS"
    assert cfg.email == "user@example.com"
    assert cfg.api_token == "super-secret-token"
    assert cfg.auth_mode == "basic"
    assert cfg.status_transitions == {"auto-in-progress": "In Progress"}
    assert "super-secret-token" not in repr(cfg)

    # Environment overrides workspace and user config
    monkeypatch.setenv("JIRA_BASE_URL", "https://env.atlassian.net")
    monkeypatch.setenv("ATC_JIRA_PROJECT", "ENV")
    monkeypatch.setenv("JIRA_AUTH_MODE", "bearer")
    monkeypatch.setenv("JIRA_STATUS_TRANSITIONS", '{"auto-pr-open": "In Review"}')
    cfg2 = load_jira_config(ws, require_auth=True)
    assert cfg2.base_url == "https://env.atlassian.net"
    assert cfg2.project == "ENV"
    assert cfg2.auth_mode == "bearer"
    assert cfg2.status_transitions == {"auto-pr-open": "In Review"}

    # Token redaction includes raw token and base64 basic auth header
    basic = base64.b64encode(b"user@example.com:super-secret-token").decode("ascii")
    sanitized = _sanitize_error_text(f"err token=super-secret-token auth={basic}", cfg)
    assert "super-secret-token" not in sanitized
    assert basic not in sanitized
    assert "[REDACTED]" in sanitized
    long_sanitized = _sanitize_error_text("x" * 1500, JiraConfig())
    assert long_sanitized.endswith("...(truncated)")


@pytest.mark.parametrize(
    "secret_key",
    ["api_token", "token", "password", "secret", "authorization", "auth", "credentials"],
)
def test_workspace_config_rejects_secret_keys(tmp_path: Path, secret_key: str) -> None:
    ws = tmp_path / "repo"
    _write_json(ws / ".atc" / "jira.json", {"project": "ABC", secret_key: "nope"})
    with pytest.raises(TaskProviderError, match="Forbidden credential key"):
        load_jira_config(ws, require_auth=False)


def test_workspace_config_rejects_symlink_escape_and_bad_json(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    outside = _write_json(tmp_path / "outside.json", {"project": "OUT"})
    cfg_dir = ws / ".atc"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "jira.json").symlink_to(outside)
    with pytest.raises(TaskProviderError, match="escapes repository root"):
        load_jira_config(ws, require_auth=False)

    (cfg_dir / "jira.json").unlink()
    (cfg_dir / "jira.json").mkdir()
    with pytest.raises(TaskProviderError, match="not a file"):
        load_jira_config(ws, require_auth=False)

    (cfg_dir / "jira.json").rmdir()
    (cfg_dir / "jira.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(TaskProviderError, match="Invalid JSON"):
        load_jira_config(ws, require_auth=False)

    (cfg_dir / "jira.json").write_text('["not", "dict"]', encoding="utf-8")
    with pytest.raises(TaskProviderError, match="Expected a JSON object"):
        load_jira_config(ws, require_auth=False)


def test_user_config_validation_and_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()

    # Explicit missing config file raises error
    monkeypatch.setenv("ATC_JIRA_CONFIG", str(tmp_path / "missing.json"))
    with pytest.raises(TaskProviderError, match="not found"):
        load_jira_config(ws, require_auth=False)

    # Directory path rejected
    dir_cfg = tmp_path / "dir_cfg"
    dir_cfg.mkdir()
    monkeypatch.setenv("ATC_JIRA_CONFIG", str(dir_cfg))
    with pytest.raises(TaskProviderError, match="not a file"):
        load_jira_config(ws, require_auth=False)

    # Overly permissive credentials file rejected on POSIX
    if os.name != "nt":
        insecure = _write_json(
            tmp_path / "insecure.json", {"api_token": "tok"}, mode=0o644
        )
        monkeypatch.setenv("ATC_JIRA_CONFIG", str(insecure))
        with pytest.raises(TaskProviderError, match="chmod 600"):
            load_jira_config(ws, require_auth=False)

    # Clean config without explicit env still loads defaults
    monkeypatch.delenv("ATC_JIRA_CONFIG")
    cfg = load_jira_config(ws, require_auth=False)
    assert cfg.api_version == "3"
    assert cfg.review_provider == "auto"


def test_config_validation_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()

    for bad_url in ("ftp://jira.example.com", "https://", "https://user:pass@jira.example.com"):
        with pytest.raises(TaskProviderError):
            _validate_base_url(bad_url)

    assert _parse_status_transitions(None) == {}
    with pytest.raises(TaskProviderError, match="Invalid JSON"):
        _parse_status_transitions("{bad")
    with pytest.raises(TaskProviderError, match="must be a JSON object"):
        _parse_status_transitions(["a"])
    with pytest.raises(TaskProviderError, match="non-empty strings"):
        _parse_status_transitions({"": "In Progress"})

    monkeypatch.setenv("JIRA_API_VERSION", "4")
    with pytest.raises(TaskProviderError, match="Unsupported Jira api_version"):
        load_jira_config(ws, require_auth=False)
    monkeypatch.setenv("JIRA_API_VERSION", "3")

    monkeypatch.setenv("JIRA_AUTH_MODE", "oauth")
    with pytest.raises(TaskProviderError, match="Unsupported Jira auth_mode"):
        load_jira_config(ws, require_auth=False)
    monkeypatch.delenv("JIRA_AUTH_MODE")

    with pytest.raises(TaskProviderError, match="JIRA_BASE_URL"):
        load_jira_config(ws, require_auth=True)

    monkeypatch.setenv("JIRA_BASE_URL", "https://jira.example.com")
    with pytest.raises(TaskProviderError, match="JIRA_API_TOKEN"):
        load_jira_config(ws, require_auth=True)

    monkeypatch.setenv("JIRA_API_TOKEN", "tok")
    monkeypatch.setenv("JIRA_AUTH_MODE", "basic")
    with pytest.raises(TaskProviderError, match="JIRA_EMAIL"):
        load_jira_config(ws, require_auth=True)


# --- ADF & JQL Helpers ---


def test_adf_to_text_and_text_to_adf() -> None:
    assert _adf_to_text(None) == ""
    assert _adf_to_text("plain text v2") == "plain text v2"
    assert _adf_to_text(123) == "123"

    doc = {
        "type": "doc",
        "content": [
            {
                "type": "heading",
                "attrs": {"level": 2},
                "content": [{"type": "text", "text": "Overview"}],
            },
            {
                "type": "paragraph",
                "content": [
                    {"type": "text", "text": "See "},
                    {"type": "inlineCard", "attrs": {"url": "https://example.com/1"}},
                    {"type": "hardBreak"},
                    {"type": "text", "text": "Assigned to "},
                    {"type": "mention", "attrs": {"text": "@alice"}},
                ],
            },
            {
                "type": "bulletList",
                "content": [
                    {
                        "type": "listItem",
                        "content": [
                            {"type": "paragraph", "content": [{"type": "text", "text": "Item A"}]}
                        ],
                    }
                ],
            },
            {
                "type": "orderedList",
                "content": [
                    {
                        "type": "listItem",
                        "content": [
                            {"type": "paragraph", "content": [{"type": "text", "text": "Step 1"}]}
                        ],
                    }
                ],
            },
            {
                "type": "blockquote",
                "content": [
                    {"type": "paragraph", "content": [{"type": "text", "text": "Quoted"}]}
                ],
            },
            {
                "type": "codeBlock",
                "attrs": {"language": "py"},
                "content": [{"type": "text", "text": "print(1)"}],
            },
            {
                "type": "table",
                "content": [
                    {
                        "type": "tableRow",
                        "content": [
                            {
                                "type": "tableHeader",
                                "content": [{"type": "text", "text": "Col1"}],
                            },
                            {
                                "type": "tableCell",
                                "content": [{"type": "text", "text": "Val1"}],
                            },
                        ],
                    }
                ],
            },
            {
                "type": "customWrapper",
                "content": [{"type": "text", "text": "wrapped"}],
            },
        ],
    }
    text = _adf_to_text(doc)
    assert "## Overview" in text
    assert "https://example.com/1" in text
    assert "@alice" in text
    assert "- Item A" in text
    assert "1. Step 1" in text
    assert "> Quoted" in text
    assert "```py\nprint(1)\n```" in text
    assert "Col1 | Val1" in text
    assert "wrapped" in text

    assert _text_to_adf("   ") == {"type": "doc", "version": 1, "content": []}
    adf = _text_to_adf("Line 1\nLine 2\n\nPara 2")
    assert adf["type"] == "doc"
    assert len(adf["content"]) == 2
    assert adf["content"][0]["content"][1] == {"type": "hardBreak"}


def test_jql_builder_and_key_state_helpers() -> None:
    assert _is_jql_filter("auto-ready") is False
    assert _is_jql_filter("jql:status = Open") is True
    assert _is_jql_filter("labels IN (a, b)") is True

    assert (
        _build_queue_jql('auto"ready', project="PROJ")
        == 'project = "PROJ" AND labels = "auto\\"ready" AND statusCategory != Done '
        "ORDER BY priority DESC, created ASC"
    )
    assert (
        _build_queue_jql("jql:priority = High ORDER BY created DESC", project="PROJ")
        == 'project = "PROJ" AND (priority = High) ORDER BY created DESC'
    )
    assert (
        _build_queue_jql(
            "project = OTHER AND status = Ready",
            project="PROJ",
            base_jql="issuetype = Bug ORDER BY updated DESC",
        )
        == "(issuetype = Bug) AND (project = OTHER AND status = Ready) ORDER BY updated DESC"
    )
    with pytest.raises(TaskProviderError, match="both empty"):
        _build_queue_jql("")
    with pytest.raises(TaskProviderError, match="any search clauses"):
        _build_queue_jql("jql:ORDER BY created ASC")

    assert _normalize_jira_key("#PROJ-42") == "PROJ-42"
    for bad in ("", "../secret", "PROJ/1", "PROJ 1", "PROJ?x=1"):
        with pytest.raises(TaskProviderError, match="Invalid Jira issue key"):
            _normalize_jira_key(bad)

    assert _normalize_jira_state(None) == "OPEN"
    assert _normalize_jira_state({"statusCategory": {"key": "done"}}) == "CLOSED"
    assert _normalize_jira_state({"name": "Resolved"}) == "CLOSED"
    assert _normalize_jira_state({"name": "In Progress"}) == "OPEN"


# --- HTTP Transport & REST Operations ---


def test_request_sync_auth_headers_and_error_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = JiraTaskProvider()
    cfg_basic = JiraConfig(
        base_url="https://jira.example.com",
        email="bot@example.com",
        api_token="tok-123",
        api_version="3",
        auth_mode="basic",
    )
    cfg_bearer = JiraConfig(
        base_url="https://jira.example.com",
        api_token="tok-456",
        api_version="2",
        auth_mode="bearer",
    )
    assert provider._build_auth_header(cfg_basic).startswith("Basic ")
    assert provider._build_auth_header(cfg_bearer) == "Bearer tok-456"

    seen_reqs: list[Any] = []

    class _Resp:
        def __init__(self, status: int, body: str) -> None:
            self.status = status
            self._body = body

        def read(self) -> bytes:
            return self._body.encode("utf-8")

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def fake_urlopen(req: Any, timeout: float = 30.0) -> _Resp:
        seen_reqs.append(req)
        return _Resp(204, "")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    assert provider._request_sync(cfg_basic, "POST", "issue/P-1", payload={"a": 1}) == {}
    assert "fields" not in seen_reqs[-1].full_url
    assert seen_reqs[-1].headers["Content-type"] == "application/json"

    # Non-dict JSON rejected
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=30.0: _Resp(200, "[1,2]"))
    with pytest.raises(TaskProviderError, match="Expected JSON object"):
        provider._request_sync(cfg_basic, "GET", "myself")

    # Invalid JSON rejected
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=30.0: _Resp(200, "{oops"))
    with pytest.raises(TaskProviderError, match="Invalid JSON"):
        provider._request_sync(cfg_basic, "GET", "myself")

    # HTTPError parses Jira JSON and redacts token
    def fake_http_err(req: Any, timeout: float = 30.0) -> Any:
        payload = json.dumps(
            {
                "errorMessages": ["Denied tok-123"],
                "errors": {"summary": "required"},
            }
        ).encode("utf-8")
        raise urllib.error.HTTPError(
            req.full_url, 400, "Bad Request", {}, io.BytesIO(payload)
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_http_err)
    with pytest.raises(TaskProviderError) as exc_info:
        provider._request_sync(cfg_basic, "GET", "issue/P-1")
    assert "Denied [REDACTED]" in str(exc_info.value)
    assert "summary: required" in str(exc_info.value)
    assert "tok-123" not in str(exc_info.value)

    # URLError redacts token
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=30.0: (_ for _ in ()).throw(urllib.error.URLError("bad tok-456")),
    )
    with pytest.raises(TaskProviderError, match=r"\[REDACTED\]"):
        provider._request_sync(cfg_bearer, "GET", "myself")

    assert "not found" in _format_jira_http_error("not found", 404, "Not Found")
    assert "{bad" in _format_jira_http_error("{bad", 500, "plain")
    assert "plain" in _format_jira_http_error("", 500, "plain")


async def test_jira_provider_crud_transitions_and_followup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "repo"
    _init_git_repo(ws)
    monkeypatch.setenv("JIRA_BASE_URL", "https://acme.atlassian.net")
    monkeypatch.setenv("JIRA_EMAIL", "bot@acme.com")
    monkeypatch.setenv("JIRA_API_TOKEN", "secret")
    monkeypatch.setenv("JIRA_PROJECT", "PROJ")
    monkeypatch.setenv(
        "JIRA_STATUS_TRANSITIONS",
        json.dumps({"auto-in-progress": "In Progress", "auto-needs-human": "Blocked"}),
    )

    gh = _FakeReviewBackend("github")
    provider = JiraTaskProvider(github_provider=gh)
    calls: list[tuple[str, str, dict[str, Any] | None, dict[str, Any] | None]] = []
    current_status = "To Do"
    available_transitions = [
        {"id": "21", "name": "Start Work", "to": {"name": "In Progress"}},
        "skip-non-dict",
    ]

    async def fake_request(
        config: JiraConfig,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        calls.append((method, path, query, payload))
        if path in ("search/jql", "search"):
            return {
                "issues": [
                    {
                        "key": "PROJ-10",
                        "fields": {
                            "summary": "Implement feature",
                            "description": {
                                "type": "doc",
                                "content": [
                                    {
                                        "type": "paragraph",
                                        "content": [{"type": "text", "text": "Body text"}],
                                    }
                                ],
                            },
                            "labels": ["auto-ready"],
                            "status": {"name": "To Do", "statusCategory": {"key": "new"}},
                        },
                    }
                ]
            }
        if path == "issue/PROJ-10" and method == "GET":
            return {
                "key": "PROJ-10",
                "fields": {
                    "summary": "Implement feature",
                    "description": "Plain desc" if config.api_version == "2" else None,
                    "labels": ["auto-ready", "backend"],
                    "status": {"name": current_status},
                },
            }
        if path == "issue/PROJ-10/transitions" and method == "GET":
            return {"transitions": available_transitions}
        if path == "issue" and method == "POST":
            return {"key": "PROJ-99"}
        return {}

    monkeypatch.setattr(provider, "_request", fake_request)

    # list_queued_items (v3 and v2)
    items = await provider.list_queued_items(ws, "auto-ready", limit=5)
    assert len(items) == 1
    assert items[0].id == "PROJ-10"
    assert items[0].url == "https://acme.atlassian.net/browse/PROJ-10"
    assert items[0].body == "Body text"
    assert calls[-1][1] == "search/jql"

    monkeypatch.setenv("JIRA_API_VERSION", "2")
    await provider.list_queued_items(ws, "auto-ready")
    assert calls[-1][1] == "search"

    # get_item
    fetched = await provider.get_item(ws, "#PROJ-10")
    assert fetched.body == "Plain desc"
    assert fetched.labels == ["auto-ready", "backend"]

    # transition_item: labels + matched transition via to.name
    await provider.transition_item(ws, "PROJ-10", "auto-ready", "auto-in-progress")
    put_call = next(c for c in calls if c[0] == "PUT" and c[1] == "issue/PROJ-10")
    assert put_call[3] == {
        "update": {"labels": [{"remove": "auto-ready"}, {"add": "auto-in-progress"}]}
    }
    post_tr = next(c for c in calls if c[0] == "POST" and c[1] == "issue/PROJ-10/transitions")
    assert post_tr[3] == {"transition": {"id": "21"}}

    # transition_item: idempotent when already in target status
    current_status = "Blocked"
    available_transitions = []
    await provider.transition_item(ws, "PROJ-10", None, "auto-needs-human")

    # transition_item: error when target transition is unavailable
    current_status = "To Do"
    with pytest.raises(TaskProviderError, match="No Jira transition matching 'Blocked'"):
        await provider.transition_item(ws, "PROJ-10", None, "auto-needs-human")

    # transition_item: label-only (no workflow transition mapped)
    await provider.transition_item(ws, "PROJ-10", "auto-ready", None)

    # post_comment on issue (v2 plain text and v3 ADF)
    await provider.post_comment(ws, "issue", "PROJ-10", "Plain comment")
    assert calls[-1][3] == {"body": "Plain comment"}
    monkeypatch.setenv("JIRA_API_VERSION", "3")
    await provider.post_comment(ws, "issue", "PROJ-10", "ADF comment")
    assert calls[-1][3]["body"]["type"] == "doc"

    # init_tags checks myself + project
    await provider.init_tags(ws, {"auto-ready": ("0E8A16", "Ready")})
    assert calls[-2][1] == "myself"
    assert calls[-1][1] == "project/PROJ"

    # create_followup_item strips excluded labels and deduplicates
    url = await provider.create_followup_item(
        ws,
        title="chore: follow-up",
        body="Details",
        labels=["auto-ready", "AUTO-READY", "tech-debt", "tech-debt"],
        excluded_labels={"auto-ready"},
    )
    assert url == "https://acme.atlassian.net/browse/PROJ-99"
    assert calls[-1][3]["fields"]["labels"] == ["tech-debt"]

    # Missing key in creation response raises error
    async def empty_create(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(provider, "_request", empty_create)
    with pytest.raises(TaskProviderError, match="did not include an issue key"):
        await provider.create_followup_item(ws, title="x", body="y")

    # Missing project raises error
    monkeypatch.delenv("JIRA_PROJECT")
    with pytest.raises(TaskProviderError, match="project key is required"):
        await provider.create_followup_item(ws, title="x", body="y")


# --- Git Remote Detection & Review Backend Pairing ---


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("", "local"),
        ("https://github.com/org/repo.git", "github"),
        ("git@github.com:org/repo.git", "github"),
        ("ssh://git@ssh.github.com:443/org/repo.git", "github"),
        ("https://dev.azure.com/org/proj/_git/repo", "azdo"),
        ("git@ssh.dev.azure.com:v3/org/proj/repo", "azdo"),
        ("https://org.visualstudio.com/proj/_git/repo", "azdo"),
        ("https://gitlab.example.com/org/repo.git", "local"),
    ],
)
def test_detect_remote_kind(url: str, expected: str) -> None:
    assert _detect_remote_kind(url) == expected


async def test_jira_review_backend_pairing_and_local_git_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Missing directory fails validate_workspace
    provider_tmp = JiraTaskProvider()
    with pytest.raises(TaskProviderError, match="Directory does not exist"):
        await provider_tmp.validate_workspace(tmp_path / "nope")

    # GitHub remote pairing
    gh_repo = tmp_path / "gh-repo"
    sub = gh_repo / "pkg"
    _init_git_repo(gh_repo, "https://github.com/acme/widget.git")
    sub.mkdir()
    gh = _FakeReviewBackend("github")
    provider = JiraTaskProvider(github_provider=gh)

    assert await provider.validate_workspace(sub) == gh_repo.resolve()
    assert await provider.resolve_review_backend_name(gh_repo) == "github"
    assert await provider.count_open_reviews(gh_repo) == 2
    assert await provider.create_draft_review(
        gh_repo, branch="feat/PROJ-1", base_branch="main", title="t", body="b"
    ) == (77, "https://github.example/pr/77")
    ctx = await provider.get_review_context(gh_repo, "77")
    assert ctx["number"] == 77
    await provider.update_review(gh_repo, "77", title="new", body="body")
    assert gh.updated == [("77", "new", "body")]
    assert (await provider.get_review_checks(gh_repo, "77")).status == "passed"
    await provider.mark_review_ready(gh_repo, "77")
    assert gh.marked_ready == ["77"]
    await provider.post_comment(gh_repo, "pr", "77", "hello pr")
    assert gh.comments == [("pr", "77", "hello pr")]

    # AzDO remote pairing: fallback to local when absent, delegate when injected
    azdo_repo = tmp_path / "azdo-repo"
    _init_git_repo(azdo_repo, "https://dev.azure.com/org/proj/_git/app")
    local_fb = LocalTaskProvider()
    provider_fb = JiraTaskProvider(local_provider=local_fb)
    assert await provider_fb.resolve_review_backend_name(azdo_repo) == "azdo"
    assert await provider_fb.count_open_reviews(azdo_repo) == 0

    azdo_fake = _FakeReviewBackend("azdo")
    provider_azdo = JiraTaskProvider(review_providers={"azdo": azdo_fake})
    assert await provider_azdo.create_draft_review(
        azdo_repo, branch="feat/PROJ-2", base_branch="main", title="t", body="b"
    ) == (77, "https://azdo.example/pr/77")

    # Explicit missing review_provider raises error
    monkeypatch.setenv("JIRA_REVIEW_PROVIDER", "azdo")
    with pytest.raises(TaskProviderError, match="not installed"):
        await provider_fb.count_open_reviews(azdo_repo)

    # Self-delegation to jira rejected
    monkeypatch.setenv("JIRA_REVIEW_PROVIDER", "jira")
    with pytest.raises(TaskProviderError, match="cannot be set to 'jira'"):
        await provider_fb.count_open_reviews(azdo_repo)

    # Minimal backend missing create_draft_review / checks
    monkeypatch.setenv("JIRA_REVIEW_PROVIDER", "minimal")
    provider_min = JiraTaskProvider(review_providers={"minimal": _MinimalReviewBackend()})
    with pytest.raises(TaskProviderError, match="does not support create_draft_review"):
        await provider_min.create_draft_review(
            azdo_repo, branch="b", base_branch="main", title="t", body="b"
        )
    assert (await provider_min.get_review_checks(azdo_repo, "1")).status == "none"

    # Entry point lookup for custom review backend
    monkeypatch.setenv("JIRA_REVIEW_PROVIDER", "custom_ep")
    fake_ep = MagicMock()
    fake_ep.name = "custom_ep"
    fake_ep.load.return_value = lambda: _FakeReviewBackend("custom_ep")
    monkeypatch.setattr("atc.providers.jira.entry_points", lambda group: [fake_ep])
    provider_ep = JiraTaskProvider()
    assert await provider_ep.count_open_reviews(azdo_repo) == 2

    # Local git-backed pairing populates files & diff (with truncation)
    monkeypatch.delenv("JIRA_REVIEW_PROVIDER")
    local_repo = tmp_path / "local-repo"
    _init_git_repo(local_repo)
    subprocess.run(
        ["git", "-C", str(local_repo), "checkout", "-b", "feat/PROJ-9-demo"],
        check=True,
        capture_output=True,
    )
    (local_repo / "demo.txt").write_text("line\n" * 40, encoding="utf-8")
    subprocess.run(["git", "-C", str(local_repo), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(local_repo), "commit", "-m", "feat: demo"],
        check=True,
        capture_output=True,
    )
    local_provider = LocalTaskProvider()
    j_local = JiraTaskProvider(local_provider=local_provider)
    pr_num, _ = await j_local.create_draft_review(
        local_repo, branch="feat/PROJ-9-demo", base_branch="main", title="feat: demo", body="b"
    )
    lctx = await j_local.get_review_context(local_repo, str(pr_num), max_diff_chars=40)
    assert lctx["files"] == ["demo.txt"]
    assert "diff truncated at 40 chars" in lctx["diff"]

    # Non-git directory validates cleanly
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    assert await j_local.validate_workspace(plain_dir) == plain_dir.resolve()


async def test_run_git_handles_timeout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from atc.providers.jira import _run_git

    class _SlowProc:
        returncode = None

        async def communicate(self) -> tuple[bytes, bytes]:
            await asyncio.sleep(5)
            return b"", b""

    async def fake_exec(*args: Any, **kwargs: Any) -> _SlowProc:
        return _SlowProc()

    killed: list[bool] = []

    async def fake_term(proc: Any) -> None:
        killed.append(True)

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("atc.providers.jira.terminate_process_group", fake_term)
    rc, out = await _run_git("status", cwd=tmp_path, timeout_seconds=0.01)
    assert rc == 124
    assert "timed out" in out
    assert killed == [True]


# --- Integration with DB, Coordinator, Workflow, Escalation, Prompts, Web, CLI ---


async def test_end_to_end_jira_key_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "app"
    _init_git_repo(repo_dir, "https://github.com/acme/app.git")
    monkeypatch.setenv("JIRA_API_TOKEN", "do-not-store-in-sqlite")
    monkeypatch.setenv("JIRA_BASE_URL", "https://acme.atlassian.net")

    db_path = tmp_path / "atc.db"
    db = Database(db_path)
    repo = db.add_repo(
        "app",
        str(repo_dir),
        task_providers=["jira", "github"],
        agent_provider="agy",
    )

    gh = _FakeReviewBackend("github")
    gh.open_reviews = 3
    jira = JiraTaskProvider(github_provider=gh)

    async def fake_list_queued(
        workspace: Path, queue_filter: str, limit: int = 20
    ) -> list[WorkItem]:
        return [
            WorkItem(
                id="PROJ-42",
                title="Fix auth bug",
                url="https://acme.atlassian.net/browse/PROJ-42",
            )
        ]

    async def fake_get_item(workspace: Path, item_id: str) -> WorkItem:
        return WorkItem(
            id=item_id,
            title="Fix auth bug",
            url=f"https://acme.atlassian.net/browse/{item_id}",
        )

    monkeypatch.setattr(jira, "list_queued_items", fake_list_queued)
    monkeypatch.setattr(jira, "get_item", fake_get_item)

    tp_reg = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    tp_reg.register(jira)
    tp_reg.register(gh)
    ag_reg = AgentRegistry(load_builtins=False, load_entry_points=False)

    coord = Coordinator(db, agents=ag_reg, task_providers=tp_reg)

    # poll_repo deduplicates open PR counts when jira and github share the github backend
    queued = await coord.poll_repo(repo)
    assert [q["id"] for q in queued] == ["PROJ-42"]
    assert queued[0]["number"] == "PROJ-42"
    fresh_repo = db.get_repo(repo["id"])
    assert fresh_repo is not None
    assert fresh_repo["open_prs_count"] == 3

    # _select_next_task creates task with string Jira key
    task = await coord._select_next_task()
    assert task is not None
    assert task["issue_number"] == "PROJ-42"
    assert task["source_provider"] == "jira"
    assert db.has_active_task_for_issue(repo["id"], "PROJ-42") is True

    # Ensure zero secrets were persisted in SQLite
    raw_db_bytes = db_path.read_bytes()
    assert b"do-not-store-in-sqlite" not in raw_db_bytes

    # trigger_issue rejects empty string & accepts another Jira key
    with pytest.raises(ValueError, match="Invalid issue identifier"):
        await coord.trigger_issue(repo["id"], "   ", provider_name="jira")
    triggered = await coord.trigger_issue(repo["id"], "PROJ-43", provider_name="jira")
    assert triggered["issue_number"] == "PROJ-43"

    # Analytics serializes string issue keys cleanly
    t_id = int(task["id"])
    turn_id = db.create_turn(t_id, kind="implement", round_num=1)
    db.record_turn_step(
        turn_id,
        t_id,
        step_index=0,
        step_type="tool",
        tool_name="read_file",
        duration_seconds=0.5,
    )
    db.finish_turn(turn_id, status="SUCCESS", total_tokens=100)
    analytics = db.get_analytics(days=30)
    assert any(row["issue_number"] == "PROJ-42" for row in analytics["heaviest_tasks"])
    assert any(row["issue_number"] == "PROJ-42" for row in analytics["slowest_steps"])

    # Escalation & follow-up prompt handle Jira keys
    task_for_esc = {**task, "status": "needs_human", "error_message": "blocked"}
    esc = analyze_escalation(task_for_esc)
    assert esc is not None
    prompt = build_followup_prompt(task, "Check tests", workdir=repo_dir)
    assert "PROJ-42" in prompt

    # Workflow PR body uses `Refs PROJ-42` for non-numeric Jira keys and `Closes #42` for numeric
    checks = CheckResult(passed=True, commands=["make check"], output="ok", duration_seconds=1.2)
    jira_body = format_pr_body(
        repo_dir, issue_id="PROJ-42", summary="", check_result=checks
    )
    assert "Resolve PROJ-42." in jira_body
    assert "Refs PROJ-42" in jira_body
    assert "Closes #" not in jira_body
    updated_jira_body = update_pr_body_verification(jira_body, checks)
    assert "Refs PROJ-42" in updated_jira_body

    num_body = format_pr_body(repo_dir, issue_id=42, summary="Fix", check_result=None)
    assert "Closes #42" in num_body
    inserted_ver = update_pr_body_verification("## Summary\n\nOk\n\nRefs PROJ-42\n", checks)
    assert "## Verification" in inserted_ver
    assert inserted_ver.index("## Verification") < inserted_ver.index("Refs PROJ-42")

    # FastAPI trigger endpoint accepts Jira key string
    app = create_app(db, coordinator=coord, start_coordinator=False)
    with TestClient(app) as client:
        r_ok = client.post(
            f"/api/repos/{repo['id']}/trigger",
            json={"issue_number": "PROJ-44", "provider": "jira"},
        )
        assert r_ok.status_code == 201
        assert r_ok.json()["task"]["issue_number"] == "PROJ-44"

        r_bad = client.post(
            f"/api/repos/{repo['id']}/trigger",
            json={"issue_number": "", "provider": "jira"},
        )
        assert r_bad.status_code == 400


def test_cli_add_repo_and_list_providers_jira(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_dir = tmp_path / "cli-app"
    _init_git_repo(repo_dir, "https://github.com/acme/cli-app.git")
    cli_db = tmp_path / "cli.db"
    assert cli_main(["add-repo", str(repo_dir), "--provider", "jira", "--db", str(cli_db)]) == 0
    assert cli_main(["list-providers"]) == 0
    captured = capsys.readouterr().out
    assert "jira" in captured
