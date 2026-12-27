"""Azure DevOps CLI (`az`) and git implementation of TaskProvider."""

from __future__ import annotations

import asyncio
import contextlib
import html
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

from atc.agents.base import subprocess_session_kwargs, terminate_process_group
from atc.providers.base import (
    CICheckItem,
    CICheckResult,
    ReviewContext,
    TaskProviderError,
    WorkItem,
)
from atc.workflow import _tail

_MAX_PR_DESC_CHARS = 4000
_MAX_CI_JOB_LOG_CHARS = 3000
_MAX_CI_TOTAL_LOGS_CHARS = 6000
_MAX_CI_LOG_JOBS = 3

_URL_USERINFO_RE = re.compile(r"(https?://)[^/\s@]+@", re.IGNORECASE)
_AUTH_HEADER_RE = re.compile(
    r"(Authorization\s*:\s*(?:Bearer|Basic)\s+)\S+",
    re.IGNORECASE,
)
_SECRET_KV_RE = re.compile(
    r"(\b(?:token|pat|password|secret|api_key|apikey)\s*[:=]\s*)\S+",
    re.IGNORECASE,
)

_AZDO_HTTPS_RE = re.compile(
    r"^https?://(?:[^/@]+@)?dev\.azure\.com/(?P<org>[^/]+)"
    r"(?:/(?P<project>[^/]+))?/_git/(?P<repo>[^/]+)$",
    re.IGNORECASE,
)
_AZDO_SSH_RE = re.compile(
    r"^(?:ssh://)?[^/@]+@ssh\.dev\.azure\.com(?::\d+)?[:/]v3/"
    r"(?P<org>[^/]+)/(?P<project>[^/]+)/(?P<repo>[^/]+)$",
    re.IGNORECASE,
)
_VSTS_HTTPS_RE = re.compile(
    r"^https?://(?:[^/@]+@)?(?P<org>[^./]+)\.visualstudio\.com/"
    r"(?:DefaultCollection/)?(?:(?P<project>[^/]+)/)?_git/(?P<repo>[^/]+)$",
    re.IGNORECASE,
)
_VSTS_SSH_RE = re.compile(
    r"^(?:ssh://)?[^/@]+@vs-ssh\.visualstudio\.com(?::\d+)?[:/]v3/"
    r"(?P<org>[^/]+)/(?P<project>[^/]+)/(?P<repo>[^/]+)$",
    re.IGNORECASE,
)

_HTML_BREAK_RE = re.compile(r"<br\s*/?>|</(?:p|div|li|h[1-6]|tr)>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_ISO_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\s?", re.MULTILINE)
_BUILD_ID_RE = re.compile(r"[?&]buildId=(\d+)")
_CONTROL_OR_WS_RE = re.compile(r"[\s\x00-\x1f\x7f]")

_CLOSED_STATES = frozenset({"closed", "done", "removed", "resolved"})
_HUMAN_POLICY_TYPE_IDS = frozenset(
    {
        "fa4e907d-c16b-4a4c-9dfa-4906e5d171dd",  # Minimum number of reviewers
        "fd2167ab-b0be-447a-8ec8-39368250530e",  # Required reviewers
        "c6a1889d-b943-4856-b76f-9e46bb6b0df2",  # Comment requirements
    }
)
_HUMAN_POLICY_TYPE_NAMES = frozenset(
    {
        "minimum number of reviewers",
        "required reviewers",
        "comment requirements",
    }
)


@dataclass(frozen=True, slots=True)
class AzdoContext:
    """Normalized Azure DevOps organization, project, and repository identifiers."""

    organization: str
    project: str
    repository: str


def _redact_secrets(text: str) -> str:
    """Redact common URL credentials, auth headers, and token/password values."""
    redacted = _URL_USERINFO_RE.sub(r"\1<redacted>@", text)
    redacted = _AUTH_HEADER_RE.sub(r"\1<redacted>", redacted)
    return _SECRET_KV_RE.sub(r"\1<redacted>", redacted)


def _strip_git_suffix(name: str) -> str:
    decoded = unquote(name)
    if decoded.lower().endswith(".git"):
        return decoded[:-4]
    return decoded


def parse_azdo_remote_url(url: str) -> AzdoContext:
    """Parse an Azure DevOps HTTPS/SSH (or legacy VSTS) git remote URL."""
    cleaned = url.strip().rstrip("/")
    match = _AZDO_HTTPS_RE.match(cleaned)
    if match:
        org = unquote(match.group("org"))
        repo = _strip_git_suffix(match.group("repo"))
        project = unquote(match.group("project") or "") or repo
        return AzdoContext(
            organization=f"https://dev.azure.com/{org}",
            project=project,
            repository=repo,
        )

    match = _AZDO_SSH_RE.match(cleaned)
    if match:
        org = unquote(match.group("org"))
        project = unquote(match.group("project"))
        repo = _strip_git_suffix(match.group("repo"))
        return AzdoContext(
            organization=f"https://dev.azure.com/{org}",
            project=project,
            repository=repo,
        )

    match = _VSTS_HTTPS_RE.match(cleaned)
    if match:
        org = unquote(match.group("org"))
        repo = _strip_git_suffix(match.group("repo"))
        project = unquote(match.group("project") or "") or repo
        return AzdoContext(
            organization=f"https://{org}.visualstudio.com",
            project=project,
            repository=repo,
        )

    match = _VSTS_SSH_RE.match(cleaned)
    if match:
        org = unquote(match.group("org"))
        project = unquote(match.group("project"))
        repo = _strip_git_suffix(match.group("repo"))
        return AzdoContext(
            organization=f"https://{org}.visualstudio.com",
            project=project,
            repository=repo,
        )

    raise TaskProviderError(
        f"Not a supported Azure DevOps git remote URL: {_redact_secrets(url.strip())}"
    )


def _validate_numeric_id(value: str, *, kind: str) -> str:
    cleaned = str(value).strip()
    if not cleaned.isdigit() or int(cleaned) <= 0:
        raise TaskProviderError(f"Invalid Azure DevOps {kind} ID: {value!r}")
    return cleaned


def _validate_branch_name(branch: str) -> str:
    cleaned = branch.strip()
    if (
        not cleaned
        or cleaned.startswith("-")
        or ".." in cleaned
        or _CONTROL_OR_WS_RE.search(cleaned)
    ):
        raise TaskProviderError(f"Invalid branch name: {branch!r}")
    return cleaned


def _escape_wiql_literal(value: str) -> str:
    cleaned = value.strip()
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise TaskProviderError("Invalid control character in queue filter")
    return cleaned.replace("'", "''")


def _parse_json(raw: str, context: str) -> Any:
    try:
        return json.loads(raw or "null")
    except json.JSONDecodeError as exc:
        raise TaskProviderError(f"Invalid JSON from {context}: {exc}") from exc


def _parse_azdo_tags(raw: Any) -> list[str]:
    return [part.strip() for part in str(raw or "").split(";") if part.strip()]


def _strip_html(raw: str) -> str:
    text = _HTML_BREAK_RE.sub("\n", raw)
    text = _HTML_TAG_RE.sub("", text)
    text = html.unescape(text).replace("\r\n", "\n")
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def _extract_work_item_body(fields: dict[str, Any]) -> str:
    body = _strip_html(str(fields.get("System.Description") or ""))
    if not body:
        body = _strip_html(str(fields.get("Microsoft.VSTS.TCM.ReproSteps") or ""))
    ac = _strip_html(str(fields.get("Microsoft.VSTS.Common.AcceptanceCriteria") or ""))
    if ac:
        if body:
            return f"{body}\n\n## Acceptance Criteria\n{ac}"
        return ac
    return body


def _normalize_work_item_state(raw_state: str) -> str:
    return "CLOSED" if raw_state.strip().lower() in _CLOSED_STATES else "OPEN"


def _strip_refs_heads(ref: str) -> str:
    cleaned = ref.strip()
    if cleaned.startswith("refs/heads/"):
        return cleaned[len("refs/heads/") :]
    return cleaned


def _normalize_merge_status(raw_status: str) -> tuple[str, str]:
    status = raw_status.strip().lower()
    if status == "conflicts":
        return "CONFLICTING", "DIRTY"
    if status == "succeeded":
        return "MERGEABLE", "CLEAN"
    if status in ("queued", "notset", ""):
        return "UNKNOWN", "UNKNOWN"
    return "UNKNOWN", "BLOCKED"


def _bound_pr_description(body: str, limit: int = _MAX_PR_DESC_CHARS) -> str:
    if len(body) <= limit:
        return body
    suffix = "\n\n...(truncated for Azure DevOps PR description limit)"
    return body[: limit - len(suffix)].rstrip() + suffix


def _safe_http_url(url: Any) -> str:
    cleaned = str(url or "").strip()
    if cleaned.startswith(("http://", "https://")):
        return cleaned
    return ""


def _work_item_web_url(
    ctx: AzdoContext, item_id: str | int, payload: dict[str, Any] | None = None
) -> str:
    links = (payload or {}).get("_links") or {}
    html_href = _safe_http_url((links.get("html") or {}).get("href"))
    if html_href:
        return html_href
    return f"{ctx.organization}/{quote(ctx.project, safe='')}/_workitems/edit/{item_id}"


def _pr_web_url(ctx: AzdoContext, pr_id: int | str, payload: dict[str, Any] | None = None) -> str:
    links = (payload or {}).get("_links") or {}
    web_href = _safe_http_url((links.get("web") or {}).get("href"))
    if web_href:
        return web_href
    return (
        f"{ctx.organization}/{quote(ctx.project, safe='')}"
        f"/_git/{quote(ctx.repository, safe='')}/pullrequest/{pr_id}"
    )


def _extract_ci_log_excerpt(raw_log: str, limit: int = _MAX_CI_JOB_LOG_CHARS) -> str:
    cleaned = _ISO_TS_RE.sub("", raw_log.lstrip("\ufeff"))
    return _tail(cleaned, limit)


class AzureDevOpsTaskProvider:
    """TaskProvider backed by local `git` and Azure CLI (`az` with `azure-devops` extension).

    Implements :class:`TaskProvider` and all optional capability protocols:
    :class:`DraftReviewProvider`, :class:`ReviewContextProvider`,
    :class:`ReviewUpdateProvider`, :class:`FollowupItemProvider`, and
    :class:`CICheckProvider`.
    """

    name = "azdo"
    display_name = "Azure DevOps (Boards & Repos)"

    def __init__(self, *, default_work_item_type: str = "Task") -> None:
        self.default_work_item_type = default_work_item_type

    async def _run(self, *args: str, cwd: Path | None = None) -> str:
        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=str(cwd) if cwd else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **subprocess_session_kwargs(),
        )
        try:
            stdout_b, stderr_b = await proc.communicate()
        except asyncio.CancelledError:
            await terminate_process_group(proc)
            raise
        stdout = stdout_b.decode("utf-8", errors="replace").strip()
        stderr = stderr_b.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            raise TaskProviderError(
                _redact_secrets(f"{' '.join(args)} exited {proc.returncode}: {stderr or stdout}")
            )
        return stdout

    async def _resolve_context(self, workspace: Path) -> AzdoContext:
        remote_url = await self._run("git", "-C", str(workspace), "remote", "get-url", "origin")
        return parse_azdo_remote_url(remote_url)

    async def validate_workspace(self, path: str | Path) -> Path:
        """Resolve and validate a git workspace whose `origin` remote targets Azure DevOps."""
        target = Path(path).expanduser().resolve()
        if not target.is_dir():
            raise TaskProviderError(f"Directory does not exist: {target}")
        root_str = await self._run("git", "-C", str(target), "rev-parse", "--show-toplevel")
        root = Path(root_str).resolve()
        await self._resolve_context(root)
        return root

    async def count_open_reviews(self, workspace: Path) -> int:
        """Return count of active Azure Repos PRs authored by the authenticated user."""
        ctx = await self._resolve_context(workspace)
        out = await self._run(
            "az",
            "repos",
            "pr",
            "list",
            "--org",
            ctx.organization,
            "--project",
            ctx.project,
            "--repository",
            ctx.repository,
            "--status",
            "active",
            "--creator",
            "me",
            "--output",
            "json",
            cwd=workspace,
        )
        data = _parse_json(out, "az repos pr list")
        if not isinstance(data, list):
            raise TaskProviderError("Expected JSON list from az repos pr list")
        return len(data)

    async def list_queued_items(
        self, workspace: Path, queue_filter: str, limit: int = 20
    ) -> list[WorkItem]:
        """List open Azure Boards work items tagged with `queue_filter`."""
        cleaned_filter = queue_filter.strip()
        if not cleaned_filter:
            return []
        escaped_filter = _escape_wiql_literal(cleaned_filter)
        ctx = await self._resolve_context(workspace)
        wiql = (
            "SELECT [System.Id], [System.Title], [System.State], [System.Tags] "
            "FROM WorkItems "
            "WHERE [System.TeamProject] = @project "
            "AND [System.State] NOT IN ('Closed', 'Done', 'Removed', 'Resolved') "
            f"AND [System.Tags] CONTAINS '{escaped_filter}' "
            "ORDER BY [System.ChangedDate] ASC"
        )
        out = await self._run(
            "az",
            "boards",
            "query",
            "--wiql",
            wiql,
            "--org",
            ctx.organization,
            "--project",
            ctx.project,
            "--output",
            "json",
            cwd=workspace,
        )
        data = _parse_json(out, "az boards query")
        if not isinstance(data, list):
            raise TaskProviderError("Expected JSON list from az boards query")

        target_tag = cleaned_filter.lower()
        items: list[WorkItem] = []
        for entry in data:
            if not isinstance(entry, dict):
                continue
            fields = entry.get("fields") or {}
            tags = _parse_azdo_tags(fields.get("System.Tags"))
            if target_tag not in {t.lower() for t in tags}:
                continue
            wid = str(entry.get("id") or fields.get("System.Id") or "").strip()
            if not wid:
                continue
            items.append(
                WorkItem(
                    id=wid,
                    title=str(fields.get("System.Title") or ""),
                    url=_work_item_web_url(ctx, wid, entry),
                    state=_normalize_work_item_state(str(fields.get("System.State") or "")),
                    labels=tags,
                )
            )
            if len(items) >= limit:
                break
        return items

    async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
        """Fetch metadata, description/acceptance criteria, and tags for a work item."""
        wid = _validate_numeric_id(item_id, kind="work item")
        ctx = await self._resolve_context(workspace)
        out = await self._run(
            "az",
            "boards",
            "work-item",
            "show",
            "--id",
            wid,
            "--org",
            ctx.organization,
            "--output",
            "json",
            cwd=workspace,
        )
        data = _parse_json(out, "az boards work-item show")
        if not isinstance(data, dict):
            raise TaskProviderError("Expected JSON object from az boards work-item show")
        fields = data.get("fields") or {}
        resolved_id = str(data.get("id") or wid)
        return WorkItem(
            id=resolved_id,
            title=str(fields.get("System.Title") or ""),
            url=_work_item_web_url(ctx, resolved_id, data),
            state=_normalize_work_item_state(str(fields.get("System.State") or "")),
            body=_extract_work_item_body(fields),
            labels=_parse_azdo_tags(fields.get("System.Tags")),
        )

    async def transition_item(
        self,
        workspace: Path,
        item_id: str,
        remove_tag: str | None,
        add_tag: str | None,
    ) -> None:
        """Swap tags on an Azure Boards work item."""
        wid = _validate_numeric_id(item_id, kind="work item")
        rem = (remove_tag or "").strip()
        add = (add_tag or "").strip()
        if not rem and not add:
            return
        ctx = await self._resolve_context(workspace)
        current = await self.get_item(workspace, wid)
        updated = [t for t in current.labels if not rem or t.lower() != rem.lower()]
        if add and add.lower() not in {t.lower() for t in updated}:
            updated.append(add)
        await self._run(
            "az",
            "boards",
            "work-item",
            "update",
            "--id",
            wid,
            "--org",
            ctx.organization,
            "--fields",
            f"System.Tags={'; '.join(updated)}",
            "--output",
            "json",
            cwd=workspace,
        )

    async def init_tags(self, workspace: Path, tags: dict[str, tuple[str, str]]) -> None:
        """Validate Azure DevOps remote context (Boards tags are free-form)."""
        await self._resolve_context(workspace)

    async def create_draft_review(
        self,
        workspace: Path,
        *,
        branch: str,
        base_branch: str,
        title: str,
        body: str,
    ) -> tuple[int, str]:
        """Create a draft Azure Repos PR for `branch` (or reuse an existing active PR)."""
        src_branch = _validate_branch_name(branch)
        tgt_branch = _validate_branch_name(base_branch)
        ctx = await self._resolve_context(workspace)

        with contextlib.suppress(TaskProviderError):
            existing_raw = await self._run(
                "az",
                "repos",
                "pr",
                "list",
                "--org",
                ctx.organization,
                "--project",
                ctx.project,
                "--repository",
                ctx.repository,
                "--source-branch",
                src_branch,
                "--status",
                "active",
                "--output",
                "json",
                cwd=workspace,
            )
            existing = _parse_json(existing_raw, "az repos pr list")
            if isinstance(existing, list):
                for entry in existing:
                    if not isinstance(entry, dict):
                        continue
                    pr_id = int(entry.get("pullRequestId") or 0)
                    if pr_id > 0:
                        return pr_id, _pr_web_url(ctx, pr_id, entry)

        out = await self._run(
            "az",
            "repos",
            "pr",
            "create",
            "--org",
            ctx.organization,
            "--project",
            ctx.project,
            "--repository",
            ctx.repository,
            "--source-branch",
            src_branch,
            "--target-branch",
            tgt_branch,
            "--title",
            title,
            "--description",
            _bound_pr_description(body),
            "--draft",
            "true",
            "--output",
            "json",
            cwd=workspace,
        )
        data = _parse_json(out, "az repos pr create")
        if not isinstance(data, dict):
            raise TaskProviderError("Expected JSON object from az repos pr create")
        pr_id = int(data.get("pullRequestId") or 0)
        if pr_id <= 0:
            raise TaskProviderError(f"Could not determine PR ID after creation: {out}")
        return pr_id, _pr_web_url(ctx, pr_id, data)

    async def update_review(
        self,
        workspace: Path,
        review_id: str,
        *,
        title: str | None = None,
        body: str | None = None,
    ) -> None:
        """Update title and/or description of an existing Azure Repos pull request."""
        if title is None and body is None:
            return
        rid = _validate_numeric_id(review_id, kind="pull request")
        ctx = await self._resolve_context(workspace)
        cmd = [
            "az",
            "repos",
            "pr",
            "update",
            "--id",
            rid,
            "--org",
            ctx.organization,
        ]
        if title is not None:
            cmd.extend(["--title", title])
        if body is not None:
            cmd.extend(["--description", _bound_pr_description(body)])
        cmd.extend(["--output", "json"])
        await self._run(*cmd, cwd=workspace)

    async def get_review_state(self, workspace: Path, review_id: str) -> str:
        """Return normalized Azure Repos PR state (`open`, `merged`, `closed`, or `unknown`)."""
        rid = _validate_numeric_id(review_id, kind="pull request")
        ctx = await self._resolve_context(workspace)
        out = await self._run(
            "az",
            "repos",
            "pr",
            "show",
            "--id",
            rid,
            "--org",
            ctx.organization,
            "--output",
            "json",
            cwd=workspace,
        )
        data = _parse_json(out, "az repos pr show")
        if not isinstance(data, dict):
            raise TaskProviderError("Expected JSON object from az repos pr show")
        status = str(data.get("status") or "").strip().lower()
        if status == "active":
            return "open"
        if status == "completed":
            return "merged"
        if status == "abandoned":
            return "closed"
        return "unknown"

    async def mark_review_ready(self, workspace: Path, review_id: str) -> None:
        """Publish a draft Azure Repos PR as ready for review (idempotent)."""
        rid = _validate_numeric_id(review_id, kind="pull request")
        ctx = await self._resolve_context(workspace)
        try:
            await self._run(
                "az",
                "repos",
                "pr",
                "update",
                "--id",
                rid,
                "--org",
                ctx.organization,
                "--draft",
                "false",
                "--output",
                "json",
                cwd=workspace,
            )
        except TaskProviderError as exc:
            lowered = str(exc).lower()
            if "not a draft" in lowered or "already published" in lowered:
                return
            raise

    async def _get_git_pr_diff_and_files(
        self, workspace: Path, base_branch: str, head_branch: str
    ) -> tuple[list[str], str]:
        base = _validate_branch_name(base_branch)
        head_ref = f"origin/{_validate_branch_name(head_branch)}" if head_branch else "HEAD"
        diff_range = f"origin/{base}...{head_ref}"
        try:
            names_raw = await self._run(
                "git", "-C", str(workspace), "diff", "--name-only", diff_range
            )
            diff = await self._run("git", "-C", str(workspace), "diff", diff_range)
        except TaskProviderError:
            if not head_branch:
                return [], ""
            with contextlib.suppress(TaskProviderError):
                await self._run(
                    "git", "-C", str(workspace), "fetch", "origin", base, head_branch
                )
            try:
                names_raw = await self._run(
                    "git", "-C", str(workspace), "diff", "--name-only", diff_range
                )
                diff = await self._run("git", "-C", str(workspace), "diff", diff_range)
            except TaskProviderError:
                return [], ""
        files = [line.strip() for line in names_raw.splitlines() if line.strip()]
        return files, diff

    async def get_review_context(
        self,
        workspace: Path,
        review_id: str,
        *,
        max_diff_chars: int = 50_000,
    ) -> ReviewContext:
        """Pre-fetch Azure Repos PR metadata and bounded local git diff for review turns."""
        rid = _validate_numeric_id(review_id, kind="pull request")
        ctx = await self._resolve_context(workspace)
        out = await self._run(
            "az",
            "repos",
            "pr",
            "show",
            "--id",
            rid,
            "--org",
            ctx.organization,
            "--output",
            "json",
            cwd=workspace,
        )
        meta = _parse_json(out, "az repos pr show")
        if not isinstance(meta, dict):
            raise TaskProviderError("Expected JSON object from az repos pr show")

        head_branch = _strip_refs_heads(str(meta.get("sourceRefName") or ""))
        base_branch = _strip_refs_heads(str(meta.get("targetRefName") or "main")) or "main"
        mergeable, merge_state_status = _normalize_merge_status(
            str(meta.get("mergeStatus") or "")
        )
        files, diff = await self._get_git_pr_diff_and_files(workspace, base_branch, head_branch)
        if len(diff) > max_diff_chars:
            diff = (
                f"{diff[:max_diff_chars]}\n\n"
                f"... (diff truncated at {max_diff_chars} chars; inspect remaining changes "
                f"via `git diff origin/{base_branch}...HEAD`)"
            )
        pr_num = int(meta.get("pullRequestId") or rid)
        return {
            "number": pr_num,
            "title": str(meta.get("title") or ""),
            "body": str(meta.get("description") or ""),
            "head_branch": head_branch,
            "base_branch": base_branch,
            "url": _pr_web_url(ctx, pr_num, meta),
            "files": files,
            "diff": diff,
            "mergeable": mergeable,
            "merge_state_status": merge_state_status,
        }

    async def _fetch_failed_build_log(
        self, workspace: Path, ctx: AzdoContext, build_id: str
    ) -> str:
        """Fetch cleaned failure logs (or issue errors) for a failed Azure Pipelines build."""
        try:
            tl_raw = await self._run(
                "az",
                "devops",
                "invoke",
                "--area",
                "build",
                "--resource",
                "timeline",
                "--route-parameters",
                f"project={ctx.project}",
                f"buildId={build_id}",
                "--org",
                ctx.organization,
                "--output",
                "json",
                cwd=workspace,
            )
            timeline = _parse_json(tl_raw, "az devops invoke build timeline")
        except TaskProviderError:
            return ""
        if not isinstance(timeline, dict):
            return ""

        records = [r for r in (timeline.get("records") or []) if isinstance(r, dict)]
        failed_records = [
            r for r in records if str(r.get("result") or "").lower() in ("failed", "canceled")
        ]
        for rec in failed_records:
            log_info = rec.get("log")
            log_id = str(log_info.get("id") or "") if isinstance(log_info, dict) else ""
            if log_id:
                with contextlib.suppress(TaskProviderError):
                    raw_log = await self._run(
                        "az",
                        "devops",
                        "invoke",
                        "--area",
                        "build",
                        "--resource",
                        "logs",
                        "--route-parameters",
                        f"project={ctx.project}",
                        f"buildId={build_id}",
                        f"logId={log_id}",
                        "--org",
                        ctx.organization,
                        "--output",
                        "json",
                        cwd=workspace,
                    )
                    log_text = raw_log
                    with contextlib.suppress(json.JSONDecodeError):
                        parsed_log = json.loads(raw_log)
                        if isinstance(parsed_log, dict) and isinstance(
                            parsed_log.get("value"), list
                        ):
                            log_text = "\n".join(str(line) for line in parsed_log["value"])
                    if log_text.strip():
                        return _extract_ci_log_excerpt(log_text)

        issue_lines = [
            str(issue.get("message") or "").strip()
            for rec in failed_records
            for issue in (rec.get("issues") or [])
            if isinstance(issue, dict) and str(issue.get("message") or "").strip()
        ]
        return _tail("\n".join(issue_lines), _MAX_CI_JOB_LOG_CHARS) if issue_lines else ""

    async def get_review_checks(
        self,
        workspace: Path,
        review_id: str,
        *,
        expected_sha: str = "",
        include_failure_logs: bool = False,
    ) -> CICheckResult:
        """Inspect Azure Repos PR policy evaluations, PR statuses, and merge conflicts."""
        rid = _validate_numeric_id(review_id, kind="pull request")
        ctx = await self._resolve_context(workspace)

        pr_raw = await self._run(
            "az",
            "repos",
            "pr",
            "show",
            "--id",
            rid,
            "--org",
            ctx.organization,
            "--output",
            "json",
            cwd=workspace,
        )
        pr = _parse_json(pr_raw, "az repos pr show")
        if not isinstance(pr, dict):
            raise TaskProviderError("Expected JSON object from az repos pr show")

        head_oid = str((pr.get("lastMergeSourceCommit") or {}).get("commitId") or "").strip()
        base_ref = _strip_refs_heads(str(pr.get("targetRefName") or "main")) or "main"
        merge_status = str(pr.get("mergeStatus") or "").strip().lower()

        if expected_sha and head_oid and head_oid.lower() != expected_sha.lower():
            return CICheckResult(
                status="pending",
                summary=f"Waiting for PR head {head_oid[:8]} to sync to {expected_sha[:8]}",
                base_branch=base_ref,
            )

        policies_raw = await self._run(
            "az",
            "repos",
            "pr",
            "policy",
            "list",
            "--id",
            rid,
            "--org",
            ctx.organization,
            "--output",
            "json",
            cwd=workspace,
        )
        policies = _parse_json(policies_raw, "az repos pr policy list")
        if not isinstance(policies, list):
            raise TaskProviderError("Expected JSON list from az repos pr policy list")

        checks: list[CICheckItem] = []
        for entry in policies:
            if not isinstance(entry, dict):
                continue
            cfg = entry.get("configuration") or {}
            if cfg.get("isEnabled") is False or cfg.get("isDeleted") is True:
                continue
            if cfg.get("isBlocking") is False:
                continue
            policy_status = str(entry.get("status") or "").strip().lower()
            if policy_status == "notapplicable":
                continue
            ptype = cfg.get("type") or {}
            type_id = str(ptype.get("id") or "").strip().lower()
            type_name = str(ptype.get("displayName") or "").strip()
            if type_id in _HUMAN_POLICY_TYPE_IDS or type_name.lower() in _HUMAN_POLICY_TYPE_NAMES:
                continue
            if policy_status == "approved":
                norm_status = "pass"
            elif policy_status in ("queued", "running"):
                norm_status = "pending"
            else:
                norm_status = "fail"
            settings = cfg.get("settings") or {}
            check_name = str(settings.get("displayName") or type_name or "policy")
            build_id = (entry.get("context") or {}).get("buildId")
            url = (
                f"{ctx.organization}/{quote(ctx.project, safe='')}"
                f"/_build/results?buildId={build_id}"
                if build_id
                else ""
            )
            checks.append(
                CICheckItem(
                    name=check_name,
                    status=norm_status,
                    workflow=type_name,
                    url=url,
                    conclusion=policy_status.upper(),
                )
            )

        with contextlib.suppress(TaskProviderError):
            statuses_raw = await self._run(
                "az",
                "devops",
                "invoke",
                "--area",
                "git",
                "--resource",
                "pullRequestStatuses",
                "--route-parameters",
                f"project={ctx.project}",
                f"repositoryId={ctx.repository}",
                f"pullRequestId={rid}",
                "--org",
                ctx.organization,
                "--output",
                "json",
                cwd=workspace,
            )
            statuses_parsed = _parse_json(statuses_raw, "az devops invoke pullRequestStatuses")
            status_list = (
                statuses_parsed.get("value")
                if isinstance(statuses_parsed, dict)
                else statuses_parsed
            )
            if isinstance(status_list, list):
                latest: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}
                for idx, entry in enumerate(status_list):
                    if not isinstance(entry, dict):
                        continue
                    s_ctx = entry.get("context") or {}
                    key = (
                        str(s_ctx.get("genre") or "").strip(),
                        str(s_ctx.get("name") or "status").strip(),
                    )
                    entry_id = int(entry.get("id") or idx)
                    prev = latest.get(key)
                    if prev is None or entry_id >= prev[0]:
                        latest[key] = (entry_id, entry)
                for (genre, name), (_, entry) in latest.items():
                    state = str(entry.get("state") or "").strip().lower()
                    if state == "succeeded":
                        norm_status = "pass"
                    elif state in ("pending", "notset", ""):
                        norm_status = "pending"
                    elif state == "notapplicable":
                        norm_status = "skipped"
                    else:
                        norm_status = "fail"
                    checks.append(
                        CICheckItem(
                            name=f"{genre}/{name}" if genre else name,
                            status=norm_status,
                            workflow=genre,
                            url=_safe_http_url(entry.get("targetUrl")),
                            conclusion=state.upper(),
                        )
                    )

        if merge_status == "conflicts":
            conflict_item = CICheckItem(
                name=f"Merge conflict with {base_ref}",
                status="fail",
                workflow="Azure DevOps",
                conclusion="CONFLICTING",
            )
            return CICheckResult(
                status="failed",
                checks=[conflict_item, *checks],
                summary=(
                    f"PR has merge conflicts with `{base_ref}` "
                    "(CI checks cannot run until resolved)"
                ),
                merge_conflict=True,
                base_branch=base_ref,
            )

        if expected_sha and merge_status in ("queued", "notset"):
            return CICheckResult(
                status="pending",
                checks=checks,
                summary="Waiting for Azure DevOps to compute PR mergeability",
                base_branch=base_ref,
            )

        if not checks:
            return CICheckResult(
                status="none",
                checks=[],
                summary="No CI checks reported",
                base_branch=base_ref,
            )

        pending = [c for c in checks if c.status == "pending"]
        failed = [c for c in checks if c.status == "fail"]
        passed = [c for c in checks if c.status in ("pass", "skipped")]

        if pending:
            summary = f"{len(passed)}/{len(checks)} passed, {len(pending)} pending"
            if failed:
                summary += f", {len(failed)} failed"
            agg_status = "pending"
        elif failed:
            names = ", ".join(c.name for c in failed)
            summary = f"{len(failed)} check(s) failed: {names}"
            agg_status = "failed"
        else:
            summary = f"{len(passed)}/{len(checks)} checks passed"
            agg_status = "passed"

        failed_logs = ""
        if include_failure_logs and failed:
            sections: list[str] = []
            for check in failed[:_MAX_CI_LOG_JOBS]:
                match = _BUILD_ID_RE.search(check.url)
                if not match:
                    continue
                excerpt = await self._fetch_failed_build_log(workspace, ctx, match.group(1))
                if excerpt:
                    check.log_excerpt = excerpt
                    header = (
                        f"### {check.workflow}: {check.name}"
                        if check.workflow
                        else f"### {check.name}"
                    )
                    header += f" ({check.url})"
                    sections.append(f"{header}\n{excerpt}")
            if sections:
                failed_logs = _tail("\n\n".join(sections), _MAX_CI_TOTAL_LOGS_CHARS)

        return CICheckResult(
            status=agg_status,
            checks=checks,
            summary=summary,
            failed_logs=failed_logs,
            base_branch=base_ref,
        )

    async def post_comment(
        self, workspace: Path, target_kind: str, target_id: str, body: str
    ) -> None:
        """Post a comment thread on a PR (`pr`) or discussion note on a work item (`issue`)."""
        kind = "pull request" if target_kind == "pr" else "work item"
        tid = _validate_numeric_id(target_id, kind=kind)
        ctx = await self._resolve_context(workspace)

        if target_kind == "pr":
            payload = {
                "comments": [{"parentCommentId": 0, "content": body, "commentType": 1}],
                "status": 1,
            }
            tmp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".json", encoding="utf-8", delete=False
                ) as tmp:
                    json.dump(payload, tmp)
                    tmp_path = tmp.name
                await self._run(
                    "az",
                    "devops",
                    "invoke",
                    "--area",
                    "git",
                    "--resource",
                    "pullRequestThreads",
                    "--route-parameters",
                    f"project={ctx.project}",
                    f"repositoryId={ctx.repository}",
                    f"pullRequestId={tid}",
                    "--http-method",
                    "POST",
                    "--in-file",
                    tmp_path,
                    "--org",
                    ctx.organization,
                    "--output",
                    "json",
                    cwd=workspace,
                )
            finally:
                if tmp_path:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_path)
            return

        await self._run(
            "az",
            "boards",
            "work-item",
            "update",
            "--id",
            tid,
            "--org",
            ctx.organization,
            "--discussion",
            body,
            "--output",
            "json",
            cwd=workspace,
        )

    async def create_followup_item(
        self,
        workspace: Path,
        *,
        title: str,
        body: str,
        labels: list[str] | None = None,
        excluded_labels: set[str] | None = None,
    ) -> str:
        """Create a non-blocking follow-up Azure Boards work item, stripping excluded tags."""
        excluded = {lbl.strip().lower() for lbl in (excluded_labels or set()) if lbl.strip()}
        allowed_labels = [
            lbl.strip()
            for lbl in (labels or [])
            if lbl.strip() and lbl.strip().lower() not in excluded
        ]
        ctx = await self._resolve_context(workspace)
        cmd = [
            "az",
            "boards",
            "work-item",
            "create",
            "--org",
            ctx.organization,
            "--project",
            ctx.project,
            "--type",
            self.default_work_item_type,
            "--title",
            title,
            "--description",
            body,
        ]
        if allowed_labels:
            cmd.extend(["--fields", f"System.Tags={'; '.join(allowed_labels)}"])
        cmd.extend(["--output", "json"])
        out = await self._run(*cmd, cwd=workspace)
        data = _parse_json(out, "az boards work-item create")
        if not isinstance(data, dict) or not data.get("id"):
            return ""
        return _work_item_web_url(ctx, data["id"], data)
