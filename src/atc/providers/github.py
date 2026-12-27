"""GitHub CLI (`gh`) and git implementation of TaskProvider."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from pathlib import Path

from atc.providers.base import (
    CICheckItem,
    CICheckResult,
    ReviewContext,
    TaskProviderError,
    WorkItem,
)
from atc.workflow import _tail

_PR_URL_RE = re.compile(r"https?://\S+/pull/(\d+)")
_GH_JOB_URL_RE = re.compile(
    r"https?://[^/]+/(?P<owner>[^/]+)/(?P<repo>[^/]+)/actions/runs/(?P<run_id>\d+)/job/(?P<job_id>\d+)"
)
_GH_LOG_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\s?", re.MULTILINE)
_MAX_CI_JOB_LOG_CHARS = 3000
_MAX_CI_TOTAL_LOGS_CHARS = 6000
_MAX_CI_LOG_JOBS = 3


def _extract_ci_log_excerpt(raw_log: str, limit: int = _MAX_CI_JOB_LOG_CHARS) -> str:
    """Strip GitHub Actions timestamps and trailing cleanup noise, keeping the failure tail."""
    cleaned = _GH_LOG_TS_RE.sub("", raw_log.lstrip("\ufeff"))
    lines = cleaned.splitlines()
    for marker in ("Post job cleanup.", "Cleaning up orphan processes"):
        idx = next(
            (i for i in range(len(lines) - 1, -1, -1) if lines[i].strip() == marker),
            None,
        )
        if idx is not None:
            prefix = "\n".join(lines[:idx]).strip()
            if prefix:
                cleaned = prefix
                break
    return _tail(cleaned, limit)


class GitHubTaskProvider:
    """TaskProvider backed by local `git` and GitHub CLI (`gh`).

    Implements :class:`TaskProvider` and all optional capability protocols:
    :class:`DraftReviewProvider`, :class:`ReviewContextProvider`,
    :class:`ReviewUpdateProvider`, :class:`FollowupItemProvider`, and
    :class:`CICheckProvider`.
    """

    name = "github"
    display_name = "GitHub Issues & PRs"

    async def _run(self, *args: str, cwd: Path | None = None) -> str:
        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=str(cwd) if cwd else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await proc.communicate()
        stdout = stdout_b.decode("utf-8", errors="replace").strip()
        stderr = stderr_b.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            raise TaskProviderError(
                f"{' '.join(args)} exited {proc.returncode}: {stderr or stdout}"
            )
        return stdout

    async def validate_workspace(self, path: str | Path) -> Path:
        """Resolve and validate the top-level git worktree for a path."""
        target = Path(path).expanduser().resolve()
        if not target.is_dir():
            raise TaskProviderError(f"Directory does not exist: {target}")
        root = await self._run("git", "-C", str(target), "rev-parse", "--show-toplevel")
        return Path(root).resolve()

    async def count_open_reviews(self, workspace: Path) -> int:
        """Return count of open PRs authored by the authenticated gh user."""
        out = await self._run(
            "gh",
            "pr",
            "list",
            "--author",
            "@me",
            "--state",
            "open",
            "--json",
            "number",
            cwd=workspace,
        )
        data = json.loads(out or "[]")
        return len(data)

    async def list_queued_items(
        self, workspace: Path, queue_filter: str, limit: int = 20
    ) -> list[WorkItem]:
        """Return open GitHub issues matching the queue label."""
        out = await self._run(
            "gh",
            "issue",
            "list",
            "--label",
            queue_filter,
            "--state",
            "open",
            "--limit",
            str(limit),
            "--json",
            "number,title,url",
            cwd=workspace,
        )
        data = json.loads(out or "[]")
        return [
            WorkItem(
                id=str(item["number"]),
                title=str(item.get("title") or ""),
                url=str(item.get("url") or ""),
            )
            for item in data
        ]

    async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
        """Fetch metadata, body, and labels for a specific GitHub issue."""
        out = await self._run(
            "gh",
            "issue",
            "view",
            str(item_id),
            "--json",
            "number,title,body,labels,url,state",
            cwd=workspace,
        )
        data = json.loads(out)
        labels = [
            str(lbl["name"])
            for lbl in (data.get("labels") or [])
            if isinstance(lbl, dict) and lbl.get("name")
        ]
        return WorkItem(
            id=str(data["number"]),
            title=str(data.get("title") or ""),
            url=str(data.get("url") or ""),
            state=str(data.get("state") or "OPEN"),
            body=str(data.get("body") or ""),
            labels=labels,
        )

    async def create_draft_review(
        self,
        workspace: Path,
        *,
        branch: str,
        base_branch: str,
        title: str,
        body: str,
    ) -> tuple[int, str]:
        """Create a draft PR for `branch` (or reuse an existing open PR for that branch)."""
        with contextlib.suppress(TaskProviderError, json.JSONDecodeError):
            existing_raw = await self._run(
                "gh",
                "pr",
                "view",
                branch,
                "--json",
                "number,url",
                cwd=workspace,
            )
            existing = json.loads(existing_raw or "{}")
            pr_num = int(existing.get("number") or 0)
            pr_url = str(existing.get("url") or "")
            if pr_num > 0:
                return pr_num, pr_url

        out = await self._run(
            "gh",
            "pr",
            "create",
            "--draft",
            "--head",
            branch,
            "--base",
            base_branch,
            "--title",
            title,
            "--body",
            body,
            cwd=workspace,
        )
        match = _PR_URL_RE.search(out)
        if match:
            return int(match.group(1)), match.group(0)

        meta_raw = await self._run(
            "gh",
            "pr",
            "view",
            branch,
            "--json",
            "number,url",
            cwd=workspace,
        )
        meta = json.loads(meta_raw or "{}")
        pr_num = int(meta.get("number") or 0)
        pr_url = str(meta.get("url") or "")
        if pr_num <= 0:
            raise TaskProviderError(f"Could not determine PR number after creation: {out}")
        return pr_num, pr_url

    async def get_review_context(
        self,
        workspace: Path,
        review_id: str,
        *,
        max_diff_chars: int = 50_000,
    ) -> ReviewContext:
        """Pre-fetch PR metadata and bounded diff for automated review turns."""
        meta_raw = await self._run(
            "gh",
            "pr",
            "view",
            str(review_id),
            "--json",
            "number,title,body,headRefName,baseRefName,files,url,mergeable,mergeStateStatus",
            cwd=workspace,
        )
        meta = json.loads(meta_raw or "{}")
        diff = await self._run("gh", "pr", "diff", str(review_id), cwd=workspace)
        base_ref = str(meta.get("baseRefName") or "main")
        if len(diff) > max_diff_chars:
            diff = (
                f"{diff[:max_diff_chars]}\n\n"
                f"... (diff truncated at {max_diff_chars} chars; inspect remaining changes "
                f"via `git diff origin/{base_ref}...HEAD`)"
            )
        files = [
            str(f.get("path"))
            for f in (meta.get("files") or [])
            if isinstance(f, dict) and f.get("path")
        ]
        return {
            "number": int(meta.get("number") or review_id),
            "title": str(meta.get("title") or ""),
            "body": str(meta.get("body") or ""),
            "head_branch": str(meta.get("headRefName") or ""),
            "base_branch": base_ref,
            "url": str(meta.get("url") or ""),
            "files": files,
            "diff": diff,
            "mergeable": str(meta.get("mergeable") or "").strip().upper(),
            "merge_state_status": str(meta.get("mergeStateStatus") or "").strip().upper(),
        }

    async def create_followup_item(
        self,
        workspace: Path,
        *,
        title: str,
        body: str,
        labels: list[str] | None = None,
        excluded_labels: set[str] | None = None,
    ) -> str:
        """Create a non-blocking follow-up GitHub issue, stripping any excluded queue labels."""
        excluded = {lbl.strip().lower() for lbl in (excluded_labels or set()) if lbl.strip()}
        allowed_labels = [
            lbl.strip()
            for lbl in (labels or [])
            if lbl.strip() and lbl.strip().lower() not in excluded
        ]
        cmd = ["gh", "issue", "create", "--title", title, "--body", body]
        for lbl in allowed_labels:
            cmd.extend(["--label", lbl])
        out = await self._run(*cmd, cwd=workspace)
        return out.splitlines()[-1].strip() if out else ""

    async def transition_item(
        self,
        workspace: Path,
        item_id: str,
        remove_tag: str | None,
        add_tag: str | None,
    ) -> None:
        """Swap labels on an issue without failing if the removed label was absent."""
        if remove_tag:
            with contextlib.suppress(TaskProviderError):
                await self._run(
                    "gh",
                    "issue",
                    "edit",
                    str(item_id),
                    "--remove-label",
                    remove_tag,
                    cwd=workspace,
                )
        if add_tag:
            await self._run(
                "gh",
                "issue",
                "edit",
                str(item_id),
                "--add-label",
                add_tag,
                cwd=workspace,
            )

    async def get_review_state(self, workspace: Path, review_id: str) -> str:
        """Return normalized PR state (`open`, `merged`, `closed`, or `unknown`)."""
        out = await self._run(
            "gh",
            "pr",
            "view",
            str(review_id),
            "--json",
            "state",
            cwd=workspace,
        )
        try:
            data = json.loads(out or "{}")
        except json.JSONDecodeError as exc:
            raise TaskProviderError(f"Invalid JSON from gh pr view: {exc}") from exc
        state = str(data.get("state") or "").strip().upper()
        if state == "OPEN":
            return "open"
        if state == "MERGED":
            return "merged"
        if state == "CLOSED":
            return "closed"
        return "unknown"

    async def mark_review_ready(self, workspace: Path, review_id: str) -> None:
        """Mark a draft PR as ready for review (idempotent if already ready)."""
        try:
            await self._run("gh", "pr", "ready", str(review_id), cwd=workspace)
        except TaskProviderError as exc:
            lowered = str(exc).lower()
            if "not a draft" in lowered or "already ready" in lowered:
                return
            raise

    async def _fetch_failed_job_log(self, workspace: Path, url: str) -> str:
        """Fetch and clean a failed GitHub Actions job log by its details URL."""
        match = _GH_JOB_URL_RE.match(url.strip())
        if not match:
            return ""
        owner = match.group("owner")
        repo = match.group("repo")
        run_id = match.group("run_id")
        job_id = match.group("job_id")

        raw = ""
        with contextlib.suppress(TaskProviderError):
            raw = await self._run(
                "gh",
                "api",
                f"repos/{owner}/{repo}/actions/jobs/{job_id}/logs",
                cwd=workspace,
            )
        if not raw.strip():
            with contextlib.suppress(TaskProviderError):
                raw = await self._run(
                    "gh",
                    "run",
                    "view",
                    run_id,
                    "--log-failed",
                    cwd=workspace,
                )
        return _extract_ci_log_excerpt(raw) if raw.strip() else ""

    async def get_review_checks(
        self,
        workspace: Path,
        review_id: str,
        *,
        expected_sha: str = "",
        include_failure_logs: bool = False,
    ) -> CICheckResult:
        """Inspect remote PR checks/status rollup and optionally extract failed job logs."""
        out = await self._run(
            "gh",
            "pr",
            "view",
            str(review_id),
            "--json",
            "statusCheckRollup,headRefOid,mergeable,mergeStateStatus,baseRefName",
            cwd=workspace,
        )
        try:
            data = json.loads(out or "{}")
        except json.JSONDecodeError as exc:
            raise TaskProviderError(f"Invalid JSON from gh pr view: {exc}") from exc

        head_oid = str(data.get("headRefOid") or "").strip()
        mergeable = str(data.get("mergeable") or "").strip().upper()
        merge_state = str(data.get("mergeStateStatus") or "").strip().upper()
        base_ref = str(data.get("baseRefName") or "main").strip() or "main"
        if expected_sha and head_oid and head_oid != expected_sha:
            return CICheckResult(
                status="pending",
                summary=f"Waiting for PR head {head_oid[:8]} to sync to {expected_sha[:8]}",
                base_branch=base_ref,
            )

        rollup = data.get("statusCheckRollup") or []
        checks: list[CICheckItem] = []
        for entry in rollup:
            if not isinstance(entry, dict):
                continue
            typename = str(entry.get("__typename") or "")
            if typename == "CheckRun" or ("conclusion" in entry or "status" in entry):
                run_status = str(entry.get("status") or "").upper()
                conclusion = str(entry.get("conclusion") or "").upper()
                if run_status != "COMPLETED":
                    norm_status = "pending"
                elif conclusion in ("SUCCESS", "NEUTRAL"):
                    norm_status = "pass"
                elif conclusion == "SKIPPED":
                    norm_status = "skipped"
                elif conclusion == "CANCELLED":
                    norm_status = "cancelled"
                else:
                    norm_status = "fail"
                checks.append(
                    CICheckItem(
                        name=str(entry.get("name") or "check"),
                        status=norm_status,
                        workflow=str(entry.get("workflowName") or ""),
                        url=str(entry.get("detailsUrl") or ""),
                        conclusion=conclusion or run_status,
                    )
                )
            elif typename == "StatusContext" or ("context" in entry or "state" in entry):
                state = str(entry.get("state") or "").upper()
                if state in ("PENDING", "EXPECTED", ""):
                    norm_status = "pending"
                elif state == "SUCCESS":
                    norm_status = "pass"
                else:
                    norm_status = "fail"
                checks.append(
                    CICheckItem(
                        name=str(entry.get("context") or "status"),
                        status=norm_status,
                        workflow="",
                        url=str(entry.get("targetUrl") or ""),
                        conclusion=state,
                    )
                )

        if mergeable == "CONFLICTING" or merge_state == "DIRTY":
            conflict_item = CICheckItem(
                name=f"Merge conflict with {base_ref}",
                status="fail",
                workflow="GitHub",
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

        if expected_sha and mergeable == "UNKNOWN":
            return CICheckResult(
                status="pending",
                checks=checks,
                summary="Waiting for GitHub to compute PR mergeability",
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
        cancelled = [c for c in checks if c.status == "cancelled"]
        passed = [c for c in checks if c.status in ("pass", "skipped")]

        if pending:
            summary = f"{len(passed)}/{len(checks)} passed, {len(pending)} pending"
            if failed:
                summary += f", {len(failed)} failed"
            agg_status = "pending"
        elif failed or cancelled:
            problem = failed if failed else cancelled
            names = ", ".join(c.name for c in problem)
            summary = f"{len(problem)} check(s) failed: {names}"
            agg_status = "failed"
        else:
            summary = f"{len(passed)}/{len(checks)} checks passed"
            agg_status = "passed"

        failed_logs = ""
        if include_failure_logs and (failed or cancelled):
            log_targets = (failed if failed else cancelled)[:_MAX_CI_LOG_JOBS]
            sections: list[str] = []
            for check in log_targets:
                if not check.url:
                    continue
                excerpt = await self._fetch_failed_job_log(workspace, check.url)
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

    async def update_review(
        self,
        workspace: Path,
        review_id: str,
        *,
        title: str | None = None,
        body: str | None = None,
    ) -> None:
        """Update title and/or body of an existing pull request."""
        if title is None and body is None:
            return
        cmd = ["gh", "pr", "edit", str(review_id)]
        if title is not None:
            cmd.extend(["--title", title])
        if body is not None:
            cmd.extend(["--body", body])
        await self._run(*cmd, cwd=workspace)

    async def post_comment(
        self, workspace: Path, target_kind: str, target_id: str, body: str
    ) -> None:
        """Post a comment on a pull request or issue."""
        sub = "pr" if target_kind == "pr" else "issue"
        await self._run("gh", sub, "comment", str(target_id), "--body", body, cwd=workspace)

    async def init_tags(
        self, workspace: Path, tags: dict[str, tuple[str, str]]
    ) -> None:
        """Create or update runner labels in the target GitHub repository."""
        for name, (color, desc) in tags.items():
            await self._run(
                "gh",
                "label",
                "create",
                name,
                "--color",
                color,
                "--description",
                desc,
                "--force",
                cwd=workspace,
            )
