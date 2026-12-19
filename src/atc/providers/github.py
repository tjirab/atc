"""GitHub CLI (`gh`) and git implementation of TaskProvider."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from pathlib import Path
from typing import Any

from atc.providers.base import TaskProviderError, WorkItem

_PR_URL_RE = re.compile(r"https?://\S+/pull/(\d+)")


class GitHubTaskProvider:
    """TaskProvider backed by local `git` and GitHub CLI (`gh`)."""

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
    ) -> dict[str, Any]:
        """Pre-fetch PR metadata and bounded diff for automated review turns."""
        meta_raw = await self._run(
            "gh",
            "pr",
            "view",
            str(review_id),
            "--json",
            "number,title,body,headRefName,baseRefName,files,url",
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

    async def mark_review_ready(self, workspace: Path, review_id: str) -> None:
        """Mark a draft PR as ready for review."""
        await self._run("gh", "pr", "ready", str(review_id), cwd=workspace)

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
