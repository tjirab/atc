"""GitHub CLI (`gh`) and git implementation of TaskProvider."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path

from atc.providers.base import TaskProviderError, WorkItem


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
        """Fetch metadata for a specific GitHub issue."""
        out = await self._run(
            "gh",
            "issue",
            "view",
            str(item_id),
            "--json",
            "number,title,url,state",
            cwd=workspace,
        )
        data = json.loads(out)
        return WorkItem(
            id=str(data["number"]),
            title=str(data.get("title") or ""),
            url=str(data.get("url") or ""),
            state=str(data.get("state") or "OPEN"),
        )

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
