"""Local JSON file task queue (`.atc/tasks.json`) implementation of TaskProvider."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from atc.providers.base import ReviewContext, TaskProviderError, WorkItem


class LocalTaskProvider:
    """TaskProvider backed by `<workspace>/.atc/tasks.json`.

    Implements :class:`TaskProvider`, :class:`DraftReviewProvider`,
    :class:`ReviewContextProvider`, :class:`ReviewUpdateProvider`, and
    :class:`FollowupItemProvider`. Intentionally omits :class:`CICheckProvider`.
    """

    name = "local"
    display_name = "Local File Queue (.atc/tasks.json)"

    def _queue_file(self, workspace: Path) -> Path:
        return workspace / ".atc" / "tasks.json"

    def _load(self, workspace: Path) -> dict[str, Any]:
        qfile = self._queue_file(workspace)
        if not qfile.is_file():
            return {"tasks": []}
        try:
            data = json.loads(qfile.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise TaskProviderError(f"Invalid JSON in {qfile}: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("tasks"), list):
            raise TaskProviderError(f"Expected {{'tasks': [...]}} in {qfile}")
        return data

    def _save(self, workspace: Path, data: dict[str, Any]) -> None:
        qfile = self._queue_file(workspace)
        qfile.parent.mkdir(parents=True, exist_ok=True)
        tmp = qfile.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(qfile)

    async def validate_workspace(self, path: str | Path) -> Path:
        target = Path(path).expanduser().resolve()
        if not target.is_dir():
            raise TaskProviderError(f"Directory does not exist: {target}")
        return target

    async def count_open_reviews(self, workspace: Path) -> int:
        data = self._load(workspace)
        count = 0
        for item in data["tasks"]:
            labels = item.get("labels") or []
            if str(item.get("state") or "OPEN").upper() == "OPEN" and "auto-pr-open" in labels:
                count += 1
        return count

    async def list_queued_items(
        self, workspace: Path, queue_filter: str, limit: int = 20
    ) -> list[WorkItem]:
        data = self._load(workspace)
        items: list[WorkItem] = []
        for entry in data["tasks"]:
            state = str(entry.get("state") or "OPEN").upper()
            labels = entry.get("labels") or []
            if state == "OPEN" and queue_filter in labels:
                items.append(
                    WorkItem(
                        id=str(entry["id"]),
                        title=str(entry.get("title") or ""),
                        url=str(entry.get("url") or ""),
                        state=state,
                    )
                )
                if len(items) >= limit:
                    break
        return items

    async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
        data = self._load(workspace)
        for entry in data["tasks"]:
            if str(entry.get("id")) == str(item_id):
                return WorkItem(
                    id=str(entry["id"]),
                    title=str(entry.get("title") or ""),
                    url=str(entry.get("url") or ""),
                    state=str(entry.get("state") or "OPEN"),
                    body=str(entry.get("body") or ""),
                    labels=[str(x) for x in (entry.get("labels") or [])],
                )
        raise TaskProviderError(
            f"Local task #{item_id} not found in {self._queue_file(workspace)}"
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
        """Record a local draft review entry in `.atc/tasks.json`."""
        data = self._load(workspace)
        tasks = data["tasks"]
        for entry in tasks:
            if entry.get("branch") == branch and int(entry.get("pr_number") or 0) > 0:
                return int(entry["pr_number"]), str(entry.get("pr_url") or "")
        next_num = max((int(entry.get("pr_number") or 0) for entry in tasks), default=0) + 1
        pr_url = f"local://pr/{next_num}"
        tasks.append(
            {
                "id": f"pr-{next_num}",
                "pr_number": next_num,
                "pr_url": pr_url,
                "branch": branch,
                "base_branch": base_branch,
                "title": title,
                "body": body,
                "pr_ready": False,
                "state": "OPEN",
                "labels": [],
            }
        )
        self._save(workspace, data)
        return next_num, pr_url

    async def get_review_context(
        self,
        workspace: Path,
        review_id: str,
        *,
        max_diff_chars: int = 50_000,
    ) -> ReviewContext:
        """Return stored local PR metadata for review turns."""
        data = self._load(workspace)
        for entry in data["tasks"]:
            if str(entry.get("pr_number")) == str(review_id) or str(entry.get("id")) == str(
                review_id
            ):
                return {
                    "number": int(entry.get("pr_number") or 0),
                    "title": str(entry.get("title") or ""),
                    "body": str(entry.get("body") or ""),
                    "head_branch": str(entry.get("branch") or ""),
                    "base_branch": str(entry.get("base_branch") or "main"),
                    "url": str(entry.get("pr_url") or ""),
                    "files": [],
                    "diff": str(entry.get("diff") or "")[:max_diff_chars],
                    "mergeable": str(entry.get("mergeable") or "").strip().upper(),
                    "merge_state_status": str(
                        entry.get("merge_state_status") or ""
                    ).strip().upper(),
                }
        return {}

    async def create_followup_item(
        self,
        workspace: Path,
        *,
        title: str,
        body: str,
        labels: list[str] | None = None,
        excluded_labels: set[str] | None = None,
    ) -> str:
        """Append a non-blocking follow-up task to `.atc/tasks.json`."""
        excluded = {lbl.strip().lower() for lbl in (excluded_labels or set()) if lbl.strip()}
        allowed_labels = [
            lbl.strip()
            for lbl in (labels or [])
            if lbl.strip() and lbl.strip().lower() not in excluded
        ]
        data = self._load(workspace)
        numeric_ids = [int(e["id"]) for e in data["tasks"] if str(e.get("id", "")).isdigit()]
        next_id = max(numeric_ids, default=0) + 1
        url = f"local://issue/{next_id}"
        data["tasks"].append(
            {
                "id": str(next_id),
                "title": title,
                "body": body,
                "url": url,
                "state": "OPEN",
                "labels": allowed_labels,
            }
        )
        self._save(workspace, data)
        return url

    async def transition_item(
        self,
        workspace: Path,
        item_id: str,
        remove_tag: str | None,
        add_tag: str | None,
    ) -> None:
        data = self._load(workspace)
        for entry in data["tasks"]:
            if str(entry.get("id")) == str(item_id):
                labels = [str(x) for x in (entry.get("labels") or [])]
                if remove_tag and remove_tag in labels:
                    labels.remove(remove_tag)
                if add_tag and add_tag not in labels:
                    labels.append(add_tag)
                entry["labels"] = labels
                self._save(workspace, data)
                return
        raise TaskProviderError(f"Local task #{item_id} not found")

    @staticmethod
    def _find_review_entry(
        tasks: list[dict[str, Any]], review_id: str
    ) -> dict[str, Any] | None:
        rid = str(review_id)
        pr_id = f"pr-{rid}"
        for entry in tasks:
            pr_num = entry.get("pr_number")
            if (pr_num is not None and str(pr_num) == rid) or str(entry.get("id")) == pr_id:
                return entry
        for entry in tasks:
            if str(entry.get("id")) == rid:
                return entry
        return None

    async def get_review_state(self, workspace: Path, review_id: str) -> str:
        """Return normalized local PR state (`open`, `merged`, `closed`, or `unknown`)."""
        data = self._load(workspace)
        entry = self._find_review_entry(data["tasks"], review_id)
        if entry is None:
            return "unknown"
        state = str(entry.get("state") or "").strip().upper()
        if state == "OPEN":
            return "open"
        if state == "MERGED":
            return "merged"
        if state == "CLOSED":
            return "closed"
        return "unknown"

    async def mark_review_ready(self, workspace: Path, review_id: str) -> None:
        data = self._load(workspace)
        changed = False
        for entry in data["tasks"]:
            if str(entry.get("id")) == str(review_id) or str(entry.get("pr_number")) == str(
                review_id
            ):
                entry["pr_ready"] = True
                changed = True
                break
        if changed:
            self._save(workspace, data)

    async def update_review(
        self,
        workspace: Path,
        review_id: str,
        *,
        title: str | None = None,
        body: str | None = None,
    ) -> None:
        """Update title and/or body of a stored local review entry."""
        if title is None and body is None:
            return
        data = self._load(workspace)
        changed = False
        for entry in data["tasks"]:
            if str(entry.get("id")) == str(review_id) or str(entry.get("pr_number")) == str(
                review_id
            ):
                if title is not None:
                    entry["title"] = title
                    changed = True
                if body is not None:
                    entry["body"] = body
                    changed = True
                break
        if changed:
            self._save(workspace, data)

    async def post_comment(
        self, workspace: Path, target_kind: str, target_id: str, body: str
    ) -> None:
        data = self._load(workspace)
        for entry in data["tasks"]:
            if str(entry.get("id")) == str(target_id) or str(entry.get("pr_number")) == str(
                target_id
            ):
                comments = entry.setdefault("comments", [])
                if isinstance(comments, list):
                    comments.append({"target_kind": target_kind, "body": body})
                self._save(workspace, data)
                return

    async def init_tags(
        self, workspace: Path, tags: dict[str, tuple[str, str]]
    ) -> None:
        qfile = self._queue_file(workspace)
        if not qfile.is_file():
            self._save(workspace, {"tasks": []})
