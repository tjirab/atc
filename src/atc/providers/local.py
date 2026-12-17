"""Local JSON file task queue (`.atc/tasks.json`) implementation of TaskProvider."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from atc.providers.base import TaskProviderError, WorkItem


class LocalTaskProvider:
    """TaskProvider backed by `<workspace>/.atc/tasks.json`."""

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
                )
        raise TaskProviderError(
            f"Local task #{item_id} not found in {self._queue_file(workspace)}"
        )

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
