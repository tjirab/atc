"""Task provider protocol and normalized WorkItem model."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable


class TaskProviderError(RuntimeError):
    """Raised when a task provider command or API call fails."""


def normalize_issue_ref(value: int | str) -> int | str:
    """Normalize numeric issue IDs to `int` while preserving string keys like `PROJ-123`."""
    if isinstance(value, bool):
        raise ValueError("Invalid issue identifier")
    if isinstance(value, int):
        return value
    cleaned = str(value).strip()
    if cleaned.startswith("#") and cleaned[1:].isdigit():
        cleaned = cleaned[1:]
    if cleaned.isdigit():
        return int(cleaned)
    return cleaned


@dataclass(slots=True)
class WorkItem:
    """Normalized work item (issue, ticket, task) returned by a TaskProvider."""

    id: str
    title: str
    url: str
    state: str = "OPEN"
    body: str = ""
    labels: list[str] = field(default_factory=list)


@dataclass(slots=True)
class CICheckItem:
    """Normalized CI check run or commit status reported for a pull/merge request."""

    name: str
    status: str  # "pass" | "fail" | "pending" | "skipped" | "cancelled"
    workflow: str = ""
    url: str = ""
    conclusion: str = ""
    log_excerpt: str = ""


@dataclass(slots=True)
class CICheckResult:
    """Aggregated CI check outcome for a pull/merge request."""

    status: str  # "passed" | "failed" | "pending" | "none" | "error"
    checks: list[CICheckItem] = field(default_factory=list)
    summary: str = ""
    failed_logs: str = ""
    merge_conflict: bool = False
    base_branch: str = ""


@runtime_checkable
class TaskProvider(Protocol):
    """Plugin interface for issue/PR/task backends (GitHub, Linear, Jira, local, etc.)."""

    name: str
    display_name: str

    async def validate_workspace(self, path: str | Path) -> Path:
        """Resolve and validate the workspace directory for this provider."""
        ...

    async def count_open_reviews(self, workspace: Path) -> int:
        """Return the number of open pull/merge requests authored by the bot/user."""
        ...

    async def list_queued_items(
        self, workspace: Path, queue_filter: str, limit: int = 20
    ) -> list[WorkItem]:
        """List open work items ready for pickup matching `queue_filter`."""
        ...

    async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
        """Fetch metadata for a specific work item."""
        ...

    async def transition_item(
        self,
        workspace: Path,
        item_id: str,
        remove_tag: str | None,
        add_tag: str | None,
    ) -> None:
        """Transition tags/labels on a work item."""
        ...

    async def mark_review_ready(self, workspace: Path, review_id: str) -> None:
        """Promote a draft pull/merge request to ready for human review."""
        ...

    async def post_comment(
        self, workspace: Path, target_kind: str, target_id: str, body: str
    ) -> None:
        """Post a comment on a work item (`issue`) or review (`pr`)."""
        ...

    async def init_tags(
        self, workspace: Path, tags: dict[str, tuple[str, str]]
    ) -> None:
        """Ensure runner tags/labels exist on the provider."""
        ...
