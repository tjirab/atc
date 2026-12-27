"""Task provider protocol and normalized WorkItem model."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypedDict, runtime_checkable


class TaskProviderError(RuntimeError):
    """Raised when a task provider command or API call fails."""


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


class ReviewContext(TypedDict, total=False):
    """Normalized pull/merge request metadata and diff passed to automated review turns."""

    number: int
    title: str
    body: str
    head_branch: str
    base_branch: str
    url: str
    files: list[str]
    diff: str
    mergeable: str
    merge_state_status: str


@runtime_checkable
class TaskProvider(Protocol):
    """Plugin interface for issue/PR/task backends (GitHub, Linear, Jira, local, etc.).

    Providers may additionally implement any of the optional ``@runtime_checkable``
    capability protocols defined below: :class:`DraftReviewProvider`,
    :class:`ReviewContextProvider`, :class:`ReviewUpdateProvider`,
    :class:`FollowupItemProvider`, and :class:`CICheckProvider`.
    """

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


@runtime_checkable
class DraftReviewProvider(Protocol):
    """Optional capability for providers that can open draft pull/merge requests."""

    async def create_draft_review(
        self,
        workspace: Path,
        *,
        branch: str,
        base_branch: str,
        title: str,
        body: str,
    ) -> tuple[int, str]:
        """Create a draft review request for `branch` (or reuse an existing open one)."""
        ...


@runtime_checkable
class ReviewContextProvider(Protocol):
    """Optional capability for providers that can pre-fetch review metadata and diffs."""

    async def get_review_context(
        self,
        workspace: Path,
        review_id: str,
        *,
        max_diff_chars: int = 50_000,
    ) -> ReviewContext:
        """Pre-fetch pull/merge request metadata and bounded diff for automated review."""
        ...


@runtime_checkable
class ReviewUpdateProvider(Protocol):
    """Optional capability for providers that can edit an existing review title/body."""

    async def update_review(
        self,
        workspace: Path,
        review_id: str,
        *,
        title: str | None = None,
        body: str | None = None,
    ) -> None:
        """Update the title and/or body of an existing pull/merge request."""
        ...


@runtime_checkable
class FollowupItemProvider(Protocol):
    """Optional capability for providers that can file non-blocking follow-up items."""

    async def create_followup_item(
        self,
        workspace: Path,
        *,
        title: str,
        body: str,
        labels: list[str] | None = None,
        excluded_labels: set[str] | None = None,
    ) -> str:
        """Create a non-blocking follow-up item, stripping any `excluded_labels`."""
        ...


@runtime_checkable
class CICheckProvider(Protocol):
    """Optional capability for providers that expose remote CI check/status rollups."""

    async def get_review_checks(
        self,
        workspace: Path,
        review_id: str,
        *,
        expected_sha: str = "",
        include_failure_logs: bool = False,
    ) -> CICheckResult:
        """Inspect remote CI checks/statuses for a review request."""
        ...
