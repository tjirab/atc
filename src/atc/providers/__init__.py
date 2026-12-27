"""Task provider plugins for atc."""

from atc.providers.azdo import AzureDevOpsTaskProvider
from atc.providers.base import (
    CICheckItem,
    CICheckProvider,
    CICheckResult,
    DraftReviewProvider,
    FollowupItemProvider,
    ReviewContext,
    ReviewContextProvider,
    ReviewUpdateProvider,
    TaskProvider,
    TaskProviderError,
    WorkItem,
)
from atc.providers.github import GitHubTaskProvider
from atc.providers.local import LocalTaskProvider
from atc.providers.registry import TaskProviderRegistry

__all__ = [
    "AzureDevOpsTaskProvider",
    "CICheckItem",
    "CICheckProvider",
    "CICheckResult",
    "DraftReviewProvider",
    "FollowupItemProvider",
    "GitHubTaskProvider",
    "LocalTaskProvider",
    "ReviewContext",
    "ReviewContextProvider",
    "ReviewUpdateProvider",
    "TaskProvider",
    "TaskProviderError",
    "TaskProviderRegistry",
    "WorkItem",
]
