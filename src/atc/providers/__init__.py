"""Task provider plugins for atc."""

from atc.providers.base import (
    CICheckItem,
    CICheckResult,
    TaskProvider,
    TaskProviderError,
    WorkItem,
    normalize_issue_ref,
)
from atc.providers.github import GitHubTaskProvider
from atc.providers.jira import JiraTaskProvider
from atc.providers.local import LocalTaskProvider
from atc.providers.registry import TaskProviderRegistry

__all__ = [
    "CICheckItem",
    "CICheckResult",
    "GitHubTaskProvider",
    "JiraTaskProvider",
    "LocalTaskProvider",
    "TaskProvider",
    "TaskProviderError",
    "TaskProviderRegistry",
    "WorkItem",
    "normalize_issue_ref",
]
