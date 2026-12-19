"""Task provider plugins for atc."""

from atc.providers.base import CICheckItem, CICheckResult, TaskProvider, TaskProviderError, WorkItem
from atc.providers.github import GitHubTaskProvider
from atc.providers.local import LocalTaskProvider
from atc.providers.registry import TaskProviderRegistry

__all__ = [
    "CICheckItem",
    "CICheckResult",
    "GitHubTaskProvider",
    "LocalTaskProvider",
    "TaskProvider",
    "TaskProviderError",
    "TaskProviderRegistry",
    "WorkItem",
]
