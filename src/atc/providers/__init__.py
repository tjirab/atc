"""Task provider plugins for atc."""

from atc.providers.base import TaskProvider, TaskProviderError, WorkItem
from atc.providers.github import GitHubTaskProvider
from atc.providers.local import LocalTaskProvider
from atc.providers.registry import TaskProviderRegistry

__all__ = [
    "GitHubTaskProvider",
    "LocalTaskProvider",
    "TaskProvider",
    "TaskProviderError",
    "TaskProviderRegistry",
    "WorkItem",
]
