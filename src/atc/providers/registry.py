"""Registry and entry-point discovery for TaskProvider plugins."""

from __future__ import annotations

from importlib.metadata import entry_points

from atc.providers.azdo import AzureDevOpsTaskProvider
from atc.providers.base import TaskProvider
from atc.providers.github import GitHubTaskProvider
from atc.providers.local import LocalTaskProvider


class TaskProviderRegistry:
    """Discovers and manages registered TaskProvider instances."""

    def __init__(self, *, load_builtins: bool = True, load_entry_points: bool = True) -> None:
        self._providers: dict[str, TaskProvider] = {}
        if load_builtins:
            self.register(GitHubTaskProvider())
            self.register(LocalTaskProvider())
            self.register(AzureDevOpsTaskProvider())
        if load_entry_points:
            self._discover_entry_points()

    def _discover_entry_points(self) -> None:
        for ep in entry_points(group="atc.task_providers"):
            if ep.name in self._providers:
                continue
            cls_or_obj = ep.load()
            provider = cls_or_obj() if callable(cls_or_obj) else cls_or_obj
            self.register(provider)

    def register(self, provider: TaskProvider) -> None:
        """Register a task provider keyed by its `name`."""
        self._providers[provider.name] = provider

    def get(self, name: str) -> TaskProvider:
        """Return a registered provider by name or raise KeyError."""
        if name not in self._providers:
            available = sorted(self._providers)
            raise KeyError(f"Unknown task provider '{name}' (available: {available})")
        return self._providers[name]

    def list_providers(self) -> list[dict[str, str]]:
        """Return metadata dicts for all registered task providers."""
        return [
            {"name": p.name, "display_name": p.display_name}
            for p in self._providers.values()
        ]
