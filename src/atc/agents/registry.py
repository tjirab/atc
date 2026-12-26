"""Registry and entry-point discovery for AgentProvider plugins."""

from __future__ import annotations

from importlib.metadata import entry_points
from typing import Any

from atc.agents.agy import AgyAgentProvider
from atc.agents.base import AgentProvider
from atc.agents.claude import ClaudeCodeAgentProvider
from atc.agents.codex import CodexAgentProvider
from atc.agents.cursor import CursorAgentProvider
from atc.agents.grok import GrokAgentProvider


class AgentRegistry:
    """Discovers and manages registered AgentProvider instances."""

    def __init__(self, *, load_builtins: bool = True, load_entry_points: bool = True) -> None:
        self._providers: dict[str, AgentProvider] = {}
        if load_builtins:
            self.register(AgyAgentProvider())
            self.register(ClaudeCodeAgentProvider())
            self.register(CodexAgentProvider())
            self.register(CursorAgentProvider())
            self.register(GrokAgentProvider())
        if load_entry_points:
            self._discover_entry_points()

    def _discover_entry_points(self) -> None:
        for ep in entry_points(group="atc.agents"):
            if ep.name in self._providers:
                continue
            cls_or_obj = ep.load()
            provider = cls_or_obj() if callable(cls_or_obj) else cls_or_obj
            self.register(provider)

    def register(self, provider: AgentProvider) -> None:
        """Register an agent provider keyed by its `name`."""
        self._providers[provider.name] = provider

    def get(self, name: str) -> AgentProvider:
        """Return a registered provider by name or raise KeyError."""
        if name not in self._providers:
            available = sorted(self._providers)
            raise KeyError(f"Unknown agent provider '{name}' (available: {available})")
        return self._providers[name]

    def list_providers(self) -> list[dict[str, Any]]:
        """Return metadata dicts for all registered agent providers."""
        return [
            {
                "name": p.name,
                "display_name": p.display_name,
                "available": p.is_available(),
                "experimental": bool(getattr(p, "experimental", False)),
            }
            for p in self._providers.values()
        ]
