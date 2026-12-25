"""Agent provider plugins for atc."""

from atc.agents.agy import AgyAgentProvider
from atc.agents.base import (
    AgentProvider,
    AgentTurnRequest,
    AgentTurnResult,
    EventCallback,
    QuotaBucket,
    QuotaGroup,
    QuotaReport,
    TokenUsage,
    parse_timeout_seconds,
    seconds_until_reset,
)
from atc.agents.claude import ClaudeCodeAgentProvider
from atc.agents.codex import CodexAgentProvider
from atc.agents.registry import AgentRegistry

__all__ = [
    "AgentProvider",
    "AgentRegistry",
    "AgentTurnRequest",
    "AgentTurnResult",
    "AgyAgentProvider",
    "ClaudeCodeAgentProvider",
    "CodexAgentProvider",
    "EventCallback",
    "QuotaBucket",
    "QuotaGroup",
    "QuotaReport",
    "TokenUsage",
    "parse_timeout_seconds",
    "seconds_until_reset",
]
