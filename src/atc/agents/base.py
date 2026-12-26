"""Agent provider protocol, quota models, and turn request/result types."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import re
import signal
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from atc.sandbox import SandboxConfig

EventCallback = Callable[[dict[str, Any]], Awaitable[None]]

_DURATION_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h)", re.IGNORECASE)
_DURATION_MULTIPLIERS: dict[str, float] = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)


@dataclass(slots=True)
class QuotaBucket:
    """Single quota window (5h or weekly) inside a model group."""

    id: str
    name: str
    window: str
    remaining_fraction: float
    reset_time: str | None = None

    @property
    def remaining_pct(self) -> int:
        """Integer percentage remaining (0..100)."""
        return max(0, min(100, math.floor(self.remaining_fraction * 100)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "window": self.window,
            "remaining_fraction": self.remaining_fraction,
            "remaining_pct": self.remaining_pct,
            "reset_time": self.reset_time,
        }


@dataclass(slots=True)
class QuotaGroup:
    """Model quota group reported by an agent provider."""

    name: str
    description: str
    buckets: list[QuotaBucket] = field(default_factory=list)

    def bucket(self, window: str) -> QuotaBucket | None:
        for b in self.buckets:
            if b.window == window:
                return b
        return None

    def to_dict(self) -> dict[str, Any]:
        weekly = self.bucket("weekly")
        five_h = self.bucket("5h")
        return {
            "name": self.name,
            "description": self.description,
            "weekly": weekly.to_dict() if weekly else None,
            "five_h": five_h.to_dict() if five_h else None,
        }


@dataclass(slots=True)
class QuotaReport:
    """Parsed quota report across all groups plus the selected target group."""

    selected_group: str
    groups: list[QuotaGroup]
    fetched_at: str

    def target(self) -> QuotaGroup | None:
        for g in self.groups:
            if g.name == self.selected_group:
                return g
        return None

    @property
    def five_h_pct(self) -> int:
        grp = self.target()
        bucket = grp.bucket("5h") if grp else None
        return bucket.remaining_pct if bucket else 0

    @property
    def five_h_reset(self) -> str | None:
        grp = self.target()
        bucket = grp.bucket("5h") if grp else None
        return bucket.reset_time if bucket else None

    @property
    def weekly_pct(self) -> int:
        grp = self.target()
        bucket = grp.bucket("weekly") if grp else None
        return bucket.remaining_pct if bucket else 0

    @property
    def weekly_reset(self) -> str | None:
        grp = self.target()
        bucket = grp.bucket("weekly") if grp else None
        return bucket.reset_time if bucket else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_group": self.selected_group,
            "fetched_at": self.fetched_at,
            "five_h_pct": self.five_h_pct,
            "five_h_reset": self.five_h_reset,
            "weekly_pct": self.weekly_pct,
            "weekly_reset": self.weekly_reset,
            "groups": [g.to_dict() for g in self.groups],
        }


@dataclass(slots=True)
class TokenUsage:
    """Token breakdown reported by an agent turn."""

    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cache_read_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TokenUsage:
        if not isinstance(data, dict):
            return cls()
        return cls(
            input_tokens=int(data.get("input_tokens") or 0),
            output_tokens=int(data.get("output_tokens") or 0),
            thinking_tokens=int(data.get("thinking_tokens") or 0),
            cache_read_tokens=int(data.get("cache_read_tokens") or 0),
            total_tokens=int(data.get("total_tokens") or 0),
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(slots=True)
class AgentTurnRequest:
    """Normalized inputs for running a single agent turn."""

    workdir: Path
    prompt: str
    schema_path: Path | None
    timeout: str
    mode: str = "auto"
    model: str = ""
    effort: str = ""
    resume_conv_id: str = ""
    skip_permissions: bool = False
    add_dirs: list[Path] = field(default_factory=list)
    sandbox: SandboxConfig | None = None


@dataclass(slots=True)
class AgentTurnResult:
    """Normalized outcome of a single agent turn."""

    status: str
    conversation_id: str
    structured_output: dict[str, Any] | None
    response_text: str
    usage: TokenUsage
    duration_seconds: float
    num_turns: int
    error: str = ""
    is_quota_error: bool = False
    return_code: int = 0
    stderr: str = ""


def seconds_until_reset(reset_time: str | None, *, now: datetime | None = None) -> int:
    """Return non-negative seconds until an ISO-8601 UTC reset timestamp."""
    if not reset_time:
        return 300
    current = now or datetime.now(UTC)
    target = datetime.fromisoformat(reset_time.replace("Z", "+00:00"))
    delta = int((target - current).total_seconds())
    return max(0, delta)


def parse_timeout_seconds(timeout: str) -> float | None:
    """Parse a duration string (e.g. '30m', '1h30m', '90') into positive seconds."""
    raw = (timeout or "").strip()
    if not raw:
        return None
    try:
        numeric = float(raw)
    except ValueError:
        numeric = -1.0
    else:
        return numeric if numeric > 0 else None

    total = 0.0
    pos = 0
    for match in _DURATION_TOKEN_RE.finditer(raw):
        if match.start() != pos:
            return None
        amount = float(match.group(1))
        unit = match.group(2).lower()
        total += amount * _DURATION_MULTIPLIERS[unit]
        pos = match.end()
    if pos != len(raw) or total <= 0:
        return None
    return total


def _first_int(data: dict[str, Any], keys: tuple[str, ...]) -> int:
    for key in keys:
        if key in data and data[key] is not None:
            return int(data[key] or 0)
    return 0


def parse_token_usage(raw: dict[str, Any] | None) -> TokenUsage:
    """Normalize snake_case and camelCase token usage dicts into TokenUsage."""
    if not isinstance(raw, dict):
        return TokenUsage()
    input_tokens = _first_int(
        raw, ("input_tokens", "inputTokens", "prompt_tokens", "promptTokens")
    )
    output_tokens = _first_int(
        raw, ("output_tokens", "outputTokens", "completion_tokens", "completionTokens")
    )
    thinking_tokens = _first_int(
        raw, ("thinking_tokens", "thinkingTokens", "reasoning_tokens", "reasoningTokens")
    )
    cache_read_tokens = _first_int(
        raw,
        (
            "cache_read_tokens",
            "cache_read_input_tokens",
            "cached_input_tokens",
            "cacheReadTokens",
            "cachedInputTokens",
        ),
    )
    total_tokens = _first_int(raw, ("total_tokens", "totalTokens"))
    if total_tokens == 0:
        total_tokens = input_tokens + output_tokens
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thinking_tokens=thinking_tokens,
        cache_read_tokens=cache_read_tokens,
        total_tokens=total_tokens,
    )


def extract_json_from_text(text: str) -> dict[str, Any] | None:
    """Extract a JSON object from raw text or the last fenced JSON markdown block."""
    stripped = (text or "").strip()
    if not stripped:
        return None
    with contextlib.suppress(json.JSONDecodeError):
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    for block in reversed(_FENCED_JSON_RE.findall(stripped)):
        with contextlib.suppress(json.JSONDecodeError):
            parsed = json.loads(block.strip())
            if isinstance(parsed, dict):
                return parsed
    return None


def subprocess_session_kwargs() -> dict[str, Any]:
    """Return platform-safe kwargs for isolating child process groups on POSIX."""
    return {"start_new_session": True} if os.name != "nt" else {}


async def terminate_process_group(proc: asyncio.subprocess.Process) -> None:
    """Terminate an agent subprocess (and its POSIX process group) gracefully."""
    if proc.returncode is not None:
        return
    if os.name != "nt" and hasattr(os, "killpg"):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
    else:
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except TimeoutError:
        if os.name != "nt" and hasattr(os, "killpg"):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
        else:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()


@runtime_checkable
class AgentProvider(Protocol):
    """Plugin interface for coding/review agent backends (agy, claude, codex, etc.)."""

    name: str
    display_name: str

    def is_available(self) -> bool:
        """Return True if the underlying CLI or SDK for this agent is installed."""
        ...

    async def list_models(self) -> list[dict[str, str]]:
        """Return available models as `[{'id': ..., 'label': ...}]`."""
        ...

    async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
        """Return current quota report, or None if this agent does not expose quota APIs."""
        ...

    async def run_turn(
        self,
        request: AgentTurnRequest,
        on_event: EventCallback | None = None,
    ) -> AgentTurnResult:
        """Execute one turn against the agent backend and return structured results."""
        ...
