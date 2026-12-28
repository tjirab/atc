"""In-memory SSE event bus, conflict errors, and lightweight event helpers."""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import subprocess
import sys
from collections import deque
from datetime import UTC, datetime
from typing import Any


def utc_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format (`YYYY-MM-DDTHH:MM:SZ`)."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def extract_step_label(step: dict[str, Any]) -> str:
    """Extract a concise single-line label (command, file path, query) from a step_update."""
    tool_name = str(step.get("tool_name") or step.get("tool") or "")
    tool_info = step.get("tool_info")
    params = tool_info.get("parameters") if isinstance(tool_info, dict) else None
    raw = ""
    if (
        tool_name == "update_steps"
        and isinstance(params, dict)
        and isinstance(params.get("steps"), list)
    ):
        steps = params["steps"]
        done = sum(1 for item in steps if isinstance(item, dict) and item.get("status") == "done")
        return f"update_steps ({done}/{len(steps)} done)"[:160]
    if isinstance(params, dict):
        for key in (
            "CommandLine",
            "command",
            "Path",
            "TargetFile",
            "AbsolutePath",
            "DirectoryPath",
            "Query",
            "query",
            "Pattern",
            "pattern",
        ):
            val = params.get(key)
            if isinstance(val, str) and val.strip():
                raw = val.strip()
                if key in ("Path", "TargetFile", "AbsolutePath"):
                    start_line = params.get("StartLine")
                    end_line = params.get("EndLine")
                    if start_line is not None and end_line is not None:
                        raw = f"{raw}#L{start_line}-{end_line}"
                    elif start_line is not None:
                        raw = f"{raw}#L{start_line}"
                    elif end_line is not None:
                        raw = f"{raw}#L1-{end_line}"
                break
    if not raw:
        raw = str(tool_name or step.get("step_type") or "")
    single_line = " ".join(raw.split())
    return single_line[:160]


def send_desktop_notification(title: str, body: str) -> None:
    """Best-effort desktop notification on macOS (osascript) or Linux (notify-send)."""
    try:
        if sys.platform == "darwin" and shutil.which("osascript"):
            script = f"display notification {json.dumps(body)} with title {json.dumps(title)}"
            subprocess.run(
                ["osascript", "-e", script],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
        elif sys.platform.startswith("linux") and shutil.which("notify-send"):
            subprocess.run(
                ["notify-send", title, body],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
    except Exception:
        pass


class EventBus:
    """In-memory pub/sub for SSE clients plus a ring buffer of recent activity events."""

    def __init__(self, max_history: int = 100) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._history: deque[dict[str, Any]] = deque(maxlen=max_history)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=200)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(queue)

    def has_subscribers(self) -> bool:
        return bool(self._subscribers)

    def history(self) -> list[dict[str, Any]]:
        return list(self._history)

    def publish(self, event_type: str, data: dict[str, Any], *, record: bool = False) -> None:
        payload = {"type": event_type, "ts": utc_iso(), **data}
        if record:
            self._history.append(payload)
        for queue in list(self._subscribers):
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(payload)


class CoordinatorConflictError(RuntimeError):
    """Raised when an operation conflicts with an active task or busy coordinator."""
