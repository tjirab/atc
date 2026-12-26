"""Cursor CLI (`cursor-agent` / `agent`) implementation of AgentProvider."""

from __future__ import annotations

import asyncio
import contextlib
import re
import shutil
from typing import Any

from atc.agents.agy import extract_structured_output, is_quota_error_text, parse_stream_event
from atc.agents.base import (
    AgentTurnRequest,
    AgentTurnResult,
    EventCallback,
    QuotaReport,
    TokenUsage,
    extract_json_from_text,
    parse_timeout_seconds,
    parse_token_usage,
    subprocess_session_kwargs,
    terminate_process_group,
)

CURSOR_MODELS: list[dict[str, str]] = [
    {"id": "auto", "label": "Cursor Auto"},
    {"id": "composer-1", "label": "Cursor Composer 1"},
    {"id": "sonnet-4.5", "label": "Claude Sonnet 4.5 (via Cursor)"},
    {"id": "opus-4.5", "label": "Claude Opus 4.5 (via Cursor)"},
    {"id": "gpt-5", "label": "OpenAI GPT-5 (via Cursor)"},
]

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_CURSOR_DASH_MODEL_RE = re.compile(r"^([a-z0-9][a-z0-9._:/-]*)\s+-\s+(.+)$", re.IGNORECASE)
_CURSOR_COL_MODEL_RE = re.compile(r"^([a-z0-9][a-z0-9._:/-]*)(?:\t|\s{2,})(.+)$", re.IGNORECASE)
_MODEL_DISCOVERY_TIMEOUT_SEC = 15.0
_EXECUTABLES: tuple[str, ...] = ("cursor-agent", "agent")


def resolve_cursor_executable() -> str | None:
    """Return the first installed Cursor CLI binary name, or None."""
    for exe in _EXECUTABLES:
        if shutil.which(exe) is not None:
            return exe
    return None


def parse_cursor_models_output(raw: str) -> list[dict[str, str]]:
    """Parse `cursor-agent --list-models` stdout into unique `{'id', 'label'}` entries."""
    models: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw_line in raw.splitlines():
        no_ansi = _ANSI_ESCAPE_RE.sub("", raw_line)
        cleaned = no_ansi.split("\r")[-1].strip()
        if not cleaned:
            continue
        lower = cleaned.lower()
        if cleaned.endswith(":") or lower.startswith(("available ", "tip:")):
            continue
        match = _CURSOR_DASH_MODEL_RE.match(cleaned) or _CURSOR_COL_MODEL_RE.match(cleaned)
        if not match:
            continue
        model_id = match.group(1).strip()
        label = match.group(2).strip()
        if model_id not in seen:
            seen.add(model_id)
            models.append({"id": model_id, "label": label})
    return models


def _extract_assistant_text(ev: dict[str, Any]) -> str:
    """Extract text content from a Cursor `assistant` stream event."""
    msg = ev.get("message")
    if isinstance(msg, dict):
        content = msg.get("content")
        if isinstance(content, list):
            parts = [
                str(block.get("text") or "")
                for block in content
                if isinstance(block, dict) and block.get("type") == "text" and block.get("text")
            ]
            if parts:
                return "".join(parts)
    text = ev.get("text")
    return str(text) if text else ""


def _parse_duration_seconds(payload: dict[str, Any], wall_duration: float) -> float:
    if payload.get("duration_ms") is not None:
        return float(payload["duration_ms"]) / 1000.0
    if payload.get("duration_seconds") is not None:
        return float(payload["duration_seconds"])
    return wall_duration


class CursorAgentProvider:
    """AgentProvider wrapping Cursor CLI (`cursor-agent -p --output-format stream-json`)."""

    name = "cursor"
    display_name = "Cursor CLI (cursor-agent)"
    experimental: bool = True

    def is_available(self) -> bool:
        return resolve_cursor_executable() is not None

    async def list_models(self) -> list[dict[str, str]]:
        """Query `<exe> --list-models`, falling back to `CURSOR_MODELS` on failure."""
        exe = resolve_cursor_executable()
        if exe is None:
            return list(CURSOR_MODELS)
        try:
            proc = await asyncio.create_subprocess_exec(
                exe,
                "--list-models",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **subprocess_session_kwargs(),
            )
        except OSError:
            return list(CURSOR_MODELS)
        try:
            stdout_b, _stderr_b = await asyncio.wait_for(
                proc.communicate(),
                timeout=_MODEL_DISCOVERY_TIMEOUT_SEC,
            )
        except TimeoutError:
            await terminate_process_group(proc)
            return list(CURSOR_MODELS)
        except asyncio.CancelledError:
            await terminate_process_group(proc)
            raise
        if proc.returncode != 0:
            return list(CURSOR_MODELS)
        parsed = parse_cursor_models_output(stdout_b.decode("utf-8", errors="replace"))
        return parsed if parsed else list(CURSOR_MODELS)

    async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
        return None

    def build_command(
        self,
        request: AgentTurnRequest,
        executable: str | None = None,
    ) -> list[str]:
        """Build the argument array for invoking the Cursor CLI headlessly."""
        exe = executable or resolve_cursor_executable() or "cursor-agent"
        cmd = [exe, "-p", "--output-format", "stream-json", "--trust"]
        if request.model:
            cmd.extend(["--model", request.model])
        if request.resume_conv_id:
            cmd.extend(["--resume", request.resume_conv_id])
        if request.mode == "plan":
            cmd.extend(["--mode", "plan"])
        if request.skip_permissions:
            cmd.append("--force")

        prompt = request.prompt
        if request.schema_path is not None:
            schema_json = request.schema_path.read_text(encoding="utf-8").strip()
            prompt = (
                f"{prompt}\n\n"
                "Respond with ONLY a valid JSON object matching this schema:\n"
                f"{schema_json}"
            )
        cmd.append(prompt)
        return cmd

    async def run_turn(
        self,
        request: AgentTurnRequest,
        on_event: EventCallback | None = None,
    ) -> AgentTurnResult:
        """Execute a headless Cursor CLI turn and parse NDJSON streaming output."""
        cmd = self.build_command(request)
        exe = cmd[0]
        timeout_sec = parse_timeout_seconds(request.timeout)
        mono_start = asyncio.get_running_loop().time()

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(request.workdir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=10 * 1024 * 1024,
            **subprocess_session_kwargs(),
        )

        session_id = request.resume_conv_id
        emitted_init = False
        assistant_chunks: list[str] = []
        result_obj: dict[str, Any] | None = None
        usage = TokenUsage()
        error_event_msg = ""
        stderr_chunks: list[str] = []

        async def drain_stderr() -> None:
            assert proc.stderr is not None
            while True:
                chunk = await proc.stderr.read(8192)
                if not chunk:
                    break
                stderr_chunks.append(chunk.decode("utf-8", errors="replace"))

        async def read_stdout() -> int:
            nonlocal session_id, emitted_init, result_obj, usage, error_event_msg
            assert proc.stdout is not None
            while True:
                raw_line = await proc.stdout.readline()
                if not raw_line:
                    break
                ev = parse_stream_event(raw_line.decode("utf-8", errors="replace"))
                if not ev:
                    continue

                ev_session = str(ev.get("session_id") or ev.get("conversation_id") or "")
                if ev_session:
                    session_id = ev_session
                if session_id and not emitted_init and on_event:
                    emitted_init = True
                    await on_event({"event": "init", "conversation_id": session_id})

                ev_type = str(ev.get("type") or "")
                if ev_type == "assistant":
                    text = _extract_assistant_text(ev)
                    if text:
                        assistant_chunks.append(text)
                elif ev_type == "result":
                    result_obj = ev
                    if isinstance(ev.get("usage"), dict):
                        usage = parse_token_usage(ev["usage"])
                elif ev_type == "error":
                    error_event_msg = str(
                        ev.get("error") or ev.get("message") or f"{exe} emitted an error event"
                    )
            return await proc.wait()

        stderr_task = asyncio.create_task(drain_stderr())
        try:
            if timeout_sec is not None:
                rc = await asyncio.wait_for(read_stdout(), timeout=timeout_sec)
            else:
                rc = await read_stdout()
            await stderr_task
        except TimeoutError:
            await terminate_process_group(proc)
            stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await stderr_task
            stderr_text = "".join(stderr_chunks).strip()
            wall_duration = round(max(0.0, asyncio.get_running_loop().time() - mono_start), 3)
            return AgentTurnResult(
                status="ERROR",
                conversation_id=session_id,
                structured_output=None,
                response_text="".join(assistant_chunks),
                usage=usage,
                duration_seconds=wall_duration,
                num_turns=1,
                error=f"{exe} timed out after {request.timeout}",
                is_quota_error=is_quota_error_text(stderr_text),
                return_code=124,
                stderr=stderr_text,
            )
        except asyncio.CancelledError:
            await terminate_process_group(proc)
            stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await stderr_task
            raise

        stderr_text = "".join(stderr_chunks).strip()
        wall_duration = round(max(0.0, asyncio.get_running_loop().time() - mono_start), 3)

        payload = result_obj or {}
        response_text = str(
            payload.get("result")
            or payload.get("response")
            or "".join(assistant_chunks)
        )
        structured = extract_structured_output(
            {
                "structured_output": payload.get("structured_output"),
                "response": response_text,
            }
        )
        if structured is None:
            structured = extract_json_from_text(response_text)

        is_error = (
            bool(payload.get("is_error"))
            or payload.get("subtype") == "error"
            or bool(error_event_msg)
            or rc != 0
        )
        error_msg = ""
        if is_error:
            error_msg = str(
                error_event_msg
                or payload.get("result")
                or payload.get("error")
                or stderr_text
                or f"{exe} exited with code {rc}"
            )

        if on_event:
            await on_event(
                {
                    "event": "result",
                    "result": {"conversation_id": session_id, "usage": usage.to_dict()},
                }
            )

        return AgentTurnResult(
            status="ERROR" if is_error else "SUCCESS",
            conversation_id=session_id,
            structured_output=structured,
            response_text=response_text,
            usage=usage,
            duration_seconds=_parse_duration_seconds(payload, wall_duration),
            num_turns=int(payload.get("num_turns") or 1),
            error=error_msg,
            is_quota_error=is_quota_error_text(f"{error_msg}\n{stderr_text}"),
            return_code=rc,
            stderr=stderr_text,
        )
