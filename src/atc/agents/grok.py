"""xAI Grok CLI (`grok` / `grok-cli`) implementation of AgentProvider."""

from __future__ import annotations

import asyncio
import contextlib
import json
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

GROK_MODELS: list[dict[str, str]] = [
    {"id": "grok-4", "label": "Grok 4"},
    {"id": "grok-4-fast", "label": "Grok 4 Fast"},
    {"id": "grok-code-fast-1", "label": "Grok Code Fast 1"},
    {"id": "grok-3", "label": "Grok 3"},
    {"id": "grok-3-mini", "label": "Grok 3 Mini"},
]

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_GROK_DASH_MODEL_RE = re.compile(r"^([a-z0-9][a-z0-9._:/-]*)\s+-\s+(.+)$", re.IGNORECASE)
_GROK_COL_MODEL_RE = re.compile(r"^([a-z0-9][a-z0-9._:/-]*)(?:\t|\s{2,})(.+)$", re.IGNORECASE)
_GROK_BARE_MODEL_RE = re.compile(r"^(grok-[a-z0-9._-]+)$", re.IGNORECASE)
_MODEL_DISCOVERY_TIMEOUT_SEC = 15.0
_EXECUTABLES: tuple[str, ...] = ("grok", "grok-cli")


def resolve_grok_executable() -> str | None:
    """Return the first installed Grok CLI binary name, or None."""
    for exe in _EXECUTABLES:
        if shutil.which(exe) is not None:
            return exe
    return None


def _parse_models_json(parsed: Any) -> list[dict[str, str]]:
    items: Any = None
    if isinstance(parsed, list):
        items = parsed
    elif isinstance(parsed, dict):
        if isinstance(parsed.get("models"), list):
            items = parsed["models"]
        elif isinstance(parsed.get("data"), list):
            items = parsed["data"]
    if not isinstance(items, list):
        return []

    models: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, str):
            model_id = item.strip()
            label = model_id
        elif isinstance(item, dict):
            model_id = str(item.get("id") or item.get("name") or "").strip()
            label = str(item.get("label") or item.get("name") or model_id).strip()
        else:
            continue
        if model_id and model_id not in seen:
            seen.add(model_id)
            models.append({"id": model_id, "label": label})
    return models


def parse_grok_models_output(raw: str) -> list[dict[str, str]]:
    """Parse `grok models` stdout (JSON or text) into unique `{'id', 'label'}` entries."""
    stripped = raw.strip()
    if stripped and stripped[0] in "[{":
        with contextlib.suppress(json.JSONDecodeError):
            json_models = _parse_models_json(json.loads(stripped))
            if json_models:
                return json_models

    models: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw_line in raw.splitlines():
        no_ansi = _ANSI_ESCAPE_RE.sub("", raw_line)
        cleaned = no_ansi.split("\r")[-1].strip()
        if not cleaned or cleaned.endswith(":") or cleaned.lower().startswith("available "):
            continue
        match = _GROK_DASH_MODEL_RE.match(cleaned) or _GROK_COL_MODEL_RE.match(cleaned)
        if match:
            model_id = match.group(1).strip()
            label = match.group(2).strip()
        else:
            bare = _GROK_BARE_MODEL_RE.match(cleaned)
            if not bare:
                continue
            model_id = bare.group(1).strip()
            label = model_id
        if model_id not in seen:
            seen.add(model_id)
            models.append({"id": model_id, "label": label})
    return models


def _add_usage(base: TokenUsage, delta: TokenUsage) -> TokenUsage:
    return TokenUsage(
        input_tokens=base.input_tokens + delta.input_tokens,
        output_tokens=base.output_tokens + delta.output_tokens,
        thinking_tokens=base.thinking_tokens + delta.thinking_tokens,
        cache_read_tokens=base.cache_read_tokens + delta.cache_read_tokens,
        total_tokens=base.total_tokens + delta.total_tokens,
    )


def _parse_duration_seconds(payload: dict[str, Any], wall_duration: float) -> float:
    if payload.get("duration_ms") is not None:
        return float(payload["duration_ms"]) / 1000.0
    if payload.get("duration_seconds") is not None:
        return float(payload["duration_seconds"])
    return wall_duration


class GrokAgentProvider:
    """AgentProvider wrapping xAI Grok CLI (`grok -p --output-format json`)."""

    name = "grok"
    display_name = "xAI Grok CLI (grok)"
    experimental: bool = True

    def is_available(self) -> bool:
        return resolve_grok_executable() is not None

    async def list_models(self) -> list[dict[str, str]]:
        """Query `<exe> models`, falling back to `GROK_MODELS` on failure."""
        exe = resolve_grok_executable()
        if exe is None:
            return list(GROK_MODELS)
        try:
            proc = await asyncio.create_subprocess_exec(
                exe,
                "models",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **subprocess_session_kwargs(),
            )
        except OSError:
            return list(GROK_MODELS)
        try:
            stdout_b, _stderr_b = await asyncio.wait_for(
                proc.communicate(),
                timeout=_MODEL_DISCOVERY_TIMEOUT_SEC,
            )
        except TimeoutError:
            await terminate_process_group(proc)
            return list(GROK_MODELS)
        except asyncio.CancelledError:
            await terminate_process_group(proc)
            raise
        if proc.returncode != 0:
            return list(GROK_MODELS)
        parsed = parse_grok_models_output(stdout_b.decode("utf-8", errors="replace"))
        return parsed if parsed else list(GROK_MODELS)

    async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
        return None

    def build_command(
        self,
        request: AgentTurnRequest,
        executable: str | None = None,
    ) -> list[str]:
        """Build the argument array for invoking the Grok CLI headlessly."""
        exe = executable or resolve_grok_executable() or "grok"
        cmd = [
            exe,
            "-p",
            request.prompt,
            "--output-format",
            "json",
            "--no-alt-screen",
            "--no-auto-update",
        ]
        if request.schema_path is not None:
            schema_json = request.schema_path.read_text(encoding="utf-8")
            cmd.extend(["--json-schema", schema_json])
        if request.model:
            cmd.extend(["--model", request.model])
        if request.effort:
            cmd.extend(["--effort", request.effort])
        if request.resume_conv_id:
            cmd.extend(["--resume", request.resume_conv_id])
        if request.skip_permissions:
            cmd.append("--always-approve")
        return cmd

    async def run_turn(
        self,
        request: AgentTurnRequest,
        on_event: EventCallback | None = None,
    ) -> AgentTurnResult:
        """Execute a headless Grok CLI turn and parse NDJSON or monolithic JSON output."""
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
        step_usage = TokenUsage()
        result_usage: TokenUsage | None = None
        step_count = 0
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
            nonlocal session_id, emitted_init, result_obj, step_usage, result_usage
            nonlocal step_count, error_event_msg
            assert proc.stdout is not None
            while True:
                raw_line = await proc.stdout.readline()
                if not raw_line:
                    break
                ev = parse_stream_event(raw_line.decode("utf-8", errors="replace"))
                if not ev:
                    continue

                ev_session = str(
                    ev.get("sessionId") or ev.get("session_id") or ev.get("conversation_id") or ""
                )
                if ev_session:
                    session_id = ev_session
                if session_id and not emitted_init and on_event:
                    emitted_init = True
                    await on_event({"event": "init", "conversation_id": session_id})

                ev_type = str(ev.get("type") or "")
                if ev_type in ("text", "assistant") or ev.get("role") == "assistant":
                    chunk = str(ev.get("content") or ev.get("text") or ev.get("delta") or "")
                    if chunk:
                        assistant_chunks.append(chunk)
                elif ev_type == "step_finish":
                    step_count += 1
                    if isinstance(ev.get("usage"), dict):
                        step_usage = _add_usage(step_usage, parse_token_usage(ev["usage"]))
                elif ev_type == "result" or (
                    not ev_type
                    and any(
                        k in ev for k in ("result", "response", "content", "structured_output")
                    )
                ):
                    result_obj = ev
                    if isinstance(ev.get("usage"), dict):
                        result_usage = parse_token_usage(ev["usage"])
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
                usage=result_usage or step_usage,
                duration_seconds=wall_duration,
                num_turns=step_count or 1,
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
        usage = result_usage if result_usage is not None else step_usage
        response_text = str(
            payload.get("result")
            or payload.get("response")
            or payload.get("content")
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

        payload_status = str(payload.get("status") or "").upper()
        is_error = (
            bool(payload.get("is_error"))
            or payload_status == "ERROR"
            or bool(error_event_msg)
            or rc != 0
        )
        error_msg = ""
        if is_error:
            error_msg = str(
                error_event_msg
                or payload.get("error")
                or payload.get("result")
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
            num_turns=int(payload.get("num_turns") or step_count or 1),
            error=error_msg,
            is_quota_error=is_quota_error_text(f"{error_msg}\n{stderr_text}"),
            return_code=rc,
            stderr=stderr_text,
        )
