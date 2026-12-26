"""OpenAI Codex CLI (`codex`) implementation of AgentProvider."""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
from typing import Any

from atc.agents.base import (
    AgentTurnRequest,
    AgentTurnResult,
    EventCallback,
    QuotaReport,
    TokenUsage,
    extract_structured_output,
    is_quota_error_text,
    parse_stream_event,
    parse_timeout_seconds,
    subprocess_session_kwargs,
    terminate_process_group,
)

CODEX_MODELS: list[dict[str, str]] = [
    {"id": "o3", "label": "OpenAI o3"},
    {"id": "o4-mini", "label": "OpenAI o4-mini"},
    {"id": "gpt-5", "label": "OpenAI GPT-5"},
]


def _parse_codex_usage(raw: Any) -> TokenUsage:
    """Parse a Codex `turn.completed` usage dict into a normalized TokenUsage object."""
    if not isinstance(raw, dict):
        return TokenUsage()
    input_tokens = int(raw.get("input_tokens") or 0)
    output_tokens = int(raw.get("output_tokens") or 0)
    thinking_tokens = int(
        raw.get("reasoning_output_tokens") or raw.get("thinking_tokens") or 0
    )
    cache_read_tokens = int(
        raw.get("cached_input_tokens") or raw.get("cache_read_tokens") or 0
    )
    total_tokens = int(raw.get("total_tokens") or (input_tokens + output_tokens))
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thinking_tokens=thinking_tokens,
        cache_read_tokens=cache_read_tokens,
        total_tokens=total_tokens,
    )


def _add_usage(acc: TokenUsage, delta: TokenUsage) -> TokenUsage:
    """Return the sum of two TokenUsage objects."""
    return TokenUsage(
        input_tokens=acc.input_tokens + delta.input_tokens,
        output_tokens=acc.output_tokens + delta.output_tokens,
        thinking_tokens=acc.thinking_tokens + delta.thinking_tokens,
        cache_read_tokens=acc.cache_read_tokens + delta.cache_read_tokens,
        total_tokens=acc.total_tokens + delta.total_tokens,
    )


def _codex_item_step_fields(
    item: dict[str, Any],
) -> tuple[str, str, dict[str, Any] | None, str]:
    """Map a Codex JSONL item payload to `(step_type, tool_name, tool_info, text_delta)`."""
    item_type = str(item.get("type") or "")
    if item_type == "command_execution":
        cmd = str(item.get("command") or "")
        return ("tool_call", "shell", {"parameters": {"command": cmd}}, "")
    if item_type == "file_change":
        raw_changes = item.get("changes")
        paths: list[str] = []
        if isinstance(raw_changes, list):
            for entry in raw_changes:
                if isinstance(entry, dict) and entry.get("path"):
                    paths.append(str(entry["path"]))
        path_str = ", ".join(paths)
        return ("tool_call", "edit", {"parameters": {"Path": path_str}}, "")
    if item_type == "mcp_tool_call":
        tool_name = str(item.get("tool") or item.get("server") or "mcp_tool")
        params = item.get("arguments") if isinstance(item.get("arguments"), dict) else {}
        return ("tool_call", tool_name, {"parameters": params}, "")
    if item_type == "web_search":
        query = str(item.get("query") or "")
        return ("tool_call", "web_search", {"parameters": {"Query": query}}, "")
    if item_type == "reasoning":
        return ("thinking", "", None, "")
    if item_type == "agent_message":
        return ("agent_response", "", None, str(item.get("text") or ""))
    if item_type == "todo_list":
        return ("plan", "plan", None, "")
    if item_type == "error":
        return ("error", "", None, "")
    return (item_type or "step", "", None, "")


def _extract_codex_event_error(ev: dict[str, Any]) -> str:
    """Extract an error message string from a Codex `turn.failed` or `error` event."""
    err = ev.get("error")
    if isinstance(err, dict):
        msg = str(err.get("message") or "").strip()
        if msg:
            return msg
    elif isinstance(err, str) and err.strip():
        return err.strip()
    return str(ev.get("message") or "").strip()


class CodexAgentProvider:
    """AgentProvider wrapping OpenAI Codex CLI (`codex exec --json`)."""

    name = "codex"
    display_name = "OpenAI Codex CLI (codex)"
    experimental: bool = False

    def is_available(self) -> bool:
        return shutil.which("codex") is not None

    async def list_models(self) -> list[dict[str, str]]:
        return list(CODEX_MODELS)

    async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
        return None

    async def run_turn(
        self,
        request: AgentTurnRequest,
        on_event: EventCallback | None = None,
    ) -> AgentTurnResult:
        """Run `codex exec --json` (or `codex exec ... resume <id>`) and stream events."""
        cmd = [
            "codex",
            "exec",
            "--json",
        ]
        if request.schema_path is not None:
            cmd.extend(["--output-schema", str(request.schema_path)])
        if request.model:
            cmd.extend(["--model", request.model])
        if request.effort.strip():
            cmd.extend(["-c", f"model_reasoning_effort={json.dumps(request.effort.strip())}"])
        for extra_dir in request.add_dirs:
            cmd.extend(["--add-dir", str(extra_dir)])
        if request.skip_permissions:
            cmd.append("--dangerously-bypass-approvals-and-sandbox")
        if request.resume_conv_id:
            cmd.extend(["resume", request.resume_conv_id, request.prompt])
        else:
            cmd.append(request.prompt)

        loop = asyncio.get_running_loop()
        mono_start = loop.time()
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(request.workdir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=10 * 1024 * 1024,
            **subprocess_session_kwargs(),
        )

        thread_id = request.resume_conv_id
        init_emitted = False
        last_message = ""
        usage = TokenUsage()
        turn_count = 0
        turn_failed = False
        stream_errors: list[str] = []
        step_counter = 0
        item_steps: dict[str, tuple[int, float]] = {}
        stderr_chunks: list[str] = []

        async def drain_stderr() -> None:
            assert proc.stderr is not None
            while True:
                chunk = await proc.stderr.read(8192)
                if not chunk:
                    break
                stderr_chunks.append(chunk.decode("utf-8", errors="replace"))

        async def maybe_emit_init() -> None:
            nonlocal init_emitted
            if on_event and thread_id and not init_emitted:
                init_emitted = True
                await on_event({"event": "init", "conversation_id": thread_id})

        stderr_task = asyncio.create_task(drain_stderr())
        timeout_sec = parse_timeout_seconds(request.timeout)
        try:
            async with asyncio.timeout(timeout_sec):
                assert proc.stdout is not None
                while True:
                    raw_line = await proc.stdout.readline()
                    if not raw_line:
                        break
                    ev = parse_stream_event(raw_line.decode("utf-8", errors="replace"))
                    if not ev:
                        continue
                    ev_type = str(ev.get("type") or "")
                    if ev_type == "thread.started":
                        if ev.get("thread_id"):
                            thread_id = str(ev["thread_id"])
                        await maybe_emit_init()
                    elif ev_type == "turn.started":
                        turn_count += 1
                    elif ev_type in ("item.started", "item.updated"):
                        await maybe_emit_init()
                        item = ev.get("item") if isinstance(ev.get("item"), dict) else {}
                        item_id = str(item.get("id") or "")
                        if item_id and item_id in item_steps:
                            step_idx, _ = item_steps[item_id]
                        else:
                            step_counter += 1
                            step_idx = step_counter
                            if item_id:
                                item_steps[item_id] = (step_idx, loop.time())
                        if on_event:
                            step_type, tool_name, tool_info, text_delta = _codex_item_step_fields(
                                item
                            )
                            state = "ERROR" if item.get("status") == "failed" else "RUNNING"
                            step_data: dict[str, Any] = {
                                "conversation_id": thread_id,
                                "step_index": step_idx,
                                "step_type": step_type,
                                "state": state,
                            }
                            if tool_name:
                                step_data["tool_name"] = tool_name
                            if tool_info is not None:
                                step_data["tool_info"] = tool_info
                            if text_delta:
                                step_data["text_delta"] = text_delta
                            await on_event({"event": "step_update", "step_update": step_data})
                    elif ev_type == "item.completed":
                        await maybe_emit_init()
                        item = ev.get("item") if isinstance(ev.get("item"), dict) else {}
                        item_type = str(item.get("type") or "")
                        item_id = str(item.get("id") or "")
                        tracked = item_steps.pop(item_id, None) if item_id else None
                        if tracked is not None:
                            step_idx, started_mono = tracked
                        else:
                            step_counter += 1
                            step_idx = step_counter
                            started_mono = loop.time()
                        dur = round(max(0.0, loop.time() - started_mono), 3)
                        is_item_error = (
                            item.get("status") == "failed"
                            or item_type == "error"
                            or (
                                item_type == "command_execution"
                                and item.get("exit_code") not in (None, 0)
                            )
                        )
                        if item_type == "agent_message" and item.get("text"):
                            last_message = str(item["text"])
                        if item_type == "error" and item.get("message"):
                            stream_errors.append(str(item["message"]))
                        if on_event:
                            step_type, tool_name, tool_info, text_delta = _codex_item_step_fields(
                                item
                            )
                            step_data = {
                                "conversation_id": thread_id,
                                "step_index": step_idx,
                                "step_type": step_type,
                                "state": "ERROR" if is_item_error else "DONE",
                                "duration_seconds": dur,
                            }
                            if tool_name:
                                step_data["tool_name"] = tool_name
                            if tool_info is not None:
                                step_data["tool_info"] = tool_info
                            if text_delta:
                                step_data["text_delta"] = text_delta
                            await on_event({"event": "step_update", "step_update": step_data})
                    elif ev_type == "turn.completed":
                        if isinstance(ev.get("usage"), dict):
                            usage = _add_usage(usage, _parse_codex_usage(ev["usage"]))
                    elif ev_type in ("turn.failed", "error"):
                        turn_failed = True
                        err_text = _extract_codex_event_error(ev)
                        if err_text:
                            stream_errors.append(err_text)

                rc = await proc.wait()
                await stderr_task
        except TimeoutError:
            await terminate_process_group(proc)
            stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await stderr_task
            wall_duration = round(max(0.0, loop.time() - mono_start), 3)
            stderr_text = "".join(stderr_chunks).strip()
            return AgentTurnResult(
                status="ERROR",
                conversation_id=thread_id,
                structured_output=None,
                response_text=last_message,
                usage=usage,
                duration_seconds=wall_duration,
                num_turns=turn_count,
                error=f"codex timed out after {request.timeout}",
                is_quota_error=is_quota_error_text(stderr_text),
                return_code=proc.returncode if proc.returncode is not None else -1,
            )
        except asyncio.CancelledError:
            await terminate_process_group(proc)
            stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await stderr_task
            raise

        wall_duration = round(max(0.0, loop.time() - mono_start), 3)
        stderr_text = "".join(stderr_chunks).strip()
        is_error = turn_failed or rc != 0
        error_msg = (
            "; ".join(stream_errors) or stderr_text or f"codex exited with code {rc}"
            if is_error
            else ""
        )
        structured = extract_structured_output({"response": last_message})
        num_turns = max(1, turn_count) if (turn_count > 0 or last_message) else 0

        await maybe_emit_init()
        if on_event:
            await on_event(
                {
                    "event": "result",
                    "result": {"conversation_id": thread_id, "usage": usage.to_dict()},
                }
            )

        return AgentTurnResult(
            status="ERROR" if is_error else "SUCCESS",
            conversation_id=thread_id,
            structured_output=structured,
            response_text=last_message,
            usage=usage,
            duration_seconds=wall_duration,
            num_turns=num_turns,
            error=error_msg,
            is_quota_error=is_quota_error_text(f"{error_msg}\n{stderr_text}"),
            return_code=rc,
        )
