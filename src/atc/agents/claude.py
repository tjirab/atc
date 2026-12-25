"""Claude Code CLI (`claude`) implementation of AgentProvider."""

from __future__ import annotations

import asyncio
import contextlib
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

CLAUDE_MODELS: list[dict[str, str]] = [
    {"id": "claude-sonnet-4-5", "label": "Claude Sonnet 4.5"},
    {"id": "claude-opus-4-1", "label": "Claude Opus 4.1"},
    {"id": "sonnet", "label": "Claude Sonnet (alias)"},
    {"id": "opus", "label": "Claude Opus (alias)"},
]


def _parse_claude_usage(raw: Any) -> TokenUsage:
    """Parse a Claude CLI usage dict into a normalized TokenUsage object."""
    if not isinstance(raw, dict):
        return TokenUsage()
    input_tokens = int(raw.get("input_tokens") or 0)
    output_tokens = int(raw.get("output_tokens") or 0)
    thinking_tokens = int(raw.get("thinking_tokens") or 0)
    cache_read_tokens = int(
        raw.get("cache_read_input_tokens") or raw.get("cache_read_tokens") or 0
    )
    total_tokens = int(raw.get("total_tokens") or (input_tokens + output_tokens))
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thinking_tokens=thinking_tokens,
        cache_read_tokens=cache_read_tokens,
        total_tokens=total_tokens,
    )


def _sum_usages(usages: list[TokenUsage]) -> TokenUsage:
    """Sum token counts across multiple assistant messages in a turn."""
    return TokenUsage(
        input_tokens=sum(u.input_tokens for u in usages),
        output_tokens=sum(u.output_tokens for u in usages),
        thinking_tokens=sum(u.thinking_tokens for u in usages),
        cache_read_tokens=sum(u.cache_read_tokens for u in usages),
        total_tokens=sum(u.total_tokens for u in usages),
    )


def _normalize_claude_tool_params(raw_input: Any) -> dict[str, Any]:
    """Normalize common Claude tool parameter names for dashboard step labels."""
    if not isinstance(raw_input, dict):
        return {}
    params = dict(raw_input)
    if "Path" not in params:
        path_val = params.get("file_path") or params.get("path")
        if isinstance(path_val, str) and path_val.strip():
            params["Path"] = path_val
    if "Pattern" not in params:
        pattern_val = params.get("pattern")
        if isinstance(pattern_val, str) and pattern_val.strip():
            params["Pattern"] = pattern_val
    if "Query" not in params:
        query_val = params.get("query")
        if isinstance(query_val, str) and query_val.strip():
            params["Query"] = query_val
    return params


def _extract_claude_error(payload: dict[str, Any], stderr: str, rc: int) -> str:
    """Extract the most informative error message from a Claude result payload."""
    errors = payload.get("errors")
    if isinstance(errors, list):
        items = [str(e).strip() for e in errors if str(e).strip()]
        if items:
            return "; ".join(items)
    return str(
        payload.get("result")
        or payload.get("error")
        or stderr
        or f"claude exited with code {rc}"
    )


class ClaudeCodeAgentProvider:
    """AgentProvider wrapping Anthropic Claude Code CLI (`claude -p stream-json`)."""

    name = "claude"
    display_name = "Claude Code CLI (claude)"
    experimental: bool = False

    def is_available(self) -> bool:
        return shutil.which("claude") is not None

    async def list_models(self) -> list[dict[str, str]]:
        return list(CLAUDE_MODELS)

    async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
        return None

    async def run_turn(
        self,
        request: AgentTurnRequest,
        on_event: EventCallback | None = None,
    ) -> AgentTurnResult:
        """Run `claude -p --output-format stream-json --verbose` and emit events."""
        cmd = [
            "claude",
            "-p",
            request.prompt,
            "--output-format",
            "stream-json",
            "--verbose",
        ]
        if request.schema_path is not None:
            schema_json = request.schema_path.read_text(encoding="utf-8")
            cmd.extend(["--json-schema", schema_json])
        if request.model:
            cmd.extend(["--model", request.model])
        if request.effort.strip():
            cmd.extend(["--effort", request.effort.strip()])
        if request.resume_conv_id:
            cmd.extend(["--resume", request.resume_conv_id])
        for extra_dir in request.add_dirs:
            cmd.extend(["--add-dir", str(extra_dir)])
        if request.skip_permissions:
            cmd.append("--dangerously-skip-permissions")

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

        conv_id = request.resume_conv_id
        init_emitted = False
        step_counter = 0
        pending_tools: dict[str, tuple[int, str, dict[str, Any], float]] = {}
        assistant_usages: list[TokenUsage] = []
        last_text = ""
        structured_tool_input: dict[str, Any] | None = None
        result_payload: dict[str, Any] | None = None
        raw_lines: list[str] = []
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
            if on_event and conv_id and not init_emitted:
                init_emitted = True
                await on_event({"event": "init", "conversation_id": conv_id})

        stderr_task = asyncio.create_task(drain_stderr())
        timeout_sec = parse_timeout_seconds(request.timeout)
        try:
            async with asyncio.timeout(timeout_sec):
                assert proc.stdout is not None
                while True:
                    raw_line = await proc.stdout.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace")
                    stripped = line.strip()
                    if stripped:
                        raw_lines.append(stripped)
                    ev = parse_stream_event(line)
                    if not ev:
                        continue

                    ev_type = ev.get("type")
                    if ev_type == "system":
                        sid = str(ev.get("session_id") or "")
                        if sid:
                            conv_id = sid
                        await maybe_emit_init()
                    elif ev_type == "assistant":
                        sid = str(ev.get("session_id") or "")
                        if sid:
                            conv_id = sid
                        await maybe_emit_init()
                        message = ev.get("message") if isinstance(ev.get("message"), dict) else {}
                        msg_usage = _parse_claude_usage(message.get("usage"))
                        if msg_usage.total_tokens > 0:
                            assistant_usages.append(msg_usage)
                        usage_attached = False
                        content = message.get("content")
                        if not isinstance(content, list):
                            continue
                        for block in content:
                            if not isinstance(block, dict):
                                continue
                            block_type = str(block.get("type") or "")
                            usage_field = (
                                msg_usage.to_dict()
                                if (msg_usage.total_tokens > 0 and not usage_attached)
                                else None
                            )
                            if block_type == "tool_use":
                                step_counter += 1
                                tool_name = str(block.get("name") or "tool")
                                tool_id = str(block.get("id") or f"tool-{step_counter}")
                                raw_input = block.get("input")
                                if tool_name == "StructuredOutput" and isinstance(raw_input, dict):
                                    structured_tool_input = raw_input
                                params = _normalize_claude_tool_params(raw_input)
                                pending_tools[tool_id] = (
                                    step_counter,
                                    tool_name,
                                    params,
                                    loop.time(),
                                )
                                if on_event:
                                    step_data: dict[str, Any] = {
                                        "conversation_id": conv_id,
                                        "step_index": step_counter,
                                        "step_type": "tool_call",
                                        "tool_name": tool_name,
                                        "tool_info": {"parameters": params},
                                        "state": "RUNNING",
                                    }
                                    if usage_field is not None:
                                        step_data["usage"] = usage_field
                                        usage_attached = True
                                    await on_event(
                                        {"event": "step_update", "step_update": step_data}
                                    )
                            elif block_type == "text" and block.get("text"):
                                text = str(block["text"])
                                last_text = text
                                step_counter += 1
                                if on_event:
                                    step_data = {
                                        "conversation_id": conv_id,
                                        "step_index": step_counter,
                                        "step_type": "agent_response",
                                        "text_delta": text,
                                        "state": "DONE",
                                    }
                                    if usage_field is not None:
                                        step_data["usage"] = usage_field
                                        usage_attached = True
                                    await on_event(
                                        {"event": "step_update", "step_update": step_data}
                                    )
                            elif block_type == "thinking" and block.get("thinking"):
                                step_counter += 1
                                if on_event:
                                    step_data = {
                                        "conversation_id": conv_id,
                                        "step_index": step_counter,
                                        "step_type": "thinking",
                                        "state": "DONE",
                                    }
                                    if usage_field is not None:
                                        step_data["usage"] = usage_field
                                        usage_attached = True
                                    await on_event(
                                        {"event": "step_update", "step_update": step_data}
                                    )
                    elif ev_type == "user":
                        message = ev.get("message") if isinstance(ev.get("message"), dict) else {}
                        content = message.get("content")
                        if not isinstance(content, list):
                            continue
                        for block in content:
                            if not isinstance(block, dict) or block.get("type") != "tool_result":
                                continue
                            tool_use_id = str(block.get("tool_use_id") or "")
                            pending = pending_tools.pop(tool_use_id, None)
                            if pending is None:
                                continue
                            idx, tname, params, started = pending
                            if on_event:
                                dur = round(max(0.0, loop.time() - started), 3)
                                state = "ERROR" if block.get("is_error") else "DONE"
                                await on_event(
                                    {
                                        "event": "step_update",
                                        "step_update": {
                                            "conversation_id": conv_id,
                                            "step_index": idx,
                                            "step_type": "tool_call",
                                            "tool_name": tname,
                                            "tool_info": {"parameters": params},
                                            "state": state,
                                            "duration_seconds": dur,
                                        },
                                    }
                                )
                    elif ev_type == "result" or (
                        ev_type is None
                        and any(
                            k in ev
                            for k in ("session_id", "result", "is_error", "structured_output")
                        )
                    ):
                        result_payload = ev
                        sid = str(ev.get("session_id") or "")
                        if sid:
                            conv_id = sid
                        await maybe_emit_init()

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
                conversation_id=conv_id,
                structured_output=None,
                response_text=last_text,
                usage=_sum_usages(assistant_usages),
                duration_seconds=wall_duration,
                num_turns=len(assistant_usages),
                error=f"claude timed out after {request.timeout}",
                is_quota_error=is_quota_error_text(stderr_text),
                return_code=proc.returncode if proc.returncode is not None else -1,
            )
        except asyncio.CancelledError:
            await terminate_process_group(proc)
            stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await stderr_task
            raise

        final_state = "DONE" if rc == 0 else "ERROR"
        if on_event:
            for idx, tname, params, started in pending_tools.values():
                dur = round(max(0.0, loop.time() - started), 3)
                await on_event(
                    {
                        "event": "step_update",
                        "step_update": {
                            "conversation_id": conv_id,
                            "step_index": idx,
                            "step_type": "tool_call",
                            "tool_name": tname,
                            "tool_info": {"parameters": params},
                            "state": final_state,
                            "duration_seconds": dur,
                        },
                    }
                )

        wall_duration = round(max(0.0, loop.time() - mono_start), 3)
        stderr_text = "".join(stderr_chunks).strip()
        payload = result_payload or {}
        raw_duration = float(payload.get("duration_ms") or 0) / 1000.0
        duration_seconds = raw_duration if raw_duration > 0 else wall_duration

        usage = _parse_claude_usage(payload.get("usage"))
        if usage.total_tokens == 0:
            usage = _sum_usages(assistant_usages)

        raw_stdout = "\n".join(raw_lines).strip()
        response_text = str(payload.get("result") or last_text or raw_stdout)
        structured = extract_structured_output(
            {
                "structured_output": payload.get("structured_output"),
                "response": response_text,
            }
        )
        if (
            structured is None
            and request.schema_path is not None
            and structured_tool_input is not None
        ):
            structured = structured_tool_input

        subtype = str(payload.get("subtype") or "")
        is_error = bool(payload.get("is_error")) or subtype.startswith("error") or rc != 0
        error_msg = _extract_claude_error(payload, stderr_text, rc) if is_error else ""
        num_turns = int(payload.get("num_turns") or (1 if (payload or last_text) else 0))

        await maybe_emit_init()
        if on_event:
            await on_event(
                {
                    "event": "result",
                    "result": {"conversation_id": conv_id, "usage": usage.to_dict()},
                }
            )

        return AgentTurnResult(
            status="ERROR" if is_error else "SUCCESS",
            conversation_id=conv_id,
            structured_output=structured,
            response_text=response_text,
            usage=usage,
            duration_seconds=duration_seconds,
            num_turns=num_turns,
            error=error_msg,
            is_quota_error=is_quota_error_text(f"{error_msg}\n{stderr_text}"),
            return_code=rc,
        )
