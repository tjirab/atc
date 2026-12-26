"""OpenAI Codex CLI (`codex`) implementation of AgentProvider."""

from __future__ import annotations

import asyncio
import contextlib
import shutil
from typing import Any

from atc.agents.agy import extract_structured_output, is_quota_error_text, parse_stream_event
from atc.agents.base import (
    AgentTurnRequest,
    AgentTurnResult,
    EventCallback,
    QuotaReport,
    TokenUsage,
    subprocess_session_kwargs,
    terminate_process_group,
)
from atc.sandbox import SandboxError, wrap_command

CODEX_MODELS: list[dict[str, str]] = [
    {"id": "o3", "label": "OpenAI o3"},
    {"id": "o4-mini", "label": "OpenAI o4-mini"},
    {"id": "gpt-5", "label": "OpenAI GPT-5"},
]


class CodexAgentProvider:
    """AgentProvider wrapping OpenAI Codex CLI (`codex exec --json`)."""

    name = "codex"
    display_name = "OpenAI Codex CLI (codex)"
    experimental: bool = True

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
        """Run `codex exec --json [--output-schema <schema>]`."""
        cmd = [
            "codex",
            "exec",
            "--json",
        ]
        if request.schema_path is not None:
            cmd.extend(["--output-schema", str(request.schema_path)])
        if request.model:
            cmd.extend(["--model", request.model])
        if request.skip_permissions:
            cmd.append("--dangerously-bypass-approvals-and-sandbox")
        cmd.append(request.prompt)

        try:
            wrapped = wrap_command(
                cmd,
                workdir=request.workdir,
                sandbox=request.sandbox,
                purpose="agent",
                extra_ro_paths=[request.schema_path] if request.schema_path is not None else None,
            )
        except SandboxError as exc:
            return AgentTurnResult(
                status="ERROR",
                conversation_id=request.resume_conv_id,
                structured_output=None,
                response_text="",
                usage=TokenUsage(),
                duration_seconds=0.0,
                num_turns=0,
                error=str(exc),
                is_quota_error=False,
                return_code=1,
                stderr=str(exc),
            )

        env_kwargs: dict[str, Any] = {"env": wrapped.env} if wrapped.env is not None else {}
        proc = await asyncio.create_subprocess_exec(
            *wrapped.args,
            cwd=str(wrapped.cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=10 * 1024 * 1024,
            **env_kwargs,
            **subprocess_session_kwargs(),
        )

        thread_id = request.resume_conv_id
        last_message = ""
        usage = TokenUsage()
        stderr_chunks: list[str] = []

        async def drain_stderr() -> None:
            assert proc.stderr is not None
            while True:
                chunk = await proc.stderr.read(8192)
                if not chunk:
                    break
                stderr_chunks.append(chunk.decode("utf-8", errors="replace"))

        stderr_task = asyncio.create_task(drain_stderr())
        try:
            assert proc.stdout is not None
            while True:
                raw_line = await proc.stdout.readline()
                if not raw_line:
                    break
                ev = parse_stream_event(raw_line.decode("utf-8", errors="replace"))
                if not ev:
                    continue
                ev_type = str(ev.get("type") or "")
                if ev_type == "thread.started" and ev.get("thread_id"):
                    thread_id = str(ev["thread_id"])
                    if on_event:
                        await on_event({"event": "init", "conversation_id": thread_id})
                elif ev_type == "item.completed":
                    item = ev.get("item") if isinstance(ev.get("item"), dict) else {}
                    if item.get("type") == "agent_message" and item.get("text"):
                        last_message = str(item["text"])
                elif ev_type == "turn.completed" and isinstance(ev.get("usage"), dict):
                    u: dict[str, Any] = ev["usage"]
                    usage = TokenUsage(
                        input_tokens=int(u.get("input_tokens") or 0),
                        output_tokens=int(u.get("output_tokens") or 0),
                        thinking_tokens=0,
                        cache_read_tokens=int(u.get("cached_input_tokens") or 0),
                        total_tokens=int(
                            (u.get("input_tokens") or 0) + (u.get("output_tokens") or 0)
                        ),
                    )
            rc = await proc.wait()
            await stderr_task
        except asyncio.CancelledError:
            await terminate_process_group(proc)
            stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await stderr_task
            raise

        stderr_text = "".join(stderr_chunks).strip()
        structured = extract_structured_output({"response": last_message})
        error_msg = stderr_text if rc != 0 else ""

        return AgentTurnResult(
            status="SUCCESS" if rc == 0 else "ERROR",
            conversation_id=thread_id,
            structured_output=structured,
            response_text=last_message,
            usage=usage,
            duration_seconds=0.0,
            num_turns=1,
            error=error_msg,
            is_quota_error=is_quota_error_text(f"{error_msg}\n{stderr_text}"),
            return_code=rc,
        )
