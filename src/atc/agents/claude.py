"""Claude Code CLI (`claude`) implementation of AgentProvider."""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
from typing import Any

from atc.agents.agy import extract_structured_output, is_quota_error_text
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

CLAUDE_MODELS: list[dict[str, str]] = [
    {"id": "claude-sonnet-4-5", "label": "Claude Sonnet 4.5"},
    {"id": "claude-opus-4-1", "label": "Claude Opus 4.1"},
    {"id": "sonnet", "label": "Claude Sonnet (alias)"},
    {"id": "opus", "label": "Claude Opus (alias)"},
]


class ClaudeCodeAgentProvider:
    """AgentProvider wrapping Anthropic Claude Code CLI (`claude -p`)."""

    name = "claude"
    display_name = "Claude Code CLI (claude)"
    experimental: bool = True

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
        """Run `claude -p <prompt> --output-format json [--json-schema <schema>]`."""
        cmd = [
            "claude",
            "-p",
            request.prompt,
            "--output-format",
            "json",
        ]
        if request.schema_path is not None:
            schema_json = request.schema_path.read_text(encoding="utf-8")
            cmd.extend(["--json-schema", schema_json])
        if request.model:
            cmd.extend(["--model", request.model])
        if request.resume_conv_id:
            cmd.extend(["--resume", request.resume_conv_id])
        if request.skip_permissions:
            cmd.append("--dangerously-skip-permissions")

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
            **env_kwargs,
            **subprocess_session_kwargs(),
        )
        try:
            stdout_b, stderr_b = await proc.communicate()
        except asyncio.CancelledError:
            await terminate_process_group(proc)
            raise

        stdout = stdout_b.decode("utf-8", errors="replace").strip()
        stderr = stderr_b.decode("utf-8", errors="replace").strip()
        rc = int(proc.returncode or 0)

        payload: dict[str, Any] = {}
        if stdout:
            with contextlib.suppress(json.JSONDecodeError):
                parsed = json.loads(stdout)
                if isinstance(parsed, dict):
                    payload = parsed

        conv_id = str(payload.get("session_id") or request.resume_conv_id or "")
        if on_event and conv_id:
            await on_event({"event": "init", "conversation_id": conv_id})

        usage_raw = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        usage = TokenUsage(
            input_tokens=int(usage_raw.get("input_tokens") or 0),
            output_tokens=int(usage_raw.get("output_tokens") or 0),
            thinking_tokens=0,
            cache_read_tokens=int(usage_raw.get("cache_read_input_tokens") or 0),
            total_tokens=int(
                (usage_raw.get("input_tokens") or 0) + (usage_raw.get("output_tokens") or 0)
            ),
        )
        structured = extract_structured_output(
            {
                "structured_output": payload.get("structured_output"),
                "response": payload.get("result") or stdout,
            }
        )
        is_error = bool(payload.get("is_error")) or rc != 0
        error_msg = ""
        if is_error:
            error_msg = str(payload.get("result") or stderr or f"claude exited with code {rc}")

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
            response_text=str(payload.get("result") or stdout),
            usage=usage,
            duration_seconds=float(payload.get("duration_ms") or 0) / 1000.0,
            num_turns=int(payload.get("num_turns") or 1),
            error=error_msg,
            is_quota_error=is_quota_error_text(f"{error_msg}\n{stderr}"),
            return_code=rc,
        )
