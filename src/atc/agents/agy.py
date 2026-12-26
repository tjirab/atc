"""Antigravity CLI (`agy`) implementation of AgentProvider."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import shutil
from datetime import UTC, datetime
from typing import Any

from atc.agents.base import (
    AgentTurnRequest,
    AgentTurnResult,
    EventCallback,
    QuotaBucket,
    QuotaGroup,
    QuotaReport,
    TokenUsage,
    subprocess_session_kwargs,
    terminate_process_group,
)
from atc.sandbox import SandboxError, wrap_command

QUOTA_ERROR_RE = re.compile(
    r"quota|rate.?limit|429|resource_exhausted|exhausted|limit reached",
    re.IGNORECASE,
)
MODEL_LINE_RE = re.compile(r"^([a-z0-9][a-z0-9._-]+)(?:\t|\s{2,})(.+)$")


def parse_models_output(raw: str) -> list[dict[str, str]]:
    """Parse `agy models` stdout (including carriage-return spinner frames)."""
    models: list[dict[str, str]] = []
    for raw_line in raw.splitlines():
        cleaned = raw_line.split("\r")[-1].strip()
        if not cleaned:
            continue
        match = MODEL_LINE_RE.match(cleaned)
        if match:
            models.append({"id": match.group(1), "label": match.group(2).strip()})
    return models


def parse_usage_json(raw: str, selected_group: str) -> QuotaReport:
    """Parse `agy usage --json` output into a structured QuotaReport."""
    data = json.loads(raw)
    if data.get("status") != "SUCCESS":
        raise RuntimeError(f"agy usage failed: {data.get('error') or data.get('status')}")

    groups_raw = data.get("command", {}).get("data", {}).get("groups")
    if not isinstance(groups_raw, list):
        raise ValueError("Unexpected agy usage --json shape: missing command.data.groups")

    groups: list[QuotaGroup] = []
    for grp in groups_raw:
        buckets: list[QuotaBucket] = []
        for b in grp.get("buckets", []):
            buckets.append(
                QuotaBucket(
                    id=str(b.get("id") or ""),
                    name=str(b.get("name") or ""),
                    window=str(b.get("window") or ""),
                    remaining_fraction=float(b.get("remaining_fraction") or 0.0),
                    reset_time=b.get("reset_time") or None,
                )
            )
        groups.append(
            QuotaGroup(
                name=str(grp.get("name") or ""),
                description=str(grp.get("description") or ""),
                buckets=buckets,
            )
        )

    report = QuotaReport(
        selected_group=selected_group,
        groups=groups,
        fetched_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    if report.target() is None:
        available = [g.name for g in groups]
        raise ValueError(f"Quota group '{selected_group}' not found (available: {available})")
    return report


def parse_stream_event(line: str) -> dict[str, Any] | None:
    """Parse a single NDJSON line from `agy --output-format stream-json`."""
    stripped = line.strip()
    if not stripped or not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def extract_structured_output(result_obj: dict[str, Any]) -> dict[str, Any] | None:
    """Extract structured JSON from `structured_output` or fallback `response` string."""
    so = result_obj.get("structured_output")
    if isinstance(so, dict):
        return so
    resp = result_obj.get("response")
    if isinstance(resp, str) and resp.strip():
        try:
            parsed = json.loads(resp)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def is_quota_error_text(text: str) -> bool:
    """Return True if an error message or stderr indicates rate/quota exhaustion."""
    return bool(text and QUOTA_ERROR_RE.search(text))


def _format_denied_actions(denied: Any) -> str:
    """Format up to 3 denied_actions entries from an agy result payload."""
    if not isinstance(denied, list) or not denied:
        return ""
    items: list[str] = []
    for entry in denied[:3]:
        if isinstance(entry, dict):
            raw = str(
                entry.get("reason")
                or entry.get("action")
                or entry.get("tool")
                or json.dumps(entry, sort_keys=True)
            )
        else:
            raw = str(entry)
        clean = " ".join(raw.split())
        if len(clean) > 120:
            clean = clean[:119].rstrip() + "…"
        if clean:
            items.append(clean)
    return f"denied actions: {', '.join(items)}" if items else ""


def _sum_step_usages(step_usages: dict[int, TokenUsage]) -> TokenUsage:
    """Sum token counts across all distinct step_index entries seen in a turn."""
    return TokenUsage(
        input_tokens=sum(u.input_tokens for u in step_usages.values()),
        output_tokens=sum(u.output_tokens for u in step_usages.values()),
        thinking_tokens=sum(u.thinking_tokens for u in step_usages.values()),
        cache_read_tokens=sum(u.cache_read_tokens for u in step_usages.values()),
        total_tokens=sum(u.total_tokens for u in step_usages.values()),
    )


class AgyAgentProvider:
    """AgentProvider wrapping Antigravity CLI (`agy usage` and `stream-json`)."""

    name = "agy"
    display_name = "Antigravity CLI (agy)"
    experimental: bool = False

    def is_available(self) -> bool:
        return shutil.which("agy") is not None

    async def list_models(self) -> list[dict[str, str]]:
        """Query `agy models` and parse model IDs and labels."""
        proc = await asyncio.create_subprocess_exec(
            "agy",
            "models",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await proc.communicate()
        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(
                f"agy models exited {proc.returncode}: {stderr.strip() or stdout.strip()}"
            )
        return parse_models_output(stdout)

    async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
        """Query `agy usage --json` cleanly with separated stdout/stderr."""
        proc = await asyncio.create_subprocess_exec(
            "agy",
            "usage",
            "--json",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await proc.communicate()
        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(
                f"agy usage --json exited {proc.returncode}: {stderr.strip() or stdout.strip()}"
            )
        return parse_usage_json(stdout, quota_group)

    async def run_turn(
        self,
        request: AgentTurnRequest,
        on_event: EventCallback | None = None,
    ) -> AgentTurnResult:
        """Run `agy -p --output-format stream-json` and stream NDJSON events."""
        cmd = [
            "agy",
            "-p",
            request.prompt,
            "--output-format",
            "stream-json",
            "--print-timeout",
            request.timeout,
            "--mode",
            request.mode,
        ]
        if request.schema_path is not None:
            cmd.extend(["--json-schema", str(request.schema_path)])
        if request.model:
            cmd.extend(["--model", request.model])
        if request.effort:
            cmd.extend(["--effort", request.effort])
        if request.resume_conv_id:
            cmd.extend(["--resume", request.resume_conv_id])
        for extra_dir in request.add_dirs:
            cmd.extend(["--add-dir", str(extra_dir)])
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
        mono_start = asyncio.get_running_loop().time()
        proc = await asyncio.create_subprocess_exec(
            *wrapped.args,
            cwd=str(wrapped.cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=10 * 1024 * 1024,
            **env_kwargs,
            **subprocess_session_kwargs(),
        )

        conversation_id = request.resume_conv_id
        result_obj: dict[str, Any] | None = None
        last_step_usage = TokenUsage()
        step_usages: dict[int, TokenUsage] = {}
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

                ev_type = ev.get("event")
                if ev_type == "init":
                    cid = ev.get("conversation_id") or ""
                    if cid:
                        conversation_id = str(cid)
                    if on_event:
                        await on_event(ev)
                elif ev_type == "step_update":
                    step = ev.get("step_update") or {}
                    cid = step.get("conversation_id") or ""
                    if cid:
                        conversation_id = str(cid)
                    if isinstance(step.get("usage"), dict):
                        last_step_usage = TokenUsage.from_dict(step["usage"])
                        step_idx = int(step.get("step_index") or 0)
                        step_usages[step_idx] = last_step_usage
                    if on_event:
                        await on_event(ev)
                elif ev_type == "result":
                    result_obj = ev.get("result") or {}
                    cid = result_obj.get("conversation_id") or ""
                    if cid:
                        conversation_id = str(cid)
                    if on_event:
                        await on_event(ev)

            rc = await proc.wait()
            await stderr_task
        except asyncio.CancelledError:
            await terminate_process_group(proc)
            stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await stderr_task
            raise

        stderr_text = "".join(stderr_chunks).strip()
        wall_duration = round(max(0.0, asyncio.get_running_loop().time() - mono_start), 3)
        step_total = _sum_step_usages(step_usages)

        if result_obj is not None:
            status = str(result_obj.get("status") or ("SUCCESS" if rc == 0 else "ERROR"))
            error = str(result_obj.get("error") or "")
            structured = extract_structured_output(result_obj)
            if not error and (
                status != "SUCCESS" or (request.schema_path is not None and structured is None)
            ):
                error = _format_denied_actions(result_obj.get("denied_actions"))
            if not error and status != "SUCCESS":
                error = stderr_text or f"agy exited with status={status}, rc={rc}"
            raw_duration = float(result_obj.get("duration_seconds") or 0.0)
            if request.resume_conv_id:
                # `agy --resume` reports cumulative conversation duration and token totals.
                usage = (
                    step_total
                    if step_total.total_tokens > 0
                    else TokenUsage.from_dict(result_obj.get("usage"))
                )
                duration_seconds = (
                    raw_duration if (0.0 < raw_duration <= wall_duration + 2.0) else wall_duration
                )
            else:
                usage = TokenUsage.from_dict(result_obj.get("usage"))
                if usage.total_tokens == 0:
                    usage = step_total if step_total.total_tokens > 0 else last_step_usage
                duration_seconds = raw_duration if raw_duration > 0 else wall_duration
            return AgentTurnResult(
                status=status,
                conversation_id=conversation_id,
                structured_output=structured,
                response_text=str(result_obj.get("response") or ""),
                usage=usage,
                duration_seconds=duration_seconds,
                num_turns=int(result_obj.get("num_turns") or 0),
                error=error,
                is_quota_error=is_quota_error_text(f"{error}\n{stderr_text}"),
                return_code=rc,
                stderr=stderr_text,
            )

        err = stderr_text or f"agy exited with code {rc} without a result event"
        return AgentTurnResult(
            status="ERROR",
            conversation_id=conversation_id,
            structured_output=None,
            response_text="",
            usage=step_total if step_total.total_tokens > 0 else last_step_usage,
            duration_seconds=wall_duration,
            num_turns=0,
            error=err,
            is_quota_error=is_quota_error_text(err),
            return_code=rc,
            stderr=stderr_text,
        )
