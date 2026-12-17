"""Antigravity CLI (`agy`) implementation of AgentProvider."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import signal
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
)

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


class AgyAgentProvider:
    """AgentProvider wrapping Antigravity CLI (`agy usage` and `stream-json`)."""

    name = "agy"
    display_name = "Antigravity CLI (agy)"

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
            "--json-schema",
            str(request.schema_path),
            "--print-timeout",
            request.timeout,
            "--mode",
            request.mode,
        ]
        if request.model:
            cmd.extend(["--model", request.model])
        if request.effort:
            cmd.extend(["--effort", request.effort])
        if request.resume_conv_id:
            cmd.extend(["--resume", request.resume_conv_id])
        if request.skip_permissions:
            cmd.append("--dangerously-skip-permissions")

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(request.workdir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=10 * 1024 * 1024,
            start_new_session=True,
        )

        conversation_id = request.resume_conv_id
        result_obj: dict[str, Any] | None = None
        last_step_usage = TokenUsage()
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
            await self._terminate_process_group(proc)
            stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await stderr_task
            raise

        stderr_text = "".join(stderr_chunks).strip()

        if result_obj is not None:
            status = str(result_obj.get("status") or ("SUCCESS" if rc == 0 else "ERROR"))
            error = str(result_obj.get("error") or "")
            if not error and status != "SUCCESS":
                error = stderr_text or f"agy exited with status={status}, rc={rc}"
            usage = TokenUsage.from_dict(result_obj.get("usage"))
            if usage.total_tokens == 0 and last_step_usage.total_tokens > 0:
                usage = last_step_usage
            return AgentTurnResult(
                status=status,
                conversation_id=conversation_id,
                structured_output=extract_structured_output(result_obj),
                response_text=str(result_obj.get("response") or ""),
                usage=usage,
                duration_seconds=float(result_obj.get("duration_seconds") or 0.0),
                num_turns=int(result_obj.get("num_turns") or 0),
                error=error,
                is_quota_error=is_quota_error_text(f"{error}\n{stderr_text}"),
                return_code=rc,
            )

        err = stderr_text or f"agy exited with code {rc} without a result event"
        return AgentTurnResult(
            status="ERROR",
            conversation_id=conversation_id,
            structured_output=None,
            response_text="",
            usage=last_step_usage,
            duration_seconds=0.0,
            num_turns=0,
            error=err,
            is_quota_error=is_quota_error_text(err),
            return_code=rc,
        )

    async def _terminate_process_group(self, proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(Exception):
                await proc.wait()
