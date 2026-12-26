"""Tests for ClaudeCodeAgentProvider streaming, flags, timeouts, and error handling."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from atc.agents.base import AgentTurnRequest
from atc.agents.claude import (
    CLAUDE_MODELS,
    ClaudeCodeAgentProvider,
    _extract_claude_error,
    _normalize_claude_tool_params,
    _parse_claude_usage,
)
from atc.coordinator import _extract_step_label
from atc.progress import infer_step_stage


def test_claude_metadata_and_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = ClaudeCodeAgentProvider()
    assert provider.name == "claude"
    assert provider.experimental is False

    monkeypatch.setattr("atc.agents.claude.shutil.which", lambda name: "/usr/bin/claude")
    assert provider.is_available() is True
    monkeypatch.setattr("atc.agents.claude.shutil.which", lambda name: None)
    assert provider.is_available() is False

    assert _parse_claude_usage(None).total_tokens == 0
    usage = _parse_claude_usage(
        {
            "input_tokens": 100,
            "output_tokens": 40,
            "thinking_tokens": 15,
            "cache_read_input_tokens": 25,
        }
    )
    assert usage.input_tokens == 100
    assert usage.output_tokens == 40
    assert usage.thinking_tokens == 15
    assert usage.cache_read_tokens == 25
    assert usage.total_tokens == 140

    assert _normalize_claude_tool_params("bad") == {}
    normalized = _normalize_claude_tool_params(
        {"file_path": "src/a.py", "pattern": "foo", "query": "bar", "command": "pytest"}
    )
    assert normalized["Path"] == "src/a.py"
    assert normalized["Pattern"] == "foo"
    assert normalized["Query"] == "bar"
    assert normalized["command"] == "pytest"

    assert _extract_claude_error({"errors": ["bad schema", " ", "retry"]}, "err", 1) == (
        "bad schema; retry"
    )
    assert _extract_claude_error({"result": "boom"}, "stderr", 1) == "boom"
    assert _extract_claude_error({}, "stderr msg", 2) == "stderr msg"
    assert _extract_claude_error({}, "", 3) == "claude exited with code 3"


async def test_claude_list_models_and_quota() -> None:
    provider = ClaudeCodeAgentProvider()
    models = await provider.list_models()
    assert models == CLAUDE_MODELS
    assert models is not CLAUDE_MODELS
    assert await provider.fetch_quota("any") is None


async def test_claude_stream_json_happy_path_and_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    schema_file = tmp_path / "schema.json"
    schema_file.write_text('{"type":"object"}', encoding="utf-8")
    extra_a = tmp_path / "extra-a"
    extra_b = tmp_path / "extra-b"
    extra_a.mkdir()
    extra_b.mkdir()

    events: list[dict[str, Any]] = [
        {"type": "system", "subtype": "init", "session_id": "cl-sess-1"},
        {
            "type": "assistant",
            "session_id": "cl-sess-1",
            "message": {
                "usage": {"input_tokens": 20, "output_tokens": 10},
                "content": [
                    "ignored-non-dict",
                    {"type": "thinking", "thinking": "Considering options"},
                    {
                        "type": "tool_use",
                        "id": "tu-1",
                        "name": "Read",
                        "input": {"file_path": "src/app.py"},
                    },
                    {
                        "type": "tool_use",
                        "id": "tu-2",
                        "name": "Bash",
                        "input": {"command": "pytest -q"},
                    },
                    {"type": "text", "text": "Checking files."},
                ],
            },
        },
        {
            "type": "assistant",
            "session_id": "cl-sess-1",
            "message": {
                "content": "ignored-non-list",
            },
        },
        {
            "type": "user",
            "message": {
                "content": "ignored-non-list",
            },
        },
        {
            "type": "user",
            "message": {
                "content": [
                    "ignored-non-dict",
                    {"type": "text", "text": "noise"},
                    {"type": "tool_result", "tool_use_id": "unknown-id", "content": "ok"},
                    {"type": "tool_result", "tool_use_id": "tu-1", "content": "file body"},
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu-2",
                        "is_error": True,
                        "content": "failed",
                    },
                ],
            },
        },
        {
            "type": "result",
            "subtype": "success",
            "session_id": "cl-sess-1",
            "is_error": False,
            "result": '{"status": "done"}',
            "structured_output": {"status": "done"},
            "duration_ms": 1250,
            "num_turns": 2,
            "usage": {
                "input_tokens": 50,
                "output_tokens": 25,
                "cache_read_input_tokens": 10,
            },
        },
    ]

    fake_script = tmp_path / "fake_claude_stream.py"
    fake_script.write_text(
        f"lines = {json.dumps([json.dumps(e) for e in events])}\n"
        "print('not-json-banner', flush=True)\n"
        "print('', flush=True)\n"
        "for line in lines:\n"
        "    print(line, flush=True)\n",
        encoding="utf-8",
    )

    captured_cmds: list[tuple[str, ...]] = []
    orig_exec = asyncio.create_subprocess_exec

    async def patched_exec(*args: str, **kwargs: Any):
        captured_cmds.append(args)
        return await orig_exec(sys.executable, str(fake_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_exec)

    seen: list[dict[str, Any]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        seen.append(ev)

    provider = ClaudeCodeAgentProvider()
    res = await provider.run_turn(
        AgentTurnRequest(
            workdir=tmp_path,
            prompt="implement feature",
            schema_path=schema_file,
            timeout="5m",
            model="claude-sonnet-4-5",
            effort="high",
            resume_conv_id="old-sess",
            skip_permissions=True,
            add_dirs=[extra_a, extra_b],
        ),
        on_event=on_event,
    )

    cmd = captured_cmds[0]
    assert cmd[0] == "claude"
    assert "--output-format" in cmd and "stream-json" in cmd
    assert "--verbose" in cmd
    assert "--json-schema" in cmd
    assert "--model" in cmd and "claude-sonnet-4-5" in cmd
    assert "--effort" in cmd and "high" in cmd
    assert "--resume" in cmd and "old-sess" in cmd
    assert "--dangerously-skip-permissions" in cmd
    add_dir_indices = [i for i, tok in enumerate(cmd) if tok == "--add-dir"]
    assert [cmd[i + 1] for i in add_dir_indices] == [str(extra_a), str(extra_b)]

    assert res.status == "SUCCESS"
    assert res.conversation_id == "cl-sess-1"
    assert res.structured_output == {"status": "done"}
    assert res.usage.input_tokens == 50
    assert res.usage.output_tokens == 25
    assert res.usage.cache_read_tokens == 10
    assert res.usage.total_tokens == 75
    assert res.duration_seconds == 1.25
    assert res.num_turns == 2
    assert res.error == ""
    assert res.is_quota_error is False

    ev_types = [e["event"] for e in seen]
    assert ev_types[0] == "init"
    assert ev_types[-1] == "result"
    steps = [e["step_update"] for e in seen if e["event"] == "step_update"]
    assert len([s for s in steps if s.get("usage")]) == 1
    assert any(s["step_type"] == "thinking" and s["state"] == "DONE" for s in steps)
    assert any(
        s["step_type"] == "agent_response" and s["text_delta"] == "Checking files." for s in steps
    )
    read_done = next(s for s in steps if s.get("tool_name") == "Read" and s["state"] == "DONE")
    assert _extract_step_label(read_done) == "src/app.py"
    bash_err = next(s for s in steps if s.get("tool_name") == "Bash" and s["state"] == "ERROR")
    assert _extract_step_label(bash_err) == "pytest -q"
    assert (
        infer_step_stage(
            "tool_call",
            "bash",
            _extract_step_label(bash_err),
            current_stage="implement",
            turn_kind="implement",
        )
        == "test"
    )


async def test_claude_fallbacks_duration_usage_and_structured_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    schema_file = tmp_path / "schema.json"
    schema_file.write_text('{"type":"object"}', encoding="utf-8")

    events: list[dict[str, Any]] = [
        {
            "type": "assistant",
            "session_id": "cl-fallback",
            "message": {
                "usage": {"input_tokens": 11, "output_tokens": 4},
                "content": [
                    {
                        "type": "tool_use",
                        "id": "so-1",
                        "name": "StructuredOutput",
                        "input": {"verdict": "APPROVE"},
                    }
                ],
            },
        },
        {
            "type": "assistant",
            "session_id": "cl-fallback",
            "message": {
                "usage": {"input_tokens": 9, "output_tokens": 6},
                "content": [
                    {"type": "text", "text": "Plain final summary"},
                ],
            },
        },
        {
            "type": "assistant",
            "session_id": "cl-fallback",
            "message": {
                "usage": {"input_tokens": 5, "output_tokens": 2},
                "content": [
                    {"type": "thinking", "thinking": "Final thought"},
                ],
            },
        },
        {
            "type": "result",
            "session_id": "cl-fallback",
            "is_error": False,
        },
    ]

    fake_script = tmp_path / "fake_claude_fallback.py"
    fake_script.write_text(
        f"lines = {json.dumps([json.dumps(e) for e in events])}\n"
        "for line in lines:\n"
        "    print(line, flush=True)\n",
        encoding="utf-8",
    )

    orig_exec = asyncio.create_subprocess_exec

    async def patched_exec(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(fake_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_exec)

    seen: list[dict[str, Any]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        seen.append(ev)

    provider = ClaudeCodeAgentProvider()
    res = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="review", schema_path=schema_file, timeout="1m"),
        on_event=on_event,
    )
    assert res.status == "SUCCESS"
    assert res.structured_output == {"verdict": "APPROVE"}
    assert res.response_text == "Plain final summary"
    assert res.usage.input_tokens == 25
    assert res.usage.output_tokens == 12
    assert res.usage.total_tokens == 37
    assert res.duration_seconds >= 0.0
    assert res.num_turns == 1

    # Dangling StructuredOutput tool_use finalized to DONE on rc == 0
    steps = [e["step_update"] for e in seen if e["event"] == "step_update"]
    assert any(
        s.get("tool_name") == "StructuredOutput" and s["state"] == "DONE" for s in steps
    )


async def test_claude_legacy_json_and_error_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Legacy single-line JSON without "type" key
    legacy_payload = {
        "session_id": "legacy-1",
        "is_error": False,
        "result": "Legacy reply",
        "duration_ms": 500,
        "num_turns": 1,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    legacy_script = tmp_path / "fake_claude_legacy.py"
    legacy_script.write_text(f"print({json.dumps(json.dumps(legacy_payload))})\n", encoding="utf-8")

    # Error payload with subtype=error_max_turns, errors list, quota stderr, and dangling tool
    err_events = [
        {
            "type": "assistant",
            "session_id": "err-1",
            "message": {
                "content": [
                    {"type": "tool_use", "id": "t-open", "name": "Bash", "input": {"command": "ls"}}
                ]
            },
        },
        {
            "type": "result",
            "subtype": "error_max_turns",
            "session_id": "err-1",
            "errors": ["Reached max turns"],
        },
    ]
    err_script = tmp_path / "fake_claude_err.py"
    err_script.write_text(
        "import sys\n"
        f"for line in {json.dumps([json.dumps(e) for e in err_events])}:\n"
        "    print(line, flush=True)\n"
        "print('HTTP 429 rate limit reached', file=sys.stderr, flush=True)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )

    # Non-JSON stdout error fallback
    raw_err_script = tmp_path / "fake_claude_raw.py"
    raw_err_script.write_text(
        "import sys\nprint('plain error output', flush=True)\nsys.exit(2)\n",
        encoding="utf-8",
    )

    orig_exec = asyncio.create_subprocess_exec
    current_script = legacy_script

    async def patched_exec(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(current_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_exec)

    provider = ClaudeCodeAgentProvider()
    res_legacy = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="hi", schema_path=None, timeout="1m")
    )
    assert res_legacy.status == "SUCCESS"
    assert res_legacy.conversation_id == "legacy-1"
    assert res_legacy.response_text == "Legacy reply"
    assert res_legacy.duration_seconds == 0.5

    seen_err: list[dict[str, Any]] = []

    async def on_err_event(ev: dict[str, Any]) -> None:
        seen_err.append(ev)

    current_script = err_script
    res_err = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="hi", schema_path=None, timeout="1m"),
        on_event=on_err_event,
    )
    assert res_err.status == "ERROR"
    assert res_err.error == "Reached max turns"
    assert res_err.is_quota_error is True
    assert res_err.return_code == 1
    assert any(
        e["event"] == "step_update" and e["step_update"]["state"] == "ERROR" for e in seen_err
    )

    current_script = raw_err_script
    res_raw = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="hi", schema_path=None, timeout="1m")
    )
    assert res_raw.status == "ERROR"
    assert res_raw.response_text == "plain error output"
    assert res_raw.return_code == 2


async def test_claude_timeout_and_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slow_script = tmp_path / "fake_claude_slow.py"
    slow_script.write_text(
        "import json, sys, time\n"
        "print(json.dumps({'type': 'system', 'session_id': 'cl-slow'}), flush=True)\n"
        "print(json.dumps({'type': 'assistant', 'session_id': 'cl-slow', 'message': {"
        "'usage': {'input_tokens': 7, 'output_tokens': 3}, "
        "'content': [{'type': 'text', 'text': 'working...'}]}}), flush=True)\n"
        "print('429 approaching', file=sys.stderr, flush=True)\n"
        "time.sleep(10)\n",
        encoding="utf-8",
    )

    orig_exec = asyncio.create_subprocess_exec

    async def patched_exec(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(slow_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_exec)

    provider = ClaudeCodeAgentProvider()
    res = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="slow", schema_path=None, timeout="0.15s")
    )
    assert res.status == "ERROR"
    assert res.conversation_id == "cl-slow"
    assert res.response_text == "working..."
    assert res.usage.total_tokens == 10
    assert res.num_turns == 1
    assert res.error == "claude timed out after 0.15s"
    assert res.is_quota_error is True
    assert res.duration_seconds > 0.0
    assert res.return_code != 0

    started = asyncio.Event()

    async def on_event(ev: dict[str, Any]) -> None:
        if ev.get("event") == "init":
            started.set()

    task = asyncio.create_task(
        provider.run_turn(
            AgentTurnRequest(workdir=tmp_path, prompt="slow", schema_path=None, timeout="10s"),
            on_event=on_event,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
