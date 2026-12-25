"""Tests for CodexAgentProvider streaming, flags, resume, timeouts, and error handling."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from atc.agents.base import AgentTurnRequest
from atc.agents.codex import (
    CODEX_MODELS,
    CodexAgentProvider,
    _codex_item_step_fields,
    _extract_codex_event_error,
    _parse_codex_usage,
)
from atc.coordinator import _extract_step_label
from atc.progress import infer_step_stage


def test_codex_metadata_and_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = CodexAgentProvider()
    assert provider.name == "codex"
    assert provider.experimental is False

    monkeypatch.setattr("atc.agents.codex.shutil.which", lambda name: "/usr/bin/codex")
    assert provider.is_available() is True
    monkeypatch.setattr("atc.agents.codex.shutil.which", lambda name: None)
    assert provider.is_available() is False

    assert _parse_codex_usage(None).total_tokens == 0
    usage = _parse_codex_usage(
        {
            "input_tokens": 100,
            "output_tokens": 30,
            "reasoning_output_tokens": 20,
            "cached_input_tokens": 50,
        }
    )
    assert usage.input_tokens == 100
    assert usage.output_tokens == 30
    assert usage.thinking_tokens == 20
    assert usage.cache_read_tokens == 50
    assert usage.total_tokens == 130

    assert _codex_item_step_fields({"type": "command_execution", "command": "pytest"}) == (
        "tool_call",
        "shell",
        {"parameters": {"command": "pytest"}},
        "",
    )
    assert _codex_item_step_fields(
        {"type": "file_change", "changes": [{"path": "a.py"}, {"path": "b.py"}]}
    ) == ("tool_call", "edit", {"parameters": {"Path": "a.py, b.py"}}, "")
    assert _codex_item_step_fields(
        {"type": "mcp_tool_call", "tool": "search", "arguments": {"q": "atc"}}
    ) == ("tool_call", "search", {"parameters": {"q": "atc"}}, "")
    assert _codex_item_step_fields({"type": "web_search", "query": "codex jsonl"}) == (
        "tool_call",
        "web_search",
        {"parameters": {"Query": "codex jsonl"}},
        "",
    )
    assert _codex_item_step_fields({"type": "reasoning"}) == ("thinking", "", None, "")
    assert _codex_item_step_fields({"type": "agent_message", "text": "hello"}) == (
        "agent_response",
        "",
        None,
        "hello",
    )
    assert _codex_item_step_fields({"type": "todo_list"}) == ("plan", "plan", None, "")
    assert _codex_item_step_fields({"type": "error"}) == ("error", "", None, "")
    assert _codex_item_step_fields({"type": "custom_item"}) == ("custom_item", "", None, "")

    assert _extract_codex_event_error({"error": {"message": "bad request"}}) == "bad request"
    assert _extract_codex_event_error({"error": "plain err"}) == "plain err"
    assert _extract_codex_event_error({"message": "fallback msg"}) == "fallback msg"
    assert _extract_codex_event_error({}) == ""


async def test_codex_list_models_and_quota() -> None:
    provider = CodexAgentProvider()
    models = await provider.list_models()
    assert models == CODEX_MODELS
    assert models is not CODEX_MODELS
    assert await provider.fetch_quota("any") is None


async def test_codex_stream_happy_path_and_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    schema_file = tmp_path / "schema.json"
    schema_file.write_text('{"type":"object"}', encoding="utf-8")
    extra_dir = tmp_path / "main-repo"
    extra_dir.mkdir()

    events: list[dict[str, Any]] = [
        {"type": "thread.started", "thread_id": "cx-thread-1"},
        {"type": "turn.started"},
        {"type": "item.started", "item": {"id": "it-plan", "type": "todo_list"}},
        {"type": "item.completed", "item": {"id": "it-plan", "type": "todo_list"}},
        {"type": "item.completed", "item": {"id": "it-think", "type": "reasoning"}},
        {
            "type": "item.started",
            "item": {"id": "it-cmd-1", "type": "command_execution", "command": "pytest -q"},
        },
        {
            "type": "item.updated",
            "item": {"id": "it-cmd-1", "type": "command_execution", "command": "pytest -q"},
        },
        {
            "type": "item.completed",
            "item": {
                "id": "it-cmd-1",
                "type": "command_execution",
                "command": "pytest -q",
                "exit_code": 0,
            },
        },
        {
            "type": "item.completed",
            "item": {
                "id": "it-cmd-2",
                "type": "command_execution",
                "command": "ruff check .",
                "exit_code": 1,
            },
        },
        {
            "type": "item.completed",
            "item": {"id": "it-file", "type": "file_change", "changes": [{"path": "src/a.py"}]},
        },
        {
            "type": "item.completed",
            "item": {"id": "it-mcp", "type": "mcp_tool_call", "tool": "fetch", "arguments": {}},
        },
        {
            "type": "item.completed",
            "item": {"id": "it-web", "type": "web_search", "query": "python 3.12"},
        },
        {
            "type": "item.completed",
            "item": {"id": "it-custom", "type": "mystery"},
        },
        {
            "type": "item.completed",
            "item": {"id": "it-msg-1", "type": "agent_message", "text": "Interim note"},
        },
        {
            "type": "turn.completed",
            "usage": {
                "input_tokens": 40,
                "output_tokens": 10,
                "cached_input_tokens": 15,
                "reasoning_output_tokens": 5,
            },
        },
        {"type": "turn.started"},
        {
            "type": "item.completed",
            "item": {"id": "it-msg-2", "type": "agent_message", "text": '{"ok": true}'},
        },
        {
            "type": "turn.completed",
            "usage": {
                "input_tokens": 20,
                "output_tokens": 5,
                "cached_input_tokens": 5,
                "reasoning_output_tokens": 3,
            },
        },
    ]

    fake_script = tmp_path / "fake_codex_stream.py"
    fake_script.write_text(
        f"lines = {json.dumps([json.dumps(e) for e in events])}\n"
        "print('banner', flush=True)\n"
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

    provider = CodexAgentProvider()
    res = await provider.run_turn(
        AgentTurnRequest(
            workdir=tmp_path,
            prompt="implement change",
            schema_path=schema_file,
            timeout="5m",
            model="gpt-5",
            effort="high",
            skip_permissions=True,
            add_dirs=[extra_dir],
        ),
        on_event=on_event,
    )

    cmd = captured_cmds[0]
    assert cmd[:3] == ("codex", "exec", "--json")
    assert "--output-schema" in cmd and str(schema_file) in cmd
    assert "--model" in cmd and "gpt-5" in cmd
    assert "-c" in cmd and 'model_reasoning_effort="high"' in cmd
    assert "--add-dir" in cmd and str(extra_dir) in cmd
    assert "--dangerously-bypass-approvals-and-sandbox" in cmd
    assert cmd[-1] == "implement change"
    assert "resume" not in cmd

    assert res.status == "SUCCESS"
    assert res.conversation_id == "cx-thread-1"
    assert res.structured_output == {"ok": True}
    assert res.usage.input_tokens == 60
    assert res.usage.output_tokens == 15
    assert res.usage.cache_read_tokens == 20
    assert res.usage.thinking_tokens == 8
    assert res.usage.total_tokens == 75
    assert res.num_turns == 2
    assert res.duration_seconds >= 0.0
    assert res.error == ""
    assert res.is_quota_error is False

    assert seen[0]["event"] == "init"
    assert seen[-1]["event"] == "result"
    steps = [e["step_update"] for e in seen if e["event"] == "step_update"]
    cmd1_steps = [
        s
        for s in steps
        if s.get("tool_info", {}).get("parameters", {}).get("command") == "pytest -q"
    ]
    assert [s["state"] for s in cmd1_steps] == ["RUNNING", "RUNNING", "DONE"]
    assert len({s["step_index"] for s in cmd1_steps}) == 1
    assert _extract_step_label(cmd1_steps[-1]) == "pytest -q"
    assert (
        infer_step_stage(
            "tool_call",
            "shell",
            _extract_step_label(cmd1_steps[-1]),
            current_stage="implement",
            turn_kind="implement",
        )
        == "test"
    )
    cmd2_done = next(
        s
        for s in steps
        if s.get("tool_info", {}).get("parameters", {}).get("command") == "ruff check ."
    )
    assert cmd2_done["state"] == "ERROR"


async def test_codex_resume_places_flags_before_resume_and_lazy_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [
        {
            "type": "item.completed",
            "item": {"id": "m1", "type": "agent_message", "text": "Resumed"},
        },
        {"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 2}},
    ]
    fake_script = tmp_path / "fake_codex_resume.py"
    fake_script.write_text(
        f"lines = {json.dumps([json.dumps(e) for e in events])}\n"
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

    provider = CodexAgentProvider()
    res = await provider.run_turn(
        AgentTurnRequest(
            workdir=tmp_path,
            prompt="continue",
            schema_path=None,
            timeout="1m",
            model="o3",
            effort="medium",
            resume_conv_id="cx-prev",
            add_dirs=[tmp_path / "extra"],
        ),
        on_event=on_event,
    )

    cmd = captured_cmds[0]
    resume_idx = cmd.index("resume")
    assert cmd.index("--model") < resume_idx
    assert cmd.index("-c") < resume_idx
    assert cmd.index("--add-dir") < resume_idx
    assert cmd[resume_idx:] == ("resume", "cx-prev", "continue")
    assert res.status == "SUCCESS"
    assert res.conversation_id == "cx-prev"
    assert res.response_text == "Resumed"
    assert seen[0] == {"event": "init", "conversation_id": "cx-prev"}


async def test_codex_error_events_and_quota_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [
        {"type": "thread.started", "thread_id": "cx-err"},
        {
            "type": "item.completed",
            "item": {"id": "e1", "type": "error", "message": "tool crashed"},
        },
        {"type": "turn.failed", "error": {"message": "HTTP 429 quota exceeded"}},
        {"type": "error", "message": "stream aborted"},
    ]
    err_script = tmp_path / "fake_codex_err.py"
    err_script.write_text(
        "import sys\n"
        f"for line in {json.dumps([json.dumps(e) for e in events])}:\n"
        "    print(line, flush=True)\n"
        "print('rate limit stderr', file=sys.stderr, flush=True)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )

    bare_err_script = tmp_path / "fake_codex_bare.py"
    bare_err_script.write_text("import sys\nsys.exit(3)\n", encoding="utf-8")

    orig_exec = asyncio.create_subprocess_exec
    current = err_script

    async def patched_exec(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(current), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_exec)

    provider = CodexAgentProvider()
    res = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="run", schema_path=None, timeout="1m")
    )
    assert res.status == "ERROR"
    assert res.error == "tool crashed; HTTP 429 quota exceeded; stream aborted"
    assert res.is_quota_error is True
    assert res.return_code == 1

    current = bare_err_script
    res_bare = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="run", schema_path=None, timeout="1m")
    )
    assert res_bare.status == "ERROR"
    assert res_bare.error == "codex exited with code 3"
    assert res_bare.num_turns == 0


async def test_codex_timeout_and_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slow_script = tmp_path / "fake_codex_slow.py"
    slow_script.write_text(
        "import json, sys, time\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'cx-slow'}), flush=True)\n"
        "print(json.dumps({'type': 'turn.started'}), flush=True)\n"
        "print(json.dumps({'type': 'item.completed', 'item': {"
        "'id': 'm1', 'type': 'agent_message', 'text': 'partial'}}), flush=True)\n"
        "print('429 rate limited', file=sys.stderr, flush=True)\n"
        "time.sleep(10)\n",
        encoding="utf-8",
    )

    orig_exec = asyncio.create_subprocess_exec

    async def patched_exec(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(slow_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_exec)

    provider = CodexAgentProvider()
    res = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="slow", schema_path=None, timeout="0.15s")
    )
    assert res.status == "ERROR"
    assert res.conversation_id == "cx-slow"
    assert res.response_text == "partial"
    assert res.num_turns == 1
    assert res.error == "codex timed out after 0.15s"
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
