"""Tests for AgyAgentProvider parsing, streaming, and provider registries."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from atc.agents import (
    AgentRegistry,
    AgentTurnRequest,
    AgyAgentProvider,
    ClaudeCodeAgentProvider,
    CodexAgentProvider,
    seconds_until_reset,
)
from atc.agents.agy import (
    extract_structured_output,
    is_quota_error_text,
    parse_models_output,
    parse_stream_event,
    parse_usage_json,
)
from atc.providers import TaskProviderRegistry

SAMPLE_USAGE = json.dumps(
    {
        "status": "SUCCESS",
        "command": {
            "name": "usage",
            "data": {
                "groups": [
                    {
                        "name": "Gemini Models",
                        "description": "Gemini",
                        "buckets": [
                            {
                                "id": "gemini-weekly",
                                "name": "Weekly Limit Remaining",
                                "window": "weekly",
                                "remaining_fraction": 0.893,
                                "reset_time": "2026-12-23T16:37:47Z",
                            },
                            {
                                "id": "gemini-5h",
                                "name": "Five Hour Limit Remaining",
                                "window": "5h",
                                "remaining_fraction": 0.991,
                                "reset_time": "2026-12-17T18:02:06Z",
                            },
                        ],
                    },
                    {
                        "name": "Claude and GPT models",
                        "description": "3P",
                        "buckets": [
                            {
                                "id": "3p-weekly",
                                "name": "Weekly Limit Remaining",
                                "window": "weekly",
                                "remaining_fraction": 1,
                            },
                            {
                                "id": "3p-5h",
                                "name": "Five Hour Limit Remaining",
                                "window": "5h",
                                "remaining_fraction": 1,
                            },
                        ],
                    },
                ]
            },
        },
    }
)


def test_parse_usage_json_with_and_without_reset_time() -> None:
    rep1 = parse_usage_json(SAMPLE_USAGE, "Gemini Models")
    assert rep1.weekly_pct == 89
    assert rep1.five_h_pct == 99
    assert rep1.five_h_reset == "2026-12-17T18:02:06Z"

    rep2 = parse_usage_json(SAMPLE_USAGE, "Claude and GPT models")
    assert rep2.weekly_pct == 100
    assert rep2.five_h_pct == 100
    assert rep2.five_h_reset is None

    with pytest.raises(ValueError, match="not found"):
        parse_usage_json(SAMPLE_USAGE, "Nonexistent Group")


def test_seconds_until_reset_and_helpers() -> None:
    now = datetime(2026, 12, 17, 17, 0, 0, tzinfo=UTC)
    assert seconds_until_reset("2026-12-17T18:00:00Z", now=now) == 3600
    assert seconds_until_reset("2026-12-17T16:00:00Z", now=now) == 0
    assert seconds_until_reset(None, now=now) == 300

    assert parse_stream_event("not json") is None
    assert parse_stream_event('{"event":"init","conversation_id":"abc"}') == {
        "event": "init",
        "conversation_id": "abc",
    }
    assert extract_structured_output({"response": '{"ok": true}'}) == {"ok": True}
    assert is_quota_error_text("HTTP 429 Resource_Exhausted") is True
    assert is_quota_error_text("syntax error") is False


def test_registries_builtin_and_custom() -> None:
    agents = AgentRegistry(load_entry_points=False)
    assert agents.get("agy").name == "agy"
    listed = agents.list_providers()
    assert [p["name"] for p in listed] == ["agy", "claude", "codex", "cursor", "grok"]
    exp_map = {p["name"]: p["experimental"] for p in listed}
    assert exp_map == {
        "agy": False,
        "claude": True,
        "codex": True,
        "cursor": True,
        "grok": True,
    }

    providers = TaskProviderRegistry(load_entry_points=False)
    assert providers.get("github").name == "github"
    assert providers.get("azdo").name == "azdo"
    assert [p["name"] for p in providers.list_providers()] == ["github", "local", "azdo"]

    with pytest.raises(KeyError, match="Unknown agent provider"):
        agents.get("missing")
    with pytest.raises(KeyError, match="Unknown task provider"):
        providers.get("missing")


def test_parse_models_output_handles_spinner_and_tabs() -> None:
    raw = (
        "\r⠋ Fetching available models...\r⠙ Fetching available models..."
        "\rgemini-4-neon-high\tGemini 4 Neon (High)\n"
        "claude-opus-5-5-high           Claude Opus 5.5 (High)\n"
    )
    models = parse_models_output(raw)
    assert models == [
        {"id": "gemini-4-neon-high", "label": "Gemini 4 Neon (High)"},
        {"id": "claude-opus-5-5-high", "label": "Claude Opus 5.5 (High)"},
    ]


async def test_run_turn_handles_large_lines_and_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify >64KB NDJSON lines and event callbacks work end-to-end."""
    fake_script = tmp_path / "fake_agy.py"
    events = [
        {"event": "init", "conversation_id": "conv-large"},
        {
            "event": "step_update",
            "step_update": {
                "conversation_id": "conv-large",
                "step_index": 1,
                "state": "DONE",
                "step_type": "agent_response",
                "text_delta": "x" * 100_000,
                "usage": {
                    "input_tokens": 200,
                    "output_tokens": 50,
                    "thinking_tokens": 10,
                    "cache_read_tokens": 40,
                    "total_tokens": 250,
                },
            },
        },
        {
            "event": "result",
            "result": {
                "conversation_id": "conv-large",
                "status": "SUCCESS",
                "response": '{"ok": true}',
                "duration_seconds": 1.5,
                "num_turns": 1,
                "usage": {
                    "input_tokens": 200,
                    "output_tokens": 50,
                    "thinking_tokens": 10,
                    "cache_read_tokens": 40,
                    "total_tokens": 250,
                },
            },
        },
    ]
    fake_script.write_text(
        "import sys\n"
        f"lines = {json.dumps([json.dumps(e) for e in events])}\n"
        "for line in lines:\n"
        "    print(line, flush=True)\n",
        encoding="utf-8",
    )

    schema_file = tmp_path / "schema.json"
    schema_file.write_text('{"type":"object"}', encoding="utf-8")

    orig_exec = asyncio.create_subprocess_exec

    async def patched_exec(*args: str, **kwargs):
        assert args[0] == "agy"
        return await orig_exec(sys.executable, str(fake_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_exec)

    seen_events: list[str] = []

    async def on_event(ev: dict) -> None:
        seen_events.append(str(ev.get("event")))

    provider = AgyAgentProvider()
    res = await provider.run_turn(
        AgentTurnRequest(
            workdir=tmp_path,
            prompt="test",
            schema_path=schema_file,
            timeout="1m",
        ),
        on_event=on_event,
    )
    assert res.status == "SUCCESS"
    assert res.conversation_id == "conv-large"
    assert res.structured_output == {"ok": True}
    assert res.usage.total_tokens == 250
    assert seen_events == ["init", "step_update", "result"]


async def test_run_turn_resume_avoids_cumulative_double_count_and_passes_add_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `--add-dir` forwarding and `--resume` per-turn token/duration calculation."""
    fake_script = tmp_path / "fake_agy_resume.py"
    events = [
        {"event": "init", "conversation_id": "conv-1"},
        {
            "event": "step_update",
            "step_update": {
                "conversation_id": "conv-1",
                "step_index": 94,
                "state": "DONE",
                "step_type": "agent_response",
                "usage": {
                    "input_tokens": 120,
                    "output_tokens": 30,
                    "thinking_tokens": 10,
                    "cache_read_tokens": 500,
                    "total_tokens": 150,
                },
            },
        },
        {
            "event": "result",
            "result": {
                "conversation_id": "conv-1",
                "status": "SUCCESS",
                "response": '{"ok": true}',
                # Simulated cumulative totals from earlier turns in the same conversation
                "duration_seconds": 767.0,
                "num_turns": 2,
                "usage": {
                    "input_tokens": 9999,
                    "output_tokens": 999,
                    "thinking_tokens": 500,
                    "cache_read_tokens": 9000,
                    "total_tokens": 10998,
                },
            },
        },
    ]
    fake_script.write_text(
        "import sys\n"
        f"lines = {json.dumps([json.dumps(e) for e in events])}\n"
        "for line in lines:\n"
        "    print(line, flush=True)\n",
        encoding="utf-8",
    )

    schema_file = tmp_path / "schema.json"
    schema_file.write_text('{"type":"object"}', encoding="utf-8")
    extra_dir = tmp_path / "main-repo"
    extra_dir.mkdir()

    captured_cmds: list[tuple[str, ...]] = []
    orig_exec = asyncio.create_subprocess_exec

    async def patched_exec(*args: str, **kwargs):
        captured_cmds.append(args)
        return await orig_exec(sys.executable, str(fake_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_exec)

    provider = AgyAgentProvider()
    res = await provider.run_turn(
        AgentTurnRequest(
            workdir=tmp_path,
            prompt="fix",
            schema_path=schema_file,
            timeout="5m",
            mode="accept-edits",
            resume_conv_id="conv-1",
            add_dirs=[extra_dir],
        )
    )
    assert "--add-dir" in captured_cmds[0]
    assert str(extra_dir) in captured_cmds[0]
    assert "--resume" in captured_cmds[0]
    assert res.usage.total_tokens == 150
    assert res.usage.input_tokens == 120
    assert res.duration_seconds < 10.0

    # Fresh turn with empty result usage falls back to step_total
    events_fresh = [
        {
            "event": "step_update",
            "step_update": {
                "step_index": 1,
                "state": "DONE",
                "step_type": "agent_response",
                "usage": {"input_tokens": 50, "output_tokens": 10, "total_tokens": 60},
            },
        },
        {
            "event": "result",
            "result": {"conversation_id": "conv-fresh", "status": "SUCCESS", "response": "{}"},
        },
    ]
    fake_script.write_text(
        "import sys\n"
        f"lines = {json.dumps([json.dumps(e) for e in events_fresh])}\n"
        "for line in lines:\n"
        "    print(line, flush=True)\n",
        encoding="utf-8",
    )
    res_fresh = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="hi", schema_path=schema_file, timeout="1m")
    )
    assert res_fresh.usage.total_tokens == 60


async def test_run_turn_without_schema_path_omits_json_schema_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Conversational follow-up turns omit `--json-schema` when `schema_path=None`."""
    fake_script = tmp_path / "fake_agy_freeform.py"
    events = [
        {"event": "init", "conversation_id": "conv-chat"},
        {
            "event": "step_update",
            "step_update": {
                "step_index": 1,
                "state": "DONE",
                "step_type": "agent_response",
                "text_delta": "All fixed on 3.13!",
                "usage": {"input_tokens": 30, "output_tokens": 12, "total_tokens": 42},
            },
        },
        {
            "event": "result",
            "result": {
                "conversation_id": "conv-chat",
                "status": "SUCCESS",
                "response": "All fixed on 3.13!",
                "duration_seconds": 0.4,
                "num_turns": 1,
            },
        },
    ]
    fake_script.write_text(
        "import sys\n"
        f"lines = {json.dumps([json.dumps(e) for e in events])}\n"
        "for line in lines:\n"
        "    print(line, flush=True)\n",
        encoding="utf-8",
    )

    captured_cmds: list[tuple[str, ...]] = []
    orig_exec = asyncio.create_subprocess_exec

    async def patched_exec(*args: str, **kwargs):
        captured_cmds.append(args)
        return await orig_exec(sys.executable, str(fake_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_exec)

    provider = AgyAgentProvider()
    res = await provider.run_turn(
        AgentTurnRequest(
            workdir=tmp_path,
            prompt="Check why CI failed",
            schema_path=None,
            timeout="5m",
            resume_conv_id="conv-chat",
        )
    )
    assert "--json-schema" not in captured_cmds[0]
    assert "--resume" in captured_cmds[0]
    assert res.status == "SUCCESS"
    assert res.response_text == "All fixed on 3.13!"
    assert res.structured_output is None
    assert res.usage.total_tokens == 42


async def test_claude_and_codex_providers_with_and_without_schema_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover optional `schema_path` in ClaudeCodeAgentProvider and CodexAgentProvider."""
    schema_file = tmp_path / "schema.json"
    schema_file.write_text('{"type":"object"}', encoding="utf-8")

    claude_script = tmp_path / "fake_claude.py"
    claude_payload = {
        "session_id": "claude-s1",
        "is_error": False,
        "result": "Claude reply",
        "duration_ms": 250,
        "num_turns": 1,
        "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 2},
    }
    claude_script.write_text(
        f"import json\nprint(json.dumps({claude_payload!r}))\n",
        encoding="utf-8",
    )

    codex_script = tmp_path / "fake_codex.py"
    codex_events = [
        {"type": "thread.started", "thread_id": "codex-t1"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "Codex reply"}},
        {"type": "turn.completed", "usage": {"input_tokens": 12, "output_tokens": 6}},
    ]
    codex_script.write_text(
        "import sys\n"
        f"lines = {json.dumps([json.dumps(e) for e in codex_events])}\n"
        "for line in lines:\n"
        "    print(line, flush=True)\n",
        encoding="utf-8",
    )

    captured: list[tuple[str, ...]] = []
    orig_exec = asyncio.create_subprocess_exec

    async def patched_exec(*args: str, **kwargs):
        captured.append(args)
        target = claude_script if args[0] == "claude" else codex_script
        return await orig_exec(sys.executable, str(target), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_exec)

    claude = ClaudeCodeAgentProvider()
    res_cl_schema = await claude.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="hi", schema_path=schema_file, timeout="1m")
    )
    assert "--json-schema" in captured[-1]
    assert res_cl_schema.response_text == "Claude reply"

    res_cl_chat = await claude.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="hi", schema_path=None, timeout="1m")
    )
    assert "--json-schema" not in captured[-1]
    assert res_cl_chat.response_text == "Claude reply"

    codex = CodexAgentProvider()
    res_cx_schema = await codex.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="hi", schema_path=schema_file, timeout="1m")
    )
    assert "--output-schema" in captured[-1]
    assert res_cx_schema.response_text == "Codex reply"

    res_cx_chat = await codex.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="hi", schema_path=None, timeout="1m")
    )
    assert "--output-schema" not in captured[-1]
    assert res_cx_chat.response_text == "Codex reply"


async def test_agy_preserves_stderr_and_denied_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AgyAgentProvider retains stderr on SUCCESS and surfaces denied_actions."""
    from atc.agents.agy import _format_denied_actions

    assert _format_denied_actions(None) == ""
    assert _format_denied_actions([]) == ""
    assert _format_denied_actions(["   "]) == ""
    assert _format_denied_actions(
        [
            {"reason": "blocked " + ("x" * 140)},
            {"action": "shell"},
            {"foo": "bar"},
            "ignored-fourth",
        ]
    ).startswith("denied actions: blocked ")
    assert "shell" in _format_denied_actions([{"action": "shell"}])
    assert '"foo": "bar"' in _format_denied_actions([{"foo": "bar"}])

    schema_file = tmp_path / "schema.json"
    schema_file.write_text('{"type":"object"}', encoding="utf-8")
    fake_script = tmp_path / "fake_agy_denied.py"
    events = [
        {
            "event": "result",
            "result": {
                "conversation_id": "conv-denied",
                "status": "SUCCESS",
                "response": "",
                "denied_actions": ["run_command: which claude"],
            },
        }
    ]
    fake_script.write_text(
        "import sys\n"
        "print('stderr diagnostic line', file=sys.stderr, flush=True)\n"
        f"lines = {json.dumps([json.dumps(e) for e in events])}\n"
        "for line in lines:\n"
        "    print(line, flush=True)\n",
        encoding="utf-8",
    )

    orig_exec = asyncio.create_subprocess_exec

    async def patched_exec(*args: str, **kwargs):
        return await orig_exec(sys.executable, str(fake_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_exec)

    provider = AgyAgentProvider()
    res = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="review", schema_path=schema_file, timeout="1m")
    )
    assert res.status == "SUCCESS"
    assert res.structured_output is None
    assert res.stderr == "stderr diagnostic line"
    assert res.error == "denied actions: run_command: which claude"

    # Without a result event, stderr is still captured in both error and stderr
    empty_script = tmp_path / "fake_agy_no_result.py"
    empty_script.write_text(
        "import sys\nprint('fatal stderr', file=sys.stderr, flush=True)\nsys.exit(1)\n",
        encoding="utf-8",
    )

    async def patched_empty(*args: str, **kwargs):
        return await orig_exec(sys.executable, str(empty_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_empty)
    res_empty = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="review", schema_path=schema_file, timeout="1m")
    )
    assert res_empty.status == "ERROR"
    assert res_empty.stderr == "fatal stderr"
    assert res_empty.error == "fatal stderr"


async def test_agents_wrap_and_fail_closed_with_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All agent providers wrap commands when sandboxed and fail closed when unavailable."""
    import shutil

    from atc.sandbox import SandboxConfig

    workdir = tmp_path / "wt"
    workdir.mkdir()
    schema_file = tmp_path / "schema.json"
    schema_file.write_text('{"type":"object"}', encoding="utf-8")

    # 1) Unavailable sandbox fails closed without invoking subprocess
    orig_exec = asyncio.create_subprocess_exec
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    unavailable_cfg = SandboxConfig(mode="docker")
    called = False

    async def fail_exec(*args: str, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("should not invoke subprocess when sandbox is unavailable")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fail_exec)
    for agent in (AgyAgentProvider(), ClaudeCodeAgentProvider(), CodexAgentProvider()):
        res = await agent.run_turn(
            AgentTurnRequest(
                workdir=workdir,
                prompt="hi",
                schema_path=schema_file,
                timeout="1m",
                sandbox=unavailable_cfg,
            )
        )
        assert res.status == "ERROR"
        assert "unavailable" in res.error
        assert called is False

    # 2) Available docker sandbox wraps command and mounts schema read-only
    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None
    )
    docker_cfg = SandboxConfig(mode="docker", network="agents-only", image="python:3.12-slim")

    fake_agy = tmp_path / "agy_ok.py"
    fake_agy.write_text(
        "import json\n"
        'print(json.dumps({"event":"result","result":{"status":"SUCCESS","response":"{}"}}))\n',
        encoding="utf-8",
    )
    fake_claude = tmp_path / "claude_ok.py"
    fake_claude.write_text(
        "import json\n"
        'print(json.dumps({"session_id":"c1","is_error":False,"result":"ok"}))\n',
        encoding="utf-8",
    )
    fake_codex = tmp_path / "codex_ok.py"
    fake_codex.write_text(
        "import json\n"
        'print(json.dumps({"type":"item.completed","item":{"type":"agent_message","text":"ok"}}))\n',
        encoding="utf-8",
    )

    captured: list[tuple[str, ...]] = []

    async def wrapped_exec(*args: str, **kwargs):
        captured.append(args)
        assert args[0] == "docker"
        assert f"{schema_file.resolve()}:{schema_file.resolve()}:ro" in args
        idx = args.index("python:3.12-slim")
        inner = args[idx + 1]
        script = fake_agy if inner == "agy" else fake_claude if inner == "claude" else fake_codex
        return await orig_exec(sys.executable, str(script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", wrapped_exec)
    for agent in (AgyAgentProvider(), ClaudeCodeAgentProvider(), CodexAgentProvider()):
        res = await agent.run_turn(
            AgentTurnRequest(
                workdir=workdir,
                prompt="hi",
                schema_path=schema_file,
                timeout="1m",
                sandbox=docker_cfg,
            )
        )
        assert res.status == "SUCCESS"
    assert len(captured) == 3

