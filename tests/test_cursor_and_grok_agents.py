"""Tests for CursorAgentProvider, GrokAgentProvider, and shared agent helpers."""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

import atc.agents.cursor as cursor_mod
import atc.agents.grok as grok_mod
from atc.agents import (
    AgentTurnRequest,
    CursorAgentProvider,
    GrokAgentProvider,
    extract_json_from_text,
    parse_timeout_seconds,
    parse_token_usage,
)
from atc.agents.cursor import (
    CURSOR_MODELS,
    parse_cursor_models_output,
    resolve_cursor_executable,
)
from atc.agents.grok import (
    GROK_MODELS,
    parse_grok_models_output,
    resolve_grok_executable,
)
from atc.cli import main


def _write_fake_script(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def _make_which_patch(installed: set[str]):
    def fake_which(name: str) -> str | None:
        return f"/usr/local/bin/{name}" if name in installed else None

    return fake_which


def test_parse_timeout_seconds() -> None:
    assert parse_timeout_seconds("") is None
    assert parse_timeout_seconds("   ") is None
    assert parse_timeout_seconds("90") == 90.0
    assert parse_timeout_seconds("0") is None
    assert parse_timeout_seconds("-5") is None
    assert parse_timeout_seconds("500ms") == pytest.approx(0.5)
    assert parse_timeout_seconds("45s") == pytest.approx(45.0)
    assert parse_timeout_seconds("2m") == pytest.approx(120.0)
    assert parse_timeout_seconds("1h30m") == pytest.approx(5400.0)
    assert parse_timeout_seconds("0s") is None
    assert parse_timeout_seconds("bad") is None
    assert parse_timeout_seconds("10m extra") is None
    assert parse_timeout_seconds("x10m") is None


def test_parse_token_usage() -> None:
    empty = parse_token_usage(None)
    assert empty.total_tokens == 0

    snake = parse_token_usage(
        {
            "input_tokens": 100,
            "output_tokens": 40,
            "thinking_tokens": 15,
            "cache_read_input_tokens": 20,
        }
    )
    assert snake.input_tokens == 100
    assert snake.output_tokens == 40
    assert snake.thinking_tokens == 15
    assert snake.cache_read_tokens == 20
    assert snake.total_tokens == 140

    camel = parse_token_usage(
        {
            "promptTokens": 50,
            "completionTokens": 25,
            "reasoningTokens": 5,
            "cachedInputTokens": 10,
            "totalTokens": 80,
        }
    )
    assert camel.input_tokens == 50
    assert camel.output_tokens == 25
    assert camel.thinking_tokens == 5
    assert camel.cache_read_tokens == 10
    assert camel.total_tokens == 80


def test_extract_json_from_text() -> None:
    assert extract_json_from_text("") is None
    assert extract_json_from_text("   ") is None
    assert extract_json_from_text('{"ok": true}') == {"ok": True}
    assert extract_json_from_text("[1, 2, 3]") is None
    assert extract_json_from_text("no json here") is None

    fenced = (
        "First draft:\n```json\n{\"round\": 1}\n```\n"
        "Final answer:\n```json\n{\"round\": 2, \"ok\": true}\n```\n"
    )
    assert extract_json_from_text(fenced) == {"round": 2, "ok": True}

    invalid_then_valid = "```json\n{\"ok\": true}\n```\n```json\n{not valid\n```"
    assert extract_json_from_text(invalid_then_valid) == {"ok": True}

    only_invalid = "```json\n{not valid\n```"
    assert extract_json_from_text(only_invalid) is None


def test_pyproject_entry_points_and_cli_availability(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    ep = data["project"]["entry-points"]["atc.agents"]
    assert ep["cursor"] == "atc.agents.cursor:CursorAgentProvider"
    assert ep["grok"] == "atc.agents.grok:GrokAgentProvider"

    monkeypatch.setattr(shutil, "which", _make_which_patch({"cursor-agent"}))
    assert main(["list-providers"]) == 0
    out1 = capsys.readouterr().out
    lines1 = {
        line.strip().split()[1]: line
        for line in out1.splitlines()
        if line.strip().startswith("-")
    }
    assert "installed" in lines1["cursor"] and "not installed" not in lines1["cursor"]
    assert "not installed" in lines1["grok"]

    monkeypatch.setattr(shutil, "which", _make_which_patch({"grok-cli"}))
    assert main(["list-providers"]) == 0
    out2 = capsys.readouterr().out
    lines2 = {
        line.strip().split()[1]: line
        for line in out2.splitlines()
        if line.strip().startswith("-")
    }
    assert "not installed" in lines2["cursor"]
    assert "installed" in lines2["grok"] and "not installed" not in lines2["grok"]


def test_cursor_executable_and_model_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = CursorAgentProvider()
    monkeypatch.setattr(shutil, "which", _make_which_patch(set()))
    assert resolve_cursor_executable() is None
    assert provider.is_available() is False

    monkeypatch.setattr(shutil, "which", _make_which_patch({"agent"}))
    assert resolve_cursor_executable() == "agent"
    assert provider.is_available() is True

    monkeypatch.setattr(shutil, "which", _make_which_patch({"cursor-agent", "agent"}))
    assert resolve_cursor_executable() == "cursor-agent"

    raw = (
        "\x1b[32mAvailable models:\x1b[0m\n"
        "\r⠋ Loading...\r\n"
        "Tip: pass --model to select\n"
        "unmatched line without separator\n"
        "auto - Auto (default)\n"
        "sonnet-4.5\tClaude Sonnet 4.5\n"
        "composer-1   Composer 1\n"
        "auto - Duplicate Auto\n"
    )
    assert parse_cursor_models_output(raw) == [
        {"id": "auto", "label": "Auto (default)"},
        {"id": "sonnet-4.5", "label": "Claude Sonnet 4.5"},
        {"id": "composer-1", "label": "Composer 1"},
    ]


async def test_cursor_list_models_and_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = CursorAgentProvider()
    assert await provider.fetch_quota("any") is None

    # Unavailable -> fallback
    monkeypatch.setattr(shutil, "which", _make_which_patch(set()))
    assert await provider.list_models() == CURSOR_MODELS

    # Installed -> live parsing
    monkeypatch.setattr(shutil, "which", _make_which_patch({"cursor-agent"}))
    ok_script = _write_fake_script(
        tmp_path / "cursor_models_ok.py",
        "print('Available models:')\nprint('auto - Auto')\nprint('gpt-5 - GPT-5')\n",
    )
    orig_exec = asyncio.create_subprocess_exec

    async def patched_ok(*args: str, **kwargs: Any):
        assert args == ("cursor-agent", "--list-models")
        return await orig_exec(sys.executable, str(ok_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_ok)
    assert await provider.list_models() == [
        {"id": "auto", "label": "Auto"},
        {"id": "gpt-5", "label": "GPT-5"},
    ]

    # Empty output -> fallback
    empty_script = _write_fake_script(tmp_path / "cursor_models_empty.py", "print('')\n")

    async def patched_empty(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(empty_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_empty)
    assert await provider.list_models() == CURSOR_MODELS

    # Non-zero exit -> fallback
    fail_script = _write_fake_script(
        tmp_path / "cursor_models_fail.py", "import sys; sys.exit(2)\n"
    )

    async def patched_fail(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(fail_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_fail)
    assert await provider.list_models() == CURSOR_MODELS

    # OSError -> fallback
    async def patched_oserror(*args: str, **kwargs: Any):
        raise OSError("spawn failed")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_oserror)
    assert await provider.list_models() == CURSOR_MODELS

    # Timeout -> terminate_process_group + fallback
    slow_script = _write_fake_script(
        tmp_path / "cursor_models_slow.py", "import time; time.sleep(10)\n"
    )
    terminated: list[int] = []
    orig_term = cursor_mod.terminate_process_group

    async def spy_term(proc) -> None:
        terminated.append(proc.pid)
        await orig_term(proc)

    async def patched_slow(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(slow_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_slow)
    monkeypatch.setattr(cursor_mod, "terminate_process_group", spy_term)
    monkeypatch.setattr(cursor_mod, "_MODEL_DISCOVERY_TIMEOUT_SEC", 0.05)
    assert await provider.list_models() == CURSOR_MODELS
    assert len(terminated) == 1

    # CancelledError -> terminate_process_group + re-raise
    monkeypatch.setattr(cursor_mod, "_MODEL_DISCOVERY_TIMEOUT_SEC", 15.0)
    started = asyncio.Event()

    async def patched_cancel(*args: str, **kwargs: Any):
        proc = await orig_exec(sys.executable, str(slow_script), **kwargs)
        started.set()
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_cancel)
    task = asyncio.create_task(provider.list_models())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(terminated) == 2


def test_cursor_build_command(tmp_path: Path) -> None:
    provider = CursorAgentProvider()
    schema_file = tmp_path / "schema.json"
    schema_file.write_text('{"type": "object"}', encoding="utf-8")

    cmd = provider.build_command(
        AgentTurnRequest(
            workdir=tmp_path,
            prompt="do work",
            schema_path=schema_file,
            timeout="5m",
            mode="plan",
            model="sonnet-4.5",
            resume_conv_id="sess-1",
            skip_permissions=True,
        ),
        executable="agent",
    )
    assert cmd[:-1] == [
        "agent",
        "-p",
        "--output-format",
        "stream-json",
        "--trust",
        "--model",
        "sonnet-4.5",
        "--resume",
        "sess-1",
        "--mode",
        "plan",
        "--force",
    ]
    assert "do work" in cmd[-1]
    assert '{"type": "object"}' in cmd[-1]

    minimal = provider.build_command(
        AgentTurnRequest(workdir=tmp_path, prompt="hi", schema_path=None, timeout="1m"),
        executable="cursor-agent",
    )
    assert minimal == ["cursor-agent", "-p", "--output-format", "stream-json", "--trust", "hi"]


async def test_cursor_run_turn_streaming_errors_timeout_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = CursorAgentProvider()
    monkeypatch.setattr(shutil, "which", _make_which_patch({"cursor-agent"}))
    orig_exec = asyncio.create_subprocess_exec

    # Streaming success with fenced JSON, block assistant text, flat text, non-JSON line
    events = [
        {"type": "system", "subtype": "init", "session_id": "cur-1"},
        {
            "type": "assistant",
            "message": {"content": [{"type": "text", "text": "Working...\n"}]},
        },
        {"type": "assistant", "text": '```json\n{"status": "done"}\n```'},
        {
            "type": "result",
            "session_id": "cur-1",
            "duration_ms": 420,
            "num_turns": 2,
            "usage": {"input_tokens": 100, "output_tokens": 25},
        },
    ]
    stream_script = _write_fake_script(
        tmp_path / "cursor_stream.py",
        "print('banner not json', flush=True)\n"
        f"for line in {json.dumps([json.dumps(e) for e in events])}:\n"
        "    print(line, flush=True)\n",
    )
    seen: list[str] = []

    async def on_event(ev: dict[str, Any]) -> None:
        seen.append(str(ev.get("event")))

    async def patched_stream(*args: str, **kwargs: Any):
        assert args[0] == "cursor-agent"
        return await orig_exec(sys.executable, str(stream_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_stream)
    res = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="task", schema_path=None, timeout="30s"),
        on_event=on_event,
    )
    assert res.status == "SUCCESS"
    assert res.conversation_id == "cur-1"
    assert res.structured_output == {"status": "done"}
    assert res.usage.total_tokens == 125
    assert res.duration_seconds == pytest.approx(0.42)
    assert res.num_turns == 2
    assert seen == ["init", "result"]

    # Error event + quota detection + duration_seconds branch + no timeout branch
    err_events = [
        {"type": "error", "message": "HTTP 429 rate limit exceeded"},
        {"type": "result", "subtype": "error", "duration_seconds": 1.25},
    ]
    err_script = _write_fake_script(
        tmp_path / "cursor_err.py",
        "import sys\n"
        "print('quota stderr', file=sys.stderr, flush=True)\n"
        f"for line in {json.dumps([json.dumps(e) for e in err_events])}:\n"
        "    print(line, flush=True)\n",
    )

    async def patched_err(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(err_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_err)
    res_err = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="task", schema_path=None, timeout=""),
    )
    assert res_err.status == "ERROR"
    assert res_err.is_quota_error is True
    assert res_err.duration_seconds == pytest.approx(1.25)
    assert res_err.stderr == "quota stderr"
    assert "429" in res_err.error

    # Timeout -> return_code=124 + terminate_process_group
    slow_script = _write_fake_script(
        tmp_path / "cursor_slow.py",
        "import sys, time\n"
        "print('starting', file=sys.stderr, flush=True)\n"
        "time.sleep(10)\n",
    )
    terminated: list[int] = []
    orig_term = cursor_mod.terminate_process_group

    async def spy_term(proc) -> None:
        terminated.append(proc.pid)
        await orig_term(proc)

    async def patched_slow(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(slow_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_slow)
    monkeypatch.setattr(cursor_mod, "terminate_process_group", spy_term)
    res_timeout = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="task", schema_path=None, timeout="0.05"),
    )
    assert res_timeout.status == "ERROR"
    assert res_timeout.return_code == 124
    assert "timed out" in res_timeout.error
    assert len(terminated) == 1

    # CancelledError -> terminate_process_group + re-raise
    started = asyncio.Event()

    async def patched_cancel(*args: str, **kwargs: Any):
        proc = await orig_exec(sys.executable, str(slow_script), **kwargs)
        started.set()
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_cancel)
    task = asyncio.create_task(
        provider.run_turn(
            AgentTurnRequest(workdir=tmp_path, prompt="task", schema_path=None, timeout="30s"),
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(terminated) == 2


async def test_cursor_run_turn_wall_clock_duration_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = CursorAgentProvider()
    monkeypatch.setattr(shutil, "which", _make_which_patch({"cursor-agent"}))
    orig_exec = asyncio.create_subprocess_exec

    # Result event omitting both duration_ms and duration_seconds -> wall-clock fallback
    events = [
        {"type": "result", "session_id": "cur-wall", "result": '{"status": "done"}'},
    ]
    script = _write_fake_script(
        tmp_path / "cursor_wall_duration.py",
        "import time\n"
        "time.sleep(0.02)\n"
        f"for line in {json.dumps([json.dumps(e) for e in events])}:\n"
        "    print(line, flush=True)\n",
    )

    async def patched_exec(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_exec)
    res = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="task", schema_path=None, timeout="30s"),
    )
    assert res.status == "SUCCESS"
    assert res.conversation_id == "cur-wall"
    assert res.structured_output == {"status": "done"}
    assert res.duration_seconds > 0.0
    assert res.duration_seconds < 10.0
    assert cursor_mod._parse_duration_seconds({}, 2.345) == pytest.approx(2.345)


def test_grok_executable_and_model_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = GrokAgentProvider()
    monkeypatch.setattr(shutil, "which", _make_which_patch(set()))
    assert resolve_grok_executable() is None
    assert provider.is_available() is False

    monkeypatch.setattr(shutil, "which", _make_which_patch({"grok-cli"}))
    assert resolve_grok_executable() == "grok-cli"
    assert provider.is_available() is True

    monkeypatch.setattr(shutil, "which", _make_which_patch({"grok", "grok-cli"}))
    assert resolve_grok_executable() == "grok"

    assert parse_grok_models_output(json.dumps(["grok-4", "grok-4", "grok-3"])) == [
        {"id": "grok-4", "label": "grok-4"},
        {"id": "grok-3", "label": "grok-3"},
    ]
    assert parse_grok_models_output(
        json.dumps(
            {
                "models": [
                    {"id": "grok-4", "label": "Grok 4"},
                    {"name": "grok-code-fast-1"},
                    123,
                ]
            }
        )
    ) == [
        {"id": "grok-4", "label": "Grok 4"},
        {"id": "grok-code-fast-1", "label": "grok-code-fast-1"},
    ]
    assert parse_grok_models_output(
        json.dumps({"data": [{"id": "grok-3-mini", "label": "Grok 3 Mini"}]})
    ) == [{"id": "grok-3-mini", "label": "Grok 3 Mini"}]
    # Dict without models/data falls through to line parser
    assert parse_grok_models_output(json.dumps({"other": []})) == []

    text = (
        "\x1b[1mAvailable models:\x1b[0m\n"
        "not a model line\n"
        "grok-4 - Grok 4 Latest\n"
        "grok-4-fast\tGrok 4 Fast\n"
        "grok-3-mini\n"
        "grok-4 - Duplicate\n"
    )
    assert parse_grok_models_output(text) == [
        {"id": "grok-4", "label": "Grok 4 Latest"},
        {"id": "grok-4-fast", "label": "Grok 4 Fast"},
        {"id": "grok-3-mini", "label": "grok-3-mini"},
    ]


async def test_grok_list_models_and_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = GrokAgentProvider()
    assert await provider.fetch_quota("any") is None

    monkeypatch.setattr(shutil, "which", _make_which_patch(set()))
    assert await provider.list_models() == GROK_MODELS

    monkeypatch.setattr(shutil, "which", _make_which_patch({"grok"}))
    ok_script = _write_fake_script(
        tmp_path / "grok_models_ok.py",
        "import json; print(json.dumps(['grok-4', 'grok-3']))\n",
    )
    orig_exec = asyncio.create_subprocess_exec

    async def patched_ok(*args: str, **kwargs: Any):
        assert args == ("grok", "models")
        return await orig_exec(sys.executable, str(ok_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_ok)
    assert await provider.list_models() == [
        {"id": "grok-4", "label": "grok-4"},
        {"id": "grok-3", "label": "grok-3"},
    ]

    empty_script = _write_fake_script(tmp_path / "grok_models_empty.py", "print('')\n")

    async def patched_empty(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(empty_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_empty)
    assert await provider.list_models() == GROK_MODELS

    fail_script = _write_fake_script(
        tmp_path / "grok_models_fail.py", "import sys; sys.exit(1)\n"
    )

    async def patched_fail(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(fail_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_fail)
    assert await provider.list_models() == GROK_MODELS

    async def patched_oserror(*args: str, **kwargs: Any):
        raise OSError("missing binary")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_oserror)
    assert await provider.list_models() == GROK_MODELS

    slow_script = _write_fake_script(
        tmp_path / "grok_models_slow.py", "import time; time.sleep(10)\n"
    )
    terminated: list[int] = []
    orig_term = grok_mod.terminate_process_group

    async def spy_term(proc) -> None:
        terminated.append(proc.pid)
        await orig_term(proc)

    async def patched_slow(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(slow_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_slow)
    monkeypatch.setattr(grok_mod, "terminate_process_group", spy_term)
    monkeypatch.setattr(grok_mod, "_MODEL_DISCOVERY_TIMEOUT_SEC", 0.05)
    assert await provider.list_models() == GROK_MODELS
    assert len(terminated) == 1

    monkeypatch.setattr(grok_mod, "_MODEL_DISCOVERY_TIMEOUT_SEC", 15.0)
    started = asyncio.Event()

    async def patched_cancel(*args: str, **kwargs: Any):
        proc = await orig_exec(sys.executable, str(slow_script), **kwargs)
        started.set()
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_cancel)
    task = asyncio.create_task(provider.list_models())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(terminated) == 2


def test_grok_build_command(tmp_path: Path) -> None:
    provider = GrokAgentProvider()
    schema_file = tmp_path / "schema.json"
    schema_file.write_text('{"type": "object"}', encoding="utf-8")

    cmd = provider.build_command(
        AgentTurnRequest(
            workdir=tmp_path,
            prompt="implement",
            schema_path=schema_file,
            timeout="10m",
            model="grok-4",
            effort="high",
            resume_conv_id="gs-1",
            skip_permissions=True,
        ),
        executable="grok-cli",
    )
    assert cmd == [
        "grok-cli",
        "-p",
        "implement",
        "--output-format",
        "json",
        "--no-alt-screen",
        "--no-auto-update",
        "--json-schema",
        '{"type": "object"}',
        "--model",
        "grok-4",
        "--effort",
        "high",
        "--resume",
        "gs-1",
        "--always-approve",
    ]


async def test_grok_run_turn_streaming_monolithic_errors_timeout_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = GrokAgentProvider()
    monkeypatch.setattr(shutil, "which", _make_which_patch({"grok"}))
    orig_exec = asyncio.create_subprocess_exec

    # NDJSON streaming with camelCase sessionId & step_finish usage accumulation
    events = [
        {"type": "session_init", "sessionId": "grok-s1"},
        {"type": "text", "content": "Thinking...\n"},
        {"role": "assistant", "delta": '```json\n{"ok": true}\n```'},
        {
            "type": "step_finish",
            "usage": {"promptTokens": 40, "completionTokens": 10},
        },
        {
            "type": "step_finish",
            "usage": {"promptTokens": 60, "completionTokens": 20},
        },
        {"type": "result", "duration_ms": 500},
    ]
    ndjson_script = _write_fake_script(
        tmp_path / "grok_stream.py",
        "print('debug banner', flush=True)\n"
        f"for line in {json.dumps([json.dumps(e) for e in events])}:\n"
        "    print(line, flush=True)\n",
    )
    seen: list[str] = []

    async def on_event(ev: dict[str, Any]) -> None:
        seen.append(str(ev.get("event")))

    async def patched_ndjson(*args: str, **kwargs: Any):
        assert args[0] == "grok"
        return await orig_exec(sys.executable, str(ndjson_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_ndjson)
    res = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="task", schema_path=None, timeout="30s"),
        on_event=on_event,
    )
    assert res.status == "SUCCESS"
    assert res.conversation_id == "grok-s1"
    assert res.structured_output == {"ok": True}
    assert res.usage.input_tokens == 100
    assert res.usage.output_tokens == 30
    assert res.usage.total_tokens == 130
    assert res.duration_seconds == pytest.approx(0.5)
    assert res.num_turns == 2
    assert seen == ["init", "result"]

    # Monolithic JSON payload (no type field) + duration_seconds + no timeout
    mono_payload = {
        "session_id": "grok-mono",
        "response": '{"mono": true}',
        "duration_seconds": 1.5,
        "num_turns": 1,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    mono_script = _write_fake_script(
        tmp_path / "grok_mono.py",
        f"import json; print(json.dumps({mono_payload!r}))\n",
    )

    async def patched_mono(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(mono_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_mono)
    res_mono = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="task", schema_path=None, timeout=""),
    )
    assert res_mono.status == "SUCCESS"
    assert res_mono.conversation_id == "grok-mono"
    assert res_mono.structured_output == {"mono": True}
    assert res_mono.usage.total_tokens == 15
    assert res_mono.duration_seconds == pytest.approx(1.5)

    # Error event + quota error detection
    err_script = _write_fake_script(
        tmp_path / "grok_err.py",
        "import json, sys\n"
        "print('429 limit reached', file=sys.stderr, flush=True)\n"
        "print(json.dumps({'type': 'error', 'error': 'quota exhausted'}), flush=True)\n",
    )

    async def patched_err(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(err_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_err)
    res_err = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="task", schema_path=None, timeout="10s"),
    )
    assert res_err.status == "ERROR"
    assert res_err.is_quota_error is True
    assert res_err.error == "quota exhausted"
    assert res_err.stderr == "429 limit reached"

    # Timeout -> return_code=124 + terminate_process_group
    slow_script = _write_fake_script(
        tmp_path / "grok_slow.py",
        "import sys, time\n"
        "print('waiting', file=sys.stderr, flush=True)\n"
        "time.sleep(10)\n",
    )
    terminated: list[int] = []
    orig_term = grok_mod.terminate_process_group

    async def spy_term(proc) -> None:
        terminated.append(proc.pid)
        await orig_term(proc)

    async def patched_slow(*args: str, **kwargs: Any):
        return await orig_exec(sys.executable, str(slow_script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_slow)
    monkeypatch.setattr(grok_mod, "terminate_process_group", spy_term)
    res_timeout = await provider.run_turn(
        AgentTurnRequest(workdir=tmp_path, prompt="task", schema_path=None, timeout="0.05"),
    )
    assert res_timeout.status == "ERROR"
    assert res_timeout.return_code == 124
    assert "timed out" in res_timeout.error
    assert len(terminated) == 1

    # CancelledError -> terminate_process_group + re-raise
    started = asyncio.Event()

    async def patched_cancel(*args: str, **kwargs: Any):
        proc = await orig_exec(sys.executable, str(slow_script), **kwargs)
        started.set()
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", patched_cancel)
    task = asyncio.create_task(
        provider.run_turn(
            AgentTurnRequest(workdir=tmp_path, prompt="task", schema_path=None, timeout="30s"),
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(terminated) == 2
