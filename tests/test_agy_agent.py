"""Tests for AgyAgentProvider parsing, streaming, and provider registries."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from atc.agents import AgentRegistry, AgentTurnRequest, AgyAgentProvider, seconds_until_reset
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
    assert [p["name"] for p in listed] == ["agy", "claude", "codex"]
    exp_map = {p["name"]: p["experimental"] for p in listed}
    assert exp_map == {"agy": False, "claude": True, "codex": True}

    providers = TaskProviderRegistry(load_entry_points=False)
    assert providers.get("github").name == "github"
    assert [p["name"] for p in providers.list_providers()] == ["github", "local"]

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
