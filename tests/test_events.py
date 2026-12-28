"""Unit tests for `atc.events` (EventBus, step labels, notifications, timestamps)."""

from __future__ import annotations

import shutil
import subprocess
import sys

import pytest

from atc.events import (
    CoordinatorConflictError,
    EventBus,
    extract_step_label,
    send_desktop_notification,
    utc_iso,
)


def test_utc_iso_format() -> None:
    ts = utc_iso()
    assert len(ts) == 20
    assert ts.endswith("Z")
    assert "T" in ts


def test_event_bus_subscribe_publish_history_unsubscribe() -> None:
    bus = EventBus(max_history=2)
    assert bus.has_subscribers() is False
    q = bus.subscribe()
    assert bus.has_subscribers() is True
    q2 = bus.subscribe()
    assert bus.has_subscribers() is True

    bus.publish("activity", {"message": "first"}, record=True)
    bus.publish("state", {"ok": True}, record=False)
    bus.publish("activity", {"message": "second"}, record=True)
    bus.publish("activity", {"message": "third"}, record=True)

    hist = bus.history()
    assert [e["message"] for e in hist] == ["second", "third"]

    first_ev = q.get_nowait()
    assert first_ev["type"] == "activity"
    assert first_ev["message"] == "first"

    bus.unsubscribe(q)
    assert bus.has_subscribers() is True
    bus.publish("activity", {"message": "after-unsub"}, record=False)
    assert q.qsize() == 3

    bus.unsubscribe(q2)
    assert bus.has_subscribers() is False


def test_event_bus_evicts_oldest_when_subscriber_queue_full() -> None:
    bus = EventBus(max_history=5)
    q = bus.subscribe()

    for idx in range(201):
        bus.publish("activity", {"seq": idx}, record=False)

    assert q.full()
    first = q.get_nowait()
    assert first["seq"] == 1


def test_coordinator_conflict_error() -> None:
    err = CoordinatorConflictError("busy")
    assert isinstance(err, RuntimeError)
    assert str(err) == "busy"


def test_extract_step_label_variants() -> None:
    assert (
        extract_step_label(
            {
                "tool_name": "update_steps",
                "tool_info": {
                    "parameters": {
                        "steps": [
                            {"status": "done"},
                            {"status": "pending"},
                        ]
                    }
                },
            }
        )
        == "update_steps (1/2 done)"
    )
    assert (
        extract_step_label(
            {
                "tool_name": "read_file",
                "tool_info": {
                    "parameters": {"Path": "/tmp/foo.py", "StartLine": 10, "EndLine": 25}
                },
            }
        )
        == "/tmp/foo.py#L10-25"
    )
    assert (
        extract_step_label(
            {
                "tool_name": "read_file",
                "tool_info": {"parameters": {"Path": "/tmp/foo.py", "StartLine": 7}},
            }
        )
        == "/tmp/foo.py#L7"
    )
    assert (
        extract_step_label(
            {
                "tool_name": "read_file",
                "tool_info": {"parameters": {"Path": "/tmp/foo.py", "EndLine": 12}},
            }
        )
        == "/tmp/foo.py#L1-12"
    )
    assert (
        extract_step_label(
            {
                "tool_name": "run_command",
                "tool_info": {"parameters": {"CommandLine": "pytest\n  -q"}},
            }
        )
        == "pytest -q"
    )
    assert extract_step_label({"step_type": "agent_response"}) == "agent_response"


def test_send_desktop_notification_macos_linux_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        calls.append(args)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    monkeypatch.setattr(sys, "platform", "darwin")
    send_desktop_notification("Title", "Body")
    assert calls[-1][0] == "osascript"
    assert calls[-1][1] == "-e"

    monkeypatch.setattr(sys, "platform", "linux")
    send_desktop_notification("Title", "Body")
    assert calls[-1] == ["notify-send", "Title", "Body"]

    monkeypatch.setattr(sys, "platform", "win32")
    send_desktop_notification("Title", "Body")
    assert len(calls) == 2

    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("notify failed")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(subprocess, "run", boom)
    send_desktop_notification("Title", "Body")
