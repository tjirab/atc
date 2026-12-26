"""Tests for web security helpers, ASGI Host/Origin/CSRF middleware, and CLI bind guards."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from atc.agents import AgentRegistry, QuotaReport
from atc.cli import main as cli_main
from atc.coordinator import Coordinator
from atc.db import Database
from atc.providers import TaskProviderRegistry, WorkItem
from atc.web import create_app
from atc.web_security import (
    WebSecurityMiddleware,
    is_loopback_host,
    normalize_host,
    parse_host_header,
    parse_origin_or_referer,
    safe_http_url,
    verify_auth_header,
)

VALID_TOKEN = "s3cr3t-token-value-1234"


class _StubAgent:
    name = "agy"
    display_name = "Stub Agy"

    def is_available(self) -> bool:
        return True

    async def list_models(self) -> list[dict[str, str]]:
        return []

    async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
        return None

    async def run_turn(self, request: Any, on_event: Any = None) -> Any:
        raise NotImplementedError


class _StubTaskProvider:
    name = "github"
    display_name = "Stub GitHub"

    async def validate_workspace(self, path: str | Path) -> Path:
        return Path(path).resolve()

    async def count_open_reviews(self, workspace: Path) -> int:
        return 0

    async def list_queued_items(self, workspace: Path, queue_filter: str, limit: int = 20):
        return []

    async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
        return WorkItem(id=str(item_id), title=f"Issue {item_id}", url="")

    async def transition_item(self, workspace, item_id, remove_tag, add_tag) -> None:
        return None

    async def mark_review_ready(self, workspace: Path, review_id: str) -> None:
        return None

    async def post_comment(self, workspace, target_kind, target_id, body) -> None:
        return None

    async def init_tags(self, workspace: Path, tags: dict[str, tuple[str, str]]) -> None:
        return None


def _make_app(
    tmp_path: Path,
    *,
    allowed_hosts: list[str] | None = None,
    auth_token: str | None = None,
):
    db = Database(tmp_path / "atc.db")
    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(_StubAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(_StubTaskProvider())
    coord = Coordinator(db, agents=agents, task_providers=providers)
    return db, create_app(
        db,
        coord,
        start_coordinator=False,
        allowed_hosts=allowed_hosts,
        auth_token=auth_token,
    )


def _basic_auth(username: str, password: str) -> str:
    encoded = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
    return f"Basic {encoded}"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://github.com/org/repo/pull/1", "https://github.com/org/repo/pull/1"),
        ("  http://127.0.0.1:8787/tasks/1  ", "http://127.0.0.1:8787/tasks/1"),
        ("javascript:alert(1)", ""),
        ("JaVaScRiPt:alert(1)", ""),
        ("data:text/html,<script>alert(1)</script>", ""),
        ("vbscript:msgbox(1)", ""),
        ("//evil.com/path", ""),
        ("https://evil.com/\nheader", ""),
        ("https://evil.com/foo bar", ""),
        ("http://", ""),
        ("http://127.0.0.1:notaport", ""),
        ("http://[::1", ""),
        ("", ""),
        ("   ", ""),
        (None, ""),
    ],
)
def test_safe_http_url(raw: str | None, expected: str) -> None:
    assert safe_http_url(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("127.0.0.1", "127.0.0.1"),
        ("LOCALHOST", "localhost"),
        ("::1", "::1"),
        ("[::1]", "::1"),
        ("[2001:DB8::1]", "2001:db8::1"),
        ("[not-ipv6]", None),
        ("0.0.0.0", "0.0.0.0"),
        ("::", "::"),
        ("192.168.1.5", "192.168.1.5"),
        ("my-box.local", "my-box.local"),
        ("bad host", None),
        ("a\x00b", None),
        ("bad_host!", None),
        ("", None),
    ],
)
def test_normalize_host(raw: str, expected: str | None) -> None:
    assert normalize_host(raw) == expected


def test_normalize_host_non_string() -> None:
    assert normalize_host(None) is None  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("127.0.1.1", True),
        ("localhost", True),
        ("LOCALHOST", True),
        ("::1", True),
        ("[::1]", True),
        ("0.0.0.0", False),
        ("::", False),
        ("[::]", False),
        ("192.168.1.5", False),
        ("localhost.evil.com", False),
        ("bad host", False),
        ("", False),
    ],
)
def test_is_loopback_host(host: str, expected: bool) -> None:
    assert is_loopback_host(host) is expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("127.0.0.1", ("127.0.0.1", None)),
        ("127.0.0.1:8787", ("127.0.0.1", 8787)),
        ("localhost:80", ("localhost", 80)),
        ("[::1]", ("::1", None)),
        ("[::1]:8787", ("::1", 8787)),
        ("::1", None),
        ("[::1]:abc", None),
        ("[::1]:0", None),
        ("[::1]:99999", None),
        ("[::1", None),
        ("[::1]junk", None),
        ("127.0.0.1:0", None),
        ("127.0.0.1:abc", None),
        ("user@127.0.0.1", None),
        ("127.0.0.1/path", None),
        ("127.0.0.1\\path", None),
        (" 127.0.0.1", None),
        ("bad_host!", None),
        ("", None),
    ],
)
def test_parse_host_header(raw: str, expected: tuple[str, int | None] | None) -> None:
    assert parse_host_header(raw) == expected


@pytest.mark.parametrize(
    ("raw", "require_origin_only", "expected"),
    [
        ("http://127.0.0.1:8787", True, ("http", "127.0.0.1", 8787)),
        ("http://127.0.0.1", True, ("http", "127.0.0.1", 80)),
        ("https://localhost", True, ("https", "localhost", 443)),
        ("http://[::1]:8787", True, ("http", "::1", 8787)),
        ("http://127.0.0.1:8787/tasks/1", True, None),
        ("http://127.0.0.1:8787/tasks/1", False, ("http", "127.0.0.1", 8787)),
        ("null", True, None),
        ("ftp://127.0.0.1", True, None),
        ("http://", True, None),
        ("http://user:pass@127.0.0.1:8787", True, None),
        ("http://bad_host!:8787", True, None),
        ("http://127.0.0.1:badport", True, None),
        ("http://127.0.0.1:8787\nfoo", True, None),
        (" http://127.0.0.1:8787", True, None),
        ("", True, None),
    ],
)
def test_parse_origin_or_referer(
    raw: str,
    require_origin_only: bool,
    expected: tuple[str, str, int] | None,
) -> None:
    assert parse_origin_or_referer(raw, require_origin_only=require_origin_only) == expected


def test_verify_auth_header() -> None:
    assert verify_auth_header(f"Bearer {VALID_TOKEN}", VALID_TOKEN) is True
    assert verify_auth_header("Bearer wrong", VALID_TOKEN) is False
    assert verify_auth_header(_basic_auth("atc", VALID_TOKEN), VALID_TOKEN) is True
    assert verify_auth_header(_basic_auth("", VALID_TOKEN), VALID_TOKEN) is True
    assert verify_auth_header(_basic_auth("atc", "wrong"), VALID_TOKEN) is False
    no_colon = base64.b64encode(VALID_TOKEN.encode()).decode("ascii")
    assert verify_auth_header(f"Basic {no_colon}", VALID_TOKEN) is False
    assert verify_auth_header("Basic !!!notbase64!!!", VALID_TOKEN) is False
    bad_utf8 = base64.b64encode(b"\xff:\xfe").decode("ascii")
    assert verify_auth_header(f"Basic {bad_utf8}", VALID_TOKEN) is False
    assert verify_auth_header("Digest abc", VALID_TOKEN) is False
    assert verify_auth_header("BearerOnly", VALID_TOKEN) is False
    assert verify_auth_header("Bearer   ", VALID_TOKEN) is False
    assert verify_auth_header(None, VALID_TOKEN) is False
    assert verify_auth_header(f"Bearer {VALID_TOKEN}", "") is False


async def test_middleware_raw_asgi_edge_cases() -> None:
    called = False

    async def dummy_app(scope: Any, receive: Any, send: Any) -> None:
        nonlocal called
        called = True
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    with pytest.raises(ValueError, match="Invalid allowed host"):
        WebSecurityMiddleware(dummy_app, allowed_hosts=["bad host"])

    mw = WebSecurityMiddleware(dummy_app)

    async def run_scope(scope: dict[str, Any]) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b""}

        async def send(msg: dict[str, Any]) -> None:
            messages.append(msg)

        await mw(scope, receive, send)
        return messages

    # Non-HTTP scope passes straight through
    await run_scope({"type": "lifespan"})
    assert called is True

    # Missing Host header -> 403
    msgs = await run_scope(
        {"type": "http", "scheme": "http", "method": "GET", "path": "/", "headers": []}
    )
    assert msgs[0]["status"] == 403

    # Duplicate Host headers -> 403
    msgs = await run_scope(
        {
            "type": "http",
            "scheme": "http",
            "method": "GET",
            "path": "/",
            "headers": [(b"host", b"127.0.0.1"), (b"host", b"localhost")],
        }
    )
    assert msgs[0]["status"] == 403

    # Invalid Host header -> 403
    msgs = await run_scope(
        {
            "type": "http",
            "scheme": "http",
            "method": "GET",
            "path": "/",
            "headers": [(b"host", b"bad host")],
        }
    )
    assert msgs[0]["status"] == 403

    # Real TCP socket cannot spoof Host: testserver -> 403
    msgs = await run_scope(
        {
            "type": "http",
            "scheme": "http",
            "method": "GET",
            "path": "/",
            "client": ("192.168.1.50", 54321),
            "headers": [(b"host", b"testserver")],
        }
    )
    assert msgs[0]["status"] == 403


def test_middleware_host_origin_csrf_and_auth(tmp_path: Path) -> None:
    _, app = _make_app(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1:8787") as client:
        # Allowed loopback hosts
        for host in ("127.0.0.1:8787", "localhost:8787", "[::1]:8787"):
            assert client.get("/api/state", headers={"Host": host}).status_code == 200

        # Mismatched Host rejected on both GET and POST (DNS rebinding guard)
        for bad_host in ("evil.com", "evil.com:8787", "localhost.evil.com:8787", "127.0.0.1:abc"):
            assert client.get("/api/state", headers={"Host": bad_host}).status_code == 403
            r_post = client.post(
                "/api/runner/toggle",
                json={"enabled": True},
                headers={"Host": bad_host},
            )
            assert r_post.status_code == 403

        # Cross-site Origin rejected on mutating endpoints and sensitive GETs
        for bad_origin in (
            "https://evil.com",
            "http://localhost:3000",
            "null",
            "http://localhost:8787",
        ):
            assert (
                client.post(
                    "/api/runner/toggle",
                    json={"enabled": True},
                    headers={"Origin": bad_origin},
                ).status_code
                == 403
            )
            assert (
                client.patch(
                    "/api/repos/1",
                    json={"enabled": False},
                    headers={"Origin": bad_origin},
                ).status_code
                == 403
            )
            assert client.delete("/api/repos/1", headers={"Origin": bad_origin}).status_code == 403
            assert client.get("/api/state", headers={"Origin": bad_origin}).status_code == 403
            assert client.get("/events", headers={"Origin": bad_origin}).status_code == 403

        # Matching Origin allowed
        assert (
            client.post(
                "/api/runner/toggle",
                json={"enabled": True},
                headers={"Origin": "http://127.0.0.1:8787"},
            ).status_code
            == 200
        )

        # Referer check when Origin is absent
        assert (
            client.post(
                "/api/runner/toggle",
                json={"enabled": False},
                headers={"Referer": "https://evil.com/attack"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/runner/toggle",
                json={"enabled": False},
                headers={"Referer": "http://127.0.0.1:8787/"},
            ).status_code
            == 200
        )

        # Sec-Fetch-Site check on mutating requests
        for bad_sfs in ("cross-site", "same-site"):
            assert (
                client.post(
                    "/api/runner/toggle",
                    json={"enabled": True},
                    headers={"Sec-Fetch-Site": bad_sfs},
                ).status_code
                == 403
            )
        assert (
            client.post(
                "/api/runner/toggle",
                json={"enabled": True},
                headers={"Sec-Fetch-Site": "same-origin"},
            ).status_code
            == 200
        )

    # Explicit allowed_hosts + auth token enforcement
    _, remote_app = _make_app(
        tmp_path / "remote",
        allowed_hosts=["mybox.local", "127.0.0.1"],
        auth_token=VALID_TOKEN,
    )
    with TestClient(remote_app, base_url="http://mybox.local:8787") as client:
        # testserver rejected when explicit allowed_hosts is configured
        assert client.get("/api/state", headers={"Host": "testserver"}).status_code == 403

        # Missing or wrong auth -> 401 with Basic challenge
        r_no_auth = client.get("/api/state")
        assert r_no_auth.status_code == 401
        assert r_no_auth.headers["www-authenticate"] == 'Basic realm="atc"'
        assert (
            client.get("/api/state", headers={"Authorization": "Bearer wrong"}).status_code == 401
        )

        # Valid Bearer and Basic tokens -> 200
        assert (
            client.get("/api/state", headers={"Authorization": f"Bearer {VALID_TOKEN}"}).status_code
            == 200
        )
        assert (
            client.get(
                "/api/state", headers={"Authorization": _basic_auth("user", VALID_TOKEN)}
            ).status_code
            == 200
        )


def test_cli_serve_bind_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[dict[str, Any]] = []
    app_calls: list[dict[str, Any]] = []

    def fake_create_app(db: Database, **kwargs: Any) -> str:
        app_calls.append(kwargs)
        return "fake-app"

    def fake_uvicorn_run(app: Any, *, host: str, port: int, log_level: str) -> None:
        calls.append({"app": app, "host": host, "port": port, "log_level": log_level})

    monkeypatch.setattr("atc.cli.create_app", fake_create_app)
    monkeypatch.setattr("atc.cli.uvicorn.run", fake_uvicorn_run)
    monkeypatch.delenv("ATC_AUTH_TOKEN", raising=False)

    db_arg = str(tmp_path / "cli.db")

    # Non-loopback binds refused by default
    for host in ("0.0.0.0", "::", "192.168.1.10"):
        rc = cli_main(["serve", "--db", db_arg, "--host", host])
        assert rc == 1
        assert "non-loopback" in capsys.readouterr().err
    assert calls == []

    # Invalid --host rejected
    assert cli_main(["serve", "--db", db_arg, "--host", "bad host"]) == 1
    assert "invalid --host" in capsys.readouterr().err

    # --allow-remote without auth token refused
    assert cli_main(["serve", "--db", db_arg, "--host", "0.0.0.0", "--allow-remote"]) == 1
    assert "requires authentication" in capsys.readouterr().err

    # Too-short auth token refused
    assert (
        cli_main(
            [
                "serve",
                "--db",
                db_arg,
                "--host",
                "0.0.0.0",
                "--allow-remote",
                "--auth-token",
                "short",
            ]
        )
        == 1
    )
    assert "at least 16" in capsys.readouterr().err

    # Invalid --allowed-host refused
    assert (
        cli_main(
            [
                "serve",
                "--db",
                db_arg,
                "--host",
                "0.0.0.0",
                "--allow-remote",
                "--auth-token",
                VALID_TOKEN,
                "--allowed-host",
                "bad host",
            ]
        )
        == 1
    )
    assert "invalid --allowed-host" in capsys.readouterr().err

    # --allow-remote with ATC_AUTH_TOKEN + --allowed-host succeeds
    monkeypatch.setenv("ATC_AUTH_TOKEN", VALID_TOKEN)
    assert (
        cli_main(
            [
                "serve",
                "--db",
                db_arg,
                "--host",
                "0.0.0.0",
                "--allow-remote",
                "--allowed-host",
                "localhost",
                "--allowed-host",
                "mybox.local",
            ]
        )
        == 0
    )
    assert app_calls[-1]["auth_token"] == VALID_TOKEN
    assert "mybox.local" in app_calls[-1]["allowed_hosts"]
    assert "0.0.0.0" not in app_calls[-1]["allowed_hosts"]
    assert calls[-1]["host"] == "0.0.0.0"

    # Specific non-loopback IP is added to allowed_hosts
    monkeypatch.delenv("ATC_AUTH_TOKEN", raising=False)
    assert (
        cli_main(
            [
                "serve",
                "--db",
                db_arg,
                "--host",
                "192.168.1.10",
                "--allow-remote",
                "--auth-token",
                VALID_TOKEN,
            ]
        )
        == 0
    )
    assert "192.168.1.10" in app_calls[-1]["allowed_hosts"]
    assert calls[-1]["host"] == "192.168.1.10"

    # Default loopback and bracketed IPv6 loopback succeed without --allow-remote
    assert cli_main(["serve", "--db", db_arg]) == 0
    assert app_calls[-1]["allowed_hosts"] is None
    assert app_calls[-1]["auth_token"] is None
    assert calls[-1]["host"] == "127.0.0.1"

    assert cli_main(["serve", "--db", db_arg, "--host", "[::1]"]) == 0
    assert calls[-1]["host"] == "::1"
