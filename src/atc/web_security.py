"""Web security helpers and pure-ASGI middleware for atc."""

from __future__ import annotations

import base64
import binascii
import hmac
import ipaddress
import re
from collections.abc import Sequence
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

MIN_AUTH_TOKEN_LENGTH = 16
MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
DEFAULT_PORTS: dict[str, int] = {"http": 80, "https": 443}
_HOSTNAME_RE = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$"
)


def safe_http_url(raw: str | None) -> str:
    """Return stripped URL if it is a valid http:// or https:// URL, else empty string."""
    if not raw or not isinstance(raw, str):
        return ""
    cleaned = raw.strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        return ""
    try:
        parsed = urlsplit(cleaned)
        scheme = parsed.scheme.lower()
        hostname = parsed.hostname
        _ = parsed.port
    except ValueError:
        return ""
    if scheme not in ("http", "https") or not hostname:
        return ""
    return cleaned


def normalize_host(raw: str) -> str | None:
    """Normalize and validate an IP address, bracketed IPv6 literal, or DNS hostname."""
    if not isinstance(raw, str):
        return None
    host = raw.strip().lower()
    if not host or any(ch.isspace() or ord(ch) < 32 for ch in host):
        return None
    if host.startswith("[") and host.endswith("]"):
        inner = host[1:-1]
        try:
            return str(ipaddress.IPv6Address(inner))
        except ValueError:
            return None
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        pass
    if _HOSTNAME_RE.fullmatch(host):
        return host
    return None


def is_loopback_host(host: str) -> bool:
    """Return True only for localhost and loopback IP addresses (127.0.0.0/8, ::1)."""
    normalized = normalize_host(host)
    if normalized is None:
        return False
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _parse_port(raw_port: str) -> int | None:
    if not raw_port.isdigit():
        return None
    port = int(raw_port)
    if 1 <= port <= 65535:
        return port
    return None


def parse_host_header(raw_host: str) -> tuple[str, int | None] | None:
    """Parse an HTTP Host header value into (normalized_host, port | None)."""
    if not raw_host or raw_host != raw_host.strip():
        return None
    if any(ch.isspace() or ord(ch) < 32 or ch in "/@\\" for ch in raw_host):
        return None
    if raw_host.startswith("["):
        end = raw_host.find("]")
        if end == -1:
            return None
        host_part = raw_host[: end + 1]
        rest = raw_host[end + 1 :]
        if not rest:
            port: int | None = None
        elif rest.startswith(":"):
            port = _parse_port(rest[1:])
            if port is None:
                return None
        else:
            return None
    elif raw_host.count(":") == 1:
        host_part, port_part = raw_host.split(":", 1)
        port = _parse_port(port_part)
        if port is None:
            return None
    elif ":" in raw_host:
        return None
    else:
        host_part = raw_host
        port = None

    normalized = normalize_host(host_part)
    if normalized is None:
        return None
    return normalized, port


def parse_origin_or_referer(
    raw_url: str, *, require_origin_only: bool = True
) -> tuple[str, str, int] | None:
    """Parse an Origin or Referer URL into (scheme, normalized_host, effective_port)."""
    if not raw_url or raw_url != raw_url.strip():
        return None
    if any(ch.isspace() or ord(ch) < 32 for ch in raw_url):
        return None
    try:
        parsed = urlsplit(raw_url)
        scheme = parsed.scheme.lower()
        raw_host = parsed.hostname
        raw_port = parsed.port
    except ValueError:
        return None
    if scheme not in DEFAULT_PORTS or not raw_host:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if require_origin_only and (parsed.path or parsed.query or parsed.fragment):
        return None
    normalized = normalize_host(raw_host)
    if normalized is None:
        return None
    effective_port = raw_port if raw_port is not None else DEFAULT_PORTS[scheme]
    return scheme, normalized, effective_port


def verify_auth_header(auth_header: str | None, expected_token: str) -> bool:
    """Verify Authorization header (Bearer or Basic) in constant time."""
    if not auth_header or not expected_token:
        return False
    parts = auth_header.strip().split(" ", 1)
    if len(parts) != 2:
        return False
    scheme, credential = parts[0].lower(), parts[1].strip()
    if scheme == "bearer":
        return hmac.compare_digest(credential, expected_token)
    if scheme == "basic":
        try:
            decoded = base64.b64decode(credential, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            return False
        if ":" not in decoded:
            return False
        _, password = decoded.split(":", 1)
        return hmac.compare_digest(password, expected_token)
    return False


class WebSecurityMiddleware:
    """Pure-ASGI middleware enforcing Host, Origin/CSRF, and optional token auth."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        allowed_hosts: Sequence[str] | None = None,
        auth_token: str | None = None,
    ) -> None:
        self.app = app
        self.auth_token = auth_token
        if allowed_hosts is None:
            self.allowed_hosts: frozenset[str] | None = None
        else:
            normalized_set: set[str] = set()
            for entry in allowed_hosts:
                norm = normalize_host(entry)
                if norm is None:
                    raise ValueError(f"Invalid allowed host: {entry!r}")
                normalized_set.add(norm)
            self.allowed_hosts = frozenset(normalized_set)

    @staticmethod
    async def _send_json(
        scope: Scope,
        receive: Receive,
        send: Send,
        status_code: int,
        detail: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        resp = JSONResponse({"detail": detail}, status_code=status_code, headers=headers)
        await resp(scope, receive, send)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        host_values = headers.getlist("host")
        if len(host_values) != 1:
            await self._send_json(scope, receive, send, 403, "Invalid or missing Host header")
            return

        parsed_host = parse_host_header(host_values[0])
        if parsed_host is None:
            await self._send_json(scope, receive, send, 403, "Invalid Host header")
            return

        req_host, req_port = parsed_host
        client = scope.get("client")
        is_testclient = bool(client) and client[0] == "testclient"
        if self.allowed_hosts is not None:
            host_allowed = req_host in self.allowed_hosts
        else:
            host_allowed = is_loopback_host(req_host) or (
                is_testclient and req_host == "testserver"
            )
        if not host_allowed:
            await self._send_json(
                scope,
                receive,
                send,
                403,
                f"Rejected disallowed Host header: {req_host}",
            )
            return

        req_scheme = str(scope.get("scheme") or "http").lower()
        default_port = DEFAULT_PORTS.get(req_scheme, 80)
        effective_port = req_port if req_port is not None else default_port
        expected_origin = (req_scheme, req_host, effective_port)

        method = str(scope.get("method") or "GET").upper()
        path = str(scope.get("path") or "/")
        origin = headers.get("origin")
        if method in MUTATING_METHODS:
            sec_fetch_site = headers.get("sec-fetch-site")
            if sec_fetch_site is not None and sec_fetch_site.strip().lower() not in (
                "same-origin",
                "none",
            ):
                await self._send_json(
                    scope,
                    receive,
                    send,
                    403,
                    "Rejected cross-site request (Sec-Fetch-Site)",
                )
                return
            if origin is not None:
                parsed_origin = parse_origin_or_referer(origin, require_origin_only=True)
                if parsed_origin != expected_origin:
                    await self._send_json(
                        scope,
                        receive,
                        send,
                        403,
                        "Rejected cross-origin request (Origin mismatch)",
                    )
                    return
            else:
                referer = headers.get("referer")
                if referer is not None:
                    parsed_referer = parse_origin_or_referer(referer, require_origin_only=False)
                    if parsed_referer != expected_origin:
                        await self._send_json(
                            scope,
                            receive,
                            send,
                            403,
                            "Rejected cross-origin request (Referer mismatch)",
                        )
                        return
        elif origin is not None and (path.startswith("/api/") or path == "/events"):
            parsed_origin = parse_origin_or_referer(origin, require_origin_only=True)
            if parsed_origin != expected_origin:
                await self._send_json(
                    scope,
                    receive,
                    send,
                    403,
                    "Rejected cross-origin request (Origin mismatch)",
                )
                return

        if self.auth_token is not None and not verify_auth_header(
            headers.get("authorization"), self.auth_token
        ):
            await self._send_json(
                scope,
                receive,
                send,
                401,
                "Authentication required",
                headers={"WWW-Authenticate": 'Basic realm="atc"'},
            )
            return

        await self.app(scope, receive, send)
