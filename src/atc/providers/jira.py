"""Jira REST API implementation of TaskProvider with git-backed review pairing."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import stat
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

from atc.agents.base import subprocess_session_kwargs, terminate_process_group
from atc.providers.base import CICheckResult, TaskProvider, TaskProviderError, WorkItem
from atc.providers.github import GitHubTaskProvider
from atc.providers.local import LocalTaskProvider

_FORBIDDEN_WORKSPACE_SECRET_KEYS = frozenset(
    {"api_token", "token", "password", "secret", "authorization", "auth", "credentials"}
)
_USER_CREDENTIAL_KEYS = ("api_token", "token", "password")
_JIRA_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_JQL_OPERATOR_RE = re.compile(
    r"(?:!=|!~|=|~|\b(?:AND|OR|IN|NOT\s+IN|IS|WAS|ORDER\s+BY)\b)",
    re.IGNORECASE,
)
_JQL_PROJECT_RE = re.compile(r"\bproject\b", re.IGNORECASE)
_JQL_ORDER_BY_RE = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)
_SCP_REMOTE_RE = re.compile(r"^(?:[^@/\s]+@)?(?P<host>[^:/\s]+):(?P<path>.+)$")
_MAX_ERROR_CHARS = 1000
_DONE_STATUS_NAMES = frozenset({"done", "closed", "resolved"})


@dataclass(slots=True)
class JiraConfig:
    """Resolved Jira connection and workflow configuration."""

    base_url: str = ""
    email: str = ""
    api_token: str = field(default="", repr=False)
    project: str = ""
    jql: str = ""
    issue_type: str = "Task"
    api_version: str = "3"
    auth_mode: str = ""
    review_provider: str = "auto"
    status_transitions: dict[str, str] = field(default_factory=dict)


def _default_user_config_path() -> Path:
    explicit = os.environ.get("ATC_JIRA_CONFIG", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        return base / "atc" / "jira.json"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return base / "atc" / "jira.json"


def _load_json_dict(path: Path, label: str) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TaskProviderError(f"Failed to read {label} ({path}): {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TaskProviderError(f"Invalid JSON in {label} ({path}): {exc}") from exc
    if not isinstance(data, dict):
        raise TaskProviderError(f"Expected a JSON object in {label} ({path})")
    return data


def _load_workspace_config(workspace: Path) -> dict[str, Any]:
    cfg_path = workspace / ".atc" / "jira.json"
    if not cfg_path.exists() and not cfg_path.is_symlink():
        return {}
    ws_root = workspace.resolve()
    resolved = cfg_path.resolve()
    if not resolved.is_relative_to(ws_root):
        raise TaskProviderError(
            f"Workspace Jira config escapes repository root: {cfg_path}"
        )
    if not resolved.is_file():
        raise TaskProviderError(f"Workspace Jira config is not a file: {cfg_path}")
    data = _load_json_dict(resolved, "workspace Jira config")
    forbidden_found = sorted(
        k for k in data if str(k).strip().lower() in _FORBIDDEN_WORKSPACE_SECRET_KEYS
    )
    if forbidden_found:
        names = ", ".join(forbidden_found)
        raise TaskProviderError(
            f"Forbidden credential key(s) in workspace .atc/jira.json ({names}). "
            "Store credentials in JIRA_API_TOKEN or a chmod-600 user config file."
        )
    return data


def _load_user_config() -> dict[str, Any]:
    explicit = os.environ.get("ATC_JIRA_CONFIG", "").strip()
    path = _default_user_config_path()
    if not path.exists():
        if explicit:
            raise TaskProviderError(f"Jira config file not found: {path}")
        return {}
    if not path.is_file():
        raise TaskProviderError(f"Jira config path is not a file: {path}")
    data = _load_json_dict(path, "user Jira config")
    has_creds = any(str(data.get(k) or "").strip() for k in _USER_CREDENTIAL_KEYS)
    if has_creds and os.name != "nt":
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077 != 0:
            raise TaskProviderError(
                f"Jira user config {path} has overly permissive mode {oct(mode)}; "
                f"run `chmod 600 {path}` to protect credentials."
            )
    return data


def _validate_base_url(raw_url: str) -> str:
    cleaned = raw_url.strip()
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise TaskProviderError(
            f"Invalid Jira base URL '{cleaned}': expected http:// or https:// URL with hostname."
        )
    if parsed.username or parsed.password:
        raise TaskProviderError(
            "Jira base URL must not embed credentials; use JIRA_EMAIL and JIRA_API_TOKEN."
        )
    return cleaned.rstrip("/")


def _parse_status_transitions(raw: Any) -> dict[str, str]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TaskProviderError(
                f"Invalid JSON for Jira status_transitions: {exc}"
            ) from exc
        raw = decoded
    if not isinstance(raw, dict):
        raise TaskProviderError("Jira status_transitions must be a JSON object mapping labels.")
    result: dict[str, str] = {}
    for k, v in raw.items():
        key = str(k).strip()
        val = str(v).strip()
        if not key or not val:
            raise TaskProviderError(
                "Jira status_transitions keys and values must be non-empty strings."
            )
        result[key] = val
    return result


def _first_env(*names: str) -> str | None:
    for name in names:
        val = os.environ.get(name)
        if val is not None and val.strip() != "":
            return val.strip()
    return None


def _pick_setting(
    env_names: tuple[str, ...],
    ws_cfg: dict[str, Any],
    user_cfg: dict[str, Any],
    key: str,
    default: str = "",
) -> str:
    env_val = _first_env(*env_names)
    if env_val is not None:
        return env_val
    ws_val = ws_cfg.get(key)
    if ws_val is not None and str(ws_val).strip() != "":
        return str(ws_val).strip()
    user_val = user_cfg.get(key)
    if user_val is not None and str(user_val).strip() != "":
        return str(user_val).strip()
    return default


def load_jira_config(workspace: Path, *, require_auth: bool = True) -> JiraConfig:
    """Resolve Jira configuration from env > workspace `.atc/jira.json` > user config."""
    ws_cfg = _load_workspace_config(workspace)
    user_cfg = _load_user_config()

    base_url_raw = _pick_setting(
        ("JIRA_BASE_URL", "ATC_JIRA_BASE_URL"), ws_cfg, user_cfg, "base_url"
    )
    email = _first_env("JIRA_EMAIL", "JIRA_USER_EMAIL", "ATC_JIRA_EMAIL") or str(
        user_cfg.get("email") or ""
    ).strip()
    api_token = _first_env("JIRA_API_TOKEN", "ATC_JIRA_API_TOKEN") or str(
        user_cfg.get("api_token") or user_cfg.get("token") or user_cfg.get("password") or ""
    ).strip()
    project = _pick_setting(("JIRA_PROJECT", "ATC_JIRA_PROJECT"), ws_cfg, user_cfg, "project")
    jql = _pick_setting(("JIRA_JQL", "ATC_JIRA_JQL"), ws_cfg, user_cfg, "jql")
    issue_type = _pick_setting(
        ("JIRA_ISSUE_TYPE", "ATC_JIRA_ISSUE_TYPE"), ws_cfg, user_cfg, "issue_type", "Task"
    )
    api_version = _pick_setting(
        ("JIRA_API_VERSION", "ATC_JIRA_API_VERSION"), ws_cfg, user_cfg, "api_version", "3"
    )
    auth_mode = _pick_setting(
        ("JIRA_AUTH_MODE", "ATC_JIRA_AUTH_MODE"), ws_cfg, user_cfg, "auth_mode", ""
    ).lower()
    review_provider = _pick_setting(
        ("JIRA_REVIEW_PROVIDER", "ATC_JIRA_REVIEW_PROVIDER"),
        ws_cfg,
        user_cfg,
        "review_provider",
        "auto",
    ).lower()

    transitions_env = _first_env("JIRA_STATUS_TRANSITIONS", "ATC_JIRA_STATUS_TRANSITIONS")
    if transitions_env is not None:
        status_transitions = _parse_status_transitions(transitions_env)
    elif "status_transitions" in ws_cfg and ws_cfg["status_transitions"] is not None:
        status_transitions = _parse_status_transitions(ws_cfg["status_transitions"])
    else:
        status_transitions = _parse_status_transitions(user_cfg.get("status_transitions"))

    if api_version not in ("2", "3"):
        raise TaskProviderError(
            f"Unsupported Jira api_version '{api_version}': expected '2' or '3'."
        )
    if auth_mode not in ("", "basic", "bearer"):
        raise TaskProviderError(
            f"Unsupported Jira auth_mode '{auth_mode}': expected 'basic' or 'bearer'."
        )

    base_url = _validate_base_url(base_url_raw) if base_url_raw else ""

    if require_auth:
        if not base_url:
            raise TaskProviderError(
                "Jira base URL is not configured. Set JIRA_BASE_URL or `.atc/jira.json`."
            )
        if not api_token:
            raise TaskProviderError(
                "Jira credentials are not configured. "
                "Set JIRA_API_TOKEN (or chmod-600 user config)."
            )
        effective_auth = auth_mode or ("basic" if email else "bearer")
        if effective_auth == "basic" and not email:
            raise TaskProviderError(
                "Jira basic auth requires JIRA_EMAIL (or set JIRA_AUTH_MODE=bearer)."
            )
        auth_mode = effective_auth

    return JiraConfig(
        base_url=base_url,
        email=email,
        api_token=api_token,
        project=project,
        jql=jql,
        issue_type=issue_type,
        api_version=api_version,
        auth_mode=auth_mode,
        review_provider=review_provider,
        status_transitions=status_transitions,
    )


def _sanitize_error_text(text: str, config: JiraConfig) -> str:
    cleaned = text
    if config.api_token:
        cleaned = cleaned.replace(config.api_token, "[REDACTED]")
        if config.email:
            basic = base64.b64encode(f"{config.email}:{config.api_token}".encode()).decode("ascii")
            cleaned = cleaned.replace(basic, "[REDACTED]")
    cleaned = cleaned.strip()
    if len(cleaned) > _MAX_ERROR_CHARS:
        return f"{cleaned[:_MAX_ERROR_CHARS]}...(truncated)"
    return cleaned


def _adf_to_text(node: Any) -> str:
    """Convert Jira Cloud ADF JSON (v3) or plain string (v2) to readable text."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if not isinstance(node, dict):
        return str(node)

    node_type = str(node.get("type") or "")
    children = node.get("content") or []

    if node_type == "text":
        return str(node.get("text") or "")
    if node_type == "hardBreak":
        return "\n"
    if node_type == "inlineCard":
        attrs = node.get("attrs") or {}
        return str(attrs.get("url") or "")
    if node_type == "mention":
        attrs = node.get("attrs") or {}
        name = str(attrs.get("text") or attrs.get("id") or "").lstrip("@")
        return f"@{name}" if name else ""
    if node_type == "codeBlock":
        attrs = node.get("attrs") or {}
        lang = str(attrs.get("language") or "")
        body = "".join(_adf_to_text(c) for c in children)
        return f"```{lang}\n{body}\n```"
    if node_type == "heading":
        attrs = node.get("attrs") or {}
        level = max(1, min(6, int(attrs.get("level") or 1)))
        inner = "".join(_adf_to_text(c) for c in children).strip()
        return f"{'#' * level} {inner}"
    if node_type == "blockquote":
        inner = _adf_to_text({"type": "doc", "content": children}).strip()
        return "\n".join(f"> {line}" for line in inner.splitlines())
    if node_type == "bulletList":
        lines = []
        for item in children:
            text = _adf_to_text(item).strip()
            if text:
                lines.append(f"- {text}")
        return "\n".join(lines)
    if node_type == "orderedList":
        lines = []
        for idx, item in enumerate(children, start=1):
            text = _adf_to_text(item).strip()
            if text:
                lines.append(f"{idx}. {text}")
        return "\n".join(lines)
    if node_type == "tableRow":
        cells = [_adf_to_text(c).strip().replace("\n", " ") for c in children]
        return " | ".join(cells)
    if node_type in ("table", "doc", "panel"):
        blocks = [_adf_to_text(c).strip() for c in children]
        sep = "\n" if node_type == "table" else "\n\n"
        return sep.join(b for b in blocks if b)
    if node_type in ("paragraph", "listItem", "tableCell", "tableHeader"):
        sep = "\n" if node_type == "listItem" else ""
        parts = [_adf_to_text(c) for c in children]
        if node_type == "listItem":
            return sep.join(p.strip() for p in parts if p.strip())
        return sep.join(parts)

    return "".join(_adf_to_text(c) for c in children)


def _text_to_adf(text: str) -> dict[str, Any]:
    """Convert plain text/Markdown string into minimal valid Jira Cloud ADF (v3)."""
    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return {"type": "doc", "version": 1, "content": []}
    blocks: list[dict[str, Any]] = []
    for para in re.split(r"\n{2,}", normalized):
        lines = para.split("\n")
        content: list[dict[str, Any]] = []
        for idx, line in enumerate(lines):
            if idx > 0:
                content.append({"type": "hardBreak"})
            if line:
                content.append({"type": "text", "text": line})
        if content:
            blocks.append({"type": "paragraph", "content": content})
    return {"type": "doc", "version": 1, "content": blocks}


def _escape_jql_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _is_jql_filter(queue_filter: str) -> bool:
    stripped = queue_filter.strip()
    if stripped.lower().startswith("jql:"):
        return True
    return bool(_JQL_OPERATOR_RE.search(stripped))


def _split_order_by(clause: str) -> tuple[str, str]:
    match = _JQL_ORDER_BY_RE.search(clause)
    if not match:
        return clause.strip(), ""
    return clause[: match.start()].strip(), clause[match.start() :].strip()


def _build_queue_jql(queue_filter: str, *, project: str = "", base_jql: str = "") -> str:
    """Build a Jira JQL query from a label or JQL filter with optional project/base scoping."""
    raw_filter = queue_filter.strip()
    raw_base = base_jql.strip()
    if not raw_filter and not raw_base:
        raise TaskProviderError("Jira queue filter and base JQL are both empty.")

    clauses: list[str] = []
    order_by = ""

    if raw_base:
        base_body, base_order = _split_order_by(raw_base)
        if base_body:
            clauses.append(f"({base_body})")
        if base_order:
            order_by = base_order

    if raw_filter:
        if _is_jql_filter(raw_filter):
            expr = raw_filter[4:].strip() if raw_filter.lower().startswith("jql:") else raw_filter
            filter_body, filter_order = _split_order_by(expr)
            if filter_body:
                clauses.append(f"({filter_body})")
            if filter_order:
                order_by = filter_order
        else:
            escaped_label = _escape_jql_string(raw_filter)
            clauses.append(f'labels = "{escaped_label}"')
            clauses.append("statusCategory != Done")

    combined_for_project_check = " ".join(clauses)
    clean_project = project.strip()
    if clean_project and not _JQL_PROJECT_RE.search(combined_for_project_check):
        escaped_project = _escape_jql_string(clean_project)
        clauses.insert(0, f'project = "{escaped_project}"')

    if not clauses:
        raise TaskProviderError("Jira JQL filter did not produce any search clauses.")

    query = " AND ".join(clauses)
    if not order_by:
        order_by = "ORDER BY priority DESC, created ASC"
    return f"{query} {order_by}"


def _normalize_jira_key(item_id: str) -> str:
    cleaned = str(item_id).strip()
    if cleaned.startswith("#"):
        cleaned = cleaned[1:].strip()
    if not cleaned or not _JIRA_KEY_RE.fullmatch(cleaned):
        raise TaskProviderError(f"Invalid Jira issue key: {item_id!r}")
    return cleaned


def _normalize_jira_state(status_obj: Any) -> str:
    if not isinstance(status_obj, dict):
        return "OPEN"
    cat = status_obj.get("statusCategory")
    if isinstance(cat, dict) and str(cat.get("key") or "").strip().lower() == "done":
        return "CLOSED"
    name = str(status_obj.get("name") or "").strip().lower()
    return "CLOSED" if name in _DONE_STATUS_NAMES else "OPEN"


def _detect_remote_kind(remote_url: str) -> str:
    cleaned = remote_url.strip()
    if not cleaned:
        return "local"
    host = ""
    if "://" in cleaned:
        parsed = urllib.parse.urlparse(cleaned)
        host = (parsed.hostname or "").lower()
    else:
        scp_match = _SCP_REMOTE_RE.match(cleaned)
        if scp_match:
            host = scp_match.group("host").lower()
    if host == "github.com" or host.endswith(".github.com"):
        return "github"
    if (
        host == "dev.azure.com"
        or host == "ssh.dev.azure.com"
        or host.endswith(".visualstudio.com")
    ):
        return "azdo"
    return "local"


async def _run_git(*args: str, cwd: Path, timeout_seconds: float = 15.0) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        "git",
        *args,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        **subprocess_session_kwargs(),
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
    except TimeoutError:
        await terminate_process_group(proc)
        return 124, f"git command timed out after {timeout_seconds:.0f}s"
    except asyncio.CancelledError:
        await terminate_process_group(proc)
        raise

    stdout = stdout_b.decode("utf-8", errors="replace").strip()
    stderr = stderr_b.decode("utf-8", errors="replace").strip()
    return int(proc.returncode or 0), stdout if proc.returncode == 0 else (stderr or stdout)


def _format_jira_http_error(body: str, status_code: int, reason: str) -> str:
    detail = ""
    try:
        parsed = json.loads(body) if body.strip() else {}
    except json.JSONDecodeError:
        parsed = {}
    if isinstance(parsed, dict):
        parts: list[str] = []
        msgs = parsed.get("errorMessages") or []
        if isinstance(msgs, list):
            parts.extend(str(m) for m in msgs if m)
        errs = parsed.get("errors") or {}
        if isinstance(errs, dict):
            parts.extend(f"{k}: {v}" for k, v in errs.items() if v)
        detail = "; ".join(parts)
    if not detail:
        detail = body.strip() or reason
    return f"Jira API HTTP {status_code}: {detail}"


class JiraTaskProvider:
    """TaskProvider backed by Jira REST API paired with GitHub, AzDO, or local reviews."""

    name = "jira"
    display_name = "Jira Issues"

    def __init__(
        self,
        *,
        github_provider: TaskProvider | None = None,
        local_provider: TaskProvider | None = None,
        review_providers: dict[str, TaskProvider] | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._github_provider: TaskProvider = github_provider or GitHubTaskProvider()
        self._local_provider: TaskProvider = local_provider or LocalTaskProvider()
        self._review_providers: dict[str, TaskProvider] = dict(review_providers or {})
        self._timeout_seconds = timeout_seconds

    def _build_auth_header(self, config: JiraConfig) -> str:
        mode = config.auth_mode or ("basic" if config.email else "bearer")
        if mode == "bearer":
            return f"Bearer {config.api_token}"
        raw = f"{config.email}:{config.api_token}".encode()
        encoded = base64.b64encode(raw).decode("ascii")
        return f"Basic {encoded}"

    def _request_sync(
        self,
        config: JiraConfig,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{config.base_url}/rest/api/{config.api_version}/{path.lstrip('/')}"
        if query:
            url = f"{url}?{urllib.parse.urlencode(query)}"

        data: bytes | None = None
        headers = {
            "Authorization": self._build_auth_header(config),
            "Accept": "application/json",
        }
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_seconds) as resp:
                status = getattr(resp, "status", 200)
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            msg = _format_jira_http_error(err_body, exc.code, str(exc.reason))
            raise TaskProviderError(_sanitize_error_text(msg, config)) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            msg = f"Jira API request failed ({method.upper()} {path}): {exc}"
            raise TaskProviderError(_sanitize_error_text(msg, config)) from None

        if status == 204 or not raw.strip():
            return {}
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TaskProviderError(
                _sanitize_error_text(f"Invalid JSON from Jira API ({path}): {exc}", config)
            ) from None
        if not isinstance(decoded, dict):
            raise TaskProviderError(f"Expected JSON object from Jira API ({path})")
        return decoded

    async def _request(
        self,
        config: JiraConfig,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self._request_sync, config, method, path, query=query, payload=payload
        )

    def _to_work_item(self, config: JiraConfig, raw: dict[str, Any]) -> WorkItem:
        key = str(raw.get("key") or raw.get("id") or "")
        fields = raw.get("fields") or {}
        labels = [str(lbl) for lbl in (fields.get("labels") or []) if str(lbl).strip()]
        return WorkItem(
            id=key,
            title=str(fields.get("summary") or ""),
            url=f"{config.base_url}/browse/{key}" if key else "",
            state=_normalize_jira_state(fields.get("status")),
            body=_adf_to_text(fields.get("description")),
            labels=labels,
        )

    def _lookup_entry_point_provider(self, name: str) -> TaskProvider | None:
        if name in self._review_providers:
            return self._review_providers[name]
        for ep in entry_points(group="atc.task_providers"):
            if ep.name == name:
                cls_or_obj = ep.load()
                provider = cls_or_obj() if callable(cls_or_obj) else cls_or_obj
                self._review_providers[name] = provider
                return provider
        return None

    async def resolve_review_backend_name(self, workspace: Path) -> str:
        """Determine the paired review backend name (`github`, `azdo`, `local`, etc.)."""
        config = load_jira_config(workspace, require_auth=False)
        configured = config.review_provider.strip().lower() or "auto"
        if configured != "auto":
            return configured
        rc, out = await _run_git("-C", str(workspace), "remote", "get-url", "origin", cwd=workspace)
        if rc == 0 and out.strip():
            return _detect_remote_kind(out)
        return "local"

    async def _resolve_review_backend(self, workspace: Path) -> tuple[str, TaskProvider]:
        config = load_jira_config(workspace, require_auth=False)
        configured = config.review_provider.strip().lower() or "auto"
        detected = await self.resolve_review_backend_name(workspace)
        if detected == self.name:
            raise TaskProviderError("Jira review_provider cannot be set to 'jira'.")
        if detected == "github":
            return "github", self._github_provider
        if detected == "local":
            return "local", self._local_provider
        provider = self._lookup_entry_point_provider(detected)
        if provider is not None:
            return detected, provider
        if configured == "auto":
            return "local", self._local_provider
        raise TaskProviderError(
            f"Configured Jira review provider '{detected}' is not installed."
        )

    async def validate_workspace(self, path: str | Path) -> Path:
        """Resolve and validate the workspace directory and any `.atc/jira.json` config."""
        target = Path(path).expanduser().resolve()
        if not target.is_dir():
            raise TaskProviderError(f"Directory does not exist: {target}")
        rc, out = await _run_git("-C", str(target), "rev-parse", "--show-toplevel", cwd=target)
        root = Path(out.splitlines()[0]).resolve() if rc == 0 and out.strip() else target
        load_jira_config(root, require_auth=False)
        return root

    async def count_open_reviews(self, workspace: Path) -> int:
        """Count open reviews on the paired review backend."""
        _, backend = await self._resolve_review_backend(workspace)
        return await backend.count_open_reviews(workspace)

    async def list_queued_items(
        self, workspace: Path, queue_filter: str, limit: int = 20
    ) -> list[WorkItem]:
        """List open Jira issues matching a label or JQL filter."""
        config = load_jira_config(workspace, require_auth=True)
        jql = _build_queue_jql(queue_filter, project=config.project, base_jql=config.jql)
        search_path = "search/jql" if config.api_version == "3" else "search"
        data = await self._request(
            config,
            "POST",
            search_path,
            payload={
                "jql": jql,
                "maxResults": max(1, int(limit)),
                "fields": ["summary", "description", "labels", "status"],
            },
        )
        issues = data.get("issues") or []
        return [self._to_work_item(config, item) for item in issues if isinstance(item, dict)]

    async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
        """Fetch metadata, description, labels, and state for a Jira issue."""
        key = _normalize_jira_key(item_id)
        config = load_jira_config(workspace, require_auth=True)
        data = await self._request(
            config,
            "GET",
            f"issue/{urllib.parse.quote(key, safe='')}",
            query={"fields": "summary,description,labels,status"},
        )
        return self._to_work_item(config, data)

    async def transition_item(
        self,
        workspace: Path,
        item_id: str,
        remove_tag: str | None,
        add_tag: str | None,
    ) -> None:
        """Update Jira labels and optionally trigger a configured workflow transition."""
        key = _normalize_jira_key(item_id)
        config = load_jira_config(workspace, require_auth=True)
        quoted_key = urllib.parse.quote(key, safe="")

        label_ops: list[dict[str, str]] = []
        if remove_tag and remove_tag.strip():
            label_ops.append({"remove": remove_tag.strip()})
        if add_tag and add_tag.strip():
            label_ops.append({"add": add_tag.strip()})
        if label_ops:
            await self._request(
                config,
                "PUT",
                f"issue/{quoted_key}",
                payload={"update": {"labels": label_ops}},
            )

        target_status = config.status_transitions.get(add_tag.strip()) if add_tag else None
        if not target_status:
            return

        trans_resp = await self._request(config, "GET", f"issue/{quoted_key}/transitions")
        transitions = trans_resp.get("transitions") or []
        target_lower = target_status.lower()
        matched_id = ""
        available: list[str] = []
        for tr in transitions:
            if not isinstance(tr, dict):
                continue
            tr_name = str(tr.get("name") or "").strip()
            to_obj = tr.get("to") if isinstance(tr.get("to"), dict) else {}
            to_name = str(to_obj.get("name") or "").strip()
            if tr_name:
                available.append(tr_name)
            if tr_name.lower() == target_lower or to_name.lower() == target_lower:
                matched_id = str(tr.get("id") or "")
                break

        if matched_id:
            await self._request(
                config,
                "POST",
                f"issue/{quoted_key}/transitions",
                payload={"transition": {"id": matched_id}},
            )
            return

        current = await self._request(
            config,
            "GET",
            f"issue/{quoted_key}",
            query={"fields": "status"},
        )
        cur_status = str(((current.get("fields") or {}).get("status") or {}).get("name") or "")
        if cur_status.strip().lower() == target_lower:
            return
        avail_str = ", ".join(available) if available else "(none)"
        raise TaskProviderError(
            f"No Jira transition matching '{target_status}' for {key} "
            f"(available: {avail_str})"
        )

    async def mark_review_ready(self, workspace: Path, review_id: str) -> None:
        """Promote the paired draft review to ready for human review."""
        _, backend = await self._resolve_review_backend(workspace)
        await backend.mark_review_ready(workspace, review_id)

    async def post_comment(
        self, workspace: Path, target_kind: str, target_id: str, body: str
    ) -> None:
        """Post a comment on a Jira issue or paired pull/merge request."""
        if target_kind == "pr":
            _, backend = await self._resolve_review_backend(workspace)
            await backend.post_comment(workspace, target_kind, target_id, body)
            return

        key = _normalize_jira_key(target_id)
        config = load_jira_config(workspace, require_auth=True)
        quoted_key = urllib.parse.quote(key, safe="")
        comment_body: Any = _text_to_adf(body) if config.api_version == "3" else body
        await self._request(
            config,
            "POST",
            f"issue/{quoted_key}/comment",
            payload={"body": comment_body},
        )

    async def init_tags(
        self, workspace: Path, tags: dict[str, tuple[str, str]]
    ) -> None:
        """Verify Jira authentication and optional project access (labels are free-form)."""
        config = load_jira_config(workspace, require_auth=True)
        await self._request(config, "GET", "myself")
        if config.project:
            await self._request(
                config,
                "GET",
                f"project/{urllib.parse.quote(config.project, safe='')}",
            )

    async def create_draft_review(
        self,
        workspace: Path,
        *,
        branch: str,
        base_branch: str,
        title: str,
        body: str,
    ) -> tuple[int, str]:
        """Create a draft review via the paired review backend."""
        backend_name, backend = await self._resolve_review_backend(workspace)
        create_draft = getattr(backend, "create_draft_review", None)
        if not callable(create_draft):
            raise TaskProviderError(
                f"Paired review backend '{backend_name}' does not support create_draft_review."
            )
        return await create_draft(
            workspace,
            branch=branch,
            base_branch=base_branch,
            title=title,
            body=body,
        )

    async def get_review_context(
        self,
        workspace: Path,
        review_id: str,
        *,
        max_diff_chars: int = 50_000,
    ) -> dict[str, Any]:
        """Fetch review metadata and diff from the paired backend (or local git diff)."""
        backend_name, backend = await self._resolve_review_backend(workspace)
        get_ctx = getattr(backend, "get_review_context", None)
        ctx: dict[str, Any] = (
            await get_ctx(workspace, review_id, max_diff_chars=max_diff_chars)
            if callable(get_ctx)
            else {}
        )
        if (
            backend_name == "local"
            and ctx
            and ctx.get("head_branch")
            and not ctx.get("diff")
            and (workspace / ".git").exists()
        ):
            head_branch = str(ctx["head_branch"])
            base_branch = str(ctx.get("base_branch") or "main")
            rc_origin, _ = await _run_git(
                "-C",
                str(workspace),
                "rev-parse",
                "--verify",
                f"refs/remotes/origin/{base_branch}",
                cwd=workspace,
            )
            base_ref = f"origin/{base_branch}" if rc_origin == 0 else base_branch
            diff_spec = f"{base_ref}...{head_branch}"
            rc_files, files_out = await _run_git(
                "-C", str(workspace), "diff", "--name-only", diff_spec, cwd=workspace
            )
            if rc_files == 0 and files_out:
                ctx["files"] = [ln.strip() for ln in files_out.splitlines() if ln.strip()]
            rc_diff, diff_out = await _run_git(
                "-C", str(workspace), "diff", diff_spec, cwd=workspace
            )
            if rc_diff == 0 and diff_out:
                if len(diff_out) > max_diff_chars:
                    diff_out = (
                        f"{diff_out[:max_diff_chars]}\n\n"
                        f"... (diff truncated at {max_diff_chars} chars)"
                    )
                ctx["diff"] = diff_out
        return ctx

    async def update_review(
        self,
        workspace: Path,
        review_id: str,
        *,
        title: str | None = None,
        body: str | None = None,
    ) -> None:
        """Update title/body on the paired review backend if supported."""
        _, backend = await self._resolve_review_backend(workspace)
        updater = getattr(backend, "update_review", None)
        if callable(updater):
            await updater(workspace, review_id, title=title, body=body)

    async def get_review_checks(
        self,
        workspace: Path,
        review_id: str,
        *,
        expected_sha: str = "",
        include_failure_logs: bool = False,
    ) -> CICheckResult:
        """Query remote CI checks on the paired review backend if supported."""
        _, backend = await self._resolve_review_backend(workspace)
        checker = getattr(backend, "get_review_checks", None)
        if callable(checker):
            return await checker(
                workspace,
                review_id,
                expected_sha=expected_sha,
                include_failure_logs=include_failure_logs,
            )
        return CICheckResult(
            status="none",
            summary="No remote CI checks configured for local review workflow",
        )

    async def create_followup_item(
        self,
        workspace: Path,
        *,
        title: str,
        body: str,
        labels: list[str] | None = None,
        excluded_labels: set[str] | None = None,
    ) -> str:
        """Create a follow-up Jira issue, stripping excluded runner labels to prevent loops."""
        config = load_jira_config(workspace, require_auth=True)
        if not config.project:
            raise TaskProviderError(
                "Jira project key is required to create follow-up issues. "
                "Set JIRA_PROJECT or `.atc/jira.json`."
            )
        excluded = {lbl.strip().lower() for lbl in (excluded_labels or set()) if lbl.strip()}
        allowed_labels: list[str] = []
        seen: set[str] = set()
        for raw_lbl in labels or []:
            clean = raw_lbl.strip()
            lowered = clean.lower()
            if clean and lowered not in excluded and lowered not in seen:
                allowed_labels.append(clean)
                seen.add(lowered)

        fields: dict[str, Any] = {
            "project": {"key": config.project},
            "issuetype": {"name": config.issue_type},
            "summary": title,
            "description": _text_to_adf(body) if config.api_version == "3" else body,
        }
        if allowed_labels:
            fields["labels"] = allowed_labels

        data = await self._request(config, "POST", "issue", payload={"fields": fields})
        key = str(data.get("key") or "").strip()
        if not key:
            raise TaskProviderError("Jira issue creation response did not include an issue key.")
        return f"{config.base_url}/browse/{key}"
