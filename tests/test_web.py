"""Tests for FastAPI web dashboard endpoints, static SVG assets, and HTML rendering."""

from __future__ import annotations

import json
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from atc.agents import AgentRegistry, QuotaBucket, QuotaGroup, QuotaReport
from atc.coordinator import Coordinator
from atc.db import Database
from atc.providers import LocalTaskProvider, TaskProviderRegistry, WorkItem
from atc.web import create_app


class StubAgent:
    name = "agy"
    display_name = "Stub Agy"

    def is_available(self) -> bool:
        return True

    async def list_models(self) -> list[dict[str, str]]:
        return [{"id": "gemini-4-neon-high", "label": "Gemini 4 Neon (High)"}]

    async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
        return QuotaReport(
            selected_group="Gemini Models",
            fetched_at="2026-12-17T14:00:00Z",
            groups=[
                QuotaGroup(
                    name="Gemini Models",
                    description="Gemini",
                    buckets=[
                        QuotaBucket("w", "Weekly", "weekly", 0.9, "2026-12-23T16:00:00Z"),
                        QuotaBucket("5h", "5h", "5h", 0.9, "2026-12-17T18:00:00Z"),
                    ],
                )
            ],
        )

    async def run_turn(self, request, on_event=None):
        raise NotImplementedError


class StubTaskProvider:
    name = "github"
    display_name = "Stub GitHub"

    async def validate_workspace(self, path: str | Path) -> Path:
        return Path(path).resolve()

    async def count_open_reviews(self, workspace: Path) -> int:
        return 0

    async def list_queued_items(self, workspace: Path, queue_filter: str, limit: int = 20):
        return []

    async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
        return WorkItem(
            id=str(item_id),
            title=f"Issue {item_id}",
            url=f"https://github.com/org/repo/issues/{item_id}",
        )

    async def transition_item(self, workspace, item_id, remove_tag, add_tag) -> None:
        return None

    async def mark_review_ready(self, workspace: Path, review_id: str) -> None:
        return None

    async def post_comment(self, workspace, target_kind, target_id, body) -> None:
        return None

    async def init_tags(self, workspace: Path, tags: dict[str, tuple[str, str]]) -> None:
        return None


def test_web_routes_assets_and_provider_crud(tmp_path: Path) -> None:
    repo_dir = tmp_path / "alpha"
    repo_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(StubAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(StubTaskProvider())
    providers.register(LocalTaskProvider())

    coord = Coordinator(db, agents=agents, task_providers=providers)
    await_models_init = [{"id": "gemini-4-neon-high", "label": "Gemini 4 Neon (High)"}]
    coord.agent_models["agy"] = await_models_init
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        # Dashboard & static SVG assets
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "Agent Task Coordinator" in r_home.text
        assert 'id="poll-clocks"' in r_home.text
        assert 'id="clock-last-poll"' in r_home.text
        assert 'id="clock-next-poll"' in r_home.text
        assert 'id="active-task-box"' in r_home.text
        assert 'name="ci_checks_enabled"' in r_home.text
        assert 'name="ci_timeout_sec"' in r_home.text
        assert 'name="ci_poll_interval_sec"' in r_home.text
        assert "renderPollClocks" in r_home.text
        assert 'id="activity-log"' not in r_home.text
        assert "renderActivityLog" not in r_home.text
        poll_fn_start = r_home.text.index("function renderPollClocks()")
        draining_idx = r_home.text.index("STATE.engine_state === 'draining'", poll_fn_start)
        active_idx = r_home.text.index("STATE.active_task", poll_fn_start)
        assert draining_idx < active_idx

        r_logo = client.get("/assets/atc.svg")
        assert r_logo.status_code == 200
        assert "<svg" in r_logo.text

        r_fav = client.get("/assets/favicon.svg")
        assert r_fav.status_code == 200
        assert "<svg" in r_fav.text

        # State JSON includes available plugins, models, live activity, and poll clocks
        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        body = r_state.json()
        assert body["runner_enabled"] is False
        assert body["current_activity"] == "Coordinator paused."
        assert "current_activity_at" in body
        assert "last_poll_at" in body
        assert "next_poll_at" in body
        assert body["available_agents"][0]["name"] == "agy"
        assert body["available_agents"][0]["available"] is True
        assert body["available_agents"][0]["models"][0]["id"] == "gemini-4-neon-high"
        assert {p["name"] for p in body["available_task_providers"]} == {"github", "local"}

        # Add repo with providers
        r_add = client.post(
            "/api/repos",
            json={"path": str(repo_dir), "task_provider": "github", "agent_provider": "agy"},
        )
        assert r_add.status_code == 201
        repo_id = r_add.json()["repo"]["id"]

        # Reject unknown provider cleanly
        r_bad = client.post(
            "/api/repos",
            json={"path": str(repo_dir), "task_provider": "unknown"},
        )
        assert r_bad.status_code == 400

        # Patch repo with multiple task providers & per-repo model/quota overrides
        r_patch = client.patch(
            f"/api/repos/{repo_id}",
            json={
                "enabled": False,
                "max_rounds": 4,
                "task_providers": ["github", "local"],
                "worker_model": "claude-opus-5-5-high",
                "review_model": "gemini-4-neon-high",
                "quota_group": "Claude and GPT models",
            },
        )
        assert r_patch.status_code == 200
        patched = r_patch.json()["repo"]
        assert patched["enabled"] == 0
        assert patched["max_rounds"] == 4
        assert patched["task_providers"] == ["github", "local"]
        assert patched["worker_model"] == "claude-opus-5-5-high"
        assert patched["review_model"] == "gemini-4-neon-high"
        assert patched["quota_group"] == "Claude and GPT models"

        # Toggle coordinator
        r_toggle = client.post("/api/runner/toggle", json={"enabled": True})
        assert r_toggle.status_code == 200
        assert r_toggle.json()["runner_enabled"] is True

        # Update settings
        r_set = client.post(
            "/api/settings",
            json={"min_5h_pct": "25", "ci_checks_enabled": "false", "ci_timeout_sec": "300"},
        )
        assert r_set.status_code == 200
        assert r_set.json()["settings"]["min_5h_pct"] == "25"
        assert r_set.json()["settings"]["ci_checks_enabled"] == "false"
        assert r_set.json()["settings"]["ci_timeout_sec"] == "300"

        # Trigger issue & view task detail page
        r_trig = client.post(f"/api/repos/{repo_id}/trigger", json={"issue_number": 15})
        assert r_trig.status_code == 201
        task_id = r_trig.json()["task"]["id"]

        r_detail = client.get(f"/tasks/{task_id}")
        assert r_detail.status_code == 200
        assert "alpha#15" in r_detail.text

        # Init labels should not overwrite current_activity
        prev_activity = coord.current_activity
        r_labels = client.post(f"/api/repos/{repo_id}/init-labels")
        assert r_labels.status_code == 200
        assert coord.current_activity == prev_activity

        # Refresh updates last_poll_at in returned snapshot
        r_refresh = client.post("/api/runner/refresh")
        assert r_refresh.status_code == 200
        assert r_refresh.json()["last_poll_at"] is not None

        # Delete repo
        r_del = client.delete(f"/api/repos/{repo_id}")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True


def test_theme_switcher_and_light_assets(tmp_path: Path) -> None:
    repo_dir = tmp_path / "alpha"
    repo_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    repo = db.add_repo("alpha", str(repo_dir))
    task = db.create_task(repo["id"], 42, issue_title="Theme check", status="queued")

    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(StubAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(StubTaskProvider())
    coord = Coordinator(db, agents=agents, task_providers=providers)
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        r_light_logo = client.get("/assets/atc-light.svg")
        assert r_light_logo.status_code == 200
        assert "<svg" in r_light_logo.text

        for path in ("/", "/analytics", f"/tasks/{task['id']}"):
            resp = client.get(path)
            assert resp.status_code == 200
            html = resp.text

            assert ':root[data-theme="light"]' in html
            assert "color-scheme: light;" in html
            assert html.index("localStorage.getItem('atc-theme')") < html.index("<style>")

            assert 'class="theme-switcher"' in html
            assert 'data-theme-choice="light"' in html
            assert 'data-theme-choice="dark"' in html
            assert 'data-theme-choice="system"' in html

            assert 'src="/assets/atc.svg"' in html
            assert "logo-dark" in html
            assert 'src="/assets/atc-light.svg"' in html
            assert "logo-light" in html

            assert "prefers-color-scheme: light" in html
            assert "function setTheme" in html
            assert "addEventListener('storage'" in html


class _ThemeAssetParser(HTMLParser):
    """Extract inline head/body scripts and theme switcher button values."""

    def __init__(self) -> None:
        super().__init__()
        self._in_head = False
        self._in_script = False
        self._script_chunks: list[str] = []
        self.head_scripts: list[str] = []
        self.body_scripts: list[str] = []
        self.theme_choices: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "head":
            self._in_head = True
        elif tag == "script":
            self._in_script = True
            self._script_chunks = []
        elif tag == "button" and "data-theme-choice" in attr_map:
            choice = attr_map["data-theme-choice"]
            if choice is not None:
                self.theme_choices.append(choice)

    def handle_endtag(self, tag: str) -> None:
        if tag == "head":
            self._in_head = False
        elif tag == "script" and self._in_script:
            body = "".join(self._script_chunks)
            if self._in_head:
                self.head_scripts.append(body)
            else:
                self.body_scripts.append(body)
            self._in_script = False
            self._script_chunks = []

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._script_chunks.append(data)


def _extract_theme_assets(html: str) -> tuple[str, str, list[str]]:
    parser = _ThemeAssetParser()
    parser.feed(html)
    head_script = next(
        (s for s in parser.head_scripts if "localStorage.getItem('atc-theme')" in s),
        "",
    )
    body_script = next(
        (s for s in parser.body_scripts if "THEME_STORAGE_KEY" in s),
        "",
    )
    assert head_script
    assert body_script
    assert parser.theme_choices == ["light", "dark", "system"]
    return head_script, body_script, parser.theme_choices


def _render_index_theme_assets(tmp_path: Path) -> tuple[str, str, list[str]]:
    repo_dir = tmp_path / "alpha"
    repo_dir.mkdir(exist_ok=True)
    db = Database(tmp_path / "atc.db")
    db.add_repo("alpha", str(repo_dir))

    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(StubAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(StubTaskProvider())
    coord = Coordinator(db, agents=agents, task_providers=providers)
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        return _extract_theme_assets(resp.text)


_THEME_JS_HARNESS = """
const fs = require('node:fs');
const vm = require('node:vm');

const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const store = new Map(Object.entries(payload.initialStorage || {}));
let setItemCalls = 0;

const localStorage = {
  getItem(k) {
    if (payload.storageThrows) throw new Error('storage blocked');
    return store.has(k) ? store.get(k) : null;
  },
  setItem(k, v) {
    setItemCalls += 1;
    if (payload.storageThrows) throw new Error('storage blocked');
    store.set(String(k), String(v));
  },
  removeItem(k) {
    if (payload.storageThrows) throw new Error('storage blocked');
    store.delete(String(k));
  },
  clear() {
    if (payload.storageThrows) throw new Error('storage blocked');
    store.clear();
  },
};

const mqlListeners = new Map();
const mql = {
  matches: Boolean(payload.osPrefersLight),
  media: '(prefers-color-scheme: light)',
  addEventListener(type, fn) {
    if (!mqlListeners.has(type)) mqlListeners.set(type, []);
    mqlListeners.get(type).push(fn);
  },
};

const windowListeners = new Map();
const buttons = payload.themeChoices.map((choice) => {
  const classes = new Set();
  const attrs = new Map([['aria-pressed', 'false']]);
  const listeners = new Map();
  return {
    dataset: { themeChoice: choice },
    classList: {
      toggle(cls, force) {
        if (force === undefined) {
          if (classes.has(cls)) { classes.delete(cls); return false; }
          classes.add(cls);
          return true;
        }
        if (force) classes.add(cls);
        else classes.delete(cls);
        return Boolean(force);
      },
      contains(cls) { return classes.has(cls); },
      add(cls) { classes.add(cls); },
      remove(cls) { classes.delete(cls); },
    },
    setAttribute(name, val) { attrs.set(name, String(val)); },
    getAttribute(name) { return attrs.has(name) ? attrs.get(name) : null; },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    _dispatch(type) {
      for (const fn of listeners.get(type) || []) fn({ type });
    },
  };
});

const document = {
  documentElement: { dataset: {} },
  querySelectorAll(sel) {
    return sel === '[data-theme-choice]' ? buttons : [];
  },
  getElementById() { return null; },
};

const windowObj = {
  localStorage,
  document,
  matchMedia: payload.hasMatchMedia ? () => mql : undefined,
  addEventListener(type, fn) {
    if (!windowListeners.has(type)) windowListeners.set(type, []);
    windowListeners.get(type).push(fn);
  },
};

function snapshot() {
  return {
    themePref: document.documentElement.dataset.themePref,
    theme: document.documentElement.dataset.theme,
    storage: Object.fromEntries(store.entries()),
    setItemCalls,
    buttons: Object.fromEntries(
      buttons.map((b) => [
        b.dataset.themeChoice,
        {
          active: b.classList.contains('active'),
          ariaPressed: b.getAttribute('aria-pressed'),
        },
      ])
    ),
  };
}

const ctx = vm.createContext({
  window: windowObj,
  document,
  localStorage,
  setTimeout: () => 0,
  URL,
  fetch: () => Promise.reject(new Error('not stubbed')),
  navigator: {},
});

vm.runInContext(payload.headScript, ctx);
const afterHead = snapshot();
vm.runInContext(payload.bodyScript, ctx);
const afterLoad = snapshot();

const steps = [];
for (const action of payload.actions || []) {
  if (action.type === 'click') {
    const btn = buttons.find((b) => b.dataset.themeChoice === action.choice);
    if (!btn) throw new Error(`Unknown button: ${action.choice}`);
    btn._dispatch('click');
  } else if (action.type === 'set_os_light') {
    mql.matches = Boolean(action.matches);
    const ev = { matches: mql.matches, media: mql.media };
    for (const fn of mqlListeners.get('change') || []) fn(ev);
  } else if (action.type === 'storage_set') {
    store.set(action.key, action.value);
    const ev = { key: action.key, newValue: action.value };
    for (const fn of windowListeners.get('storage') || []) fn(ev);
  } else if (action.type === 'storage_remove') {
    store.delete(action.key);
    const ev = { key: action.key, newValue: null };
    for (const fn of windowListeners.get('storage') || []) fn(ev);
  } else if (action.type === 'storage_clear') {
    store.clear();
    const ev = { key: null, oldValue: null, newValue: null };
    for (const fn of windowListeners.get('storage') || []) fn(ev);
  } else if (action.type === 'call_set_theme') {
    const prefArg = JSON.stringify(action.pref);
    const code = action.persist === undefined
      ? `setTheme(${prefArg})`
      : `setTheme(${prefArg}, ${JSON.stringify(action.persist)})`;
    vm.runInContext(code, ctx);
  } else {
    throw new Error(`Unknown action: ${action.type}`);
  }
  steps.push(snapshot());
}

process.stdout.write(JSON.stringify({ afterHead, afterLoad, steps }));
"""


def _run_theme_js(
    head_script: str,
    body_script: str,
    theme_choices: list[str],
    *,
    initial_storage: dict[str, str] | None = None,
    os_prefers_light: bool = False,
    storage_throws: bool = False,
    has_match_media: bool = True,
    actions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("node is required for client-side JS theme behavior tests")

    payload = {
        "headScript": head_script,
        "bodyScript": body_script,
        "themeChoices": theme_choices,
        "initialStorage": initial_storage or {},
        "osPrefersLight": os_prefers_light,
        "storageThrows": storage_throws,
        "hasMatchMedia": has_match_media,
        "actions": actions or [],
    }
    proc = subprocess.run(
        [node_bin, "-e", _THEME_JS_HARNESS],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"node failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout)


def _assert_theme_state(state: dict[str, Any], *, pref: str, theme: str) -> None:
    assert state["themePref"] == pref
    assert state["theme"] == theme
    for choice, btn in state["buttons"].items():
        expected_active = choice == pref
        assert btn["active"] is expected_active
        assert btn["ariaPressed"] == ("true" if expected_active else "false")


def test_theme_js_initial_resolution_and_fallbacks(tmp_path: Path) -> None:
    head_script, body_script, choices = _render_index_theme_assets(tmp_path)

    cases = [
        ({}, False, True, False, "system", "dark"),
        ({}, True, True, False, "system", "light"),
        ({"atc-theme": "light"}, False, True, False, "light", "light"),
        ({"atc-theme": "dark"}, True, True, False, "dark", "dark"),
        ({"atc-theme": "sepia"}, True, True, False, "system", "light"),
        ({}, True, False, False, "system", "dark"),
    ]
    for initial_storage, os_light, has_mm, throws, exp_pref, exp_theme in cases:
        res = _run_theme_js(
            head_script,
            body_script,
            choices,
            initial_storage=initial_storage,
            os_prefers_light=os_light,
            has_match_media=has_mm,
            storage_throws=throws,
        )
        assert res["afterHead"]["themePref"] == exp_pref
        assert res["afterHead"]["theme"] == exp_theme
        _assert_theme_state(res["afterLoad"], pref=exp_pref, theme=exp_theme)
        assert res["afterLoad"]["setItemCalls"] == 0

    throwing = _run_theme_js(
        head_script,
        body_script,
        choices,
        os_prefers_light=False,
        storage_throws=True,
        actions=[{"type": "click", "choice": "light"}],
    )
    assert throwing["afterHead"]["themePref"] == "system"
    assert throwing["afterHead"]["theme"] == "dark"
    _assert_theme_state(throwing["afterLoad"], pref="system", theme="dark")
    _assert_theme_state(throwing["steps"][0], pref="light", theme="light")


def test_theme_js_click_toggle_persistence_and_matchmedia(tmp_path: Path) -> None:
    head_script, body_script, choices = _render_index_theme_assets(tmp_path)
    res = _run_theme_js(
        head_script,
        body_script,
        choices,
        os_prefers_light=False,
        actions=[
            {"type": "click", "choice": "light"},
            {"type": "set_os_light", "matches": True},
            {"type": "set_os_light", "matches": False},
            {"type": "click", "choice": "dark"},
            {"type": "set_os_light", "matches": True},
            {"type": "click", "choice": "system"},
            {"type": "set_os_light", "matches": False},
            {"type": "set_os_light", "matches": True},
            {"type": "call_set_theme", "pref": "neon"},
        ],
    )
    _assert_theme_state(res["afterLoad"], pref="system", theme="dark")
    s0, s1, s2, s3, s4, s5, s6, s7, s8 = res["steps"]

    # Click light -> persists light and ignores OS switches
    _assert_theme_state(s0, pref="light", theme="light")
    assert s0["storage"]["atc-theme"] == "light"
    calls_after_light = s0["setItemCalls"]
    _assert_theme_state(s1, pref="light", theme="light")
    _assert_theme_state(s2, pref="light", theme="light")
    assert s2["setItemCalls"] == calls_after_light

    # Click dark -> persists dark and ignores OS switch to light
    _assert_theme_state(s3, pref="dark", theme="dark")
    assert s3["storage"]["atc-theme"] == "dark"
    _assert_theme_state(s4, pref="dark", theme="dark")

    # Click system while OS prefers light -> follows live matchMedia without extra writes
    _assert_theme_state(s5, pref="system", theme="light")
    assert s5["storage"]["atc-theme"] == "system"
    calls_after_system = s5["setItemCalls"]
    _assert_theme_state(s6, pref="system", theme="dark")
    _assert_theme_state(s7, pref="system", theme="light")
    assert s7["setItemCalls"] == calls_after_system

    # Invalid explicit preference normalizes and persists as system
    _assert_theme_state(s8, pref="system", theme="light")
    assert s8["storage"]["atc-theme"] == "system"


def test_theme_js_storage_sync_including_clear(tmp_path: Path) -> None:
    head_script, body_script, choices = _render_index_theme_assets(tmp_path)
    res = _run_theme_js(
        head_script,
        body_script,
        choices,
        initial_storage={"atc-theme": "dark"},
        os_prefers_light=False,
        actions=[
            {"type": "storage_set", "key": "atc-theme", "value": "light"},
            {"type": "storage_set", "key": "other-key", "value": "foo"},
            {"type": "storage_clear"},
            {"type": "storage_set", "key": "atc-theme", "value": "dark"},
            {"type": "set_os_light", "matches": True},
            {"type": "storage_clear"},
            {"type": "storage_set", "key": "atc-theme", "value": "invalid-val"},
            {"type": "storage_set", "key": "atc-theme", "value": "dark"},
            {"type": "storage_remove", "key": "atc-theme"},
        ],
    )
    _assert_theme_state(res["afterLoad"], pref="dark", theme="dark")
    assert res["afterLoad"]["setItemCalls"] == 0
    s0, s1, s2, s3, s4, s5, s6, s7, s8 = res["steps"]

    # Another tab sets light
    _assert_theme_state(s0, pref="light", theme="light")
    # Unrelated key change is ignored
    _assert_theme_state(s1, pref="light", theme="light")
    # localStorage.clear() (e.key === null) resets to system (OS dark)
    _assert_theme_state(s2, pref="system", theme="dark")
    assert s2["storage"] == {}
    # Set dark, switch OS to light, then clear() -> resets to system (OS light)
    _assert_theme_state(s3, pref="dark", theme="dark")
    _assert_theme_state(s4, pref="dark", theme="dark")
    _assert_theme_state(s5, pref="system", theme="light")
    # Invalid cross-tab value falls back to system
    _assert_theme_state(s6, pref="system", theme="light")
    # Removing the theme key resets to system
    _assert_theme_state(s7, pref="dark", theme="dark")
    _assert_theme_state(s8, pref="system", theme="light")

    # Cross-tab sync never writes back to localStorage
    assert s8["setItemCalls"] == 0


def test_escalation_banner_audit_and_retry_with_guidance(tmp_path: Path) -> None:
    repo_dir = tmp_path / "alpha"
    wt_dir = tmp_path / "wt-15"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    repo = db.add_repo("alpha", str(repo_dir), max_rounds=3)
    task = db.create_task(
        repo["id"],
        548,
        issue_title="chore(bruin): guard against repeated disambiguated key collisions",
        issue_url="https://github.com/org/repo/issues/548",
        status="needs_human",
        phase="implement",
        round_num=1,
        max_rounds=3,
    )
    db.update_task(
        task["id"],
        branch="chore/548-guard",
        worktree_dir=str(wt_dir),
        worker_conv_id="conv-xyz",
        error_message=(
            "Auto-commit/push failed: git push failed: Running pre-push validation checks...\n"
            "E   ModuleNotFoundError: No module named 'sqlmesh'\n"
            "12 failed, 1660 passed in 7.11s"
        ),
    )

    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(StubAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(StubTaskProvider())
    coord = Coordinator(db, agents=agents, task_providers=providers)
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        r_audit = client.get(f"/api/tasks/{task['id']}/audit")
        assert r_audit.status_code == 200
        audit_json = r_audit.json()
        assert audit_json["escalation"]["code"] == "git_push_hook_failed"
        assert audit_json["task"]["escalation_title"] == (
            "Git push blocked by pre-push checks/tests"
        )

        r_detail = client.get(f"/tasks/{task['id']}")
        assert r_detail.status_code == 200
        html = r_detail.text
        assert "Git push blocked by pre-push checks/tests" in html
        assert "Key Failure Highlights" in html
        assert "ModuleNotFoundError: No module named" in html
        assert "What To Do Next" in html
        assert "agy --resume conv-xyz" in html
        assert f"cd {wt_dir}" in html
        assert 'id="retry-guidance"' in html
        assert "Show full error output" in html

        # Retry without body works and routes pre-PR needs_human session to fix
        r_retry_empty = client.post(f"/api/tasks/{task['id']}/retry")
        assert r_retry_empty.status_code == 200
        retried1 = r_retry_empty.json()["task"]
        assert retried1["status"] == "queued"
        assert retried1["phase"] == "fix"

        # Put back into needs_human and retry with explicit human guidance
        db.update_task(task["id"], status="needs_human", error_message="Still failing")
        r_retry_guided = client.post(
            f"/api/tasks/{task['id']}/retry",
            json={"guidance": "Run uv sync --all-extras first."},
        )
        assert r_retry_guided.status_code == 200
        retried2 = r_retry_guided.json()["task"]
        assert retried2["status"] == "queued"
        assert retried2["phase"] == "fix"
        assert retried2["human_guidance"] == "Run uv sync --all-extras first."


def test_task_detail_followup_chat_and_check_ci_endpoints(tmp_path: Path) -> None:
    from atc.agents import AgentTurnResult, TokenUsage
    from atc.providers import CICheckItem, CICheckResult, TaskProviderError

    repo_dir = tmp_path / "alpha"
    wt_dir = tmp_path / "wt-20"
    repo_dir.mkdir()
    wt_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    repo = db.add_repo("alpha", str(repo_dir), max_rounds=3)
    task = db.create_task(
        repo["id"],
        542,
        issue_title="Bound symlinked pipeline",
        status="approved",
        phase="done",
        round_num=2,
        max_rounds=3,
    )
    db.update_task(
        task["id"],
        worker_conv_id="17db8911-82a2-4092-8c92-8bf642f39744",
        pr_number=556,
        pr_url="https://github.com/tjirab/tff/pull/556",
        branch="feat/542-symlinks",
        worktree_dir=str(wt_dir),
        last_summary="Approved earlier",
    )

    class WebFollowUpAgent(StubAgent):
        async def run_turn(self, request, on_event=None):
            return AgentTurnResult(
                status="SUCCESS",
                conversation_id="17db8911-82a2-4092-8c92-8bf642f39744",
                structured_output=None,
                response_text="Investigated CI failure.",
                usage=TokenUsage(10, 5, 0, 0, 15),
                duration_seconds=0.2,
                num_turns=1,
            )

    class WebCITaskProvider(StubTaskProvider):
        def __init__(self) -> None:
            self.ci_result: CICheckResult | Exception = CICheckResult(
                status="passed",
                checks=[CICheckItem("test (3.12)", "pass", workflow="CI", conclusion="SUCCESS")],
                summary="1/1 checks passed",
            )

        async def get_review_checks(
            self,
            workspace: Path,
            review_id: str,
            *,
            expected_sha: str = "",
            include_failure_logs: bool = False,
        ) -> CICheckResult:
            if isinstance(self.ci_result, Exception):
                raise self.ci_result
            return self.ci_result

    provider = WebCITaskProvider()
    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(WebFollowUpAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(provider)
    coord = Coordinator(db, agents=agents, task_providers=providers)
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        # Approved task detail page renders Conversation & Follow-Up and Check CI button
        r_page = client.get(f"/tasks/{task['id']}")
        assert r_page.status_code == 200
        assert "Conversation &amp; Follow-Up" in r_page.text
        assert 'id="followup-input"' in r_page.text
        assert 'id="followup-reverify"' in r_page.text
        assert 'id="check-ci-btn"' in r_page.text
        assert 'id="ci-panel"' in r_page.text
        assert "function safeHttpUrl" in r_page.text
        assert 'rel="noopener noreferrer"' in r_page.text
        assert "res.snapshot.active_task_id === TASK_ID" in r_page.text

        # Escalation card on needs_human task renders exactly once (no duplicate retry-guidance)
        esc_task = db.create_task(
            repo["id"], 999, issue_title="Escalated", status="needs_human", phase="review"
        )
        db.update_task(esc_task["id"], error_message="Automated review did not approve PR #1")
        db.create_turn(esc_task["id"], kind="review", round_num=1)
        r_esc = client.get(f"/tasks/{esc_task['id']}")
        assert r_esc.status_code == 200
        assert r_esc.text.count('id="retry-guidance"') == 1

        # Empty message returns 400; missing task returns 404
        r_empty = client.post(f"/api/tasks/{task['id']}/followup", json={"message": "   "})
        assert r_empty.status_code == 400
        assert client.post("/api/tasks/999999/followup", json={"message": "hi"}).status_code == 404
        assert client.get("/api/tasks/999999/messages").status_code == 404

        # Chat follow-up succeeds and persists messages
        r_chat = client.post(
            f"/api/tasks/{task['id']}/followup",
            json={"message": "Check why CI failed", "reverify": False},
        )
        assert r_chat.status_code == 200
        assert r_chat.json()["mode"] == "chat"

        r_msgs = client.get(f"/api/tasks/{task['id']}/messages")
        assert r_msgs.status_code == 200
        msgs = r_msgs.json()["messages"]
        assert len(msgs) == 2
        assert msgs[0]["content"] == "Check why CI failed"
        assert msgs[1]["content"] == "Investigated CI failure."

        # Busy/active task conflict returns 409
        db.update_task(task["id"], status="fixing")
        assert (
            client.post(
                f"/api/tasks/{task['id']}/followup",
                json={"message": "Concurrent"},
            ).status_code
            == 409
        )
        db.update_task(task["id"], status="approved")

        # Check CI: passed, 404, 400 (no PR), 502 (provider error), and failed
        r_ci = client.post(f"/api/tasks/{task['id']}/check-ci", json={"auto_fix": False})
        assert r_ci.status_code == 200
        assert r_ci.json()["ci"]["status"] == "passed"
        assert r_ci.json()["triggered_fix"] is False

        assert client.post("/api/tasks/999999/check-ci").status_code == 404
        assert client.post(f"/api/tasks/{esc_task['id']}/check-ci").status_code == 400

        provider.ci_result = TaskProviderError("gh api down")
        assert client.post(f"/api/tasks/{task['id']}/check-ci").status_code == 502

        # Failed CI with auto_fix=False returns failure payload cleanly
        provider.ci_result = CICheckResult(
            status="failed",
            checks=[CICheckItem("test (3.13)", "fail", workflow="CI", conclusion="FAILURE")],
            summary="1 check(s) failed: test (3.13)",
            failed_logs="FAILED test_bruin.py::test_loop",
        )
        r_ci_fail = client.post(f"/api/tasks/{task['id']}/check-ci")
        assert r_ci_fail.status_code == 200
        assert r_ci_fail.json()["ci"]["status"] == "failed"
        assert "FAILED test_bruin.py::test_loop" in r_ci_fail.json()["ci"]["failed_logs"]

        # check-ci with auto_fix=True returns 409 when task is active
        db.update_task(task["id"], status="fixing")
        r_ci_conflict = client.post(f"/api/tasks/{task['id']}/check-ci", json={"auto_fix": True})
        assert r_ci_conflict.status_code == 409
        db.update_task(task["id"], status="approved")

        # Reverify=True queues fix phase cleanly when coordinator is busy/stopped cleanly
        coord._manual_task = None
        db.update_task(task["id"], status="approved")
        r_reverify = client.post(
            f"/api/tasks/{task['id']}/followup",
            json={"message": "Apply follow-up fix", "reverify": True},
        )
        assert r_reverify.status_code == 200
        assert r_reverify.json()["mode"] == "verify"
        assert r_reverify.json()["task"]["phase"] == "fix"
        if coord._manual_task is not None:
            coord._manual_task.cancel()


def test_task_progress_bar_and_manual_mark_done_api(tmp_path: Path) -> None:
    repo_dir = tmp_path / "alpha"
    repo_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    repo = db.add_repo("alpha", str(repo_dir), max_rounds=3)
    task = db.create_task(
        repo["id"],
        26,
        issue_title="Task no longer needed",
        status="needs_human",
        phase="implement",
        stage="test",
        round_num=1,
        max_rounds=3,
    )
    db.update_task(task["id"], error_message="Pre-push hook failed")

    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(StubAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(StubTaskProvider())
    coord = Coordinator(db, agents=agents, task_providers=providers)
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        # Dashboard template includes progress helpers, done filter, and markTaskDone action
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "renderPhaseStepperHtml" in r_home.text
        assert "renderPhaseMiniHtml" in r_home.text
        assert "markTaskDone" in r_home.text
        assert '<option value="done">done</option>' in r_home.text

        # /api/state attaches 6-stage progress payload
        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        state_task = r_state.json()["tasks"][0]
        assert len(state_task["progress"]["steps"]) == 6
        assert state_task["progress"]["current_stage"] == "test"

        # Task detail page shows progress card with all 6 stages and Mark as Done controls
        r_detail = client.get(f"/tasks/{task['id']}")
        assert r_detail.status_code == 200
        for token in (
            'id="task-progress-card"',
            "Triaging",
            "Planning",
            "Implementing",
            "Testing",
            "Reviewing",
            "Done",
            'id="mark-done-btn"',
            'id="mark-done-note"',
            "Stopped at Testing · Round 1/3",
        ):
            assert token in r_detail.text

        # Missing task -> 404
        assert client.post("/api/tasks/999999/done", json={}).status_code == 404

        # Active task -> 409
        coord.active_task_id = task["id"]
        assert client.post(f"/api/tasks/{task['id']}/done", json={}).status_code == 409
        coord.active_task_id = None

        # Mark as done -> 200, updates KPIs and clears escalation banner
        r_done = client.post(
            f"/api/tasks/{task['id']}/done",
            json={"note": "Already fixed upstream"},
        )
        assert r_done.status_code == 200
        done_body = r_done.json()
        assert done_body["task"]["status"] == "done"
        assert done_body["task"]["stage"] == "done"
        assert done_body["task"]["progress"]["percent"] == 100
        assert done_body["snapshot"]["kpis"]["done_count"] == 1
        assert done_body["snapshot"]["kpis"]["needs_human_count"] == 0
        assert done_body["snapshot"]["kpis"]["approved_count"] == 0

        # Calling done again -> 400
        assert client.post(f"/api/tasks/{task['id']}/done", json={}).status_code == 400

        # Re-rendered detail page hides Mark as Done & escalation card, shows Done · Marked manually
        r_after = client.get(f"/tasks/{task['id']}")
        assert r_after.status_code == 200
        assert 'id="mark-done-btn"' not in r_after.text
        assert 'class="card escalation-card' not in r_after.text
        assert "Done · Marked manually" in r_after.text
        assert "Already fixed upstream" in r_after.text

        # Turns with conversation_id display an 8-char session snippet
        turn_id = db.create_turn(
            task["id"],
            kind="review",
            round_num=1,
            agent_provider="agy",
            conversation_id="2a6c8445-e4d2-4039-bb0e-75371edce019",
        )
        db.finish_turn(
            turn_id,
            status="error",
            conversation_id="2a6c8445-e4d2-4039-bb0e-75371edce019",
            error_message="missing structured output",
        )
        r_session = client.get(f"/tasks/{task['id']}")
        assert r_session.status_code == 200
        assert "session 2a6c8445" in r_session.text
        assert 'title="Session ID: 2a6c8445-e4d2-4039-bb0e-75371edce019"' in r_session.text


def test_dashboard_ergonomics_xss_hardening_and_kpi_efficiency(tmp_path: Path) -> None:
    repo_dir = tmp_path / "alpha"
    repo_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    repo = db.add_repo("alpha", str(repo_dir))
    task = db.create_task(repo["id"], 77, issue_title="<img src=x onerror=alert(1)>", status="done")
    t1 = db.create_turn(task["id"], kind="implement", round_num=1, model="m1")
    db.finish_turn(t1, status="success", total_tokens=600, duration_seconds=10.0)
    t2 = db.create_turn(task["id"], kind="fix", round_num=2, model="m1")
    db.finish_turn(t2, status="success", total_tokens=400, duration_seconds=5.0)

    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(StubAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(StubTaskProvider())
    coord = Coordinator(db, agents=agents, task_providers=providers)
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        html = r_home.text

        # Ergonomics UI controls
        for token in (
            'id="filter-search"',
            'id="filter-sort"',
            'id="clear-task-filters-btn"',
            'id="task-status-pills"',
            'id="tasks-count-label"',
            'id="kpi-efficiency-strip"',
            "/analytics?repo_id=",
            "function safeHttpUrl(",
            "rel=\"noopener noreferrer\"",
        ):
            assert token in html

        # XSS hardening: dynamic fields escaped and no inline r.name in removeRepo
        assert "escHtml(t.issue_title" in html
        assert "escHtml(t.repo_name)" in html
        assert "escHtml(STATE.quota_error" in html
        assert "escHtml(r.name)" in html
        assert "removeRepo(${rid})" in html
        assert "removeRepo(${r.id}, '${r.name}')" not in html
        assert "triggerQueueItem(this)" in html

        # KPI efficiency fields exposed via /api/state
        state = client.get("/api/state").json()
        kpis = state["kpis"]
        assert kpis["avg_task_tokens"] == 1000
        assert kpis["rework_tokens"] == 400
        assert kpis["rework_pct"] == 40.0


def test_web_sandbox_settings_and_repo_validation(tmp_path: Path) -> None:
    repo_dir = tmp_path / "alpha"
    repo_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(StubAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(StubTaskProvider())
    coord = Coordinator(db, agents=agents, task_providers=providers)
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        # /api/state exposes available_sandboxes
        state = client.get("/api/state").json()
        assert {b["name"] for b in state["available_sandboxes"]} == {
            "seatbelt",
            "bwrap",
            "docker",
            "podman",
        }

        # Valid global sandbox settings
        r_ok = client.post(
            "/api/settings",
            json={
                "sandbox_mode": "docker",
                "sandbox_network": "none",
                "sandbox_image": "python:3.12-slim",
                "sandbox_env_allowlist": "FOO, BAR, FOO",
            },
        )
        assert r_ok.status_code == 200
        s = r_ok.json()["settings"]
        assert s["sandbox_mode"] == "docker"
        assert s["sandbox_network"] == "none"
        assert s["sandbox_image"] == "python:3.12-slim"
        assert s["sandbox_env_allowlist"] == "FOO,BAR"

        # Invalid global sandbox settings rejected
        for bad_payload in (
            {"sandbox_mode": "invalid"},
            {"sandbox_network": "bridge"},
            {"sandbox_image": "--privileged"},
            {"sandbox_env_allowlist": "1BAD"},
        ):
            r_bad = client.post("/api/settings", json=bad_payload)
            assert r_bad.status_code == 400

        # Valid repo creation with sandbox overrides
        r_repo = client.post(
            "/api/repos",
            json={
                "path": str(repo_dir),
                "task_provider": "github",
                "agent_provider": "agy",
                "sandbox_mode": "seatbelt",
                "sandbox_network": "agents-only",
                "sandbox_image": "alpine:3.20",
            },
        )
        assert r_repo.status_code == 201
        repo = r_repo.json()["repo"]
        assert repo["sandbox_mode"] == "seatbelt"
        assert repo["sandbox_network"] == "agents-only"
        assert repo["sandbox_image"] == "alpine:3.20"

        # Invalid repo patch rejected
        r_bad_patch = client.patch(
            f"/api/repos/{repo['id']}",
            json={"sandbox_mode": "bogus"},
        )
        assert r_bad_patch.status_code == 400

        # Valid repo patch updating sandbox overrides
        r_patch = client.patch(
            f"/api/repos/{repo['id']}",
            json={
                "sandbox_mode": "off",
                "sandbox_network": "host",
                "sandbox_image": "python:3.13-slim",
            },
        )
        assert r_patch.status_code == 200
        patched = r_patch.json()["repo"]
        assert patched["sandbox_mode"] == "off"
        assert patched["sandbox_network"] == "host"
        assert patched["sandbox_image"] == "python:3.13-slim"

        # Dashboard HTML contains sandbox controls and escaped badge
        html = client.get("/").text
        assert 'name="sandbox_mode"' in html
        assert 'name="sandbox_network"' in html
        assert 'name="sandbox_image"' in html
        assert 'name="sandbox_env_allowlist"' in html
        assert "escHtml(sbTag)" in html


def test_xss_payloads_escaped_and_unsafe_urls_blocked(tmp_path: Path) -> None:
    repo_dir = tmp_path / "alpha"
    repo_dir.mkdir()

    db = Database(tmp_path / "atc.db")
    repo = db.add_repo("<svg onload=alert(1)>", str(repo_dir))
    task = db.create_task(
        repo["id"],
        99,
        issue_title="</script><img src=x onerror=alert(1)>",
        issue_url="javascript:alert(2)",
        status="needs_human",
    )
    db.update_task(
        task["id"],
        pr_number=12,
        pr_url="javascript:alert(1)",
        error_message="something failed",
    )
    valid_task = db.create_task(
        repo["id"],
        100,
        issue_title="Safe task",
        issue_url="https://github.com/org/repo/issues/100",
        status="done",
    )
    db.update_task(
        valid_task["id"],
        pr_number=13,
        pr_url="https://github.com/org/repo/pull/13",
    )

    class XssStubAgent(StubAgent):
        display_name = "<img src=x onerror=alert(4)>"

        async def list_models(self) -> list[dict[str, str]]:
            return [{"id": "m1", "label": "<script>alert(5)</script>"}]

    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(XssStubAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(StubTaskProvider())
    coord = Coordinator(db, agents=agents, task_providers=providers)
    coord.quota_error = "<script>alert(3)</script>"
    coord.agent_models["agy"] = [{"id": "m1", "label": "<script>alert(5)</script>"}]
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        html = client.get("/").text
        # Raw HTML/script injection payloads must never appear unescaped in SSR JSON or markup
        assert "</script><img src=x onerror=alert(1)>" not in html
        assert "<svg onload=alert(1)>" not in html
        assert "<script>alert(3)</script>" not in html
        assert "<img src=x onerror=alert(4)>" not in html
        assert "<script>alert(5)</script>" not in html
        # Dynamic index.html helpers harden links, percentages, and badge classes
        assert 'href="/tasks/${Number(t.id)}"' in html
        assert "Math.max(0, Math.min(100, Number(f.remaining_pct" in html
        assert "safeEngineState" in html

        # task_detail.html blocks javascript: URLs and adds rel="noopener noreferrer" on safe links
        detail_bad = client.get(f"/tasks/{task['id']}").text
        assert 'href="javascript:' not in detail_bad
        assert "&lt;/script&gt;&lt;img src=x onerror=alert(1)&gt;" in detail_bad

        detail_ok = client.get(f"/tasks/{valid_task['id']}").text
        assert (
            'href="https://github.com/org/repo/issues/100" '
            'target="_blank" rel="noopener noreferrer"' in detail_ok
        )
        assert (
            'href="https://github.com/org/repo/pull/13" target="_blank" rel="noopener noreferrer"'
            in detail_ok
        )


def test_worktree_cleanup_endpoints_and_settings_validation(tmp_path: Path) -> None:
    repo_dir = tmp_path / "alpha"
    repo_dir.mkdir()

    db = Database(tmp_path / "cleanup.db")
    repo = db.add_repo("alpha", str(repo_dir))
    task = db.create_task(repo["id"], 7, status="done", phase="done")
    db.update_task(task["id"], worktree_dir="/nonexistent/wt")

    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(StubAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(StubTaskProvider())
    coord = Coordinator(db, agents=agents, task_providers=providers)
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        # Dashboard & task detail render cleanup controls and settings
        home = client.get("/").text
        assert 'id="cleanup-worktrees-btn"' in home
        assert 'name="auto_cleanup_worktrees"' in home
        assert 'name="worktree_stale_days"' in home
        assert "cleanupWorktrees(" in home

        detail = client.get(f"/tasks/{task['id']}").text
        assert 'id="cleanup-worktree-btn"' in detail
        assert "cleanupTaskWorktree(" in detail

        # Settings validation
        r_bad_bool = client.post("/api/settings", json={"auto_cleanup_worktrees": "maybe"})
        assert r_bad_bool.status_code == 400
        r_bad_days = client.post("/api/settings", json={"worktree_stale_days": "-2"})
        assert r_bad_days.status_code == 400
        r_ok = client.post(
            "/api/settings",
            json={"auto_cleanup_worktrees": "FALSE", "worktree_stale_days": "7"},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["settings"]["auto_cleanup_worktrees"] == "false"
        assert r_ok.json()["settings"]["worktree_stale_days"] == "7"

        # POST /api/worktrees/cleanup
        assert client.post("/api/worktrees/cleanup", json={"repo_id": 999}).status_code == 404
        assert client.post("/api/worktrees/cleanup", json={"stale_days": -1}).status_code == 400
        r_clean = client.post("/api/worktrees/cleanup", json={"dry_run": True})
        assert r_clean.status_code == 200
        assert r_clean.json()["cleanup"]["dry_run"] is True

        # POST /api/tasks/{task_id}/cleanup-worktree
        assert client.post("/api/tasks/999/cleanup-worktree", json={}).status_code == 404
        r_task_clean = client.post(
            f"/api/tasks/{task['id']}/cleanup-worktree", json={"dry_run": True}
        )
        assert r_task_clean.status_code == 200
        assert r_task_clean.json()["cleanup"]["status"] == "skipped_unsafe"

        # ValueError -> 400 mapping on task cleanup endpoint
        async def raise_val(_tid, **kwargs):
            raise ValueError("bad request")

        coord.cleanup_task_worktree = raise_val  # type: ignore[method-assign]
        assert client.post(f"/api/tasks/{task['id']}/cleanup-worktree", json={}).status_code == 400


def test_parallel_concurrency_settings_repo_and_cancel_endpoints(tmp_path: Path) -> None:
    repo_dir = tmp_path / "alpha"
    repo_dir.mkdir()
    db = Database(tmp_path / "atc.db")
    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(StubAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(StubTaskProvider())
    coord = Coordinator(db, agents=agents, task_providers=providers)
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        home = client.get("/").text
        assert 'name="max_concurrent_tasks"' in home
        assert 'id="concurrency-badge"' in home
        assert "cancelTask(" in home

        # Settings validation for max_concurrent_tasks
        assert client.post("/api/settings", json={"max_concurrent_tasks": "0"}).status_code == 400
        assert (
            client.post("/api/settings", json={"max_concurrent_tasks": "abc"}).status_code == 400
        )
        r_set = client.post("/api/settings", json={"max_concurrent_tasks": "3"})
        assert r_set.status_code == 200
        assert r_set.json()["settings"]["max_concurrent_tasks"] == "3"
        assert r_set.json()["snapshot"]["concurrency"]["max_concurrent_tasks"] == 3

        # Add & patch repo max_concurrent_tasks
        r_add = client.post(
            "/api/repos",
            json={"path": str(repo_dir), "task_provider": "github", "max_concurrent_tasks": 2},
        )
        assert r_add.status_code == 201
        repo_id = r_add.json()["repo"]["id"]
        assert r_add.json()["repo"]["max_concurrent_tasks"] == 2

        r_patch = client.patch(f"/api/repos/{repo_id}", json={"max_concurrent_tasks": 4})
        assert r_patch.status_code == 200
        assert r_patch.json()["repo"]["max_concurrent_tasks"] == 4

        # Task cancel endpoint: 404 when missing, 200 cancelled=False when inactive
        task = db.create_task(repo_id, 12, status="queued", phase="implement")
        assert client.post("/api/tasks/999999/cancel").status_code == 404
        r_cancel = client.post(f"/api/tasks/{task['id']}/cancel")
        assert r_cancel.status_code == 200
        assert r_cancel.json()["cancelled"] is False
        assert r_cancel.json()["task_id"] == task["id"]

        # /api/runner/cancel with explicit task_id body
        r_rc = client.post("/api/runner/cancel", json={"task_id": task["id"]})
        assert r_rc.status_code == 200
        assert r_rc.json()["cancelled"] is False

        # /api/state exposes active_task_ids, active_tasks, and concurrency summary
        state = client.get("/api/state").json()
        assert state["active_task_ids"] == []
        assert state["active_tasks"] == []
        assert state["concurrency"] == {
            "active_count": 0,
            "max_concurrent_tasks": 3,
            "by_repo": {},
        }

        # Task detail renders cleanly with cancelTask endpoint
        detail = client.get(f"/tasks/{task['id']}").text
        assert "/api/tasks/${TASK_ID}/cancel" in detail


def test_web_artifact_mode_user_input_and_plan_review_routes(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr("atc.human_input.send_desktop_notification", lambda *_a, **_kw: None)
    repo_dir = tmp_path / "beta"
    repo_dir.mkdir()
    db = Database(tmp_path / "atc.db")
    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(StubAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(StubTaskProvider())
    coord = Coordinator(db, agents=agents, task_providers=providers)
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        # Settings validation for default_artifact_mode
        assert (
            client.post("/api/settings", json={"default_artifact_mode": "bad"}).status_code == 400
        )
        r_set = client.post("/api/settings", json={"default_artifact_mode": "plan"})
        assert r_set.status_code == 200
        assert r_set.json()["settings"]["default_artifact_mode"] == "plan"

        # Repo & trigger artifact_mode
        assert (
            client.post("/api/repos", json={"path": str(repo_dir), "artifact_mode": "nope"})
            .status_code
            == 400
        )
        r_repo = client.post("/api/repos", json={"path": str(repo_dir), "artifact_mode": "plan"})
        assert r_repo.status_code == 201
        repo_id = r_repo.json()["repo"]["id"]
        assert r_repo.json()["repo"]["artifact_mode"] == "plan"

        r_patch = client.patch(f"/api/repos/{repo_id}", json={"artifact_mode": "auto"})
        assert r_patch.status_code == 200
        assert r_patch.json()["repo"]["artifact_mode"] == "auto"

        r_trig = client.post(
            f"/api/repos/{repo_id}/trigger", json={"issue_number": 31, "artifact_mode": "plan"}
        )
        assert r_trig.status_code == 201
        task_id = r_trig.json()["task"]["id"]
        assert r_trig.json()["task"]["artifact_mode"] == "plan"

        # /api/tasks/{id}/input error mapping (404, 400, 409) and happy path
        assert client.post("/api/tasks/99999/input", json={"note": "x"}).status_code == 404
        assert client.post(f"/api/tasks/{task_id}/input", json={"note": "x"}).status_code == 400

        db.update_task(
            task_id,
            status="awaiting_input",
            last_summary="Need choice",
            pending_questions=[
                {
                    "id": "mode",
                    "question": "Which mode?",
                    "context": "Impacts API",
                    "options": [{"label": "Fast", "description": "Quick"}],
                    "recommended": "Fast",
                    "allow_multiple": False,
                }
            ],
        )
        detail_input = client.get(f"/tasks/{task_id}").text
        assert 'id="user-input-card"' in detail_input
        assert "Which mode?" in detail_input
        assert "Recommended" in detail_input

        home = client.get("/").text
        assert 'id="human-attention-card"' in home
        assert 'name="default_artifact_mode"' in home

        monkeypatch.setattr(coord, "is_task_active", lambda _tid: True)
        assert client.post(f"/api/tasks/{task_id}/input", json={"note": "x"}).status_code == 409
        monkeypatch.setattr(coord, "is_task_active", lambda _tid: False)

        r_in = client.post(
            f"/api/tasks/{task_id}/input",
            json={"answers": {"mode": {"selected": "Fast", "custom": ""}}, "note": "Go"},
        )
        assert r_in.status_code == 200
        assert r_in.json()["task"]["status"] == "queued"

        # /api/tasks/{id}/plan-review error mapping (404, 400, 409) and happy path
        assert (
            client.post("/api/tasks/99999/plan-review", json={"decision": "approve"}).status_code
            == 404
        )
        assert (
            client.post(f"/api/tasks/{task_id}/plan-review", json={"decision": "approve"})
            .status_code
            == 400
        )

        db.update_task(
            task_id,
            status="awaiting_approval",
            artifact_type="plan",
            plan_markdown="## Execution Plan\n- Step A",
            plan_status="pending_approval",
            last_summary="Plan ready",
        )
        detail_plan = client.get(f"/tasks/{task_id}").text
        assert 'id="plan-review-card"' in detail_plan
        assert "Review &amp; Approve Implementation Plan" in detail_plan

        monkeypatch.setattr(coord, "is_task_active", lambda _tid: True)
        assert (
            client.post(
                f"/api/tasks/{task_id}/plan-review", json={"decision": "approve"}
            ).status_code
            == 409
        )
        monkeypatch.setattr(coord, "is_task_active", lambda _tid: False)

        r_plan = client.post(
            f"/api/tasks/{task_id}/plan-review",
            json={"decision": "approve_done", "feedback": "Approved"},
        )
        assert r_plan.status_code == 200
        assert r_plan.json()["task"]["status"] == "done"
        assert r_plan.json()["task"]["plan_status"] == "approved"

        # Completed plan artifact renders as collapsible details
        detail_after = client.get(f"/tasks/{task_id}").text
        assert "Plan Artifact" in detail_after


async def test_api_state_preserves_events_while_sse_and_dashboard_omit_events(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "atc.db")
    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(StubAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(StubTaskProvider())
    coord = Coordinator(db, agents=agents, task_providers=providers)
    coord._record_log("audit-history-marker", update_activity=False)
    app = create_app(db, coord, start_coordinator=False)

    with TestClient(app) as client:
        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        body = r_state.json()
        assert "events" in body
        assert any(e["message"] == "audit-history-marker" for e in body["events"])

        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "audit-history-marker" not in r_home.text

    class _DisconnectedRequest:
        async def is_disconnected(self) -> bool:
            return True

    sse_route = next(r for r in app.routes if getattr(r, "path", None) == "/events")
    resp = await sse_route.endpoint(_DisconnectedRequest())
    chunks = [chunk async for chunk in resp.body_iterator]
    assert chunks
    raw_first = chunks[0].decode() if isinstance(chunks[0], bytes) else str(chunks[0])
    assert raw_first.startswith("data: ")
    payload = json.loads(raw_first.removeprefix("data: ").strip())
    assert payload["type"] == "state"
    assert "events" not in payload["snapshot"]
    assert payload["snapshot"]["engine_state"] == coord.engine_state
    assert not coord.bus.has_subscribers()




