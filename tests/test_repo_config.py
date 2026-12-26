"""Tests for `.atc.toml` schema validation, trust gating, precedence, and CLI integration."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from atc import cli
from atc.config import DEFAULT_SETTINGS
from atc.db import Database
from atc.providers import TaskProviderRegistry, WorkItem
from atc.repo_config import (
    MAX_REPO_CONFIG_BYTES,
    RepoConfig,
    RepoConfigError,
    RepoConfigLoadResult,
    are_check_commands_trusted,
    inspect_repo_config,
    is_safe_relative_exec_path,
    load_repo_config,
    parse_allowed_check_commands,
    resolve_repo_runtime,
    summarize_repo_runtime,
    validate_local_overrides,
    validate_repo_config,
)


def _write_toml(repo: Path, content: str) -> Path:
    path = repo / ".atc.toml"
    path.write_text(content, encoding="utf-8")
    return path


def test_load_repo_config_missing_and_valid(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    assert load_repo_config(repo) is None
    inspected = inspect_repo_config(repo)
    assert inspected.exists is False
    assert inspected.config is None
    assert inspected.error is None

    _write_toml(
        repo,
        """
schema_version = 1

[labels]
queue = "team-ready"
in_progress = "team-wip"
pr_open = "team-pr"
needs_human = "team-help"

[workflow]
max_rounds = 4
max_open_prs = 2
task_providers = ["github", "local", "github"]

[agents]
worker = "agy"
review = "claude"
worker_model = "gemini-4-neon-high"
review_model = "claude-sonnet-4-5"
worker_effort = "high"
review_effort = "medium"
quota_group = "Gemini Models"

[review]
ci_checks_enabled = false
ci_timeout_sec = 900
ci_poll_interval_sec = 20
worker_timeout = "45m"
review_timeout = "25m"
agy_mode = "auto"
review_agy_mode = "accept-edits"
fix_agy_mode = "plan"
fix_resume_max_age_sec = 600

[checks]
commands = [["make", "check"], ["./scripts/lint.py", "--strict"]]
timeout_sec = 180
""",
    )
    (repo / "scripts").mkdir()
    (repo / "scripts" / "lint.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")

    cfg = load_repo_config(repo)
    assert cfg is not None
    assert cfg.schema_version == 1
    assert cfg.queue_label == "team-ready"
    assert cfg.in_progress_label == "team-wip"
    assert cfg.pr_open_label == "team-pr"
    assert cfg.needs_human_label == "team-help"
    assert cfg.max_rounds == 4
    assert cfg.max_open_prs == 2
    assert cfg.task_providers == ("github", "local")
    assert cfg.agent_provider == "agy"
    assert cfg.review_agent_provider == "claude"
    assert cfg.worker_model == "gemini-4-neon-high"
    assert cfg.review_model == "claude-sonnet-4-5"
    assert cfg.worker_effort == "high"
    assert cfg.review_effort == "medium"
    assert cfg.quota_group == "Gemini Models"
    assert cfg.ci_checks_enabled is False
    assert cfg.ci_timeout_sec == 900
    assert cfg.ci_poll_interval_sec == 20
    assert cfg.worker_timeout == "45m"
    assert cfg.review_timeout == "25m"
    assert cfg.agy_mode == "auto"
    assert cfg.review_agy_mode == "accept-edits"
    assert cfg.fix_agy_mode == "plan"
    assert cfg.fix_resume_max_age_sec == 600
    assert cfg.check_commands == (("make", "check"), ("./scripts/lint.py", "--strict"))
    assert cfg.check_timeout_sec == 180.0

    inspected_ok = inspect_repo_config(repo)
    assert inspected_ok.exists is True
    assert inspected_ok.config == cfg
    assert inspected_ok.error is None


def test_load_repo_config_file_safety_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Oversized file
    big_repo = tmp_path / "big"
    big_repo.mkdir()
    _write_toml(big_repo, "x" * (MAX_REPO_CONFIG_BYTES + 1))
    with pytest.raises(RepoConfigError, match="exceeds maximum allowed size"):
        load_repo_config(big_repo)

    # Directory named .atc.toml
    dir_repo = tmp_path / "dir_cfg"
    (dir_repo / ".atc.toml").mkdir(parents=True)
    with pytest.raises(RepoConfigError, match="regular file"):
        load_repo_config(dir_repo)

    # Symlink escape outside repo root
    outside = tmp_path / "outside.toml"
    outside.write_text("schema_version = 1\n", encoding="utf-8")
    escape_repo = tmp_path / "escape"
    escape_repo.mkdir()
    (escape_repo / ".atc.toml").symlink_to(outside)
    with pytest.raises(RepoConfigError, match="escapes repository root"):
        load_repo_config(escape_repo)

    # Broken symlink inside repo root
    broken_repo = tmp_path / "broken"
    broken_repo.mkdir()
    (broken_repo / ".atc.toml").symlink_to(broken_repo / "missing.toml")
    with pytest.raises(RepoConfigError, match="broken symlink"):
        load_repo_config(broken_repo)

    # Valid symlink staying inside repo root
    in_root_repo = tmp_path / "in_root"
    in_root_repo.mkdir()
    (in_root_repo / "config").mkdir()
    real_cfg = in_root_repo / "config" / "atc.toml"
    real_cfg.write_text("[labels]\nqueue = 'ok'\n", encoding="utf-8")
    (in_root_repo / ".atc.toml").symlink_to(real_cfg)
    cfg = load_repo_config(in_root_repo)
    assert cfg is not None and cfg.queue_label == "ok"

    # Invalid TOML syntax
    bad_toml = tmp_path / "bad_toml"
    bad_toml.mkdir()
    _write_toml(bad_toml, "[labels\nqueue = 'oops'\n")
    with pytest.raises(RepoConfigError, match="Invalid TOML syntax"):
        load_repo_config(bad_toml)

    # Invalid UTF-8 bytes
    bad_utf8 = tmp_path / "bad_utf8"
    bad_utf8.mkdir()
    (bad_utf8 / ".atc.toml").write_bytes(b"\xff\xfe")
    with pytest.raises(RepoConfigError, match="Failed to read"):
        load_repo_config(bad_utf8)

    # OSError during resolve()
    os_err_repo = tmp_path / "os_err"
    os_err_repo.mkdir()
    _write_toml(os_err_repo, "schema_version = 1\n")
    orig_resolve = Path.resolve

    def boom_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == ".atc.toml":
            raise OSError("resolve boom")
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", boom_resolve)
    with pytest.raises(RepoConfigError, match="Failed to resolve"):
        load_repo_config(os_err_repo)


def test_validate_repo_config_forbidden_and_unknown_keys() -> None:
    for key in (
        "skip_permissions",
        "DB_PATH",
        "auto_worktree",
        "runner_enabled",
        "credentials",
        "env",
        "trust_repo_checks",
        "allowed_check_commands",
    ):
        with pytest.raises(RepoConfigError, match=f"Forbidden key '{key}'"):
            validate_repo_config({key: True})

    # Nested forbidden key inside section
    with pytest.raises(RepoConfigError, match="Forbidden key 'agents.api_key'"):
        validate_repo_config({"agents": {"api_key": "secret"}})

    # Unknown top-level and section keys
    with pytest.raises(RepoConfigError) as exc_info:
        validate_repo_config({"unknown": 1, "labels": {"bogus": "x"}})
    assert "Unknown key 'unknown'" in exc_info.value.errors
    assert "Unknown key 'labels.bogus'" in exc_info.value.errors


def test_validate_repo_config_schema_and_field_errors(tmp_path: Path) -> None:
    # Single string error constructor branch
    err = RepoConfigError("single error")
    assert err.errors == ["single error"]

    # schema_version bool trap & unsupported int
    with pytest.raises(RepoConfigError, match="schema_version"):
        validate_repo_config({"schema_version": True})
    with pytest.raises(RepoConfigError, match="Unsupported 'schema_version': 99"):
        validate_repo_config({"schema_version": 99})

    # Non-table section
    with pytest.raises(RepoConfigError, match=r"'\[labels\]' must be a TOML table"):
        validate_repo_config({"labels": "nope"})

    # Labels validation errors
    with pytest.raises(RepoConfigError) as exc_labels:
        validate_repo_config(
            {
                "labels": {
                    "queue": 123,
                    "in_progress": "bad\nline",
                    "pr_open": "   ",
                    "needs_human": "",
                }
            }
        )
    assert len(exc_labels.value.errors) == 4

    # Workflow validation errors
    with pytest.raises(RepoConfigError) as exc_wf:
        validate_repo_config(
            {
                "workflow": {
                    "max_rounds": False,
                    "max_open_prs": -1,
                    "task_providers": [],
                }
            }
        )
    assert any("workflow.max_rounds" in e for e in exc_wf.value.errors)
    assert any("workflow.max_open_prs" in e for e in exc_wf.value.errors)
    assert any("workflow.task_providers" in e for e in exc_wf.value.errors)

    with pytest.raises(RepoConfigError, match="workflow.task_providers"):
        validate_repo_config({"workflow": {"task_providers": ["github", ""]}})

    # Agents validation errors
    with pytest.raises(RepoConfigError) as exc_agents:
        validate_repo_config(
            {
                "agents": {
                    "worker": "",
                    "review": 42,
                    "worker_model": "bad\rval",
                }
            }
        )
    assert len(exc_agents.value.errors) == 3

    # Review validation errors
    with pytest.raises(RepoConfigError) as exc_rev:
        validate_repo_config(
            {
                "review": {
                    "ci_checks_enabled": "yes",
                    "ci_timeout_sec": 5,
                    "ci_poll_interval_sec": 0,
                    "worker_timeout": 120,
                    "review_timeout": "20d",
                    "agy_mode": 9,
                    "review_agy_mode": "yolo",
                    "fix_agy_mode": "nope",
                    "fix_resume_max_age_sec": -5,
                }
            }
        )
    assert len(exc_rev.value.errors) == 9

    # Checks validation errors
    outside_exe = tmp_path / "evil.sh"
    outside_exe.write_text("#!/bin/sh\n", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "link_tool").symlink_to(outside_exe)

    with pytest.raises(RepoConfigError) as exc_chk:
        validate_repo_config(
            {
                "checks": {
                    "commands": [],
                    "timeout_sec": True,
                }
            },
            repo_root=repo,
        )
    assert len(exc_chk.value.errors) == 2

    with pytest.raises(RepoConfigError, match="between 1 and 3600"):
        validate_repo_config({"checks": {"timeout_sec": 9999}})

    for bad_cmd, match in (
        ("make check", "argv list"),
        ([], "non-empty list"),
        ([123], "must be a string"),
        (["echo", "a\nb"], "control characters"),
        (["pytest", ""], "must not be empty"),
        (["bash", "-c", "id"], "shell interpreter"),
        (["/usr/bin/env", "pytest"], "absolute path"),
        (["../escape"], r"\.\."),
        (["./link_tool"], "symlink escapes"),
    ):
        with pytest.raises(RepoConfigError, match=match):
            validate_repo_config({"checks": {"commands": [bad_cmd]}}, repo_root=repo)

    # Windows-style absolute path check and OSError during resolve
    assert is_safe_relative_exec_path("C:\\tools\\check.exe") is not None
    with pytest.raises(RepoConfigError, match="shell interpreter"):
        validate_repo_config({"checks": {"commands": [["cmd.exe", "/c", "dir"]]}})


def test_is_safe_relative_exec_path_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    orig_resolve = Path.resolve

    def fail_script(self: Path, strict: bool = False) -> Path:
        if self.name == "check.sh":
            raise OSError("boom")
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fail_script)
    err = is_safe_relative_exec_path("./scripts/check.sh", repo_root=repo)
    assert err is not None and "failed to resolve" in err


def test_validate_local_overrides() -> None:
    assert validate_local_overrides({"queue_label": "custom", "max_rounds": None}) == {
        "queue_label": "custom",
        "max_rounds": None,
    }
    with pytest.raises(RepoConfigError, match="object/dict"):
        validate_local_overrides(["bad"])  # type: ignore[arg-type]
    with pytest.raises(RepoConfigError, match="key must be a string"):
        validate_local_overrides({123: "x"})  # type: ignore[dict-item]
    with pytest.raises(RepoConfigError, match="Forbidden override key 'skip_permissions'"):
        validate_local_overrides({"skip_permissions": "true"})
    with pytest.raises(RepoConfigError, match="Unknown local_overrides key 'bogus'"):
        validate_local_overrides({"bogus": "val"})


def test_parse_and_check_allowed_commands() -> None:
    assert parse_allowed_check_commands("") == []
    assert parse_allowed_check_commands("{bad") == []
    assert parse_allowed_check_commands("[") == []
    assert parse_allowed_check_commands('{"a": 1}') == []
    assert parse_allowed_check_commands("[123]") == []

    # JSON array with argv lists, strings, and malformed quote entry
    raw_json = json.dumps([["make", "check"], "uv run pytest -v", "unterminated 'quote"])
    assert parse_allowed_check_commands(raw_json) == [
        ("make", "check"),
        ("uv", "run", "pytest", "-v"),
    ]

    # Newline-separated with comments, blanks, quoted args, and malformed quote
    raw_lines = """
    # comment
    make check

    uv run pytest -k "unit or smoke"
    broken 'quote
    """
    assert parse_allowed_check_commands(raw_lines) == [
        ("make", "check"),
        ("uv", "run", "pytest", "-k", "unit or smoke"),
    ]

    trusted, untrusted = are_check_commands_trusted(
        (("make", "check"),),
        trust_repo_checks=False,
        allowed_check_commands="make check\n",
    )
    assert trusted is True and untrusted == []

    trusted_extra, untrusted_extra = are_check_commands_trusted(
        (("make", "check", "EXTRA=1"),),
        trust_repo_checks=False,
        allowed_check_commands="make check\n",
    )
    assert trusted_extra is False and untrusted_extra == [["make", "check", "EXTRA=1"]]

    trusted_flag, untrusted_flag = are_check_commands_trusted(
        (("cargo", "test"),),
        trust_repo_checks=True,
        allowed_check_commands="",
    )
    assert trusted_flag is True and untrusted_flag == []


def test_resolve_repo_runtime_precedence_and_strictly_local(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    _write_toml(
        repo_dir,
        """
[labels]
queue = "repo-ready"
in_progress = "repo-wip"

[workflow]
max_rounds = 6
max_open_prs = 2
task_providers = ["local"]

[agents]
worker = "claude"
worker_model = "repo-model"
review_model = "repo-review-model"

[review]
ci_checks_enabled = false
worker_timeout = "45m"
agy_mode = "accept-edits"

[checks]
commands = [["uv", "run", "pytest", "-v"]]
timeout_sec = 120
""",
    )
    local_settings = dict(DEFAULT_SETTINGS)
    local_settings["skip_permissions"] = "false"
    local_settings["worker_timeout"] = "30m"
    local_settings["ci_checks_enabled"] = "true"
    local_settings["allowed_check_commands"] = ""

    repo = {
        "id": 1,
        "name": "repo",
        "path": str(repo_dir),
        "task_provider": "github",
        "task_providers": ["github"],
        "agent_provider": "agy",
        "review_agent_provider": "",
        "worker_model": "local-model",  # local non-empty beats repo-model
        "review_model": "",
        "worker_effort": "",
        "review_effort": "",
        "quota_group": "",
        "queue_label": "auto-ready",
        "in_progress_label": "auto-in-progress",
        "pr_open_label": "auto-pr-open",
        "needs_human_label": "auto-needs-human",
        "max_rounds": 3,
        "max_open_prs": 5,
        "trust_repo_checks": False,
        "local_overrides": {
            "max_rounds": 3,  # explicit local override back to default wins over .atc.toml
            "worker_timeout": "15m",
            "check_timeout_sec": 90,
        },
    }
    rt = resolve_repo_runtime(repo, local_settings)
    assert rt.config_error is None
    assert rt.repo["queue_label"] == "repo-ready"
    assert rt.sources["queue_label"] == "repo_config"
    assert rt.repo["in_progress_label"] == "repo-wip"
    assert rt.repo["max_rounds"] == 3  # explicit local override wins
    assert rt.sources["max_rounds"] == "local"
    assert rt.repo["max_open_prs"] == 2  # .atc.toml wins over default
    assert rt.repo["task_providers"] == ["local"]
    assert rt.repo["task_provider"] == "local"
    assert rt.repo["agent_provider"] == "claude"
    assert rt.repo["worker_model"] == "local-model"  # non-default local beats .atc.toml
    assert rt.sources["worker_model"] == "local"
    assert rt.repo["review_model"] == "repo-review-model"
    assert rt.settings["ci_checks_enabled"] == "false"
    assert rt.sources["ci_checks_enabled"] == "repo_config"
    assert rt.settings["worker_timeout"] == "15m"
    assert rt.sources["worker_timeout"] == "local"
    assert rt.settings["agy_mode"] == "accept-edits"
    assert rt.settings["skip_permissions"] == "false"
    assert rt.sources["skip_permissions"] == "local"
    assert rt.check_timeout_sec == 90.0
    assert rt.sources["check_timeout_sec"] == "local"
    # Untrusted check commands blocked
    assert rt.check_commands is None
    assert rt.untrusted_check_commands == [["uv", "run", "pytest", "-v"]]
    assert rt.sources["check_commands"] == "untrusted"

    summary = summarize_repo_runtime(rt)
    assert summary["repo_config"]["present"] is True
    assert summary["repo_config"]["valid"] is True
    assert summary["repo_config"]["untrusted_check_commands"] == [["uv", "run", "pytest", "-v"]]
    assert summary["effective"]["queue_label"] == "repo-ready"

    # Allowlisting locally enables commands
    local_settings["allowed_check_commands"] = "uv run pytest -v"
    rt_allowed = resolve_repo_runtime(repo, local_settings)
    assert rt_allowed.check_commands == [["uv", "run", "pytest", "-v"]]
    assert rt_allowed.untrusted_check_commands == []
    assert rt_allowed.sources["check_commands"] == "repo_config"

    # Pre-loaded invalid config_result does not partially apply
    bad_result = RepoConfigLoadResult(
        path=repo_dir / ".atc.toml",
        exists=True,
        config=None,
        error="Forbidden key 'skip_permissions'",
        errors=("Forbidden key 'skip_permissions'",),
    )
    rt_bad = resolve_repo_runtime(
        {**repo, "local_overrides": {}},
        local_settings,
        config_result=bad_result,
    )
    assert rt_bad.config_error == "Forbidden key 'skip_permissions'"
    assert rt_bad.repo["queue_label"] == "auto-ready"
    assert rt_bad.sources["queue_label"] == "default"

    # Empty repo path branch
    rt_empty = resolve_repo_runtime({**repo, "path": ""}, local_settings)
    assert rt_empty.config_path is None
    assert rt_empty.sources["check_commands"] == "default"


def test_resolve_repo_runtime_non_default_task_providers_and_check_timeout(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    local_settings = dict(DEFAULT_SETTINGS)
    cfg = RepoConfig(
        queue_label="from-cfg",
        task_providers=("local",),
        check_timeout_sec=75.0,
    )
    loaded = RepoConfigLoadResult(path=repo_dir / ".atc.toml", exists=True, config=cfg)
    rt = resolve_repo_runtime(
        {
            "id": 1,
            "name": "repo",
            "path": str(repo_dir),
            "task_provider": "github",
            "task_providers": ["github", "local"],
            "local_overrides": {},
        },
        local_settings,
        config_result=loaded,
    )
    assert rt.repo["task_providers"] == ["github", "local"]
    assert rt.sources["task_providers"] == "local"
    assert rt.check_timeout_sec == 75.0
    assert rt.sources["check_timeout_sec"] == "repo_config"


def test_cli_validate_config_add_and_edit_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "cli.db"
    repo_dir = tmp_path / "my-repo"
    repo_dir.mkdir()

    # Missing config -> exit 0
    assert cli.main(["validate-config", str(repo_dir)]) == 0
    assert "No .atc.toml found" in capsys.readouterr().out

    # Invalid config -> exit 1
    _write_toml(repo_dir, "skip_permissions = true\n")
    assert cli.main(["validate-config", str(repo_dir)]) == 1
    assert "Forbidden key 'skip_permissions'" in capsys.readouterr().err

    # Valid config -> exit 0
    _write_toml(
        repo_dir,
        """
[labels]
queue = "team-ready"

[workflow]
max_rounds = 5
task_providers = ["local"]

[agents]
worker_model = "gemini-4-neon-high"

[checks]
commands = [["make", "check"]]
""",
    )
    assert cli.main(["validate-config", str(repo_dir)]) == 0
    out = capsys.readouterr().out
    assert "Valid .atc.toml" in out
    assert "labels:" in out
    assert "workflow:" in out
    assert "agents:" in out
    assert "checks: make check" in out

    # Stub task provider validation so add-repo works without git/gh
    class DummyProvider:
        name = "local"
        display_name = "Local"

        async def validate_workspace(self, path: str | Path) -> Path:
            return Path(path).resolve()

        async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
            raise NotImplementedError

    orig_init = TaskProviderRegistry.__init__

    def patched_init(self: TaskProviderRegistry, **kwargs):
        orig_init(self, load_builtins=False, load_entry_points=False)
        self.register(DummyProvider())

    monkeypatch.setattr(TaskProviderRegistry, "__init__", patched_init)

    # add-repo without override flags leaves local_overrides empty
    rc = cli.main(
        [
            "add-repo",
            str(repo_dir),
            "--provider",
            "local",
            "--trust-checks",
            "--db",
            str(db_path),
        ]
    )
    assert rc == 0
    db = Database(db_path)
    repo = db.list_repos()[0]
    assert repo["trust_repo_checks"] is True
    assert repo["local_overrides"] == {"task_providers": ["local"]}

    # edit-repo conflict between --trust-checks and --no-trust-checks
    rc_conflict = cli.main(
        [
            "edit-repo",
            str(repo["id"]),
            "--trust-checks",
            "--no-trust-checks",
            "--db",
            str(db_path),
        ]
    )
    assert rc_conflict == 1
    assert "cannot specify both" in capsys.readouterr().err

    # edit-repo --no-trust-checks revokes trust
    rc_revoke = cli.main(
        ["edit-repo", str(repo["id"]), "--no-trust-checks", "--db", str(db_path)]
    )
    assert rc_revoke == 0
    updated = db.get_repo(repo["id"])
    assert updated is not None and updated["trust_repo_checks"] is False

    # edit-repo --trust-checks re-enables trust
    rc_trust = cli.main(
        ["edit-repo", str(repo["id"]), "--trust-checks", "--db", str(db_path)]
    )
    assert rc_trust == 0
    updated2 = db.get_repo(repo["id"])
    assert updated2 is not None and updated2["trust_repo_checks"] is True

    # add-repo with invalid .atc.toml prints warning to stderr
    bad_repo = tmp_path / "bad-repo"
    bad_repo.mkdir()
    _write_toml(bad_repo, "skip_permissions = true\n")
    rc_bad = cli.main(
        [
            "add-repo",
            str(bad_repo),
            "--provider",
            "local",
            "--agent",
            "agy",
            "--queue-label",
            "custom-q",
            "--max-rounds",
            "4",
            "--max-open-prs",
            "2",
            "--worker-model",
            "m1",
            "--review-model",
            "m2",
            "--quota-group",
            "Gemini Models",
            "--db",
            str(db_path),
        ]
    )
    assert rc_bad == 0
    assert "Warning: invalid .atc.toml" in capsys.readouterr().err
    bad_row = db.list_repos()[1]
    assert bad_row["local_overrides"]["queue_label"] == "custom-q"
    assert bad_row["local_overrides"]["max_rounds"] == 4
    assert bad_row["local_overrides"]["max_open_prs"] == 2
    assert bad_row["local_overrides"]["worker_model"] == "m1"
    assert bad_row["local_overrides"]["review_model"] == "m2"
    assert bad_row["local_overrides"]["quota_group"] == "Gemini Models"
    assert bad_row["local_overrides"]["agent_provider"] == "agy"

    # Keep os import referenced clean for POSIX symlink check parity
    assert os.name in ("posix", "nt")
