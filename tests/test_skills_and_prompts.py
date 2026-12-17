"""Tests for bundled generalized skills, prompt defaults, and CLI skill/provider commands."""

from __future__ import annotations

from pathlib import Path

import pytest

from atc.cli import _resolve_skills_target, main
from atc.config import DEFAULT_SETTINGS, SKILLS_DIR
from atc.prompts import build_review_prompt, build_worker_prompt, load_builtin_skill

FORBIDDEN_PERSONAL_STRINGS = (
    "tff#",
    "setup-worktree.sh",
    "MAX_FORK_WORKERS",
    "--cov=packages",
    "parse_sql_with_cache",
    "get_cached_ast",
    "scripts/audit.py",
)


@pytest.mark.parametrize("skill_name", ["process-task", "review"])
def test_builtin_skills_are_generalized_and_strip_frontmatter(skill_name: str) -> None:
    raw = (SKILLS_DIR / skill_name / "SKILL.md").read_text(encoding="utf-8")
    assert raw.startswith("---\n")

    body = load_builtin_skill(skill_name)
    assert body
    assert not body.startswith("---")
    for forbidden in FORBIDDEN_PERSONAL_STRINGS:
        assert forbidden not in raw
        assert forbidden not in body


def test_default_settings_use_builtin_prompts() -> None:
    assert DEFAULT_SETTINGS["worker_command"] == ""
    assert DEFAULT_SETTINGS["review_command"] == ""


def test_prompt_builders_embed_builtin_or_delegate_to_custom_command() -> None:
    worker_default = build_worker_prompt(42)
    assert "Implement task/issue #42 following the workflow below." in worker_default
    assert "Unattended runner overrides (mandatory):" in worker_default
    assert "Step 1: Parse Input & Resolve Target" in worker_default

    worker_custom = build_worker_prompt(42, command="/my-task")
    assert worker_custom.startswith("/my-task 42\n\n")
    assert "Step 1: Parse Input & Resolve Target" not in worker_custom

    review_default = build_review_prompt(99, "auto-ready")
    assert "Conduct a rigorous, objective code review of PR #99 following the workflow below." in (
        review_default
    )
    assert "do NOT attach the 'auto-ready' label" in review_default
    assert "Four-Pillar Inspection" in review_default

    review_custom = build_review_prompt(99, "auto-ready", command="/my-review")
    assert review_custom.startswith("/my-review 99\n\n")
    assert "Four-Pillar Inspection" not in review_custom


def test_cli_list_providers_marks_claude_and_codex_experimental(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main(["list-providers"])
    assert rc == 0
    out = capsys.readouterr().out
    lines = {
        line.strip().split()[1]: line
        for line in out.splitlines()
        if line.strip().startswith("-")
    }
    assert "agy" in lines and "experimental" not in lines["agy"]
    assert "claude" in lines and "experimental" in lines["claude"]
    assert "codex" in lines and "experimental" in lines["codex"]


def test_cli_install_skills_respects_existing_and_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "skills"

    rc1 = main(["install-skills", "--target", str(target)])
    assert rc1 == 0
    out1 = capsys.readouterr().out
    assert "Installed process-task" in out1
    assert "Installed review" in out1

    proc_skill = target / "process-task" / "SKILL.md"
    rev_skill = target / "review" / "SKILL.md"
    assert proc_skill.is_file()
    assert rev_skill.is_file()

    proc_skill.write_text("custom local edit", encoding="utf-8")

    rc2 = main(["install-skills", "--target", str(target)])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "Skipped process-task" in out2
    assert "Skipped review" in out2
    assert proc_skill.read_text(encoding="utf-8") == "custom local edit"

    rc3 = main(["install-skills", "--target", str(target), "--force"])
    assert rc3 == 0
    out3 = capsys.readouterr().out
    assert "Installed process-task" in out3
    assert "Installed review" in out3
    assert "Process Task" in proc_skill.read_text(encoding="utf-8")


def test_resolve_skills_target_presets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert _resolve_skills_target("project", None) == (tmp_path / ".agents" / "skills").resolve()
    custom_dir = tmp_path / "custom"
    assert _resolve_skills_target("agy", str(custom_dir)) == custom_dir.resolve()
