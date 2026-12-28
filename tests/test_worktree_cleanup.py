"""Tests for `atc.worktree_cleanup`, coordinator/scheduler auto-cleanup, and CLI command."""

from __future__ import annotations

import os
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from atc.agents import AgentRegistry, QuotaReport
from atc.cli import main as cli_main
from atc.coordinator import Coordinator
from atc.db import Database
from atc.providers import TaskProviderError, TaskProviderRegistry, WorkItem
from atc.workflow import provision_worktree
from atc.worktree_cleanup import (
    CleanupSummary,
    WorktreeCleaner,
    _get_worktree_last_activity_ts,
    _is_older_than_days,
    _is_worktree_older_than_days,
    _parse_stale_days,
)


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _init_repo(tmp_path: Path, name: str = "alpha") -> tuple[Path, Path]:
    remote = tmp_path / f"{name}-remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    repo = tmp_path / name
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "chore: init")
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-u", "origin", "main")
    _git(remote, "symbolic-ref", "HEAD", "refs/heads/main")
    _git(repo, "fetch", "origin")
    _git(repo, "remote", "set-head", "origin", "main")
    return repo, tmp_path / "agent-worktrees"


class _StubAgent:
    name = "agy"
    display_name = "Stub Agy"

    def is_available(self) -> bool:
        return True

    async def list_models(self) -> list[dict[str, str]]:
        return []

    async def fetch_quota(self, quota_group: str) -> QuotaReport | None:
        return None

    async def run_turn(self, request, on_event=None):
        raise NotImplementedError


class _StubProvider:
    name = "github"
    display_name = "Stub GitHub"

    def __init__(self, pr_states: dict[str, str] | None = None, fail_ids: set[str] | None = None):
        self.pr_states = pr_states or {}
        self.fail_ids = fail_ids or set()
        self.transitions: list[tuple[str, str | None, str | None]] = []

    async def validate_workspace(self, path: str | Path) -> Path:
        return Path(path).resolve()

    async def count_open_reviews(self, workspace: Path) -> int:
        return 0

    async def list_queued_items(self, workspace: Path, queue_filter: str, limit: int = 20):
        return []

    async def get_item(self, workspace: Path, item_id: str) -> WorkItem:
        return WorkItem(id=str(item_id), title=f"Issue {item_id}", url="")

    async def transition_item(self, workspace, item_id, remove_tag, add_tag) -> None:
        self.transitions.append((str(item_id), remove_tag, add_tag))

    async def mark_review_ready(self, workspace: Path, review_id: str) -> None:
        return None

    async def post_comment(self, workspace, target_kind, target_id, body) -> None:
        return None

    async def init_tags(self, workspace: Path, tags: dict[str, tuple[str, str]]) -> None:
        return None

    async def get_review_state(self, workspace: Path, review_id: str) -> str:
        if str(review_id) in self.fail_ids:
            raise TaskProviderError("gh api failed")
        return self.pr_states.get(str(review_id), "unknown")


def _make_setup(
    tmp_path: Path, provider: _StubProvider | None = None
) -> tuple[Database, Coordinator, _StubProvider]:
    db = Database(tmp_path / "atc.db")
    prov = provider or _StubProvider()
    agents = AgentRegistry(load_builtins=False, load_entry_points=False)
    agents.register(_StubAgent())
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    providers.register(prov)
    coord = Coordinator(db, agents=agents, task_providers=providers)
    return db, coord, prov


def _set_task_updated_at(db: Database, task_id: int, iso_ts: str) -> None:
    with db.connect() as conn:
        conn.execute("UPDATE tasks SET updated_at = ? WHERE id = ?", (iso_ts, task_id))


def _resolve_git_dir(wt_path: Path) -> Path:
    raw = Path(_git(wt_path, "rev-parse", "--git-dir"))
    return raw if raw.is_absolute() else (wt_path / raw)


def _age_worktree(wt_path: Path, old_dt: datetime) -> None:
    iso = old_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    env = dict(os.environ)
    env["GIT_AUTHOR_DATE"] = iso
    env["GIT_COMMITTER_DATE"] = iso
    subprocess.run(
        ["git", "commit", "--allow-empty", "--amend", "--no-edit"],
        cwd=str(wt_path),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    old_epoch = old_dt.timestamp()
    git_dir = _resolve_git_dir(wt_path)
    os.utime(wt_path, (old_epoch, old_epoch))
    for rel in ("HEAD", "index", "logs/HEAD"):
        meta = git_dir / rel
        if meta.exists():
            os.utime(meta, (old_epoch, old_epoch))


def test_helper_parsers_and_age_checks() -> None:
    assert _parse_stale_days(None, 14) == 14
    assert _parse_stale_days("", 14) == 14
    assert _parse_stale_days("abc", 14) == 14
    assert _parse_stale_days("-3", 14) == 0
    assert _parse_stale_days("7", 14) == 7

    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    old_ts = (now - timedelta(days=20)).strftime("%Y-%m-%dT%H:%M:%SZ")
    fresh_ts = (now - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert _is_older_than_days(old_ts, 0, now=now) is False
    assert _is_older_than_days(None, 14, now=now) is False
    assert _is_older_than_days("bad-ts", 14, now=now) is False
    assert _is_older_than_days(old_ts, 14, now=now) is True
    assert _is_older_than_days(fresh_ts, 14, now=now) is False


async def test_worktree_activity_and_staleness_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import atc.worktree_cleanup as wc_mod

    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    old_dt = now - timedelta(days=20)
    missing = tmp_path / "missing"
    assert await _is_worktree_older_than_days(missing, 0) is False
    assert await _is_worktree_older_than_days(missing, 14) is False

    regular_file = tmp_path / "file.txt"
    regular_file.write_text("hi", encoding="utf-8")
    assert await _is_worktree_older_than_days(regular_file, 14) is False

    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    assert await _is_worktree_older_than_days(plain_dir, 14) is False

    empty_repo = tmp_path / "empty-repo"
    empty_repo.mkdir()
    _git(empty_repo, "init", "-b", "main")
    assert await _is_worktree_older_than_days(empty_repo, 14) is False

    # Relative git-dir (main repo) with missing logs/HEAD hits `except OSError: continue`
    repo_path, wt_root = _init_repo(tmp_path)
    _age_worktree(repo_path, old_dt)
    logs_head = repo_path / ".git" / "logs" / "HEAD"
    if logs_head.exists():
        logs_head.unlink()
    assert await _get_worktree_last_activity_ts(repo_path) is not None
    assert await _is_worktree_older_than_days(repo_path, 14, now_ts=now.timestamp()) is True
    assert await _is_worktree_older_than_days(repo_path, 30, now_ts=now.timestamp()) is False

    # Linked worktree (absolute git-dir): aging marks stale, fresh index mtime keeps fresh
    setup = await provision_worktree(repo_path, "feat/act-check", base_dir=wt_root, sync_deps=False)
    _age_worktree(setup.worktree_dir, old_dt)
    assert (
        await _is_worktree_older_than_days(setup.worktree_dir, 14, now_ts=now.timestamp()) is True
    )
    git_dir = _resolve_git_dir(setup.worktree_dir)
    os.utime(git_dir / "index", (now.timestamp(), now.timestamp()))
    assert (
        await _is_worktree_older_than_days(setup.worktree_dir, 14, now_ts=now.timestamp()) is False
    )

    # Non-existent git-dir reported by git rev-parse fails closed
    async def fake_missing_gitdir(args, **kwargs):
        return 0, str(tmp_path / "no-such-gitdir")

    monkeypatch.setattr(wc_mod, "_run_cmd", fake_missing_gitdir)
    assert (
        await _is_worktree_older_than_days(setup.worktree_dir, 14, now_ts=now.timestamp()) is False
    )

    # Non-numeric commit timestamp from git log fails closed
    async def fake_bad_log_ts(args, **kwargs):
        if "rev-parse" in args:
            return 0, str(git_dir)
        return 0, "not-a-timestamp"

    monkeypatch.setattr(wc_mod, "_run_cmd", fake_bad_log_ts)
    assert (
        await _is_worktree_older_than_days(setup.worktree_dir, 14, now_ts=now.timestamp()) is False
    )


def test_list_tasks_with_worktrees_repo_filter_and_empty_active_path(tmp_path: Path) -> None:
    repo_a, _ = _init_repo(tmp_path, name="alpha")
    repo_b, _ = _init_repo(tmp_path, name="beta")
    db, coord, _ = _make_setup(tmp_path)
    ra = db.add_repo("alpha", str(repo_a))
    rb = db.add_repo("beta", str(repo_b))
    ta = db.create_task(ra["id"], 1, status="done", phase="done")
    db.update_task(ta["id"], worktree_dir="/tmp/wt-a")
    tb = db.create_task(rb["id"], 2, status="done", phase="done")
    db.update_task(tb["id"], worktree_dir="/tmp/wt-b")

    assert len(db.list_tasks_with_worktrees()) == 2
    only_a = db.list_tasks_with_worktrees(repo_id=ra["id"])
    assert [t["id"] for t in only_a] == [ta["id"]]
    assert coord._worktree_cleaner._collect_active_paths([{"worktree_dir": "   "}]) == set()


async def test_cleanup_task_worktree_lifecycle_and_guards(tmp_path: Path) -> None:
    repo_path, wt_root = _init_repo(tmp_path)
    db, coord, _ = _make_setup(tmp_path)
    repo = db.add_repo("alpha", str(repo_path))

    # Missing task -> LookupError
    with pytest.raises(LookupError):
        await coord.cleanup_task_worktree(999999)

    # Active task -> skipped_active
    s_act = await provision_worktree(repo_path, "feat/1-act", base_dir=wt_root, sync_deps=False)
    t_act = db.create_task(repo["id"], 1, status="implementing", phase="implement")
    db.update_task(t_act["id"], worktree_dir=str(s_act.worktree_dir), branch="feat/1-act")
    res_act = await coord.cleanup_task_worktree(t_act["id"], base_dir=wt_root)
    assert res_act.status == "skipped_active"
    assert s_act.worktree_dir.exists()

    # Task without worktree_dir -> already_missing
    t_none = db.create_task(repo["id"], 2, status="done", phase="done")
    res_none = await coord.cleanup_task_worktree(t_none["id"], base_dir=wt_root)
    assert res_none.status == "already_missing"

    # Task referencing deleted repo (via direct WorktreeCleaner check)
    t_done = db.create_task(repo["id"], 3, status="done", phase="done")
    s_done = await provision_worktree(repo_path, "feat/3-done", base_dir=wt_root, sync_deps=False)
    db.update_task(t_done["id"], worktree_dir=str(s_done.worktree_dir), branch="feat/3-done")

    # Dry-run does not delete or clear worktree_dir
    res_dry = await coord.cleanup_task_worktree(t_done["id"], base_dir=wt_root, dry_run=True)
    assert res_dry.status == "would_remove"
    assert s_done.worktree_dir.exists()
    assert db.get_task(t_done["id"])["worktree_dir"] == str(s_done.worktree_dir)

    # Real cleanup removes directory, clears DB, adds system message
    res_rm = await coord.cleanup_task_worktree(t_done["id"], base_dir=wt_root)
    assert res_rm.status == "removed"
    assert not s_done.worktree_dir.exists()
    assert db.get_task(t_done["id"])["worktree_dir"] == ""
    msgs = db.list_task_messages(t_done["id"])
    assert any(m["mode"] == "cleanup" for m in msgs)

    # Orphaned repo path inside cleanup_task_worktree (mock db.get_repo -> None)
    t_orphan = db.create_task(repo["id"], 4, status="done", phase="done")
    db.update_task(t_orphan["id"], worktree_dir=str(s_done.worktree_dir))
    cleaner = WorktreeCleaner(db, task_providers=coord.task_providers)
    orig_get_repo = db.get_repo
    db.get_repo = lambda _rid: None  # type: ignore[method-assign]
    try:
        res_orphan = await cleaner.cleanup_task_worktree(t_orphan["id"], base_dir=wt_root)
        assert res_orphan.status == "skipped_unsafe"
    finally:
        db.get_repo = orig_get_repo  # type: ignore[method-assign]

    # Non-existent dir on task with recorded path clears DB on non-dry-run
    res_miss = await cleaner.cleanup_task_worktree(t_orphan["id"], base_dir=wt_root)
    assert res_miss.status == "already_missing"
    assert db.get_task(t_orphan["id"])["worktree_dir"] == ""


async def test_cleanup_worktrees_done_merged_closed_stale_and_orphans(tmp_path: Path) -> None:
    repo_path, wt_root = _init_repo(tmp_path)
    non_git_path = tmp_path / "nongit"
    non_git_path.mkdir()

    provider = _StubProvider(
        pr_states={
            "10": "merged",
            "11": "closed",
            "12": "open",
            "14": "unknown",
        },
        fail_ids={"13"},
    )
    db, coord, _ = _make_setup(tmp_path, provider=provider)
    repo = db.add_repo("alpha", str(repo_path))
    db.add_repo("nongit", str(non_git_path))

    # Validation & missing repo errors
    with pytest.raises(ValueError, match="stale_days"):
        await coord.cleanup_worktrees(stale_days=-1)
    with pytest.raises(LookupError):
        await coord.cleanup_worktrees(repo_id=999999)

    old_ts = (datetime.now(UTC) - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1) Merged PR (approved status MUST be preserved!)
    s_merged = await provision_worktree(repo_path, "feat/10-m", base_dir=wt_root, sync_deps=False)
    t_merged = db.create_task(repo["id"], 10, status="approved", phase="done")
    db.update_task(
        t_merged["id"], pr_number=10, worktree_dir=str(s_merged.worktree_dir), branch="feat/10-m"
    )

    # 2) Closed PR with dirty worktree -> safely skipped
    s_closed = await provision_worktree(repo_path, "feat/11-c", base_dir=wt_root, sync_deps=False)
    (s_closed.worktree_dir / "dirty.txt").write_text("keep\n", encoding="utf-8")
    t_closed = db.create_task(repo["id"], 11, status="needs_human", phase="review")
    db.update_task(
        t_closed["id"], pr_number=11, worktree_dir=str(s_closed.worktree_dir), branch="feat/11-c"
    )

    # 3) Open PR -> untouched
    s_open = await provision_worktree(repo_path, "feat/12-o", base_dir=wt_root, sync_deps=False)
    t_open = db.create_task(repo["id"], 12, status="approved", phase="done")
    db.update_task(
        t_open["id"], pr_number=12, worktree_dir=str(s_open.worktree_dir), branch="feat/12-o"
    )

    # 4) Provider state check failure -> safely skipped (fail-closed)
    s_fail = await provision_worktree(repo_path, "feat/13-f", base_dir=wt_root, sync_deps=False)
    t_fail = db.create_task(repo["id"], 13, status="approved", phase="done")
    db.update_task(
        t_fail["id"], pr_number=13, worktree_dir=str(s_fail.worktree_dir), branch="feat/13-f"
    )

    # 5) Unknown provider name -> safely skipped
    s_unk_prov = await provision_worktree(repo_path, "feat/15-p", base_dir=wt_root, sync_deps=False)
    t_unk_prov = db.create_task(
        repo["id"], 15, source_provider="missing-prov", status="approved", phase="done"
    )
    db.update_task(
        t_unk_prov["id"],
        pr_number=15,
        worktree_dir=str(s_unk_prov.worktree_dir),
        branch="feat/15-p",
    )

    # 6) Stale cancelled task without PR -> removed
    s_stale = await provision_worktree(repo_path, "feat/16-s", base_dir=wt_root, sync_deps=False)
    t_stale = db.create_task(repo["id"], 16, status="cancelled", phase="implement")
    db.update_task(
        t_stale["id"], worktree_dir=str(s_stale.worktree_dir), branch="feat/16-s"
    )
    _set_task_updated_at(db, t_stale["id"], old_ts)

    # 6b) Fresh cancelled task without PR -> kept (not stale yet)
    s_fresh_c = await provision_worktree(repo_path, "feat/16-f", base_dir=wt_root, sync_deps=False)
    t_fresh_c = db.create_task(repo["id"], 22, status="cancelled", phase="implement")
    db.update_task(
        t_fresh_c["id"], worktree_dir=str(s_fresh_c.worktree_dir), branch="feat/16-f"
    )

    # 7) Stale PR task with unknown PR state -> removed by stale rule
    s_stale_pr = await provision_worktree(
        repo_path, "feat/14-sp", base_dir=wt_root, sync_deps=False
    )
    t_stale_pr = db.create_task(repo["id"], 14, status="needs_human", phase="review")
    db.update_task(
        t_stale_pr["id"],
        pr_number=14,
        worktree_dir=str(s_stale_pr.worktree_dir),
        branch="feat/14-sp",
    )
    _set_task_updated_at(db, t_stale_pr["id"], old_ts)

    # 8) Active task with worktree -> reported as skipped_active on manual run
    s_act = await provision_worktree(repo_path, "feat/17-a", base_dir=wt_root, sync_deps=False)
    t_act = db.create_task(repo["id"], 17, status="reviewing", phase="review")
    db.update_task(t_act["id"], worktree_dir=str(s_act.worktree_dir), branch="feat/17-a")

    # 9) Done task sharing path with an earlier task (both cleared)
    s_done = await provision_worktree(repo_path, "feat/18-d", base_dir=wt_root, sync_deps=False)
    t_done_old = db.create_task(repo["id"], 18, status="cancelled", phase="implement")
    db.update_task(t_done_old["id"], worktree_dir=str(s_done.worktree_dir), branch="feat/18-d")
    t_done = db.create_task(repo["id"], 18, status="done", phase="done")
    db.update_task(t_done["id"], worktree_dir=str(s_done.worktree_dir), branch="feat/18-d")

    # 10) Untracked stale worktree + outside-root worktree
    s_orphan = await provision_worktree(repo_path, "feat/19-o", base_dir=wt_root, sync_deps=False)
    _age_worktree(s_orphan.worktree_dir, datetime.now(UTC) - timedelta(days=30))

    outside_wt = tmp_path / "external-wt"
    _git(repo_path, "worktree", "add", "-b", "feat/21-ext", str(outside_wt), "main")

    # Run manual cleanup across all repos
    summary = await coord.cleanup_worktrees(base_dir=wt_root, stale_days=14)
    assert isinstance(summary, CleanupSummary)
    assert summary.error_count == 0
    assert summary.removed_count == 5  # merged, stale, stale_pr, done, orphan
    assert summary.missing_count == 0
    assert summary.skipped_count == 2  # dirty closed PR, active task

    # Prunable untracked worktree reported in Pass 2 (dry-run then prune)
    s_prunable = await provision_worktree(repo_path, "feat/20-p", base_dir=wt_root, sync_deps=False)
    shutil.rmtree(s_prunable.worktree_dir)
    prune_dry = await coord.cleanup_worktrees(
        repo_id=repo["id"], base_dir=wt_root, stale_days=14, dry_run=True
    )
    assert prune_dry.missing_count == 1
    prune_real = await coord.cleanup_worktrees(
        repo_id=repo["id"], base_dir=wt_root, stale_days=14
    )
    assert prune_real.missing_count == 1
    prune_after = await coord.cleanup_worktrees(
        repo_id=repo["id"], base_dir=wt_root, stale_days=14
    )
    assert prune_after.missing_count == 0

    # Verify approved task kept its status
    refreshed_merged = db.get_task(t_merged["id"])
    assert refreshed_merged is not None
    assert refreshed_merged["status"] == "approved"
    assert refreshed_merged["worktree_dir"] == ""

    # Both tasks sharing s_done had worktree_dir cleared
    assert db.get_task(t_done_old["id"])["worktree_dir"] == ""
    assert db.get_task(t_done["id"])["worktree_dir"] == ""

    # Open PR, dirty closed PR, active task, and external worktree all remain
    assert s_open.worktree_dir.exists()
    assert s_closed.worktree_dir.exists()
    assert s_act.worktree_dir.exists()
    assert s_fail.worktree_dir.exists()
    assert s_unk_prov.worktree_dir.exists()
    assert outside_wt.exists()
    assert not s_merged.worktree_dir.exists()
    assert not s_stale.worktree_dir.exists()
    assert not s_stale_pr.worktree_dir.exists()
    assert not s_done.worktree_dir.exists()
    assert not s_orphan.worktree_dir.exists()

    # to_dict shape
    payload = summary.to_dict()
    assert payload["removed_count"] == 5
    assert payload["missing_count"] == 0
    assert payload["skipped_count"] == 2
    assert len(payload["results"]) == 7

    # Cleanup external worktree manually
    _git(repo_path, "worktree", "remove", "--force", str(outside_wt))


async def test_untracked_worktree_old_dir_mtime_recent_commit_not_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_path, wt_root = _init_repo(tmp_path)
    monkeypatch.setenv("AGENT_WORKTREES_DIR", str(wt_root))
    db, coord, _ = _make_setup(tmp_path)
    repo = db.add_repo("alpha", str(repo_path))

    s_active = await provision_worktree(
        repo_path, "feat/40-active", base_dir=wt_root, sync_deps=False
    )
    sub = s_active.worktree_dir / "sub"
    sub.mkdir()
    (sub / "work.txt").write_text("recent work\n", encoding="utf-8")
    _git(s_active.worktree_dir, "add", "sub/work.txt")
    _git(s_active.worktree_dir, "commit", "-m", "feat: recent commit in subdir")

    # Backdate top-level directory and git metadata files so only the commit timestamp is fresh
    old_epoch = (datetime.now(UTC) - timedelta(days=30)).timestamp()
    os.utime(s_active.worktree_dir, (old_epoch, old_epoch))
    git_dir = _resolve_git_dir(s_active.worktree_dir)
    for rel in ("HEAD", "index", "logs/HEAD"):
        meta = git_dir / rel
        if meta.exists():
            os.utime(meta, (old_epoch, old_epoch))

    summary = await coord.cleanup_worktrees(
        repo_id=repo["id"], base_dir=wt_root, stale_days=14
    )
    assert summary.removed_count == 0
    assert s_active.worktree_dir.exists()

    auto_summary = await coord._worktree_cleaner.cleanup_repo_if_enabled(repo)
    assert auto_summary is not None
    assert auto_summary.removed_count == 0
    assert s_active.worktree_dir.exists()


async def test_mark_done_and_poll_repo_auto_cleanup_and_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_path, wt_root = _init_repo(tmp_path)
    monkeypatch.setenv("AGENT_WORKTREES_DIR", str(wt_root))

    db, coord, _ = _make_setup(tmp_path)
    repo = db.add_repo("alpha", str(repo_path))

    # 1) mark_task_done triggers auto cleanup when enabled
    s1 = await provision_worktree(repo_path, "feat/30-auto", base_dir=wt_root, sync_deps=False)
    t1 = db.create_task(repo["id"], 30, status="needs_human", phase="implement")
    db.update_task(t1["id"], worktree_dir=str(s1.worktree_dir), branch="feat/30-auto")
    updated = await coord.mark_task_done(t1["id"], note="Merged")
    assert updated["status"] == "done"
    assert updated["worktree_dir"] == ""
    assert not s1.worktree_dir.exists()

    # 2) Disabled auto_cleanup_worktrees skips cleanup on mark_task_done & poll_repo
    db.set_setting("auto_cleanup_worktrees", "false")
    s2 = await provision_worktree(repo_path, "feat/31-off", base_dir=wt_root, sync_deps=False)
    t2 = db.create_task(repo["id"], 31, status="needs_human", phase="implement")
    db.update_task(t2["id"], worktree_dir=str(s2.worktree_dir), branch="feat/31-off")
    updated2 = await coord.mark_task_done(t2["id"])
    assert updated2["worktree_dir"] == str(s2.worktree_dir)
    assert s2.worktree_dir.exists()
    assert await coord._worktree_cleaner.cleanup_repo_if_enabled(repo) is None

    # 3) poll_repo runs auto cleanup when enabled and isolates errors
    db.set_setting("auto_cleanup_worktrees", "true")
    await coord.poll_repo(repo)
    assert not s2.worktree_dir.exists()

    # Non-git repo returns None from cleanup_repo_if_enabled
    non_git = tmp_path / "plain"
    non_git.mkdir()
    r_plain = db.add_repo("plain", str(non_git))
    assert await coord._worktree_cleaner.cleanup_repo_if_enabled(r_plain) is None

    # Error in cleanup_repo_if_enabled does not break poll_repo
    async def boom(_repo):
        raise RuntimeError("cleanup exploded")

    monkeypatch.setattr(coord._worktree_cleaner, "cleanup_repo_if_enabled", boom)
    assert await coord.poll_repo(repo) == []
    assert any("Worktree cleanup failed for alpha" in e["message"] for e in coord.bus.history())


def test_cli_cleanup_worktrees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_path, wt_root = _init_repo(tmp_path)
    monkeypatch.setenv("AGENT_WORKTREES_DIR", str(wt_root))
    db_path = tmp_path / "cli.db"
    db = Database(db_path)
    repo = db.add_repo("alpha", str(repo_path))

    # Empty run
    rc_empty = cli_main(["cleanup-worktrees", "--db", str(db_path)])
    assert rc_empty == 0
    assert "No eligible worktrees found" in capsys.readouterr().out

    # Missing repo -> exit 1
    rc_missing = cli_main(["cleanup-worktrees", "--repo", "999", "--db", str(db_path)])
    assert rc_missing == 1
    assert "not found" in capsys.readouterr().err

    # Create a done task with a clean worktree
    import asyncio

    setup = asyncio.run(
        provision_worktree(repo_path, "feat/50-cli", base_dir=wt_root, sync_deps=False)
    )
    t = db.create_task(repo["id"], 50, status="done", phase="done")
    db.update_task(t["id"], worktree_dir=str(setup.worktree_dir), branch="feat/50-cli")

    # Dry-run prints would_remove and leaves directory intact
    rc_dry = cli_main(
        [
            "cleanup-worktrees",
            "--repo",
            str(repo["id"]),
            "--dry-run",
            "--no-stale",
            "--db",
            str(db_path),
        ]
    )
    assert rc_dry == 0
    out_dry = capsys.readouterr().out
    assert "[would_remove]" in out_dry
    assert "would_remove=1" in out_dry
    assert setup.worktree_dir.exists()

    # Actual run removes worktree
    rc_rm = cli_main(
        ["cleanup-worktrees", "--repo", str(repo["id"]), "--stale-days", "0", "--db", str(db_path)]
    )
    assert rc_rm == 0
    out_rm = capsys.readouterr().out
    assert "[removed]" in out_rm
    assert "removed=1" in out_rm
    assert not setup.worktree_dir.exists()

    # Error exit code when summary has error_count > 0
    from atc.workflow import WorktreeCleanupResult

    async def fake_cleanup(self, **kwargs):
        return CleanupSummary(
            results=[
                WorktreeCleanupResult(
                    worktree_dir=setup.worktree_dir,
                    status="error",
                    reason="boom",
                    repo_name="alpha",
                )
            ]
        )

    monkeypatch.setattr(WorktreeCleaner, "cleanup_worktrees", fake_cleanup)
    rc_err = cli_main(["cleanup-worktrees", "--db", str(db_path)])
    assert rc_err == 1
    assert "[error]" in capsys.readouterr().out


async def test_cleanup_protects_awaiting_human_worktrees(tmp_path: Path) -> None:
    repo_path, wt_root = _init_repo(tmp_path)
    db = Database(tmp_path / "awaiting.db")
    repo = db.add_repo("alpha", str(repo_path))
    providers = TaskProviderRegistry(load_builtins=False, load_entry_points=False)
    cleaner = WorktreeCleaner(db, task_providers=providers)

    for idx, status in enumerate(("awaiting_input", "awaiting_approval"), start=1):
        setup = await provision_worktree(
            repo_path, f"feat/{idx}-wait", base_dir=wt_root, sync_deps=False
        )
        task = db.create_task(repo["id"], idx, status=status, phase="implement")
        db.update_task(
            task["id"], worktree_dir=str(setup.worktree_dir), branch=f"feat/{idx}-wait"
        )
        res = await cleaner.cleanup_task_worktree(task["id"], base_dir=wt_root)
        assert res.status == "skipped_active"
        assert setup.worktree_dir.exists()

        summary = await cleaner.cleanup_worktrees(
            repo_id=repo["id"], base_dir=wt_root, stale_days=0
        )
        assert any(
            r.task_id == task["id"] and r.status == "skipped_active" for r in summary.results
        )
        assert setup.worktree_dir.exists()
