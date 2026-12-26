"""Pure-Python deterministic workflow helpers for worktree setup, checks, and git push."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import textwrap
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from atc.agents.base import subprocess_session_kwargs, terminate_process_group
from atc.sandbox import SandboxConfig, SandboxError, wrap_command

_FIX_LABELS = frozenset({"bug", "fix", "bugfix", "defect"})
_CHORE_LABELS = frozenset({"chore", "docs", "documentation", "maintenance", "ci", "dependencies"})
_CONVENTIONAL_TYPE_TO_BRANCH: dict[str, str] = {
    "fix": "fix",
    "bugfix": "fix",
    "chore": "chore",
    "docs": "chore",
    "doc": "chore",
    "ci": "chore",
    "build": "chore",
    "style": "chore",
    "test": "chore",
    "tests": "chore",
    "feat": "feat",
    "feature": "feat",
    "refactor": "feat",
    "perf": "feat",
}
_CONVENTIONAL_PREFIX_RE = re.compile(
    r"^(?P<type>feat|feature|fix|bugfix|chore|docs|doc|ci|build|refactor|perf|tests?|style)"
    r"(?:\([^)]+\))?!?\s*:\s*",
    re.IGNORECASE,
)
_TRAILING_CLOSES_RE = re.compile(
    r"(?:\s*\(\s*(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s+#\d+\s*\)"
    r"|(?:\s*[,;-]?\s*\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s+#\d+))+\s*$",
    re.IGNORECASE,
)
_VERIFICATION_SECTION_RE = re.compile(
    r"(?:^|\n)(## Verification\s*\n(?P<body>[\s\S]*?))(?=\n## |\nCloses #\d+|\Z)"
)
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_MAKEFILE_CHECK_RE = re.compile(r"^check\s*:", re.MULTILINE)
_CONFLICT_MARKER_RE = re.compile(
    r"^<{7} .*\r?\n[\s\S]*?^={7}\r?$\r?\n[\s\S]*?^>{7} ",
    re.MULTILINE,
)
_HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*#*$")
_CHECKBOX_ITEM_RE = re.compile(r"^(\s*)[-*+]\s+\[([ xX])\]\s+(\S.*)$")
_CHECKLIST_HEADING_RE = re.compile(
    r"\b(?:checklist|verification|quality\s+gates?|checks?|testing|review|requirements"
    r"|definition\s+of\s+done|before\s+(?:submitting|merging)|pre-?merge)\b",
    re.IGNORECASE,
)
_BULLET_PREFIX_RE = re.compile(r"^(?:[-*•]\s+)+")
_EMPTY_BULLET_RE = re.compile(r"^[-*•\s]*$")
_GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_MAX_CMD_OUTPUT_CHARS = 4000


@dataclass(slots=True)
class WorktreeSetup:
    """Result of provisioning or reusing an isolated git worktree."""

    worktree_dir: Path
    branch: str
    default_branch: str
    synced: bool = False
    sync_command: str = ""
    sync_output: str = ""


@dataclass(slots=True)
class GitWorktreeInfo:
    """Parsed entry from `git worktree list --porcelain`."""

    path: Path
    head: str = ""
    branch: str = ""
    is_main: bool = False
    locked: bool = False
    prunable: bool = False


@dataclass(slots=True)
class WorktreeCleanupResult:
    """Outcome of attempting to safely remove or inspect a single task worktree."""

    worktree_dir: Path
    status: str  # removed | would_remove | already_missing | skipped_* | error
    reason: str = ""
    branch: str = ""
    task_id: int | None = None
    repo_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "worktree_dir": str(self.worktree_dir),
            "status": self.status,
            "reason": self.reason,
            "branch": self.branch,
            "task_id": self.task_id,
            "repo_name": self.repo_name,
        }


@dataclass(slots=True)
class CheckResult:
    """Aggregated outcome of running repository-native verification commands."""

    passed: bool
    commands: list[str]
    output: str
    duration_seconds: float
    failed_command: str = ""


@dataclass(slots=True)
class CommitPushResult:
    """Outcome of committing and pushing changes in a task worktree."""

    committed: bool
    commit_sha: str
    pushed: bool
    has_changes_ahead: bool
    error: str = ""
    error_stage: str = ""


@dataclass(slots=True)
class MergePrepResult:
    """Outcome of deterministically preparing a base-branch merge in a worktree."""

    status: str  # "already_up_to_date" | "merged_cleanly" | "conflicts" | "error"
    base_branch: str
    conflicted_files: list[str] = field(default_factory=list)
    output: str = ""
    error: str = ""


def _tail(text: str, limit: int = _MAX_CMD_OUTPUT_CHARS) -> str:
    stripped = text.strip()
    if len(stripped) <= limit:
        return stripped
    return f"...(truncated)\n{stripped[-limit:]}"


def _build_subprocess_env(cwd: Path) -> dict[str, str] | None:
    """Strip a foreign ``VIRTUAL_ENV`` so target repos resolve their own environment."""
    venv = os.environ.get("VIRTUAL_ENV")
    if not venv:
        return None
    try:
        venv_path = Path(venv).resolve()
        cwd_resolved = cwd.resolve()
        if venv_path.is_relative_to(cwd_resolved):
            return None
    except OSError:
        pass
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    return env


async def _run_cmd(
    args: list[str],
    *,
    cwd: Path,
    timeout_seconds: float = 120.0,
    sandbox: SandboxConfig | None = None,
    git_dir_writable: bool = False,
) -> tuple[int, str]:
    """Execute a subprocess without a shell, returning `(returncode, combined_output)`."""
    base_env = _build_subprocess_env(cwd)
    if sandbox is not None and sandbox.enabled:
        wrapped = wrap_command(
            args,
            workdir=cwd,
            sandbox=sandbox,
            purpose="workflow",
            git_dir_writable=git_dir_writable,
            base_env=base_env,
        )
        exec_args = wrapped.args
        exec_cwd = wrapped.cwd
        exec_env = wrapped.env
    else:
        exec_args = args
        exec_cwd = cwd
        exec_env = base_env
    proc = await asyncio.create_subprocess_exec(
        *exec_args,
        cwd=str(exec_cwd),
        env=exec_env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        **subprocess_session_kwargs(),
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
    except TimeoutError:
        await terminate_process_group(proc)
        return 124, f"Command timed out after {timeout_seconds:.0f}s: {' '.join(args)}"
    except asyncio.CancelledError:
        await terminate_process_group(proc)
        raise

    stdout = stdout_b.decode("utf-8", errors="replace").strip()
    stderr = stderr_b.decode("utf-8", errors="replace").strip()
    combined = "\n".join(part for part in (stdout, stderr) if part)
    return int(proc.returncode or 0), combined


def is_git_repo(path: Path) -> bool:
    """Return True if `path` contains a `.git` directory or worktree gitdir file."""
    return (path / ".git").exists()


def _truncate_slug(slug: str, max_len: int = 40) -> str:
    if len(slug) <= max_len:
        return slug
    cut = slug[: max_len + 1].rfind("-")
    if cut >= max_len // 2:
        return slug[:cut].rstrip("-")
    return slug[:max_len].rstrip("-")


def _truncate_subject(text: str, max_len: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[: max_len + 1].rfind(" ")
    sliced = cleaned[:cut] if cut >= max_len // 2 else cleaned[:max_len]
    return sliced.rstrip(" ,;:-")


def derive_branch_name(
    issue_id: str | int,
    title: str,
    labels: list[str] | None = None,
) -> str:
    """Derive a conventional `<prefix>/<issue_id>-<slug>` branch name from issue metadata."""
    stripped_title = title.strip()
    conv_match = _CONVENTIONAL_PREFIX_RE.match(stripped_title)
    if conv_match:
        prefix = _CONVENTIONAL_TYPE_TO_BRANCH[conv_match.group("type").lower()]
        slug_source = stripped_title[conv_match.end() :]
    else:
        lowered_labels = {str(lbl).strip().lower() for lbl in (labels or []) if str(lbl).strip()}
        if lowered_labels & _FIX_LABELS:
            prefix = "fix"
        elif lowered_labels & _CHORE_LABELS:
            prefix = "chore"
        else:
            prefix = "feat"
        slug_source = title

    slug = _SLUG_RE.sub("-", slug_source.lower()).strip("-")
    slug = _truncate_slug(slug, max_len=40)
    if not slug:
        slug = "task"
    return f"{prefix}/{issue_id}-{slug}"


def format_pr_title(
    raw_title: str | None,
    *,
    fallback_prefix: str,
    fallback_title: str,
    max_len: int = 100,
) -> str:
    """Normalize a PR title without trailing `(closes #N)` suffixes or double prefixes."""
    first_line = next((ln.strip() for ln in (raw_title or "").splitlines() if ln.strip()), "")
    candidate = _TRAILING_CLOSES_RE.sub("", first_line).strip()
    if not candidate:
        cleaned_fallback = _TRAILING_CLOSES_RE.sub("", fallback_title.strip()).strip()
        if _CONVENTIONAL_PREFIX_RE.match(cleaned_fallback):
            candidate = cleaned_fallback
        elif cleaned_fallback:
            candidate = f"{fallback_prefix}: {cleaned_fallback}"
        else:
            candidate = f"{fallback_prefix}: update"
    return _truncate_subject(candidate, max_len=max_len)


def format_commit_message(
    raw_message: str | None,
    *,
    fallback_prefix: str,
    fallback_title: str,
    max_subject_len: int = 72,
) -> str:
    """Normalize a conventional commit message with a bounded subject line."""
    lines = (raw_message or "").splitlines()
    subject = ""
    body_start = len(lines)
    for idx, ln in enumerate(lines):
        if ln.strip():
            subject = _TRAILING_CLOSES_RE.sub("", ln.strip()).strip()
            body_start = idx + 1
            break

    if not subject:
        subject = format_pr_title(
            "",
            fallback_prefix=fallback_prefix,
            fallback_title=fallback_title,
            max_len=max_subject_len,
        )
    else:
        subject = _truncate_subject(subject, max_len=max_subject_len)

    body = "\n".join(lines[body_start:]).strip()
    return f"{subject}\n\n{body}" if body else subject


async def get_head_sha(worktree_path: Path) -> str:
    """Return the current `HEAD` commit SHA in `worktree_path`, or `""` on failure."""
    rc, out = await _run_cmd(
        ["git", "-C", str(worktree_path), "rev-parse", "HEAD"],
        cwd=worktree_path,
        timeout_seconds=10.0,
    )
    if rc == 0 and out:
        return out.splitlines()[0].strip()
    return ""


def compute_worktree_base_dir(
    repo_path: Path,
    *,
    base_dir: Path | None = None,
) -> Path:
    """Return the resolved root directory under which isolated task worktrees live."""
    if base_dir is not None:
        root = base_dir
    else:
        env_dir = os.environ.get("AGENT_WORKTREES_DIR", "").strip()
        root = Path(env_dir).expanduser() if env_dir else (repo_path.parent / "agent-worktrees")
    return root.resolve()


def compute_worktree_dir(
    repo_path: Path,
    branch: str,
    *,
    base_dir: Path | None = None,
) -> Path:
    """Compute the isolated worktree path for `(repo_path, branch)`."""
    root = compute_worktree_base_dir(repo_path, base_dir=base_dir)
    branch_slug = branch.replace("/", "-")
    return (root / f"{repo_path.name}-{branch_slug}").resolve()


async def list_git_worktrees(repo_path: Path) -> list[GitWorktreeInfo]:
    """List registered git worktrees for `repo_path` via `git worktree list --porcelain`."""
    if not is_git_repo(repo_path):
        return []
    rc, out = await _run_cmd(
        ["git", "-C", str(repo_path), "worktree", "list", "--porcelain"],
        cwd=repo_path,
        timeout_seconds=15.0,
    )
    if rc != 0 or not out.strip():
        return []

    repo_resolved = repo_path.resolve()
    entries: list[GitWorktreeInfo] = []
    current: dict[str, Any] | None = None

    def _flush() -> None:
        if current is None or "path" not in current:
            return
        wt_path = Path(str(current["path"])).resolve()
        entries.append(
            GitWorktreeInfo(
                path=wt_path,
                head=str(current.get("head") or ""),
                branch=str(current.get("branch") or ""),
                is_main=(wt_path == repo_resolved),
                locked=bool(current.get("locked", False)),
                prunable=bool(current.get("prunable", False)),
            )
        )

    for raw_line in out.splitlines():
        line = raw_line.strip()
        if not line:
            _flush()
            current = None
            continue
        if line.startswith("worktree "):
            _flush()
            current = {"path": line.removeprefix("worktree ").strip()}
        elif current is not None:
            if line.startswith("HEAD "):
                current["head"] = line.removeprefix("HEAD ").strip()
            elif line.startswith("branch "):
                ref = line.removeprefix("branch ").strip()
                current["branch"] = ref.removeprefix("refs/heads/")
            elif line == "locked" or line.startswith("locked "):
                current["locked"] = True
            elif line == "prunable" or line.startswith("prunable "):
                current["prunable"] = True
    _flush()
    return entries


async def is_worktree_dirty(worktree_path: Path) -> tuple[bool, str]:
    """Return `(dirty, reason)` for `worktree_path`, failing closed on git errors."""
    rc, out = await _run_cmd(
        ["git", "-C", str(worktree_path), "status", "--porcelain"],
        cwd=worktree_path,
        timeout_seconds=20.0,
    )
    if rc != 0:
        return True, f"git status failed: {_tail(out, 200)}"
    if await is_merge_in_progress(worktree_path):
        return True, "merge in progress"
    lines = [ln for ln in out.splitlines() if ln.strip()]
    if lines:
        return True, f"{len(lines)} uncommitted change(s)"
    return False, ""


async def prune_worktree_metadata(repo_path: Path) -> bool:
    """Run `git worktree prune` on `repo_path` to remove stale admin entries."""
    if not is_git_repo(repo_path):
        return False
    rc, _ = await _run_cmd(
        ["git", "-C", str(repo_path), "worktree", "prune"],
        cwd=repo_path,
        timeout_seconds=20.0,
    )
    return rc == 0


async def remove_worktree(
    repo_path: Path,
    worktree_path: Path,
    *,
    active_paths: set[Path] | None = None,
    base_dir: Path | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> WorktreeCleanupResult:
    """Safely remove an isolated git worktree after boundary, active, and dirty checks."""
    if not is_git_repo(repo_path):
        return WorktreeCleanupResult(
            worktree_dir=worktree_path,
            status="skipped_unsafe",
            reason="Repository is not a git repo",
        )
    if worktree_path.is_symlink():
        return WorktreeCleanupResult(
            worktree_dir=worktree_path,
            status="skipped_unsafe",
            reason="Refusing to remove symlink path",
        )

    repo_resolved = repo_path.resolve()
    wt_root = compute_worktree_base_dir(repo_path, base_dir=base_dir)
    wt_resolved = worktree_path.resolve()

    if wt_resolved == repo_resolved or repo_resolved.is_relative_to(wt_resolved):
        return WorktreeCleanupResult(
            worktree_dir=wt_resolved,
            status="skipped_unsafe",
            reason="Refusing to remove primary repository worktree",
        )
    if wt_resolved == wt_root or not wt_resolved.is_relative_to(wt_root):
        return WorktreeCleanupResult(
            worktree_dir=wt_resolved,
            status="skipped_unsafe",
            reason=f"Worktree path is outside allowed worktrees root ({wt_root})",
        )

    resolved_active = {p.resolve() for p in (active_paths or set())}
    if wt_resolved in resolved_active:
        return WorktreeCleanupResult(
            worktree_dir=wt_resolved,
            status="skipped_active",
            reason="Worktree is currently in use by an active task",
        )
    if Path.cwd().resolve().is_relative_to(wt_resolved):
        return WorktreeCleanupResult(
            worktree_dir=wt_resolved,
            status="skipped_active",
            reason="Refusing to remove current working directory worktree",
        )

    if not wt_resolved.exists():
        if not dry_run:
            await prune_worktree_metadata(repo_path)
        return WorktreeCleanupResult(
            worktree_dir=wt_resolved,
            status="already_missing",
            reason="Worktree directory already absent on disk",
        )

    wt_info = next(
        (
            entry
            for entry in await list_git_worktrees(repo_path)
            if entry.path == wt_resolved and not entry.is_main
        ),
        None,
    )
    if wt_info is None:
        return WorktreeCleanupResult(
            worktree_dir=wt_resolved,
            status="skipped_unsafe",
            reason="Path is not a registered git worktree for this repository",
        )

    if wt_info.locked and not force:
        return WorktreeCleanupResult(
            worktree_dir=wt_resolved,
            status="skipped_locked",
            reason="Worktree is locked in git",
            branch=wt_info.branch,
        )

    dirty, dirty_reason = await is_worktree_dirty(wt_resolved)
    if dirty and not force:
        return WorktreeCleanupResult(
            worktree_dir=wt_resolved,
            status="skipped_dirty",
            reason=f"Worktree has uncommitted changes ({dirty_reason})",
            branch=wt_info.branch,
        )

    if dry_run:
        reason = (
            "Would force-remove worktree"
            if force and (dirty or wt_info.locked)
            else "Would remove clean worktree"
        )
        return WorktreeCleanupResult(
            worktree_dir=wt_resolved,
            status="would_remove",
            reason=reason,
            branch=wt_info.branch,
        )

    cmd = ["git", "-C", str(repo_path), "worktree", "remove"]
    if force:
        cmd.append("--force")
        if wt_info.locked:
            cmd.append("--force")
    cmd.append(str(wt_resolved))
    rc, out = await _run_cmd(cmd, cwd=repo_path, timeout_seconds=60.0)
    if rc != 0:
        return WorktreeCleanupResult(
            worktree_dir=wt_resolved,
            status="error",
            reason=f"git worktree remove failed: {_tail(out, 300)}",
            branch=wt_info.branch,
        )

    await prune_worktree_metadata(repo_path)
    return WorktreeCleanupResult(
        worktree_dir=wt_resolved,
        status="removed",
        reason="Force-removed worktree" if force else "Removed clean worktree",
        branch=wt_info.branch,
    )


async def detect_default_branch(repo_path: Path) -> str:
    """Detect the repository's default remote branch name, falling back to `main`."""
    rc, out = await _run_cmd(
        ["git", "-C", str(repo_path), "symbolic-ref", "--short", "refs/remotes/origin/HEAD"],
        cwd=repo_path,
        timeout_seconds=15.0,
    )
    if rc == 0 and out:
        ref = out.splitlines()[0].strip()
        if ref.startswith("origin/"):
            return ref.removeprefix("origin/")
        return ref
    return "main"


async def _has_origin_remote(repo_path: Path) -> bool:
    rc, out = await _run_cmd(
        ["git", "-C", str(repo_path), "remote"],
        cwd=repo_path,
        timeout_seconds=10.0,
    )
    return rc == 0 and "origin" in {line.strip() for line in out.splitlines()}


async def _git_ref_exists(repo_path: Path, ref: str) -> bool:
    rc, _ = await _run_cmd(
        ["git", "-C", str(repo_path), "show-ref", "--verify", "--quiet", ref],
        cwd=repo_path,
        timeout_seconds=10.0,
    )
    return rc == 0


async def is_merge_in_progress(worktree_path: Path) -> bool:
    """Return True if a git merge is currently in progress (`MERGE_HEAD` exists)."""
    rc, _ = await _run_cmd(
        ["git", "-C", str(worktree_path), "rev-parse", "-q", "--verify", "MERGE_HEAD"],
        cwd=worktree_path,
        timeout_seconds=10.0,
    )
    return rc == 0


async def list_unmerged_files(worktree_path: Path) -> list[str]:
    """Return sorted unique paths with unmerged index entries in `worktree_path`."""
    rc, out = await _run_cmd(
        ["git", "-C", str(worktree_path), "diff", "--name-only", "--diff-filter=U"],
        cwd=worktree_path,
        timeout_seconds=15.0,
    )
    if rc != 0 or not out:
        return []
    return sorted({line.strip() for line in out.splitlines() if line.strip()})


def _find_conflict_marker_files(worktree_path: Path, paths: list[str]) -> list[str]:
    """Return paths from `paths` whose file contents still contain git conflict markers."""
    remaining: list[str] = []
    for rel_path in paths:
        file_path = worktree_path / rel_path
        if not file_path.is_file():
            continue
        text = file_path.read_text(encoding="utf-8", errors="replace")
        if _CONFLICT_MARKER_RE.search(text):
            remaining.append(rel_path)
    return remaining


async def _is_valid_branch_name(worktree_path: Path, name: str) -> bool:
    """Return True if `name` is a safe, valid git branch name without leading `-` or spaces."""
    if not name or name.startswith("-") or any(ch.isspace() for ch in name):
        return False
    rc, _ = await _run_cmd(
        ["git", "check-ref-format", "--branch", name],
        cwd=worktree_path,
        timeout_seconds=10.0,
    )
    return rc == 0


async def prepare_base_merge(
    worktree_path: Path,
    *,
    branch: str,
    base_branch: str,
) -> MergePrepResult:
    """Fetch `base_branch` and initiate a fast-forward-safe merge into the feature worktree."""
    base = base_branch.strip() or "main"
    if not await _is_valid_branch_name(worktree_path, base):
        return MergePrepResult(
            status="error",
            base_branch=base,
            error=f"Invalid base branch name: '{base}'",
        )
    protected = {base, "main", "master"}
    if not branch or branch in protected:
        return MergePrepResult(
            status="error",
            base_branch=base,
            error=f"Refusing to merge into protected branch '{branch}'",
        )

    rc_head, head_out = await _run_cmd(
        ["git", "-C", str(worktree_path), "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=worktree_path,
        timeout_seconds=10.0,
    )
    if rc_head != 0:
        return MergePrepResult(
            status="error",
            base_branch=base,
            error=f"git rev-parse HEAD failed: {_tail(head_out)}",
        )
    checked_out = head_out.splitlines()[0].strip() if head_out else ""
    if checked_out in protected:
        return MergePrepResult(
            status="error",
            base_branch=base,
            error=f"Refusing to merge into checked-out protected branch '{checked_out}'",
        )

    if await is_merge_in_progress(worktree_path):
        return MergePrepResult(
            status="conflicts",
            base_branch=base,
            conflicted_files=await list_unmerged_files(worktree_path),
            output="Merge already in progress.",
        )

    if await _has_origin_remote(worktree_path):
        rc_fetch, fetch_out = await _run_cmd(
            [
                "git",
                "-C",
                str(worktree_path),
                "fetch",
                "--",
                "origin",
                f"refs/heads/{base}:refs/remotes/origin/{base}",
            ],
            cwd=worktree_path,
            timeout_seconds=60.0,
        )
        if rc_fetch != 0:
            return MergePrepResult(
                status="error",
                base_branch=base,
                error=f"git fetch origin {base} failed: {_tail(fetch_out)}",
            )
        target_ref = f"refs/remotes/origin/{base}"
        display_ref = f"origin/{base}"
    else:
        target_ref = f"refs/heads/{base}"
        display_ref = base
        if not await _git_ref_exists(worktree_path, target_ref):
            return MergePrepResult(
                status="error",
                base_branch=base,
                error=f"Base branch '{base}' does not exist locally.",
            )

    rc_anc, _ = await _run_cmd(
        ["git", "-C", str(worktree_path), "merge-base", "--is-ancestor", target_ref, "HEAD"],
        cwd=worktree_path,
        timeout_seconds=15.0,
    )
    if rc_anc == 0:
        return MergePrepResult(
            status="already_up_to_date",
            base_branch=base,
            output=f"Already up to date with {display_ref}.",
        )

    rc_merge, merge_out = await _run_cmd(
        ["git", "-C", str(worktree_path), "merge", "--no-edit", target_ref],
        cwd=worktree_path,
        timeout_seconds=60.0,
    )
    if rc_merge == 0:
        return MergePrepResult(
            status="merged_cleanly",
            base_branch=base,
            output=_tail(merge_out),
        )
    if await is_merge_in_progress(worktree_path):
        return MergePrepResult(
            status="conflicts",
            base_branch=base,
            conflicted_files=await list_unmerged_files(worktree_path),
            output=_tail(merge_out),
        )
    return MergePrepResult(
        status="error",
        base_branch=base,
        error=f"git merge {display_ref} failed: {_tail(merge_out)}",
    )


async def get_git_diff_between(
    worktree_path: Path,
    base_sha: str,
    head_sha: str = "HEAD",
    *,
    max_chars: int = 25_000,
) -> str:
    """Return a bounded git diff between two validated refs in `worktree_path`."""
    base = base_sha.strip()
    head = head_sha.strip() or "HEAD"
    if not _GIT_SHA_RE.match(base):
        return ""
    if head != "HEAD" and not _GIT_SHA_RE.match(head):
        return ""
    if base == head:
        return ""
    rc, out = await _run_cmd(
        ["git", "-C", str(worktree_path), "diff", f"{base}..{head}"],
        cwd=worktree_path,
        timeout_seconds=30.0,
    )
    if rc != 0 or not out.strip():
        return ""
    if len(out) > max_chars:
        return (
            f"{out[:max_chars]}\n\n"
            f"... (delta diff truncated at {max_chars} chars; "
            f"inspect remaining delta via `git diff {base[:8]}..HEAD`)"
        )
    return out


async def list_changed_files(
    worktree_path: Path,
    base_branch: str,
    *,
    limit: int = 50,
) -> list[str]:
    """Return sorted unique paths changed on HEAD relative to `base_branch`."""
    base = base_branch.strip()
    if not await _is_valid_branch_name(worktree_path, base):
        return []
    if await _git_ref_exists(worktree_path, f"refs/remotes/origin/{base}"):
        base_ref = f"origin/{base}"
    elif await _git_ref_exists(worktree_path, f"refs/heads/{base}"):
        base_ref = base
    else:
        return []
    rc, out = await _run_cmd(
        ["git", "-C", str(worktree_path), "diff", "--name-only", f"{base_ref}...HEAD"],
        cwd=worktree_path,
        timeout_seconds=15.0,
    )
    if rc != 0 or not out:
        return []
    files = sorted({line.strip() for line in out.splitlines() if line.strip()})
    return files[:limit]


def _detect_uv_sync_cmd(worktree_path: Path) -> list[str]:
    """Build the appropriate `uv sync` command including workspace packages and extras."""
    pyproject = worktree_path / "pyproject.toml"
    if not pyproject.is_file():
        return ["uv", "sync"]
    text = pyproject.read_text(encoding="utf-8", errors="replace")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        if "[dependency-groups]" in text and "dev" in text:
            return ["uv", "sync", "--group", "dev"]
        return ["uv", "sync"]

    tool_uv = data.get("tool", {}).get("uv") if isinstance(data.get("tool"), dict) else None
    workspace = tool_uv.get("workspace") if isinstance(tool_uv, dict) else None
    has_workspace = isinstance(workspace, dict)

    dep_groups = data.get("dependency-groups")
    has_dev_group = isinstance(dep_groups, dict) and "dev" in dep_groups

    project = data.get("project")
    has_extras = isinstance(project, dict) and bool(project.get("optional-dependencies"))

    if has_workspace and not has_extras:
        members = workspace.get("members") if isinstance(workspace, dict) else None
        if isinstance(members, list):
            root_resolved = worktree_path.resolve()
            for pat in members:
                if not isinstance(pat, str):
                    continue
                clean = pat.strip()
                if not clean or clean.startswith("/") or ".." in Path(clean).parts:
                    continue
                for member_pyproject in sorted(worktree_path.glob(f"{clean}/pyproject.toml")):
                    try:
                        resolved = member_pyproject.resolve()
                        if not resolved.is_relative_to(root_resolved) or not resolved.is_file():
                            continue
                        mdata = tomllib.loads(
                            resolved.read_text(encoding="utf-8", errors="replace")
                        )
                    except (OSError, tomllib.TOMLDecodeError):
                        continue
                    mproj = mdata.get("project")
                    if isinstance(mproj, dict) and bool(mproj.get("optional-dependencies")):
                        has_extras = True
                        break
                if has_extras:
                    break

    cmd = ["uv", "sync"]
    if has_workspace:
        cmd.append("--all-packages")
    if has_extras:
        cmd.append("--all-extras")
    if has_dev_group:
        cmd.extend(["--group", "dev"])
    return cmd


async def bootstrap_worktree_deps(
    worktree_path: Path,
    *,
    timeout_seconds: float = 180.0,
    sandbox: SandboxConfig | None = None,
) -> tuple[bool, str, str]:
    """Install/sync project dependencies inside `worktree_path` for detected toolchains."""
    cmd: list[str] | None = None
    pyproject = worktree_path / "pyproject.toml"
    if (worktree_path / "uv.lock").is_file() or (pyproject.is_file() and shutil.which("uv")):
        if shutil.which("uv"):
            cmd = _detect_uv_sync_cmd(worktree_path)
    elif (worktree_path / "pnpm-lock.yaml").is_file() and shutil.which("pnpm"):
        cmd = ["pnpm", "install", "--frozen-lockfile"]
    elif (worktree_path / "package.json").is_file() and shutil.which("npm"):
        cmd = ["npm", "install"]
    elif (worktree_path / "go.mod").is_file() and shutil.which("go"):
        cmd = ["go", "mod", "download"]
    elif (worktree_path / "Cargo.toml").is_file() and shutil.which("cargo"):
        cmd = ["cargo", "fetch"]

    if not cmd:
        return True, "", ""

    run_kwargs = {"sandbox": sandbox} if (sandbox is not None and sandbox.enabled) else {}
    rc, out = await _run_cmd(
        cmd,
        cwd=worktree_path,
        timeout_seconds=timeout_seconds,
        **run_kwargs,
    )
    return rc == 0, " ".join(cmd), _tail(out)


async def provision_worktree(
    repo_path: Path,
    branch: str,
    *,
    base_dir: Path | None = None,
    sync_deps: bool = True,
    sandbox: SandboxConfig | None = None,
) -> WorktreeSetup:
    """Provision (or reuse) an isolated git worktree off `origin/<default_branch>`."""
    default_branch = await detect_default_branch(repo_path)
    wt_dir = compute_worktree_dir(repo_path, branch, base_dir=base_dir)
    wt_dir.parent.mkdir(parents=True, exist_ok=True)

    has_origin = await _has_origin_remote(repo_path)
    if has_origin:
        await _run_cmd(
            ["git", "-C", str(repo_path), "fetch", "origin", default_branch],
            cwd=repo_path,
            timeout_seconds=60.0,
        )

    if not (wt_dir.is_dir() and is_git_repo(wt_dir)):
        if await _git_ref_exists(repo_path, f"refs/heads/{branch}"):
            cmd = ["git", "-C", str(repo_path), "worktree", "add", str(wt_dir), branch]
        else:
            origin_ref = f"origin/{default_branch}"
            start_point = (
                origin_ref
                if await _git_ref_exists(repo_path, f"refs/remotes/{origin_ref}")
                else "HEAD"
            )
            cmd = [
                "git",
                "-C",
                str(repo_path),
                "worktree",
                "add",
                "-b",
                branch,
                str(wt_dir),
                start_point,
            ]
        rc, out = await _run_cmd(cmd, cwd=repo_path, timeout_seconds=60.0)
        if rc != 0:
            raise RuntimeError(f"git worktree add failed: {out}")

    synced = False
    sync_cmd = ""
    sync_out = ""
    if sync_deps:
        synced, sync_cmd, sync_out = await bootstrap_worktree_deps(wt_dir, sandbox=sandbox)

    return WorktreeSetup(
        worktree_dir=wt_dir,
        branch=branch,
        default_branch=default_branch,
        synced=synced,
        sync_command=sync_cmd,
        sync_output=sync_out,
    )


def detect_check_commands(worktree_path: Path) -> list[list[str]]:
    """Detect repository-native lint/test check commands from manifest files."""
    makefile = worktree_path / "Makefile"
    if makefile.is_file():
        mk_text = makefile.read_text(encoding="utf-8", errors="replace")
        if _MAKEFILE_CHECK_RE.search(mk_text):
            return [["make", "check"]]

    pyproject = worktree_path / "pyproject.toml"
    if pyproject.is_file() and shutil.which("uv"):
        py_text = pyproject.read_text(encoding="utf-8", errors="replace").lower()
        cmds: list[list[str]] = []
        if "ruff" in py_text:
            cmds.append(["uv", "run", "ruff", "check", "."])
        if "pytest" in py_text:
            cmds.append(["uv", "run", "pytest", "-v"])
        if cmds:
            return cmds

    pkg_json = worktree_path / "package.json"
    if pkg_json.is_file():
        try:
            pkg_data = json.loads(pkg_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pkg_data = {}
        scripts = pkg_data.get("scripts") if isinstance(pkg_data, dict) else None
        if isinstance(scripts, dict):
            runner = (
                "pnpm"
                if (worktree_path / "pnpm-lock.yaml").is_file() and shutil.which("pnpm")
                else "npm"
            )
            if shutil.which(runner):
                node_cmds: list[list[str]] = []
                if "lint" in scripts:
                    node_cmds.append([runner, "run", "lint"])
                if "test" in scripts:
                    node_cmds.append([runner, "test"])
                if node_cmds:
                    return node_cmds

    if (worktree_path / "go.mod").is_file() and shutil.which("go"):
        return [["go", "vet", "./..."], ["go", "test", "./..."]]

    if (worktree_path / "Cargo.toml").is_file() and shutil.which("cargo"):
        return [["cargo", "test"]]

    return []


async def run_repo_checks(
    worktree_path: Path,
    *,
    timeout_seconds: float = 300.0,
    sandbox: SandboxConfig | None = None,
) -> CheckResult | None:
    """Run detected repository checks sequentially and return bounded results."""
    commands = detect_check_commands(worktree_path)
    if not commands:
        return None

    t0 = asyncio.get_running_loop().time()
    rendered_cmds: list[str] = []
    outputs: list[str] = []
    run_kwargs = {"sandbox": sandbox} if (sandbox is not None and sandbox.enabled) else {}
    for cmd in commands:
        cmd_str = " ".join(cmd)
        rendered_cmds.append(cmd_str)
        try:
            rc, out = await _run_cmd(
                cmd,
                cwd=worktree_path,
                timeout_seconds=timeout_seconds,
                **run_kwargs,
            )
        except SandboxError as exc:
            elapsed = round(max(0.0, asyncio.get_running_loop().time() - t0), 2)
            return CheckResult(
                passed=False,
                commands=rendered_cmds,
                output=f"$ {cmd_str}\n{exc}",
                duration_seconds=elapsed,
                failed_command=cmd_str,
            )
        outputs.append(f"$ {cmd_str}\n{_tail(out)}")
        if rc != 0:
            elapsed = round(max(0.0, asyncio.get_running_loop().time() - t0), 2)
            return CheckResult(
                passed=False,
                commands=rendered_cmds,
                output="\n\n".join(outputs),
                duration_seconds=elapsed,
                failed_command=cmd_str,
            )

    elapsed = round(max(0.0, asyncio.get_running_loop().time() - t0), 2)
    return CheckResult(
        passed=True,
        commands=rendered_cmds,
        output="\n\n".join(outputs),
        duration_seconds=elapsed,
    )


async def commit_and_push_worktree(
    worktree_path: Path,
    *,
    branch: str,
    default_branch: str,
    commit_message: str,
    push: bool = True,
    sandbox: SandboxConfig | None = None,
) -> CommitPushResult:
    """Stage/commit dirty worktree changes and push the feature branch to `origin`."""
    protected = {default_branch, "main", "master"}
    if not branch or branch in protected:
        return CommitPushResult(
            committed=False,
            commit_sha="",
            pushed=False,
            has_changes_ahead=False,
            error=f"Refusing to commit/push protected branch '{branch}'",
            error_stage="protected_branch",
        )

    rc_st, st_out = await _run_cmd(
        ["git", "-C", str(worktree_path), "status", "--porcelain"],
        cwd=worktree_path,
        timeout_seconds=20.0,
    )
    if rc_st != 0:
        return CommitPushResult(
            committed=False,
            commit_sha="",
            pushed=False,
            has_changes_ahead=False,
            error=f"git status failed: {_tail(st_out)}",
            error_stage="git_status",
        )

    merge_in_progress = await is_merge_in_progress(worktree_path)
    if merge_in_progress:
        unmerged = await list_unmerged_files(worktree_path)
        still_conflicted = _find_conflict_marker_files(worktree_path, unmerged)
        if still_conflicted:
            return CommitPushResult(
                committed=False,
                commit_sha="",
                pushed=False,
                has_changes_ahead=False,
                error=f"Unresolved merge conflict markers remain in: {', '.join(still_conflicted)}",
                error_stage="git_commit",
            )

    committed = False
    if st_out.strip() or merge_in_progress:
        if st_out.strip():
            rc_add, add_out = await _run_cmd(
                ["git", "-C", str(worktree_path), "add", "-A"],
                cwd=worktree_path,
                timeout_seconds=20.0,
            )
            if rc_add != 0:
                return CommitPushResult(
                    committed=False,
                    commit_sha="",
                    pushed=False,
                    has_changes_ahead=False,
                    error=f"git add failed: {_tail(add_out)}",
                    error_stage="git_add",
                )
        commit_kwargs = (
            {"sandbox": sandbox, "git_dir_writable": True}
            if (sandbox is not None and sandbox.enabled)
            else {}
        )
        try:
            rc_ci, ci_out = await _run_cmd(
                ["git", "-C", str(worktree_path), "commit", "-m", commit_message],
                cwd=worktree_path,
                timeout_seconds=30.0,
                **commit_kwargs,
            )
        except SandboxError as exc:
            return CommitPushResult(
                committed=False,
                commit_sha="",
                pushed=False,
                has_changes_ahead=False,
                error=f"git commit failed: {exc}",
                error_stage="sandbox",
            )
        if rc_ci != 0:
            return CommitPushResult(
                committed=False,
                commit_sha="",
                pushed=False,
                has_changes_ahead=False,
                error=f"git commit failed: {_tail(ci_out)}",
                error_stage="git_commit",
            )
        committed = True

    _, sha_out = await _run_cmd(
        ["git", "-C", str(worktree_path), "rev-parse", "HEAD"],
        cwd=worktree_path,
        timeout_seconds=10.0,
    )
    commit_sha = sha_out.splitlines()[0].strip() if sha_out else ""

    has_origin = await _has_origin_remote(worktree_path)
    remote_ref = f"refs/remotes/origin/{default_branch}"
    base_ref = (
        f"origin/{default_branch}"
        if has_origin and await _git_ref_exists(worktree_path, remote_ref)
        else default_branch
    )
    rc_rev, rev_out = await _run_cmd(
        ["git", "-C", str(worktree_path), "rev-list", "--count", f"{base_ref}..HEAD"],
        cwd=worktree_path,
        timeout_seconds=15.0,
    )
    ahead_count = int(rev_out.strip()) if rc_rev == 0 and rev_out.strip().isdigit() else 0
    has_changes_ahead = ahead_count > 0

    pushed = False
    if push and has_origin and has_changes_ahead:
        rc_push, push_out = await _run_cmd(
            ["git", "-C", str(worktree_path), "push", "-u", "origin", branch],
            cwd=worktree_path,
            timeout_seconds=60.0,
        )
        if rc_push != 0:
            return CommitPushResult(
                committed=committed,
                commit_sha=commit_sha,
                pushed=False,
                has_changes_ahead=has_changes_ahead,
                error=f"git push failed: {_tail(push_out)}",
                error_stage="git_push",
            )
        pushed = True

    return CommitPushResult(
        committed=committed,
        commit_sha=commit_sha,
        pushed=pushed,
        has_changes_ahead=has_changes_ahead,
    )


_NON_RECOVERABLE_PUSH_MARKERS = (
    "authentication failed",
    "permission denied",
    "could not read from remote",
    "could not resolve host",
    "repository not found",
    "failed to connect",
    "unable to access",
    "protected branch hook declined",
    "non-fast-forward",
    "remote: invalid username or token",
)


def is_recoverable_commit_push_error(res: CommitPushResult) -> bool:
    """Return True when a commit/push error is likely fixable by the worker (e.g. hooks)."""
    if not res.error or res.error_stage not in ("git_commit", "git_push"):
        return False
    if res.error_stage == "git_push":
        lowered = res.error.lower()
        return not any(marker in lowered for marker in _NON_RECOVERABLE_PUSH_MARKERS)
    return True


def _automated_check_lines(check_result: CheckResult) -> list[str]:
    status = "PASS" if check_result.passed else "FAIL"
    cmds = ", ".join(f"`{c}`" for c in check_result.commands) or "(none)"
    dur = f" ({check_result.duration_seconds:.1f}s)" if check_result.duration_seconds > 0 else ""
    lines = [f"- Automated checks: **{status}**{dur} — {cmds}"]
    if not check_result.passed and check_result.failed_command:
        lines.append(f"- Failed command: `{check_result.failed_command}`")
    return lines


def _normalize_bullets(items: list[str] | None) -> list[str]:
    cleaned: list[str] = []
    for item in items or []:
        if not isinstance(item, str):
            continue
        stripped = item.strip()
        if not stripped or _EMPTY_BULLET_RE.fullmatch(stripped):
            continue
        text = _BULLET_PREFIX_RE.sub("", stripped).strip()
        if text:
            cleaned.append(text)
    return cleaned


def _format_verification_section(
    check_result: CheckResult | None,
    verification_notes: list[str] | None = None,
) -> str:
    bullets: list[str] = []
    if check_result is not None:
        bullets.extend(_automated_check_lines(check_result))
    for note in _normalize_bullets(verification_notes):
        bullets.append(f"- {note}")
    if not bullets:
        return ""
    return "## Verification\n\n" + "\n".join(bullets)


def _load_pr_template(worktree_path: Path) -> str:
    for rel_name in ("pull_request_template.md", "PULL_REQUEST_TEMPLATE.md"):
        template_path = worktree_path / ".github" / rel_name
        if template_path.is_file():
            return template_path.read_text(encoding="utf-8", errors="replace")
    return ""


def _extract_template_checklist(template_text: str) -> str:
    if not template_text:
        return ""
    cleaned = _HTML_COMMENT_RE.sub("", template_text)
    current_heading: str | None = None
    fence_char = ""
    fence_len = 0
    items: list[str] = []

    for line in cleaned.splitlines():
        if fence_char:
            stripped = line.strip()
            if len(stripped) >= fence_len and set(stripped) == {fence_char}:
                fence_char = ""
                fence_len = 0
            continue

        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            fence_char = marker[0]
            fence_len = len(marker)
            continue

        heading_match = _MD_HEADING_RE.match(line)
        if heading_match:
            current_heading = heading_match.group(1).strip()
            continue

        checkbox_match = _CHECKBOX_ITEM_RE.match(line)
        if not checkbox_match:
            continue
        if current_heading is not None and not _CHECKLIST_HEADING_RE.search(current_heading):
            continue
        indent, state, label = checkbox_match.groups()
        mark = "x" if state.lower() == "x" else " "
        items.append(f"{indent}- [{mark}] {label.rstrip()}")

    if not items:
        return ""
    return textwrap.dedent("\n".join(items)).strip()


def format_pr_body(
    worktree_path: Path,
    *,
    issue_id: str | int,
    summary: str,
    changes: list[str] | None = None,
    verification_notes: list[str] | None = None,
    check_result: CheckResult | None = None,
) -> str:
    """Build a structured Pull Request description referencing `issue_id`."""
    clean_changes = _normalize_bullets(changes)
    if clean_changes:
        summary_body = "\n".join(f"- {c}" for c in clean_changes)
    else:
        summary_body = summary.strip() or f"Resolve #{issue_id}."

    sections: list[str] = [f"## Summary\n\n{summary_body}"]

    verification = _format_verification_section(check_result, verification_notes)
    if verification:
        sections.append(verification)

    checklist = _extract_template_checklist(_load_pr_template(worktree_path))
    if checklist:
        sections.append(f"## Checklist\n\n{checklist}")

    sections.append(f"Closes #{issue_id}")
    return "\n\n".join(sections) + "\n"


def update_pr_body_verification(existing_body: str, check_result: CheckResult) -> str:
    """Refresh or insert the `## Verification` automated-check lines in a PR body."""
    fresh_lines = _automated_check_lines(check_result)
    match = _VERIFICATION_SECTION_RE.search(existing_body)
    if match:
        kept_lines = [
            ln
            for ln in match.group("body").splitlines()
            if ln.strip()
            and not ln.lstrip().startswith("- Automated checks:")
            and not ln.lstrip().startswith("- Failed command:")
        ]
        replacement = "## Verification\n\n" + "\n".join(fresh_lines + kept_lines) + "\n"
        updated = existing_body[: match.start(1)] + replacement + existing_body[match.end(1) :]
        return updated.strip() + "\n"

    section = _format_verification_section(check_result)
    body = existing_body.strip()
    if not body:
        return section + "\n"

    for marker in ("## Checklist", "Closes #"):
        idx = body.find(marker)
        if idx != -1:
            before = body[:idx].rstrip()
            after = body[idx:].lstrip()
            parts = [p for p in (before, section, after) if p]
            return "\n\n".join(parts) + "\n"

    return f"{body}\n\n{section}\n"
