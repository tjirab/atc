"""CLI entrypoint for atc (Agent Task Coordinator)."""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import sqlite3
import sys
from pathlib import Path

import uvicorn

from atc.agents import AgentRegistry
from atc.config import SKILLS_DIR, resolve_db_path
from atc.db import Database
from atc.human_input import validate_artifact_mode
from atc.providers import TaskProviderError, TaskProviderRegistry
from atc.sandbox import (
    detect_sandbox_backends,
    validate_sandbox_image,
    validate_sandbox_mode,
    validate_sandbox_network,
)
from atc.web import create_app
from atc.web_security import MIN_AUTH_TOKEN_LENGTH, is_loopback_host, normalize_host
from atc.worktree_cleanup import WorktreeCleaner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atc",
        description="Agent Task Coordinator — multi-agent, multi-provider task automation daemon",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start the coordinator daemon and localhost dashboard")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    serve_p.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    serve_p.add_argument("--db", default=None, help="Path to SQLite database")
    serve_p.add_argument(
        "--autostart",
        action="store_true",
        help="Enable the coordinator loop immediately on startup",
    )
    serve_p.add_argument(
        "--allow-remote",
        action="store_true",
        help="Allow binding --host to a non-loopback address (requires auth token)",
    )
    serve_p.add_argument(
        "--auth-token",
        default=None,
        help="Require Bearer/Basic auth token (defaults to ATC_AUTH_TOKEN env var)",
    )
    serve_p.add_argument(
        "--allowed-host",
        action="append",
        dest="allowed_hosts",
        default=None,
        help="Additional allowed HTTP Host header value (repeatable)",
    )

    add_p = sub.add_parser("add-repo", help="Register a repository with atc")
    add_p.add_argument("path", help="Path to local repository workspace")
    add_p.add_argument("--name", default=None, help="Display name (default: directory name)")
    add_p.add_argument(
        "--provider",
        action="append",
        dest="providers",
        default=None,
        help="Task provider plugin name (repeatable; default: github)",
    )
    add_p.add_argument(
        "--agent", default="agy", help="Worker agent plugin name (default: agy)"
    )
    add_p.add_argument(
        "--review-agent",
        default="",
        help="Optional distinct review agent plugin name (default: same as --agent)",
    )
    add_p.add_argument("--worker-model", default="", help="Per-repo worker model override")
    add_p.add_argument("--review-model", default="", help="Per-repo review model override")
    add_p.add_argument("--quota-group", default="", help="Per-repo quota group override")
    add_p.add_argument(
        "--artifact-mode",
        default="",
        help="Per-repo default output artifact mode (auto, pr, plan)",
    )
    add_p.add_argument(
        "--sandbox-mode",
        default="",
        help="Per-repo sandbox backend override (off, auto, seatbelt, bwrap, docker, podman)",
    )
    add_p.add_argument(
        "--sandbox-network",
        default="",
        help="Per-repo sandbox network policy (none, agents-only, host)",
    )
    add_p.add_argument(
        "--sandbox-image",
        default="",
        help="Per-repo container image for docker/podman sandboxing",
    )
    add_p.add_argument(
        "--queue-label", default="auto-ready", help="Queue label (default: auto-ready)"
    )
    add_p.add_argument(
        "--max-rounds", type=int, default=3, help="Max review/fix rounds (default: 3)"
    )
    add_p.add_argument(
        "--max-open-prs", type=int, default=5, help="Open PR cap (default: 5)"
    )
    add_p.add_argument(
        "--max-concurrent-tasks",
        type=int,
        default=1,
        help="Per-repo concurrent task cap (default: 1)",
    )
    add_p.add_argument("--disabled", action="store_true", help="Register repository as disabled")
    add_p.add_argument("--db", default=None, help="Path to SQLite database")

    edit_p = sub.add_parser("edit-repo", help="Update configuration for a registered repository")
    edit_p.add_argument("repo_id", type=int, help="Repository ID")
    edit_p.add_argument(
        "--provider",
        action="append",
        dest="providers",
        default=None,
        help="Replace task provider list (repeatable)",
    )
    edit_p.add_argument("--agent", default=None, help="Worker agent plugin name")
    edit_p.add_argument("--review-agent", default=None, help="Review agent plugin name")
    edit_p.add_argument("--worker-model", default=None, help="Per-repo worker model override")
    edit_p.add_argument("--review-model", default=None, help="Per-repo review model override")
    edit_p.add_argument("--quota-group", default=None, help="Per-repo quota group override")
    edit_p.add_argument(
        "--artifact-mode",
        default=None,
        help="Per-repo default output artifact mode (auto, pr, plan)",
    )
    edit_p.add_argument(
        "--sandbox-mode",
        default=None,
        help="Per-repo sandbox backend override (off, auto, seatbelt, bwrap, docker, podman)",
    )
    edit_p.add_argument(
        "--sandbox-network",
        default=None,
        help="Per-repo sandbox network policy (none, agents-only, host)",
    )
    edit_p.add_argument(
        "--sandbox-image",
        default=None,
        help="Per-repo container image for docker/podman sandboxing",
    )
    edit_p.add_argument("--queue-label", default=None, help="Queue label")
    edit_p.add_argument("--max-rounds", type=int, default=None, help="Max review/fix rounds")
    edit_p.add_argument("--max-open-prs", type=int, default=None, help="Open PR cap")
    edit_p.add_argument(
        "--max-concurrent-tasks",
        type=int,
        default=None,
        help="Per-repo concurrent task cap",
    )
    edit_p.add_argument("--enable", action="store_true", help="Enable repository")
    edit_p.add_argument("--disable", action="store_true", help="Disable repository")
    edit_p.add_argument("--db", default=None, help="Path to SQLite database")

    list_p = sub.add_parser("list-repos", help="List registered repositories")
    list_p.add_argument("--db", default=None, help="Path to SQLite database")

    sub.add_parser("list-providers", help="List discovered agent and task provider plugins")

    skills_p = sub.add_parser(
        "install-skills",
        help="Install bundled generalized process-task and review skills",
    )
    skills_p.add_argument(
        "--agent",
        choices=["agy", "claude", "project"],
        default="agy",
        help="Target skill directory preset (default: agy -> ~/.gemini/config/skills)",
    )
    skills_p.add_argument(
        "--target",
        default=None,
        help="Explicit target directory (overrides --agent)",
    )
    skills_p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing SKILL.md files",
    )

    clean_p = sub.add_parser(
        "cleanup-worktrees",
        help="Clean up done, merged/closed PR, and stale task worktrees",
    )
    clean_p.add_argument(
        "--repo",
        type=int,
        default=None,
        help="Restrict cleanup to a specific repository ID",
    )
    clean_p.add_argument(
        "--stale-days",
        type=int,
        default=None,
        help="Override stale age threshold in days (0 disables stale cleanup)",
    )
    clean_p.add_argument(
        "--no-stale",
        action="store_true",
        help="Skip stale task and untracked worktree cleanup",
    )
    clean_p.add_argument(
        "--force",
        action="store_true",
        help="Force removal of dirty or locked inactive worktrees",
    )
    clean_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Report eligible worktrees without removing them",
    )
    clean_p.add_argument("--db", default=None, help="Path to SQLite database")

    return parser


def _cmd_serve(args: argparse.Namespace) -> int:
    norm_bind = normalize_host(args.host)
    if norm_bind is None:
        print(f"Security error: invalid --host value: {args.host!r}", file=sys.stderr)
        return 1

    raw_token = args.auth_token if args.auth_token is not None else os.environ.get("ATC_AUTH_TOKEN")
    auth_token = raw_token.strip() if raw_token is not None else ""
    if auth_token and len(auth_token) < MIN_AUTH_TOKEN_LENGTH:
        print(
            f"Security error: auth token must be at least {MIN_AUTH_TOKEN_LENGTH} characters.",
            file=sys.stderr,
        )
        return 1

    loopback = is_loopback_host(norm_bind)
    if not loopback and not args.allow_remote:
        print(
            f"Security error: refusing to bind to non-loopback host {norm_bind!r} by default. "
            "Pass --allow-remote together with ATC_AUTH_TOKEN (or --auth-token) to expose it.",
            file=sys.stderr,
        )
        return 1
    if not loopback and not auth_token:
        print(
            f"Security error: binding to non-loopback host {norm_bind!r} with --allow-remote "
            f"requires authentication via ATC_AUTH_TOKEN or --auth-token "
            f"(>= {MIN_AUTH_TOKEN_LENGTH} characters).",
            file=sys.stderr,
        )
        return 1

    allowed_hosts: list[str] | None = None
    if not loopback or args.allowed_hosts:
        allowed_hosts = ["127.0.0.1", "localhost", "::1"]
        if not loopback and norm_bind not in ("0.0.0.0", "::"):
            allowed_hosts.append(norm_bind)
        for entry in args.allowed_hosts or []:
            norm_entry = normalize_host(entry)
            if norm_entry is None:
                print(
                    f"Security error: invalid --allowed-host value: {entry!r}",
                    file=sys.stderr,
                )
                return 1
            if norm_entry not in allowed_hosts:
                allowed_hosts.append(norm_entry)

    db = Database(resolve_db_path(args.db))
    if args.autostart:
        db.set_setting("runner_enabled", "true")
    app = create_app(
        db,
        start_coordinator=True,
        allowed_hosts=allowed_hosts,
        auth_token=auth_token or None,
    )
    uvicorn.run(app, host=norm_bind, port=args.port, log_level="info")
    return 0


def _cmd_add_repo(args: argparse.Namespace) -> int:
    db = Database(resolve_db_path(args.db))
    agents = AgentRegistry()
    providers = TaskProviderRegistry()
    provider_names = args.providers or ["github"]

    try:
        resolved_providers = [providers.get(p) for p in provider_names]
        agents.get(args.agent)
        if args.review_agent:
            agents.get(args.review_agent)
        sandbox_mode = validate_sandbox_mode(args.sandbox_mode, allow_empty=True)
        artifact_mode = validate_artifact_mode(args.artifact_mode, allow_empty=True)
        sandbox_network = validate_sandbox_network(args.sandbox_network, allow_empty=True)
        sandbox_image = validate_sandbox_image(args.sandbox_image, allow_empty=True)
        root = asyncio.run(resolved_providers[0].validate_workspace(args.path))
    except (KeyError, ValueError, TaskProviderError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    name = (args.name or root.name).strip() or root.name
    try:
        repo = db.add_repo(
            name,
            str(root),
            enabled=not args.disabled,
            task_provider=provider_names[0],
            task_providers=provider_names,
            agent_provider=args.agent,
            review_agent_provider=args.review_agent,
            worker_model=args.worker_model,
            review_model=args.review_model,
            quota_group=args.quota_group,
            artifact_mode=artifact_mode,
            sandbox_mode=sandbox_mode,
            sandbox_network=sandbox_network,
            sandbox_image=sandbox_image,
            queue_label=args.queue_label,
            max_rounds=max(1, args.max_rounds),
            max_open_prs=max(0, args.max_open_prs),
            max_concurrent_tasks=max(1, args.max_concurrent_tasks),
        )
    except sqlite3.IntegrityError:
        print(f"Repository already registered: {root}", file=sys.stderr)
        return 1

    print(
        f"Added repo #{repo['id']}: {repo['name']} ({repo['path']}) "
        f"[enabled={bool(repo['enabled'])}, providers={repo['task_providers']}, "
        f"agent={repo['agent_provider']}, label={repo['queue_label']}]"
    )
    return 0


def _cmd_edit_repo(args: argparse.Namespace) -> int:
    db = Database(resolve_db_path(args.db))
    if not db.get_repo(args.repo_id):
        print(f"Repository #{args.repo_id} not found", file=sys.stderr)
        return 1

    agents = AgentRegistry()
    providers = TaskProviderRegistry()
    try:
        if args.providers is not None:
            for p in args.providers:
                providers.get(p)
        if args.agent is not None:
            agents.get(args.agent)
        if args.review_agent:
            agents.get(args.review_agent)
        sandbox_mode = (
            validate_sandbox_mode(args.sandbox_mode, allow_empty=True)
            if args.sandbox_mode is not None
            else None
        )
        artifact_mode = (
            validate_artifact_mode(args.artifact_mode, allow_empty=True)
            if args.artifact_mode is not None
            else None
        )
        sandbox_network = (
            validate_sandbox_network(args.sandbox_network, allow_empty=True)
            if args.sandbox_network is not None
            else None
        )
        sandbox_image = (
            validate_sandbox_image(args.sandbox_image, allow_empty=True)
            if args.sandbox_image is not None
            else None
        )
    except (KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    enabled_val: bool | None = None
    if args.enable and args.disable:
        print("Error: cannot specify both --enable and --disable", file=sys.stderr)
        return 1
    if args.enable:
        enabled_val = True
    elif args.disable:
        enabled_val = False

    repo = db.update_repo(
        args.repo_id,
        enabled=enabled_val,
        task_providers=args.providers,
        agent_provider=args.agent,
        review_agent_provider=args.review_agent,
        worker_model=args.worker_model,
        review_model=args.review_model,
        quota_group=args.quota_group,
        artifact_mode=artifact_mode,
        sandbox_mode=sandbox_mode,
        sandbox_network=sandbox_network,
        sandbox_image=sandbox_image,
        queue_label=args.queue_label,
        max_rounds=max(1, args.max_rounds) if args.max_rounds is not None else None,
        max_open_prs=max(0, args.max_open_prs) if args.max_open_prs is not None else None,
        max_concurrent_tasks=(
            max(1, args.max_concurrent_tasks)
            if args.max_concurrent_tasks is not None
            else None
        ),
    )
    assert repo is not None
    print(
        f"Updated repo #{repo['id']}: {repo['name']} "
        f"[enabled={bool(repo['enabled'])}, providers={repo['task_providers']}, "
        f"agent={repo['agent_provider']}, model={repo['worker_model'] or 'default'}]"
    )
    return 0


def _cmd_list_repos(args: argparse.Namespace) -> int:
    db = Database(resolve_db_path(args.db))
    repos = db.list_repos()
    if not repos:
        print("No repositories registered.")
        return 0
    for r in repos:
        state = "enabled" if r["enabled"] else "disabled"
        rev = r.get("review_agent_provider") or ""
        agent_str = f"{r['agent_provider']}->{rev}" if rev else r["agent_provider"]
        providers_str = ",".join(r.get("task_providers") or [r["task_provider"]])
        model_str = f"  model={r['worker_model']}" if r.get("worker_model") else ""
        sandbox_str = f"  sandbox={r['sandbox_mode']}" if r.get("sandbox_mode") else ""
        conc_val = int(r.get("max_concurrent_tasks") or 1)
        conc_str = f"  conc={conc_val}" if conc_val > 1 else ""
        print(
            f"#{r['id']}  {r['name']:<14}  {state:<8}  "
            f"providers={providers_str}  agent={agent_str}{model_str}{sandbox_str}{conc_str}  "
            f"label={r['queue_label']}  prs={r['open_prs_count']}/{r['max_open_prs']}  {r['path']}"
        )
    return 0


def _cmd_list_providers() -> int:
    agents = AgentRegistry()
    providers = TaskProviderRegistry()
    print("Agent Providers (entry point group: atc.agents):")
    for a in agents.list_providers():
        tags = ["installed" if a.get("available") else "not installed"]
        if a.get("experimental"):
            tags.append("experimental")
        status = ", ".join(tags)
        print(f"  - {a['name']:<12} {a['display_name']} [{status}]")
    print("Task Providers (entry point group: atc.task_providers):")
    for p in providers.list_providers():
        print(f"  - {p['name']:<12} {p['display_name']}")
    print("Sandbox Backends:")
    for sb in detect_sandbox_backends():
        status = "available" if sb["available"] else f"unavailable: {sb['reason']}"
        print(f"  - {sb['name']:<12} {sb['display_name']} [{status}]")
    return 0


SKILL_TARGET_PRESETS: dict[str, Path] = {
    "agy": Path.home() / ".gemini" / "config" / "skills",
    "claude": Path.home() / ".claude" / "skills",
    "project": Path(".agents") / "skills",
}


def _resolve_skills_target(agent: str, target: str | None) -> Path:
    if target:
        return Path(target).expanduser().resolve()
    if agent == "project":
        return (Path.cwd() / ".agents" / "skills").resolve()
    return SKILL_TARGET_PRESETS[agent].expanduser().resolve()


def _cmd_install_skills(args: argparse.Namespace) -> int:
    dest_root = _resolve_skills_target(args.agent, args.target)
    dest_root.mkdir(parents=True, exist_ok=True)
    for skill_name in ("process-task", "review"):
        src = SKILLS_DIR / skill_name / "SKILL.md"
        dest_dir = dest_root / skill_name
        dest = dest_dir / "SKILL.md"
        if dest.exists() and not args.force:
            print(f"Skipped {skill_name}: {dest} already exists (pass --force to overwrite)")
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        print(f"Installed {skill_name}: {dest}")
    return 0


def _cmd_cleanup_worktrees(args: argparse.Namespace) -> int:
    db = Database(resolve_db_path(args.db))
    cleaner = WorktreeCleaner(db, task_providers=TaskProviderRegistry())
    try:
        summary = asyncio.run(
            cleaner.cleanup_worktrees(
                repo_id=args.repo,
                force=args.force,
                dry_run=args.dry_run,
                include_stale=not args.no_stale,
                stale_days=args.stale_days,
            )
        )
    except (LookupError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not summary.results:
        print("No eligible worktrees found to clean up.")
        return 0

    for res in summary.results:
        target = f"{res.repo_name}:{res.worktree_dir.name}" if res.repo_name else str(
            res.worktree_dir
        )
        print(f"[{res.status}] {target} — {res.reason}")
    print(
        f"Summary: removed={summary.removed_count}, would_remove={summary.would_remove_count}, "
        f"skipped={summary.skipped_count}, missing={summary.missing_count}, "
        f"errors={summary.error_count}"
    )
    return 1 if summary.error_count > 0 else 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "add-repo":
        return _cmd_add_repo(args)
    if args.command == "edit-repo":
        return _cmd_edit_repo(args)
    if args.command == "list-repos":
        return _cmd_list_repos(args)
    if args.command == "list-providers":
        return _cmd_list_providers()
    if args.command == "install-skills":
        return _cmd_install_skills(args)
    if args.command == "cleanup-worktrees":
        return _cmd_cleanup_worktrees(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
