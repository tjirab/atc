"""CLI entrypoint for atc (Agent Task Coordinator)."""

from __future__ import annotations

import argparse
import asyncio
import shutil
import sqlite3
import sys
from pathlib import Path

import uvicorn

from atc.agents import AgentRegistry
from atc.config import DEFAULT_REPO_VALUES, REPO_CONFIG_FILENAME, SKILLS_DIR, resolve_db_path
from atc.db import Database
from atc.providers import TaskProviderError, TaskProviderRegistry
from atc.repo_config import RepoConfigError, inspect_repo_config, load_repo_config
from atc.web import create_app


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
        "--agent", default=None, help="Worker agent plugin name override (default: agy)"
    )
    add_p.add_argument(
        "--review-agent",
        default=None,
        help="Optional distinct review agent plugin name override",
    )
    add_p.add_argument("--worker-model", default=None, help="Per-repo worker model override")
    add_p.add_argument("--review-model", default=None, help="Per-repo review model override")
    add_p.add_argument("--quota-group", default=None, help="Per-repo quota group override")
    add_p.add_argument(
        "--queue-label", default=None, help="Queue label override (default: auto-ready)"
    )
    add_p.add_argument(
        "--max-rounds", type=int, default=None, help="Max review/fix rounds override (default: 3)"
    )
    add_p.add_argument(
        "--max-open-prs", type=int, default=None, help="Open PR cap override (default: 5)"
    )
    add_p.add_argument(
        "--trust-checks",
        action="store_true",
        help="Trust [checks].commands defined in this repository's .atc.toml",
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
    edit_p.add_argument("--queue-label", default=None, help="Queue label")
    edit_p.add_argument("--max-rounds", type=int, default=None, help="Max review/fix rounds")
    edit_p.add_argument("--max-open-prs", type=int, default=None, help="Open PR cap")
    edit_p.add_argument(
        "--trust-checks",
        action="store_true",
        help="Trust [checks].commands defined in this repository's .atc.toml",
    )
    edit_p.add_argument(
        "--no-trust-checks",
        action="store_true",
        help="Revoke trust for [checks].commands defined in this repository's .atc.toml",
    )
    edit_p.add_argument("--enable", action="store_true", help="Enable repository")
    edit_p.add_argument("--disable", action="store_true", help="Disable repository")
    edit_p.add_argument("--db", default=None, help="Path to SQLite database")

    val_p = sub.add_parser(
        "validate-config",
        help="Validate a repository's .atc.toml configuration file",
    )
    val_p.add_argument(
        "path",
        nargs="?",
        default=".",
        help="Path to repository root (default: current directory)",
    )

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

    return parser


def _cmd_serve(args: argparse.Namespace) -> int:
    db = Database(resolve_db_path(args.db))
    if args.autostart:
        db.set_setting("runner_enabled", "true")
    app = create_app(db, start_coordinator=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _cmd_add_repo(args: argparse.Namespace) -> int:
    db = Database(resolve_db_path(args.db))
    agents = AgentRegistry()
    providers = TaskProviderRegistry()
    provider_names = args.providers or ["github"]

    try:
        resolved_providers = [providers.get(p) for p in provider_names]
        if args.agent is not None:
            agents.get(args.agent)
        if args.review_agent:
            agents.get(args.review_agent)
        root = asyncio.run(resolved_providers[0].validate_workspace(args.path))
    except (KeyError, TaskProviderError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    loaded_cfg = inspect_repo_config(root)
    if loaded_cfg.error:
        print(f"Warning: invalid {REPO_CONFIG_FILENAME}: {loaded_cfg.error}", file=sys.stderr)

    local_overrides: dict[str, object] = {}
    if args.providers is not None:
        local_overrides["task_providers"] = provider_names
    if args.agent is not None:
        local_overrides["agent_provider"] = args.agent
    if args.review_agent:
        local_overrides["review_agent_provider"] = args.review_agent
    if args.worker_model:
        local_overrides["worker_model"] = args.worker_model
    if args.review_model:
        local_overrides["review_model"] = args.review_model
    if args.quota_group:
        local_overrides["quota_group"] = args.quota_group
    if args.queue_label is not None:
        local_overrides["queue_label"] = args.queue_label
    if args.max_rounds is not None:
        local_overrides["max_rounds"] = max(1, args.max_rounds)
    if args.max_open_prs is not None:
        local_overrides["max_open_prs"] = max(0, args.max_open_prs)

    name = (args.name or root.name).strip() or root.name
    try:
        repo = db.add_repo(
            name,
            str(root),
            enabled=not args.disabled,
            task_provider=provider_names[0],
            task_providers=provider_names,
            agent_provider=args.agent
            if args.agent is not None
            else str(DEFAULT_REPO_VALUES["agent_provider"]),
            review_agent_provider=args.review_agent or "",
            worker_model=args.worker_model or "",
            review_model=args.review_model or "",
            quota_group=args.quota_group or "",
            queue_label=args.queue_label
            if args.queue_label is not None
            else str(DEFAULT_REPO_VALUES["queue_label"]),
            max_rounds=max(1, args.max_rounds)
            if args.max_rounds is not None
            else int(DEFAULT_REPO_VALUES["max_rounds"]),  # type: ignore[arg-type]
            max_open_prs=max(0, args.max_open_prs)
            if args.max_open_prs is not None
            else int(DEFAULT_REPO_VALUES["max_open_prs"]),  # type: ignore[arg-type]
            trust_repo_checks=bool(args.trust_checks),
            local_overrides=local_overrides,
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
    except KeyError as exc:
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

    trust_checks_val: bool | None = None
    if args.trust_checks and args.no_trust_checks:
        print("Error: cannot specify both --trust-checks and --no-trust-checks", file=sys.stderr)
        return 1
    if args.trust_checks:
        trust_checks_val = True
    elif args.no_trust_checks:
        trust_checks_val = False

    repo = db.update_repo(
        args.repo_id,
        enabled=enabled_val,
        task_providers=args.providers,
        agent_provider=args.agent,
        review_agent_provider=args.review_agent,
        worker_model=args.worker_model,
        review_model=args.review_model,
        quota_group=args.quota_group,
        queue_label=args.queue_label,
        max_rounds=max(1, args.max_rounds) if args.max_rounds is not None else None,
        max_open_prs=max(0, args.max_open_prs) if args.max_open_prs is not None else None,
        trust_repo_checks=trust_checks_val,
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
        print(
            f"#{r['id']}  {r['name']:<14}  {state:<8}  "
            f"providers={providers_str}  agent={agent_str}{model_str}  "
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


def _cmd_validate_config(args: argparse.Namespace) -> int:
    repo_root = Path(args.path).expanduser().resolve()
    try:
        cfg = load_repo_config(repo_root)
    except RepoConfigError as exc:
        print(f"Invalid {REPO_CONFIG_FILENAME} in {repo_root}:", file=sys.stderr)
        for err in exc.errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    if cfg is None:
        print(f"No {REPO_CONFIG_FILENAME} found in {repo_root} (using local/global defaults).")
        return 0

    print(f"Valid {REPO_CONFIG_FILENAME} (schema_version={cfg.schema_version}) in {repo_root}")
    if cfg.queue_label or cfg.in_progress_label or cfg.pr_open_label or cfg.needs_human_label:
        print(
            "  labels: "
            f"queue={cfg.queue_label or '-'} "
            f"in_progress={cfg.in_progress_label or '-'} "
            f"pr_open={cfg.pr_open_label or '-'} "
            f"needs_human={cfg.needs_human_label or '-'}"
        )
    if (
        cfg.max_rounds is not None
        or cfg.max_open_prs is not None
        or cfg.task_providers is not None
    ):
        print(
            "  workflow: "
            f"max_rounds={cfg.max_rounds if cfg.max_rounds is not None else '-'} "
            f"max_open_prs={cfg.max_open_prs if cfg.max_open_prs is not None else '-'} "
            f"task_providers={list(cfg.task_providers) if cfg.task_providers else '-'}"
        )
    if any(
        val is not None
        for val in (
            cfg.agent_provider,
            cfg.review_agent_provider,
            cfg.worker_model,
            cfg.review_model,
            cfg.worker_effort,
            cfg.review_effort,
            cfg.quota_group,
        )
    ):
        print(
            "  agents: "
            f"worker={cfg.agent_provider or '-'} "
            f"review={cfg.review_agent_provider or '-'} "
            f"worker_model={cfg.worker_model or '-'} "
            f"review_model={cfg.review_model or '-'}"
        )
    if cfg.check_commands is not None:
        cmds = ", ".join(" ".join(c) for c in cfg.check_commands)
        print(
            f"  checks: {cmds} "
            "(requires local --trust-checks or allowed_check_commands to execute)"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "add-repo":
        return _cmd_add_repo(args)
    if args.command == "edit-repo":
        return _cmd_edit_repo(args)
    if args.command == "validate-config":
        return _cmd_validate_config(args)
    if args.command == "list-repos":
        return _cmd_list_repos(args)
    if args.command == "list-providers":
        return _cmd_list_providers()
    if args.command == "install-skills":
        return _cmd_install_skills(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
