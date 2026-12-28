"""FastAPI web dashboard, REST API, static SVG assets, and SSE stream for atc."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import sqlite3
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from atc.config import ASSETS_DIR, RUNNER_LABEL_SPECS
from atc.coordinator import Coordinator, CoordinatorConflictError
from atc.db import Database
from atc.human_input import validate_artifact_mode
from atc.providers import TaskProviderError
from atc.sandbox import (
    parse_env_allowlist,
    validate_sandbox_image,
    validate_sandbox_mode,
    validate_sandbox_network,
)
from atc.web_security import WebSecurityMiddleware, safe_http_url

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

STEP_EXPORT_FIELDS = [
    "task_id",
    "repo_name",
    "issue_number",
    "task_status",
    "turn_id",
    "turn_kind",
    "round",
    "agent_provider",
    "model",
    "step_index",
    "step_type",
    "tool_name",
    "label",
    "state",
    "duration_seconds",
    "start_offset_seconds",
    "input_tokens",
    "output_tokens",
    "thinking_tokens",
    "cache_read_tokens",
    "total_tokens",
    "recorded_at",
]
TURN_EXPORT_FIELDS = [
    "task_id",
    "repo_name",
    "issue_number",
    "task_status",
    "turn_id",
    "turn_kind",
    "round",
    "agent_provider",
    "model",
    "status",
    "verdict",
    "duration_seconds",
    "input_tokens",
    "output_tokens",
    "thinking_tokens",
    "cache_read_tokens",
    "total_tokens",
    "num_turns",
    "started_at",
    "finished_at",
]


def _opt_int(val: str | None) -> int | None:
    if val is None or not str(val).strip():
        return None
    try:
        return int(val)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid integer parameter: {val}") from exc


class CancelRunnerRequest(BaseModel):
    task_id: int | None = None


class ToggleRequest(BaseModel):
    enabled: bool


class AddRepoRequest(BaseModel):
    path: str
    name: str | None = None
    enabled: bool = True
    task_provider: str = "github"
    task_providers: list[str] | None = None
    agent_provider: str = "agy"
    review_agent_provider: str = ""
    worker_model: str = ""
    review_model: str = ""
    worker_effort: str = ""
    review_effort: str = ""
    quota_group: str = ""
    artifact_mode: str = ""
    sandbox_mode: str = ""
    sandbox_network: str = ""
    sandbox_image: str = ""
    queue_label: str = "auto-ready"
    in_progress_label: str = "auto-in-progress"
    pr_open_label: str = "auto-pr-open"
    needs_human_label: str = "auto-needs-human"
    max_rounds: int = 3
    max_open_prs: int = 5
    max_concurrent_tasks: int = 1


class UpdateRepoRequest(BaseModel):
    name: str | None = None
    enabled: bool | None = None
    task_provider: str | None = None
    task_providers: list[str] | None = None
    agent_provider: str | None = None
    review_agent_provider: str | None = None
    worker_model: str | None = None
    review_model: str | None = None
    worker_effort: str | None = None
    review_effort: str | None = None
    quota_group: str | None = None
    artifact_mode: str | None = None
    sandbox_mode: str | None = None
    sandbox_network: str | None = None
    sandbox_image: str | None = None
    queue_label: str | None = None
    in_progress_label: str | None = None
    pr_open_label: str | None = None
    needs_human_label: str | None = None
    max_rounds: int | None = None
    max_open_prs: int | None = None
    max_concurrent_tasks: int | None = None


class TriggerIssueRequest(BaseModel):
    issue_number: int
    provider: str | None = None
    artifact_mode: str = ""


class RetryTaskRequest(BaseModel):
    guidance: str = ""


class MarkDoneRequest(BaseModel):
    note: str = ""


class FollowUpRequest(BaseModel):
    message: str
    reverify: bool = False


class TaskInputRequest(BaseModel):
    answers: dict[str, Any] = {}
    note: str = ""


class PlanReviewRequest(BaseModel):
    decision: str
    feedback: str = ""


class CheckCIRequest(BaseModel):
    auto_fix: bool = False


class CleanupWorktreesRequest(BaseModel):
    repo_id: int | None = None
    force: bool = False
    dry_run: bool = False
    include_stale: bool = True
    stale_days: int | None = None


class CleanupTaskWorktreeRequest(BaseModel):
    force: bool = False
    dry_run: bool = False


def create_app(
    db: Database,
    coordinator: Coordinator | None = None,
    *,
    start_coordinator: bool = True,
    allowed_hosts: Sequence[str] | None = None,
    auth_token: str | None = None,
) -> FastAPI:
    """Create the FastAPI application wired to a Database and Coordinator."""
    coord = coordinator or Coordinator(db)
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    templates.env.filters["safe_http_url"] = safe_http_url

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if start_coordinator:
            await coord.start()
        try:
            yield
        finally:
            if start_coordinator:
                await coord.stop()

    app = FastAPI(title="atc — Agent Task Coordinator", lifespan=lifespan)
    app.add_middleware(
        WebSecurityMiddleware,
        allowed_hosts=allowed_hosts,
        auth_token=auth_token,
    )
    app.state.db = db
    app.state.coordinator = coord

    if ASSETS_DIR.is_dir():
        app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")

    # --- HTML Pages ---

    @app.get("/", response_class=HTMLResponse)
    async def dashboard(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "index.html",
            {"initial_state": coord.snapshot(include_events=False)},
        )

    @app.get("/analytics", response_class=HTMLResponse)
    async def analytics_page(
        request: Request,
        repo_id: str | None = None,
        model: str | None = None,
        days: str | None = "30",
    ) -> HTMLResponse:
        parsed_repo = _opt_int(repo_id)
        parsed_days = _opt_int(days)
        if parsed_days == 0:
            parsed_days = None
        clean_model = model.strip() if model and model.strip() else None
        return templates.TemplateResponse(
            request,
            "analytics.html",
            {
                "initial_analytics": db.get_analytics(
                    repo_id=parsed_repo, model=clean_model, days=parsed_days
                ),
                "repos": db.list_repos(),
            },
        )

    @app.get("/tasks/{task_id}", response_class=HTMLResponse)
    async def task_detail(request: Request, task_id: int) -> HTMLResponse:
        audit = db.get_task_audit(task_id)
        if not audit:
            raise HTTPException(status_code=404, detail="Task not found")
        return templates.TemplateResponse(
            request,
            "task_detail.html",
            {
                "task": audit["task"],
                "turns": audit["turns"],
                "messages": audit.get("messages", []),
                "audit": audit,
                "escalation": audit.get("escalation"),
                "active_task_id": coord.active_task_id,
                "active_task_ids": coord.active_task_ids,
                "is_task_active": coord.is_task_active(task_id),
            },
        )

    # --- JSON & SSE APIs ---

    @app.get("/api/state")
    async def get_state() -> JSONResponse:
        return JSONResponse(coord.snapshot())

    @app.get("/api/analytics")
    async def get_analytics(
        repo_id: str | None = None,
        model: str | None = None,
        days: str | None = "30",
    ) -> JSONResponse:
        parsed_repo = _opt_int(repo_id)
        parsed_days = _opt_int(days)
        if parsed_days == 0:
            parsed_days = None
        clean_model = model.strip() if model and model.strip() else None
        return JSONResponse(
            db.get_analytics(repo_id=parsed_repo, model=clean_model, days=parsed_days)
        )

    @app.get("/api/analytics/compare")
    async def compare_analytics(
        dimension: str = "window",
        left: str | None = None,
        right: str | None = None,
        repo_id: str | None = None,
        model: str | None = None,
        days: str | None = "30",
    ) -> JSONResponse:
        parsed_repo = _opt_int(repo_id)
        parsed_days = _opt_int(days)
        if parsed_days == 0:
            parsed_days = None
        clean_model = model.strip() if model and model.strip() else None
        try:
            payload = db.compare_analytics(
                dimension=dimension,
                left=left,
                right=right,
                repo_id=parsed_repo,
                model=clean_model,
                days=parsed_days,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(payload)

    @app.get("/api/tasks/{task_id}/audit")
    async def get_task_audit(task_id: int) -> JSONResponse:
        audit = db.get_task_audit(task_id)
        if not audit:
            raise HTTPException(status_code=404, detail="Task not found")
        return JSONResponse(audit)

    @app.get("/api/audit/export")
    async def export_audit(
        format: str = "csv",
        scope: str = "steps",
        repo_id: str | None = None,
        model: str | None = None,
        days: str | None = None,
        task_id: str | None = None,
    ) -> Response:
        if format not in ("csv", "json"):
            raise HTTPException(status_code=400, detail="format must be 'csv' or 'json'")
        if scope not in ("steps", "turns"):
            raise HTTPException(status_code=400, detail="scope must be 'steps' or 'turns'")

        parsed_repo = _opt_int(repo_id)
        parsed_days = _opt_int(days)
        if parsed_days == 0:
            parsed_days = None
        parsed_task = _opt_int(task_id)
        clean_model = model.strip() if model and model.strip() else None

        rows = db.export_audit_rows(
            scope=scope,
            repo_id=parsed_repo,
            model=clean_model,
            days=parsed_days,
            task_id=parsed_task,
        )

        if format == "json":
            return Response(
                content=json.dumps(rows, indent=2) + "\n",
                media_type="application/json",
                headers={"Content-Disposition": f'attachment; filename="atc-audit-{scope}.json"'},
            )

        fields = STEP_EXPORT_FIELDS if scope == "steps" else TURN_EXPORT_FIELDS
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="atc-audit-{scope}.csv"'},
        )

    @app.get("/api/audit/optimization-report")
    async def get_optimization_report(
        repo_id: str | None = None,
        model: str | None = None,
        days: str | None = "30",
        task_id: str | None = None,
        format: str = "markdown",
    ) -> Response:
        if format not in ("markdown", "json"):
            raise HTTPException(status_code=400, detail="format must be 'markdown' or 'json'")

        parsed_repo = _opt_int(repo_id)
        parsed_days = _opt_int(days)
        if parsed_days == 0:
            parsed_days = None
        parsed_task = _opt_int(task_id)
        clean_model = model.strip() if model and model.strip() else None

        report = db.build_optimization_report(
            repo_id=parsed_repo,
            model=clean_model,
            days=parsed_days,
            task_id=parsed_task,
        )
        if report is None:
            raise HTTPException(status_code=404, detail="Task not found")

        if format == "json":
            data = (
                db.get_task_audit(parsed_task)
                if parsed_task is not None
                else db.get_analytics(repo_id=parsed_repo, model=clean_model, days=parsed_days)
            )
            return JSONResponse(
                {
                    "scope": "task" if parsed_task is not None else "analytics",
                    "markdown": report,
                    "data": data,
                }
            )

        return Response(content=report, media_type="text/markdown; charset=utf-8")

    @app.get("/events")
    async def sse_events(request: Request) -> StreamingResponse:
        queue = coord.bus.subscribe()

        async def stream() -> AsyncIterator[str]:
            try:
                init_payload = json.dumps(
                    {"type": "state", "snapshot": coord.snapshot(include_events=False)}
                )
                yield f"data: {init_payload}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"data: {json.dumps(event)}\n\n"
                    except TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                coord.bus.unsubscribe(queue)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/runner/toggle")
    async def toggle_runner(body: ToggleRequest) -> JSONResponse:
        snapshot = await coord.set_runner_enabled(body.enabled)
        return JSONResponse(snapshot)

    @app.post("/api/runner/refresh")
    async def refresh_runner() -> JSONResponse:
        snapshot = await coord.refresh_now()
        return JSONResponse(snapshot)

    @app.post("/api/runner/cancel")
    async def cancel_runner(body: CancelRunnerRequest | None = None) -> JSONResponse:
        cancelled = await coord.cancel_active_task(task_id=body.task_id if body else None)
        return JSONResponse({"cancelled": cancelled, "snapshot": coord.snapshot()})

    @app.post("/api/tasks/{task_id}/cancel")
    async def cancel_task(task_id: int) -> JSONResponse:
        if not db.get_task(task_id):
            raise HTTPException(status_code=404, detail="Task not found")
        cancelled = await coord.cancel_task(task_id)
        return JSONResponse(
            {"cancelled": cancelled, "task_id": task_id, "snapshot": coord.snapshot()}
        )

    @app.post("/api/settings")
    async def update_settings(body: dict[str, Any]) -> JSONResponse:
        cleaned = {str(k): str(v) for k, v in body.items()}
        try:
            if "sandbox_mode" in cleaned:
                cleaned["sandbox_mode"] = validate_sandbox_mode(cleaned["sandbox_mode"])
            if "default_artifact_mode" in cleaned:
                cleaned["default_artifact_mode"] = validate_artifact_mode(
                    cleaned["default_artifact_mode"]
                )
            if "sandbox_network" in cleaned:
                cleaned["sandbox_network"] = validate_sandbox_network(cleaned["sandbox_network"])
            if "sandbox_image" in cleaned:
                cleaned["sandbox_image"] = validate_sandbox_image(cleaned["sandbox_image"])
            if "sandbox_env_allowlist" in cleaned:
                cleaned["sandbox_env_allowlist"] = ",".join(
                    parse_env_allowlist(cleaned["sandbox_env_allowlist"])
                )
            if "auto_cleanup_worktrees" in cleaned:
                raw_cleanup = cleaned["auto_cleanup_worktrees"].strip().lower()
                if raw_cleanup not in ("true", "false"):
                    raise ValueError("auto_cleanup_worktrees must be 'true' or 'false'")
                cleaned["auto_cleanup_worktrees"] = raw_cleanup
            if "worktree_stale_days" in cleaned:
                raw_days = cleaned["worktree_stale_days"].strip()
                if not raw_days.isdigit():
                    raise ValueError("worktree_stale_days must be a non-negative integer")
                cleaned["worktree_stale_days"] = str(int(raw_days))
            if "max_concurrent_tasks" in cleaned:
                raw_conc = cleaned["max_concurrent_tasks"].strip()
                if not raw_conc.isdigit() or int(raw_conc) < 1:
                    raise ValueError("max_concurrent_tasks must be a positive integer (>= 1)")
                cleaned["max_concurrent_tasks"] = str(int(raw_conc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        settings = db.update_settings(cleaned)
        coord._wake_event.set()
        coord._broadcast_state()
        return JSONResponse({"settings": settings, "snapshot": coord.snapshot()})

    @app.post("/api/repos")
    async def add_repo(body: AddRepoRequest) -> JSONResponse:
        provider_names = body.task_providers or [body.task_provider]
        try:
            providers = [coord.task_providers.get(p) for p in provider_names]
            if not providers:
                raise ValueError("At least one task provider is required")
            coord.agents.get(body.agent_provider)
            if body.review_agent_provider:
                coord.agents.get(body.review_agent_provider)
            sandbox_mode = validate_sandbox_mode(body.sandbox_mode, allow_empty=True)
            artifact_mode = validate_artifact_mode(body.artifact_mode, allow_empty=True)
            sandbox_network = validate_sandbox_network(body.sandbox_network, allow_empty=True)
            sandbox_image = validate_sandbox_image(body.sandbox_image, allow_empty=True)
            root = await providers[0].validate_workspace(body.path)
        except (KeyError, ValueError, TaskProviderError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        repo_name = (body.name or root.name).strip() or root.name
        try:
            repo = db.add_repo(
                repo_name,
                str(root),
                enabled=body.enabled,
                task_provider=provider_names[0],
                task_providers=provider_names,
                agent_provider=body.agent_provider,
                review_agent_provider=body.review_agent_provider,
                worker_model=body.worker_model,
                review_model=body.review_model,
                worker_effort=body.worker_effort,
                review_effort=body.review_effort,
                quota_group=body.quota_group,
                artifact_mode=artifact_mode,
                sandbox_mode=sandbox_mode,
                sandbox_network=sandbox_network,
                sandbox_image=sandbox_image,
                queue_label=body.queue_label,
                in_progress_label=body.in_progress_label,
                pr_open_label=body.pr_open_label,
                needs_human_label=body.needs_human_label,
                max_rounds=max(1, body.max_rounds),
                max_open_prs=max(0, body.max_open_prs),
                max_concurrent_tasks=max(1, body.max_concurrent_tasks),
            )
        except sqlite3.IntegrityError as exc:
            raise HTTPException(
                status_code=409, detail=f"Repository already registered: {root}"
            ) from exc

        coord._wake_event.set()
        coord._broadcast_state()
        return JSONResponse({"repo": repo, "snapshot": coord.snapshot()}, status_code=201)

    @app.patch("/api/repos/{repo_id}")
    async def update_repo(repo_id: int, body: UpdateRepoRequest) -> JSONResponse:
        if not db.get_repo(repo_id):
            raise HTTPException(status_code=404, detail="Repository not found")
        try:
            if body.task_providers is not None:
                if not body.task_providers:
                    raise ValueError("At least one task provider is required")
                for p in body.task_providers:
                    coord.task_providers.get(p)
            if body.task_provider is not None:
                coord.task_providers.get(body.task_provider)
            if body.agent_provider is not None:
                coord.agents.get(body.agent_provider)
            if body.review_agent_provider:
                coord.agents.get(body.review_agent_provider)
            sandbox_mode = (
                validate_sandbox_mode(body.sandbox_mode, allow_empty=True)
                if body.sandbox_mode is not None
                else None
            )
            artifact_mode = (
                validate_artifact_mode(body.artifact_mode, allow_empty=True)
                if body.artifact_mode is not None
                else None
            )
            sandbox_network = (
                validate_sandbox_network(body.sandbox_network, allow_empty=True)
                if body.sandbox_network is not None
                else None
            )
            sandbox_image = (
                validate_sandbox_image(body.sandbox_image, allow_empty=True)
                if body.sandbox_image is not None
                else None
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        repo = db.update_repo(
            repo_id,
            name=body.name,
            enabled=body.enabled,
            task_provider=body.task_provider,
            task_providers=body.task_providers,
            agent_provider=body.agent_provider,
            review_agent_provider=body.review_agent_provider,
            worker_model=body.worker_model,
            review_model=body.review_model,
            worker_effort=body.worker_effort,
            review_effort=body.review_effort,
            quota_group=body.quota_group,
            artifact_mode=artifact_mode,
            sandbox_mode=sandbox_mode,
            sandbox_network=sandbox_network,
            sandbox_image=sandbox_image,
            queue_label=body.queue_label,
            in_progress_label=body.in_progress_label,
            pr_open_label=body.pr_open_label,
            needs_human_label=body.needs_human_label,
            max_rounds=max(1, body.max_rounds) if body.max_rounds is not None else None,
            max_open_prs=max(0, body.max_open_prs) if body.max_open_prs is not None else None,
            max_concurrent_tasks=(
                max(1, body.max_concurrent_tasks)
                if body.max_concurrent_tasks is not None
                else None
            ),
        )
        coord._wake_event.set()
        coord._broadcast_state()
        return JSONResponse({"repo": repo, "snapshot": coord.snapshot()})

    @app.delete("/api/repos/{repo_id}")
    async def delete_repo(repo_id: int) -> JSONResponse:
        if not db.delete_repo(repo_id):
            raise HTTPException(status_code=404, detail="Repository not found")
        coord.repo_queues.pop(str(repo_id), None)
        coord._broadcast_state()
        return JSONResponse({"deleted": True, "snapshot": coord.snapshot()})

    @app.post("/api/repos/{repo_id}/init-labels")
    async def init_repo_labels(repo_id: int) -> JSONResponse:
        repo = db.get_repo(repo_id)
        if not repo:
            raise HTTPException(status_code=404, detail="Repository not found")
        tags = {
            repo[field]: spec for field, spec in RUNNER_LABEL_SPECS.items() if repo.get(field)
        }
        try:
            for provider in coord.resolve_task_providers(repo):
                await provider.init_tags(Path(repo["path"]), tags)
        except TaskProviderError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        coord._record_log(
            f"Initialized provider tags for {repo['name']}.",
            update_activity=False,
        )
        return JSONResponse({"ok": True})

    @app.post("/api/repos/{repo_id}/trigger")
    async def trigger_repo_issue(repo_id: int, body: TriggerIssueRequest) -> JSONResponse:
        try:
            task = await coord.trigger_issue(
                repo_id,
                body.issue_number,
                provider_name=body.provider,
                artifact_mode=body.artifact_mode,
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except TaskProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return JSONResponse({"task": task, "snapshot": coord.snapshot()}, status_code=201)

    @app.post("/api/tasks/{task_id}/retry")
    async def retry_task(task_id: int, body: RetryTaskRequest | None = None) -> JSONResponse:
        try:
            task = await coord.retry_task(
                task_id,
                guidance=body.guidance if body else "",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({"task": task, "snapshot": coord.snapshot()})

    @app.post("/api/tasks/{task_id}/done")
    async def mark_task_done(task_id: int, body: MarkDoneRequest | None = None) -> JSONResponse:
        try:
            task = await coord.mark_task_done(
                task_id,
                note=body.note if body else "",
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except CoordinatorConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({"task": task, "snapshot": coord.snapshot()})

    @app.get("/api/tasks/{task_id}/messages")
    async def get_task_messages(task_id: int) -> JSONResponse:
        if not db.get_task(task_id):
            raise HTTPException(status_code=404, detail="Task not found")
        return JSONResponse({"messages": db.list_task_messages(task_id)})

    @app.post("/api/tasks/{task_id}/followup")
    async def followup_task(task_id: int, body: FollowUpRequest) -> JSONResponse:
        try:
            result = await coord.followup_task(
                task_id,
                body.message,
                reverify=body.reverify,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except CoordinatorConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(result)

    @app.post("/api/tasks/{task_id}/input")
    async def submit_task_input(task_id: int, body: TaskInputRequest) -> JSONResponse:
        try:
            task = await coord.submit_task_input(
                task_id,
                answers=body.answers,
                note=body.note,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except CoordinatorConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({"task": task, "snapshot": coord.snapshot()})

    @app.post("/api/tasks/{task_id}/plan-review")
    async def review_task_plan(task_id: int, body: PlanReviewRequest) -> JSONResponse:
        try:
            task = await coord.review_task_plan(
                task_id,
                decision=body.decision,
                feedback=body.feedback,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except CoordinatorConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({"task": task, "snapshot": coord.snapshot()})

    @app.post("/api/tasks/{task_id}/check-ci")
    async def check_task_ci(task_id: int, body: CheckCIRequest | None = None) -> JSONResponse:
        try:
            result = await coord.check_task_ci(
                task_id,
                auto_fix=body.auto_fix if body else False,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except CoordinatorConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except TaskProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return JSONResponse(result)

    @app.post("/api/worktrees/cleanup")
    async def cleanup_worktrees(body: CleanupWorktreesRequest | None = None) -> JSONResponse:
        req = body or CleanupWorktreesRequest()
        try:
            summary = await coord.cleanup_worktrees(
                repo_id=req.repo_id,
                force=req.force,
                dry_run=req.dry_run,
                include_stale=req.include_stale,
                stale_days=req.stale_days,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({"cleanup": summary.to_dict(), "snapshot": coord.snapshot()})

    @app.post("/api/tasks/{task_id}/cleanup-worktree")
    async def cleanup_task_worktree(
        task_id: int, body: CleanupTaskWorktreeRequest | None = None
    ) -> JSONResponse:
        req = body or CleanupTaskWorktreeRequest()
        try:
            result = await coord.cleanup_task_worktree(
                task_id,
                force=req.force,
                dry_run=req.dry_run,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({"cleanup": result.to_dict(), "snapshot": coord.snapshot()})

    return app
