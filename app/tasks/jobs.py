from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.cli import _bootstrap, _sync
from app.core.config import Settings, get_settings
from app.db.models import DataSource, SyncJob, Tenant
from app.db.session import create_engine, create_session_factory
from app.tasks.celery_app import celery_app


async def enqueue_sync(factory: async_sessionmaker[AsyncSession], settings: Settings,
                       payload: dict[str, Any]) -> str:
    tenant_id = UUID(str(payload["tenant_id"]))
    source_id = UUID(str(payload["data_source_id"])) if payload.get("data_source_id") else None
    if source_id:
        async with factory() as session:
            source = await session.get(DataSource, source_id)
            if source is None or source.tenant_id != tenant_id or not source.enabled:
                raise ValueError("Data source access denied")
            settings = settings.model_copy(update={"google_drive_root_folder_id": source.config["root_folder_id"]})
    _, source_id = await _bootstrap(factory, settings, tenant_id=tenant_id, data_source_id=source_id)
    job_id = uuid4()
    async with factory() as session, session.begin():
        await session.scalar(select(DataSource).where(DataSource.id == source_id).with_for_update())
        await session.execute(update(SyncJob).where(SyncJob.data_source_id == source_id,
            SyncJob.status.in_(["queued", "running", "retrying"]),
            SyncJob.updated_at < datetime.now(UTC) - timedelta(minutes=10)).values(
                status="abandoned", error="Worker lease expired; safe to submit a new job"))
        running = await session.scalar(select(SyncJob.id).where(SyncJob.data_source_id == source_id,
            SyncJob.status.in_(["queued", "running", "retrying"])))
        if running:
            return str(running)
        session.add(SyncJob(id=job_id, tenant_id=tenant_id, data_source_id=source_id,
            mode="full" if payload.get("full") else "incremental" if payload.get("page_token") else "sample",
            dry_run=payload.get("dry_run", True), status="queued"))
    task_payload = {**payload, "job_id": str(job_id), "data_source_id": str(source_id)}
    try:
        await asyncio.to_thread(run_sync.apply_async, args=[task_payload], task_id=str(job_id),
            queue="ocr" if payload.get("ocr") or settings.ocr_enabled else "celery")
    except Exception as exc:
        async with factory() as session, session.begin():
            job = await session.get(SyncJob, job_id)
            if job:
                job.status, job.error = "failed", "Unable to submit job to broker"
        raise RuntimeError(f"Unable to queue sync job {job_id}") from exc
    return str(job_id)


async def _run_sync(payload: dict[str, Any]) -> dict[str, Any]:
    settings = get_settings()
    tenant_id = UUID(str(payload["tenant_id"]))
    engine = create_engine(settings.sqlalchemy_url)
    factory = create_session_factory(engine)
    job_id = UUID(str(payload["job_id"])) if payload.get("job_id") else None
    source_id = UUID(str(payload["data_source_id"])) if payload.get("data_source_id") else None
    result: dict[str, Any] = {}
    stop = asyncio.Event()
    async def heartbeat() -> None:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), 10)
                break
            except TimeoutError:
                pass
            if job_id:
                async with factory() as session, session.begin():
                    await session.execute(update(SyncJob).where(SyncJob.id == job_id, SyncJob.status == "running")
                        .values(updated_at=datetime.now(UTC), counters={key: value for key, value in result.items() if isinstance(value, int)}))
    heartbeat_task: asyncio.Task[None] | None = None
    try:
        async with factory() as session, session.begin():
            if source_id:
                source = await session.get(DataSource, source_id)
                if source is None or source.tenant_id != tenant_id or not source.enabled:
                    raise ValueError("Data source access denied")
                settings = settings.model_copy(update={"google_drive_root_folder_id": str(source.config["root_folder_id"])})
            if job_id:
                job = await session.get(SyncJob, job_id)
                if job is None or job.tenant_id != tenant_id:
                    raise ValueError("Unknown tenant job")
                if job.status in {"completed", "completed_with_warnings", "abandoned"}:
                    return {"status": job.status, **job.counters}
                job.status, job.started_at, job.error = "running", datetime.now(UTC), None
        heartbeat_task = asyncio.create_task(heartbeat())
        exit_code = await _sync(settings, limit=int(payload.get("limit") or 20),
            full=bool(payload.get("full", False)), commit=not payload.get("dry_run", True),
            confirm=bool(payload.get("confirmed", False)), page_token=payload.get("page_token"),
            tenant_id=tenant_id, data_source_id=source_id, result=result,
            ocr_enabled=bool(payload.get("ocr") or settings.ocr_enabled))
        result["status"] = "completed" if exit_code == 0 else "completed_with_warnings"
        if job_id:
            async with factory() as session, session.begin():
                job = await session.get(SyncJob, job_id)
                if job:
                    job.status = result["status"]
                    job.counters = {key: value for key, value in result.items() if isinstance(value, int)}
                    job.error = "; ".join(result.get("errors", []))[:4000] or None
                    job.changes_page_token = result.get("changes_page_token")
                    job.completed_at = datetime.now(UTC)
        return result
    except Exception as exc:
        if job_id:
            async with factory() as session, session.begin():
                job = await session.get(SyncJob, job_id)
                if job:
                    job.status = "failed"
                    job.error = f"{type(exc).__name__}: synchronization failed; inspect worker diagnostics"
                    job.completed_at = datetime.now(UTC)
        raise
    finally:
        stop.set()
        if heartbeat_task:
            await asyncio.gather(heartbeat_task, return_exceptions=True)
        await engine.dispose()


@celery_app.task(bind=True, autoretry_for=(ConnectionError, TimeoutError), retry_backoff=True, max_retries=5)  # type: ignore[untyped-decorator]
def run_sync(self: Any, payload: dict[str, Any]) -> dict[str, Any]:
    if not payload.get("dry_run", True) and not payload.get("confirmed", False):
        raise ValueError("A non-dry-run sync requires confirmed=true")
    return asyncio.run(_run_sync(payload))


async def _schedule() -> int:
    settings = get_settings()
    if not settings.scheduled_sync_enabled:
        return 0
    engine = create_engine(settings.sqlalchemy_url)
    factory = create_session_factory(engine)
    try:
        async with factory() as session:
            sources = (await session.scalars(select(DataSource).join(Tenant, Tenant.id == DataSource.tenant_id)
                .where(DataSource.enabled.is_(True), Tenant.status == "active",
                       DataSource.changes_page_token.is_not(None)))).all()
        for source in sources:
            await enqueue_sync(factory, settings, {"tenant_id": str(source.tenant_id),
                "data_source_id": str(source.id), "page_token": source.changes_page_token,
                "dry_run": False, "confirmed": True, "ocr": settings.ocr_enabled})
        return len(sources)
    finally:
        await engine.dispose()


@celery_app.task  # type: ignore[untyped-decorator]
def schedule_sync() -> int:
    return asyncio.run(_schedule())
