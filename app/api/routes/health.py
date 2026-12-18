from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.asyncio import Redis
from sqlalchemy import text

router = APIRouter()


@router.get("/health", summary="Liveness probe")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready", summary="Dependency readiness probe")
async def ready(request: Request, response: Response) -> dict[str, object]:
    checks: dict[str, str] = {}
    try:
        async with request.app.state.session_factory() as session:
            version = await asyncio.wait_for(session.scalar(text("SELECT version_num FROM alembic_version")), 3)
        checks["database"] = "ok" if version == "20260905_0002" else "migration_required"
    except Exception as exc:
        checks["database"] = f"error: {type(exc).__name__}"
    settings = request.app.state.settings
    try:
        async with Redis.from_url(settings.redis_url, socket_connect_timeout=2, socket_timeout=2) as redis:
            await asyncio.wait_for(redis.ping(), 3)
        checks["redis"] = "ok"
    except Exception as exc:
        checks["redis"] = f"error: {type(exc).__name__}"
    semantic = getattr(request.app.state, "semantic_retriever", None)
    checks["pinecone"] = "disabled"
    if semantic is not None:
        try:
            await asyncio.wait_for(semantic.vector_store.validate_dimension(), 5)
            checks["pinecone"] = "ok"
        except Exception as exc:
            checks["pinecone"] = f"degraded: {type(exc).__name__}"
    checks["google_drive_configuration"] = "present_unprobed" if settings.google_drive_root_folder_id else "missing"
    checks["embedding_provider"] = settings.embedding_provider
    checks["gemini"] = (
        "disabled"
        if not settings.ai_external_processing_enabled
        else "configured"
        if settings.gemini_api_key.get_secret_value()
        else "missing"
    )
    healthy = checks["database"] == "ok" and checks["redis"] == "ok"
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "ready" if healthy else "not_ready", "checks": checks}


@router.get("/metrics", summary="Prometheus metrics", response_class=Response)
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
