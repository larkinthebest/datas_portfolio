from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from uuid import UUID

from fastapi import Header, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.exceptions import AccessDeniedError
from app.core.security import Role, require_permission, verify_api_key
from app.db.models import Tenant


@dataclass(frozen=True)
class Principal:
    tenant_id: UUID | None
    role: Role


async def require_api_key(request: Request, x_api_key: str = Header(default="")) -> None:
    settings = request.app.state.settings
    for client in settings.api_clients:
        if verify_api_key(x_api_key, client.key.get_secret_value()):
            request.state.principal = Principal(client.tenant_id, Role(client.role))
            return
    if verify_api_key(x_api_key, settings.api_key.get_secret_value()):
        request.state.principal = Principal(settings.api_tenant_id or settings.telegram_default_tenant_id, Role.ADMIN)
        return
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


async def authorize(request: Request, session: AsyncSession, tenant_id: UUID | None, permission: str) -> UUID:
    principal: Principal = request.state.principal
    try:
        require_permission(principal.role, permission)
    except AccessDeniedError as exc:
        raise HTTPException(status_code=403, detail="Permission denied") from exc
    allowed_tenant = principal.tenant_id
    if allowed_tenant is None:
        allowed_tenant = await session.scalar(select(Tenant.id).where(Tenant.name == "default", Tenant.status == "active"))
    if allowed_tenant is None:
        raise HTTPException(status_code=503, detail="Configure API_TENANT_ID and initialize the tenant")
    if tenant_id is not None and tenant_id != allowed_tenant:
        raise HTTPException(status_code=403, detail="Tenant access denied")
    if not await session.scalar(select(Tenant.id).where(Tenant.id == allowed_tenant, Tenant.status == "active")):
        raise HTTPException(status_code=403, detail="Tenant is inactive or missing")
    return allowed_tenant


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    async with factory() as session:
        yield session
