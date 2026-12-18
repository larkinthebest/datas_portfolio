from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field

from app.rag.filters import RetrievalFilters


class SyncRequest(BaseModel):
    data_source_id: UUID | None = None
    ocr: bool = False
    tenant_id: UUID
    full: bool = False
    dry_run: bool = True
    confirmed: bool = False
    page_token: str | None = None
    limit: int | None = Field(default=20, ge=1, le=10000)


class SearchRequest(BaseModel):
    tenant_id: UUID
    query: str = Field(min_length=2, max_length=2000)
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)


class AskRequest(BaseModel):
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)
    tenant_id: UUID
    query: str = Field(min_length=2, max_length=2000)
