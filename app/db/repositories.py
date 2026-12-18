from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC
from typing import Any
from uuid import UUID

from sqlalchemy import Select, case, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document, DocumentChunk, DriveFile
from app.domain.models import RetrievalHit
from app.rag.filters import RetrievalFilters, identifier_pattern


class ChunkRepository:
    def __init__(self, session: AsyncSession, filters: RetrievalFilters | None = None) -> None:
        self.session = session
        self.filters = filters or RetrievalFilters()

    def _identifier_pattern(self, value: str, *, allow_bare: bool = False) -> str:
        return identifier_pattern(value, allow_bare=allow_bare, postgres=self.session.bind is not None and self.session.bind.dialect.name == "postgresql")

    def _conditions(self) -> list[Any]:
        result: list[Any] = [Document.tenant_id == DocumentChunk.tenant_id, DriveFile.tenant_id == Document.tenant_id, Document.status == "ready", DriveFile.deleted.is_(False),
            DocumentChunk.document_version_id == Document.active_version_id]
        if self.filters.document_types:
            result.append(Document.document_type.in_(self.filters.document_types))
        if self.filters.tax_year is not None:
            result.append(DriveFile.folder_path.regexp_match(rf"(^|[/\\]){self.filters.tax_year}($|[/\\])"))
        if self.filters.folder_path:
            result.append(DriveFile.folder_path.startswith(self.filters.folder_path, autoescape=True))
        if self.filters.account_label:
            result.append(DriveFile.folder_path.contains(self.filters.account_label, autoescape=True))
        if self.filters.unit_id:
            pattern = self._identifier_pattern(self.filters.unit_id)
            path_pattern = self._identifier_pattern(self.filters.unit_id, allow_bare=True)
            result.append(or_(DriveFile.name.regexp_match(path_pattern), DriveFile.folder_path.regexp_match(path_pattern),
                              DocumentChunk.normalized_text.regexp_match(pattern)))
        return result

    async def get_many(self, chunk_ids: Sequence[str], *, tenant_id: UUID) -> list[RetrievalHit]:
        if not chunk_ids:
            return []
        rows = (
            await self.session.execute(
                select(DocumentChunk, Document, DriveFile)
                .join(Document, Document.id == DocumentChunk.document_id)
                .join(DriveFile, DriveFile.id == Document.drive_file_id)
                .where(
                    DocumentChunk.tenant_id == tenant_id,
                    DocumentChunk.active.is_(True),
                    *self._conditions(),
                    DocumentChunk.chunk_id.in_(chunk_ids),
                )
            )
        ).all()
        by_id = {chunk.chunk_id: (chunk, document, drive_file) for chunk, document, drive_file in rows}
        return [
            self._to_hit(*by_id[item], score=0, source="hydrate")
            for item in chunk_ids
            if item in by_id
        ]

    async def search(self, query: str, *, tenant_id: str, top_k: int) -> list[RetrievalHit]:
        tenant_uuid = UUID(tenant_id)
        dialect = self.session.bind.dialect.name if self.session.bind is not None else ""
        if dialect == "postgresql":
            vector = func.to_tsvector("german", DocumentChunk.normalized_text)
            ts_query = func.websearch_to_tsquery("german", query)
            rank = func.ts_rank_cd(vector, ts_query)
            statement: Select[tuple[DocumentChunk, Document, DriveFile, float]] = (
                select(DocumentChunk, Document, DriveFile, rank.label("rank"))
                .join(Document, Document.id == DocumentChunk.document_id)
                .join(DriveFile, DriveFile.id == Document.drive_file_id)
                .where(
                    DocumentChunk.tenant_id == tenant_uuid,
                    DocumentChunk.active.is_(True),
                    *self._conditions(),
                    vector.op("@@")(ts_query),
                )
                .order_by(rank.desc())
                .limit(top_k)
            )
            postgres_rows = (await self.session.execute(statement)).all()
            return [
                self._to_hit(row, document, drive_file, float(rank_value), "lexical")
                for row, document, drive_file, rank_value in postgres_rows
            ]
        terms = [term for term in re.findall(r'"([^"]+)"|([^\s]+)', query) for term in [term[0] or term[1]] if len(term) > 2 and term != "OR"][:64]
        conditions = [DocumentChunk.normalized_text.ilike(f"%{term}%") for term in terms]
        if not conditions:
            return []
        fallback_rows = (
            await self.session.execute(
                select(DocumentChunk, Document, DriveFile)
                .join(Document, Document.id == DocumentChunk.document_id)
                .join(DriveFile, DriveFile.id == Document.drive_file_id)
                .where(
                    DocumentChunk.tenant_id == tenant_uuid,
                    DocumentChunk.active.is_(True),
                    *self._conditions(),
                    or_(*conditions),
                )
                .limit(top_k)
            )
        ).all()
        return [
            self._to_hit(row, document, drive_file, 1.0 / (index + 1), "lexical")
            for index, (row, document, drive_file) in enumerate(fallback_rows)
        ]

    async def search_exact(
        self, identifiers: Sequence[str], *, tenant_id: str, top_k: int
    ) -> list[RetrievalHit]:
        if not identifiers:
            return []
        patterns = [self._identifier_pattern(value) for value in identifiers]
        content_conditions = [or_(DocumentChunk.normalized_text.regexp_match(pattern),
            func.replace(DocumentChunk.normalized_text, " ", "").regexp_match(pattern)) for pattern in patterns]
        patterns = [self._identifier_pattern(value, allow_bare=True) for value in identifiers]
        metadata_conditions = [or_(DriveFile.name.regexp_match(pattern), DriveFile.folder_path.regexp_match(pattern))
                               for pattern in patterns]
        metadata_rank = case((or_(*metadata_conditions), 2.0), else_=1.0)
        rows = (
            await self.session.execute(
                select(DocumentChunk, Document, DriveFile, metadata_rank.label("exact_rank"))
                .join(Document, Document.id == DocumentChunk.document_id)
                .join(DriveFile, DriveFile.id == Document.drive_file_id)
                .where(
                    DocumentChunk.tenant_id == UUID(tenant_id),
                    DocumentChunk.active.is_(True),
                    *self._conditions(),
                    or_(*metadata_conditions, *content_conditions),
                )
                .order_by(metadata_rank.desc(), Document.updated_at.desc())
                .limit(top_k)
            )
        ).all()
        return [
            self._to_hit(row, document, drive_file, float(exact_rank), "exact")
            for row, document, drive_file, exact_rank in rows
        ]

    @staticmethod
    def _to_hit(
        row: DocumentChunk,
        document: Document,
        drive_file: DriveFile,
        score: float,
        source: str,
    ) -> RetrievalHit:
        processing_warning = str(row.metadata_json.get("processing_warning") or "")
        checksum = getattr(drive_file, "checksum", None)
        modified = getattr(drive_file, "drive_modified_time", None)
        current_modified = (modified if modified.tzinfo else modified.replace(tzinfo=UTC)).timestamp() if modified else None
        stale = (row.metadata_json.get("source_checksum") is not None and row.metadata_json.get("source_checksum") != checksum) or (
            row.metadata_json.get("source_modified") is not None and row.metadata_json.get("source_modified") != current_modified)
        if stale:
            processing_warning += " Используется предыдущая успешно обработанная версия; новая редакция источника ещё не готова."
        return RetrievalHit(
            chunk_id=row.chunk_id,
            score=score,
            source=source,
            text=row.original_text,
            metadata={
                **row.metadata_json,
                "processing_warning": processing_warning,
                "document_id": str(row.document_id),
                "document_type": document.document_type,
                "file_name": drive_file.name,
                "drive_file_id": drive_file.drive_file_id,
                "folder_path": drive_file.folder_path,
                "drive_url": drive_file.web_url,
                "page": row.page,
                "sheet": row.sheet,
                "row_from": getattr(row, "row_from", None), "row_to": getattr(row, "row_to", None),
                "section": getattr(row, "section", None),
                "document_version_id": str(getattr(row, "document_version_id", "")),
                "content_hash": getattr(row, "content_hash", ""),
            },
        )
