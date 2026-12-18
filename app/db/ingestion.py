from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from uuid import NAMESPACE_URL, UUID, uuid5

from sqlalchemy import case, delete, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import (
    BankAccount,
    BankTransaction,
    DataSource,
    Document,
    DocumentChunk,
    DocumentPage,
    DocumentVersion,
    DriveFile,
)
from app.db.models.documents import VectorCleanup
from app.domain.german import normalize_german_text, parse_account_folder
from app.domain.models import BankTransaction as DomainBankTransaction
from app.domain.models import DocumentChunk as DomainChunk
from app.domain.models import ParsedDocument, SourceDocument
from app.rag.chunking import CHUNKER_VERSION
from app.services.content_review import ContentReview
from app.services.ingestion import StagedVersion, source_metadata_matches


class SQLAlchemyIngestionStore:
    def __init__(
        self,
        factory: async_sessionmaker[AsyncSession],
        *,
        data_source_id: UUID,
    ) -> None:
        self.factory = factory
        self.data_source_id = data_source_id
        self._locks: dict[str, asyncio.Lock] = {}
        self._review_snapshots: dict[UUID, dict[str, object]] = {}

    async def content_review(self, *, tenant_id: UUID, source_id: str) -> ContentReview | None:
        # One source-scoped snapshot per sync. A new sync reloads reviewed decisions.
        if tenant_id not in self._review_snapshots:
            async with self.factory() as session:
                config = await session.scalar(select(DataSource.config).where(
                    DataSource.id == self.data_source_id, DataSource.tenant_id == tenant_id,
                    DataSource.enabled.is_(True)))
            reviews = (config or {}).get("document_reviews", {})
            if not isinstance(reviews, dict):
                raise ValueError("Source document_reviews must be a mapping")
            self._review_snapshots[tenant_id] = reviews
        raw = self._review_snapshots[tenant_id].get(source_id)
        return ContentReview.model_validate(raw) if raw is not None else None

    async def cached_ocr_pages(self, *, tenant_id: UUID, source_id: str,
                               binary_hash: str, processing_fingerprint: str) -> dict[int, str]:
        async with self.factory() as session:
            rows = (await session.execute(select(DocumentPage.page_number, DocumentPage.original_text)
                .join(DocumentVersion, DocumentVersion.id == DocumentPage.document_version_id)
                .join(Document, Document.id == DocumentVersion.document_id)
                .join(DriveFile, DriveFile.id == Document.drive_file_id)
                .where(DocumentPage.tenant_id == tenant_id, DriveFile.tenant_id == tenant_id,
                       DriveFile.source_id == self.data_source_id, DriveFile.drive_file_id == source_id,
                       DriveFile.deleted.is_(False), DocumentVersion.sha256 == binary_hash,
                       DocumentVersion.processing_fingerprint == processing_fingerprint,
                       DocumentPage.has_text_layer.is_(False))
                .order_by(DocumentVersion.created_at.desc()))).all()
        result: dict[int, str] = {}
        for number, value in rows:
            if value.strip():
                result.setdefault(number, value)
        return result

    @asynccontextmanager
    async def document_lock(self, tenant_id: UUID, source_id: str) -> AsyncIterator[None]:
        key = f"{tenant_id}:{source_id}"
        async with self._locks.setdefault(key, asyncio.Lock()):
            async with self.factory() as session, session.begin():
                if session.bind is not None and session.bind.dialect.name == "postgresql":
                    lock_id = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big", signed=True)
                    await session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": lock_id})
                yield

    async def cleanup_sources(self, tenant_id: UUID) -> list[str]:
        async with self.factory() as session:
            return list((await session.scalars(select(DriveFile.drive_file_id).join(Document,
                Document.drive_file_id == DriveFile.id).join(VectorCleanup, VectorCleanup.document_id == Document.id)
                .where(VectorCleanup.tenant_id == tenant_id, DriveFile.source_id == self.data_source_id).distinct())).all())

    async def pending_cleanup(self, tenant_id: UUID, source_id: str) -> list[str]:
        async with self.factory() as session:
            return [str(value) for value in (await session.scalars(
                select(VectorCleanup.version_id).join(Document, Document.id == VectorCleanup.document_id)
                .join(DriveFile, DriveFile.id == Document.drive_file_id)
                .where(VectorCleanup.tenant_id == tenant_id, DriveFile.drive_file_id == source_id)
            )).all()]

    async def complete_cleanup(self, tenant_id: UUID, version_id: str) -> None:
        async with self.factory() as session, session.begin():
            await session.execute(delete(VectorCleanup).where(
                VectorCleanup.tenant_id == tenant_id, VectorCleanup.version_id == UUID(version_id)))

    @staticmethod
    async def _enqueue_cleanup(session: AsyncSession, document: Document, version_id: UUID) -> None:
        existing = await session.scalar(select(VectorCleanup.id).where(
            VectorCleanup.tenant_id == document.tenant_id, VectorCleanup.version_id == version_id))
        if existing is None:
            session.add(VectorCleanup(tenant_id=document.tenant_id, document_id=document.id, version_id=version_id))


    async def missing_sources(self, tenant_id: UUID, seen: set[str]) -> list[str]:
        async with self.factory() as session:
            ids = (await session.scalars(select(DriveFile.drive_file_id).where(
                DriveFile.tenant_id == tenant_id, DriveFile.source_id == self.data_source_id,
                DriveFile.deleted.is_(False)))).all()
            return [item for item in ids if item not in seen]

    async def is_source_current(
        self,
        *,
        tenant_id: UUID,
        source: SourceDocument,
        parser_version: str,
        embedding_model: str,
        embedding_dimension: int,
        processing_fingerprint: str | None = None,
    ) -> bool:
        async with self.factory() as session:
            row = (
                await session.execute(
                    select(DriveFile, Document, DocumentVersion)
                    .join(Document, Document.drive_file_id == DriveFile.id)
                    .join(DocumentVersion, DocumentVersion.id == Document.active_version_id)
                    .where(
                        DriveFile.tenant_id == tenant_id,
                        DriveFile.source_id == self.data_source_id,
                        DriveFile.drive_file_id == source.source_id,
                        DriveFile.deleted.is_(False),
                        Document.tenant_id == tenant_id,
                        Document.status == "ready",
                        DocumentVersion.tenant_id == tenant_id,
                        DocumentVersion.status == "ready",
                        DocumentVersion.parser_version == parser_version,
                        DocumentVersion.ready_at >= DriveFile.updated_at,
                    )
                )
            ).first()
            if row is None:
                return False
            drive_file, _document, version = row
            if processing_fingerprint is not None and version.processing_fingerprint != processing_fingerprint:
                return False
            previous = SourceDocument(
                source_id=drive_file.drive_file_id,
                name=drive_file.name,
                mime_type=drive_file.mime_type,
                folder_path=drive_file.folder_path,
                checksum=drive_file.checksum,
                modified_time=drive_file.drive_modified_time,
                size=drive_file.size,
                web_url=drive_file.web_url,
            )
            if not source_metadata_matches(previous, source):
                return False
            # A failed newer revision may have updated Drive metadata while the
            # older active version stays ready. Never treat that as a completed sync.
            if source.checksum and version.drive_revision != source.checksum:
                return False
            # ready alone is insufficient: do not hide empty/broken indexed records.
            chunks = (
                await session.execute(
                    select(
                        DocumentChunk.embedding_model,
                        DocumentChunk.embedding_dimension,
                        DocumentChunk.chunker_version,
                        DocumentChunk.active,
                    ).where(
                        DocumentChunk.tenant_id == tenant_id,
                        DocumentChunk.document_version_id == version.id,
                    )
                )
            ).all()
            return bool(chunks) and all(
                chunk.active
                and chunk.embedding_model == embedding_model
                and chunk.embedding_dimension == embedding_dimension
                and chunk.chunker_version == CHUNKER_VERSION
                for chunk in chunks
            )

    async def find_duplicate(
        self, *, tenant_id: UUID, source_id: str, binary_hash: str, text_hash: str
    ) -> tuple[UUID, str] | None:
        async with self.factory() as session:
            statement = (
                select(DocumentVersion.document_id, DocumentVersion.sha256)
                .join(Document, Document.id == DocumentVersion.document_id)
                .join(DriveFile, DriveFile.id == Document.drive_file_id)
                .where(
                    DocumentVersion.tenant_id == tenant_id,
                    DriveFile.drive_file_id != source_id,
                    DocumentVersion.status == "ready",
                    Document.active_version_id == DocumentVersion.id,
                    Document.duplicate_of_id.is_(None),
                    Document.status == "ready", DriveFile.deleted.is_(False),
                    or_(DocumentVersion.sha256 == binary_hash, DocumentVersion.text_hash == text_hash),
                )
                .order_by(case((DocumentVersion.sha256 == binary_hash, 0), else_=1), Document.created_at, Document.id).limit(1)
            )
            result = (await session.execute(statement)).first()
            if result:
                return result[0], "exact_duplicate" if result[1] == binary_hash else "content_duplicate"
        return None

    async def stage(
        self,
        *,
        tenant_id: UUID,
        source: SourceDocument,
        document_id: UUID,
        document_type: str,
        parsed: ParsedDocument,
        chunks: list[DomainChunk],
        transactions: list[DomainBankTransaction],
        binary_hash: str,
        text_hash: str,
        embedding_model: str,
        embedding_dimension: int,
        duplicate: tuple[UUID, str] | None = None,
        processing_fingerprint: str = "",
    ) -> StagedVersion:
        version_uuid = uuid5(NAMESPACE_URL, f"{document_id}:{binary_hash}" + (f":{text_hash}:{processing_fingerprint}" if processing_fingerprint else ""))
        async with self.factory() as session, session.begin():
            drive_file = await session.scalar(
                select(DriveFile).where(
                    DriveFile.tenant_id == tenant_id,
                    DriveFile.drive_file_id == source.source_id,
                )
            )
            if drive_file is None:
                drive_file = DriveFile(
                    tenant_id=tenant_id,
                    source_id=self.data_source_id,
                    drive_file_id=source.source_id,
                    name=source.name,
                    mime_type=source.mime_type,
                    folder_path=source.folder_path,
                )
                session.add(drive_file)
                await session.flush()
            drive_file.name = source.name
            drive_file.mime_type = source.mime_type
            drive_file.folder_path = source.folder_path
            drive_file.web_url = source.web_url
            drive_file.drive_modified_time = source.modified_time
            drive_file.size = source.size
            drive_file.checksum = source.checksum
            drive_file.deleted = False
            document = await session.get(Document, document_id)
            if document is None:
                document = Document(
                    id=document_id,
                    tenant_id=tenant_id,
                    drive_file_id=drive_file.id,
                    status="pending",
                    document_type=document_type,
                )
                session.add(document)
                await session.flush()
            previous = str(document.active_version_id) if document.active_version_id else None
            document.document_type = document_type
            if duplicate:
                document.duplicate_of_id, document.duplicate_kind = duplicate
            else:
                # A file that is the canonical copy must not keep a stale duplicate
                # link from an earlier, non-deterministic duplicate lookup.
                document.duplicate_of_id = None
                document.duplicate_kind = None
            if document.active_version_id is not None and document.status == "ready":
                active_version = await session.get(DocumentVersion, document.active_version_id)
                if (
                    active_version is not None
                    and active_version.status == "ready"
                    and active_version.text_hash == text_hash
                    and active_version.parser_version == parsed.parser_version
                    and active_version.processing_fingerprint == processing_fingerprint
                ):
                    stored_chunks = (await session.scalars(select(DocumentChunk).where(
                        DocumentChunk.document_version_id == active_version.id))).all()
                    compatible = bool(stored_chunks) and all(
                        item.active and item.embedding_model == embedding_model
                        and item.embedding_dimension == embedding_dimension for item in stored_chunks)
                    if compatible:
                        for item in stored_chunks:
                            item.metadata_json = {**item.metadata_json, "source_checksum": source.checksum,
                                "source_modified": source.modified_time.timestamp() if source.modified_time else None}
                        active_version.drive_revision = source.checksum or binary_hash
                        active_version.source_metadata = source.model_dump(mode="json")
                        await session.flush()
                        active_version.ready_at = datetime.now(UTC)
                        return StagedVersion(document_id, str(active_version.id), previous, unchanged=True)
            existing_version = await session.get(DocumentVersion, version_uuid)
            if existing_version is not None and existing_version.status == "ready":
                # A restored or incompatible old version is built independently; old active data stays usable.
                version_uuid = uuid5(NAMESPACE_URL, f"{version_uuid}:rebuild:{datetime.now(UTC).isoformat()}")
                existing_version = None
            if existing_version is not None:
                # A retry of the same Drive revision (most commonly with OCR enabled)
                # has the same deterministic version UUID. Replace the failed/staged
                # payload so the recognized text and chunks are actually persisted.
                for model in (DocumentPage, DocumentChunk, BankTransaction):
                    await session.execute(
                        delete(model).where(model.document_version_id == version_uuid)
                    )
                existing_version.drive_revision = source.checksum or binary_hash
                existing_version.sha256 = binary_hash
                existing_version.text_hash = text_hash
                existing_version.parser_version = parsed.parser_version
                existing_version.status = "pending"
                existing_version.original_text = parsed.original_text
                existing_version.normalized_text = parsed.normalized_text
                existing_version.ready_at = None
                existing_version.processing_fingerprint = processing_fingerprint
                existing_version.source_metadata = source.model_dump(mode="json")
                existing_version.warnings = parsed.warnings
                existing_version.error = None
            else:
                version = DocumentVersion(
                    id=version_uuid,
                    tenant_id=tenant_id,
                    document_id=document_id,
                    drive_revision=source.checksum or binary_hash,
                    sha256=binary_hash,
                    text_hash=text_hash,
                    parser_version=parsed.parser_version,
                    status="pending",
                    original_text=parsed.original_text,
                    normalized_text=parsed.normalized_text,
                    processing_fingerprint=processing_fingerprint,
                    source_metadata=source.model_dump(mode="json"), warnings=parsed.warnings,
                )
                session.add(version)
            # Persist the parent row before adding pages, chunks, and transactions.
            # These models only carry FK identifiers (no ORM relationships), so an
            # explicit flush keeps PostgreSQL insert ordering deterministic.
            await session.flush()
            for page in parsed.pages:
                session.add(
                    DocumentPage(
                        tenant_id=tenant_id,
                        document_version_id=version_uuid,
                        page_number=page.page_number,
                        original_text=page.text,
                        normalized_text=normalize_german_text(page.text),
                        has_text_layer=page.has_text_layer,
                    )
                )
            for chunk in chunks:
                original_chunk_id = chunk.chunk_id
                session.add(
                    DocumentChunk(
                        tenant_id=tenant_id,
                        chunk_id=str(uuid5(version_uuid, original_chunk_id)),
                        document_id=document_id,
                        document_version_id=version_uuid,
                        chunk_index=chunk.chunk_index,
                        original_text=chunk.text,
                        normalized_text=normalize_german_text(chunk.text),
                        content_hash=chunk.content_hash,
                        page=chunk.page,
                        sheet=chunk.sheet,
                        row_from=chunk.row_from,
                        row_to=chunk.row_to,
                        section=chunk.section,
                        parser_version=chunk.parser_version,
                        chunker_version=chunk.chunker_version,
                        embedding_model=embedding_model,
                        embedding_dimension=embedding_dimension,
                        active=False,
                        metadata_json=chunk.metadata,
                    )
                )
                chunk.chunk_id = str(uuid5(version_uuid, original_chunk_id))
            if transactions:
                folder = parse_account_folder(source.folder_path)
                account = await session.scalar(
                    select(BankAccount).where(
                        BankAccount.tenant_id == tenant_id,
                        BankAccount.account_code == folder.account_code,
                        BankAccount.label == (folder.account_label or "Unknown account"),
                    )
                )
                if account is None:
                    account = BankAccount(
                        tenant_id=tenant_id,
                        label=folder.account_label or "Unknown account",
                        account_code=folder.account_code,
                        account_role=folder.account_role,
                        currency=folder.expected_currency or transactions[0].currency,
                        folder_path=source.folder_path,
                    )
                    session.add(account)
                    await session.flush()
                for transaction in transactions:
                    session.add(
                        BankTransaction(
                            tenant_id=tenant_id,
                            account_id=account.id,
                            statement_document_id=document_id,
                            document_version_id=version_uuid,
                            active=False,
                            statement_page=transaction.statement_page,
                            booking_date=transaction.booking_date,
                            value_date=transaction.value_date,
                            amount=transaction.amount,
                            currency=transaction.currency,
                            direction=transaction.direction.value,
                            counterparty=transaction.counterparty,
                            iban=transaction.iban,
                            bic=transaction.bic,
                            reference=transaction.reference,
                            booking_text=transaction.booking_text,
                            end_to_end_reference=transaction.end_to_end_reference,
                            mandate_reference=transaction.mandate_reference,
                            creditor_id=transaction.creditor_id,
                            raw_text=transaction.raw_text,
                            extraction_confidence=transaction.extraction_confidence,
                        )
                    )
        return StagedVersion(document_id, str(version_uuid), previous)

    async def activate(self, staged: StagedVersion) -> None:
        version_id = UUID(staged.version_id)
        async with self.factory() as session, session.begin():
            document = await session.scalar(select(Document).where(Document.id == staged.document_id).with_for_update())
            if document is None:
                raise ValueError("Document no longer exists")
            # Serialize activation and remove ALL other active versions, not the stale staged pointer.
            previous = document.active_version_id
            if previous and previous != version_id:
                await self._enqueue_cleanup(session, document, previous)
            await session.execute(update(DocumentChunk).where(
                DocumentChunk.document_id == document.id, DocumentChunk.document_version_id != version_id).values(active=False))
            await session.execute(update(BankTransaction).where(
                BankTransaction.statement_document_id == document.id, BankTransaction.document_version_id != version_id).values(active=False))
            await session.execute(
                update(DocumentChunk)
                .where(DocumentChunk.document_version_id == version_id)
                .values(active=True)
            )
            await session.execute(
                update(BankTransaction)
                .where(BankTransaction.document_version_id == version_id)
                .values(active=True)
            )
            await session.execute(
                update(DocumentVersion)
                .where(DocumentVersion.id == version_id)
                .values(status="ready", ready_at=datetime.now(UTC))
            )
            await session.execute(
                update(Document)
                .where(Document.id == staged.document_id)
                .values(status="ready", active_version_id=version_id)
            )

    async def fail(self, staged: StagedVersion, *, status: str, error: str) -> None:
        async with self.factory() as session, session.begin():
            await session.execute(
                update(DocumentVersion)
                .where(DocumentVersion.id == UUID(staged.version_id))
                .values(status=status, error=error[:4000])
            )
            document = await session.get(Document, staged.document_id)
            if document is not None and document.active_version_id != UUID(staged.version_id):
                await self._enqueue_cleanup(session, document, UUID(staged.version_id))
            if staged.previous_version_id is None:
                await session.execute(
                    update(Document).where(Document.id == staged.document_id).values(status=status)
                )

    async def retire_rejected_ocr(self, staged: StagedVersion) -> None:
        """Quarantine explicitly rejected OCR, retaining old versions for recovery."""
        async with self.factory() as session, session.begin():
            document = await session.scalar(select(Document).where(
                Document.id == staged.document_id).with_for_update())
            if document is None or not document.active_version_id:
                return
            if str(document.active_version_id) != staged.previous_version_id:
                return
            previous = document.active_version_id
            await self._enqueue_cleanup(session, document, previous)
            await session.execute(update(DocumentChunk).where(
                DocumentChunk.document_id == document.id).values(active=False))
            await session.execute(update(BankTransaction).where(
                BankTransaction.statement_document_id == document.id).values(active=False))
            document.active_version_id = None
            document.status = "requires_ocr"

    async def mark_deleted(self, *, tenant_id: UUID, source_id: str) -> str | None:
        async with self.factory() as session, session.begin():
            drive_file = await session.scalar(
                select(DriveFile).where(
                    DriveFile.tenant_id == tenant_id,
                    DriveFile.drive_file_id == source_id,
                )
            )
            if drive_file is None:
                return None
            document = await session.scalar(
                select(Document).where(
                    Document.tenant_id == tenant_id,
                    Document.drive_file_id == drive_file.id,
                )
            )
            drive_file.deleted = True
            if document is None:
                return None
            document.status = "deleted"
            await session.execute(update(Document).where(Document.duplicate_of_id == document.id).values(
                duplicate_of_id=None, duplicate_kind=None))
            version_id = document.active_version_id
            if version_id is not None:
                await self._enqueue_cleanup(session, document, version_id)
                await session.execute(
                    update(DocumentChunk)
                    .where(DocumentChunk.document_version_id == version_id)
                    .values(active=False)
                )
                await session.execute(
                    update(BankTransaction)
                    .where(BankTransaction.document_version_id == version_id)
                    .values(active=False)
                )
            return str(version_id) if version_id else None
