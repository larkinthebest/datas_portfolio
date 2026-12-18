from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from time import perf_counter
from typing import Any, Protocol
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import structlog

from app.core.telemetry import (
    CHUNKS_CREATED,
    DOCUMENTS_FAILED,
    DOCUMENTS_PROCESSED,
    DOCUMENTS_REQUIRING_OCR,
    EMBEDDINGS_CREATED,
    PINECONE_UPSERTS,
)
from app.domain.banking import GermanBankStatementParser
from app.domain.german import parse_account_folder
from app.domain.models import (
    BankTransaction,
    DocumentChunk,
    ParsedDocument,
    ProcessingStatus,
    SourceDocument,
)
from app.integrations.embeddings import EmbeddingProvider, provider_signature
from app.integrations.google_drive import DocumentSource
from app.integrations.pinecone import build_vector_metadata
from app.parsers.pdf import PdfParser
from app.parsers.registry import ParserRegistry
from app.parsers.sanitize import sanitize_extracted_text
from app.rag.chunking import CHUNKER_VERSION, DocumentChunker
from app.services.audit import AuditSink, NullAuditSink
from app.services.classification import classify_document
from app.services.fingerprint import fingerprint
from app.services.hashing import binary_sha256, normalized_text_sha256

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class StagedVersion:
    document_id: UUID
    version_id: str
    previous_version_id: str | None
    unchanged: bool = False


class IngestionStore(Protocol):
    def document_lock(self, tenant_id: UUID, source_id: str) -> AbstractAsyncContextManager[None]: ...
    async def cleanup_sources(self, tenant_id: UUID) -> list[str]: ...
    async def pending_cleanup(self, tenant_id: UUID, source_id: str) -> list[str]: ...
    async def complete_cleanup(self, tenant_id: UUID, version_id: str) -> None: ...
    async def missing_sources(self, tenant_id: UUID, seen: set[str]) -> list[str]: ...

    async def is_source_current(
        self,
        *,
        tenant_id: UUID,
        source: SourceDocument,
        parser_version: str,
        embedding_model: str,
        embedding_dimension: int,
        processing_fingerprint: str | None = None,
    ) -> bool: ...

    async def find_duplicate(
        self, *, tenant_id: UUID, source_id: str, binary_hash: str, text_hash: str
    ) -> tuple[UUID, str] | None: ...

    async def stage(
        self,
        *,
        tenant_id: UUID,
        source: SourceDocument,
        document_id: UUID,
        document_type: str,
        parsed: Any,
        chunks: list[DocumentChunk],
        transactions: list[BankTransaction],
        binary_hash: str,
        text_hash: str,
        embedding_model: str,
        embedding_dimension: int,
        duplicate: tuple[UUID, str] | None = None,
        processing_fingerprint: str = "",
    ) -> StagedVersion: ...

    async def activate(self, staged: StagedVersion) -> None: ...

    async def fail(self, staged: StagedVersion, *, status: str, error: str) -> None: ...

    async def mark_deleted(self, *, tenant_id: UUID, source_id: str) -> str | None: ...


class VectorStore(Protocol):
    async def upsert(
        self,
        vectors: list[tuple[str, list[float], dict[str, Any]]],
        *,
        tenant_id: str,
    ) -> None: ...

    async def delete_version(self, *, tenant_id: str, document_version_id: str) -> None: ...


@dataclass(slots=True)
class SyncCounters:
    discovered: int = 0
    processed: int = 0
    skipped: int = 0
    updated: int = 0
    failed: int = 0
    requires_ocr: int = 0
    vectors_created: int = 0
    errors: list[str] = field(default_factory=list)


_vector_count: ContextVar[int] = ContextVar("ingestion_vector_count", default=0)


class IngestionService:
    def __init__(self, *, source: DocumentSource, parsers: ParserRegistry,
                 chunker: DocumentChunker, embeddings: EmbeddingProvider,
                 vector_store: VectorStore, store: IngestionStore, embedding_model: str,
                 max_file_size_bytes: int = 100 * 1024 * 1024,
                 audit: AuditSink | None = None, concurrency: int = 2, progress: Callable[[SyncCounters], None] | None = None) -> None:
        self.source, self.parsers, self.chunker = source, parsers, chunker
        self.embeddings, self.vector_store, self.store = embeddings, vector_store, store
        self.embedding_model = embedding_model
        self.max_file_size_bytes = max_file_size_bytes
        self.audit = audit or NullAuditSink()
        self.bank_parser = GermanBankStatementParser()
        self.concurrency = max(1, concurrency)
        self.progress = progress

    @property
    def _last_vectors_created(self) -> int:
        return _vector_count.get()

    async def _cleanup(self, tenant_id: UUID, source_id: str) -> None:
        for version in await self.store.pending_cleanup(tenant_id, source_id):
            await self.vector_store.delete_version(tenant_id=str(tenant_id), document_version_id=version)
            await self.store.complete_cleanup(tenant_id, version)

    async def _drain_cleanup(self, tenant_id: UUID, counters: SyncCounters, dry_run: bool) -> None:
        if dry_run:
            return
        for source_id in await self.store.cleanup_sources(tenant_id):
            try:
                async with self.store.document_lock(tenant_id, source_id):
                    await self._cleanup(tenant_id, source_id)
            except Exception as exc:
                counters.failed += 1
                counters.errors.append(f"{source_id}: vector cleanup failed ({type(exc).__name__})")

    @staticmethod
    def _count(counters: SyncCounters, outcome: ProcessingStatus) -> None:
        if outcome == ProcessingStatus.READY:
            counters.processed += 1
            counters.vectors_created += _vector_count.get()
            DOCUMENTS_PROCESSED.inc()
        elif outcome == ProcessingStatus.FAILED:
            counters.failed += 1
            DOCUMENTS_FAILED.inc()
        elif outcome == ProcessingStatus.REQUIRES_OCR:
            counters.requires_ocr += 1
            DOCUMENTS_REQUIRING_OCR.inc()
        else:
            counters.skipped += 1

    async def sync(self, *, tenant_id: UUID, limit: int | None = None, dry_run: bool = True) -> SyncCounters:
        counters = SyncCounters()
        await self._drain_cleanup(tenant_id, counters, dry_run)
        seen: set[str] = set()
        async def process(document: SourceDocument) -> None:
            try:
                outcome = await self.process_document(document, tenant_id=tenant_id, dry_run=dry_run)
                self._count(counters, outcome)
            except Exception as exc:
                counters.failed += 1
                DOCUMENTS_FAILED.inc()
                counters.errors.append(f"{document.source_id}: {type(exc).__name__}: {str(exc)[:300]}")
            finally:
                if self.progress:
                    self.progress(counters)
        # Bounded task window: file inventory and contents cannot accumulate without limit.
        pending: set[asyncio.Task[None]] = set()
        try:
            async for document in self.source.list_documents(limit=limit):
                seen.add(document.source_id)
                counters.discovered += 1
                pending.add(asyncio.create_task(process(document)))
                if len(pending) >= self.concurrency:
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        task.result()
            if pending:
                await asyncio.gather(*pending)
            if limit is None and not dry_run and not counters.failed:
                for source_id in await self.store.missing_sources(tenant_id, seen):
                    async with self.store.document_lock(tenant_id, source_id):
                        await self.store.mark_deleted(tenant_id=tenant_id, source_id=source_id)
                        await self._cleanup(tenant_id, source_id)
            return counters
        finally:
            for task in pending:
                if not task.done():
                    task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    async def sync_changes(self, *, tenant_id: UUID, page_token: str, dry_run: bool = True) -> tuple[SyncCounters, str]:
        counters = SyncCounters()
        await self._drain_cleanup(tenant_id, counters, dry_run)
        changes, next_token = await self.source.get_changes(page_token)
        if getattr(self.source, "rescan_required", False):
            counters = await self.sync(tenant_id=tenant_id, limit=None, dry_run=dry_run)
            return counters, page_token if dry_run or counters.failed or counters.requires_ocr else next_token
        for change in changes:
            counters.discovered += 1
            try:
                if change.removed:
                    if not dry_run:
                        async with self.store.document_lock(tenant_id, change.file_id):
                            await self.store.mark_deleted(tenant_id=tenant_id, source_id=change.file_id)
                            await self._cleanup(tenant_id, change.file_id)
                    counters.updated += 1
                elif change.document is not None:
                    outcome = await self.process_document(change.document, tenant_id=tenant_id, dry_run=dry_run)
                    self._count(counters, outcome)
                    if outcome == ProcessingStatus.READY:
                        counters.updated += 1
            except Exception as exc:
                counters.failed += 1
                counters.errors.append(f"{change.file_id}: {type(exc).__name__}: {str(exc)[:300]}")
            if self.progress:
                self.progress(counters)
        # Replaying successfully processed files is safe; skipping failed events is not.
        return counters, page_token if dry_run or counters.failed or counters.requires_ocr else next_token

    async def process_document(self, source: SourceDocument, *, tenant_id: UUID, dry_run: bool) -> ProcessingStatus:
        _vector_count.set(0)
        async with self.store.document_lock(tenant_id, source.source_id):
            if not dry_run:
                await self._cleanup(tenant_id, source.source_id)
            return await self._process_document(source, tenant_id=tenant_id, dry_run=dry_run)

    async def _process_document(self, source: SourceDocument, *, tenant_id: UUID, dry_run: bool) -> ProcessingStatus:
        correlation_id = str(uuid4())
        document_id = uuid5(NAMESPACE_URL, f"{tenant_id}:{source.source_id}")
        parser_version = "unsupported"
        content = b""
        processing_key = ""
        chunks: list[DocumentChunk] = []
        transactions: list[BankTransaction] = []
        started = perf_counter()
        try:
            parser = self.parsers.get(source.mime_type, file_name=source.name)
            parser_version = parser.version
            processing_settings = {
                "parser": parser.version, "bank_parser": self.bank_parser.version,
                "chunker": CHUNKER_VERSION, "target": self.chunker.target_words,
                "overlap": self.chunker.overlap_words, "normalizer": "german_normalizer:v1",
                "embedding_signature": provider_signature(self.embeddings, self.embedding_model), "embedding": self.embedding_model, "dimension": self.embeddings.dimension,
                "max_length": getattr(self.embeddings, "max_length", None),
                "revision": getattr(self.embeddings, "revision", None),
                "ocr": getattr(parser, "ocr_enabled", False),
                "ocr_options": {key: getattr(getattr(parser, "ocr_provider", None), key, None) for key in ("languages", "dpi", "max_image_pixels")},
                "text_threshold": getattr(parser, "min_text_chars", None),
                "metadata": [source.name, source.folder_path, source.web_url, source.mime_type],
            }
            processing_key = fingerprint(processing_settings)
            base_processing_key = processing_key
            review_reader = getattr(self.store, "content_review", None)
            review = await review_reader(tenant_id=tenant_id, source_id=source.source_id) if review_reader else None
            if review is not None:
                processing_key = fingerprint({"base": processing_key, "content_review": review.model_dump(mode="json")})
            if await self.store.is_source_current(tenant_id=tenant_id, source=source,
                    parser_version=parser.version, embedding_model=self.embedding_model,
                    embedding_dimension=self.embeddings.dimension, processing_fingerprint=processing_key):
                return ProcessingStatus.SKIPPED
            if not parser.version.startswith("ignored_") and source.size is not None and source.size > self.max_file_size_bytes:
                raise ValueError("File exceeds configured size limit")
            content = b"" if parser.version.startswith("ignored_") else await self.source.download(source)
            if len(content) > self.max_file_size_bytes:
                raise ValueError("Downloaded file exceeds configured size limit")
            cache_reader = getattr(self.store, "cached_ocr_pages", None)
            file_hash = binary_sha256(content)
            active_review = review if review is not None and review.sha256 == file_hash else None
            if active_review is not None and active_review.skip_reason:
                parsed = ParsedDocument(status=ProcessingStatus.SKIPPED, parser_version=parser.version,
                    warnings=["Content review: " + active_review.skip_reason, active_review.note])
            elif isinstance(parser, PdfParser):
                cached_ocr = {}
                if parser.ocr_enabled and cache_reader is not None:
                    if parser.version == "pdf_parser:v3":
                        legacy_key = fingerprint({**processing_settings, "parser": "pdf_parser:v2"})
                        cached_ocr.update(await cache_reader(tenant_id=tenant_id, source_id=source.source_id,
                            binary_hash=file_hash, processing_fingerprint=legacy_key))
                        if active_review is not None:
                            reviewed_legacy = fingerprint({"base": legacy_key, "content_review": active_review.model_dump(mode="json")})
                            cached_ocr.update(await cache_reader(tenant_id=tenant_id, source_id=source.source_id,
                                binary_hash=file_hash, processing_fingerprint=reviewed_legacy))
                    # Review changes only the approved blank pages, not OCR settings.
                    if active_review is not None and processing_key != base_processing_key:
                        cached_ocr.update(await cache_reader(tenant_id=tenant_id, source_id=source.source_id,
                            binary_hash=file_hash, processing_fingerprint=base_processing_key))
                    cached_ocr.update(await cache_reader(tenant_id=tenant_id, source_id=source.source_id,
                        binary_hash=file_hash, processing_fingerprint=processing_key))
                parsed = await parser.parse(content, file_name=source.name, cached_ocr=cached_ocr,
                    reviewed_blank_pages=active_review.blank_pages if active_review else None)
                if active_review is not None:
                    parsed.warnings.append("Content review: " + active_review.note)
            else:
                parsed = await parser.parse(content, file_name=source.name)
            parsed = sanitize_extracted_text(parsed)
            document_type = classify_document(file_name=source.name, folder_path=source.folder_path, text=parsed.normalized_text)
            if parsed.status == ProcessingStatus.READY:
                # Preserve all original evidence, even when transaction extraction is partial.
                chunks = self.chunker.chunk(parsed, tenant_id=tenant_id, document_id=document_id,
                    document_version=f"{source.checksum or binary_sha256(content)}:{processing_key}")
                if document_type.value == "bank_statement":
                    for page in parsed.pages:
                        extracted = self.bank_parser.parse(page.text, statement_page=page.page_number)
                        for transaction in extracted:
                            if not page.has_text_layer:
                                transaction.extraction_confidence = min(transaction.extraction_confidence, 0.6)
                        transactions.extend(extracted)
                    if not transactions:
                        parsed.warnings.append("No verified transaction rows extracted; original evidence retained")
                if not chunks:
                    parsed.status = ProcessingStatus.FAILED
                    parsed.warnings.append("No searchable chunks produced")
        except Exception as exc:
            chunks = []
            transactions = []
            parsed = ParsedDocument(parser_version=parser_version, status=ProcessingStatus.FAILED,
                                    warnings=[f"{type(exc).__name__}: {str(exc)[:500]}".replace("\x00", "\ufffd")])
            document_type = classify_document(file_name=source.name, folder_path=source.folder_path, text="")
        if dry_run:
            return parsed.status
        file_hash = binary_sha256(content)
        text_hash = normalized_text_sha256(parsed.normalized_text)
        duplicate = (await self.store.find_duplicate(tenant_id=tenant_id, source_id=source.source_id,
                    binary_hash=file_hash, text_hash=text_hash)) if parsed.status == ProcessingStatus.READY else None
        for chunk in chunks:
            chunk.metadata["source_checksum"] = source.checksum
            chunk.metadata["source_modified"] = source.modified_time.timestamp() if source.modified_time else None
            if parsed.warnings:
                chunk.metadata["processing_warning"] = "; ".join(parsed.warnings)[:2000]
            chunk.metadata["embedding_signature"] = provider_signature(self.embeddings, self.embedding_model)
        # Duplicates retain independent evidence/anchors. Embedding-cache shares computation;
        # transaction aggregates exclude duplicate documents to avoid double counting.
        staged = await self.store.stage(tenant_id=tenant_id, source=source, document_id=document_id,
            document_type=document_type.value, parsed=parsed, chunks=chunks, transactions=transactions,
            binary_hash=file_hash, text_hash=text_hash, embedding_model=self.embedding_model,
            embedding_dimension=self.embeddings.dimension, duplicate=duplicate, processing_fingerprint=processing_key)
        if staged.unchanged:
            return ProcessingStatus.SKIPPED
        if parsed.status != ProcessingStatus.READY:
            if not parsed.warnings:
                parsed.warnings.append("Parser produced no readable content")
            logger.info("document_not_indexed", source_id=source.source_id,
                        status=parsed.status.value, reasons=parsed.warnings)
            await self.store.fail(staged, status=parsed.status.value, error="; ".join(parsed.warnings))
            if any(warning.startswith("OCR quality rejected:") for warning in parsed.warnings):
                retire = getattr(self.store, "retire_rejected_ocr", None)
                if retire is not None:
                    await retire(staged)
                    await self._cleanup(tenant_id, source.source_id)
            return parsed.status
        try:
            vectors = await self.embeddings.embed_documents([chunk.text for chunk in chunks])
            payload = [(chunk.chunk_id, vector, build_vector_metadata(chunk, tenant_id=str(tenant_id),
                        document_version_id=staged.version_id, file_name=source.name,
                        drive_file_id=source.source_id, folder_path=source.folder_path,
                        document_type=document_type.value, extra=self._source_metadata(source)))
                       for chunk, vector in zip(chunks, vectors, strict=True)]
            if payload:
                await self.vector_store.upsert(payload, tenant_id=str(tenant_id))
                _vector_count.set(len(payload))
                PINECONE_UPSERTS.inc()
                EMBEDDINGS_CREATED.inc(len(payload))
                CHUNKS_CREATED.inc(len(payload))
            await self.store.activate(staged)
        except Exception as exc:
            await self.store.fail(staged, status="failed", error=f"{type(exc).__name__}: {str(exc)[:1000]}")
            raise
        await self._cleanup(tenant_id, source.source_id)
        await self.audit.record(tenant_id=tenant_id, event_type="document_ready", entity_type="document_version",
            entity_id=staged.version_id, correlation_id=correlation_id,
            metadata={"status": "ready", "count": len(chunks), "duration_seconds": perf_counter() - started})
        return ProcessingStatus.READY

    @staticmethod
    def _source_metadata(source: SourceDocument) -> dict[str, str | int | float | bool | None]:
        folder = parse_account_folder(source.folder_path)
        years = re.findall(r"(?:^|[/\\])((?:19|20)\d{2})(?:[/\\]|$)", source.folder_path)
        return {"tax_year": int(years[-1]) if years else None, "jurisdiction": "DE",
                "account_label": folder.account_label, "currency": folder.expected_currency}


class FakeDocumentSource:
    def __init__(self, documents: list[tuple[SourceDocument, bytes]]) -> None:
        self.documents = documents
        self._content = {document.source_id: content for document, content in documents}

    def list_documents(self, *, limit: int | None = None) -> AsyncIterator[SourceDocument]:
        async def iterator() -> AsyncIterator[SourceDocument]:
            for document, _ in self.documents[:limit]:
                yield document

        return iterator()

    async def download(self, document: SourceDocument) -> bytes:
        return self._content[document.source_id]

    async def get_metadata(self, source_id: str) -> SourceDocument:
        return next(document for document, _ in self.documents if document.source_id == source_id)

    async def get_changes(self, page_token: str) -> tuple[list[Any], str]:
        return [], page_token


def utc_time(value: datetime | None) -> datetime | None:
    # SQLite drops timezone information; Drive and PostgreSQL use UTC timestamps.
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def source_metadata_matches(previous: SourceDocument, current: SourceDocument) -> bool:
    # Missing revision information is not evidence that a file is unchanged.
    return bool(
        (current.checksum or current.modified_time)
        and previous.checksum == current.checksum
        and utc_time(previous.modified_time) == utc_time(current.modified_time)
        and all(
            getattr(previous, key) == getattr(current, key)
            for key in ("source_id", "name", "mime_type", "folder_path", "size", "web_url")
        )
    )


class InMemoryIngestionStore:
    def __init__(self) -> None:
        self.versions: dict[str, dict[str, Any]] = {}
        self.active: dict[UUID, str] = {}
        self.cleanup: dict[str, UUID] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    @asynccontextmanager
    async def document_lock(self, tenant_id: UUID, source_id: str) -> AsyncIterator[None]:
        async with self._locks.setdefault(f"{tenant_id}:{source_id}", asyncio.Lock()):
            yield

    async def cleanup_sources(self, tenant_id: UUID) -> list[str]:
        return list({self.versions[key]["source"].source_id for key in self.cleanup if self.versions[key]["tenant_id"] == tenant_id})

    async def pending_cleanup(self, tenant_id: UUID, source_id: str) -> list[str]:
        return [version for version in self.cleanup if self.versions[version]["tenant_id"] == tenant_id
                and self.versions[version]["source"].source_id == source_id]

    async def complete_cleanup(self, tenant_id: UUID, version_id: str) -> None:
        self.cleanup.pop(version_id, None)

    async def missing_sources(self, tenant_id: UUID, seen: set[str]) -> list[str]:
        return [value["source"].source_id for key, value in self.versions.items()
                if self.active.get(value["document_id"]) == key and value["tenant_id"] == tenant_id
                and value["source"].source_id not in seen]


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
        document_id = uuid5(NAMESPACE_URL, f"{tenant_id}:{source.source_id}")
        value = self.versions.get(self.active.get(document_id, ""))
        return bool(
            value
            and value.get("status") == "ready"
            and (processing_fingerprint is None or value.get("processing_fingerprint") == processing_fingerprint)
            and source_metadata_matches(value["source"], source)
            and value["parsed"].parser_version == parser_version
            and value["embedding_model"] == embedding_model
            and value["embedding_dimension"] == embedding_dimension
            and value["chunks"]
            and all(chunk.chunker_version == CHUNKER_VERSION for chunk in value["chunks"])
        )

    async def find_duplicate(
        self, *, tenant_id: UUID, source_id: str, binary_hash: str, text_hash: str
    ) -> tuple[UUID, str] | None:
        for version_id, value in self.versions.items():
            if value["tenant_id"] != tenant_id or value["source"].source_id == source_id or value.get("status") != "ready" or self.active.get(value["document_id"]) != version_id or value.get("duplicate"):
                continue
            if value["binary_hash"] == binary_hash:
                return value["document_id"], "exact_duplicate"
            if value["text_hash"] == text_hash:
                return value["document_id"], "content_duplicate"
        return None

    async def stage(self, **kwargs: Any) -> StagedVersion:
        document_id: UUID = kwargs["document_id"]
        version_id = str(uuid5(NAMESPACE_URL, f"{document_id}:{kwargs['binary_hash']}:{kwargs.get('processing_fingerprint', '')}"))
        active_version_id = self.active.get(document_id)
        if active_version_id is not None:
            active_version = self.versions.get(active_version_id)
            if (
                active_version is not None
                and active_version.get("status") == "ready"
                and active_version.get("processing_fingerprint") == kwargs.get("processing_fingerprint")
                and active_version["text_hash"] == kwargs["text_hash"]
                and active_version["parsed"].parser_version == kwargs["parsed"].parser_version
            ):
                active_version["source"] = kwargs["source"]
                return StagedVersion(
                    document_id,
                    active_version_id,
                    active_version_id,
                    unchanged=True,
                )
        existing = self.versions.get(version_id)
        unchanged = (
            existing is not None
            and existing.get("status") == "ready"
            and self.active.get(document_id) == version_id
        )
        if existing is None or existing.get("status") != "ready":
            self.versions[version_id] = kwargs
        return StagedVersion(
            document_id,
            version_id,
            self.active.get(document_id),
            unchanged=unchanged,
        )

    async def activate(self, staged: StagedVersion) -> None:
        previous = self.active.get(staged.document_id)
        if previous and previous != staged.version_id:
            self.cleanup[previous] = staged.document_id
        self.active[staged.document_id] = staged.version_id
        self.versions[staged.version_id]["status"] = "ready"

    async def fail(self, staged: StagedVersion, *, status: str, error: str) -> None:
        self.versions[staged.version_id]["status"] = status
        self.versions[staged.version_id]["error"] = error

    async def mark_deleted(self, *, tenant_id: UUID, source_id: str) -> str | None:
        for version_id, value in self.versions.items():
            if value["tenant_id"] == tenant_id and value["source"].source_id == source_id:
                document_id = value["document_id"]
                self.active.pop(document_id, None)
                self.cleanup[version_id] = document_id
                value["status"] = "deleted"
                return version_id
        return None


class InMemoryVectorStore:
    def __init__(self) -> None:
        self.vectors: dict[str, tuple[list[float], dict[str, Any]]] = {}

    async def upsert(
        self,
        vectors: list[tuple[str, list[float], dict[str, Any]]],
        *,
        tenant_id: str,
    ) -> None:
        self.vectors.update({item_id: (vector, metadata) for item_id, vector, metadata in vectors})

    async def delete_version(self, *, tenant_id: str, document_version_id: str) -> None:
        self.vectors = {
            key: value
            for key, value in self.vectors.items()
            if value[1].get("document_version_id") != document_version_id
        }
