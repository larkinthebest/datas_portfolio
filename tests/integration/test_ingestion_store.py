from datetime import UTC, datetime, timedelta
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.db.base import Base
from app.db.ingestion import SQLAlchemyIngestionStore
from app.db.models import DataSource, Document, DocumentPage, DocumentVersion, DriveFile
from app.db.models import DocumentChunk as StoredDocumentChunk
from app.domain.banking import GermanBankStatementParser
from app.domain.models import (
    DocumentChunk,
    ParsedDocument,
    ParsedPage,
    ProcessingStatus,
    SourceDocument,
)
from app.integrations.pinecone import build_vector_metadata
from app.rag.chunking import CHUNKER_VERSION

TENANT = UUID("00000000-0000-0000-0000-000000000001")


async def test_rejected_ocr_retires_only_the_expected_active_version():
    from app.services.ingestion import StagedVersion

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    source_id, document_id, previous = uuid4(), uuid4(), uuid4()
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with factory() as session, session.begin():
        session.add(DataSource(id=source_id, tenant_id=TENANT, kind="google_drive", name="test", config={}))
        file_id = uuid4()
        session.add(DriveFile(id=file_id, tenant_id=TENANT, source_id=source_id,
            drive_file_id="noise", name="photo.jpg", mime_type="image/jpeg", folder_path="."))
        session.add(Document(id=document_id, tenant_id=TENANT, drive_file_id=file_id,
            active_version_id=previous, status="ready"))
    store = SQLAlchemyIngestionStore(factory, data_source_id=source_id)
    await store.retire_rejected_ocr(StagedVersion(document_id, str(uuid4()), str(uuid4())))
    async with factory() as session:
        assert (await session.get(Document, document_id)).active_version_id == previous
    await store.retire_rejected_ocr(StagedVersion(document_id, str(uuid4()), str(previous)))
    async with factory() as session:
        document = await session.get(Document, document_id)
        assert document.active_version_id is None
        assert document.status == "requires_ocr"
    assert await store.pending_cleanup(TENANT, "noise") == [str(previous)]
    await engine.dispose()


async def test_ocr_cache_requires_same_tenant_source_bytes_and_processing_settings():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    source_id = uuid4()
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with factory() as session, session.begin():
        session.add(DataSource(id=source_id, tenant_id=TENANT, kind="google_drive", name="test", config={}))
    store = SQLAlchemyIngestionStore(factory, data_source_id=source_id)
    await store.stage(tenant_id=TENANT,
        source=SourceDocument(source_id="scan", name="scan.pdf", mime_type="application/pdf", folder_path="."),
        document_id=uuid4(), document_type="unknown",
        parsed=ParsedDocument(parser_version="pdf_parser:v2", status=ProcessingStatus.REQUIRES_OCR,
            pages=[ParsedPage(page_number=1, text="Cached OCR", char_count=10, has_text_layer=False),
                   ParsedPage(page_number=2, text="", char_count=0, has_text_layer=False),
                   ParsedPage(page_number=3, text="Digital text", char_count=12, has_text_layer=True)]),
        chunks=[], transactions=[], binary_hash="a" * 64, text_hash="b" * 64,
        embedding_model="fake", embedding_dimension=16, processing_fingerprint="settings")
    args = dict(tenant_id=TENANT, source_id="scan", binary_hash="a" * 64, processing_fingerprint="settings")
    assert await store.cached_ocr_pages(**args) == {1: "Cached OCR"}
    for key, value in [("tenant_id", uuid4()), ("source_id", "another"),
                       ("binary_hash", "c" * 64), ("processing_fingerprint", "changed-language")]:
        assert await store.cached_ocr_pages(**{**args, key: value}) == {}
    assert await SQLAlchemyIngestionStore(factory, data_source_id=uuid4()).cached_ocr_pages(**args) == {}
    await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "unchanged",
        "native_unchanged",
        "checksum_changed",
        "modified_changed",
        "unknown_revision",
        "renamed",
        "moved",
        "requires_ocr",
        "failed",
        "pending",
        "deleted",
        "no_chunks",
        "inactive_chunks",
        "parser_changed",
        "embedding_changed",
        "other_tenant",
        "newer_failed_revision",
    ],
)
async def test_early_skip_requires_complete_matching_active_version(case: str) -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    data_source_id = uuid4()
    now = datetime.now(UTC)
    source = SourceDocument(
        source_id="early-skip",
        name="file.txt",
        mime_type="text/plain",
        folder_path=".",
        checksum=None if case == "native_unchanged" else "revision-one",
        modified_time=now - timedelta(days=1),
    )
    document_id = uuid5(NAMESPACE_URL, f"{TENANT}:{source.source_id}")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with factory() as session, session.begin():
        session.add(
            DataSource(
                id=data_source_id,
                tenant_id=TENANT,
                kind="google_drive",
                name="test",
                config={},
            )
        )
    store = SQLAlchemyIngestionStore(factory, data_source_id=data_source_id)
    staged = await store.stage(
        tenant_id=TENANT,
        source=source,
        document_id=document_id,
        document_type="unknown",
        parsed=ParsedDocument(normalized_text="text", original_text="text", parser_version="v1"),
        chunks=[
            DocumentChunk(
                chunk_id="chunk",
                document_id=document_id,
                document_version="revision-one",
                chunk_index=0,
                text="text",
                content_hash="b" * 64,
                parser_version="v1",
                chunker_version=CHUNKER_VERSION,
            )
        ]
        if case != "no_chunks"
        else [],
        transactions=[],
        binary_hash="a" * 64,
        text_hash="b" * 64,
        embedding_model="fake",
        embedding_dimension=16,
    )
    await store.activate(staged)
    async with factory() as session, session.begin():
        document = await session.get(Document, document_id)
        assert document is not None
        drive_file = await session.get(DriveFile, document.drive_file_id)
        assert drive_file is not None
        if case in ("requires_ocr", "failed", "pending"):
            document.status = case
        elif case == "deleted":
            drive_file.deleted = True
        elif case == "newer_failed_revision":
            # Metadata written by a failed revision must not validate an older active version.
            drive_file.updated_at = now + timedelta(hours=1)
        elif case == "inactive_chunks":
            chunk = await session.scalar(select(StoredDocumentChunk))
            assert chunk is not None
            chunk.active = False
    updates = {
        "checksum_changed": {"checksum": "revision-two"},
        "modified_changed": {"modified_time": now},
        "unknown_revision": {"modified_time": None, "checksum": None},
        "renamed": {"name": "renamed.txt"},
        "moved": {"folder_path": "new-folder"},
    }
    current = source.model_copy(update=updates.get(case, {}))
    result = await store.is_source_current(
        tenant_id=uuid4() if case == "other_tenant" else TENANT,
        source=current,
        parser_version="v2" if case == "parser_changed" else "v1",
        embedding_model="new" if case == "embedding_changed" else "fake",
        embedding_dimension=16,
    )
    assert result is (case in ("unchanged", "native_unchanged"))
    await engine.dispose()


@pytest.mark.asyncio
async def test_retrying_requires_ocr_version_persists_recognized_text_and_chunks() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    source_id = uuid4()
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with factory() as session, session.begin():
        session.add(
            DataSource(
                id=source_id,
                tenant_id=TENANT,
                kind="google_drive",
                name="test",
                config={},
            )
        )

    store = SQLAlchemyIngestionStore(factory, data_source_id=source_id)
    source = SourceDocument(
        source_id="drive-ocr-1",
        name="scan.pdf",
        mime_type="application/pdf",
        folder_path="Bank/2025",
    )
    document_id = uuid5(NAMESPACE_URL, f"{TENANT}:{source.source_id}")
    binary_hash = "a" * 64
    version_id = str(uuid5(NAMESPACE_URL, f"{document_id}:{binary_hash}"))

    awaiting_ocr = ParsedDocument(
        pages=[
            ParsedPage(
                page_number=1,
                text="",
                char_count=0,
                has_text_layer=False,
            )
        ],
        status=ProcessingStatus.REQUIRES_OCR,
        parser_version="pdf-v1",
    )
    first = await store.stage(
        tenant_id=TENANT,
        source=source,
        document_id=document_id,
        document_type="bank_statement",
        parsed=awaiting_ocr,
        chunks=[],
        transactions=[],
        binary_hash=binary_hash,
        text_hash="0" * 64,
        embedding_model="fake",
        embedding_dimension=16,
    )
    await store.fail(first, status="requires_ocr", error="OCR required")

    recognized_text = "Kontoauszug mit erkanntem Buchungstext"
    parsed = ParsedDocument(
        pages=[
            ParsedPage(
                page_number=1,
                text=recognized_text,
                char_count=len(recognized_text),
                has_text_layer=False,
            )
        ],
        original_text=recognized_text,
        normalized_text=recognized_text,
        parser_version="pdf-v1",
    )
    chunk = DocumentChunk(
        chunk_id="ocr-chunk-1",
        document_id=document_id,
        document_version=version_id,
        chunk_index=0,
        text=recognized_text,
        content_hash="b" * 64,
        page=1,
        parser_version="pdf-v1",
        chunker_version="chunk-v1",
    )
    retry = await store.stage(
        tenant_id=TENANT,
        source=source,
        document_id=document_id,
        document_type="bank_statement",
        parsed=parsed,
        chunks=[chunk],
        transactions=[],
        binary_hash=binary_hash,
        text_hash="c" * 64,
        embedding_model="fake",
        embedding_dimension=16,
    )
    await store.activate(retry)

    async with factory() as session:
        version = await session.get(DocumentVersion, UUID(version_id))
        stored_chunk = await session.scalar(
            select(StoredDocumentChunk).where(
                StoredDocumentChunk.document_version_id == UUID(version_id)
            )
        )
        page_count = await session.scalar(
            select(func.count())
            .select_from(DocumentPage)
            .where(DocumentPage.document_version_id == UUID(version_id))
        )

    assert version is not None
    assert version.status == "ready"
    assert version.normalized_text == recognized_text
    assert stored_chunk is not None
    assert stored_chunk.normalized_text == recognized_text
    assert stored_chunk.active is True
    assert page_count == 1
    await engine.dispose()


@pytest.mark.asyncio
async def test_duplicate_lookup_uses_only_canonical_active_documents() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    data_source_id = uuid4()
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with factory() as session, session.begin():
        session.add(
            DataSource(
                id=data_source_id,
                tenant_id=TENANT,
                kind="google_drive",
                name="test",
                config={},
            )
        )

    store = SQLAlchemyIngestionStore(factory, data_source_id=data_source_id)
    parsed = ParsedDocument(
        original_text="same document",
        normalized_text="same document",
        parser_version="text-v1",
    )
    binary_hash = "d" * 64
    text_hash = "e" * 64
    source_a = SourceDocument(
        source_id="canonical",
        name="canonical.txt",
        mime_type="text/plain",
        folder_path=".",
    )
    source_b = SourceDocument(
        source_id="duplicate",
        name="duplicate.txt",
        mime_type="text/plain",
        folder_path=".",
    )
    document_a = uuid5(NAMESPACE_URL, f"{TENANT}:{source_a.source_id}")
    document_b = uuid5(NAMESPACE_URL, f"{TENANT}:{source_b.source_id}")

    staged_a = await store.stage(
        tenant_id=TENANT,
        source=source_a,
        document_id=document_a,
        document_type="unknown",
        parsed=parsed,
        chunks=[],
        transactions=[],
        binary_hash=binary_hash,
        text_hash=text_hash,
        embedding_model="fake",
        embedding_dimension=16,
    )
    await store.activate(staged_a)
    staged_b = await store.stage(
        tenant_id=TENANT,
        source=source_b,
        document_id=document_b,
        document_type="unknown",
        parsed=parsed,
        chunks=[],
        transactions=[],
        binary_hash=binary_hash,
        text_hash=text_hash,
        embedding_model="fake",
        embedding_dimension=16,
        duplicate=(document_a, "exact_duplicate"),
    )
    await store.activate(staged_b)

    # Reproduce the corrupt state seen in production: canonical and duplicate
    # point at each other.  The lookup must not return the duplicate as a new
    # canonical candidate.
    async with factory() as session, session.begin():
        stored_a = await session.get(Document, document_a)
        assert stored_a is not None
        stored_a.duplicate_of_id = document_b
        stored_a.duplicate_kind = "exact_duplicate"

    duplicate = await store.find_duplicate(
        tenant_id=TENANT,
        source_id=source_a.source_id,
        binary_hash=binary_hash,
        text_hash=text_hash,
    )
    assert duplicate is None

    restaged_a = await store.stage(
        tenant_id=TENANT,
        source=source_a,
        document_id=document_a,
        document_type="unknown",
        parsed=parsed,
        chunks=[],
        transactions=[],
        binary_hash=binary_hash,
        text_hash=text_hash,
        embedding_model="fake",
        embedding_dimension=16,
    )
    assert restaged_a.unchanged is False  # Empty active chunks must be rebuilt.
    async with factory() as session:
        repaired_a = await session.get(Document, document_a)
        assert repaired_a is not None
        assert repaired_a.duplicate_of_id is None
        assert repaired_a.duplicate_kind is None
    await engine.dispose()


def test_pinecone_metadata_uses_database_version_id_for_cleanup() -> None:
    chunk = DocumentChunk(
        chunk_id="chunk-1",
        document_id=TENANT,
        document_version="drive-revision",
        chunk_index=0,
        text="text",
        content_hash="f" * 64,
        parser_version="text-v1",
        chunker_version="chunk-v1",
    )

    metadata = build_vector_metadata(
        chunk,
        tenant_id=str(TENANT),
        document_version_id="database-version-uuid",
        file_name="file.txt",
        drive_file_id="drive-file",
        folder_path=".",
        document_type="unknown",
    )

    assert metadata["document_version_id"] == "database-version-uuid"


def test_bank_parser_repairs_character_spaced_ocr_dates_and_amounts() -> None:
    source = """Kontoauszug
Buchungsdatum: 0 2 . 0 1 . 2 0 1 9
Joachim Koschnicke
0 2 . 0 1
1 . 7 7 5 , 0 0 EUR
"""

    transactions = GermanBankStatementParser().parse(source)

    assert len(transactions) == 1
    assert transactions[0].booking_date.isoformat() == "2019-01-02"
    assert str(transactions[0].amount) == "1775.00"
