from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import pymupdf
import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.db.base import Base
from app.db.ingestion import SQLAlchemyIngestionStore
from app.db.models import DataSource
from app.domain.models import SourceDocument
from app.integrations.embeddings import FakeEmbeddingProvider
from app.parsers.pdf import PdfParser
from app.parsers.registry import ParserRegistry
from app.parsers.text import TextParser
from app.rag.chunking import DocumentChunker
from app.services.content_review import ContentReview
from app.services.hashing import binary_sha256
from app.services.ingestion import (
    FakeDocumentSource,
    IngestionService,
    InMemoryIngestionStore,
    InMemoryVectorStore,
)


def pdf_content():
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((30, 30), "Miete 1234 EUR verified evidence")
        pdf.new_page().draw_line((30, 60), (400, 60))
        pdf.new_page().insert_text((30, 30), "Contract page three evidence")
        return pdf.tobytes()


async def test_reviewed_blank_page_keeps_physical_anchors_and_other_evidence():
    parsed = await PdfParser(min_text_chars=10).parse(pdf_content(), file_name="test.pdf", reviewed_blank_pages=[2])
    assert parsed.status == "ready"
    assert [page.page_number for page in parsed.pages] == [1, 2, 3]
    assert parsed.pages[1].is_blank
    chunks = DocumentChunker().chunk(parsed, tenant_id=uuid4(), document_id=uuid4(), document_version="v")
    assert {chunk.page for chunk in chunks} == {1, 3}
    assert any("reviewed" in warning for warning in parsed.warnings)
    with pytest.raises(ValueError, match="contains digital text"):
        await PdfParser().parse(pdf_content(), file_name="test.pdf", reviewed_blank_pages=[1])
    with pytest.raises(ValueError, match="outside"):
        await PdfParser().parse(pdf_content(), file_name="test.pdf", reviewed_blank_pages=[4])


async def test_partial_review_does_not_hide_an_unreviewed_unreadable_page():
    with pymupdf.open() as pdf:
        pdf.new_page().draw_line((20, 20), (100, 20))
        pdf.new_page().draw_line((20, 20), (100, 20))
        data = pdf.tobytes()
    assert (await PdfParser().parse(data, file_name="test.pdf", reviewed_blank_pages=[1])).status == "requires_ocr"
    assert (await PdfParser().parse(data, file_name="test.pdf", reviewed_blank_pages=[1, 2])).status == "skipped"


async def test_review_is_not_applied_to_changed_bytes_and_removal_invalidates_ready():
    tenant = uuid4()
    data = pdf_content()
    source = SourceDocument(source_id="pdf", name="file.pdf", mime_type="application/pdf", folder_path=".", checksum="revision")
    drive = FakeDocumentSource([(source, data)])
    store = InMemoryIngestionStore()
    review = ContentReview(sha256=binary_sha256(data), blank_pages=[2], note="Inspected empty ruled page", reviewed_at=datetime.now(UTC))
    store.content_review = AsyncMock(return_value=review)
    service = IngestionService(source=drive, parsers=ParserRegistry([PdfParser(min_text_chars=10)]),
        chunker=DocumentChunker(), embeddings=FakeEmbeddingProvider(16),
        vector_store=InMemoryVectorStore(), store=store, embedding_model="fake")
    assert await service.process_document(source, tenant_id=tenant, dry_run=False) == "ready"
    assert await service.process_document(source, tenant_id=tenant, dry_run=False) == "skipped"
    store.content_review.return_value = None
    assert await service.process_document(source, tenant_id=tenant, dry_run=False) == "requires_ocr"
    store.content_review.return_value = review
    # A byte-only change invalidates the decision, even with the same visible contents.
    drive._content[source.source_id] = data + b"\n"
    source = source.model_copy(update={"checksum": "changed"})
    assert await service.process_document(source, tenant_id=tenant, dry_run=False) == "requires_ocr"


async def test_reviewed_skip_is_hash_bound():
    tenant = uuid4()
    source = SourceDocument(source_id="file", name="file.txt", mime_type="text/plain", folder_path=".")
    drive = FakeDocumentSource([(source, b"original")])
    store = InMemoryIngestionStore()
    store.content_review = AsyncMock(return_value=ContentReview(sha256=binary_sha256(b"original"),
        skip_reason="No document text", note="Visual review", reviewed_at=datetime.now(UTC)))
    service = IngestionService(source=drive, parsers=ParserRegistry([TextParser()]), chunker=DocumentChunker(),
        embeddings=FakeEmbeddingProvider(16), vector_store=InMemoryVectorStore(), store=store, embedding_model="fake")
    assert await service.process_document(source, tenant_id=tenant, dry_run=False) == "skipped"
    drive._content['file'] = b"New financial evidence"
    assert await service.process_document(source, tenant_id=tenant, dry_run=False) == "ready"


async def test_content_review_is_scoped_to_tenant_source_and_file():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    tenant, data_source = uuid4(), uuid4()
    review = ContentReview(sha256="a" * 64, blank_pages=[2], note="Empty", reviewed_at=datetime.now(UTC))
    async with factory() as session, session.begin():
        session.add(DataSource(id=data_source, tenant_id=tenant, name="test", kind="test",
            config={"document_reviews": {"file": review.model_dump(mode="json")}}))
    store = SQLAlchemyIngestionStore(factory, data_source_id=data_source)
    assert await store.content_review(tenant_id=tenant, source_id="file") == review
    assert await store.content_review(tenant_id=uuid4(), source_id="file") is None
    assert await store.content_review(tenant_id=tenant, source_id="other") is None
    assert await SQLAlchemyIngestionStore(factory, data_source_id=uuid4()).content_review(tenant_id=tenant, source_id="file") is None
    await engine.dispose()
