"""Run only against an explicitly configured disposable PostgreSQL test database."""
import asyncio
import os
from datetime import date
from uuid import uuid4

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.db.base import Base
from app.db.ingestion import SQLAlchemyIngestionStore
from app.db.models import DataSource, DocumentChunk
from app.db.repositories import ChunkRepository
from app.domain.models import SourceDocument
from app.integrations.embeddings import FakeEmbeddingProvider
from app.parsers.registry import ParserRegistry
from app.parsers.text import TextParser
from app.rag.chunking import DocumentChunker
from app.services.financial_summary import SummaryRequest, summarize
from app.services.ingestion import FakeDocumentSource, IngestionService, InMemoryVectorStore


@pytest.mark.skipif(not os.environ.get("TEST_POSTGRES_URL"), reason="Requires disposable PostgreSQL")
async def test_postgres_accepts_sanitized_extraction_and_exposes_warning():
    from app.db.models import DocumentPage, DocumentVersion

    schema = "audit_" + uuid4().hex
    admin = create_async_engine(os.environ["TEST_POSTGRES_URL"])
    async with admin.begin() as connection:
        await connection.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
        await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_async_engine(os.environ["TEST_POSTGRES_URL"],
        connect_args={"server_settings": {"search_path": f"{schema},public"}})
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        tenant, source_id = uuid4(), uuid4()
        async with factory() as session, session.begin():
            session.add(DataSource(id=source_id, tenant_id=tenant, kind="test", name="test", config={}))
        doc = SourceDocument(source_id="nul-document", name="sample.txt", mime_type="text/plain", folder_path=".")
        service = IngestionService(source=FakeDocumentSource([(doc, b"Amount 12\x0034 EUR")]),
            parsers=ParserRegistry([TextParser()]), chunker=DocumentChunker(),
            embeddings=FakeEmbeddingProvider(16), vector_store=InMemoryVectorStore(),
            store=SQLAlchemyIngestionStore(factory, data_source_id=source_id), embedding_model="fake")
        assert await service.process_document(doc, tenant_id=tenant, dry_run=False) == "ready"
        async with factory() as session:
            version = (await session.scalars(select(DocumentVersion))).one()
            assert version.original_text == "Amount 12�34 EUR"
            assert any("NUL" in value for value in version.warnings)
            page = (await session.scalars(select(DocumentPage))).one()
            assert page.original_text == version.original_text
            chunk = (await session.scalars(select(DocumentChunk))).one()
            assert chunk.active and chunk.original_text == version.original_text
            assert "NUL" in chunk.metadata_json["processing_warning"]
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()


@pytest.mark.skipif(not os.environ.get("TEST_POSTGRES_URL"), reason="Set TEST_POSTGRES_URL to a disposable PostgreSQL database")
async def test_postgres_retrieval_summary_and_concurrent_versions():
    url = os.environ["TEST_POSTGRES_URL"]
    schema = "audit_" + uuid4().hex
    admin = create_async_engine(url)
    async with admin.begin() as connection:
        await connection.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
        await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_async_engine(url, connect_args={"server_settings": {"search_path": f"{schema},public", "statement_timeout": "15000"}})
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        tenant, source_id = uuid4(), uuid4()
        factory = async_sessionmaker(engine, expire_on_commit=False)
        async with factory() as session, session.begin():
            session.add(DataSource(id=source_id, tenant_id=tenant, kind="test", name="test", config={}))
        entries = []
        for identifier, body in [("unit1", "Mietvertrag WE1: Miete 500,00 EUR"), ("unit10", "Mietvertrag WE10: Miete 900,00 EUR"),
            ("bank1", "Kontoauszug\n02.01.2025\nKosten WE1\n100,00-"), ("bank2", "Kontoauszug\n02.01.2025\nKosten WE1\n100,00-")]:
            entries.append((SourceDocument(source_id=identifier, name=identifier + ".txt", mime_type="text/plain", folder_path="2025", checksum="1"), body.encode()))
        drive = FakeDocumentSource(entries)
        service = IngestionService(source=drive, parsers=ParserRegistry([TextParser()]), chunker=DocumentChunker(),
            embeddings=FakeEmbeddingProvider(16), vector_store=InMemoryVectorStore(),
            store=SQLAlchemyIngestionStore(factory, data_source_id=source_id), embedding_model="fake")
        counters = await service.sync(tenant_id=tenant, dry_run=False)
        assert counters.failed == 0, counters.errors
        async with factory() as session:
            repository = ChunkRepository(session)
            exact = await repository.search_exact(["1"], tenant_id=str(tenant), top_k=20)
            assert any("WE1:" in hit.text for hit in exact)
            assert not any("WE10:" in hit.text for hit in exact)
            assert await repository.search("Mietvertrag", tenant_id=str(tenant), top_k=20)
            result = await summarize(session, SummaryRequest(tenant_id=tenant, period_from=date(2025, 1, 1), period_to=date(2025, 12, 31)))
            assert result["totals"] == [{"currency": "EUR", "amount": "-100.00", "count": 1}]
        source = entries[0][0]
        drive._content[source.source_id] = b"Changed Mietvertrag WE1"
        await asyncio.gather(*(service.process_document(source.model_copy(update={"checksum": revision}), tenant_id=tenant, dry_run=False)
                               for revision in ("2", "3")))
        async with factory() as session:
            active = await session.scalar(select(func.count(func.distinct(DocumentChunk.document_version_id))).where(
                DocumentChunk.active.is_(True), DocumentChunk.original_text == "Changed Mietvertrag WE1"))
            assert active == 1
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            # Only this newly generated, isolated test schema is removed.
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()
