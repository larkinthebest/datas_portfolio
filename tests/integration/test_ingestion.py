from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import UUID

import pytest

from app.domain.models import ProcessingStatus, SourceDocument
from app.integrations.embeddings import FakeEmbeddingProvider
from app.parsers.registry import ParserRegistry
from app.parsers.text import TextParser
from app.rag.chunking import DocumentChunker
from app.services.ingestion import (
    FakeDocumentSource,
    IngestionService,
    InMemoryIngestionStore,
    InMemoryVectorStore,
)

TENANT = UUID("00000000-0000-0000-0000-000000000001")


async def test_nul_is_replaced_before_hashing_embedding_and_storage():
    document = SourceDocument(source_id="nul", name="note.txt", mime_type="text/plain", folder_path=".")
    store = InMemoryIngestionStore()
    vectors = InMemoryVectorStore()
    service = IngestionService(source=FakeDocumentSource([(document, b"Amount 12\x0034 EUR")]),
        parsers=ParserRegistry([TextParser()]), chunker=DocumentChunker(),
        embeddings=FakeEmbeddingProvider(16), vector_store=vectors, store=store, embedding_model="fake")
    assert await service.process_document(document, tenant_id=TENANT, dry_run=False) == "ready"
    version = next(iter(store.versions.values()))
    assert version["parsed"].original_text == "Amount 12�34 EUR"
    assert all("\x00" not in chunk.text for chunk in version["chunks"])
    from app.services.hashing import normalized_text_sha256
    assert version["text_hash"] == normalized_text_sha256(version["parsed"].normalized_text)
    assert any("NUL" in chunk.metadata["processing_warning"] for chunk in version["chunks"])


@pytest.mark.asyncio
@pytest.mark.parametrize("dry_run", [False, True])
async def test_current_document_skips_download_parse_and_embedding(dry_run: bool) -> None:
    document = SourceDocument(
        source_id="current",
        name="note.txt",
        mime_type="text/plain",
        folder_path=".",
        modified_time=datetime(2026, 9, 3, tzinfo=UTC),
    )
    source = FakeDocumentSource([(document, b"Already indexed text")])
    parser = TextParser()
    embeddings = FakeEmbeddingProvider(16)
    vectors = InMemoryVectorStore()
    service = IngestionService(
        source=source,
        parsers=ParserRegistry([parser]),
        chunker=DocumentChunker(),
        embeddings=embeddings,
        vector_store=vectors,
        store=InMemoryIngestionStore(),
        embedding_model="fake",
    )
    assert await service.process_document(document, tenant_id=TENANT, dry_run=False) == "ready"
    source.download = AsyncMock(side_effect=AssertionError("must not download"))
    parser.parse = AsyncMock(side_effect=AssertionError("must not parse/OCR"))
    embeddings.embed_documents = AsyncMock(side_effect=AssertionError("must not embed"))
    vectors.upsert = AsyncMock(side_effect=AssertionError("must not upsert"))
    result = await service.sync(tenant_id=TENANT, dry_run=dry_run)
    assert result.skipped == 1
    assert result.failed == result.processed == result.vectors_created == 0
    source.download.assert_not_called()
    parser.parse.assert_not_called()
    embeddings.embed_documents.assert_not_called()
    vectors.upsert.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["revision", "unknown_revision", "requires_ocr", "failed"])
async def test_changed_or_unfinished_document_is_not_early_skipped(change: str) -> None:
    document = SourceDocument(
        source_id="retry",
        name="note.txt",
        mime_type="text/plain",
        folder_path=".",
        checksum="revision-one",
    )
    source = FakeDocumentSource([(document, b"Some indexed text")])
    store = InMemoryIngestionStore()
    service = IngestionService(
        source=source,
        parsers=ParserRegistry([TextParser()]),
        chunker=DocumentChunker(),
        embeddings=FakeEmbeddingProvider(16),
        vector_store=InMemoryVectorStore(),
        store=store,
        embedding_model="fake",
    )
    await service.process_document(document, tenant_id=TENANT, dry_run=False)
    if change in ("requires_ocr", "failed"):
        next(iter(store.versions.values()))["status"] = change
    else:
        document = document.model_copy(
            update={
                "checksum": "revision-two" if change == "revision" else None,
            }
        )
    source.download = AsyncMock(return_value=b"Changed or retried content")
    await service.process_document(document, tenant_id=TENANT, dry_run=False)
    source.download.assert_awaited_once()


@pytest.mark.asyncio
async def test_fake_drive_to_chunks_and_vectors_is_idempotent() -> None:
    document = SourceDocument(
        source_id="drive-1",
        name="Heizkostenabrechnung_2025.txt",
        mime_type="text/plain",
        folder_path="Allgemeine_Kosten/2025",
    )
    source = FakeDocumentSource([(document, b"Die Heizkosten betragen 940,00 EUR.")])
    store = InMemoryIngestionStore()
    vectors = InMemoryVectorStore()
    service = IngestionService(
        source=source,
        parsers=ParserRegistry([TextParser()]),
        chunker=DocumentChunker(target_words=20, overlap_words=2),
        embeddings=FakeEmbeddingProvider(16),
        vector_store=vectors,
        store=store,
        embedding_model="fake",
    )
    first = await service.process_document(document, tenant_id=TENANT, dry_run=False)
    vector_ids = set(vectors.vectors)
    # Native Google exports may change binary bytes while parsed text stays identical.
    source._content[document.source_id] += b"\n"
    second = await service.process_document(document, tenant_id=TENANT, dry_run=False)
    assert first == ProcessingStatus.READY
    assert second == ProcessingStatus.SKIPPED
    assert service._last_vectors_created == 0
    assert set(vectors.vectors) == vector_ids
    assert len(store.active) == 1


@pytest.mark.asyncio
async def test_dry_run_has_no_external_writes() -> None:
    document = SourceDocument(
        source_id="drive-2",
        name="note.txt",
        mime_type="text/plain",
        folder_path="Steuern/2025",
    )
    source = FakeDocumentSource([(document, b"Grundsteuer 168,88 EUR")])
    store = InMemoryIngestionStore()
    vectors = InMemoryVectorStore()
    service = IngestionService(
        source=source,
        parsers=ParserRegistry([TextParser()]),
        chunker=DocumentChunker(target_words=20, overlap_words=2),
        embeddings=FakeEmbeddingProvider(16),
        vector_store=vectors,
        store=store,
        embedding_model="fake",
    )
    result = await service.sync(tenant_id=TENANT, limit=20, dry_run=True)
    assert result.processed == 1
    assert store.versions == {}
    assert vectors.vectors == {}


@pytest.mark.asyncio
async def test_bank_ingestion_stages_structured_transactions() -> None:
    document = SourceDocument(
        source_id="bank-1",
        name="Kontoauszug Dezember 2025.txt",
        mime_type="text/plain",
        folder_path="Bank/713600_Ausgaben/2025",
    )
    content = b"""Kontoauszug\nKontow\xc3\xa4hrung: EUR\nBuchungsdatum: 01.12.2025\nWEG Beispiel 41\n299,85-\nEnd-to-End-Ref.: TEST123"""
    store = InMemoryIngestionStore()
    service = IngestionService(
        source=FakeDocumentSource([(document, content)]),
        parsers=ParserRegistry([TextParser()]),
        chunker=DocumentChunker(target_words=30, overlap_words=2),
        embeddings=FakeEmbeddingProvider(16),
        vector_store=InMemoryVectorStore(),
        store=store,
        embedding_model="fake",
    )
    await service.process_document(document, tenant_id=TENANT, dry_run=False)
    staged = next(iter(store.versions.values()))
    assert len(staged["transactions"]) == 1
    assert staged["transactions"][0].end_to_end_reference == "TEST123"
