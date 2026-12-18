"""Regression coverage for the September audit fixes.

Run: python -m pytest tests/integration/test_audit_regressions.py --no-cov -q
No real Drive, Pinecone, Gemini, Redis or PostgreSQL connections are made.
"""

from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.db.base import Base
from app.db.ingestion import SQLAlchemyIngestionStore
from app.db.models import DataSource, Document, DocumentChunk, DocumentVersion
from app.db.repositories import ChunkRepository
from app.domain.banking import GermanBankStatementParser
from app.domain.models import AnswerSource, RagAnswer, RetrievalHit, SourceDocument
from app.integrations.embeddings import FakeEmbeddingProvider
from app.integrations.gemini import GeminiProvider
from app.integrations.google_drive import GoogleDriveDocumentSource
from app.integrations.pinecone import PineconeVectorStore
from app.parsers.docx import DocxParser
from app.parsers.pdf import PdfParser
from app.parsers.registry import ParserRegistry
from app.parsers.spreadsheet import SpreadsheetParser
from app.parsers.text import TextParser
from app.rag.chunking import DocumentChunker
from app.rag.retrieval import HybridRetriever, reciprocal_rank_fusion
from app.rag.service import RagService
from app.services.ingestion import FakeDocumentSource, IngestionService, InMemoryVectorStore

TENANT = UUID("00000000-0000-0000-0000-000000000001")



@pytest.fixture
async def pipeline():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    data_source_id = uuid4()
    async with factory() as session, session.begin():
        session.add(
            DataSource(
                id=data_source_id, tenant_id=TENANT, kind="google_drive", name="audit", config={}
            )
        )
    source = SourceDocument(
        source_id="audit-file",
        name="note.txt",
        mime_type="text/plain",
        folder_path=".",
        checksum="rev1",
    )
    drive = FakeDocumentSource([(source, b"A document with evidence for the audit.")])
    store = SQLAlchemyIngestionStore(factory, data_source_id=data_source_id)
    vectors = InMemoryVectorStore()
    service = IngestionService(
        source=drive,
        parsers=ParserRegistry([TextParser()]),
        chunker=DocumentChunker(),
        embeddings=FakeEmbeddingProvider(16),
        vector_store=vectors,
        store=store,
        embedding_model="model-v1",
    )
    try:
        yield SimpleNamespace(
            engine=engine,
            factory=factory,
            source=source,
            drive=drive,
            store=store,
            vectors=vectors,
            service=service,
        )
    finally:
        await engine.dispose()


async def test_model_change_reindexes(pipeline):
    p = pipeline
    await p.service.process_document(p.source, tenant_id=TENANT, dry_run=False)
    p.service.embedding_model = "model-v2"
    result = await p.service.process_document(p.source, tenant_id=TENANT, dry_run=False)
    assert result == "ready", f"Actual status: {result}"


async def test_parser_change_reindexes(pipeline):
    p = pipeline
    await p.service.process_document(p.source, tenant_id=TENANT, dry_run=False)
    parser = TextParser()
    parser.version = "text_parser:audit-v2"
    p.service.parsers = ParserRegistry([parser])
    result = await p.service.process_document(p.source, tenant_id=TENANT, dry_run=False)
    assert result == "ready", f"Actual status: {result}"


async def test_restore_deleted_file(pipeline):
    p = pipeline
    await p.service.process_document(p.source, tenant_id=TENANT, dry_run=False)
    await p.store.mark_deleted(tenant_id=TENANT, source_id=p.source.source_id)
    await p.service.process_document(p.source, tenant_id=TENANT, dry_run=False)
    async with p.factory() as session:
        document = await session.scalar(select(Document))
        assert document.status == "ready", f"Actual status: {document.status}"


async def test_duplicate_lookup_excludes_deleted(pipeline):
    p = pipeline
    await p.service.process_document(p.source, tenant_id=TENANT, dry_run=False)
    await p.store.mark_deleted(tenant_id=TENANT, source_id=p.source.source_id)
    async with p.factory() as session:
        version = await session.scalar(select(DocumentVersion))
        result = await p.store.find_duplicate(
            tenant_id=TENANT,
            source_id="new-copy",
            binary_hash=version.sha256,
            text_hash=version.text_hash,
        )
    assert result is None, f"Deleted canonical selected: {result}"


async def test_embedding_failure_recorded(pipeline):
    p = pipeline
    p.service.embeddings.embed_documents = AsyncMock(side_effect=RuntimeError("offline failure"))
    with pytest.raises(RuntimeError, match="offline failure"):
        await p.service.process_document(p.source, tenant_id=TENANT, dry_run=False)
    async with p.factory() as session:
        version = await session.scalar(select(DocumentVersion))
        assert version.status == "failed", f"Actual status: {version.status}"


async def test_cleanup_is_retried(pipeline):
    p = pipeline
    await p.service.process_document(p.source, tenant_id=TENANT, dry_run=False)
    changed = p.source.model_copy(update={"checksum": "rev2"})
    p.drive._content[p.source.source_id] = b"New and different document content."
    p.vectors.delete_version = AsyncMock(side_effect=RuntimeError("cleanup failed"))
    with pytest.raises(RuntimeError, match="cleanup failed"):
        await p.service.process_document(changed, tenant_id=TENANT, dry_run=False)
    p.vectors.delete_version = AsyncMock()
    await p.service.process_document(changed, tenant_id=TENANT, dry_run=False)
    assert p.vectors.delete_version.await_count == 1


async def test_deleted_file_cleanup_retries_without_new_drive_event(pipeline):
    p = pipeline
    await p.service.process_document(p.source, tenant_id=TENANT, dry_run=False)
    await p.store.mark_deleted(tenant_id=TENANT, source_id=p.source.source_id)
    p.vectors.delete_version = AsyncMock()
    await p.service.sync_changes(tenant_id=TENANT, page_token="unchanged", dry_run=False)
    assert p.vectors.delete_version.await_count == 1
    assert await p.store.cleanup_sources(TENANT) == []


async def test_previous_version_warning_only_after_unsuccessful_revision(pipeline):
    p = pipeline
    await p.service.process_document(p.source, tenant_id=TENANT, dry_run=False)
    same = p.source.model_copy(update={"checksum": "rev2"})
    p.drive._content[p.source.source_id] += b"\n"
    await p.service.process_document(same, tenant_id=TENANT, dry_run=False)
    async with p.factory() as session:
        chunk_id = await session.scalar(select(DocumentChunk.chunk_id).where(DocumentChunk.active.is_(True)))
        assert not (await ChunkRepository(session).get_many([chunk_id], tenant_id=TENANT))[0].metadata["processing_warning"]
    p.drive._content[p.source.source_id] = b"A new document revision with other facts."
    p.service.embeddings.embed_documents = AsyncMock(side_effect=RuntimeError("embedding failed"))
    with pytest.raises(RuntimeError):
        await p.service.process_document(same.model_copy(update={"checksum": "rev3"}), tenant_id=TENANT, dry_run=False)
    async with p.factory() as session:
        hits = await ChunkRepository(session).get_many([chunk_id], tenant_id=TENANT)
        assert "предыдущая" in hits[0].metadata["processing_warning"]


async def test_same_text_revision_can_early_skip_next_run(pipeline):
    p = pipeline
    await p.service.process_document(p.source, tenant_id=TENANT, dry_run=False)
    changed = p.source.model_copy(update={"checksum": "rev2"})
    p.drive._content[p.source.source_id] += b"\n"
    await p.service.process_document(changed, tenant_id=TENANT, dry_run=False)
    result = await p.store.is_source_current(
        tenant_id=TENANT,
        source=changed,
        parser_version=TextParser.version,
        embedding_model="model-v1",
        embedding_dimension=16,
    )
    assert result is True


async def test_interleaved_activations(pipeline):
    p = pipeline
    await p.service.process_document(p.source, tenant_id=TENANT, dry_run=False)
    real_activate = p.store.activate
    pending = []

    async def postpone(staged):
        pending.append(staged)

    p.store.activate = postpone
    for revision in ("rev2", "rev3"):
        source = p.source.model_copy(update={"checksum": revision})
        p.drive._content[p.source.source_id] = f"Changed document {revision}".encode()
        await p.service.process_document(source, tenant_id=TENANT, dry_run=False)
    for staged in pending:
        await real_activate(staged)
    async with p.factory() as session:
        active = (
            await session.scalars(
                select(DocumentChunk.document_version_id).where(DocumentChunk.active.is_(True))
            )
        ).all()
    assert len(set(active)) == 1, f"Active versions: {active}"


async def test_mixed_pdf_uses_ocr():
    import fitz

    pdf = fitz.open()
    for _ in range(2):
        page = pdf.new_page()
        page.insert_text((30, 50), "Readable evidence " * 8)
    scanned = pdf.new_page()
    scanned.draw_rect(fitz.Rect(30, 30, 80, 80), fill=(0.2, 0.2, 0.2))
    content = pdf.tobytes()
    pdf.close()
    ocr = SimpleNamespace(
        process_pdf=AsyncMock(return_value=["scanned evidence"])
    )
    result = await PdfParser(ocr_enabled=True, ocr_provider=ocr).parse(
        content, file_name="mixed.pdf"
    )
    assert ocr.process_pdf.await_count == 1
    assert result.status == "ready"
    assert result.pages[0].text.startswith("Readable evidence")
    assert result.pages[2].text == "scanned evidence"
    assert result.pages[2].page_number == 3


def test_bank_booking_date_not_replaced_by_value_date():
    parsed = GermanBankStatementParser().parse(
        "Kontoauszug\nBuchungsdatum: 01.12.2025\nValuta: 02.12.2025\nVendor\n100,00 EUR\n"
    )
    assert len(parsed) == 1 and parsed[0].booking_date == date(2025, 12, 1)


def test_bank_balance_is_not_a_transaction():
    result = GermanBankStatementParser().parse("Kontoauszug\n31.12.2025\nSaldo 1.000,00 EUR")
    assert result == []


def test_fabricated_quote_rejected():
    evidence = [
        RetrievalHit(
            chunk_id="real",
            score=1,
            source="lexical",
            text="Die Miete betraegt 100 EUR.",
            metadata={"file_name": "real.txt"},
        )
    ]
    answer = RagAnswer(
        answer="Rent is 900 EUR",
        confidence=1,
        sources=[
            AnswerSource(
                file_name="real.txt",
                chunk_id="real",
                quote="Die Miete betraegt 900 EUR.",
                relevance_score=1,
            )
        ],
    )
    grounded = GeminiProvider._ground_sources(answer, evidence)
    assert not grounded.sources or grounded.sources[0].quote in evidence[0].text


async def test_empty_hydration_abstains():
    generator = SimpleNamespace(
        answer=AsyncMock(return_value=RagAnswer(answer="No evidence", confidence=0))
    )
    service = RagService(
        retriever=SimpleNamespace(
            search=AsyncMock(
                return_value=(None, [RetrievalHit(chunk_id="stale", score=1, source="semantic")])
            )
        ),
        chunks=SimpleNamespace(get_many=AsyncMock(return_value=[])),
        generator=generator,
    )
    await service.ask("Question", tenant_id=TENANT)
    assert generator.answer.await_count == 0


async def test_semantic_outage_preserves_lexical_search():
    semantic = SimpleNamespace(search=AsyncMock(side_effect=RuntimeError("provider unavailable")))
    lexical = SimpleNamespace(
        search=AsyncMock(
            return_value=[
                RetrievalHit(chunk_id="known", score=1, source="lexical", text="Known evidence")
            ]
        )
    )
    exact = SimpleNamespace(search_exact=AsyncMock(return_value=[]))
    try:
        await HybridRetriever(semantic, lexical, exact).search("question", tenant_id=str(TENANT))
    except RuntimeError:
        pass
    assert lexical.search.await_count == 1


def test_fusion_retains_lexical_text():
    lexical = RetrievalHit(chunk_id="same", score=0.001, source="lexical", text="Telefon 123456")
    semantic = RetrievalHit(chunk_id="same", score=0.9, source="semantic")
    result = reciprocal_rank_fusion([[lexical], [semantic]])
    assert result[0].text == lexical.text


async def test_changes_exclude_outside_root():
    source = GoogleDriveDocumentSource(None, root_folder_id="selected-root")
    source._list_changes = Mock(
        return_value={
            "newStartPageToken": "next",
            "changes": [
                {
                    "fileId": "outside",
                    "removed": False,
                    "file": {
                        "id": "outside",
                        "name": "outside.txt",
                        "mimeType": "text/plain",
                        "parents": ["unrelated-root"],
                        "trashed": False,
                    },
                }
            ],
        }
    )
    changes, _ = await source.get_changes("start")
    assert not any(change.document for change in changes)


async def test_changes_treat_trashed_as_removal():
    source = GoogleDriveDocumentSource(None, root_folder_id="selected-root")
    source._list_changes = Mock(
        return_value={
            "newStartPageToken": "next",
            "changes": [
                {
                    "fileId": "trash",
                    "removed": False,
                    "file": {
                        "id": "trash",
                        "name": "trash.txt",
                        "mimeType": "text/plain",
                        "parents": ["selected-root"],
                        "trashed": True,
                    },
                }
            ],
        }
    )
    changes, _ = await source.get_changes("start")
    assert changes[0].removed


async def test_upsert_batches_records():
    store = object.__new__(PineconeVectorStore)
    store.expected_dimension = 16
    store.namespace_prefix = "audit"
    store._index = SimpleNamespace(upsert=Mock())
    await store.upsert([(str(i), [0.0] * 16, {}) for i in range(1001)], tenant_id=str(TENANT))
    sizes = [len(call.kwargs["vectors"]) for call in store._index.upsert.call_args_list]
    assert max(sizes) <= 1000, f"Batch sizes: {sizes}"


async def test_exact_apartment_boundaries(pipeline):
    p = pipeline
    p.source = p.source.model_copy(update={"name": "WE10.txt"})
    await p.service.process_document(p.source, tenant_id=TENANT, dry_run=False)
    async with p.factory() as session:
        hits = await ChunkRepository(session).search_exact(["1"], tenant_id=str(TENANT), top_k=20)
    assert hits == [], f"Wrong apartment returned: {[h.metadata for h in hits]}"


async def test_row_anchor_survives_hydration(pipeline):
    p = pipeline
    await p.service.process_document(p.source, tenant_id=TENANT, dry_run=False)
    async with p.factory() as session, session.begin():
        chunk = await session.scalar(select(DocumentChunk))
        chunk.sheet, chunk.row_from, chunk.row_to = "Sheet1", 27, 27
        chunk_id = chunk.chunk_id
    async with p.factory() as session:
        hits = await ChunkRepository(session).get_many([chunk_id], tenant_id=TENANT)
    assert hits[0].metadata.get("row_from") == 27 or hits[0].metadata.get("row") == 27


async def test_docx_table_order():
    from io import BytesIO

    from docx import Document as WordDocument

    doc = WordDocument()
    doc.add_paragraph("Property A")
    doc.add_table(rows=1, cols=1).cell(0, 0).text = "Rent A 100 EUR"
    doc.add_paragraph("Property B")
    buffer = BytesIO()
    doc.save(buffer)
    result = await DocxParser().parse(buffer.getvalue(), file_name="audit.docx")
    assert result.original_text.index("Rent A") < result.original_text.index("Property B")


async def test_xlsx_uncached_formula_not_silent():
    from io import BytesIO

    from openpyxl import Workbook

    book = Workbook()
    sheet = book.active
    sheet.append(["Cost", "Total"])
    sheet.append([100, "=A2*2"])
    buffer = BytesIO()
    book.save(buffer)
    result = await SpreadsheetParser().parse(buffer.getvalue(), file_name="formula.xlsx")
    assert result.warnings or result.rows[0].values[1] != ""
