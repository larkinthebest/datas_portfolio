"""Exercise ingestion, SQL search, fusion, hydration and reranking on synthetic evidence.

Default is offline lexical+exact mode; it does not claim to measure OpenAI embeddings or Gemini.
"""
from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.db.base import Base
from app.db.ingestion import SQLAlchemyIngestionStore
from app.db.models import DataSource
from app.db.repositories import ChunkRepository
from app.domain.models import SourceDocument
from app.integrations.embeddings import FakeEmbeddingProvider
from app.parsers.registry import ParserRegistry
from app.parsers.text import TextParser
from app.rag.chunking import DocumentChunker
from app.rag.retrieval import EmptySemanticRetriever, HybridRetriever
from app.services.ingestion import FakeDocumentSource, IngestionService, InMemoryVectorStore

ROOT = Path(__file__).resolve().parents[1]


async def evaluate() -> dict[str, object]:
    examples = [json.loads(line) for line in (ROOT / "tests/evals/german_russian_rag.jsonl").read_text(encoding="utf-8").splitlines() if line]
    examples += [
        {"id": "unit-boundary", "query": "Mietvertrag WE1 Miete", "relevant_id": "unit-1", "documents": [
            {"id": "unit-10", "text": "Mietvertrag WE10. Kaltmiete 900,00 EUR. Wohnfläche 90 m2."},
            {"id": "unit-1", "text": "Mietvertrag WE1. Kaltmiete 500,00 EUR. Wohnfläche 50 m2."}]},
        {"id": "invoice-boundary", "query": "Rechnung RE-2025-17", "relevant_id": "invoice-17", "documents": [
            {"id": "invoice-170", "text": "Rechnung RE-2025-170. Reparatur 100,00 EUR."},
            {"id": "invoice-17", "text": "Rechnung RE-2025-17. Reparatur 99,00 EUR."}]},
        {"id": "no-evidence", "query": "ZXQUNKNOWNCODE7654321", "relevant_id": None, "documents": []},
    ]
    corpus = {document["id"]: document["text"] for example in examples for document in example["documents"]}
    # All examples search one shared corpus, with relevant and unrelated documents shuffled.
    ordered = list(corpus.items())
    random.Random(42).shuffle(ordered)  # noqa: S311 -- reproducible fixture ordering
    tenant, source_id = UUID("00000000-0000-0000-0000-000000000042"), uuid4()
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with factory() as session, session.begin():
            session.add(DataSource(id=source_id, tenant_id=tenant, kind="test", name="synthetic", config={}))
        drive = FakeDocumentSource([(SourceDocument(source_id=key, name=key + ".txt", mime_type="text/plain", folder_path=".", checksum="1"), value.encode("utf-8")) for key, value in ordered])
        service = IngestionService(source=drive, parsers=ParserRegistry([TextParser()]), chunker=DocumentChunker(),
            embeddings=FakeEmbeddingProvider(16), vector_store=InMemoryVectorStore(),
            store=SQLAlchemyIngestionStore(factory, data_source_id=source_id), embedding_model="evaluation-fake", concurrency=1)
        counters = await service.sync(tenant_id=tenant, dry_run=False)
        if counters.failed:
            raise RuntimeError(counters.errors)
        results = []
        async with factory() as session:
            repository = ChunkRepository(session)
            retriever = HybridRetriever(EmptySemanticRetriever(), repository, repository,
                semantic_k=20, lexical_k=50, final_k=5, hydrator=repository)
            for example in examples:
                _, hits = await retriever.search(example["query"], tenant_id=str(tenant))
                found = list(dict.fromkeys(hit.metadata["drive_file_id"] for hit in hits))
                rank = next((index for index, key in enumerate(found, 1) if key == example["relevant_id"]), 0)
                results.append({"id": example["id"], "rank": rank, "retrieved": found,
                    "relevant_id": example["relevant_id"], "abstention_correct": not found if example["relevant_id"] is None else None})
        positive = [row for row in results if row["relevant_id"] is not None]
        negative = [row for row in results if row["relevant_id"] is None]
        return {"mode": "offline SQL+exact / production HybridRetriever, no semantic model or generator",
            "documents": len(corpus), "examples": len(results),
            "recall_at_5": sum(bool(row["rank"]) for row in positive) / len(positive),
            "mrr": sum(1 / row["rank"] if row["rank"] else 0 for row in positive) / len(positive),
            "correct_empty_results": sum(bool(row["abstention_correct"]) for row in negative),
            "results": results}
    finally:
        await engine.dispose()


def main() -> None:
    print(json.dumps(asyncio.run(evaluate()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
