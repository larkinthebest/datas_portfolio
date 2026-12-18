from types import SimpleNamespace
from uuid import UUID

import pytest

from app.db.repositories import ChunkRepository
from app.domain.models import RetrievalHit
from app.integrations.gemini import GeminiProvider
from app.rag.query import normalize_query
from app.rag.retrieval import HybridRetriever, rerank_and_diversify


def test_property_question_expands_terms_and_extracts_short_unit_number() -> None:
    query = normalize_query("Площадь квартиры номер 55")

    assert query.exact_identifiers == ("55",)
    assert "Wohnfläche" in query.expanded_terms
    assert "WE55" in query.entity_aliases
    assert "contract" in query.preferred_document_types
    assert "Wohnfläche" in query.lexical_search_text


def test_tenant_question_prefers_contracts_and_limits_one_document_dominance() -> None:
    query = normalize_query("Назови имя и телефон последнего арендатора в квартире 354")
    hits = [
        RetrievalHit(
            chunk_id=f"bank-{index}",
            score=0.03 - index / 1000,
            source="semantic",
            text="Emir Bekir Demirturk rental payment",
            metadata={
                "document_id": "bank-document",
                "document_type": "bank_statement",
                "file_name": "Kontoauszug 2024.pdf",
            },
        )
        for index in range(4)
    ]
    hits.extend(
        [
            RetrievalHit(
                chunk_id="contract-current",
                score=0.01,
                source="lexical",
                text="Mieter Büyük Arda Akca, Telefon +49 157 34944018",
                metadata={
                    "document_id": "contract-current-document",
                    "document_type": "utility_bill",
                    "file_name": "Mietvertrag — Schützenstr.41 WE354 — 2025-11-05.pdf",
                },
            ),
            RetrievalHit(
                chunk_id="contract-old",
                score=0.009,
                source="lexical",
                text="Mieter Körting",
                metadata={
                    "document_id": "contract-old-document",
                    "document_type": "contract",
                    "file_name": "Mietvertrag — Schützenstr.41 WE354 — 2021-01-01.pdf",
                },
            ),
        ]
    )

    ranked = rerank_and_diversify(query, hits, final_k=4, max_per_document=2)

    assert ranked[0].chunk_id == "contract-current"
    assert sum(hit.metadata["document_id"] == "bank-document" for hit in ranked) <= 2


def test_database_hit_is_enriched_with_canonical_document_metadata() -> None:
    document_id = UUID("9c50a7bc-5f07-4278-9466-4305ef9c0c12")
    chunk = SimpleNamespace(
        chunk_id="chunk",
        document_id=document_id,
        original_text="Wohnfläche: 50 m²",
        metadata_json={},
        page=2,
        sheet=None,
    )
    document = SimpleNamespace(document_type="contract")
    drive_file = SimpleNamespace(
        name="Mietvertrag WE55.pdf",
        drive_file_id="drive-id",
        folder_path="Sapphire55/05_Mieter",
        web_url="https://drive.google.com/file/d/drive-id/view",
    )

    hit = ChunkRepository._to_hit(chunk, document, drive_file, 1.0, "lexical")

    assert hit.metadata["file_name"] == "Mietvertrag WE55.pdf"
    assert hit.metadata["document_type"] == "contract"
    assert hit.metadata["folder_path"] == "Sapphire55/05_Mieter"


class _EmptySearch:
    async def search(self, *_args, **_kwargs):
        return []


class _RecordingExactSearch:
    def __init__(self) -> None:
        self.top_k = 0

    async def search_exact(self, *_args, **kwargs):
        self.top_k = kwargs["top_k"]
        return []


@pytest.mark.asyncio
async def test_exact_entity_search_keeps_enough_chunks_for_field_reranking() -> None:
    exact = _RecordingExactSearch()
    retriever = HybridRetriever(
        semantic=_EmptySearch(),
        lexical=_EmptySearch(),
        exact=exact,
        semantic_k=60,
        lexical_k=60,
        final_k=12,
    )

    await retriever.search("Назови телефон арендатора квартиры 354", tenant_id="tenant")

    assert exact.top_k == 60


class _Models:
    async def generate_content(self, **kwargs):
        return SimpleNamespace(
            parsed={
                "answer": "Площадь составляет 50 м².",
                "confidence": 0.9,
                "sources": [
                    {
                        "file_name": "выдуманное имя.pdf",
                        "chunk_id": "contract",
                        "quote": "Wohnfläche: 50 m²",
                        "relevance_score": 0.99,
                    },
                    {
                        "file_name": "несуществующий источник.pdf",
                        "chunk_id": "invented",
                        "quote": "invented",
                        "relevance_score": 1,
                    },
                ],
            },
            text=None,
        )


@pytest.mark.asyncio
async def test_generator_keeps_only_real_sources_and_canonical_metadata() -> None:
    provider = GeminiProvider(api_key="", model="test", enabled=False)
    provider.enabled = True
    provider._client = SimpleNamespace(  # type: ignore[assignment]
        aio=SimpleNamespace(models=_Models())
    )
    evidence = [
        RetrievalHit(
            chunk_id="contract",
            score=0.42,
            source="lexical+semantic",
            text="§ 1 Mieträume. Wohnfläche: 50 m².",
            metadata={
                "document_id": "9c50a7bc-5f07-4278-9466-4305ef9c0c12",
                "file_name": "Mietvertrag WE55.pdf",
                "drive_url": "https://drive.google.com/file/d/source/view",
                "page": 2,
            },
        )
    ]

    answer = await provider.answer("Какая площадь квартиры 55?", evidence)

    assert len(answer.sources) == 1
    assert answer.sources[0].document_id == UUID("9c50a7bc-5f07-4278-9466-4305ef9c0c12")
    assert answer.sources[0].file_name == "Mietvertrag WE55.pdf"
    assert answer.sources[0].page == 2
    assert answer.sources[0].relevance_score == 0.42
