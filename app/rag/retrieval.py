from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from datetime import date
from typing import Any, Protocol
from uuid import UUID

from app.core.telemetry import RETRIEVAL_LATENCY
from app.domain.models import RetrievalHit
from app.rag.filters import identifier_pattern
from app.rag.query import NormalizedQuery, normalize_query


class SemanticRetriever(Protocol):
    async def search(self, query: str, *, tenant_id: str, top_k: int) -> list[RetrievalHit]: ...


class LexicalRetriever(Protocol):
    async def search(self, query: str, *, tenant_id: str, top_k: int) -> list[RetrievalHit]: ...


class ExactRetriever(Protocol):
    async def search_exact(
        self, identifiers: Sequence[str], *, tenant_id: str, top_k: int
    ) -> list[RetrievalHit]: ...


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievalHit]], *, constant: int = 60
) -> list[RetrievalHit]:
    scores: dict[str, float] = {}
    best: dict[str, RetrievalHit] = {}
    sources: dict[str, set[str]] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (constant + rank)
            if hit.chunk_id not in best or (hit.text and not best[hit.chunk_id].text):
                best[hit.chunk_id] = hit
            sources.setdefault(hit.chunk_id, set()).add(hit.source)
    return [
        best[chunk_id].model_copy(
            update={"score": score, "source": "+".join(sorted(sources[chunk_id]))}
        )
        for chunk_id, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)
    ]


def _searchable_text(hit: RetrievalHit) -> str:
    metadata = " ".join(str(value) for value in hit.metadata.values() if value is not None)
    return f"{metadata}\n{hit.text}".casefold()


def _document_date_score(hit: RetrievalHit) -> float:
    # Only explicitly labelled effective/document dates; future expiry dates do not imply recency.
    dates: list[date] = []
    for raw in re.findall(r"(?:Mietbeginn|Vertragsbeginn|Vertragsdatum|Datum)\s*:?\s*(\d{1,2}\.\d{1,2}\.\d{4}|\d{4}-\d{2}-\d{2})", hit.text, re.I):
        try:
            if "." in raw:
                day, month, year = map(int, raw.split("."))
                parsed = date(year, month, day)
            else:
                parsed = date.fromisoformat(raw)
            if parsed <= date.today():
                dates.append(parsed)
        except ValueError:
            continue
    return max((value.toordinal() / 20_000_000 for value in dates), default=0.0)


def rerank_and_diversify(
    query: NormalizedQuery,
    hits: Sequence[RetrievalHit],
    *,
    final_k: int,
    max_per_document: int = 2,
) -> list[RetrievalHit]:
    """Apply entity/type-aware ranking and keep one document from monopolising context."""
    if final_k < 1:
        return []
    requested_fields = sum(stem in query.normalized_query for stem in ("телефон", "площад", "имя", "дат", "аренд"))
    max_per_document = max(max_per_document, min(requested_fields, final_k))
    preferred_types = set(query.preferred_document_types)
    ranked: list[RetrievalHit] = []
    for hit in hits:
        haystack = _searchable_text(hit)
        score = hit.score
        document_type = str(hit.metadata.get("document_type", ""))
        source_path = " ".join(
            str(hit.metadata.get(key, "")) for key in ("file_name", "folder_path")
        ).casefold()
        # Content classifiers can mistake a lease for a utility bill because a
        # lease enumerates Betriebskosten.  The source title is authoritative.
        if "mietvertrag" in source_path:
            document_type = "contract"
        if document_type in preferred_types:
            score += 0.12
        elif preferred_types and document_type == "bank_statement":
            score -= 0.025

        unit_ids = [value for value in query.exact_identifiers if re.fullmatch(r"\d{1,4}[a-z]?", value, re.I)]
        if unit_ids and not any(re.search(identifier_pattern(value), haystack) for value in unit_ids):
            continue
        if "exact" in hit.source.split("+"):
            score += 0.20
        if query.entity_aliases and unit_ids:
            score += 0.16

        matched_concepts = sum(
            1 for term in query.expanded_terms if term.casefold() in haystack
        )
        score += min(matched_concepts, 10) * 0.012
        if ("телефон" in query.normalized_query or "контакт" in query.normalized_query) and re.search(
            r"\b(?:tel|telefon|telefonnummer|mobil|handy)\b", haystack
        ):
            score += 0.08
        if "площад" in query.normalized_query and any(
            term in haystack for term in ("wohnfläche", "quadratmeter", "m²", "qm")
        ):
            score += 0.08
        score += max(0, len(hit.source.split("+")) - 1) * 0.01
        if query.prefer_recent:
            score += _document_date_score(hit)
        ranked.append(hit.model_copy(update={"score": score}))

    ranked.sort(key=lambda item: (-item.score, item.chunk_id))
    selected: list[RetrievalHit] = []
    deferred: list[RetrievalHit] = []
    per_document: dict[str, int] = {}
    for hit in ranked:
        document_id = str(hit.metadata.get("document_id") or hit.chunk_id)
        if per_document.get(document_id, 0) >= max_per_document:
            deferred.append(hit)
            continue
        selected.append(hit)
        per_document[document_id] = per_document.get(document_id, 0) + 1
        if len(selected) == final_k:
            return selected
    selected.extend(deferred[: final_k - len(selected)])
    return selected


class HybridRetriever:
    def __init__(
        self,
        semantic: SemanticRetriever,
        lexical: LexicalRetriever,
        exact: ExactRetriever,
        *,
        semantic_k: int = 20,
        lexical_k: int = 20,
        final_k: int = 8,
        hydrator: Any = None,
        timeout_seconds: float = 15,
        min_semantic_score: float = 0.05,
        initial_warnings: Sequence[str] = (),
    ) -> None:
        self.semantic = semantic
        self.lexical = lexical
        self.exact = exact
        self.semantic_k = semantic_k
        self.lexical_k = lexical_k
        self.final_k = final_k
        self.hydrator = hydrator
        self.timeout_seconds = timeout_seconds
        self.min_semantic_score = min_semantic_score
        self.initial_warnings = list(initial_warnings)
        self.warnings: list[str] = []

    async def search(
        self, query: str, *, tenant_id: str
    ) -> tuple[NormalizedQuery, list[RetrievalHit]]:
        normalized = normalize_query(query)
        self.warnings = list(self.initial_warnings)
        async def sql_search() -> tuple[list[RetrievalHit], list[RetrievalHit]]:
            # Both repositories may share one session, so these two statements stay sequential.
            lexical = await self.lexical.search(normalized.lexical_search_text, tenant_id=tenant_id, top_k=self.lexical_k)
            exact = await self.exact.search_exact(normalized.exact_identifiers, tenant_id=tenant_id, top_k=self.lexical_k) if normalized.exact_identifiers else []
            return lexical, exact
        with RETRIEVAL_LATENCY.time():
            semantic_result, sql_result = await asyncio.gather(
                asyncio.wait_for(self.semantic.search(normalized.search_text, tenant_id=tenant_id, top_k=self.semantic_k), self.timeout_seconds),
                asyncio.wait_for(sql_search(), self.timeout_seconds), return_exceptions=True)
            if isinstance(semantic_result, BaseException):
                semantic_hits: list[RetrievalHit] = []
                self.warnings.append("Семантический поиск недоступен; использован поиск по базе")
            else:
                semantic_hits = [hit for hit in semantic_result if hit.score >= self.min_semantic_score]
            if isinstance(sql_result, BaseException):
                # An aborted SQL transaction cannot hydrate results. Surface an actionable outage.
                raise RuntimeError("Evidence database search failed") from sql_result
            lexical_hits, exact_hits = sql_result
            fused = reciprocal_rank_fusion([exact_hits, lexical_hits, semantic_hits])
            if self.hydrator is not None and fused:
                hydrated = await self.hydrator.get_many([hit.chunk_id for hit in fused], tenant_id=UUID(tenant_id))
                by_id = {hit.chunk_id: hit for hit in hydrated}
                fused = [by_id[hit.chunk_id].model_copy(update={"score": hit.score, "source": hit.source})
                         for hit in fused if hit.chunk_id in by_id]
            return normalized, rerank_and_diversify(normalized, fused, final_k=self.final_k)


class EmptySemanticRetriever:
    async def search(self, query: str, *, tenant_id: str, top_k: int) -> list[RetrievalHit]:
        return []
