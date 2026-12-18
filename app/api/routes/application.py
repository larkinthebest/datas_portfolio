from __future__ import annotations

from typing import cast
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.service import detect_intent
from app.api.dependencies import authorize, get_session, require_api_key
from app.api.schemas import AskRequest, SearchRequest, SyncRequest
from app.core.telemetry import QUERIES, QUERY_LATENCY
from app.db.models import (
    AuditEvent,
    BankTransaction,
    Document,
    IndexManifestRecord,
    RagAnswerRecord,
    RagQuery,
    ReconciliationCandidate,
    SyncJob,
)
from app.db.repositories import ChunkRepository
from app.domain.models import RagAnswer
from app.integrations.embeddings import provider_signature
from app.integrations.gemini import GeminiProvider
from app.rag.adapters import PineconeSemanticRetriever
from app.rag.retrieval import EmptySemanticRetriever, HybridRetriever, SemanticRetriever
from app.rag.service import RagService
from app.services.financial_summary import SummaryRequest, answer_summary, question_scope, summarize
from app.tasks.jobs import enqueue_sync

router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])


@router.post("/sync", status_code=status.HTTP_202_ACCEPTED, summary="Queue Drive synchronization")
async def queue_sync(payload: SyncRequest, request: Request, session: AsyncSession = Depends(get_session)) -> dict[str, str]:
    await authorize(request, session, payload.tenant_id, "sync")
    if not payload.dry_run and not payload.confirmed:
        raise HTTPException(status_code=422, detail="A write sync requires confirmed=true")
    try:
        job_id = await enqueue_sync(request.app.state.session_factory, request.app.state.settings, payload.model_dump(mode="json"))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"job_id": job_id, "status": "queued"}


@router.get("/sync/{job_id}", summary="Get persisted synchronization status")
async def sync_status(job_id: UUID, request: Request, session: AsyncSession = Depends(get_session)) -> dict[str, object]:
    tenant_id = await authorize(request, session, None, "read")
    job = await session.scalar(select(SyncJob).where(SyncJob.id == job_id, SyncJob.tenant_id == tenant_id))
    if job is None:
        raise HTTPException(status_code=404, detail="Sync job not found")
    return {"id": str(job.id), "status": job.status, "counters": job.counters, "error": job.error,
            "started_at": job.started_at, "completed_at": job.completed_at}


@router.get("/documents", summary="List tenant documents")
async def documents(
    tenant_id: UUID, request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    session: AsyncSession = Depends(get_session),
) -> list[dict[str, object]]:
    await authorize(request, session, tenant_id, "read")
    rows = (
        await session.scalars(
            select(Document)
            .where(Document.tenant_id == tenant_id)
            .order_by(Document.updated_at.desc())
            .limit(limit)
        )
    ).all()
    return [
        {"id": str(row.id), "status": row.status, "document_type": row.document_type}
        for row in rows
    ]


@router.get("/documents/{document_id}", summary="Get document metadata")
async def document_detail(
    document_id: UUID,
    tenant_id: UUID, request: Request,
    session: AsyncSession = Depends(get_session),
) -> dict[str, object]:
    await authorize(request, session, tenant_id, "read")
    row = await session.scalar(
        select(Document).where(Document.id == document_id, Document.tenant_id == tenant_id)
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return {
        "id": str(row.id),
        "status": row.status,
        "document_type": row.document_type,
        "active_version_id": str(row.active_version_id) if row.active_version_id else None,
    }


async def build_retriever(request: Request, chunks: ChunkRepository, tenant_id: UUID) -> HybridRetriever:
    settings = request.app.state.settings
    semantic = cast(SemanticRetriever | None, getattr(request.app.state, "semantic_retriever", None))
    warnings: list[str] = []
    if isinstance(semantic, PineconeSemanticRetriever):
        signature = provider_signature(semantic.embeddings, settings.embedding_model)
        manifest = await chunks.session.scalar(select(IndexManifestRecord).where(IndexManifestRecord.tenant_id == tenant_id)
            .order_by(IndexManifestRecord.created_at.desc()).limit(1))
        compatible = manifest is not None and manifest.embedding_model == settings.embedding_model and manifest.embedding_dimension == settings.embedding_dimension and manifest.parser_versions.get("_embedding_signature") == signature
        if compatible:
            semantic = PineconeSemanticRetriever(semantic.embeddings, semantic.vector_store, chunks.filters, embedding_signature=signature)
        else:
            semantic = None
            warnings.append("Семантический индекс требует завершения переиндексации; используется поиск по базе.")

    return HybridRetriever(semantic or EmptySemanticRetriever(), chunks, chunks,
        semantic_k=settings.top_k_semantic, lexical_k=settings.top_k_lexical,
        final_k=settings.top_k_rerank, hydrator=chunks, min_semantic_score=settings.min_relevance_score, initial_warnings=warnings)


@router.post("/search", summary="Run hybrid evidence search")
async def search(payload: SearchRequest, request: Request, session: AsyncSession = Depends(get_session)) -> dict[str, object]:
    await authorize(request, session, payload.tenant_id, "search")
    chunks = ChunkRepository(session, payload.filters)
    retriever = await build_retriever(request, chunks, payload.tenant_id)
    normalized, hits = await retriever.search(payload.query, tenant_id=str(payload.tenant_id))
    return {"query": normalized.normalized_query, "expanded_terms": normalized.expanded_terms,
            "hits": hits, "warnings": retriever.warnings}


@router.post("/ask", response_model=RagAnswer, summary="Ask a grounded question")
async def ask(payload: AskRequest, request: Request, session: AsyncSession = Depends(get_session)) -> RagAnswer:
    await authorize(request, session, payload.tenant_id, "ask")
    intent = detect_intent(payload.query)
    QUERIES.labels(intent=intent).inc()
    with QUERY_LATENCY.time():
        if intent == "financial_summary":
            scope = question_scope(payload.query, payload.tenant_id)
            if isinstance(scope, SummaryRequest):
                scope.filters = payload.filters
            answer = scope if isinstance(scope, RagAnswer) else await answer_summary(session, scope)
        else:
            generator = cast(GeminiProvider | None, getattr(request.app.state, "gemini", None))
            if generator is None or not generator.enabled:
                raise HTTPException(status_code=503, detail="Answer generation is disabled; search remains available")
            chunks = ChunkRepository(session, payload.filters)
            retriever = await build_retriever(request, chunks, payload.tenant_id)
            answer = await RagService(retriever=retriever, chunks=chunks, generator=generator).ask(payload.query, tenant_id=payload.tenant_id)
        query_record = RagQuery(tenant_id=payload.tenant_id, original_query=payload.query,
            normalized_query=payload.query.casefold(), intent=intent, correlation_id=str(uuid4()))
        session.add(query_record)
        await session.flush()
        session.add(RagAnswerRecord(tenant_id=payload.tenant_id, rag_query_id=query_record.id, answer=answer.answer,
            sources=[item.model_dump(mode="json") for item in answer.sources], warnings=answer.warnings,
            answer_confidence=str(answer.confidence)))
        await session.commit()
        return answer


@router.post("/transactions/summary", summary="Decimal totals over all matching active transactions")
async def transaction_summary(payload: SummaryRequest, request: Request,
                              session: AsyncSession = Depends(get_session)) -> dict[str, object]:
    await authorize(request, session, payload.tenant_id, "read")
    return await summarize(session, payload)


@router.get("/transactions", summary="List bank transactions")
async def transactions(
    tenant_id: UUID, request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    session: AsyncSession = Depends(get_session),
) -> list[dict[str, object]]:
    await authorize(request, session, tenant_id, "read")
    rows = (
        await session.scalars(
            select(BankTransaction)
            .where(
                BankTransaction.tenant_id == tenant_id,
                BankTransaction.active.is_(True),
            )
            .order_by(BankTransaction.booking_date.desc())
            .limit(limit)
        )
    ).all()
    return [
        {
            "id": str(row.id),
            "booking_date": row.booking_date,
            "amount": str(row.amount),
            "currency": row.currency,
            "counterparty": row.counterparty,
        }
        for row in rows
    ]


@router.get("/reconciliation/{status_name}", summary="List reconciliation items by status")
async def reconciliation(status_name: str, tenant_id: UUID, request: Request,
                         session: AsyncSession = Depends(get_session)) -> dict[str, object]:
    await authorize(request, session, tenant_id, "read")
    if status_name not in {"unmatched", "conflicts"}:
        raise HTTPException(status_code=404, detail="Unknown reconciliation view")
    if status_name == "conflicts":
        rows = (await session.scalars(select(ReconciliationCandidate).join(BankTransaction,
            BankTransaction.id == ReconciliationCandidate.transaction_id).where(ReconciliationCandidate.tenant_id == tenant_id,
            ReconciliationCandidate.status == "conflict", BankTransaction.active.is_(True)).limit(500))).all()
        return {"status": status_name, "items": [{"id": str(row.id), "transaction_id": str(row.transaction_id),
                "score": str(row.score), "conflicts": row.conflicts} for row in rows]}
    matched = select(ReconciliationCandidate.id).where(ReconciliationCandidate.transaction_id == BankTransaction.id,
        ReconciliationCandidate.status.in_(["exact_match", "probable_match"]))
    transactions = (await session.scalars(select(BankTransaction).join(Document, Document.id == BankTransaction.statement_document_id)
        .where(BankTransaction.tenant_id == tenant_id, BankTransaction.active.is_(True),
               Document.active_version_id == BankTransaction.document_version_id, ~matched.exists()).limit(500))).all()
    return {"status": status_name, "items": [{"id": str(row.id), "amount": str(row.amount),
            "currency": row.currency, "counterparty": row.counterparty} for row in transactions]}


@router.get("/audit", summary="Read redacted audit events")
async def audit(
    tenant_id: UUID, request: Request,
    limit: int = Query(default=100, ge=1, le=1000),
    session: AsyncSession = Depends(get_session),
) -> list[dict[str, object]]:
    await authorize(request, session, tenant_id, "sync")
    rows = (
        await session.scalars(
            select(AuditEvent)
            .where(AuditEvent.tenant_id == tenant_id)
            .order_by(AuditEvent.timestamp.desc())
            .limit(limit)
        )
    ).all()
    return [
        {
            "id": str(row.id),
            "timestamp": row.timestamp,
            "event_type": row.event_type,
            "entity_type": row.entity_type,
            "entity_id": row.entity_id,
            "metadata": row.metadata_json,
        }
        for row in rows
    ]
