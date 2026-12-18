from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator
from sqlalchemy import String, cast, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import BankTransaction, Document, DocumentVersion, DriveFile
from app.domain.models import AnswerSource, RagAnswer
from app.rag.filters import RetrievalFilters, identifier_pattern
from app.rag.query import normalize_query


class SummaryRequest(BaseModel):
    tenant_id: UUID
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)
    period_from: date
    period_to: date
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    account_id: UUID | None = None
    unit_id: str | None = Field(default=None, pattern=r"^\d{1,4}[A-Za-z]?$")
    direction: str | None = Field(default=None, pattern=r"^(debit|credit)$")
    terms: list[str] = Field(default_factory=list, max_length=30)

    @model_validator(mode="after")
    def valid_period(self) -> SummaryRequest:
        if self.period_to < self.period_from:
            raise ValueError("Invalid period")
        return self


def question_scope(query: str, tenant_id: UUID) -> SummaryRequest | RagAnswer:
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", query))
    if len(years) != 1:
        return RagAnswer(answer="Укажите один год или задайте точный период через API итогов.", confidence=0,
            missing_information=["Период расчёта"])
    year = int(next(iter(years)))
    lowered = query.casefold()
    normalized = normalize_query(query)
    units = [value for value in normalized.exact_identifiers if re.fullmatch(r"\d{1,4}[a-z]?", value, re.I)]
    if len(units) > 1:
        return RagAnswer(answer="Уточните одну квартиру для расчёта.", confidence=0, missing_information=["Квартира"])
    direction = "debit" if any(stem in lowered for stem in ("расход", "потрат", "выплат")) else "credit" if any(stem in lowered for stem in ("доход", "поступл", "получ")) else None
    concept_terms = [term for term in normalized.expanded_terms if term not in {"Ausgaben", "Betriebsausgaben", "Kosten", "Einnahmen", "Gutschrift"}]
    return SummaryRequest(tenant_id=tenant_id, period_from=date(year, 1, 1), period_to=date(year, 12, 31),
        unit_id=units[0] if units else None, direction=direction, terms=concept_terms,
        currency=next(iter(re.findall(r"\b(?:EUR|USD)\b", query.upper())), None))


async def summarize(session: AsyncSession, request: SummaryRequest) -> dict[str, object]:
    conditions = [BankTransaction.tenant_id == request.tenant_id, BankTransaction.active.is_(True),
        Document.tenant_id == request.tenant_id, Document.status == "ready", DriveFile.deleted.is_(False),
        BankTransaction.document_version_id == Document.active_version_id,
        BankTransaction.booking_date.between(request.period_from, request.period_to)]
    if request.filters.document_types:
        conditions.append(Document.document_type.in_(request.filters.document_types))
    if request.filters.tax_year is not None:
        conditions.append(BankTransaction.booking_date.between(date(request.filters.tax_year, 1, 1), date(request.filters.tax_year, 12, 31)))
    if request.filters.folder_path:
        conditions.append(DriveFile.folder_path.startswith(request.filters.folder_path, autoescape=True))
    if request.filters.account_label:
        conditions.append(DriveFile.folder_path.contains(request.filters.account_label, autoescape=True))
    if request.currency:
        conditions.append(BankTransaction.currency == request.currency)
    if request.account_id:
        conditions.append(BankTransaction.account_id == request.account_id)
    if request.direction:
        conditions.append(BankTransaction.direction == request.direction)
    for unit_id in {request.unit_id, request.filters.unit_id} - {None}:
        assert unit_id is not None
        pattern = identifier_pattern(unit_id, postgres=session.bind is not None and session.bind.dialect.name == "postgresql")
        path_pattern = identifier_pattern(unit_id, allow_bare=True, postgres=session.bind is not None and session.bind.dialect.name == "postgresql")
        conditions.append(or_(DriveFile.name.regexp_match(path_pattern), DriveFile.folder_path.regexp_match(path_pattern),
                              BankTransaction.raw_text.regexp_match(pattern)))
    if request.terms:
        conditions.append(or_(*(BankTransaction.raw_text.icontains(term, autoescape=True) for term in request.terms)))
    base = select(BankTransaction).join(Document, Document.id == BankTransaction.statement_document_id).join(
        DriveFile, DriveFile.id == Document.drive_file_id).where(*conditions)
    # Choose one surviving eligible document per content, regardless of stale canonical pointers.
    # Filter first so a copy inside the requested folder remains eligible.
    eligible = base.join(DocumentVersion, DocumentVersion.id == Document.active_version_id).with_only_columns(
        Document.id.label("document_id"), func.coalesce(func.nullif(DocumentVersion.text_hash, ""), DocumentVersion.sha256).label("content_key")).distinct().subquery()
    canonical = select(eligible.c.document_id, func.row_number().over(
        partition_by=eligible.c.content_key, order_by=eligible.c.document_id).label("rank")).subquery()
    base = base.where(Document.id.in_(select(canonical.c.document_id).where(canonical.c.rank == 1)))
    groups = (await session.execute(base.with_only_columns(BankTransaction.currency, func.sum(BankTransaction.amount),
        func.count(BankTransaction.id)).group_by(BankTransaction.currency))).all()
    evidence = base.with_only_columns(Document.id.label("document_id"), DriveFile.name, DriveFile.web_url,
        BankTransaction.raw_text, BankTransaction.statement_page, BankTransaction.id.label("transaction_id"),
        func.row_number().over(partition_by=Document.id, order_by=BankTransaction.id).label("rank")).subquery()
    source_rows = (await session.execute(select(evidence).where(evidence.c.rank == 1))).mappings().all()
    uncertain = await session.scalar(select(func.count()).select_from(Document).outerjoin(
        DocumentVersion, DocumentVersion.id == Document.active_version_id).where(Document.tenant_id == request.tenant_id,
            Document.status != "deleted", or_(Document.status != "ready", cast(DocumentVersion.warnings, String) != "[]")))
    return {"scope": request.model_dump(mode="json"), "period_from": request.period_from.isoformat(), "period_to": request.period_to.isoformat(),
        "totals": [{"currency": currency, "amount": str(Decimal(str(amount)).quantize(Decimal("0.01"))), "count": count}
                   for currency, amount, count in groups],
        "sources": [{"document_id": str(row["document_id"]), "file_name": row["name"], "drive_url": row["web_url"],
                     "quote": row["raw_text"], "page": row["statement_page"], "transaction_id": str(row["transaction_id"])} for row in source_rows],
        "documents_needing_review": uncertain or 0,
        "warnings": ["Сумма всех распознанных операций в заданном периоде; полноту извлечения необходимо сверить с оригиналами."]}


async def answer_summary(session: AsyncSession, scope: SummaryRequest) -> RagAnswer:
    result = await summarize(session, scope)
    totals = result["totals"]
    assert isinstance(totals, list)
    if not totals:
        return RagAnswer(answer="В заданном периоде подходящие распознанные операции не найдены.", confidence=0,
                         missing_information=["Подтверждённые банковские операции"])
    rows = result["sources"]
    assert isinstance(rows, list)
    sources = [AnswerSource(document_id=row["document_id"], file_name=row["file_name"], drive_url=row["drive_url"],
               chunk_id=f"transaction:{row['transaction_id']}", quote=row["quote"], page=row["page"], relevance_score=1)
               for row in rows[:20]]
    return RagAnswer(answer=f"Сумма распознанных операций за {scope.period_from} — {scope.period_to}:\n" +
        "\n".join(f"{row['amount']} {row['currency']} ({row['count']} операций)" for row in totals),
        confidence=0.8, sources=sources,
        warnings=["Это сумма записей базы, а не гарантия полноты банковской выписки.",
                  f"Документов, требующих проверки в портфеле: {result['documents_needing_review']}. Источников расчёта: {len(rows)}."])
