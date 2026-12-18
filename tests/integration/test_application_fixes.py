from datetime import date
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.bot.app import split_text
from app.core.config import Settings
from app.db.base import Base
from app.db.models import (
    BankAccount,
    BankTransaction,
    DataSource,
    Document,
    DocumentVersion,
    DriveFile,
    SyncJob,
    Tenant,
)


@pytest.fixture
def application(monkeypatch):
    tenant, other = uuid4(), uuid4()
    settings = Settings(database_url="sqlite+aiosqlite:///:memory:", api_key="admin-key",
        api_tenant_id=tenant, embedding_provider="fake", ai_external_processing_enabled=False,
        api_clients=[{"key": "reader-key", "tenant_id": str(tenant), "role": "viewer"}],
        google_drive_root_folder_id="test-root")
    monkeypatch.setattr(main_module, "get_settings", lambda: settings)
    async def seed(app):
        async with app.state.engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with app.state.session_factory() as session, session.begin():
            session.add_all([Tenant(id=tenant, name="default", status="active"), Tenant(id=other, name="other", status="active")])
    with TestClient(main_module.create_app()) as client:
        client.portal.call(seed, client.app)
        yield SimpleNamespace(client=client, tenant=tenant, other=other, settings=settings,
                              factory=client.app.state.session_factory)


def test_tenant_and_role_boundaries(application):
    p = application
    headers = {"X-API-Key": "reader-key"}
    assert p.client.get(f"/api/v1/documents?tenant_id={p.tenant}", headers=headers).status_code == 200
    for path in ("documents", "transactions", "audit"):
        assert p.client.get(f"/api/v1/{path}?tenant_id={p.other}", headers=headers).status_code == 403
    assert p.client.get(f"/api/v1/audit?tenant_id={p.tenant}", headers=headers).status_code == 403
    assert p.client.post("/api/v1/sync", headers=headers, json={"tenant_id": str(p.tenant)}).status_code == 403
    assert p.client.post("/api/v1/search", headers=headers, json={"tenant_id": str(p.other), "query": "test"}).status_code == 403
    assert p.client.post("/api/v1/search", headers=headers,
        json={"tenant_id": str(p.tenant), "query": "test", "filters": {"typo": "x"}}).status_code == 422


def test_calculation_persisted_and_invalid_modes_rejected(application):
    p = application
    body = {"acquisition_cost": "1200", "useful_life_months": 12, "start_date": "2025-01-01",
            "period_from": "2025-01-01", "period_to": "2025-12-31"}
    headers = {"X-API-Key": "admin-key"}
    assert p.client.post("/api/v1/calculations/depreciation", headers=headers, json=body).status_code == 200
    records = p.client.get("/api/v1/calculations", headers=headers).json()
    assert records[0]["output"]["amount_for_period"] == "1200.00"
    assert p.client.post("/api/v1/calculations/depreciation", headers=headers,
        json={**body, "rounding_mode": "typo"}).status_code == 422
    assert p.client.post("/api/v1/calculations/depreciation", headers={"X-API-Key": "reader-key"}, json=body).status_code == 403


def test_summary_uses_all_transactions_and_real_evidence(application):
    p = application
    async def prepare():
        async with p.factory() as session, session.begin():
            source, file_id, document, version, account = (uuid4() for _ in range(5))
            session.add(DataSource(id=source, tenant_id=p.tenant, kind="google_drive", name="test", config={}))
            session.add(DriveFile(id=file_id, tenant_id=p.tenant, source_id=source, drive_file_id="bank", name="bank.txt", mime_type="text/plain", folder_path="2025/WE1"))
            session.add(Document(id=document, tenant_id=p.tenant, drive_file_id=file_id, active_version_id=version, status="ready", document_type="bank_statement"))
            session.add(DocumentVersion(id=version, tenant_id=p.tenant, document_id=document, drive_revision="1", sha256="a" * 64, parser_version="v5", status="ready"))
            session.add(BankAccount(id=account, tenant_id=p.tenant, label="Bank"))
            await session.flush()
            for index in range(35):
                session.add(BankTransaction(tenant_id=p.tenant, account_id=account, statement_document_id=document,
                    document_version_id=version, active=True, statement_page=3, booking_date=date(2025, 1, 2),
                    amount=Decimal("-1.01"), currency="EUR", direction="debit", raw_text=f"02.01.2025 Kosten WE1 -1,01 EUR Nr {index}", extraction_confidence=Decimal("0.8")))
            copy_file, copy_doc, copy_version = (uuid4() for _ in range(3))
            session.add(DriveFile(id=copy_file, tenant_id=p.tenant, source_id=source, drive_file_id="copy", name="copy.txt", mime_type="text/plain", folder_path="2025/WE1"))
            # Surviving copies can have stale duplicate pointers after canonical deletion.
            session.add(Document(id=copy_doc, tenant_id=p.tenant, drive_file_id=copy_file, active_version_id=copy_version,
                duplicate_of_id=document, status="ready", document_type="bank_statement"))
            session.add(DocumentVersion(id=copy_version, tenant_id=p.tenant, document_id=copy_doc,
                drive_revision="1", sha256="a" * 64, parser_version="v5", status="ready"))
            for index in range(35):
                session.add(BankTransaction(tenant_id=p.tenant, account_id=account, statement_document_id=copy_doc,
                    document_version_id=copy_version, active=True, statement_page=3, booking_date=date(2025, 1, 2),
                    amount=Decimal("-1.01"), currency="EUR", direction="debit", raw_text=f"02.01.2025 Kosten WE1 -1,01 EUR Nr {index}", extraction_confidence=Decimal("0.8")))
    p.client.portal.call(prepare)
    body = {"tenant_id": str(p.tenant), "period_from": "2025-01-01", "period_to": "2025-12-31"}
    response = p.client.post("/api/v1/transactions/summary", headers={"X-API-Key": "reader-key"}, json=body)
    assert response.status_code == 200, response.text
    assert response.json()["totals"] == [{"currency": "EUR", "amount": "-35.35", "count": 35}]
    assert "-1,01 EUR" in response.json()["sources"][0]["quote"]
    answer = p.client.post("/api/v1/ask", headers={"X-API-Key": "reader-key"},
        json={"tenant_id": str(p.tenant), "query": "Сумма расходов за 2025 год"})
    assert answer.status_code == 200, answer.text
    assert "-35.35 EUR" in answer.json()["answer"]
    assert answer.json()["sources"][0]["page"] == 3
    assert answer.json()["warnings"]
    filtered = p.client.post("/api/v1/ask", headers={"X-API-Key": "reader-key"},
        json={"tenant_id": str(p.tenant), "query": "Сумма расходов за 2025 год", "filters": {"unit_id": "10"}})
    assert filtered.json()["confidence"] == 0


def test_sync_job_persisted_tenant_bound_and_ocr_routed(application, monkeypatch):
    p = application
    dispatch = Mock()
    monkeypatch.setattr("app.tasks.jobs.run_sync.apply_async", dispatch)
    response = p.client.post("/api/v1/sync", headers={"X-API-Key": "admin-key"},
        json={"tenant_id": str(p.tenant), "ocr": True})
    assert response.status_code == 202, response.text
    assert dispatch.call_args.kwargs["queue"] == "ocr"
    job_id = response.json()["job_id"]
    assert p.client.get(f"/api/v1/sync/{job_id}", headers={"X-API-Key": "reader-key"}).json()["status"] == "queued"
    async def foreign_job():
        async with p.factory() as session, session.begin():
            job = SyncJob(tenant_id=p.other, mode="sample", dry_run=True, status="queued")
            session.add(job)
            await session.flush()
            return str(job.id)
    foreign = p.client.portal.call(foreign_job)
    assert p.client.get(f"/api/v1/sync/{foreign}", headers={"X-API-Key": "admin-key"}).status_code == 404


def test_telegram_unicode_long_answer_roundtrip():
    text = "<источник & цитата>😀\n" * 1000
    parts = split_text(text)
    assert "".join(parts) == text
    assert len(parts) > 1
    assert all(len(part.encode("utf-16-le")) // 2 <= 3500 for part in parts)


def test_worker_uses_requested_tenant_and_persists_result(application, monkeypatch):
    from app.tasks import jobs
    p = application
    dispatch = Mock()
    monkeypatch.setattr(jobs.run_sync, "apply_async", dispatch)
    response = p.client.post("/api/v1/sync", headers={"X-API-Key": "admin-key"}, json={"tenant_id": str(p.tenant)})
    payload = dispatch.call_args.kwargs["args"][0]
    monkeypatch.setattr(jobs, "get_settings", lambda: p.settings)
    monkeypatch.setattr(jobs, "create_engine", lambda _: SimpleNamespace(dispose=AsyncMock()))
    monkeypatch.setattr(jobs, "create_session_factory", lambda _: p.factory)
    async def sync(settings, **kwargs):
        assert kwargs["tenant_id"] == p.tenant
        assert str(kwargs["data_source_id"]) == payload["data_source_id"]
        kwargs["result"].update(processed=7, failed=0, errors=[])
        return 0
    worker = AsyncMock(side_effect=sync)
    monkeypatch.setattr(jobs, "_sync", worker)
    p.client.portal.call(jobs._run_sync, payload)
    p.client.portal.call(jobs._run_sync, payload)
    assert worker.await_count == 1
    status = p.client.get(f"/api/v1/sync/{response.json()['job_id']}", headers={"X-API-Key": "admin-key"}).json()
    assert status["status"] == "completed"
    assert status["counters"]["processed"] == 7


def test_manifest_gates_semantic_search_and_signature_filters_vectors(application):
    from app.db.models import IndexManifestRecord
    from app.integrations.embeddings import FakeEmbeddingProvider, provider_signature
    from app.rag.adapters import PineconeSemanticRetriever
    p = application
    provider = FakeEmbeddingProvider(p.settings.embedding_dimension)
    vectors = SimpleNamespace(query=AsyncMock(return_value=[]))
    p.client.app.state.semantic_retriever = PineconeSemanticRetriever(provider, vectors)
    body = {"tenant_id": str(p.tenant), "query": "Miete"}
    response = p.client.post("/api/v1/search", headers={"X-API-Key": "reader-key"}, json=body)
    assert response.status_code == 200
    assert response.json()["warnings"]
    assert vectors.query.await_count == 0
    signature = provider_signature(provider, p.settings.embedding_model)
    async def manifest():
        async with p.factory() as session, session.begin():
            session.add(IndexManifestRecord(tenant_id=p.tenant, embedding_model=p.settings.embedding_model,
                embedding_dimension=p.settings.embedding_dimension, chunker_version="test", normalizer_version="test",
                parser_versions={"_embedding_signature": signature}, total_documents=0, total_chunks=0))
    p.client.portal.call(manifest)
    response = p.client.post("/api/v1/search", headers={"X-API-Key": "reader-key"}, json=body)
    assert response.status_code == 200
    assert not response.json()["warnings"]
    assert vectors.query.call_args.kwargs["filters"]["embedding_signature"] == signature
