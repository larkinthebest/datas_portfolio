"""Remove only audited, reverified out-of-scope documents. Never writes to Drive."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import httplib2
from google_auth_httplib2 import AuthorizedHttp
from googleapiclient.discovery import build
from sqlalchemy import text

from app.cli import _drive, _pinecone
from app.core.config import Settings
from app.db.session import create_engine

OUT = Path("docs/audits/2026-09-06")
TENANT = UUID("d312c59f-e1a7-4d7b-9a7a-1f2436853817")
SOURCE = UUID("dad0402e-cd5b-4b04-8ac8-90396763efe5")


def reverify(settings):
    candidates = json.loads((OUT / "outside-scope-verified.json").read_text(encoding="utf-8"))
    assert len(candidates) == len({r["id"] for r in candidates}) == 123
    source = _drive(settings)
    assert source.root_folder_id == "11SDW4PVDSt5KqGPUfoDAceTU60zga4ML"
    assert "1EfnIVoBbHn4FWfhmDW5Mvwa5Acw__o6v" in source.excluded_folder_ids
    credentials = source.service._http.credentials
    local = threading.local()

    def check(item):
        if not hasattr(local, "service"):
            local.service = build(
                "drive",
                "v3",
                http=AuthorizedHttp(credentials, http=httplib2.Http(timeout=15)),
                cache_discovery=False,
            )
        current = item["id"]
        for _ in range(30):
            if current in source.excluded_folder_ids:
                return {**item, "verified_reason": "excluded_subtree"}
            if current == source.root_folder_id:
                raise RuntimeError("File returned to permitted root: " + item["id"])
            meta = (
                local.service.files()
                .get(fileId=current, fields="id,parents,trashed", supportsAllDrives=True)
                .execute(num_retries=1)
            )
            if meta.get("trashed"):
                return {**item, "verified_reason": "trashed"}
            parents = meta.get("parents", [])
            if len(parents) != 1:
                raise RuntimeError("Cannot safely establish ancestry: " + item["id"])
            current = parents[0]
        raise RuntimeError("Ancestry depth exceeded")

    with ThreadPoolExecutor(max_workers=4) as pool:
        verified = list(pool.map(check, candidates))
    (OUT / "purge-reverified.json").write_text(
        json.dumps(verified, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Reverified:", dict(Counter(r["verified_reason"] for r in verified)), flush=True)
    return verified


async def run(settings, verified, commit):
    engine = create_engine(settings.sqlalchemy_url)
    ids = [r["id"] for r in verified]
    async with engine.connect() as conn:
        docs = [
            dict(r)
            for r in (
                await conn.execute(
                    text("""
            SELECT d.id, f.id AS file_id, f.drive_file_id FROM documents d
            JOIN drive_files f ON f.id=d.drive_file_id
            WHERE d.tenant_id=:tenant AND f.source_id=:source AND f.drive_file_id=ANY(:ids)
        """),
                    {"tenant": TENANT, "source": SOURCE, "ids": ids},
                )
            ).mappings()
        ]
        doc_ids = [r["id"] for r in docs]
        file_ids = [r["file_id"] for r in docs]
        assert len(docs) == 123, f"Unexpected number of records: {len(docs)}"
        versions = list(
            (
                await conn.execute(
                    text("SELECT id FROM document_versions WHERE document_id=ANY(:docs)"),
                    {"docs": doc_ids},
                )
            ).scalars()
        )
        chunk_ids = list(
            (
                await conn.execute(
                    text("SELECT chunk_id FROM document_chunks WHERE document_id=ANY(:docs)"),
                    {"docs": doc_ids},
                )
            ).scalars()
        )
        protected = {}
        for table in ("legal_rule_versions", "calculation_inputs"):
            protected[table] = await conn.scalar(
                text(f"SELECT count(*) FROM {table} WHERE source_document_id=ANY(:docs)"),  # noqa: S608 - fixed table allowlist
                {"docs": doc_ids},
            )
        assert not any(protected.values()), (
            f"Historical calculation references require separate handling: {protected}"
        )
    plan = {
        "time": datetime.now(UTC).isoformat(),
        "documents": docs,
        "version_ids": versions,
        "chunk_ids": chunk_ids,
        "backup": ".backups/ragbot-before-purge-20260906.dump",
        "protected_references": protected,
    }
    (OUT / "purge-plan.json").write_text(json.dumps(plan, default=str, indent=2), encoding="utf-8")
    print(
        "Plan:",
        len(docs),
        "documents;",
        len(versions),
        "versions;",
        len(chunk_ids),
        "chunks",
        flush=True,
    )
    if not commit:
        await engine.dispose()
        return
    assert (await asyncio.to_thread(Path(plan["backup"]).stat)).st_size > 0
    p = _pinecone(settings)
    await asyncio.wait_for(p.validate_dimension(), timeout=45)
    args = {"docs": doc_ids, "files": file_ids, "versions": versions, "tenant": TENANT}
    async with engine.connect() as locks:
        # Session advisory locks coordinate with both old and new ingestion workers.
        locked = []
        try:
            for source_id in sorted(ids):
                key = int.from_bytes(
                    hashlib.sha256(f"{TENANT}:{source_id}".encode()).digest()[:8],
                    "big",
                    signed=True,
                )
                acquired = await locks.scalar(
                    text("SELECT pg_try_advisory_lock(:key)"), {"key": key}
                )
                if not acquired:
                    raise RuntimeError(
                        "Ingestion is currently processing a target; nothing purged: " + source_id
                    )
                locked.append(key)
            async with engine.begin() as conn:
                await conn.execute(
                    text(
                        "UPDATE drive_files SET deleted=true,updated_at=now() WHERE id=ANY(:files)"
                    ),
                    args,
                )
                await conn.execute(
                    text(
                        "UPDATE documents SET status='deleted',updated_at=now() WHERE id=ANY(:docs)"
                    ),
                    args,
                )
                await conn.execute(
                    text("UPDATE document_chunks SET active=false WHERE document_id=ANY(:docs)"),
                    args,
                )
                await conn.execute(
                    text(
                        "UPDATE bank_transactions SET active=false WHERE statement_document_id=ANY(:docs)"
                    ),
                    args,
                )
                # Durable recovery queue if remote vector deletion fails.
                await conn.execute(
                    text("""INSERT INTO vector_cleanup(id,tenant_id,document_id,version_id,created_at,updated_at)
                    SELECT gen_random_uuid(),:tenant,document_id,id,now(),now() FROM document_versions
                    WHERE document_id=ANY(:docs) ON CONFLICT (tenant_id,version_id) DO NOTHING"""),
                    args,
                )
            print("Targets deactivated in SQL; removing remote vectors", flush=True)
            await p._call(
                p._ready_index().delete,
                namespace=p._namespace(str(TENANT)),
                filter={
                    "tenant_id": str(TENANT),
                    "document_id": {"$in": [str(x) for x in doc_ids]},
                },
            )
            counts = {}
            async with engine.begin() as conn:
                await conn.execute(text("SET LOCAL lock_timeout='10s'"))
                await conn.execute(
                    text(
                        "UPDATE documents SET duplicate_of_id=NULL,duplicate_kind=NULL WHERE duplicate_of_id=ANY(:docs)"
                    ),
                    args,
                )
                statements = [
                    (
                        "reconciliation_matches",
                        "candidate_id IN (SELECT id FROM reconciliation_candidates WHERE transaction_id IN (SELECT id FROM bank_transactions WHERE statement_document_id=ANY(:docs)) OR financial_document_id IN (SELECT id FROM financial_documents WHERE document_id=ANY(:docs)))",
                    ),
                    (
                        "reconciliation_candidates",
                        "transaction_id IN (SELECT id FROM bank_transactions WHERE statement_document_id=ANY(:docs)) OR financial_document_id IN (SELECT id FROM financial_documents WHERE document_id=ANY(:docs))",
                    ),
                    ("bank_transactions", "statement_document_id=ANY(:docs)"),
                    ("financial_documents", "document_id=ANY(:docs)"),
                    ("processing_jobs", "drive_file_id=ANY(:files)"),
                    ("vector_cleanup", "document_id=ANY(:docs)"),
                    ("document_chunks", "document_id=ANY(:docs)"),
                    ("document_pages", "document_version_id=ANY(:versions)"),
                    ("document_tables", "document_version_id=ANY(:versions)"),
                    ("document_sheets", "document_version_id=ANY(:versions)"),
                    ("extracted_fields", "document_version_id=ANY(:versions)"),
                    ("document_versions", "document_id=ANY(:docs)"),
                    ("documents", "id=ANY(:docs)"),
                    ("drive_files", "id=ANY(:files)"),
                ]
                for table, predicate in statements:
                    result = await conn.execute(
                        text(f"DELETE FROM {table} WHERE {predicate}"), args  # noqa: S608 - fixed SQL allowlist
                    )
                    counts[table] = result.rowcount
                assert counts["documents"] == 123 and counts["drive_files"] == 123
            (OUT / "purge-result.json").write_text(
                json.dumps(
                    {
                        "completed_at": datetime.now(UTC).isoformat(),
                        "deleted_rows": counts,
                        "pinecone_delete_accepted": True,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print("Deleted:", json.dumps(counts), flush=True)
        finally:
            for key in reversed(locked):
                await locks.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": key})
    await engine.dispose()


if __name__ == "__main__":
    import sys

    settings = Settings()
    asyncio.run(run(settings, reverify(settings), "--commit" in sys.argv))
