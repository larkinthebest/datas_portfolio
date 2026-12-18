"""Read-only Drive/SQL reconciliation; writes local audit artifacts only."""

from __future__ import annotations

import asyncio
import csv
import json
import threading
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from uuid import UUID

import httplib2
from google_auth_httplib2 import AuthorizedHttp
from googleapiclient.discovery import build
from sqlalchemy import text

from app.cli import _drive
from app.core.config import Settings
from app.db.ingestion import SQLAlchemyIngestionStore
from app.db.session import create_engine, create_session_factory
from app.domain.banking import GermanBankStatementParser
from app.integrations.embeddings import create_embedding_provider, provider_signature
from app.integrations.google_drive import FOLDER_MIME, GoogleDriveDocumentSource
from app.integrations.ocr import TesseractOCRProvider
from app.parsers.docx import DocxParser
from app.parsers.pdf import PdfParser
from app.parsers.registry import ParserRegistry
from app.parsers.spreadsheet import SpreadsheetParser
from app.parsers.text import TextParser
from app.rag.chunking import CHUNKER_VERSION
from app.services.fingerprint import fingerprint

OUT = Path("docs/audits/2026-09-06")
TENANT = UUID("d312c59f-e1a7-4d7b-9a7a-1f2436853817")
SOURCE = UUID("dad0402e-cd5b-4b04-8ac8-90396763efe5")


def save(name, value):
    tmp = OUT / (name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(OUT / name)


def inventory(settings):
    source = _drive(settings)
    credentials = source.service._http.credentials
    local = threading.local()

    def children(folder):
        if not hasattr(local, "service"):
            local.service = build(
                "drive",
                "v3",
                http=AuthorizedHttp(credentials, http=httplib2.Http(timeout=20)),
                cache_discovery=False,
            )
        result, token = [], None
        while True:
            page = (
                local.service.files()
                .list(
                    q=f"'{folder}' in parents and trashed = false",
                    pageSize=1000,
                    fields=f"nextPageToken,files({source._fields()})",
                    pageToken=token,
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                )
                .execute(num_retries=2)
            )
            result.extend(page.get("files", []))
            token = page.get("nextPageToken")
            if not token:
                return result

    queue = deque([(source.root_folder_id, ".")])
    files, errors, folders, excluded = {}, [], {}, []
    visited = {source.root_folder_id}
    started = datetime.now(UTC).isoformat()
    last = 0.0
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = {}
        while queue or pending:
            while queue and len(pending) < 4:
                folder, path = queue.popleft()
                pending[pool.submit(children, folder)] = (folder, path)
            done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            for task in done:
                folder, path = pending.pop(task)
                try:
                    items = task.result()
                except Exception as exc:
                    errors.append(
                        {
                            "folder_id": folder,
                            "path": path,
                            "error": type(exc).__name__ + ": " + str(exc)[:300],
                        }
                    )
                    continue
                folders[folder] = path
                for item in items:
                    if item["mimeType"] == FOLDER_MIME:
                        if item["id"] in source.excluded_folder_ids:
                            excluded.append({"id": item["id"], "name": item["name"]})
                        elif item["id"] not in visited:
                            visited.add(item["id"])
                            queue.append((item["id"], str(PurePosixPath(path) / item["name"])))
                    else:
                        files[item["id"]] = {**item, "folder_path": path}
            if time.monotonic() - last > 25 or not (queue or pending):
                state = {
                    "started_at": started,
                    "updated_at": datetime.now(UTC).isoformat(),
                    "complete": not (queue or pending or errors),
                    "root": source.root_folder_id,
                    "excluded": excluded,
                    "folder_count": len(folders),
                    "queued_folders": len(queue) + len(pending),
                    "errors": errors,
                    "files": list(files.values()),
                }
                save("drive-inventory.json", state)
                print(
                    f"Drive: {len(folders)} folders, {len(files)} files, {len(queue) + len(pending)} folders pending, {len(errors)} errors",
                    flush=True,
                )
                last = time.monotonic()
    return state


SQL = """
WITH chunks AS (
 SELECT document_version_id, count(*) AS chunks, count(*) FILTER (WHERE active) AS active_chunks,
 count(*) FILTER (WHERE length(trim(original_text))=0) AS empty_chunks
 FROM document_chunks WHERE tenant_id=:tenant GROUP BY document_version_id
), pages AS (
 SELECT document_version_id, count(*) AS pages,
 count(*) FILTER (WHERE length(trim(original_text))<80) AS sparse_pages,
 count(*) FILTER (WHERE NOT has_text_layer) AS ocr_pages
 FROM document_pages WHERE tenant_id=:tenant GROUP BY document_version_id
), latest AS (
 SELECT DISTINCT ON (document_id) * FROM document_versions WHERE tenant_id=:tenant
 ORDER BY document_id, created_at DESC, updated_at DESC
)
SELECT f.drive_file_id, f.name, f.folder_path, f.mime_type, f.deleted, f.web_url,
 d.id AS document_id, d.status, d.active_version_id,
 av.status AS active_status, av.parser_version, av.processing_fingerprint,
 av.ready_at, av.warnings, length(av.original_text) AS text_chars,
 left(av.original_text, 200000) AS text_sample,
 coalesce(c.chunks,0) AS chunks, coalesce(c.active_chunks,0) AS active_chunks,
 coalesce(c.empty_chunks,0) AS empty_chunks,
 coalesce(p.pages,0) AS pages, coalesce(p.sparse_pages,0) AS sparse_pages,
 coalesce(p.ocr_pages,0) AS ocr_pages,
 lv.id AS latest_version_id, lv.status AS latest_status, lv.error AS latest_error,
 lv.warnings AS latest_warnings, lv.updated_at AS latest_updated,
 length(lv.original_text) AS latest_text_chars
FROM drive_files f LEFT JOIN documents d ON d.drive_file_id=f.id AND d.tenant_id=f.tenant_id
LEFT JOIN document_versions av ON av.id=d.active_version_id
LEFT JOIN latest lv ON lv.document_id=d.id
LEFT JOIN chunks c ON c.document_version_id=av.id
LEFT JOIN pages p ON p.document_version_id=av.id
WHERE f.tenant_id=:tenant AND f.source_id=:source
"""


async def reconcile(settings, inv):
    engine = create_engine(settings.sqlalchemy_url)
    factory = create_session_factory(engine)
    store = SQLAlchemyIngestionStore(factory, data_source_id=SOURCE)
    async with engine.connect() as conn:
        db = {
            r["drive_file_id"]: dict(r)
            for r in (
                await conn.execute(text(SQL), {"tenant": TENANT, "source": SOURCE})
            ).mappings()
        }
    provider = create_embedding_provider(settings)
    registry = ParserRegistry(
        [
            PdfParser(
                min_text_chars=settings.ocr_min_text_chars,
                ocr_enabled=True,
                ocr_provider=TesseractOCRProvider(
                    languages=settings.ocr_languages, max_image_pixels=settings.ocr_max_image_pixels
                ),
            ),
            DocxParser(),
            SpreadsheetParser(),
            TextParser(),
        ]
    )
    semaphore = asyncio.Semaphore(6)

    async def assess(item):
        doc = GoogleDriveDocumentSource._to_document(item, item["folder_path"])
        row = db.get(doc.source_id, {})
        findings = []
        if not row:
            category = "not_registered"
        elif row.get("status") != "ready" or row.get("deleted"):
            category = "not_ready"
            findings.append("Нет доступной готовой версии: " + str(row.get("status")))
        else:
            category = "ready_needs_reprocessing"
        parser = None
        try:
            parser = registry.get(doc.mime_type)
        except Exception:
            findings.append("Формат не поддерживается парсерами: " + doc.mime_type)
        if parser and category == "ready_needs_reprocessing":
            key = fingerprint(
                {
                    "parser": parser.version,
                    "bank_parser": GermanBankStatementParser.version,
                    "chunker": CHUNKER_VERSION,
                    "target": max(50, settings.chunk_target_tokens * 3 // 4),
                    "overlap": max(0, settings.chunk_overlap_tokens * 3 // 4),
                    "normalizer": "german_normalizer:v1",
                    "embedding_signature": provider_signature(provider, settings.embedding_model),
                    "embedding": settings.embedding_model,
                    "dimension": provider.dimension,
                    "max_length": getattr(provider, "max_length", None),
                    "revision": getattr(provider, "revision", None),
                    "ocr": getattr(parser, "ocr_enabled", False),
                    "ocr_options": {
                        k: getattr(getattr(parser, "ocr_provider", None), k, None)
                        for k in ("languages", "dpi", "max_image_pixels")
                    },
                    "text_threshold": getattr(parser, "min_text_chars", None),
                    "metadata": [doc.name, doc.folder_path, doc.web_url, doc.mime_type],
                }
            )
            async with semaphore:
                current = await store.is_source_current(
                    tenant_id=TENANT,
                    source=doc,
                    parser_version=parser.version,
                    embedding_model=settings.embedding_model,
                    embedding_dimension=provider.dimension,
                    processing_fingerprint=key,
                )
            if current:
                category = "ready_current"
        if row.get("latest_status") in ("failed", "requires_ocr", "pending"):
            findings.append("Последняя версия: " + row["latest_status"])
        if row.get("latest_error"):
            findings.append(row["latest_error"])
        if row.get("status") == "ready":
            if not row.get("active_version_id") or row.get("active_status") != "ready":
                findings.append("Готовый документ без готовой активной версии")
            if not row.get("active_chunks"):
                findings.append("Нет активных фрагментов поиска")
            if row.get("empty_chunks"):
                findings.append("Есть пустые фрагменты поиска")
            if (row.get("text_chars") or 0) < 80:
                findings.append("Проверить вручную: извлечено меньше 80 символов")
            if row.get("sparse_pages") and doc.mime_type == "application/pdf":
                findings.append(
                    f"Проверить вручную: {row['sparse_pages']} из {row['pages']} страниц короче 80 символов (возможны пустые страницы)"
                )
            sample = row.get("text_sample") or ""
            if sample.count("\ufffd") >= 5 or (
                len(sample) > 200 and sum(c.isalnum() for c in sample) / len(sample) < 0.35
            ):
                findings.append("Проверить вручную: подозрительная кодировка или мало букв/цифр")
        warnings = list(
            dict.fromkeys((row.get("warnings") or []) + (row.get("latest_warnings") or []))
        )
        findings.extend("Предупреждение: " + str(w) for w in warnings)
        return {
            "drive_id": doc.source_id,
            "path": str(PurePosixPath(doc.folder_path) / doc.name),
            "url": doc.web_url or f"https://drive.google.com/file/d/{doc.source_id}/view",
            "mime_type": doc.mime_type,
            "category": category,
            "supported": parser is not None,
            "status": row.get("status"),
            "latest_status": row.get("latest_status"),
            "text_chars": row.get("text_chars"),
            "pages": row.get("pages"),
            "chunks": row.get("active_chunks"),
            "ocr_pages": row.get("ocr_pages"),
            "latest_updated": row.get("latest_updated"),
            "findings": findings,
        }

    try:
        rows = await asyncio.gather(*(assess(item) for item in inv["files"]))
    finally:
        await engine.dispose()
    ids = {r["drive_id"] for r in rows}
    outside = [
        {k: v for k, v in r.items() if k != "text_sample"} for i, r in db.items() if i not in ids
    ]
    counts = dict(Counter(r["category"] for r in rows))
    summary = {
        "checked_at": datetime.now(UTC).isoformat(),
        "inventory_complete": inv["complete"],
        "drive_files": len(rows),
        "folders": inv["folder_count"],
        "categories": counts,
        "unsupported_files": sum(not r["supported"] for r in rows),
        "documents_with_findings": sum(bool(r["findings"]) for r in rows),
        "db_not_seen_in_scope": len(outside),
        "inventory_errors": inv["errors"],
    }
    save(
        "reconciliation.json",
        {"summary": summary, "documents": rows, "db_not_seen_in_scope": outside},
    )
    for name, subset in [
        ("all-documents.csv", rows),
        ("problem-documents.csv", [r for r in rows if r["findings"]]),
    ]:
        with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["drive_id"])
            writer.writeheader()
            writer.writerows({**r, "findings": " | ".join(r["findings"])} for r in subset)
    lines = [
        "# Сверка Drive и качества обработки",
        "",
        "Снимок: " + summary["checked_at"],
        "",
        "Загрузка продолжалась во время проверки: это сверка состояния, а не атомарный снимок.",
        "ready_current проверен тем же условием актуальности, которым пользуется загрузчик с OCR.",
        "Не проводилась сверка каждого вектора в Pinecone и визуальная проверка каждой страницы.",
        "",
        "```json",
        json.dumps(summary, ensure_ascii=False, indent=2),
        "```",
        "",
        "Полный список: [all-documents.csv](all-documents.csv). Проблемы: [problem-documents.csv](problem-documents.csv).",
        "",
        "## Примеры для проверки",
        "",
    ]
    bad = sorted(
        (r for r in rows if r["findings"]),
        key=lambda r: (r["category"].startswith("ready"), r["path"]),
    )
    for r in bad[:40]:
        lines.extend(
            [
                f"- [{r['path'].replace('[', '(').replace(']', ')')}]({r['url']}): "
                + "; ".join(r["findings"])[:1000]
            ]
        )
    (OUT / "reconciliation-ru.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    settings = Settings()
    import sys

    if "--reuse-inventory" in sys.argv:
        inv = json.loads((OUT / "drive-inventory.json").read_text(encoding="utf-8"))
    else:
        inv = inventory(settings)
    asyncio.run(reconcile(settings, inv))
