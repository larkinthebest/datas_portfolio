from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import asdict
from typing import Any
from uuid import UUID

from sqlalchemy import func, or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.db.ingestion import SQLAlchemyIngestionStore
from app.db.models import DataSource, Document, DocumentChunk, IndexManifestRecord, Tenant
from app.db.models.documents import DriveFile
from app.db.session import create_engine, create_session_factory
from app.integrations.embeddings import (
    EmbeddingProvider,
    FakeEmbeddingProvider,
    OpenAIEmbeddingProvider,
    create_embedding_provider,
    provider_signature,
)
from app.integrations.google_drive import GoogleDriveDocumentSource
from app.integrations.ocr import TesseractOCRProvider
from app.integrations.pinecone import PineconeVectorStore
from app.parsers.docx import DocxParser
from app.parsers.extra import BinaryTextParser, HtmlParser, LegacyWordParser, VideoFileParser
from app.parsers.image import ImageParser
from app.parsers.pdf import PdfParser
from app.parsers.registry import ParserRegistry
from app.parsers.spreadsheet import SpreadsheetParser
from app.parsers.text import TextParser
from app.parsers.xls import LegacySpreadsheetParser
from app.rag.chunking import CHUNKER_VERSION, DocumentChunker
from app.services.audit import SQLAlchemyAuditSink
from app.services.capacity import CapacityEstimator
from app.services.ingestion import (
    IngestionService,
    IngestionStore,
    InMemoryIngestionStore,
    InMemoryVectorStore,
    VectorStore,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragbot", description="German accounting RAG operations")
    subcommands = parser.add_subparsers(dest="command", required=True)
    estimate = subcommands.add_parser(
        "estimate-index", help="Inventory Drive and estimate Pinecone capacity"
    )
    estimate.add_argument(
        "--metadata-only", action="store_true", help="Do not download PDFs to inspect text layers"
    )
    estimate.add_argument("--limit", type=int)
    sync = subcommands.add_parser("sync", help="Run a resumable sample or full Drive sync")
    sync.add_argument("--limit", type=int, default=20)
    sync.add_argument("--full", action="store_true")
    sync.add_argument("--retry-failed", action="store_true", help="Retry stored failed, pending and requires_ocr documents only")
    sync.add_argument("--tenant-id", type=UUID)
    sync.add_argument("--data-source-id", type=UUID)
    sync.add_argument("--ocr", action="store_true")
    sync.add_argument("--commit", action="store_true", help="Write PostgreSQL and Pinecone")
    sync.add_argument("--confirm", action="store_true", help="Confirm non-dry-run external writes")
    sync.add_argument("--page-token", help="Drive Changes API page token for incremental sync")
    sync.add_argument(
        "--source-id",
        dest="source_ids",
        action="append",
        help="Sync a Google Drive file by ID; repeat for multiple files",
    )
    subcommands.add_parser("verify-index", help="Validate Pinecone dimension without modifying it")
    subcommands.add_parser("drive-token", help="Get the current Drive Changes start token")
    subcommands.add_parser("db-check", help="Check PostgreSQL connectivity")
    listed = subcommands.add_parser("list-documents", help="List documents stored in PostgreSQL")
    listed.add_argument("--limit", type=int, default=100)
    listed.add_argument(
        "--status", choices=["pending", "ready", "requires_ocr", "failed", "deleted"]
    )
    return parser


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    try:
        exit_code = asyncio.run(_dispatch(args, get_settings()))
    except KeyboardInterrupt:
        exit_code = 130
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        exit_code = 1
    raise SystemExit(exit_code)


async def _dispatch(args: argparse.Namespace, settings: Settings) -> int:
    if args.command == "estimate-index":
        return await _estimate(settings, metadata_only=args.metadata_only, limit=args.limit)
    if args.command == "sync":
        return await _sync(
            settings,
            limit=args.limit,
            full=args.full,
            commit=args.commit,
            confirm=args.confirm,
            page_token=args.page_token,
            source_ids=args.source_ids, tenant_id=args.tenant_id, data_source_id=args.data_source_id,
            ocr_enabled=args.ocr or settings.ocr_enabled,
            retry_failed=args.retry_failed,
        )
    if args.command == "verify-index":
        store = _pinecone(settings)
        await store.validate_dimension()
        print(f"Pinecone dimension matches: {settings.embedding_dimension}")
        return 0
    if args.command == "drive-token":
        print(await _drive(settings).get_start_page_token())
        return 0
    if args.command == "db-check":
        engine = create_engine(settings.sqlalchemy_url)
        try:
            async with engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
            print("PostgreSQL connection: OK")
        finally:
            await engine.dispose()
        return 0
    if args.command == "list-documents":
        return await _list_documents(settings, limit=args.limit, status=args.status)
    return 2


async def _list_documents(settings: Settings, *, limit: int, status: str | None) -> int:
    if limit < 1:
        raise ValueError("--limit must be at least 1")
    engine = create_engine(settings.sqlalchemy_url)
    factory = create_session_factory(engine)
    try:
        async with factory() as session:
            statement = (
                select(
                    DriveFile.folder_path,
                    DriveFile.name,
                    Document.document_type,
                    Document.status,
                    func.count(DocumentChunk.id),
                )
                .join(Document, Document.drive_file_id == DriveFile.id)
                .outerjoin(
                    DocumentChunk,
                    (DocumentChunk.document_id == Document.id)
                    & DocumentChunk.active.is_(True),
                )
                .group_by(
                    DriveFile.folder_path,
                    DriveFile.name,
                    Document.document_type,
                    Document.status,
                )
                .order_by(DriveFile.folder_path, DriveFile.name)
                .limit(limit)
            )
            if status:
                statement = statement.where(Document.status == status)
            rows = (await session.execute(statement)).all()
        for folder, name, document_type, document_status, chunks in rows:
            path = name if folder in {"", "."} else f"{folder}/{name}"
            print(f"{document_status:12} chunks={chunks:<5} type={document_type:<15} {path}")
        print(f"Documents shown: {len(rows)}")
        return 0
    finally:
        await engine.dispose()


def _drive(settings: Settings) -> GoogleDriveDocumentSource:
    if settings.google_auth_mode == "oauth2":
        return GoogleDriveDocumentSource.from_oauth2(
            str(settings.google_oauth_client_file),
            str(settings.google_oauth_token_file),
            root_folder_id=settings.google_drive_root_folder_id,
            excluded_folder_ids=settings.google_drive_excluded_folder_ids,
        )
    return GoogleDriveDocumentSource.from_service_account(
        str(settings.google_service_account_file),
        root_folder_id=settings.google_drive_root_folder_id,
        excluded_folder_ids=settings.google_drive_excluded_folder_ids,
    )


async def _estimate(settings: Settings, *, metadata_only: bool, limit: int | None) -> int:
    drive = _drive(settings)
    documents = [document async for document in drive.list_documents(limit=limit)]
    layers: dict[str, bool] = {}
    if not metadata_only:
        for document in documents:
            if document.mime_type != "application/pdf":
                continue
            content = await drive.download(document)
            pages = PdfParser._extract_pages(content)
            layers[document.source_id] = (
                bool(pages)
                and sum(page.char_count for page in pages) >= settings.ocr_min_text_chars
            )
    report = CapacityEstimator(
        embedding_dimension=settings.embedding_dimension,
        warning_limit_mb=settings.pinecone_storage_warning_mb,
    ).estimate(documents, pdf_text_layer=layers)
    print(report.render())
    return 2 if report.status == "LIMIT_EXCEEDED" else 0


async def _sync(
    settings: Settings,
    *,
    limit: int,
    full: bool,
    commit: bool,
    confirm: bool,
    page_token: str | None = None,
    source_ids: list[str] | None = None,
    tenant_id: UUID | None = None,
    data_source_id: UUID | None = None,
    result: dict[str, Any] | None = None,
    ocr_enabled: bool | None = None,
    retry_failed: bool = False,
) -> int:
    if retry_failed and (source_ids or full or page_token or not commit):
        raise ValueError("--retry-failed requires --commit and cannot be combined with --full, --source-id or --page-token")
    if source_ids and (full or page_token):
        raise ValueError("--source-id cannot be combined with --full or --page-token")
    if full and commit and not confirm:
        raise ValueError("Full sync requires both --commit and --confirm")
    if commit and not confirm:
        raise ValueError("External writes require --confirm")
    if full and commit and settings.initial_sync_dry_run:
        raise ValueError("Set INITIAL_SYNC_DRY_RUN=false only after inspecting estimate and sample")
    drive = _drive(settings)
    drive.max_download_bytes = settings.max_file_size_mb * 1024 * 1024
    use_ocr = settings.ocr_enabled if ocr_enabled is None else ocr_enabled
    ocr = (
        TesseractOCRProvider(
            languages=settings.ocr_languages,
            max_image_pixels=settings.ocr_max_image_pixels,
        )
        if use_ocr
        else None
    )
    registry = ParserRegistry(
        [
            PdfParser(
                min_text_chars=settings.ocr_min_text_chars,
                ocr_enabled=use_ocr,
                ocr_provider=ocr,
            ),
            DocxParser(),
            LegacyWordParser(),
            BinaryTextParser(),
            HtmlParser(),
            ImageParser(ocr_enabled=use_ocr, ocr_provider=ocr),
            SpreadsheetParser(),
            TextParser(), LegacySpreadsheetParser(), VideoFileParser(),
        ]
    )
    chunker = DocumentChunker(
        target_words=max(50, settings.chunk_target_tokens * 3 // 4),
        overlap_words=max(0, settings.chunk_overlap_tokens * 3 // 4),
        max_chunks=settings.max_chunks_per_document,
    )
    engine = None
    if commit:
        pinecone_store = _pinecone(settings)
        await pinecone_store.validate_dimension()
        vector_store: VectorStore = pinecone_store
        embeddings = _embeddings(settings)
        engine = create_engine(settings.sqlalchemy_url)
        factory = create_session_factory(engine)
        tenant_id, data_source_id = await _bootstrap(factory, settings, tenant_id=tenant_id, data_source_id=data_source_id)
        store: IngestionStore = SQLAlchemyIngestionStore(
            factory, data_source_id=data_source_id
        )
        audit = SQLAlchemyAuditSink(factory)
    else:
        tenant_id = tenant_id or UUID("00000000-0000-0000-0000-000000000001")
        vector_store = InMemoryVectorStore()
        embeddings = FakeEmbeddingProvider(settings.embedding_dimension)
        store = InMemoryIngestionStore()
        audit = None
    try:
        async with store.document_lock(tenant_id, f"__sync_source:{data_source_id}"):
            if retry_failed:
                async with factory() as session:
                    source_ids = list((await session.scalars(select(DriveFile.drive_file_id)
                        .join(Document, Document.drive_file_id == DriveFile.id)
                        .where(DriveFile.tenant_id == tenant_id, DriveFile.source_id == data_source_id,
                               DriveFile.deleted.is_(False), Document.status.in_(["failed", "requires_ocr", "pending"]))
                        .order_by(DriveFile.size.asc().nullslast(), DriveFile.name))).all())
                if not source_ids:
                    print("No failed, pending or requires_ocr documents to retry", flush=True)
                    return 0
            service = IngestionService(
                source=drive,
                parsers=registry,
                chunker=chunker,
                embeddings=embeddings,
                vector_store=vector_store,
                store=store,
                embedding_model=settings.embedding_model,
                max_file_size_bytes=settings.max_file_size_mb * 1024 * 1024,
                audit=audit, concurrency=settings.sync_concurrency,
                progress=(lambda counters: result.update(asdict(counters))) if result is not None else
                    lambda counters: print(
                        f"Sync progress: found={counters.discovered} ready={counters.processed} "
                        f"skipped={counters.skipped} failed={counters.failed} requires_ocr={counters.requires_ocr}",
                        flush=True),
            )
            if source_ids:
                requested_ids = list(dict.fromkeys(source_ids))
                failures = 0
                completed = 0
                semaphore = asyncio.Semaphore(settings.sync_concurrency)

                async def process_requested(requested_id: str) -> None:
                    nonlocal failures, completed
                    try:
                        # get_metadata validates root membership and excluded ancestors.
                        document = await drive.get_metadata(requested_id)
                        outcome = await service.process_document(
                            document, tenant_id=tenant_id, dry_run=not commit
                        )
                    except Exception as exc:
                        failures += 1
                        print(f"Source sync failed: {requested_id}: {type(exc).__name__}: {exc}", flush=True)
                        completed += 1
                        return
                    path = (
                        document.name
                        if document.folder_path in {"", "."}
                        else f"{document.folder_path}/{document.name}"
                    )
                    completed += 1
                    print(f"Source sync [{completed}/{len(requested_ids)}]: id={requested_id} status={outcome.value} {path}", flush=True)
                    if outcome in {"failed", "requires_ocr"}:
                        failures += 1

                async def bounded(requested_id: str) -> None:
                    async with semaphore:
                        await process_requested(requested_id)

                await asyncio.gather(*(bounded(requested_id) for requested_id in requested_ids))
                if commit:
                    await _save_manifest(factory, tenant_id, settings)
                return 1 if failures else 0
            baseline_token = await drive.get_start_page_token() if full and commit and not page_token else None
            if page_token:
                counters, next_token = await service.sync_changes(
                    tenant_id=tenant_id, page_token=page_token, dry_run=not commit
                )
                print(f"Next Drive page token: {next_token}")
            else:
                counters = await service.sync(
                    tenant_id=tenant_id,
                    limit=None if full else limit,
                    dry_run=not commit,
                )
            if baseline_token and not counters.failed and not counters.requires_ocr:
                catchup, next_token = await service.sync_changes(tenant_id=tenant_id, page_token=baseline_token, dry_run=False)
                for name in ("discovered", "processed", "skipped", "updated", "failed", "requires_ocr", "vectors_created"):
                    setattr(counters, name, getattr(counters, name) + getattr(catchup, name))
                counters.errors.extend(catchup.errors)
            if commit:
                await _save_manifest(factory, tenant_id, settings)
                if (page_token or baseline_token) and not counters.failed and not counters.requires_ocr:
                    async with factory() as session, session.begin():
                        configured_source = await session.get(DataSource, data_source_id)
                        if configured_source is not None:
                            configured_source.changes_page_token = next_token
            if result is not None:
                result.update(asdict(counters))
                if page_token or baseline_token:
                    result["changes_page_token"] = next_token if not counters.failed and not counters.requires_ocr else page_token or baseline_token
            print(counters)
            return 1 if counters.failed or counters.requires_ocr else 0
    finally:
        if isinstance(embeddings, OpenAIEmbeddingProvider):
            await embeddings.close()
        if engine is not None:
            await engine.dispose()


def _embeddings(settings: Settings) -> EmbeddingProvider:
    return create_embedding_provider(settings)


def _pinecone(settings: Settings) -> PineconeVectorStore:
    return PineconeVectorStore(
        api_key=settings.pinecone_api_key.get_secret_value(),
        index_name=settings.pinecone_index,
        host=settings.pinecone_host,
        expected_dimension=settings.embedding_dimension,
        namespace_prefix=settings.pinecone_namespace_prefix,
    )


async def _bootstrap(
    factory: async_sessionmaker[AsyncSession], settings: Settings, *,
    tenant_id: UUID | None = None, data_source_id: UUID | None = None,
) -> tuple[UUID, UUID]:
    async with factory() as session, session.begin():
        tenant = await session.scalar(select(Tenant).where(Tenant.id == tenant_id if tenant_id else Tenant.name == "default").with_for_update())
        if tenant_id and tenant is None:
            raise ValueError("Requested tenant does not exist")
        if tenant is None:
            tenant = Tenant(name="default")
            session.add(tenant)
            await session.flush()
        if tenant.status != "active":
            raise ValueError("Tenant is inactive")
        source = await session.get(DataSource, data_source_id) if data_source_id else await session.scalar(
            select(DataSource).where(
                DataSource.tenant_id == tenant.id,
                DataSource.name == "Google Drive",
            )
        )
        if source is not None and (source.tenant_id != tenant.id or not source.enabled or source.config.get("root_folder_id") != settings.google_drive_root_folder_id):
            raise ValueError("Data source is disabled or does not belong to the tenant/root")
        if data_source_id and source is None:
            raise ValueError("Requested data source does not exist")
        if source is None:
            source = DataSource(
                tenant_id=tenant.id,
                kind="google_drive",
                name="Google Drive",
                config={"root_folder_id": settings.google_drive_root_folder_id},
            )
            session.add(source)
            await session.flush()
        return tenant.id, source.id


async def _save_manifest(
    factory: async_sessionmaker[AsyncSession], tenant_id: UUID, settings: Settings
) -> None:
    async with factory() as session, session.begin():
        signature = provider_signature(_embeddings(settings), settings.embedding_model)
        incompatible = await session.scalar(select(func.count()).select_from(DocumentChunk).where(
            DocumentChunk.tenant_id == tenant_id, DocumentChunk.active.is_(True),
            or_(DocumentChunk.metadata_json["embedding_signature"].as_string().is_(None),
                DocumentChunk.metadata_json["embedding_signature"].as_string() != signature)))
        if incompatible:
            return  # Do not publish a manifest claiming a partially rebuilt index is compatible.
        total_documents = await session.scalar(
            select(func.count())
            .select_from(Document)
            .where(Document.tenant_id == tenant_id, Document.status == "ready")
        )
        total_chunks = await session.scalar(
            select(func.count())
            .select_from(DocumentChunk)
            .where(
                DocumentChunk.tenant_id == tenant_id,
                DocumentChunk.active.is_(True),
            )
        )
        session.add(
            IndexManifestRecord(
                tenant_id=tenant_id,
                embedding_model=settings.embedding_model,
                embedding_dimension=settings.embedding_dimension,
                chunker_version=CHUNKER_VERSION,
                parser_versions={
                    "_embedding_signature": signature,
                    "pdf": PdfParser.version,
                    "docx": DocxParser.version,
                    "spreadsheet": SpreadsheetParser.version,
                    "text": TextParser.version,
                },
                normalizer_version="german_normalizer:v1",
                total_documents=int(total_documents or 0),
                total_chunks=int(total_chunks or 0),
            )
        )
