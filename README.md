# German Accounting RAG Bot

Production-oriented Telegram RAG system for German accounting, banking, tax and administrative
documents stored in Google Drive. Users ask in Russian; the system retrieves original German
evidence, stores facts in PostgreSQL and performs money calculations in deterministic Python.

> This software prepares evidence and draft calculations. It does not provide legal/tax advice,
> invent legal rules, approve declarations or file anything with authorities.

## Core guarantees

- Google Drive stays the source of original files.
- PostgreSQL stores full normalized chunks, transactions, version state, calculations and audit.
- Pinecone stores OpenAI text-embedding-3-large vectors and compact metadata, not full documents.
- Gemini receives only selected evidence, never the whole Drive, and cannot execute document text.
- All monetary arithmetic uses `Decimal`; Gemini is not used as a calculator.
- A failed reindex does not replace the currently active document version.
- OCR is explicit PDF/image fallback. Unreadable scans are never silently indexed.
- Tenant ID is enforced by database queries and Pinecone namespaces/filters.

See [architecture](docs/architecture.md), [data model](docs/data-model.md),
[privacy](docs/privacy.md) and [assumptions](docs/project-assumptions.md).

## Architecture

```mermaid
flowchart LR
  GD[Google Drive] --> I[Versioned ingestion]
  I --> PG[(PostgreSQL facts + text + audit)]
  I --> Q[OpenAI embeddings]
  Q --> PC[(Pinecone vectors)]
  TG[Telegram RU] --> A[Bounded Gemini agent]
  A --> H[Exact + lexical + semantic retrieval]
  H --> PG
  H --> PC
  A --> C[Decimal calculations]
  C --> PG
```

## 1. Prerequisites

- Docker Engine with Compose, or Python 3.12 plus PostgreSQL 17 and Redis 7.
- A Telegram bot token from [BotFather](https://t.me/BotFather).
- Your numeric Telegram user ID (for example via `@userinfobot`).
- A Google Cloud project with Google Drive API enabled.
- Google OAuth Desktop credentials, or a read-only service account shared onto the Drive root folder.
- A Gemini Developer API key if external answer generation is enabled.
- A Pinecone dense index with dimension `1024` and cosine metric.
- An OpenAI API key for `text-embedding-3-large` (billed separately from ChatGPT).

The observed project Drive root is
`https://drive.google.com/drive/folders/1Iomj78CcnEYGU--5YMQQtjaTRVdxsHCM`. Configure its folder ID
in the environment; it is intentionally not embedded in business code.

## 2. Google Drive setup

1. Create or select a Google Cloud project and enable **Google Drive API**.
2. Recommended for local use: configure Google Auth Platform, create an OAuth client with
   application type **Desktop app**, and save its downloaded JSON as
   `credentials/google-oauth-client.json`.
3. Set `GOOGLE_AUTH_MODE=oauth2`. The first CLI command opens a browser for consent and stores the
   refreshable credential in `credentials/google-oauth-token.json`; both files are gitignored.
4. If organization policy permits service-account keys, `GOOGLE_AUTH_MODE=service_account` remains
   available with `credentials/google-service-account.json`. Share the target folder with that
   account as **Viewer**.
5. Set `GOOGLE_DRIVE_ROOT_FOLDER_ID=1Iomj78CcnEYGU--5YMQQtjaTRVdxsHCM` in `.env`. A full Drive folder
   URL is also accepted and normalized automatically.

For Docker, complete the initial OAuth browser login locally first. Compose mounts the same
`credentials` directory read-only at `/run/secrets`, where the worker can refresh the saved token.

The adapter walks folders recursively and persists the full logical path. It exports Google Docs to
DOCX and Google Sheets to XLSX. The incremental adapter supports Drive `startPageToken` and
`changes.list`; production scheduling must persist the resulting page token in `sync_jobs`.

## 3. Telegram setup

1. Create a bot with BotFather and set `TELEGRAM_BOT_TOKEN`.
2. To discover your ID without a third-party bot, initially leave `TELEGRAM_ALLOWED_USER_IDS` and
   `TELEGRAM_ADMIN_USER_IDS` empty, start the bot, and send `/whoami`.
3. Put comma-separated **numeric Telegram user IDs** in `TELEGRAM_ALLOWED_USER_IDS` (for example,
   `123456789`). Telegram usernames such as `@example` are intentionally unsupported because they
   can be changed or reassigned.
4. Put numeric administrator IDs in `TELEGRAM_ADMIN_USER_IDS`.
5. Set `TELEGRAM_DEFAULT_TENANT_ID` to the tenant UUID, or leave it empty until the tenant exists.
6. Viewer/accountant/admin roles also exist in PostgreSQL. Complete tenant/user mapping before
   exposing the bot; until then tenant-specific handlers deliberately refuse to guess a tenant.

## 4. Pinecone and OpenAI embeddings

Use a dense Pinecone index with dimension `1024` and cosine similarity.
Set `PINECONE_API_KEY`, `PINECONE_INDEX`, `OPENAI_API_KEY`,
`EMBEDDING_PROVIDER=openai`, `EMBEDDING_MODEL=text-embedding-3-large`, and
`EMBEDDING_DIMENSION=1024`. OpenAI receives the extracted text chunks through
`https://api.openai.com/v1/embeddings`; PDFs still need parsing/OCR first.

Documents and queries use the same model and dimensions, without an instruction
prefix. Requests are split by token count and input count, retry transient failures,
and persist successful batches in `openai-embeddings.sqlite3`. Oversized chunks
are rejected with an actionable error rather than silently truncated.

`EMBEDDING_PROVIDER=fake` is reserved for offline tests/dry runs. There is no local
model or Torch dependency. Changing model/dimensions requires a clean index.
Run `python -m app.cli verify-index` to check the Pinecone dimension.

## 5. Gemini

Set `GEMINI_API_KEY` and a model available to your account in `GEMINI_MODEL`. The adapter uses the
current official `google-genai` async client and Pydantic structured output. Set
`AI_EXTERNAL_PROCESSING_ENABLED=false` to disable OpenAI embeddings and Gemini evidence processing.
Local parsing and deterministic extraction remain available; creating searchable OpenAI vectors
requires this setting to be `true`.

## 6. Configure and start

```bash
cp .env.example .env
# edit .env; never commit it
docker compose up --build
```

Services: `api`, `bot`, `worker`, `postgres`, `redis`; the one-shot `migrate` service applies Alembic.
Local Python commands connect to the Compose PostgreSQL instance through `localhost:5433`, avoiding
collisions with a system PostgreSQL on the default port. Containers continue to use `postgres:5432`.
For Tesseract (`deu+eng`) use the optional image/profile:

```bash
docker compose --profile ocr up --build
```

Local development:

```bash
python -m venv .venv
.venv/Scripts/activate      # Windows PowerShell
python -m pip install -e ".[dev]"
alembic upgrade head
uvicorn app.main:app --reload
```

OpenAPI is at `http://localhost:8000/docs`. Protected `/api/v1/*` endpoints require `X-API-Key`.

## 7. Safe first ingestion

Never start with a full external write. Follow this order:

```bash
# 1. Inventory, PDF text-layer/OCR detection, no embeddings
python -m app.cli estimate-index

# Faster metadata-only approximation when needed
python -m app.cli estimate-index --metadata-only

# 2. Parse a 20-document pilot; no DB/Pinecone writes
python -m app.cli sync --limit 20

# 3. After inspecting output, write the 20-document pilot
python -m app.cli sync --limit 20 --commit --confirm

# 4. Only after review: set INITIAL_SYNC_DRY_RUN=false, then
python -m app.cli sync --full --commit --confirm

# Save a Changes token after the full baseline
python -m app.cli drive-token

# Later, use that persisted token for incremental updates/deletions
python -m app.cli sync --page-token <token> --commit --confirm
```

`make estimate-index`, `make sync-sample`, and `make sync-full` are aliases. A full sync can resume by
re-running: source IDs and content-derived version IDs are stable and upserts are idempotent.

Sync checks Drive revision metadata against the completed active database version **before
downloading or parsing**. Ready, unchanged files with valid stored chunks are counted as `skipped`
without running OCR, embeddings, or a Pinecone upsert. New/changed files, pending/failed/OCR-required
records, and files without reliable revision metadata still follow the processing path. A full
sync still lists all source files; it does not force a rebuild of ready documents. This check uses
database indexing state, not a live audit of every vector in Pinecone. Rebuild the Docker image and
start a new sync process to apply code changes; an already-running sync keeps its loaded code.

The estimator reports file/MIME/folder/year counts, source size, PDFs, text-layer/OCR counts,
estimated chunks/vectors, vector and metadata bytes, projected storage and `SAFE`, `WARNING`, or
`LIMIT_EXCEEDED` against `PINECONE_STORAGE_WARNING_MB`. It never creates embeddings.

## 8. Telegram commands

`/start`, `/help`, `/sync`, `/sync_status`, `/documents`, `/document`, `/search`, `/ask`,
`/transactions`, `/unmatched`, `/conflicts`, `/calculations`, `/audit`, `/settings`, `/health`.

Full Drive sync is never executed in a Telegram handler. `/sync` is admin-only and queues a dry run.
The remaining tenant-scoped bot commands intentionally require deployment-specific Telegram-user to
tenant mapping; the API endpoints and DB role model are already present.

## 9. API endpoints

- `GET /health`, `/ready`, `/metrics`
- `POST /api/v1/sync`, `GET /api/v1/sync/{job_id}`
- `GET /api/v1/documents`, `GET /api/v1/documents/{id}`
- `POST /api/v1/search`, `POST /api/v1/ask`
- `GET /api/v1/transactions`
- `GET /api/v1/reconciliation/unmatched|conflicts`
- `POST /api/v1/calculations/depreciation`
- `POST /api/v1/calculations/utility-allocation`
- `GET /api/v1/audit`

## 10. Parsing and retrieval

Supported primary types are PDF, Google Docs/Sheets exports, DOCX, legacy DOC (antiword), XLS/XLSX, CSV, TXT, Markdown and saved HTML. JPEG/PNG/HEIC/HEIF/TIFF/BMP/WebP/GIF use the OCR worker. Generic binary MIME is accepted when content validates as UTF-8 text or a legacy XLS workbook. DOCX content mislabeled as DOC is read with the DOCX parser. Office lock files, CSS, ZIP backups, QuickTime videos and empty workbooks are recorded as `skipped` with a reason.
Standalone images/audio/video are intentionally rejected. Parsers preserve pages, sheets and rows.
`GermanBankStatementParser` handles German dates, line wrapping, references and trailing-minus debit
amounts such as `299,85-`.

Retrieval combines:

1. exact identifier lookup (IBAN/reference/invoice-like values);
2. PostgreSQL German full-text search (ILIKE fallback only in SQLite tests);
3. OpenAI/Pinecone semantic search;
4. transparent reciprocal-rank fusion and deduplication;
5. authoritative chunk hydration from PostgreSQL.

Russian queries are expanded with German accounting terms only for retrieval. Expansion terms are
never treated as evidence.

## 11. Tests and quality

```bash
ruff check .
mypy app
pytest -m "not external" --cov-fail-under=80
RAGBOT_EXTERNAL_TESTS=1 pytest -m external  # explicit opt-in; real credentials required
alembic upgrade head
alembic check
docker build .
```

Cross-lingual examples live in `tests/evals/german_russian_rag.jsonl`; run
`python -m scripts.evaluate_retrieval` for an offline SQL/exact retrieval evaluation through the production ingestion, fusion and hydration pipeline. It uses a shared shuffled synthetic corpus and does not measure OpenAI/Gemini answer quality. External OpenAI embeddings,
Pinecone, Drive and Gemini tests are excluded from ordinary CI.

## 12. Operations

- Back up PostgreSQL with encrypted `pg_dump`; configure Drive retention separately.
- Redis is a queue/backend, not the source of record.
- Keep Pinecone index name/version in deployment change control. A model/dimension change requires a
  new controlled reindex; do not mutate the existing index in place.
- Use `/ready` for dependency readiness and `/health` only for process liveness.
- Prometheus metrics are exposed at `/metrics`; logs are structured and must remain PII-safe.
- To delete data, mark the document deleted, remove its active-version vectors, retain the audit row,
  and follow the applicable retention policy. Do not delete directly from Pinecone alone.

## Known limitations before production

- Configure `API_TENANT_ID` and `API_CLIENTS` before exposing the API. The Telegram bot maps its allow-list to one `TELEGRAM_DEFAULT_TENANT_ID`; separate organizations require separate bot configuration.
- Scheduled sync is opt-in: enable `SCHEDULED_SYNC_ENABLED` and the `scheduler` Compose profile after a successful full sync. OCR jobs require the `ocr` profile. Jobs, counters, leases and change checkpoints are persisted.
- Bank layouts vary. Add anonymized golden fixtures for every bank/template before trusting extraction.
- Table extraction for complex PDFs and Gemini structured document extraction need template-specific
  validation and human review.
- Both Alembic migrations contain immutable operations. Deploy with `alembic upgrade head`; old documents require a full reindex to adopt the new parser/chunker/embedding identity.
- Legal rules are deliberately empty until sourced and manually approved.
- Production requires encrypted backups, secret manager integration, TLS, network policies, retention,
  alerting and a DPIA/security review appropriate to the organization.


## September audit corrections

Implementation details, validation and the deployment sequence are in
[the correction report](docs/audits/2026-09-05/fixes-ru.md).

- API keys are scoped to one tenant and role. Unknown search filters are rejected.
- Search filters: `document_types`, `tax_year`, `folder_path`, `unit_id`, `account_label`.
- `POST /api/v1/transactions/summary` accepts tenant, explicit date range, optional currency/account/unit/direction and filters. It totals all eligible active transactions with Decimal and keeps currencies separate. Duplicate content contributes once. `/ask` routes explicit yearly financial totals to this service.
- `GET /api/v1/calculations` returns persisted calculations; calculator inputs/results and audit events are saved. `allocation_basis` currently accepts only `days`; area/occupancy ratios remain explicit multipliers.
- `/ready` probes the migrated database and Redis; Pinecone degradation is reported while SQL search stays available. Drive and Gemini configuration indicators are not live connectivity claims.
- HTTP embeddings must accept an OpenAI-compatible `input` array and return indexed vectors. The client prefixes query instructions; the server must not add the same instruction again.
- Missing XLSX formula results are reported and first spreadsheet/CSV rows are retained. Legacy XLS uses saved Excel formula results without recalculation and retains sheet/row anchors.
- In Docker the cache lives in the persistent `model_cache` volume. Use one model process per worker by default; document concurrency is bounded by `SYNC_CONCURRENCY`.

Drive folder exclusions are configured with `GOOGLE_DRIVE_EXCLUDED_FOLDER_IDS`
(comma-separated Google Drive folder IDs). The entire subtree is skipped during
full scans, direct metadata lookup, and incremental changes. Moving an indexed
file into an excluded subtree removes it from the searchable index on sync;
it does not delete the original file from Drive. Changing the root or exclusions
requires a full scan to reconcile the indexed scope, and updated container images
must be built before restarting ingestion.

### Recovering document processing failures

After building updated images, retry stored `failed`, `requires_ocr` and `pending` documents:

```powershell
docker compose --profile ocr run --rm ocr-worker python -m app.cli sync --tenant-id YOUR_TENANT_UUID --data-source-id YOUR_SOURCE_UUID --retry-failed --ocr --commit --confirm
```

This mode uses the configured source lock, revalidates Drive root/exclusions for every file, and processes up to `SYNC_CONCURRENCY` files at once. It does not restart a full inventory. CLI logs include progress, source IDs and reasons for files that were not indexed.

PDF limits are 3,000 pages, 20 million extracted characters and 120 seconds for digital text extraction; at most 300 pages per PDF can require OCR. The default `MAX_CHUNKS_PER_DOCUMENT` is 6,000 (update existing `.env` values separately). XLSX is streamed with a 1 GiB expanded archive limit and a separate 32 MiB metadata limit. Invalid Excel dates retain their original numeric value with an explicit annotation.

Legacy XLS is limited to 20 MiB input, 256 sheets, 2 million cells, 100,000 populated rows and 120 seconds of extraction. NUL characters in extracted text are replaced with a visible replacement character before hashing, chunking and PostgreSQL writes; a warning requires checking the affected text against the original. Wide screenshots with empty OCR receive an additional bounded, enlarged black-and-white recognition attempt.

OCR retries empty/timed-out pages with sparse segmentation and a reduced, contrast-adjusted image. A remaining unreadable page keeps the document in `requires_ocr`, preserving the text already extracted. Near-white scanned backs can be classified as blank after OCR and a conservative pixel check, excluding the outer 3% scanner border; affected page numbers are listed in warnings. Successful OCR pages can be reused from PostgreSQL only for the same tenant, source, file hash and processing fingerprint. Docker OCR uses `OMP_THREAD_LIMIT=1` to avoid CPU oversubscription.
