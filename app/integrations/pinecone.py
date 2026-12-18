from __future__ import annotations

import asyncio
import json
import math
from typing import Any

from urllib3.exceptions import MaxRetryError, ProtocolError
from urllib3.exceptions import TimeoutError as TransportTimeoutError

from app.core.exceptions import ConfigurationError, DimensionMismatchError
from app.domain.models import DocumentChunk, RetrievalHit


def build_vector_metadata(
    chunk: DocumentChunk,
    *,
    tenant_id: str,
    document_version_id: str | None = None,
    file_name: str,
    drive_file_id: str,
    folder_path: str,
    document_type: str,
    language: str = "de",
    extra: dict[str, str | int | float | bool | None] | None = None,
) -> dict[str, str | int | float | bool]:
    metadata: dict[str, str | int | float | bool] = {
        "tenant_id": tenant_id,
        "document_id": str(chunk.document_id),
        # Deletion is performed with the PostgreSQL DocumentVersion UUID.  A
        # chunk's document_version is the Drive revision/hash used to make the
        # stable chunk ID, so it is not interchangeable with that UUID.
        "document_version_id": document_version_id or chunk.document_version,
        "chunk_id": chunk.chunk_id,
        "file_name": file_name,
        "drive_file_id": drive_file_id,
        "folder_path": folder_path,
        "document_type": document_type,
        "language": language,
        "content_hash": chunk.content_hash,
        "parser_version": chunk.parser_version,
        "chunker_version": chunk.chunker_version,
    }
    optional = {"embedding_signature": chunk.metadata.get("embedding_signature"), "page": chunk.page, "sheet": chunk.sheet, "row_from": chunk.row_from, "row_to": chunk.row_to, **(extra or {})}
    metadata.update({key: value for key, value in optional.items() if value is not None})
    return metadata


class PineconeVectorStore:
    def __init__(
        self,
        *,
        api_key: str,
        index_name: str,
        expected_dimension: int,
        host: str = "",
        namespace_prefix: str = "ragbot",
    ) -> None:
        if not api_key or not index_name:
            raise ConfigurationError("Pinecone API key and index name are required")
        from pinecone import Pinecone

        self.client = Pinecone(api_key=api_key)
        self.index_name = index_name
        self.expected_dimension = expected_dimension
        self.namespace_prefix = namespace_prefix
        self._host = host
        self._index: Any | None = None

    async def validate_dimension(self) -> None:
        description = await asyncio.to_thread(self.client.describe_index, self.index_name)
        actual = int(description.dimension)
        if actual != self.expected_dimension:
            raise DimensionMismatchError(
                f"Pinecone index dimension is {actual}, embedding provider dimension is "
                f"{self.expected_dimension}. Create a separate compatible index; production index "
                "was not modified."
            )
        self._host = self._host or str(description.host)
        self._index = self.client.Index(host=self._host)

    async def upsert(
        self,
        vectors: list[tuple[str, list[float], dict[str, Any]]],
        *,
        tenant_id: str,
    ) -> None:
        index = self._ready_index()
        if any(len(vector) != self.expected_dimension for _, vector, _ in vectors):
            raise DimensionMismatchError("Attempted to upsert a vector with an invalid dimension")
        batch: list[dict[str, Any]] = []
        size = 0
        for item_id, vector, metadata in vectors:
            if not all(math.isfinite(value) for value in vector):
                raise ValueError("Non-finite vector value")
            record = {"id": item_id, "values": vector, "metadata": metadata}
            record_size = len(json.dumps(record, ensure_ascii=True).encode()) + 2
            if record_size > 1_800_000:
                raise ValueError("A single vector exceeds the request size limit")
            if batch and (len(batch) >= 200 or size + record_size > 1_800_000):
                await self._call(index.upsert, vectors=batch, namespace=self._namespace(tenant_id))
                batch, size = [], 0
            batch.append(record)
            size += record_size
        if batch:
            await self._call(index.upsert, vectors=batch, namespace=self._namespace(tenant_id))

    @staticmethod
    async def _call(function: Any, **kwargs: Any) -> Any:
        for attempt in range(3):
            try:
                return await asyncio.wait_for(asyncio.to_thread(function, _request_timeout=30, **kwargs), timeout=60)
            except Exception as exc:
                status = getattr(exc, "status", None)
                cause = exc.reason if isinstance(exc, MaxRetryError) else exc
                transient = isinstance(cause, (TimeoutError, ConnectionError, TransportTimeoutError, ProtocolError))
                if attempt == 2 or (status not in {429, 500, 502, 503, 504} and not transient):
                    raise
                await asyncio.sleep(0.5 * 2**attempt)
        raise RuntimeError("Unreachable")

    async def query(
        self,
        vector: list[float],
        *,
        tenant_id: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalHit]:
        if self._index is None:
            await self.validate_dimension()
        index = self._ready_index()
        response = await self._call(
            index.query,
            vector=vector,
            top_k=top_k,
            namespace=self._namespace(tenant_id),
            filter={**(filters or {}), "tenant_id": tenant_id},
            include_metadata=True,
        )
        return [
            RetrievalHit(
                chunk_id=str(match.metadata["chunk_id"]),
                score=float(match.score),
                source="semantic",
                metadata=dict(match.metadata),
            )
            for match in response.matches
        ]

    async def delete_version(self, *, tenant_id: str, document_version_id: str) -> None:
        index = self._ready_index()
        await self._call(
            index.delete,
            filter={"tenant_id": tenant_id, "document_version_id": document_version_id},
            namespace=self._namespace(tenant_id),
        )

    def _ready_index(self) -> Any:
        if self._index is None:
            raise ConfigurationError("Call validate_dimension before using Pinecone")
        return self._index

    def _namespace(self, tenant_id: str) -> str:
        return f"{self.namespace_prefix}:{tenant_id}"
