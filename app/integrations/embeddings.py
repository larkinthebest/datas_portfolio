from __future__ import annotations

import asyncio
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Protocol

import httpx

from app.core.config import Settings
from app.core.exceptions import ConfigurationError


class EmbeddingProvider(Protocol):
    @property
    def dimension(self) -> int: ...

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class EmbeddingCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(sqlite3.connect(path, timeout=30)) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS embeddings (cache_key TEXT PRIMARY KEY, vector TEXT NOT NULL)"
            )

    def get_many(self, keys: list[str]) -> dict[str, list[float]]:
        result: dict[str, list[float]] = {}
        with closing(sqlite3.connect(self.path, timeout=30)) as connection:
            for start in range(0, len(keys), 256):
                batch = keys[start : start + 256]
                placeholders = ",".join("?" for _ in batch)
                for key, value in connection.execute(
                    f"SELECT cache_key, vector FROM embeddings WHERE cache_key IN ({placeholders})",  # noqa: S608
                    batch,
                ):
                    result[key] = json.loads(value)
        return result

    def put_many(self, values: dict[str, list[float]]) -> None:
        with closing(sqlite3.connect(self.path, timeout=30)) as connection, connection:
            connection.executemany(
                "INSERT OR REPLACE INTO embeddings(cache_key, vector) VALUES (?, ?)",
                (
                    (key, json.dumps(vector, separators=(",", ":")))
                    for key, vector in values.items()
                ),
            )

    def get(self, key: str) -> list[float] | None:
        return self.get_many([key]).get(key)

    def put(self, key: str, vector: list[float]) -> None:
        self.put_many({key: vector})


class OpenAIEmbeddingProvider:
    """OpenAI embeddings with token-aware batches, persistent cache and bounded retries."""

    url = "https://api.openai.com/v1/embeddings"
    input_policy = "cl100k_base:no-prefix:v1"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "text-embedding-3-large",
        dimension: int = 1024,
        batch_size: int = 64,
        cache: EmbeddingCache | None = None,
    ) -> None:
        if not api_key.strip():
            raise ConfigurationError("Set OPENAI_API_KEY in .env before using OpenAI embeddings")
        if model != "text-embedding-3-large" or not 1 <= dimension <= 3072:
            raise ConfigurationError("Expected text-embedding-3-large with 1..3072 dimensions")
        if not 1 <= batch_size <= 2048:
            raise ValueError("Embedding batch size must be between 1 and 2048")
        self.api_key, self.model, self._dimension = api_key, model, dimension
        self.batch_size, self.cache = batch_size, cache
        self._client: httpx.AsyncClient | None = None
        self._lock = asyncio.Lock()

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]

    def _cache_key(self, text: str) -> str:
        material = f"openai:{self.model}:{self.dimension}:{self.input_policy}:{text}"
        return hashlib.sha256(material.encode()).hexdigest()

    def _batches(self, texts: list[str]) -> list[list[str]]:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
        batches: list[list[str]] = []
        batch: list[str] = []
        tokens = 0
        for text in texts:
            size = len(encoding.encode(text, disallowed_special=()))
            if not text.strip() or not 1 <= size <= 8191:
                raise ValueError(
                    "Embedding input must contain 1..8191 tokens; split the source chunk"
                )
            if batch and (len(batch) >= self.batch_size or tokens + size > 250000):
                batches.append(batch)
                batch, tokens = [], 0
            batch.append(text)
            tokens += size
        if batch:
            batches.append(batch)
        return batches

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        async with self._lock:
            keys = [self._cache_key(text) for text in texts]
            cached = await asyncio.to_thread(self.cache.get_many, keys) if self.cache else {}
            missing = {
                key: value for key, value in zip(keys, texts, strict=True) if key not in cached
            }
            batches = await asyncio.to_thread(self._batches, list(missing.values()))
            for batch in batches:
                vectors = await self._request(batch)
                updates = {
                    self._cache_key(value): vector
                    for value, vector in zip(batch, vectors, strict=True)
                }
                if self.cache:
                    await asyncio.to_thread(self.cache.put_many, updates)
                cached.update(updates)
            return [cached[key] for key in keys]

    async def _request(self, texts: list[str]) -> list[list[float]]:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(30, connect=10))
        async with asyncio.timeout(120):
            for attempt in range(3):
                try:
                    response = await self._client.post(
                        self.url,
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json={
                            "model": self.model,
                            "dimensions": self.dimension,
                            "encoding_format": "float",
                            "input": texts,
                        },
                    )
                except httpx.RequestError as exc:
                    if attempt == 2:
                        raise RuntimeError(
                            "OpenAI embeddings connection failed after 3 attempts"
                        ) from exc
                    await asyncio.sleep(0.5 * 2**attempt)
                    continue
                if response.is_success:
                    break
                if response.status_code not in {429, 500, 502, 503, 504} or attempt == 2:
                    raise RuntimeError(
                        f"OpenAI embeddings returned HTTP {response.status_code}; check API key, quota and service status"
                    )
                try:
                    delay = min(20.0, max(0.5, float(response.headers.get("retry-after", "1"))))
                except ValueError:
                    delay = 0.5 * 2**attempt
                await asyncio.sleep(delay)
        payload = response.json()
        if payload.get("model") != self.model:
            raise ValueError("OpenAI returned an unexpected embedding model")
        data = payload.get("data", [])
        if len(data) != len(texts) or sorted(item.get("index", -1) for item in data) != list(
            range(len(texts))
        ):
            raise ValueError("OpenAI must return exactly one indexed vector per input")
        vectors = [item["embedding"] for item in sorted(data, key=lambda item: item["index"])]
        if any(
            not isinstance(vector, list)
            or len(vector) != self.dimension
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in vector
            )
            for vector in vectors
        ):
            raise ValueError("OpenAI embedding dimension or numeric value mismatch")
        return [[float(value) for value in vector] for vector in vectors]

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None


class FakeEmbeddingProvider:
    def __init__(self, dimension: int = 32) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha512(text.casefold().encode()).digest()
        raw = [float(digest[index % len(digest)] - 127) for index in range(self.dimension)]
        norm = math.sqrt(sum(value * value for value in raw)) or 1.0
        return [value / norm for value in raw]


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "fake":
        return FakeEmbeddingProvider(settings.embedding_dimension)
    if not settings.ai_external_processing_enabled:
        raise ConfigurationError("OpenAI embeddings require AI_EXTERNAL_PROCESSING_ENABLED=true")
    return OpenAIEmbeddingProvider(
        api_key=settings.openai_api_key.get_secret_value(),
        model=settings.embedding_model,
        dimension=settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
        cache=EmbeddingCache(settings.cache_dir / "openai-embeddings.sqlite3"),
    )


def provider_signature(provider: EmbeddingProvider, model: str) -> str:
    from app.services.fingerprint import fingerprint

    return fingerprint(
        {
            "provider": type(provider).__name__,
            "model": model,
            "dimension": provider.dimension,
            "endpoint": getattr(provider, "url", None),
            "input_policy": getattr(provider, "input_policy", None),
        }
    )
