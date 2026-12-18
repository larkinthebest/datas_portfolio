import json

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import ConfigurationError
from app.integrations.embeddings import (
    EmbeddingCache,
    OpenAIEmbeddingProvider,
    create_embedding_provider,
)


def provider(handler, *, cache=None, batch_size=64):
    p = OpenAIEmbeddingProvider(api_key="test-key", dimension=2, cache=cache, batch_size=batch_size)
    p._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return p


def response(inputs):
    return httpx.Response(
        200,
        json={
            "model": "text-embedding-3-large",
            "data": [
                {"index": i, "embedding": [float(i + 1), 0.5]} for i in reversed(range(len(inputs)))
            ],
        },
    )


async def test_batches_order_cache_and_query_without_prefix(tmp_path):
    calls = []

    def handler(request):
        body = json.loads(request.content)
        assert body["model"] == "text-embedding-3-large"
        assert body["dimensions"] == 2 and body["encoding_format"] == "float"
        assert request.headers["Authorization"] == "Bearer test-key"
        calls.append(body["input"])
        return response(body["input"])

    p = provider(handler, cache=EmbeddingCache(tmp_path / "vectors.sqlite"), batch_size=2)
    try:
        result = await p.embed_documents(["invoice", "rent", "invoice", "tax"])
        assert calls == [["invoice", "rent"], ["tax"]]
        assert result == [[1.0, 0.5], [2.0, 0.5], [1.0, 0.5], [1.0, 0.5]]
        assert await p.embed_query("rent") == [2.0, 0.5]
        assert len(calls) == 2
    finally:
        await p.close()


async def test_retry_transient_but_not_auth(monkeypatch):
    attempts = []

    async def sleep(delay):
        pass

    monkeypatch.setattr("app.integrations.embeddings.asyncio.sleep", sleep)

    def handler(request):
        attempts.append(1)
        if len(attempts) < 3:
            return httpx.Response(429)
        return response(["hello"])

    p = provider(handler)
    try:
        assert await p.embed_query("hello") == [1.0, 0.5]
        assert len(attempts) == 3
    finally:
        await p.close()
    attempts.clear()

    def forbidden(request):
        attempts.append(1)
        return httpx.Response(401)

    p = provider(forbidden)
    try:
        with pytest.raises(RuntimeError, match="HTTP 401"):
            await p.embed_query("hello")
        assert len(attempts) == 1
    finally:
        await p.close()


@pytest.mark.parametrize(
    "data",
    [
        [],
        [{"index": 1, "embedding": [1.0, 2.0]}],
        [{"index": 0, "embedding": [1.0]}],
        [{"index": 0, "embedding": ["bad", 2.0]}],
        [{"index": 0, "embedding": [True, 2.0]}],
    ],
)
async def test_rejects_malformed_response(data):
    p = provider(
        lambda request: httpx.Response(200, json={"model": "text-embedding-3-large", "data": data})
    )
    try:
        with pytest.raises(ValueError):
            await p.embed_query("hello")
    finally:
        await p.close()


async def test_empty_and_oversized_inputs_never_call_api():
    def handler(request):
        raise AssertionError("Should not call API")

    p = provider(handler)
    try:
        assert await p.embed_documents([]) == []
        with pytest.raises(ValueError, match="8191"):
            await p.embed_query(" ")
        with pytest.raises(ValueError, match="8191"):
            await p.embed_query(" token" * 8192)
    finally:
        await p.close()


def test_token_budget_splits_before_request_limit():
    p = OpenAIEmbeddingProvider(api_key="test", dimension=2, batch_size=64)
    batches = p._batches([" token" * 8000] * 40)
    assert [len(b) for b in batches] == [31, 9]


def test_configuration_requires_key_and_no_qwen():
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        OpenAIEmbeddingProvider(api_key="")
    with pytest.raises(ValueError):
        Settings(embedding_provider="local_qwen")
    with pytest.raises(ConfigurationError, match="AI_EXTERNAL"):
        create_embedding_provider(
            Settings(
                embedding_provider="openai",
                openai_api_key="test",
                ai_external_processing_enabled=False,
            )
        )
