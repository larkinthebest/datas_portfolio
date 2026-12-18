from typing import Any

import pytest
from urllib3.exceptions import MaxRetryError, NewConnectionError, SSLError

from app.integrations.pinecone import PineconeVectorStore


async def test_retries_wrapped_connection_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = 0
    delays = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    def request(**kwargs: Any) -> str:
        nonlocal attempts
        attempts += 1
        assert kwargs['_request_timeout'] == 30
        if attempts < 3:
            raise MaxRetryError(None, '/vectors/upsert', NewConnectionError(None, 'Connection refused'))
        return 'ok'

    monkeypatch.setattr('app.integrations.pinecone.asyncio.sleep', sleep)
    assert await PineconeVectorStore._call(request) == 'ok'
    assert attempts == 3
    assert delays == [0.5, 1.0]


@pytest.mark.parametrize('error', [PermissionError('forbidden'), MaxRetryError(None, '/', SSLError('certificate failed'))])
async def test_does_not_retry_permanent_errors(error: Exception) -> None:
    attempts = 0

    def request(**kwargs: Any) -> None:
        nonlocal attempts
        attempts += 1
        raise error

    with pytest.raises(type(error)):
        await PineconeVectorStore._call(request)
    assert attempts == 1


async def test_connection_retries_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = 0

    async def sleep(delay: float) -> None:
        pass

    def request(**kwargs: Any) -> None:
        nonlocal attempts
        attempts += 1
        raise MaxRetryError(None, '/', NewConnectionError(None, 'Connection refused'))

    monkeypatch.setattr('app.integrations.pinecone.asyncio.sleep', sleep)
    with pytest.raises(MaxRetryError):
        await PineconeVectorStore._call(request)
    assert attempts == 3
