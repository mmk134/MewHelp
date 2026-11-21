import asyncio
import json
import logging

import httpx
import pytest

from app.knowledge.embedder import (
    EmbeddingClient,
    EmbeddingError,
    build_embedding_client,
)

DIMENSION = 4


def _embedding_handler(vectors: list[list[float]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"embedding": vector, "index": index}
                    for index, vector in enumerate(vectors)
                ]
            },
        )

    return httpx.MockTransport(handler)


async def test_embed_batches_and_preserves_order():
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body["input"])
        return httpx.Response(
            200,
            json={
                "data": [
                    {"embedding": [float(len(t))] * DIMENSION, "index": i}
                    for i, t in enumerate(body["input"])
                ]
            },
        )

    client = EmbeddingClient(
        base_url="http://e.local/v1",
        api_key="k",
        model="BAAI/bge-m3",
        dimension=DIMENSION,
        batch_size=2,
        transport=httpx.MockTransport(handler),
    )
    try:
        vectors = await client.embed(["a", "bb", "ccc"])
    finally:
        await client.aclose()

    assert [len(call) for call in calls] == [2, 1]
    assert calls == [["a", "bb"], ["ccc"]]
    assert vectors == [[1.0] * 4, [2.0] * 4, [3.0] * 4]


async def test_embed_sends_openai_compatible_request():
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers["Authorization"]
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200, json={"data": [{"embedding": [0.5] * DIMENSION, "index": 0}]}
        )

    client = EmbeddingClient(
        base_url="http://e.local/v1",
        api_key="sk-test-key",
        model="BAAI/bge-m3",
        dimension=DIMENSION,
        transport=httpx.MockTransport(handler),
    )
    try:
        await client.embed(["hello"])
    finally:
        await client.aclose()

    assert captured["url"] == "http://e.local/v1/embeddings"
    assert captured["authorization"] == "Bearer sk-test-key"
    assert captured["body"] == {
        "model": "BAAI/bge-m3",
        "input": ["hello"],
        "encoding_format": "float",
    }


async def test_embed_sorts_by_index_when_provider_returns_it():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"embedding": [2.0] * DIMENSION, "index": 1},
                    {"embedding": [1.0] * DIMENSION, "index": 0},
                ]
            },
        )

    client = EmbeddingClient(
        base_url="http://e.local/v1",
        api_key="k",
        model="BAAI/bge-m3",
        dimension=DIMENSION,
        transport=httpx.MockTransport(handler),
    )
    try:
        assert await client.embed(["a", "b"]) == [
            [1.0] * DIMENSION,
            [2.0] * DIMENSION,
        ]
    finally:
        await client.aclose()


async def test_embed_keeps_response_order_without_index():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"embedding": [2.0] * DIMENSION},
                    {"embedding": [1.0] * DIMENSION},
                ]
            },
        )

    client = EmbeddingClient(
        base_url="http://e.local/v1",
        api_key="k",
        model="BAAI/bge-m3",
        dimension=DIMENSION,
        transport=httpx.MockTransport(handler),
    )
    try:
        assert await client.embed(["a", "b"]) == [
            [2.0] * DIMENSION,
            [1.0] * DIMENSION,
        ]
    finally:
        await client.aclose()


async def test_embed_non_numeric_index_raises_embedding_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"data": [{"embedding": [0.0] * DIMENSION, "index": "zero"}]},
        )

    client = EmbeddingClient(
        base_url="http://e.local/v1",
        api_key="k",
        model="BAAI/bge-m3",
        dimension=DIMENSION,
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(EmbeddingError, match="index"):
            await client.embed(["x"])
    finally:
        await client.aclose()


async def test_embed_retries_then_succeeds():
    state = {"n": 0}

    def handler(request):
        state["n"] += 1
        if state["n"] < 3:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(
            200, json={"data": [{"embedding": [0.0] * DIMENSION, "index": 0}]}
        )

    client = EmbeddingClient(
        base_url="http://e.local/v1",
        api_key="k",
        model="BAAI/bge-m3",
        dimension=DIMENSION,
        batch_size=8,
        transport=httpx.MockTransport(handler),
    )
    try:
        assert await client.embed(["x"]) == [[0.0] * DIMENSION]
    finally:
        await client.aclose()

    assert state["n"] == 3


async def test_embed_retries_timeouts_with_exponential_backoff(monkeypatch):
    delays: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    state = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["n"] += 1
        if state["n"] < 3:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(
            200, json={"data": [{"embedding": [0.0] * DIMENSION, "index": 0}]}
        )

    client = EmbeddingClient(
        base_url="http://e.local/v1",
        api_key="k",
        model="BAAI/bge-m3",
        dimension=DIMENSION,
        transport=httpx.MockTransport(handler),
    )
    try:
        assert await client.embed(["x"]) == [[0.0] * DIMENSION]
    finally:
        await client.aclose()

    assert state["n"] == 3
    assert delays == [0.5, 1.0]


async def test_embed_gives_up_after_max_attempts(monkeypatch):
    delays: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    state = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["n"] += 1
        return httpx.Response(503, json={"error": "unavailable"})

    client = EmbeddingClient(
        base_url="http://e.local/v1",
        api_key="k",
        model="BAAI/bge-m3",
        dimension=DIMENSION,
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(EmbeddingError) as exc_info:
            await client.embed(["x"])
    finally:
        await client.aclose()

    assert state["n"] == 3
    assert delays == [0.5, 1.0]
    assert "503" in str(exc_info.value)


async def test_embed_client_error_raises_without_retry():
    state = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["n"] += 1
        return httpx.Response(401, json={"error": "unauthorized"})

    client = EmbeddingClient(
        base_url="http://e.local/v1",
        api_key="k",
        model="BAAI/bge-m3",
        dimension=DIMENSION,
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(EmbeddingError) as exc_info:
            await client.embed(["x"])
    finally:
        await client.aclose()

    assert state["n"] == 1
    assert "401" in str(exc_info.value)


async def test_embed_dimension_mismatch_raises():
    client = EmbeddingClient(
        base_url="http://e.local/v1",
        api_key="k",
        model="BAAI/bge-m3",
        dimension=DIMENSION,
        transport=_embedding_handler([[0.0] * 3]),
    )
    try:
        with pytest.raises(EmbeddingError):
            await client.embed(["x"])
    finally:
        await client.aclose()


async def test_embed_vector_count_mismatch_raises():
    client = EmbeddingClient(
        base_url="http://e.local/v1",
        api_key="k",
        model="BAAI/bge-m3",
        dimension=DIMENSION,
        batch_size=8,
        transport=_embedding_handler([[0.0] * DIMENSION]),
    )
    try:
        with pytest.raises(EmbeddingError):
            await client.embed(["a", "b"])
    finally:
        await client.aclose()


async def test_embed_empty_short_circuits():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"data": []})

    client = EmbeddingClient(
        base_url="http://e.local/v1",
        api_key="k",
        model="BAAI/bge-m3",
        dimension=DIMENSION,
        transport=httpx.MockTransport(handler),
    )
    try:
        assert await client.embed([]) == []
    finally:
        await client.aclose()

    assert calls == []


async def test_aclose_closes_underlying_client():
    client = EmbeddingClient(
        base_url="http://e.local/v1",
        api_key="k",
        model="BAAI/bge-m3",
        dimension=DIMENSION,
        transport=_embedding_handler([[0.0] * DIMENSION]),
    )
    await client.aclose()
    assert client._client.is_closed is True


async def test_build_embedding_client_uses_settings(settings):
    client = build_embedding_client(settings)
    try:
        assert client.base_url == "http://embed.local/v1"
        assert client._client.headers["authorization"] == "Bearer sk-test"
        assert client.model == "BAAI/bge-m3"
        assert client.dimension == 1024
        assert client.batch_size == 16
    finally:
        await client.aclose()


async def test_embed_logs_metadata_but_not_secrets(caplog):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"data": [{"embedding": [0.0] * DIMENSION, "index": 0}]}
        )

    client = EmbeddingClient(
        base_url="http://e.local/v1",
        api_key="sk-do-not-log",
        model="BAAI/bge-m3",
        dimension=DIMENSION,
        transport=httpx.MockTransport(handler),
    )
    try:
        with caplog.at_level(logging.DEBUG):
            await client.embed(["private customer question"])
    finally:
        await client.aclose()

    assert "sk-do-not-log" not in caplog.text
    assert "private customer question" not in caplog.text
