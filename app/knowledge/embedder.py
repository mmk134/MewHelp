"""Async client for the OpenAI-compatible BGE-M3 embeddings API.

The provider exposes ``POST {base_url}/embeddings`` and returns L2-normalized
vectors for ``BAAI/bge-m3``.  The client stays deliberately thin: plain
``httpx.AsyncClient``, sequential batches, and a small bounded retry loop.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

_RETRY_BACKOFF_SECONDS = 0.5


class EmbeddingError(Exception):
    """Raised when the embedding provider fails or returns an invalid payload."""


class EmbeddingClient:
    """Client for an OpenAI-compatible embeddings endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        dimension: int,
        batch_size: int = 16,
        timeout: float = 30.0,
        max_attempts: int = 3,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dimension = dimension
        self.batch_size = batch_size
        self.max_attempts = max_attempts
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
        )

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed ``texts`` in order, requesting ``batch_size`` chunks in turn."""
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            vectors.extend(await self._embed_batch(batch))
        return vectors

    async def aclose(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        payload = {"model": self.model, "input": batch, "encoding_format": "float"}
        last_error = ""
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = await self._client.post("/embeddings", json=payload)
            except httpx.TimeoutException as exc:
                last_error = type(exc).__name__
                logger.warning(
                    "embedding request timed out: attempt=%s batch_size=%s",
                    attempt,
                    len(batch),
                )
            except httpx.HTTPError as exc:
                raise EmbeddingError(
                    f"embedding request failed: {type(exc).__name__}"
                ) from exc
            else:
                if 400 <= response.status_code < 500:
                    raise EmbeddingError(
                        f"embedding request failed with status {response.status_code}"
                    )
                if response.status_code >= 500:
                    last_error = f"status {response.status_code}"
                    logger.warning(
                        "embedding request failed: status=%s attempt=%s batch_size=%s",
                        response.status_code,
                        attempt,
                        len(batch),
                    )
                else:
                    return self._parse(response, expected=len(batch))
            if attempt < self.max_attempts:
                await asyncio.sleep(_RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1))
        raise EmbeddingError(
            f"embedding request failed after {self.max_attempts} attempts: {last_error}"
        )

    def _parse(self, response: httpx.Response, *, expected: int) -> list[list[float]]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise EmbeddingError("embedding response is not valid JSON") from exc
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            raise EmbeddingError("embedding response is missing 'data'")
        if len(data) != expected:
            raise EmbeddingError(
                f"embedding response has {len(data)} vectors, expected {expected}"
            )
        # The provider may return items out of order; honour ``index`` when every
        # item carries one, otherwise trust the response order.
        if all(isinstance(item, dict) and "index" in item for item in data):
            try:
                data = sorted(data, key=lambda item: int(item["index"]))
            except (TypeError, ValueError, KeyError) as exc:
                raise EmbeddingError(
                    "embedding response has a malformed 'index' field; "
                    "expected an integer"
                ) from exc
        vectors: list[list[float]] = []
        for item in data:
            embedding = item.get("embedding") if isinstance(item, dict) else None
            if not isinstance(embedding, list) or len(embedding) != self.dimension:
                raise EmbeddingError(
                    f"embedding vector does not have {self.dimension} dimensions"
                )
            try:
                vectors.append([float(value) for value in embedding])
            except (TypeError, ValueError) as exc:
                raise EmbeddingError("embedding vector contains a non-numeric value") from exc
        return vectors


def build_embedding_client(settings: Settings) -> EmbeddingClient:
    """Build an :class:`EmbeddingClient` from application settings."""
    return EmbeddingClient(
        base_url=settings.embedding_base_url,
        api_key=settings.embedding_api_key.get_secret_value(),
        model=settings.embedding_model,
        dimension=settings.embedding_dimension,
    )
