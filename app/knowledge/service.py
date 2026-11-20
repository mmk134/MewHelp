"""Process-level composition root for the online knowledge service.

Chat rebuilds the tool registry every turn, so the embedding HTTP client and the
Milvus Lite store must not be rebuilt per turn: a Milvus Lite store holds an
exclusive lock on its data directory, and reconnecting per turn would be slow.
:func:`get_knowledge_service` therefore caches one service per settings identity,
and :func:`reset_knowledge_service` clears that cache for tests.

The collection is ensured inside :func:`build_knowledge_service`, right after the
store is constructed: a knowledge base that was never built (no ``knowledge``
collection yet) gets an empty collection then, so the first ``query_faq`` answers
``found=false`` instead of raising and breaking the chat stream.  Construction is
the only blocking part of the online path; it runs once per process, on the first
``query_faq`` call, because the tool resolves the service lazily.
"""

from __future__ import annotations

import asyncio
from typing import Hashable

from app.config import Settings
from app.db.engine import get_sessionmaker
from app.knowledge.embedder import EmbeddingClient, build_embedding_client
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.retrieval import KnowledgeRetriever


class KnowledgeService:
    """The embedder / store / retriever triple shared by the online path."""

    def __init__(
        self,
        embedder: EmbeddingClient,
        store: KnowledgeVectorStore,
        retriever: KnowledgeRetriever,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.retriever = retriever

    async def aclose(self) -> None:
        """Close the HTTP client and the Milvus store (both owned by the service)."""
        await self.embedder.aclose()
        await asyncio.to_thread(self.store.close)


def build_knowledge_service(settings: Settings) -> KnowledgeService:
    """Build the online dependencies from ``settings`` eagerly.

    ``ensure_collection`` is the one eager step: it validates/loads an existing
    collection or creates it, so the service handed out is immediately usable.
    If it fails, the freshly opened store is closed again before the error
    propagates, so a retry does not run into a leaked client on the same data
    directory.
    """
    embedder = build_embedding_client(settings)
    store = KnowledgeVectorStore(
        uri=settings.knowledge_milvus_uri,
        dimension=settings.embedding_dimension,
    )
    try:
        store.ensure_collection()
    except Exception:
        store.close()
        raise
    retriever = KnowledgeRetriever(
        session_factory=get_sessionmaker(settings),
        embedder=embedder,
        store=store,
        top_k=settings.kb_top_k,
        min_score=settings.kb_min_score,
    )
    return KnowledgeService(embedder=embedder, store=store, retriever=retriever)


# ``Settings`` is a pydantic model, hence unhashable (it defines ``__eq__``), so
# ``functools.lru_cache`` cannot key on it directly.  This is the identity of the
# settings a service is built from: every field construction reads (plus the
# embedding API key, which lives in a SecretStr).
_SERVICE_SETTINGS = (
    "database_url",
    "knowledge_milvus_uri",
    "embedding_base_url",
    "embedding_model",
    "embedding_api_key",
    "embedding_dimension",
    "kb_top_k",
    "kb_min_score",
)

_services: dict[tuple[Hashable, ...], KnowledgeService] = {}


def _settings_key(settings: Settings) -> tuple[Hashable, ...]:
    values: list[Hashable] = []
    for name in _SERVICE_SETTINGS:
        value = getattr(settings, name)
        if name == "embedding_api_key":
            value = value.get_secret_value()
        values.append(value)
    return tuple(values)


def get_knowledge_service(settings: Settings) -> KnowledgeService:
    """Return the process-level service for ``settings``, building it on first use.

    A failed build is never cached: the exception propagates and the next call
    retries from scratch, so a half-constructed service is never handed out.
    """
    key = _settings_key(settings)
    service = _services.get(key)
    if service is None:
        service = build_knowledge_service(settings)
        _services[key] = service
    return service


def reset_knowledge_service() -> None:
    """Forget the cached service; tests own closing the old one via ``aclose``."""
    _services.clear()
