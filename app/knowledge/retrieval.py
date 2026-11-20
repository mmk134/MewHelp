"""Online dense retrieval: embed the query, search Milvus, hydrate from MySQL.

This is the only online path that touches both stores.  Milvus owns the ranking
(``score`` is the cosine similarity, higher is better) and the chunk id; MySQL
``knowledge_chunks`` owns the authoritative text, so a hit is only usable after
it is hydrated from there.

The vector side is treated as disposable: a hit whose MySQL row no longer exists
(an interrupted prune, a rebuilt collection) is skipped with a warning instead of
failing the whole search -- MySQL is the source of truth.

``KnowledgeVectorStore`` is synchronous, so the Milvus call always goes through
``asyncio.to_thread``; nothing else in this module blocks.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.knowledge.embedder import EmbeddingClient
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.repository import KnowledgeChunkRepository

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    """One similarity-ranked hit plus the text fields the tool returns."""

    chunk_id: int
    score: float
    category: str
    question: str
    answer: str
    section_path: str


class KnowledgeRetriever:
    """Turns a natural-language query into ranked knowledge chunks.

    Construction takes the pieces instead of building them: the caller decides
    whether ``store`` is already ensured/loaded (the process-level
    :class:`app.knowledge.service.KnowledgeService` constructs it once).
    """

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        embedder: EmbeddingClient,
        store: KnowledgeVectorStore,
        top_k: int,
        min_score: float,
    ) -> None:
        self.session_factory = session_factory
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.min_score = min_score

    async def search(
        self, query: str, limit: int | None = None
    ) -> list[RetrievedChunk]:
        """Return at most ``limit`` hits (default ``top_k``), best match first.

        A blank query returns ``[]`` without calling the embedding provider; the
        tool layer relies on that for its short-circuit.  Hits below
        ``min_score`` are dropped before MySQL is queried, so an off-topic query
        costs one embedding plus one Milvus search and no table read.

        ``limit`` is passed through unchanged: the tool input schema already
        constrains it to ``1..5``, so clamping here would only hide a caller bug.
        """
        if not query.strip():
            return []

        vectors = await self.embedder.embed([query])
        hits = await asyncio.to_thread(
            self.store.search, vectors[0], limit or self.top_k
        )
        hits = [hit for hit in hits if hit.distance >= self.min_score]
        if not hits:
            return []

        async with self.session_factory() as session:
            rows = await KnowledgeChunkRepository(session).by_ids(
                [hit.chunk_id for hit in hits]
            )
        rows_by_id = {row.id: row for row in rows}

        chunks: list[RetrievedChunk] = []
        for hit in hits:
            row = rows_by_id.get(hit.chunk_id)
            if row is None:
                logger.warning(
                    "knowledge chunk %s has a vector but no MySQL row; skipping",
                    hit.chunk_id,
                )
                continue
            chunks.append(
                RetrievedChunk(
                    chunk_id=row.id,
                    score=hit.distance,
                    category=row.category,
                    question=row.questions.replace("\n", " / "),
                    answer=row.answer,
                    section_path=row.section_path or "",
                )
            )
        return chunks
