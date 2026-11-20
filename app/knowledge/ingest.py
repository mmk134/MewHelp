"""Dual-write orchestration: MySQL rows first, Milvus vectors second.

``ingest_records`` is the build pipeline used by documents, seed ``faq`` rows and
mined Q&A pairs alike: it upserts the authoritative ``knowledge_chunks`` rows,
prunes the rows of a rebuilt source that it no longer produces, then fills the
vector gap.  ``embed_pending`` is the resume path: it only looks at the work
queue, so an interrupted run can be completed without re-parsing any document.

Both entry points share one embedding loop -- the only difference is whether
rows/pruning were done first.

The central invariant is that a row is flagged ``done`` (and gets its
``vector_id``) **only after** the Milvus write succeeded.  Any interruption
therefore leaves the unfinished rows at ``pending`` and a rerun re-embeds them.
Milvus ``upsert`` is idempotent on ``str(chunk_id)``, so a vector that already
landed is simply overwritten -- no duplicate vectors can appear.

Pruning is for **full-source rebuilds only**: the keep set is every natural key
that source produced this run, so a producer contributing an increment must pass
``prune=False`` or it would delete the rows an earlier run added to the same
source.  Chat mining is exactly that case -- all mined pairs share
``source_root="历史对话挖掘"`` -- so ``mine()`` calls
``ingest_records(..., prune=False)``.

``InjectedCrash`` exists purely so tests (and the CLI demo) can kill a build at a
deterministic point: ``crash_after=N`` interrupts right after N batches of the
embedding loop completed.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import KnowledgeChunk
from app.knowledge.embedder import EmbeddingClient
from app.knowledge.loader import build_embedding_text
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.models import KnowledgeRecord
from app.knowledge.repository import KnowledgeChunkRepository

# ``knowledge_chunks.content_type`` is nullable in MySQL while the Milvus
# ``content_type`` field is a required VARCHAR; rows written before the column
# existed fall back to this value instead of failing the Milvus upsert.
_FALLBACK_CONTENT_TYPE = "manual"


class InjectedCrash(RuntimeError):
    """Deliberate interruption used by ``crash_after`` (tests/demo only)."""


@dataclass
class IngestReport:
    """Outcome of one :func:`ingest_records` call."""

    created: int
    updated: int
    embedded: int
    pruned: int
    pending_left: int


async def ingest_records(
    records: Sequence[KnowledgeRecord],
    *,
    session_factory: async_sessionmaker[AsyncSession],
    embedder: EmbeddingClient,
    store: KnowledgeVectorStore,
    prune: bool = True,
    batch_size: int = 16,
    crash_after: int | None = None,
) -> IngestReport:
    """Write ``records`` to MySQL and their vectors to Milvus.

    Records are grouped by ``source_root`` and each group goes through one
    ``upsert_many`` call, so the ``prev``/``next`` pointers are linked inside a
    single source and a rebuild can never chain blocks from two documents.

    With ``prune`` the natural keys of that source's records are the keep set:
    rows of the same source that this run no longer produces are deleted.  This
    is a full-source rebuild operation -- an incremental producer (chat mining)
    must pass ``prune=False``.  The stale rows' vectors are deleted **before**
    their rows (spec 8.2): if the Milvus delete fails, the rows are still there,
    so the next run finds the same stale set and retries the deletion.

    The caller owns the store lifecycle: it must have called ``ensure_collection``
    before this function and remains responsible for ``close``.
    """
    created = 0
    updated = 0
    pruned = 0

    for source_root, source_records in _group_by_source(records).items():
        async with session_factory() as session:
            repo = KnowledgeChunkRepository(session)
            rows, new_count = await repo.upsert_many(source_records)
            created += new_count
            updated += len(rows) - new_count
            stale_ids: list[int] = []
            if prune:
                keep_keys = {
                    (record.content_type, record.section_path, record.questions)
                    for record in source_records
                }
                stale_rows = await repo.stale(source_root, keep_keys)
                # Copy the ids before the session closes; the ORM rows are
                # detached afterwards.
                stale_ids = [row.id for row in stale_rows]
        if not stale_ids:
            continue
        # Vectors first (spec 8.2): a crash or Milvus error here leaves the rows
        # intact, so a rerun can still find and prune them.
        await asyncio.to_thread(
            store.delete_ids, [str(row_id) for row_id in stale_ids]
        )
        async with session_factory() as session:
            pruned += await KnowledgeChunkRepository(session).delete_rows(stale_ids)

    embedded = await embed_pending(
        session_factory=session_factory,
        embedder=embedder,
        store=store,
        batch_size=batch_size,
        crash_after=crash_after,
    )
    async with session_factory() as session:
        pending_left = (await KnowledgeChunkRepository(session).counts())["pending"]

    return IngestReport(
        created=created,
        updated=updated,
        embedded=embedded,
        pruned=pruned,
        pending_left=pending_left,
    )


async def embed_pending(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    embedder: EmbeddingClient,
    store: KnowledgeVectorStore,
    batch_size: int = 16,
    crash_after: int | None = None,
) -> int:
    """Embed the pending work queue in batches; return how many rows were done.

    This is the resume path: it never re-reads records, it only drains
    ``vectorize_status='pending'`` rows.  Each batch is embedded, ``upsert``-ed
    into Milvus and only then marked ``done`` in MySQL.  ``crash_after=N`` raises
    :class:`InjectedCrash` right before batch ``N + 1`` starts, leaving that
    batch and everything after it pending.

    Progress is saved row by row: ``mark_done`` commits per row (the repository
    owns transactions), so rows that reached MySQL are never lost by a later
    interruption.
    """
    embedded = 0
    completed_batches = 0

    while True:
        async with session_factory() as session:
            batch = await KnowledgeChunkRepository(session).pending(batch_size)
            if not batch:
                return embedded
            if crash_after is not None and completed_batches >= crash_after:
                raise InjectedCrash(
                    f"injected crash after {completed_batches} embedded batch(es)"
                )
            texts = [_embedding_text(chunk) for chunk in batch]
            targets = [
                (chunk.id, chunk.content_type or _FALLBACK_CONTENT_TYPE)
                for chunk in batch
            ]

        vectors = await embedder.embed(texts)
        # ``strict=True`` guarantees every pending row gets exactly one vector;
        # a short response must fail before any row is marked done.
        rows = [
            (chunk_id, content_type, vector)
            for (chunk_id, content_type), vector in zip(
                targets, vectors, strict=True
            )
        ]
        await asyncio.to_thread(store.upsert, rows)

        async with session_factory() as session:
            repo = KnowledgeChunkRepository(session)
            for chunk_id, _ in targets:
                await repo.mark_done(chunk_id, str(chunk_id))

        embedded += len(targets)
        completed_batches += 1


def _group_by_source(
    records: Sequence[KnowledgeRecord],
) -> dict[str, list[KnowledgeRecord]]:
    """Group records by ``source_root``, preserving their relative order."""
    groups: dict[str, list[KnowledgeRecord]] = {}
    for record in records:
        groups.setdefault(record.source_root, []).append(record)
    return groups


def _embedding_text(chunk: KnowledgeChunk) -> str:
    """Rebuild the fixed embedding text for a stored row.

    ``build_embedding_text`` owns the layout; a stored row carries the three
    fields it reads, so the row is adapted back into a ``KnowledgeRecord``
    instead of repeating the ``category``/``questions``/``answer`` format here.
    """
    return build_embedding_text(
        KnowledgeRecord(
            category=chunk.category,
            questions=chunk.questions,
            answer=chunk.answer,
            section_path=chunk.section_path or "",
            content_type=chunk.content_type or _FALLBACK_CONTENT_TYPE,
            is_key_clause=chunk.is_key_clause,
            source_root="",
        )
    )
