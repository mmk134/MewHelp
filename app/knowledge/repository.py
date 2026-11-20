"""MySQL repositories for the knowledge base.

``KnowledgeChunkRepository`` owns the authoritative ``knowledge_chunks`` rows:
natural-key upsert, the prev/next pointers inside one document, work-queue reads
by vectorize status, and pruning by source.  ``QAStagingRepository`` owns the
``qa_extraction_staging`` rows produced by chat mining.

Every method commits its own transaction; callers never manage transactions.
The tables have no unique index on the natural key (the DDL in
``sql/ch03ddl.sql`` is authoritative), so upsert looks rows up with a plain
``select`` on ``(content_type, section_path, questions)``.

The repositories talk to MySQL only: no embedding, no Milvus, no orchestration.
"""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import KnowledgeChunk, QAExtractionStaging
from app.knowledge.models import KnowledgeRecord


def normalize_question(question: str) -> str:
    """Return the exact-duplicate key of a question: lowercased, letters/digits only.

    Whitespace and punctuation are dropped (``邮费 多少？`` -> ``邮费多少``,
    ``How much?`` -> ``howmuch``).  Later chat-mining dedupe must reuse this
    helper so the keys compared on both sides are formatted the same way.
    """
    return "".join(char for char in question.lower() if char.isalnum())


class KnowledgeChunkRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def upsert_many(
        self, records: Sequence[KnowledgeRecord]
    ) -> tuple[list[KnowledgeChunk], int]:
        """Insert or update records by natural key; return ``(rows, new_count)``.

        A hit on the natural key keeps the row id and refreshes ``answer``,
        ``category`` and ``is_key_clause``, but always forces the row back to
        ``pending`` with no ``vector_id`` so a rebuild re-embeds it.  The
        returned rows follow the input order and get their prev/next pointers
        linked inside the batch; the batch edges point to ``NULL``.
        """
        rows: list[KnowledgeChunk] = []
        new_count = 0
        for record in records:
            chunk = await self._find(record)
            if chunk is None:
                chunk = KnowledgeChunk(
                    category=record.category,
                    questions=record.questions,
                    answer=record.answer,
                    section_path=record.section_path,
                    content_type=record.content_type,
                    is_key_clause=record.is_key_clause,
                )
                self.session.add(chunk)
                new_count += 1
            else:
                chunk.category = record.category
                chunk.answer = record.answer
                chunk.is_key_clause = record.is_key_clause
            chunk.vectorize_status = "pending"
            chunk.vector_id = None
            rows.append(chunk)

        await self.session.flush()
        self._link_neighbors(rows)
        await self.session.commit()
        return rows, new_count

    async def pending(self, limit: int) -> list[KnowledgeChunk]:
        """Return at most ``limit`` rows awaiting vectorization, oldest id first."""
        statement = (
            select(KnowledgeChunk)
            .where(KnowledgeChunk.vectorize_status == "pending")
            .order_by(KnowledgeChunk.id)
            .limit(limit)
        )
        return list(await self.session.scalars(statement))

    async def by_ids(self, ids: Sequence[int]) -> list[KnowledgeChunk]:
        """Return the rows with those ids, ordered by id."""
        if not ids:
            return []
        statement = (
            select(KnowledgeChunk)
            .where(KnowledgeChunk.id.in_(ids))
            .order_by(KnowledgeChunk.id)
        )
        return list(await self.session.scalars(statement))

    async def mark_done(self, chunk_id: int, vector_id: str) -> None:
        """Flag one row as vectorized and store its Milvus primary key."""
        chunk = await self.session.get(KnowledgeChunk, chunk_id)
        if chunk is None:
            return
        chunk.vectorize_status = "done"
        chunk.vector_id = vector_id
        await self.session.commit()

    async def stale(
        self, source_root: str, keep_keys: set[tuple[str, str, str]]
    ) -> list[KnowledgeChunk]:
        """Return the rows of ``source_root`` whose natural key is not kept.

        Read-only: nothing is deleted and nothing is committed.  This is the
        first half of "prune by source" and exists so a caller can drop the
        external data tied to those rows (their Milvus vectors) **before** the
        rows themselves disappear -- an interruption between the two writes must
        leave the rows in place so the next run finds the same stale set again.

        The source is anchored on ``section_path LIKE f"{source_root}%"``; ``_``
        and ``%`` inside a heading are intentionally not escaped.  An empty
        ``source_root`` raises :class:`ValueError`: its prefix would match the
        whole table.
        """
        if not source_root:
            raise ValueError("source_root must not be empty")
        statement = select(KnowledgeChunk).where(
            KnowledgeChunk.section_path.like(f"{source_root}%")
        )
        rows = list(await self.session.scalars(statement))
        return [
            row
            for row in rows
            if (row.content_type, row.section_path, row.questions) not in keep_keys
        ]

    async def delete_rows(self, ids: Sequence[int]) -> int:
        """Delete the rows with those ids and commit; return the deleted count.

        Deleting is the second half of "prune by source"; ids that no longer
        exist are simply ignored.  The self-referential ``prev``/``next`` FKs are
        ``ON DELETE SET NULL``, so surviving rows pointing at a deleted row are
        cleared by MySQL.
        """
        if not ids:
            return 0
        result = await self.session.execute(
            delete(KnowledgeChunk).where(KnowledgeChunk.id.in_(ids))
        )
        await self.session.commit()
        return int(result.rowcount or 0)

    async def prune(
        self, source_root: str, keep_keys: set[tuple[str, str, str]]
    ) -> list[KnowledgeChunk]:
        """Delete rows of ``source_root`` whose natural key is not in ``keep_keys``.

        Returns the deleted rows.  Thin wrapper over :meth:`stale` +
        :meth:`delete_rows` kept for callers that have no external data tied to
        the rows; a caller that must delete vectors first should use those two
        methods in that order instead.
        """
        stale = await self.stale(source_root, keep_keys)
        await self.delete_rows([row.id for row in stale])
        return stale

    async def reset_all_pending(self) -> int:
        """Reset every row to ``pending`` / ``vector_id = NULL``; return the count."""
        total = int(
            await self.session.scalar(
                select(func.count()).select_from(KnowledgeChunk)
            )
            or 0
        )
        await self.session.execute(
            update(KnowledgeChunk).values(
                vectorize_status="pending", vector_id=None
            )
        )
        await self.session.commit()
        return total

    async def counts(self) -> dict[str, int]:
        """Return exactly ``pending`` / ``done`` / ``total`` row counts."""
        return {
            "pending": await self._count("pending"),
            "done": await self._count("done"),
            "total": await self._count(None),
        }

    async def _find(self, record: KnowledgeRecord) -> KnowledgeChunk | None:
        statement = (
            select(KnowledgeChunk)
            .where(
                KnowledgeChunk.content_type == record.content_type,
                KnowledgeChunk.section_path == record.section_path,
                KnowledgeChunk.questions == record.questions,
            )
            .limit(1)
        )
        return await self.session.scalar(statement)

    def _link_neighbors(self, rows: list[KnowledgeChunk]) -> None:
        for index, chunk in enumerate(rows):
            chunk.prev_chunk_id = rows[index - 1].id if index > 0 else None
            chunk.next_chunk_id = (
                rows[index + 1].id if index + 1 < len(rows) else None
            )

    async def _count(self, status: str | None) -> int:
        statement = select(func.count()).select_from(KnowledgeChunk)
        if status is not None:
            statement = statement.where(KnowledgeChunk.vectorize_status == status)
        return int(await self.session.scalar(statement) or 0)


class QAStagingRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def add_batch(
        self, batch_no: str, items: Sequence[tuple[str, str, str]]
    ) -> int:
        """Insert ``(source_ref, question, answer)`` items into one batch.

        Items whose question already exists in ``batch_no`` are skipped so a
        rerun of the same batch is idempotent; the returned count is the number
        of rows inserted.  Duplicates *inside* the input are kept on purpose --
        mining marks them ``discarded`` later, with their provenance intact.
        """
        existing = set(
            await self.session.scalars(
                select(QAExtractionStaging.question).where(
                    QAExtractionStaging.batch_no == batch_no
                )
            )
        )
        inserted = 0
        for source_ref, question, answer in items:
            if question in existing:
                continue
            self.session.add(
                QAExtractionStaging(
                    batch_no=batch_no,
                    source_ref=source_ref,
                    question=question,
                    answer=answer,
                )
            )
            inserted += 1
        await self.session.commit()
        return inserted

    async def extracted(self) -> list[QAExtractionStaging]:
        """Return rows still awaiting dedupe (``status='extracted'``), oldest first."""
        statement = (
            select(QAExtractionStaging)
            .where(QAExtractionStaging.status == "extracted")
            .order_by(QAExtractionStaging.id)
        )
        return list(await self.session.scalars(statement))

    async def mark(self, ids: Sequence[int], status: str) -> None:
        """Set ``status`` (``extracted``/``kept``/``discarded``) on those rows."""
        if not ids:
            return
        await self.session.execute(
            update(QAExtractionStaging)
            .where(QAExtractionStaging.id.in_(ids))
            .values(status=status)
        )
        await self.session.commit()

    async def question_keys(self) -> set[str]:
        """Return the normalized questions already present in the staging table."""
        questions = await self.session.scalars(
            select(QAExtractionStaging.question)
        )
        return {normalize_question(question) for question in questions}
