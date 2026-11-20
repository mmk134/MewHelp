"""Tests for the dual-write ingest orchestration.

The MySQL side runs against the real test database (``test_sessionmaker`` +
``clean_db``); the vector side uses a real Milvus Lite store in ``tmp_path``.
Assertions read persisted state from fresh sessions or from the store itself --
nothing is mocked except the embedding provider, whose HTTP behavior is covered
by ``tests/test_embedder.py``.
"""

from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from pymilvus import MilvusClient
from sqlalchemy import select

from app.db.models import KnowledgeChunk
from app.knowledge.ingest import (
    IngestReport,
    InjectedCrash,
    embed_pending,
    ingest_records,
)
from app.knowledge.loader import build_embedding_text
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.models import KnowledgeRecord
from app.knowledge.repository import KnowledgeChunkRepository

DIMENSION = 4
COLLECTION = "knowledge"


class FakeEmbedder:
    """Deterministic embedder: a one-hot vector derived from the text."""

    def __init__(self, dimension: int = DIMENSION) -> None:
        self.dimension = dimension
        self.calls: list[list[str]] = []

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        batch = list(texts)
        self.calls.append(batch)
        return [self._vector(text) for text in batch]

    def _vector(self, text: str) -> list[float]:
        seed = sum(ord(char) for char in text)
        vector = [0.0] * self.dimension
        vector[seed % self.dimension] = 1.0
        return vector


def make_record(
    *,
    questions: str = "运费怎么算",
    answer: str = "满 99 包邮",
    section_path: str | None = None,
    category: str = "退货退款政策 > 运费",
    content_type: str = "policy",
    is_key_clause: bool = False,
    source_root: str = "退货退款政策",
) -> KnowledgeRecord:
    return KnowledgeRecord(
        category=category,
        questions=questions,
        answer=answer,
        section_path=section_path or f"{source_root} > {questions}",
        content_type=content_type,
        is_key_clause=is_key_clause,
        source_root=source_root,
    )


@pytest.fixture
def store(tmp_path: Path) -> Iterator[KnowledgeVectorStore]:
    """One real Milvus Lite store per test, always closed afterwards."""
    vector_store = KnowledgeVectorStore(str(tmp_path / "kb.db"), DIMENSION)
    vector_store.ensure_collection()
    try:
        yield vector_store
    finally:
        vector_store.close()


async def fetch_rows(session_factory) -> list[KnowledgeChunk]:
    """Read every knowledge row from a fresh session, oldest id first."""
    async with session_factory() as session:
        return list(
            await session.scalars(
                select(KnowledgeChunk).order_by(KnowledgeChunk.id)
            )
        )


def milvus_rows(data_dir: Path, *fields: str) -> list[dict]:
    """Query the real Milvus collection for ``chunk_id`` plus ``fields``."""
    client = MilvusClient(uri=str(data_dir))
    try:
        return client.query(
            COLLECTION,
            filter="chunk_id >= 0",
            output_fields=["chunk_id", *fields],
        )
    finally:
        client.close()


def milvus_content_types(data_dir: Path) -> dict[int, str]:
    """Read ``content_type`` back from the real Milvus collection."""
    return {
        int(row["chunk_id"]): row["content_type"]
        for row in milvus_rows(data_dir, "content_type")
    }


def milvus_chunk_ids(data_dir: Path) -> set[int]:
    """Read the primary-key-derived ``chunk_id``s back from Milvus."""
    return {int(row["chunk_id"]) for row in milvus_rows(data_dir)}


async def test_records_go_pending_then_done(test_sessionmaker, clean_db, store):
    report = await ingest_records(
        [make_record(questions="运费怎么算")],
        session_factory=test_sessionmaker,
        embedder=FakeEmbedder(),
        store=store,
        batch_size=2,
    )

    assert isinstance(report, IngestReport)
    assert (report.created, report.updated, report.embedded) == (1, 0, 1)
    assert (report.pruned, report.pending_left) == (0, 0)

    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        assert await repo.pending(10) == []
        assert await repo.counts() == {"pending": 0, "done": 1, "total": 1}

    rows = await fetch_rows(test_sessionmaker)
    assert [row.vector_id for row in rows] == [str(row.id) for row in rows]
    assert store.count() == 1


async def test_crash_leaves_pending_and_rerun_fills_gap(
    test_sessionmaker, clean_db, store
):
    """Acceptance 2: interrupted build leaves pending rows; resume fills them."""
    records = [make_record(questions=f"q{i}") for i in range(5)]
    with pytest.raises(InjectedCrash):
        await ingest_records(
            records,
            session_factory=test_sessionmaker,
            embedder=FakeEmbedder(),
            store=store,
            batch_size=2,
            crash_after=1,
        )

    async with test_sessionmaker() as session:
        assert await KnowledgeChunkRepository(session).counts() == {
            "pending": 3,
            "done": 2,
            "total": 5,
        }
    assert store.count() == 2

    embedded = await embed_pending(
        session_factory=test_sessionmaker,
        embedder=FakeEmbedder(),
        store=store,
        batch_size=2,
    )
    assert embedded == 3

    async with test_sessionmaker() as session:
        assert await KnowledgeChunkRepository(session).counts() == {
            "pending": 0,
            "done": 5,
            "total": 5,
        }
    rows = await fetch_rows(test_sessionmaker)
    assert len(rows) == 5
    assert all(row.vector_id is not None for row in rows)
    assert [row.vector_id for row in rows] == [str(row.id) for row in rows]
    assert store.count() == 5


async def test_prune_deletes_stale_rows_and_vectors(
    test_sessionmaker, clean_db, store, tmp_path
):
    first = make_record(questions="a")
    second = make_record(questions="b")
    await ingest_records(
        [first, second],
        session_factory=test_sessionmaker,
        embedder=FakeEmbedder(),
        store=store,
    )
    assert store.count() == 2
    keep_id, stale_id = [row.id for row in await fetch_rows(test_sessionmaker)]

    report = await ingest_records(
        [first],
        session_factory=test_sessionmaker,
        embedder=FakeEmbedder(),
        store=store,
    )

    assert (report.created, report.updated, report.pruned) == (0, 1, 1)
    assert report.pending_left == 0
    rows = await fetch_rows(test_sessionmaker)
    assert [row.id for row in rows] == [keep_id]
    assert stale_id not in [row.id for row in rows]
    assert store.count() == 1
    # Which vector survived matters, not just how many: the stale row's vector
    # must be gone and the kept row's vector must still be there.
    assert milvus_chunk_ids(tmp_path / "kb.db") == {keep_id}


async def test_prune_is_scoped_to_each_source_root(
    test_sessionmaker, clean_db, store, tmp_path
):
    returns_records = [
        make_record(questions="a1"),
        make_record(questions="a2"),
    ]
    shipping_records = [
        make_record(questions="b1", source_root="运费政策"),
    ]
    await ingest_records(
        returns_records + shipping_records,
        session_factory=test_sessionmaker,
        embedder=FakeEmbedder(),
        store=store,
    )
    assert store.count() == 3
    ids_by_question = {
        row.questions: row.id for row in await fetch_rows(test_sessionmaker)
    }

    report = await ingest_records(
        [returns_records[0], shipping_records[0]],
        session_factory=test_sessionmaker,
        embedder=FakeEmbedder(),
        store=store,
    )

    assert report.pruned == 1
    rows = await fetch_rows(test_sessionmaker)
    assert [row.questions for row in rows] == ["a1", "b1"]
    assert ids_by_question["a2"] not in [row.id for row in rows]
    assert store.count() == 2
    assert milvus_chunk_ids(tmp_path / "kb.db") == {
        ids_by_question["a1"],
        ids_by_question["b1"],
    }


async def test_prune_false_keeps_stale_rows_and_vectors(
    test_sessionmaker, clean_db, store
):
    first = make_record(questions="a")
    second = make_record(questions="b")
    await ingest_records(
        [first, second],
        session_factory=test_sessionmaker,
        embedder=FakeEmbedder(),
        store=store,
    )

    report = await ingest_records(
        [first],
        session_factory=test_sessionmaker,
        embedder=FakeEmbedder(),
        store=store,
        prune=False,
    )

    assert report.pruned == 0
    assert len(await fetch_rows(test_sessionmaker)) == 2
    assert store.count() == 2


async def test_vector_delete_failure_keeps_rows_for_rerun(
    test_sessionmaker, clean_db, store, monkeypatch
):
    first = make_record(questions="a")
    second = make_record(questions="b")
    await ingest_records(
        [first, second],
        session_factory=test_sessionmaker,
        embedder=FakeEmbedder(),
        store=store,
    )
    keep_id, stale_id = [row.id for row in await fetch_rows(test_sessionmaker)]

    def failing_delete(_ids: list[str]) -> None:
        raise RuntimeError("milvus unavailable")

    monkeypatch.setattr(store, "delete_ids", failing_delete)
    with pytest.raises(RuntimeError, match="milvus unavailable"):
        await ingest_records(
            [first],
            session_factory=test_sessionmaker,
            embedder=FakeEmbedder(),
            store=store,
        )

    # Vectors are deleted before the rows, so a Milvus failure must leave both
    # rows in MySQL: the next run can still find the stale row and retry.
    assert [row.id for row in await fetch_rows(test_sessionmaker)] == [
        keep_id,
        stale_id,
    ]
    assert store.count() == 2

    monkeypatch.undo()
    report = await ingest_records(
        [first],
        session_factory=test_sessionmaker,
        embedder=FakeEmbedder(),
        store=store,
    )
    assert report.pruned == 1
    assert [row.id for row in await fetch_rows(test_sessionmaker)] == [keep_id]
    assert store.count() == 1


async def test_prune_pending_row_whose_vector_never_landed(
    test_sessionmaker, clean_db, store, tmp_path
):
    first = make_record(questions="a")
    second = make_record(questions="b")
    with pytest.raises(InjectedCrash):
        await ingest_records(
            [first, second],
            session_factory=test_sessionmaker,
            embedder=FakeEmbedder(),
            store=store,
            batch_size=1,
            crash_after=1,
        )
    rows = await fetch_rows(test_sessionmaker)
    keep_id, stale_id = rows[0].id, rows[1].id
    assert (rows[0].vectorize_status, rows[1].vectorize_status) == (
        "done",
        "pending",
    )
    assert rows[1].vector_id is None
    assert store.count() == 1

    # Deleting the vector of a pending row that never got one must be a no-op,
    # not an error (crash -> rebuild path).
    report = await ingest_records(
        [first],
        session_factory=test_sessionmaker,
        embedder=FakeEmbedder(),
        store=store,
        batch_size=1,
    )

    assert report.pruned == 1
    assert [row.id for row in await fetch_rows(test_sessionmaker)] == [keep_id]
    assert milvus_chunk_ids(tmp_path / "kb.db") == {keep_id}
    assert store.count() == 1


async def test_embed_pending_skips_done_rows(test_sessionmaker, clean_db, store):
    records = [
        make_record(questions="a"),
        make_record(questions="b"),
        make_record(questions="c"),
    ]
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        rows, _ = await repo.upsert_many(records)
        await repo.mark_done(rows[0].id, str(rows[0].id))
        await repo.mark_done(rows[1].id, str(rows[1].id))

    embedder = FakeEmbedder()
    embedded = await embed_pending(
        session_factory=test_sessionmaker,
        embedder=embedder,
        store=store,
    )

    assert embedded == 1
    assert len(embedder.calls) == 1
    assert embedder.calls[0] == [build_embedding_text(records[2])]
    assert store.count() == 1
    async with test_sessionmaker() as session:
        assert await KnowledgeChunkRepository(session).counts() == {
            "pending": 0,
            "done": 3,
            "total": 3,
        }


async def test_rerun_counts_updated_and_reembeds(test_sessionmaker, clean_db, store):
    record = make_record(answer="满 99 包邮")
    first = await ingest_records(
        [record],
        session_factory=test_sessionmaker,
        embedder=FakeEmbedder(),
        store=store,
    )
    assert (first.created, first.updated, first.embedded) == (1, 0, 1)

    changed = replace(record, answer="满 99 包邮，未满 10 元")
    embedder = FakeEmbedder()
    second = await ingest_records(
        [changed],
        session_factory=test_sessionmaker,
        embedder=embedder,
        store=store,
    )

    assert (second.created, second.updated, second.embedded) == (0, 1, 1)
    assert (second.pruned, second.pending_left) == (0, 0)
    assert embedder.calls == [[build_embedding_text(changed)]]
    rows = await fetch_rows(test_sessionmaker)
    assert len(rows) == 1
    assert rows[0].answer.endswith("未满 10 元")
    assert rows[0].vector_id == str(rows[0].id)
    assert store.count() == 1


async def test_null_content_type_falls_back_to_manual(
    test_sessionmaker, clean_db, store, tmp_path
):
    async with test_sessionmaker() as session:
        session.add(
            KnowledgeChunk(
                category="历史对话挖掘",
                questions="q",
                answer="a",
                section_path="历史对话挖掘",
                content_type=None,
                is_key_clause=False,
            )
        )
        await session.commit()

    embedded = await embed_pending(
        session_factory=test_sessionmaker,
        embedder=FakeEmbedder(),
        store=store,
    )

    assert embedded == 1
    chunk_id = (await fetch_rows(test_sessionmaker))[0].id
    assert milvus_content_types(tmp_path / "kb.db") == {chunk_id: "manual"}


async def test_empty_records_is_a_noop(test_sessionmaker, clean_db, store):
    report = await ingest_records(
        [],
        session_factory=test_sessionmaker,
        embedder=FakeEmbedder(),
        store=store,
    )

    assert report == IngestReport(
        created=0, updated=0, embedded=0, pruned=0, pending_left=0
    )
    assert store.count() == 0
