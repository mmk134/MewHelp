"""Tests for the ``knowledge_chunks`` / ``qa_extraction_staging`` repositories.

These run against the real MySQL test database through the ``test_sessionmaker``
and ``clean_db`` fixtures; every assertion reads persisted state, never a mock.
"""

from dataclasses import replace

import pytest

from app.db.models import KnowledgeChunk
from app.knowledge.models import KnowledgeRecord
from app.knowledge.repository import (
    KnowledgeChunkRepository,
    QAStagingRepository,
)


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


def key_of(row: KnowledgeChunk) -> tuple[str, str, str]:
    """The storage natural key, as ``prune`` expects it back."""
    return (row.content_type, row.section_path, row.questions)


async def test_upsert_is_idempotent_and_resets_pending(
    test_sessionmaker, clean_db
) -> None:
    rec = make_record(questions="运费怎么算", answer="满 99 包邮")
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        created, new_count = await repo.upsert_many([rec])
        assert new_count == 1
        assert created[0].answer == "满 99 包邮"
        await repo.mark_done(created[0].id, "1")

        updated, again = await repo.upsert_many(
            [replace(rec, answer="满 99 包邮,未满 10 元")]
        )
        assert again == 0
        assert updated[0].id == created[0].id
        assert updated[0].vectorize_status == "pending"
        assert updated[0].vector_id is None
        assert updated[0].answer.endswith("未满 10 元")


async def test_unchanged_record_is_still_reset_to_pending(
    test_sessionmaker, clean_db
) -> None:
    rec = make_record()
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        created, _ = await repo.upsert_many([rec])
        await repo.mark_done(created[0].id, "vector-1")
        assert await repo.counts() == {"pending": 0, "done": 1, "total": 1}

        unchanged, new_count = await repo.upsert_many([rec])
        assert new_count == 0
        assert unchanged[0].id == created[0].id
        assert unchanged[0].vectorize_status == "pending"
        assert unchanged[0].vector_id is None


async def test_rerun_keeps_ids_and_creates_no_duplicates(
    test_sessionmaker, clean_db
) -> None:
    records = [make_record(questions="a"), make_record(questions="b")]
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        first, created = await repo.upsert_many(records)
        assert created == 2

        second, created_again = await repo.upsert_many(records)
        assert created_again == 0
        assert [row.id for row in second] == [row.id for row in first]
        assert await repo.counts() == {"pending": 2, "done": 0, "total": 2}


async def test_upsert_updates_fields_and_returns_input_order(
    test_sessionmaker, clean_db
) -> None:
    a = make_record(questions="a")
    b = make_record(questions="b")
    c = make_record(questions="c")
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        first, _ = await repo.upsert_many([a])

        rows, new_count = await repo.upsert_many(
            [
                c,
                replace(
                    a,
                    answer="新答案",
                    category="退货退款政策 > 新分类",
                    is_key_clause=True,
                ),
                b,
            ]
        )
        assert new_count == 2
        assert [row.questions for row in rows] == ["c", "a", "b"]
        assert rows[1].id == first[0].id
        assert rows[1].answer == "新答案"
        assert rows[1].category == "退货退款政策 > 新分类"
        assert rows[1].is_key_clause is True


async def test_content_type_is_part_of_the_natural_key(
    test_sessionmaker, clean_db
) -> None:
    base = make_record(questions="运费怎么算")
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        rows, new_count = await repo.upsert_many(
            [base, replace(base, content_type="faq")]
        )
        assert new_count == 2
        assert rows[0].id != rows[1].id
        assert await repo.counts() == {"pending": 2, "done": 0, "total": 2}


async def test_pointers_are_linked_within_batch(test_sessionmaker, clean_db) -> None:
    records = [
        make_record(questions="a", answer="1"),
        make_record(questions="b", answer="2"),
        make_record(questions="c", answer="3"),
    ]
    async with test_sessionmaker() as session:
        rows, _ = await KnowledgeChunkRepository(session).upsert_many(records)
        ids = [row.id for row in rows]
        assert [row.prev_chunk_id for row in rows] == [None, ids[0], ids[1]]
        assert [row.next_chunk_id for row in rows] == [ids[1], ids[2], None]

    # A fresh session proves the pointers were committed, not just set in memory.
    async with test_sessionmaker() as session:
        stored = await KnowledgeChunkRepository(session).by_ids(ids)
        assert [row.prev_chunk_id for row in stored] == [None, ids[0], ids[1]]
        assert [row.next_chunk_id for row in stored] == [ids[1], ids[2], None]


async def test_pending_oldest_first_and_limit(test_sessionmaker, clean_db) -> None:
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        rows, _ = await repo.upsert_many(
            [make_record(questions=f"q{i}") for i in range(4)]
        )
        await repo.mark_done(rows[1].id, "vector-2")

        assert [row.id for row in await repo.pending(2)] == [
            rows[0].id,
            rows[2].id,
        ]
        assert [row.id for row in await repo.pending(10)] == [
            rows[0].id,
            rows[2].id,
            rows[3].id,
        ]


async def test_by_ids_lookup(test_sessionmaker, clean_db) -> None:
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        rows, _ = await repo.upsert_many(
            [make_record(questions="a"), make_record(questions="b")]
        )
        assert [row.id for row in await repo.by_ids([rows[1].id, rows[0].id])] == [
            rows[0].id,
            rows[1].id,
        ]
        assert await repo.by_ids([]) == []
        assert await repo.by_ids([10**6]) == []


async def test_prune_removes_rows_not_in_keep_set(
    test_sessionmaker, clean_db
) -> None:
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        rows, _ = await repo.upsert_many(
            [make_record(questions="a"), make_record(questions="b")]
        )
        deleted = await repo.prune("退货退款政策", {key_of(rows[0])})
        assert [row.id for row in deleted] == [rows[1].id]
        assert [row.id for row in await repo.by_ids([rows[0].id, rows[1].id])] == [
            rows[0].id
        ]


async def test_prune_only_touches_the_named_source(
    test_sessionmaker, clean_db
) -> None:
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        rows, _ = await repo.upsert_many(
            [
                make_record(questions="a", source_root="退货退款政策"),
                make_record(questions="b", source_root="运费政策"),
            ]
        )
        deleted = await repo.prune("退货退款政策", set())
        assert [row.id for row in deleted] == [rows[0].id]
        assert [row.id for row in await repo.by_ids([rows[0].id, rows[1].id])] == [
            rows[1].id
        ]
        # Rows matching the keep set survive a second prune of their source.
        assert await repo.prune("运费政策", {key_of(rows[1])}) == []


async def test_prune_clears_pointer_to_deleted_row(
    test_sessionmaker, clean_db
) -> None:
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        rows, _ = await repo.upsert_many(
            [make_record(questions="a"), make_record(questions="b")]
        )
        await repo.prune("退货退款政策", {key_of(rows[0])})

    async with test_sessionmaker() as session:
        survivor = (await KnowledgeChunkRepository(session).by_ids([rows[0].id]))[0]
        assert survivor.next_chunk_id is None


async def test_stale_returns_rows_without_deleting_them(
    test_sessionmaker, clean_db
) -> None:
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        rows, _ = await repo.upsert_many(
            [make_record(questions="a"), make_record(questions="b")]
        )
        stale = await repo.stale("退货退款政策", {key_of(rows[0])})
        assert [row.id for row in stale] == [rows[1].id]
        assert [row.id for row in await repo.by_ids([rows[0].id, rows[1].id])] == [
            rows[0].id,
            rows[1].id,
        ]

    # A fresh session proves nothing was deleted by the read-only call.
    async with test_sessionmaker() as session:
        stored = await KnowledgeChunkRepository(session).by_ids(
            [rows[0].id, rows[1].id]
        )
        assert [row.id for row in stored] == [rows[0].id, rows[1].id]


async def test_delete_rows_only_deletes_given_ids(
    test_sessionmaker, clean_db
) -> None:
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        rows, _ = await repo.upsert_many(
            [
                make_record(questions="a"),
                make_record(questions="b"),
                make_record(questions="c"),
            ]
        )
        # Unknown ids are ignored by the count and by the WHERE clause.
        deleted = await repo.delete_rows([rows[0].id, rows[2].id, 10**6])
        assert deleted == 2
        assert [row.id for row in await repo.by_ids([row.id for row in rows])] == [
            rows[1].id
        ]
        assert await repo.delete_rows([]) == 0

    async with test_sessionmaker() as session:
        assert [
            row.id
            for row in await KnowledgeChunkRepository(session).by_ids(
                [row.id for row in rows]
            )
        ] == [rows[1].id]


async def test_stale_and_prune_reject_empty_source_root(
    test_sessionmaker, clean_db
) -> None:
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        with pytest.raises(ValueError):
            await repo.stale("", set())
        with pytest.raises(ValueError):
            await repo.prune("", set())


async def test_counts_and_reset_all_pending(test_sessionmaker, clean_db) -> None:
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        rows, _ = await repo.upsert_many(
            [make_record(questions="a"), make_record(questions="b")]
        )
        await repo.mark_done(rows[0].id, "vector-1")
        assert await repo.counts() == {"pending": 1, "done": 1, "total": 2}

        assert await repo.reset_all_pending() == 2
        assert await repo.counts() == {"pending": 2, "done": 0, "total": 2}

    async with test_sessionmaker() as session:
        stored = await KnowledgeChunkRepository(session).by_ids(
            [row.id for row in rows]
        )
        assert all(
            row.vectorize_status == "pending" and row.vector_id is None
            for row in stored
        )


async def test_empty_upsert_is_a_noop(test_sessionmaker, clean_db) -> None:
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        assert await repo.upsert_many([]) == ([], 0)
        assert await repo.counts() == {"pending": 0, "done": 0, "total": 0}


async def test_staging_dedupes_on_batch_and_question(
    test_sessionmaker, clean_db
) -> None:
    async with test_sessionmaker() as session:
        repo = QAStagingRepository(session)
        assert (
            await repo.add_batch(
                "b1", [("conversation:1", "邮费多少", "满 99 包邮")]
            )
            == 1
        )
        assert (
            await repo.add_batch(
                "b1", [("conversation:1", "邮费多少", "满 99 包邮")]
            )
            == 0
        )
        # The batch number is part of the dedupe key.
        assert (
            await repo.add_batch(
                "b2", [("conversation:1", "邮费多少", "满 99 包邮")]
            )
            == 1
        )
        # Only the unseen question of the batch is inserted.
        assert (
            await repo.add_batch(
                "b1",
                [
                    ("conversation:1", "邮费多少", "改写的答案"),
                    ("conversation:2", "发票怎么开", "30 天内"),
                ],
            )
            == 1
        )
        assert len(await repo.extracted()) == 3


async def test_staging_extracted_and_mark(test_sessionmaker, clean_db) -> None:
    async with test_sessionmaker() as session:
        repo = QAStagingRepository(session)
        assert (
            await repo.add_batch(
                "b1",
                [
                    ("conversation:1", "邮费 多少？", "满 99 包邮"),
                    ("conversation:2", "发票怎么开", "30 天内"),
                ],
            )
            == 2
        )
        rows = await repo.extracted()
        assert [row.source_ref for row in rows] == [
            "conversation:1",
            "conversation:2",
        ]
        assert all(row.status == "extracted" for row in rows)

        await repo.mark([rows[1].id], "discarded")
        assert [row.id for row in await repo.extracted()] == [rows[0].id]
        await repo.mark([rows[0].id], "kept")
        assert await repo.extracted() == []


async def test_staging_question_keys_are_normalized(
    test_sessionmaker, clean_db
) -> None:
    async with test_sessionmaker() as session:
        repo = QAStagingRepository(session)
        assert (
            await repo.add_batch(
                "b1",
                [
                    ("conversation:1", " 邮费 多少？ ", "a"),
                    ("conversation:2", "邮费多少", "b"),
                    ("conversation:3", "How much?", "c"),
                ],
            )
            == 3
        )
        assert await repo.question_keys() == {"邮费多少", "howmuch"}
