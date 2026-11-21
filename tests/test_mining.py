"""Tests for the historical-conversation knowledge mining pipeline.

Prompt building, JSON parsing and retry behavior are tested with a fake chat
model; staging, the global dedupe pass and the final ingest run against the real
MySQL test database and a real Milvus Lite store under ``tmp_path``.  Only the
LLM and the embedding provider are faked -- both are external services whose own
contracts are covered by ``tests/test_llm.py`` and ``tests/test_embedder.py``.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app.db.models import Conversation, KnowledgeChunk, Message, QAExtractionStaging
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.mining import (
    MinedPair,
    MiningReport,
    extract_pairs,
    mine,
    parse_pairs,
)
from app.knowledge.models import KnowledgeRecord
from app.knowledge.repository import (
    KnowledgeChunkRepository,
    QAStagingRepository,
)

DIMENSION = 8
COLLECTION = "knowledge"
MINED_FIELDS = ("历史对话挖掘", "历史对话挖掘", "mined", False)


class FakeJsonModel:
    """Fake chat model: returns canned raw texts in call order.

    ``responses`` may be a single text (always returned) or a sequence consumed
    one entry per call, the last entry repeating if calls run out.
    """

    def __init__(self, responses: str | Sequence[str]) -> None:
        self.responses = (
            [responses] if isinstance(responses, str) else list(responses)
        )
        self.calls: list[list] = []

    async def ainvoke(self, messages: Sequence) -> SimpleNamespace:
        self.calls.append(list(messages))
        index = min(len(self.calls) - 1, len(self.responses) - 1)
        return SimpleNamespace(content=self.responses[index])

    @property
    def prompts(self) -> list[str]:
        return [messages[-1].content for messages in self.calls]


def one_hot(index: int, dimension: int = DIMENSION) -> list[float]:
    vector = [0.0] * dimension
    vector[index % dimension] = 1.0
    return vector


class FakeEmbedder:
    """Deterministic embedder with optional per-text or fixed vectors."""

    def __init__(
        self,
        vectors: dict[str, list[float]] | None = None,
        *,
        fixed: list[float] | None = None,
        dimension: int = DIMENSION,
    ) -> None:
        self.vectors = vectors or {}
        self.fixed = fixed
        self.dimension = dimension
        self.calls: list[list[str]] = []

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        batch = list(texts)
        self.calls.append(batch)
        if self.fixed is not None:
            return [list(self.fixed) for _ in batch]
        return [self._vector(text) for text in batch]

    def _vector(self, text: str) -> list[float]:
        if text in self.vectors:
            return list(self.vectors[text])
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return one_hot(digest[0] % self.dimension)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[KnowledgeVectorStore]:
    """One real Milvus Lite store per test, always closed afterwards."""
    vector_store = KnowledgeVectorStore(str(tmp_path / "kb.db"), DIMENSION)
    vector_store.ensure_collection()
    try:
        yield vector_store
    finally:
        vector_store.close()


def exchange(question: str, answer: str) -> list[dict]:
    """One complete turn: the user asks and the assistant answers."""
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]


async def seed_conversation(session_factory, messages: Sequence[dict]) -> int:
    """Insert one conversation with its messages, return its id."""
    async with session_factory() as session:
        conversation = Conversation(user_id="test-user")
        session.add(conversation)
        await session.flush()
        for message in messages:
            session.add(
                Message(
                    conversation_id=conversation.id,
                    role=message["role"],
                    content=message.get("content"),
                    tool_calls=message.get("tool_calls"),
                )
            )
        await session.commit()
        return conversation.id


async def knowledge_rows(session_factory) -> list[KnowledgeChunk]:
    async with session_factory() as session:
        return list(
            await session.scalars(
                select(KnowledgeChunk).order_by(KnowledgeChunk.id)
            )
        )


async def staging_rows(session_factory) -> list[QAExtractionStaging]:
    async with session_factory() as session:
        return list(
            await session.scalars(
                select(QAExtractionStaging).order_by(QAExtractionStaging.id)
            )
        )


# ---------------------------------------------------------------------------
# Prompt rendering, parsing and retry
# ---------------------------------------------------------------------------


async def test_extract_pairs_parses_fenced_json() -> None:
    llm = FakeJsonModel(
        '```json\n[{"question":"邮费多少","answer":"满 99 包邮"}]\n```'
    )

    assert await extract_pairs("用户: 邮费多少\n客服: 满 99 包邮", llm=llm) == [
        MinedPair("邮费多少", "满 99 包邮")
    ]
    assert len(llm.calls) == 1
    # The rendered prompt carries the transcript and asks for a bare JSON array.
    prompt = llm.prompts[0]
    assert "用户: 邮费多少" in prompt
    assert "客服: 满 99 包邮" in prompt
    assert "JSON" in prompt


async def test_invalid_json_retries_once_then_skips(caplog) -> None:
    llm = FakeJsonModel(["not json", "still bad"])

    with caplog.at_level(logging.WARNING, logger="app.knowledge.mining"):
        assert await extract_pairs("用户: 邮费多少", llm=llm) == []

    assert len(llm.calls) == 2
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    # Conversation text must never reach the logs.
    assert "邮费多少" not in caplog.text
    assert "still bad" not in caplog.text


async def test_invalid_json_then_valid_second_attempt_is_used() -> None:
    llm = FakeJsonModel(["not json", '[{"question":"q","answer":"a"}]'])

    assert await extract_pairs("...", llm=llm) == [MinedPair("q", "a")]
    assert len(llm.calls) == 2


async def test_non_text_content_is_retried_then_skipped(caplog) -> None:
    """A list of content blocks is not silently flattened into text."""

    class ListContentModel:
        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, messages: Sequence) -> SimpleNamespace:
            self.calls += 1
            return SimpleNamespace(content=[{"type": "text", "text": "[]"}])

    llm = ListContentModel()
    with caplog.at_level(logging.WARNING, logger="app.knowledge.mining"):
        assert await extract_pairs("...", llm=llm) == []

    assert llm.calls == 2
    assert any(record.levelno == logging.WARNING for record in caplog.records)


def test_parse_pairs_accepts_plain_and_fenced_arrays() -> None:
    payload = '[{"question":"q","answer":"a"}]'
    assert parse_pairs(payload) == [MinedPair("q", "a")]
    assert parse_pairs(f"```JSON\n{payload}\n```") == [MinedPair("q", "a")]
    assert parse_pairs("[]") == []
    # A blank question or answer is not knowledge.
    assert parse_pairs('[{"question":" ","answer":"a"}]') == []


def test_parse_pairs_rejects_invalid_payloads() -> None:
    with pytest.raises(ValueError):
        parse_pairs("not json")
    with pytest.raises(ValueError):
        # A single object is not the required array.
        parse_pairs('{"question":"q","answer":"a"}')
    with pytest.raises(ValueError):
        # Every pair needs both fields.
        parse_pairs('[{"question":"q"}]')


# ---------------------------------------------------------------------------
# Staging, dedupe and ingest
# ---------------------------------------------------------------------------


async def test_mine_fills_staging_and_dedupes(test_sessionmaker, clean_db, store):
    first_id = await seed_conversation(
        test_sessionmaker, exchange("邮费多少", "满 99 包邮")
    )
    second_id = await seed_conversation(
        test_sessionmaker, exchange("发票怎么开", "收货后 30 天内")
    )
    llm = FakeJsonModel(
        '[{"question":"邮费多少","answer":"满 99 包邮"},'
        '{"question":"邮费 多少？","answer":"满 99 包邮"},'
        '{"question":"发票怎么开","answer":"收货后 30 天内"}]'
    )
    embedder = FakeEmbedder(
        {"邮费多少": one_hot(0), "发票怎么开": one_hot(1)}
    )

    report = await mine(
        session_factory=test_sessionmaker,
        llm=llm,
        embedder=embedder,
        store=store,
    )

    assert report == MiningReport(batches=1, extracted=3, kept=2, discarded=1)
    rows = await staging_rows(test_sessionmaker)
    assert len(rows) == 3
    assert [row.status for row in rows] == ["kept", "discarded", "kept"]
    assert len(llm.calls) == 1
    # One batch covers both conversations; the date is today's.
    today = datetime.now().strftime("%Y%m%d")
    assert {row.batch_no for row in rows} == {f"{today}-001"}
    assert {row.source_ref for row in rows} == {
        f"conversation:{first_id},{second_id}"
    }

    kept = await knowledge_rows(test_sessionmaker)
    assert [row.questions for row in kept] == ["邮费多少", "发票怎么开"]
    assert [
        (row.category, row.section_path, row.content_type, row.is_key_clause)
        for row in kept
    ] == [MINED_FIELDS, MINED_FIELDS]
    assert all(row.vectorize_status == "done" for row in kept)
    assert store.count() == 2

    # The dedupe pass embeds candidates first, then the reference set (empty
    # here), all in one call; the ingest pass is the second embedder call.
    assert embedder.calls[0] == ["邮费多少", "邮费 多少？", "发票怎么开"]
    assert len(embedder.calls) == 2

    transcript = llm.prompts[0]
    assert "用户: 邮费多少" in transcript
    assert "客服: 满 99 包邮" in transcript
    assert "用户: 发票怎么开" in transcript


async def test_mined_pair_key_clause_follows_answer_keywords(
    test_sessionmaker, clean_db, store
):
    """Mined rows run the same key-clause rule as documents and FAQ rows."""
    await seed_conversation(
        test_sessionmaker, exchange("运费怎么算", "满 99 元包邮，未满收取 10 元运费")
    )
    llm = FakeJsonModel(
        '[{"question":"运费怎么算","answer":"满 99 元包邮，未满收取 10 元运费"}]'
    )

    report = await mine(
        session_factory=test_sessionmaker,
        llm=llm,
        embedder=FakeEmbedder(),
        store=store,
    )

    assert report.kept == 1
    [row] = await knowledge_rows(test_sessionmaker)
    assert row.content_type == "mined"
    assert row.is_key_clause is True


async def test_semantic_duplicate_marked_discarded(
    test_sessionmaker, clean_db, store
):
    await seed_conversation(test_sessionmaker, exchange("邮费多少", "满 99 包邮"))
    await seed_conversation(test_sessionmaker, exchange("发票怎么开", "30 天内"))
    llm = FakeJsonModel(
        '[{"question":"邮费多少","answer":"满 99 包邮"},'
        '{"question":"发票怎么开","answer":"收货后 30 天内"}]'
    )
    # Every question maps to the same unit vector: cosine 1.0 >= 0.92.
    embedder = FakeEmbedder(fixed=one_hot(0))

    report = await mine(
        session_factory=test_sessionmaker,
        llm=llm,
        embedder=embedder,
        store=store,
    )

    assert (report.kept, report.discarded) == (1, 1)
    rows = await staging_rows(test_sessionmaker)
    assert [row.status for row in rows] == ["kept", "discarded"]
    kept = await knowledge_rows(test_sessionmaker)
    assert [row.questions for row in kept] == ["邮费多少"]
    assert store.count() == 1
    assert embedder.calls[0] == ["邮费多少", "发票怎么开"]


async def test_dedupe_threshold_parameter_is_used(
    test_sessionmaker, clean_db, store
):
    await seed_conversation(test_sessionmaker, exchange("邮费多少", "满 99 包邮"))
    await seed_conversation(test_sessionmaker, exchange("发票怎么开", "30 天内"))
    llm = FakeJsonModel(
        '[{"question":"邮费多少","answer":"满 99 包邮"},'
        '{"question":"发票怎么开","answer":"收货后 30 天内"}]'
    )
    embedder = FakeEmbedder(fixed=one_hot(0))

    # Cosine can never reach 1.01, so the duplicate must survive.
    report = await mine(
        session_factory=test_sessionmaker,
        llm=llm,
        embedder=embedder,
        store=store,
        dedupe_threshold=1.01,
    )

    assert (report.kept, report.discarded) == (2, 0)
    assert len(await knowledge_rows(test_sessionmaker)) == 2


async def test_mine_dedupes_against_existing_knowledge_questions(
    test_sessionmaker, clean_db, store
):
    async with test_sessionmaker() as session:
        await KnowledgeChunkRepository(session).upsert_many(
            [
                KnowledgeRecord(
                    category="历史对话挖掘",
                    questions="邮费 多少？",
                    answer="满 99 包邮",
                    section_path="历史对话挖掘",
                    content_type="mined",
                    is_key_clause=False,
                    source_root="历史对话挖掘",
                )
            ]
        )
    await seed_conversation(test_sessionmaker, exchange("邮费多少", "满 99 包邮"))
    llm = FakeJsonModel('[{"question":"邮费多少","answer":"满 99 包邮"}]')

    report = await mine(
        session_factory=test_sessionmaker,
        llm=llm,
        embedder=FakeEmbedder(),
        store=store,
    )

    assert (report.kept, report.discarded) == (0, 1)
    assert [row.status for row in await staging_rows(test_sessionmaker)] == [
        "discarded"
    ]
    kept = await knowledge_rows(test_sessionmaker)
    assert [row.questions for row in kept] == ["邮费 多少？"]
    # The empty ingest call still drains the seeded row's pending vector.
    assert store.count() == 1


async def test_semantic_dedupe_against_earlier_staging_question(
    test_sessionmaker, clean_db, store
):
    async with test_sessionmaker() as session:
        repo = QAStagingRepository(session)
        await repo.add_batch(
            "20260101-001", [("conversation:0", "邮费多少钱", "满 99 包邮")]
        )
        earlier = await repo.extracted()
        await repo.mark([earlier[0].id], "discarded")
    await seed_conversation(test_sessionmaker, exchange("邮费多少", "满 99 包邮"))
    llm = FakeJsonModel('[{"question":"邮费多少","answer":"满 99 包邮"}]')
    embedder = FakeEmbedder(fixed=one_hot(0))

    report = await mine(
        session_factory=test_sessionmaker,
        llm=llm,
        embedder=embedder,
        store=store,
    )

    assert (report.kept, report.discarded) == (0, 1)
    assert [row.status for row in await staging_rows(test_sessionmaker)] == [
        "discarded",
        "discarded",
    ]
    assert await knowledge_rows(test_sessionmaker) == []
    # Candidate first, then the earlier staging question as reference.
    assert embedder.calls[0] == ["邮费多少", "邮费多少钱"]


async def test_second_mine_run_keeps_rows_written_by_first(
    test_sessionmaker, clean_db, store
):
    await seed_conversation(test_sessionmaker, exchange("邮费多少", "满 99 包邮"))

    first = await mine(
        session_factory=test_sessionmaker,
        llm=FakeJsonModel('[{"question":"邮费多少","answer":"满 99 包邮"}]'),
        embedder=FakeEmbedder({"邮费多少": one_hot(0)}),
        store=store,
    )
    assert first.kept == 1
    first_rows = await knowledge_rows(test_sessionmaker)
    assert [row.questions for row in first_rows] == ["邮费多少"]

    # Same conversation, different extracted pair: mining is incremental, so the
    # first run's row must survive (``ingest_records(..., prune=False)``).  A
    # default full-source prune would delete it as stale.
    second = await mine(
        session_factory=test_sessionmaker,
        llm=FakeJsonModel('[{"question":"发票怎么开","answer":"收货后 30 天内"}]'),
        embedder=FakeEmbedder(
            {"邮费多少": one_hot(0), "发票怎么开": one_hot(1)}
        ),
        store=store,
    )

    assert second.kept == 1
    kept = await knowledge_rows(test_sessionmaker)
    assert [row.questions for row in kept] == ["邮费多少", "发票怎么开"]
    assert first_rows[0].id in [row.id for row in kept]
    assert store.count() == 2
    staging = await staging_rows(test_sessionmaker)
    assert [row.status for row in staging] == ["kept", "kept"]
    assert all(row.batch_no == staging[0].batch_no for row in staging)


# ---------------------------------------------------------------------------
# Complete turns, batching limits and failure handling
# ---------------------------------------------------------------------------


async def test_only_complete_turns_reach_the_llm(
    test_sessionmaker, clean_db, store
):
    await seed_conversation(test_sessionmaker, exchange("邮费多少", "满 99 包邮"))
    await seed_conversation(
        test_sessionmaker, [{"role": "user", "content": "只问没答"}]
    )
    await seed_conversation(
        test_sessionmaker,
        [
            {"role": "user", "content": "工具问题"},
            {
                "role": "assistant",
                "content": "我来查一下",
                "tool_calls": [{"id": "call_1", "type": "function"}],
            },
        ],
    )
    await seed_conversation(
        test_sessionmaker,
        [
            {"role": "user", "content": "空回答"},
            {"role": "assistant", "content": "   "},
        ],
    )
    llm = FakeJsonModel('[{"question":"邮费多少","answer":"满 99 包邮"}]')

    report = await mine(
        session_factory=test_sessionmaker,
        llm=llm,
        embedder=FakeEmbedder(),
        store=store,
    )

    assert report.batches == 1
    transcript = llm.prompts[0]
    assert "用户: 邮费多少" in transcript
    assert "客服: 满 99 包邮" in transcript
    assert "只问没答" not in transcript
    assert "工具问题" not in transcript
    assert "我来查一下" not in transcript
    assert "空回答" not in transcript


async def test_tool_call_turn_mines_the_final_answer(
    test_sessionmaker, clean_db, store
):
    """A tool-calling step is not the answer; the plain reply after it is."""
    await seed_conversation(
        test_sessionmaker,
        [
            {"role": "user", "content": "邮费多少"},
            {
                "role": "assistant",
                "content": "我来查一下",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "query_faq", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "content": '{"found": true}', "tool_call_id": "call_1"},
            {"role": "assistant", "content": "满 99 包邮"},
        ],
    )
    llm = FakeJsonModel('[{"question":"邮费多少","answer":"满 99 包邮"}]')

    report = await mine(
        session_factory=test_sessionmaker,
        llm=llm,
        embedder=FakeEmbedder(),
        store=store,
    )

    assert report.kept == 1
    transcript = llm.prompts[0]
    assert "用户: 邮费多少" in transcript
    assert "客服: 满 99 包邮" in transcript
    assert "我来查一下" not in transcript
    assert "query_faq" not in transcript
    assert "found" not in transcript


async def test_batch_numbers_follow_batch_size(test_sessionmaker, clean_db, store):
    first_id = await seed_conversation(
        test_sessionmaker, exchange("邮费多少", "满 99 包邮")
    )
    second_id = await seed_conversation(
        test_sessionmaker, exchange("发票怎么开", "收货后 30 天内")
    )
    llm = FakeJsonModel(
        [
            '[{"question":"邮费多少","answer":"满 99 包邮"}]',
            '[{"question":"发票怎么开","answer":"收货后 30 天内"}]',
        ]
    )

    report = await mine(
        session_factory=test_sessionmaker,
        llm=llm,
        embedder=FakeEmbedder(
            {"邮费多少": one_hot(0), "发票怎么开": one_hot(1)}
        ),
        store=store,
        batch_size=1,
    )

    assert report.batches == 2
    assert len(llm.calls) == 2
    rows = await staging_rows(test_sessionmaker)
    today = datetime.now().strftime("%Y%m%d")
    assert [(row.batch_no, row.source_ref) for row in rows] == [
        (f"{today}-001", f"conversation:{first_id}"),
        (f"{today}-002", f"conversation:{second_id}"),
    ]
    assert [row.status for row in rows] == ["kept", "kept"]


async def test_max_conversations_limits_the_run(
    test_sessionmaker, clean_db, store
):
    first_id = await seed_conversation(
        test_sessionmaker, exchange("邮费多少", "满 99 包邮")
    )
    await seed_conversation(
        test_sessionmaker, exchange("发票怎么开", "收货后 30 天内")
    )
    llm = FakeJsonModel('[{"question":"邮费多少","answer":"满 99 包邮"}]')

    report = await mine(
        session_factory=test_sessionmaker,
        llm=llm,
        embedder=FakeEmbedder({"邮费多少": one_hot(0)}),
        store=store,
        max_conversations=1,
    )

    assert report.batches == 1
    assert "发票怎么开" not in llm.prompts[0]
    rows = await staging_rows(test_sessionmaker)
    assert [row.source_ref for row in rows] == [f"conversation:{first_id}"]


async def test_batch_failure_skips_the_whole_batch(
    test_sessionmaker, clean_db, store, caplog
):
    await seed_conversation(test_sessionmaker, exchange("邮费多少", "满 99 包邮"))
    llm = FakeJsonModel(["not json", "still bad"])

    with caplog.at_level(logging.WARNING, logger="app.knowledge.mining"):
        report = await mine(
            session_factory=test_sessionmaker,
            llm=llm,
            embedder=FakeEmbedder(),
            store=store,
        )

    assert report == MiningReport(batches=1, extracted=0, kept=0, discarded=0)
    assert len(llm.calls) == 2
    assert await staging_rows(test_sessionmaker) == []
    assert await knowledge_rows(test_sessionmaker) == []
    assert store.count() == 0
    assert any(
        record.levelno == logging.WARNING for record in caplog.records
    )


async def test_mine_with_no_conversations_is_a_noop(
    test_sessionmaker, clean_db, store
):
    llm = FakeJsonModel("[]")
    embedder = FakeEmbedder()

    report = await mine(
        session_factory=test_sessionmaker,
        llm=llm,
        embedder=embedder,
        store=store,
    )

    assert report == MiningReport(batches=0, extracted=0, kept=0, discarded=0)
    assert llm.calls == []
    assert embedder.calls == []
    assert await knowledge_rows(test_sessionmaker) == []
