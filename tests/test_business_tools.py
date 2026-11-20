"""Tests for the business tools.

``query_faq`` now hides vector retrieval behind a ``KnowledgeService``; these
tests inject a fake service so the tool contract (empty query short-circuit,
``found`` semantics, the exact three keys per match, failure propagation) is
checked without Milvus or an embedding provider at all.  The real retrieval path
is covered by ``tests/test_retrieval.py``.
"""

import pytest

from app.config import Settings
from app.db.models import Conversation
from app.db.repositories.conversations import ConversationRepository
from app.knowledge.retrieval import RetrievedChunk
from app.tools.business import build_faq_tool, build_ticket_tool


def make_hit(
    *,
    chunk_id: int = 1,
    question: str = "运费怎么算",
    answer: str = "单笔订单满 99 元包邮",
    category: str = "退货退款政策 > 运费",
    score: float = 0.92,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=score,
        category=category,
        question=question,
        answer=answer,
        section_path="运费政策 > 运费怎么算",
    )


class FakeRetriever:
    def __init__(
        self,
        chunks: list[RetrievedChunk] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.chunks = list(chunks or [])
        self.error = error
        self.calls: list[tuple[str, int | None]] = []

    async def search(self, query: str, limit: int | None = None):
        self.calls.append((query, limit))
        if self.error is not None:
            raise self.error
        return self.chunks


class FakeKnowledgeService:
    def __init__(
        self,
        chunks: list[RetrievedChunk] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.retriever = FakeRetriever(chunks, error)


async def test_faq_tool_blank_query_short_circuits(test_sessionmaker) -> None:
    service = FakeKnowledgeService([make_hit()])
    tool = build_faq_tool(test_sessionmaker, knowledge_service=service)

    result = await tool.ainvoke({"query": "   ", "limit": 3})

    assert result == {"found": False, "matches": []}
    assert service.retriever.calls == []


async def test_faq_tool_returns_found_matches_with_exact_keys(
    test_sessionmaker,
) -> None:
    service = FakeKnowledgeService(
        [
            make_hit(chunk_id=1, question="运费怎么算"),
            make_hit(chunk_id=2, question="邮费多少", answer="满 99 包邮"),
        ]
    )
    tool = build_faq_tool(test_sessionmaker, knowledge_service=service)

    result = await tool.ainvoke({"query": "邮费是多少", "limit": 2})

    assert result["found"] is True
    assert service.retriever.calls == [("邮费是多少", 2)]
    assert [match["question"] for match in result["matches"]] == [
        "运费怎么算",
        "邮费多少",
    ]
    for match in result["matches"]:
        assert set(match) == {"question", "answer", "category"}
    assert result["matches"][0] == {
        "question": "运费怎么算",
        "answer": "单笔订单满 99 元包邮",
        "category": "退货退款政策 > 运费",
    }


async def test_faq_tool_empty_retrieval_is_not_found(test_sessionmaker) -> None:
    service = FakeKnowledgeService([])
    tool = build_faq_tool(test_sessionmaker, knowledge_service=service)

    result = await tool.ainvoke({"query": "运费怎么算", "limit": 3})

    assert result == {"found": False, "matches": []}


async def test_faq_tool_lets_retrieval_errors_propagate(test_sessionmaker) -> None:
    service = FakeKnowledgeService(error=RuntimeError("milvus unavailable"))
    tool = build_faq_tool(test_sessionmaker, knowledge_service=service)

    with pytest.raises(RuntimeError, match="milvus unavailable"):
        await tool.ainvoke({"query": "运费怎么算", "limit": 3})


async def test_lazy_knowledge_service_is_used_on_first_call(
    monkeypatch, settings: Settings
) -> None:
    service = FakeKnowledgeService([make_hit()])
    resolved: list[Settings] = []

    def fake_get_knowledge_service(active_settings: Settings) -> FakeKnowledgeService:
        resolved.append(active_settings)
        return service

    monkeypatch.setattr(
        "app.tools.business.get_knowledge_service",
        fake_get_knowledge_service,
    )

    tool = build_faq_tool(None, settings=settings)
    assert resolved == []
    result = await tool.ainvoke({"query": "运费怎么算", "limit": 3})

    assert resolved == [settings]
    assert service.retriever.calls == [("运费怎么算", 3)]
    assert result["found"] is True


async def test_ticket_tool_writes_ticket_and_handoff(
    test_sessionmaker, clean_db
) -> None:
    async with test_sessionmaker() as session:
        conversation = await ConversationRepository(session).create("u1")
        await session.commit()
        conversation_id = conversation.id

    tool = build_ticket_tool(test_sessionmaker, conversation_id)
    result = await tool.ainvoke({"description": "我要投诉物流", "ticket_type": "投诉"})

    assert result["ticket_no"].startswith("T")
    async with test_sessionmaker() as session:
        refreshed = await session.get(Conversation, conversation_id)
        assert refreshed is not None
        assert refreshed.status == "已转人工"
