"""Tests for the online retrieval path.

The vector half runs against a real Milvus Lite store in ``tmp_path``; the
relational half runs against the real MySQL test database (``test_sessionmaker``
+ ``clean_db``).  Only the embedding provider is faked -- it is the one
dependency that would need the network, and deterministic vectors make the
expected similarity order obvious.
"""

import logging
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from app.config import Settings
from app.db.engine import dispose_engine
from app.db.models import KnowledgeChunk
from app.knowledge.embedder import EmbeddingClient
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.models import KnowledgeRecord
from app.knowledge.repository import KnowledgeChunkRepository
from app.knowledge.retrieval import KnowledgeRetriever, RetrievedChunk
from app.knowledge.service import (
    build_knowledge_service,
    get_knowledge_service,
    reset_knowledge_service,
)

DIMENSION = 4


class FakeEmbedder:
    """Returns one fixed vector for every input and records the call batches."""

    def __init__(self, vector: Sequence[float] | None = None) -> None:
        self.vector = list(vector) if vector is not None else [1.0, 0.0, 0.0, 0.0]
        self.calls: list[list[str]] = []

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [list(self.vector) for _ in texts]


def make_record(
    *,
    questions: str = "运费怎么算",
    answer: str = "单笔订单满 99 元包邮",
    category: str = "退货退款政策 > 运费",
    section_path: str = "运费政策 > 运费怎么算",
    content_type: str = "policy",
) -> KnowledgeRecord:
    return KnowledgeRecord(
        category=category,
        questions=questions,
        answer=answer,
        section_path=section_path,
        content_type=content_type,
        is_key_clause=False,
        source_root="运费政策",
    )


async def add_chunks(
    session_factory, records: Sequence[KnowledgeRecord]
) -> list[KnowledgeChunk]:
    """Persist records in MySQL; return the stored rows with their ids."""
    async with session_factory() as session:
        rows, _ = await KnowledgeChunkRepository(session).upsert_many(records)
        return rows


def make_retriever(
    store: KnowledgeVectorStore,
    session_factory,
    embedder: FakeEmbedder,
    *,
    top_k: int = 3,
    min_score: float = 0.35,
) -> KnowledgeRetriever:
    return KnowledgeRetriever(
        session_factory=session_factory,
        embedder=embedder,
        store=store,
        top_k=top_k,
        min_score=min_score,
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


async def test_search_filters_low_scores_and_hydrates_mysql(
    test_sessionmaker, clean_db, store
):
    rows = await add_chunks(
        test_sessionmaker,
        [
            make_record(questions="运费怎么算\n含偏远地区吗"),
            make_record(
                questions="退货时限",
                answer="7 天无理由退货",
                category="退货退款政策 > 退货",
                section_path="退货政策 > 退货时限",
            ),
        ],
    )
    store.upsert(
        [
            (rows[0].id, "policy", [1.0, 0.0, 0.0, 0.0]),
            (rows[1].id, "policy", [0.0, 1.0, 0.0, 0.0]),
        ]
    )

    retriever = make_retriever(
        store,
        test_sessionmaker,
        FakeEmbedder([1.0, 0.0, 0.0, 0.0]),
        min_score=0.35,
    )
    hits = await retriever.search("运费怎么算")

    assert [hit.chunk_id for hit in hits] == [rows[0].id]
    hit = hits[0]
    assert isinstance(hit, RetrievedChunk)
    assert hit.score == pytest.approx(1.0)
    # The newline in ``questions`` is flattened for the tool result.
    assert hit.question == "运费怎么算 / 含偏远地区吗"
    assert hit.answer == "单笔订单满 99 元包邮"
    assert hit.category == "退货退款政策 > 运费"
    assert hit.section_path == "运费政策 > 运费怎么算"


async def test_search_keeps_store_similarity_order(
    test_sessionmaker, clean_db, store
):
    rows = await add_chunks(
        test_sessionmaker,
        [
            make_record(questions="运费怎么算"),
            make_record(questions="包邮门槛是多少"),
        ],
    )
    # The better vector belongs to the larger MySQL id, so sorting by id would
    # hide a wrong implementation: the order must come from the store.
    store.upsert(
        [
            (rows[0].id, "policy", [0.6, 0.8, 0.0, 0.0]),
            (rows[1].id, "policy", [1.0, 0.0, 0.0, 0.0]),
        ]
    )

    retriever = make_retriever(
        store,
        test_sessionmaker,
        FakeEmbedder([1.0, 0.0, 0.0, 0.0]),
        min_score=0.35,
    )
    hits = await retriever.search("运费怎么算", limit=2)

    assert [hit.chunk_id for hit in hits] == [rows[1].id, rows[0].id]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[1].score == pytest.approx(0.6)


async def test_search_skips_vectors_missing_from_mysql(
    test_sessionmaker, clean_db, store, caplog
):
    rows = await add_chunks(test_sessionmaker, [make_record()])
    store.upsert(
        [
            (rows[0].id, "policy", [1.0, 0.0, 0.0, 0.0]),
            # Stale vector left behind by an interrupted prune: no MySQL row.
            (999, "faq", [1.0, 0.0, 0.0, 0.0]),
        ]
    )

    retriever = make_retriever(
        store,
        test_sessionmaker,
        FakeEmbedder([1.0, 0.0, 0.0, 0.0]),
    )
    with caplog.at_level(logging.WARNING, logger="app.knowledge.retrieval"):
        hits = await retriever.search("运费怎么算", limit=2)

    assert [hit.chunk_id for hit in hits] == [rows[0].id]
    assert "999" in caplog.text


async def test_empty_collection_returns_empty_list(
    test_sessionmaker, clean_db, store
):
    embedder = FakeEmbedder([1.0, 0.0, 0.0, 0.0])
    retriever = make_retriever(store, test_sessionmaker, embedder)

    hits = await retriever.search("运费怎么算")

    assert hits == []
    assert embedder.calls == [["运费怎么算"]]


async def test_blank_query_makes_no_embedding_call(store, test_sessionmaker):
    embedder = FakeEmbedder([1.0, 0.0, 0.0, 0.0])
    retriever = make_retriever(store, test_sessionmaker, embedder)

    assert await retriever.search("   ") == []
    assert await retriever.search("") == []
    assert embedder.calls == []


async def test_build_knowledge_service_wires_dependencies(tmp_path, settings):
    service_settings = settings.model_copy(
        update={"knowledge_milvus_uri": str(tmp_path / "service.db")}
    )
    service = build_knowledge_service(service_settings)
    try:
        assert isinstance(service.embedder, EmbeddingClient)
        assert isinstance(service.store, KnowledgeVectorStore)
        assert isinstance(service.retriever, KnowledgeRetriever)
        assert service.retriever.embedder is service.embedder
        assert service.retriever.store is service.store
        assert (
            service.retriever.top_k,
            service.retriever.min_score,
        ) == (service_settings.kb_top_k, service_settings.kb_min_score)
        # A never-built knowledge base gets an empty collection at construction,
        # so the first query answers found=false instead of raising.
        assert service.store.has_collection() is True
    finally:
        await service.aclose()
        await dispose_engine()


def test_get_knowledge_service_is_a_settings_cache(monkeypatch, settings):
    built: list[object] = []

    def fake_build(active_settings: Settings) -> object:
        service = object()
        built.append(service)
        return service

    monkeypatch.setattr("app.knowledge.service.build_knowledge_service", fake_build)
    service_settings = settings.model_copy(
        update={"knowledge_milvus_uri": "./data/retrieval-test.db"}
    )
    try:
        first = get_knowledge_service(service_settings)
        again = get_knowledge_service(service_settings.model_copy())
        assert again is first
        assert built == [first]
    finally:
        reset_knowledge_service()

    rebuilt = get_knowledge_service(service_settings)
    try:
        assert rebuilt is not first
        assert built == [first, rebuilt]
    finally:
        reset_knowledge_service()
