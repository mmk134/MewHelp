import asyncio
import os
from collections.abc import AsyncIterator, Callable

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk, BaseMessage
from sqlalchemy import delete, update
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

os.environ.setdefault("LLM_BASE_URL", "http://test.local/v1")
os.environ.setdefault("LLM_MODEL", "test-model")
os.environ.setdefault("LLM_API_KEY", "test-key")

from app.config import Settings, get_settings  # noqa: E402
from app.db.models import (  # noqa: E402
    Conversation,
    FAQ,
    KnowledgeChunk,
    Message,
    QAExtractionStaging,
    Ticket,
)
from app.llm import get_chat_model, get_structured_model  # noqa: E402
from app.main import create_app  # noqa: E402


class FakeChatModel:
    def __init__(
        self,
        chunks: list[str],
        *,
        error_at: int | None = None,
        error: Exception | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.error_at = error_at
        self.error = error
        self.calls: list[list[BaseMessage]] = []

    async def astream(
        self,
        messages: list[BaseMessage],
    ) -> AsyncIterator[AIMessageChunk]:
        self.calls.append(list(messages))
        for index, text in enumerate(self.chunks):
            if self.error is not None and self.error_at == index:
                raise self.error
            yield AIMessageChunk(content=text)
            await asyncio.sleep(0)
        if self.error is not None and self.error_at == len(self.chunks):
            raise self.error


class FakeStructuredModel:
    def __init__(self, *, result: object = None, error: Exception | None = None):
        self.result = result
        self.error = error
        self.prompts: list[str] = []

    async def ainvoke(self, prompt: str) -> object:
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return self.result


@pytest.fixture
def fake_chat_model() -> type[FakeChatModel]:
    return FakeChatModel


@pytest.fixture
def fake_structured_model() -> type[FakeStructuredModel]:
    return FakeStructuredModel


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_base_url="http://test.local/v1",
        llm_model="test-model",
        llm_api_key="test-key",
        llm_temperature=0.3,
        llm_max_output_tokens=100,
        llm_context_tokens=1000,
        brand_name="MewShop",
        service_channel="在线客服",
        database_url="mysql+aiomysql://root:test@127.0.0.1:3306/mewhelp_ch02_test?charset=utf8mb4",
        test_database_url="mysql+aiomysql://root:test@127.0.0.1:3306/mewhelp_ch02_test?charset=utf8mb4",
        tool_timeout_seconds=5.0,
        tool_max_attempts=2,
        demo_user_id="web-demo",
        embedding_base_url="http://embed.local/v1",
        embedding_model="BAAI/bge-m3",
        embedding_api_key="sk-test",
        knowledge_milvus_uri="./data/t.db",
    )


@pytest.fixture
def make_client(
    settings: Settings,
) -> Callable[..., tuple[TestClient, object]]:
    def factory(
        *,
        chat_model: FakeChatModel | None = None,
        structured_model: FakeStructuredModel | None = None,
        setting_overrides: dict[str, object] | None = None,
    ) -> tuple[TestClient, object]:
        active_settings = settings
        if setting_overrides:
            active_settings = settings.model_copy(update=setting_overrides)

        app = create_app(validate_settings=False)
        app.dependency_overrides[get_settings] = lambda: active_settings
        if chat_model is not None:
            app.dependency_overrides[get_chat_model] = lambda: chat_model
        if structured_model is not None:
            app.dependency_overrides[get_structured_model] = (
                lambda: structured_model
            )

        return TestClient(app), app

    return factory


@pytest_asyncio.fixture
async def test_sessionmaker():
    test_settings = Settings()
    engine = create_async_engine(test_settings.test_database_url, pool_pre_ping=True)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


async def _clean_test_tables(session) -> None:
    await session.execute(
        update(KnowledgeChunk).values(prev_chunk_id=None, next_chunk_id=None)
    )
    await session.execute(delete(KnowledgeChunk))
    await session.execute(delete(QAExtractionStaging))
    await session.execute(delete(Ticket))
    await session.execute(delete(Message))
    await session.execute(delete(Conversation))
    await session.execute(delete(FAQ))
    await session.commit()


@pytest_asyncio.fixture
async def clean_db(test_sessionmaker):
    test_url = Settings().test_database_url
    if not test_url:
        raise RuntimeError("TEST_DATABASE_URL is not configured; refusing to clean")
    db_name = make_url(test_url).database or ""
    if "test" not in db_name:
        raise RuntimeError(f"refusing to clean non-test database: {db_name!r}")

    async with test_sessionmaker() as session:
        await _clean_test_tables(session)

    yield

    async with test_sessionmaker() as session:
        await _clean_test_tables(session)
