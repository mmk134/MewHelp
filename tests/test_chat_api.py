import json

import httpx

from app.config import get_settings
from app.main import create_app
from app.routers.chat import get_chat_service
from app.services.chat import ConversationNotFound


class FakeChatService:
    def __init__(self, events=None, open_error=None):
        self.events = events or []
        self.open_error = open_error

    async def open_conversation(self, conversation_id):
        if self.open_error:
            raise self.open_error
        return conversation_id or 7

    async def stream_turn(self, conversation_id, message):
        for event in self.events:
            yield event


def parse_sse(raw: str):
    parsed = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        lines = block.splitlines()
        event = next(line[7:] for line in lines if line.startswith("event: "))
        data = next(line[6:] for line in lines if line.startswith("data: "))
        parsed.append((event, json.loads(data)))
    return parsed


def make_async_client(settings, service):
    app = create_app(validate_settings=False)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_chat_service] = lambda: service
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    )


async def test_chat_sse_with_tool_events(settings) -> None:
    service = FakeChatService(
        events=[
            {"event": "tool", "data": {"name": "query_logistics", "status": "running"}},
            {"event": "tool", "data": {"name": "query_logistics", "status": "done", "ok": True}},
            {"event": "token", "data": {"delta": "正在派送"}},
            {"event": "done", "data": {"conversation_id": 7, "finish_reason": "stop"}},
        ]
    )
    async with make_async_client(settings, service) as client:
        response = await client.post(
            "/api/chat/stream",
            json={"message": "订单 1001 的物流到哪了", "conversation_id": None},
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert [e for e, _ in events] == ["meta", "tool", "tool", "token", "done"]
    assert events[0][1]["conversation_id"] == 7


async def test_chat_not_found_is_pre_stream_404(settings) -> None:
    service = FakeChatService(open_error=ConversationNotFound(999))
    async with make_async_client(settings, service) as client:
        response = await client.post(
            "/api/chat/stream",
            json={"message": "你好", "conversation_id": 999},
        )
    assert response.status_code == 404


async def test_chat_open_runtime_error_is_pre_stream_503(settings) -> None:
    service = FakeChatService(open_error=RuntimeError("db down"))
    async with make_async_client(settings, service) as client:
        response = await client.post(
            "/api/chat/stream",
            json={"message": "你好", "conversation_id": None},
        )
    assert response.status_code == 503
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["detail"] == "数据库暂时不可用，请稍后重试"


async def test_chat_bad_request_is_422(settings) -> None:
    async with make_async_client(settings, FakeChatService()) as client:
        response = await client.post(
            "/api/chat/stream",
            json={"message": "你好", "conversation_id": 0},
        )
    assert response.status_code == 422


async def test_chat_over_budget_is_413_before_service(settings) -> None:
    tiny = settings.model_copy(
        update={"llm_context_tokens": 30, "llm_max_output_tokens": 10}
    )
    service = FakeChatService(
        events=[{"event": "token", "data": {"delta": "unexpected"}}]
    )
    async with make_async_client(tiny, service) as client:
        response = await client.post(
            "/api/chat/stream",
            json={"message": "很长" * 100, "conversation_id": None},
        )
    assert response.status_code == 413
