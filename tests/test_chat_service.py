from langchain_core.messages import AIMessage, AIMessageChunk
from sqlalchemy import select

from app.db.models import Message
from app.db.repositories.conversations import ConversationRepository
from app.services.chat import ChatService, ConversationLocks, ConversationNotFound
from app.tools.registry import ToolExecutionResult


class FakeBoundDecision:
    def __init__(self, decision):
        self.decision = decision
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(list(messages))
        return self.decision


class FakeDecisionModel:
    def __init__(self, decision):
        self.decision = decision
        self.bound = None
        self.bound_model = None

    def bind_tools(self, tools):
        self.bound = tools
        self.bound_model = FakeBoundDecision(self.decision)
        return self.bound_model


class FakeRaisingDecisionModel:
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        raise RuntimeError("model down")


class FakeFinalModel:
    def __init__(self, chunks=None, error=None):
        self.chunks = chunks or []
        self.error = error
        self.calls = []

    async def astream(self, messages):
        self.calls.append(list(messages))
        if self.error:
            raise self.error
        for text in self.chunks:
            yield AIMessageChunk(content=text)


class FakeRegistry:
    def __init__(self, result):
        self.result = result
        self.tools = []
        self.calls = []

    def label_for(self, name):
        return "物流查询" if name == "query_logistics" else name

    async def execute(self, call):
        self.calls.append(call)
        return self.result


def make_service(test_sessionmaker, settings, decision, final, registry):
    return ChatService(
        session_factory=test_sessionmaker,
        decision_model=decision,
        final_model=final,
        settings=settings,
        locks=ConversationLocks(),
        tool_registry_factory=lambda session_factory, conversation_id, active_settings: registry,
    )


async def collect_events(service, conversation_id, text):
    return [event async for event in service.stream_turn(conversation_id, text)]


async def test_no_tool_turn_persists_user_and_final(
    test_sessionmaker, clean_db, settings
) -> None:
    decision = FakeDecisionModel(AIMessage(content="", tool_calls=[]))
    final = FakeFinalModel(["你好，", "请问有什么可以帮您？"])
    registry = FakeRegistry(ToolExecutionResult(ok=True, tool="x"))
    service = make_service(test_sessionmaker, settings, decision, final, registry)
    conversation_id = await service.open_conversation(None)
    events = await collect_events(service, conversation_id, "你好")

    assert [e["event"] for e in events] == ["token", "token", "done"]
    assert events[-1]["data"]["conversation_id"] == conversation_id

    async with test_sessionmaker() as session:
        rows = list(await session.scalars(select(Message).order_by(Message.id)))
    assert [(r.role, r.content) for r in rows] == [
        ("user", "你好"),
        ("assistant", "你好，请问有什么可以帮您？"),
    ]


async def test_tool_turn_persists_full_trace_and_events(
    test_sessionmaker, clean_db, settings
) -> None:
    decision = FakeDecisionModel(
        AIMessage(
            content="",
            tool_calls=[
                {"name": "query_logistics", "args": {"order_id": "1001"}, "id": "call_1"}
            ],
        )
    )
    final = FakeFinalModel(["您的订单正在派送。"])
    registry = FakeRegistry(
        ToolExecutionResult(
            ok=True,
            tool="query_logistics",
            data={"status": "运输中"},
            duration_ms=12,
        )
    )
    service = make_service(test_sessionmaker, settings, decision, final, registry)
    conversation_id = await service.open_conversation(None)
    events = await collect_events(service, conversation_id, "订单 1001 的物流到哪了")

    assert [e["event"] for e in events] == ["tool", "tool", "token", "done"]
    assert events[0]["data"]["status"] == "running"
    assert events[1]["data"]["ok"] is True

    async with test_sessionmaker() as session:
        rows = list(await session.scalars(select(Message).order_by(Message.id)))
    assert [r.role for r in rows] == ["user", "assistant", "tool", "assistant"]
    assert rows[1].tool_calls == [
        {"name": "query_logistics", "args": {"order_id": "1001"}, "id": "call_1"}
    ]
    assert rows[2].tool_call_id == "call_1"


async def test_tool_error_still_generates_final_answer(
    test_sessionmaker, clean_db, settings
) -> None:
    decision = FakeDecisionModel(
        AIMessage(
            content="",
            tool_calls=[{"name": "query_faq", "args": {"query": "邮费"}, "id": "call_2"}],
        )
    )
    final = FakeFinalModel(["抱歉，FAQ 查询暂时失败，请稍后再试。"])
    registry = FakeRegistry(
        ToolExecutionResult(
            ok=False,
            tool="query_faq",
            error={"type": "timeout", "message": "工具执行超时"},
            attempts=2,
            duration_ms=4,
        )
    )
    service = make_service(test_sessionmaker, settings, decision, final, registry)
    conversation_id = await service.open_conversation(None)
    events = await collect_events(service, conversation_id, "邮费是多少")

    assert [e["event"] for e in events] == ["tool", "tool", "token", "done"]
    assert events[0]["data"]["args"] == {"query": "邮费"}
    assert events[1]["data"]["ok"] is False

    async with test_sessionmaker() as session:
        rows = list(await session.scalars(select(Message).order_by(Message.id)))
    assert [r.role for r in rows] == ["user", "assistant", "tool", "assistant"]
    assert '"ok": false' in rows[2].content


async def test_final_failure_leaves_incomplete_turn_and_is_not_replayed(
    test_sessionmaker, clean_db, settings
) -> None:
    decision = FakeDecisionModel(
        AIMessage(
            content="",
            tool_calls=[
                {"name": "query_logistics", "args": {"order_id": "1001"}, "id": "call_3"}
            ],
        )
    )
    final = FakeFinalModel(error=RuntimeError("upstream down"))
    registry = FakeRegistry(
        ToolExecutionResult(ok=True, tool="query_logistics", data={}, duration_ms=3)
    )
    service = make_service(test_sessionmaker, settings, decision, final, registry)
    conversation_id = await service.open_conversation(None)
    events = await collect_events(service, conversation_id, "物流")

    assert [e["event"] for e in events] == ["tool", "tool", "error"]

    async with test_sessionmaker() as session:
        rows = list(await session.scalars(select(Message).order_by(Message.id)))
    assert [r.role for r in rows] == ["user", "assistant", "tool"]

    second_decision = FakeDecisionModel(AIMessage(content="", tool_calls=[]))
    second_final = FakeFinalModel(["新回复"])
    second_registry = FakeRegistry(ToolExecutionResult(ok=True, tool="x"))
    second_service = make_service(
        test_sessionmaker, settings, second_decision, second_final, second_registry
    )
    await collect_events(second_service, conversation_id, "继续")
    replayed = second_decision.bound_model.calls[0]
    assert all(m.content not in {"物流", "已停止"} for m in replayed)


async def test_open_conversation_missing_raises(
    test_sessionmaker, clean_db, settings
) -> None:
    service = ChatService(
        session_factory=test_sessionmaker,
        decision_model=FakeDecisionModel(AIMessage(content="", tool_calls=[])),
        final_model=FakeFinalModel(["x"]),
        settings=settings,
        locks=ConversationLocks(),
        tool_registry_factory=lambda sf, cid, active_settings: FakeRegistry(
            ToolExecutionResult(ok=True, tool="x")
        ),
    )
    try:
        await service.open_conversation(999999)
    except ConversationNotFound:
        pass
    else:
        raise AssertionError("expected ConversationNotFound")


async def test_history_read_failure_yields_error(
    test_sessionmaker, clean_db, settings, monkeypatch
) -> None:
    async def _boom(self, conversation_id):
        raise RuntimeError("db down")

    monkeypatch.setattr(ConversationRepository, "list_messages", _boom)

    service = ChatService(
        session_factory=test_sessionmaker,
        decision_model=FakeDecisionModel(AIMessage(content="", tool_calls=[])),
        final_model=FakeFinalModel(["x"]),
        settings=settings,
        locks=ConversationLocks(),
        tool_registry_factory=lambda sf, cid, active_settings: FakeRegistry(
            ToolExecutionResult(ok=True, tool="x")
        ),
    )
    conversation_id = await service.open_conversation(None)
    events = await collect_events(service, conversation_id, "你好")

    assert [e["event"] for e in events] == ["error"]
    assert events[0]["data"]["code"] == "database_error"
    assert events[0]["data"]["message"] == "历史读取失败，请稍后重试"


async def test_decision_model_error_yields_upstream_error(
    test_sessionmaker, clean_db, settings
) -> None:
    service = ChatService(
        session_factory=test_sessionmaker,
        decision_model=FakeRaisingDecisionModel(),
        final_model=FakeFinalModel(["x"]),
        settings=settings,
        locks=ConversationLocks(),
        tool_registry_factory=lambda sf, cid, active_settings: FakeRegistry(
            ToolExecutionResult(ok=True, tool="x")
        ),
    )
    conversation_id = await service.open_conversation(None)
    events = await collect_events(service, conversation_id, "你好")

    assert [e["event"] for e in events] == ["error"]
    assert events[0]["data"]["code"] == "upstream_error"


async def test_final_empty_response_yields_empty_response(
    test_sessionmaker, clean_db, settings
) -> None:
    service = make_service(
        test_sessionmaker,
        settings,
        FakeDecisionModel(AIMessage(content="", tool_calls=[])),
        FakeFinalModel([]),
        FakeRegistry(ToolExecutionResult(ok=True, tool="x")),
    )
    conversation_id = await service.open_conversation(None)
    events = await collect_events(service, conversation_id, "你好")

    assert [e["event"] for e in events] == ["error"]
    assert events[0]["data"]["code"] == "empty_response"


async def test_final_persist_failure_yields_database_error(
    test_sessionmaker, clean_db, settings, monkeypatch
) -> None:
    original = ConversationRepository.append_message

    async def _flaky_append(
        self, conversation_id, role, content, *, tool_calls=None, tool_call_id=None
    ):
        if role == "assistant" and tool_calls is None and content:
            raise RuntimeError("db down")
        return await original(
            self,
            conversation_id,
            role,
            content,
            tool_calls=tool_calls,
            tool_call_id=tool_call_id,
        )

    monkeypatch.setattr(ConversationRepository, "append_message", _flaky_append)

    service = make_service(
        test_sessionmaker,
        settings,
        FakeDecisionModel(AIMessage(content="", tool_calls=[])),
        FakeFinalModel(["回复"]),
        FakeRegistry(ToolExecutionResult(ok=True, tool="x")),
    )
    conversation_id = await service.open_conversation(None)
    events = await collect_events(service, conversation_id, "你好")

    assert [e["event"] for e in events] == ["token", "error"]
    assert events[-1]["data"]["code"] == "database_error"


async def test_complete_tool_turn_replays_only_user_and_final_assistant(
    test_sessionmaker, clean_db, settings
) -> None:
    decision = FakeDecisionModel(
        AIMessage(
            content="",
            tool_calls=[
                {"name": "query_logistics", "args": {"order_id": "1001"}, "id": "call_9"}
            ],
        )
    )
    final = FakeFinalModel(["您的订单正在派送。"])
    registry = FakeRegistry(
        ToolExecutionResult(
            ok=True,
            tool="query_logistics",
            data={"status": "运输中"},
            duration_ms=12,
        )
    )
    service = make_service(test_sessionmaker, settings, decision, final, registry)
    conversation_id = await service.open_conversation(None)
    await collect_events(service, conversation_id, "订单 1001 的物流到哪了")

    second_decision = FakeDecisionModel(AIMessage(content="", tool_calls=[]))
    second_final = FakeFinalModel(["好的"])
    second_registry = FakeRegistry(ToolExecutionResult(ok=True, tool="x"))
    second_service = make_service(
        test_sessionmaker, settings, second_decision, second_final, second_registry
    )
    await collect_events(second_service, conversation_id, "谢谢")

    replayed = second_decision.bound_model.calls[0]
    assert [type(m).__name__ for m in replayed] == [
        "SystemMessage",
        "HumanMessage",
        "AIMessage",
        "HumanMessage",
    ]

    contents = [str(m.content) for m in replayed]
    assert contents[1] == "订单 1001 的物流到哪了"
    assert contents[2] == "您的订单正在派送。"
    assert contents[3] == "谢谢"
    assert all("query_logistics" not in c for c in contents)
    assert all("运输中" not in c for c in contents)
