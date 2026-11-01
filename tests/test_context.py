import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.context import (
    ContextBudgetError,
    build_agent_messages,
    build_chat_messages,
    required_fixed_tokens,
)

SYSTEM = "系统提示"


def test_required_fixed_tokens_is_positive() -> None:
    assert required_fixed_tokens(SYSTEM, "你好") > 0


def test_keeps_recent_turns_and_drops_old_ones() -> None:
    history: list[BaseMessage] = [
        HumanMessage(content="旧的用户消息" * 50),
        AIMessage(content="旧的客服回复" * 50),
        HumanMessage(content="新的用户消息"),
        AIMessage(content="新的客服回复"),
    ]

    messages = build_chat_messages(
        system_prompt=SYSTEM,
        history=history,
        user_input="当前问题",
        context_tokens=200,
        max_output_tokens=50,
    )

    assert messages[0].content == SYSTEM
    assert messages[-1].content == "当前问题"
    assert any(m.content == "新的用户消息" for m in messages)
    assert any(m.content == "新的客服回复" for m in messages)
    assert all("旧的用户消息" not in str(m.content) for m in messages)
    assert all("旧的客服回复" not in str(m.content) for m in messages)


def test_trimmed_history_starts_with_human_message() -> None:
    history: list[BaseMessage] = [
        AIMessage(content="孤儿回复" * 100),
        HumanMessage(content="用户问题" * 100),
        AIMessage(content="客服回复" * 40),
    ]

    messages = build_chat_messages(
        system_prompt=SYSTEM,
        history=history,
        user_input="当前问题",
        context_tokens=230,
        max_output_tokens=50,
    )

    non_system = messages[1:]
    assert non_system
    assert isinstance(non_system[0], HumanMessage)


def test_current_message_over_budget_raises() -> None:
    with pytest.raises(ContextBudgetError):
        build_chat_messages(
            system_prompt=SYSTEM,
            history=[],
            user_input="很长" * 500,
            context_tokens=100,
            max_output_tokens=50,
        )


def test_agent_messages_keep_complete_pairs() -> None:
    history = [
        HumanMessage(content="旧问题" * 40),
        AIMessage(content="旧回答" * 40),
        HumanMessage(content="新问题"),
        AIMessage(content="新回答"),
    ]
    messages = build_agent_messages(
        system_prompt="系统",
        history=history,
        user_input="当前问题",
        context_tokens=120,
        max_output_tokens=50,
    )
    assert messages[0].content == "系统"
    assert messages[-1].content == "当前问题"
    assert any(m.content == "新问题" for m in messages)
    assert any(m.content == "新回答" for m in messages)
    assert all("旧问题" not in str(m.content) for m in messages)
    assert all("旧回答" not in str(m.content) for m in messages)


def test_agent_messages_drop_orphans() -> None:
    history = [AIMessage(content="孤儿回答"), HumanMessage(content="问题")]
    messages = build_agent_messages(
        system_prompt="系统",
        history=history,
        user_input="当前",
        context_tokens=500,
        max_output_tokens=50,
    )
    assert [m.content for m in messages] == ["系统", "当前"]
