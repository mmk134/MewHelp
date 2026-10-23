import asyncio

from langchain_core.messages import AIMessage, HumanMessage

from app.sessions import SessionStore


def test_sessions_are_isolated_and_keep_full_turns() -> None:
    store = SessionStore()
    store.commit_turn(
        "conversation-a",
        HumanMessage(content="用户问题"),
        AIMessage(content="客服回复"),
    )

    assert [m.content for m in store.history("conversation-a")] == [
        "用户问题",
        "客服回复",
    ]
    assert store.history("conversation-b") == []


def test_same_conversation_returns_same_lock() -> None:
    store = SessionStore()

    assert store.lock_for("a") is store.lock_for("a")
    assert store.lock_for("a") is not store.lock_for("b")


async def test_lock_serializes_workers() -> None:
    store = SessionStore()
    lock = store.lock_for("a")
    started = asyncio.Event()
    release = asyncio.Event()
    second_acquired = asyncio.Event()

    async def first_worker() -> None:
        async with lock:
            started.set()
            await release.wait()

    async def second_worker() -> None:
        await started.wait()
        async with lock:
            second_acquired.set()

    first_task = asyncio.create_task(first_worker())
    await started.wait()
    second_task = asyncio.create_task(second_worker())
    await asyncio.sleep(0.01)

    assert not second_acquired.is_set()

    release.set()
    await asyncio.gather(first_task, second_task)
    assert second_acquired.is_set()
