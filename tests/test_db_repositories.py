from datetime import datetime as _real_datetime

from sqlalchemy import select

import app.db.repositories.tickets as tickets_mod
from app.db.models import Conversation, FAQ, Message, Ticket
from app.db.repositories.conversations import ConversationRepository
from app.db.repositories.faq import FAQRepository
from app.db.repositories.tickets import TicketRepository


class _FixedDatetime:
    @staticmethod
    def now() -> _real_datetime:
        return _real_datetime(2026, 1, 1, 0, 0, 0)


class _FakeUuid:
    def __init__(self, hex_value: str) -> None:
        self.hex = hex_value


async def test_conversation_messages_are_ordered(test_sessionmaker, clean_db) -> None:
    async with test_sessionmaker() as session:
        repo = ConversationRepository(session)
        conversation = await repo.create("u1")
        await session.commit()
        await repo.append_message(conversation.id, "user", "hello")
        await session.commit()
        await repo.append_message(conversation.id, "assistant", "hi")
        await session.commit()

        messages = await repo.list_messages(conversation.id)
        assert [m.role for m in messages] == ["user", "assistant"]
        assert [m.content for m in messages] == ["hello", "hi"]


async def test_faq_like_is_autoescaped(test_sessionmaker, clean_db) -> None:
    async with test_sessionmaker() as session:
        session.add_all(
            [
                FAQ(question="100% 退货", answer="a", category="售后"),
                FAQ(question="普通退货", answer="b", category="售后"),
            ]
        )
        await session.commit()
        rows = await FAQRepository(session).search("100%", limit=5)
        assert [row.question for row in rows] == ["100% 退货"]


async def test_ticket_creation_sets_handoff_status(
    test_sessionmaker, clean_db
) -> None:
    async with test_sessionmaker() as session:
        conversation = await ConversationRepository(session).create("u1")
        await session.commit()
        ticket = await TicketRepository(session).create(
            conversation.id, "需要人工", "投诉"
        )

    async with test_sessionmaker() as session:
        stored = await session.get(Ticket, ticket.ticket_no)
        refreshed = await session.get(Conversation, conversation.id)
        assert stored is not None
        assert stored.ticket_type == "投诉"
        assert refreshed is not None
        assert refreshed.status == "已转人工"


async def test_ticket_creation_retries_on_ticket_no_collision(
    test_sessionmaker, clean_db, monkeypatch
) -> None:
    fixed_dt = _real_datetime(2026, 1, 1, 0, 0, 0)
    collision_ticket_no = f"T{fixed_dt:%Y%m%d%H%M%S}ABCD"

    async with test_sessionmaker() as session:
        conversation = await ConversationRepository(session).create("u1")
        await session.commit()
        conversation_id = conversation.id

    async with test_sessionmaker() as session:
        session.add(
            Ticket(
                ticket_no=collision_ticket_no,
                conversation_id=conversation_id,
                description="pre-existing",
                ticket_type="咨询",
                status="待处理",
            )
        )
        await session.commit()

    hex_values = iter(["abcd" + "0" * 28, "ef12" + "0" * 28])
    monkeypatch.setattr(tickets_mod, "datetime", _FixedDatetime)
    monkeypatch.setattr(tickets_mod, "uuid4", lambda: _FakeUuid(next(hex_values)))

    async with test_sessionmaker() as session:
        ticket = await TicketRepository(session).create(
            conversation_id, "需要人工", "投诉"
        )

    assert ticket.ticket_no.startswith("T")
    assert ticket.ticket_no != collision_ticket_no


async def test_assistant_message_tool_calls_json_roundtrip(
    test_sessionmaker, clean_db
) -> None:
    tool_calls = [
        {"name": "query_logistics", "args": {"order_id": "1001"}, "id": "call_1"}
    ]
    async with test_sessionmaker() as session:
        conversation = await ConversationRepository(session).create("u1")
        await session.commit()
        message = await ConversationRepository(session).append_message(
            conversation.id,
            "assistant",
            None,
            tool_calls=tool_calls,
        )
        await session.commit()
        message_id = message.id

    async with test_sessionmaker() as session:
        stored = await session.get(Message, message_id)
        assert stored is not None
        assert isinstance(stored.tool_calls, list)
        assert stored.tool_calls == tool_calls
