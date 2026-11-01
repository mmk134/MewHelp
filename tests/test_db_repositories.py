from sqlalchemy import select

from app.db.models import Conversation, FAQ, Ticket
from app.db.repositories.conversations import ConversationRepository
from app.db.repositories.faq import FAQRepository
from app.db.repositories.tickets import TicketRepository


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
