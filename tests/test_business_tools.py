from app.db.models import Conversation, FAQ
from app.db.repositories.conversations import ConversationRepository
from app.tools.business import build_faq_tool, build_ticket_tool


async def test_faq_tool_hits_and_misses(test_sessionmaker, clean_db) -> None:
    async with test_sessionmaker() as session:
        session.add_all(
            [
                FAQ(question="退货政策是什么？", answer="7 天无理由", category="售后"),
                FAQ(question="运费怎么算？", answer="按地区和重量计算", category="物流"),
            ]
        )
        await session.commit()

    tool = build_faq_tool(test_sessionmaker)
    hit = await tool.ainvoke({"query": "退货政策", "limit": 3})
    miss = await tool.ainvoke({"query": "邮费", "limit": 3})

    assert hit["found"] is True
    assert hit["matches"][0]["question"] == "退货政策是什么？"
    assert miss["found"] is False
    assert miss["matches"] == []


async def test_ticket_tool_writes_ticket_and_handoff(test_sessionmaker, clean_db) -> None:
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
