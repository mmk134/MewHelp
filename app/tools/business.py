from langchain.tools import tool

from app.db.repositories.faq import FAQRepository
from app.db.repositories.tickets import TicketRepository
from app.tools.schemas import CreateTicketInput, QueryFAQInput


def build_faq_tool(session_factory):
    @tool(args_schema=QueryFAQInput)
    async def query_faq(query: str, limit: int = 3) -> dict:
        """用关键词查询常见问题，返回命中的问题、答案和分类。使用用户原话中的关键词，不要替换同义词；查不到时 found 为 false。"""
        keyword = query.strip()
        if not keyword:
            return {"found": False, "matches": []}
        async with session_factory() as session:
            rows = await FAQRepository(session).search(keyword, limit)
            return {
                "found": bool(rows),
                "matches": [
                    {
                        "question": row.question,
                        "answer": row.answer,
                        "category": row.category,
                    }
                    for row in rows
                ],
            }

    return query_faq


def build_ticket_tool(session_factory, conversation_id: int):
    @tool(args_schema=CreateTicketInput)
    async def create_ticket(description: str, ticket_type: str) -> dict:
        """创建人工工单并转人工。只有用户明确要求人工/投诉升级时使用。"""
        async with session_factory() as session:
            ticket = await TicketRepository(session).create(
                conversation_id,
                description,
                ticket_type,
            )
            return {
                "ticket_no": ticket.ticket_no,
                "ticket_type": ticket.ticket_type,
                "status": ticket.status,
            }

    return create_ticket


def build_business_tools(session_factory, conversation_id: int) -> list:
    return [
        build_faq_tool(session_factory),
        build_ticket_tool(session_factory, conversation_id),
    ]
