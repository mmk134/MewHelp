from langchain.tools import tool

from app.config import Settings, get_settings
from app.db.repositories.tickets import TicketRepository
from app.knowledge.service import KnowledgeService, get_knowledge_service
from app.tools.schemas import CreateTicketInput, QueryFAQInput


def build_faq_tool(
    session_factory,
    settings: Settings | None = None,
    knowledge_service: KnowledgeService | None = None,
):
    """Build the ``query_faq`` tool over semantic retrieval.

    The knowledge service is resolved lazily **inside** the tool call, not while
    the registry is built: the registry is rebuilt every chat turn, while the
    service is a process-level singleton whose construction opens Milvus.
    ``session_factory`` is kept in the signature (and in ``build_business_tools``)
    for compatibility; the retrieval path reads MySQL through the service.
    """

    @tool(args_schema=QueryFAQInput)
    async def query_faq(query: str, limit: int = 3) -> dict:
        """用语义检索查询常见问题，返回命中的问题、答案和分类。直接用用户原话描述的问题查询即可，查不到时 found 为 false。"""
        if not query.strip():
            return {"found": False, "matches": []}
        service = knowledge_service or get_knowledge_service(
            settings or get_settings()
        )
        hits = await service.retriever.search(query, limit)
        return {
            "found": bool(hits),
            "matches": [
                {
                    "question": hit.question,
                    "answer": hit.answer,
                    "category": hit.category,
                }
                for hit in hits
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
