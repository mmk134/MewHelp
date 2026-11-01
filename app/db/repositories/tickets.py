from datetime import datetime
from uuid import uuid4

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Conversation, Ticket


class TicketRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        conversation_id: int,
        description: str,
        ticket_type: str,
    ) -> Ticket:
        for _ in range(3):
            conversation = await self.session.get(Conversation, conversation_id)
            if conversation is None:
                raise ValueError("conversation not found")

            ticket_no = f"T{datetime.now():%Y%m%d%H%M%S}{uuid4().hex[:4].upper()}"
            ticket = Ticket(
                ticket_no=ticket_no,
                conversation_id=conversation_id,
                description=description,
                ticket_type=ticket_type,
                status="待处理",
            )
            self.session.add(ticket)
            conversation.status = "已转人工"
            try:
                await self.session.commit()
                return ticket
            except IntegrityError:
                await self.session.rollback()
                continue
        raise RuntimeError("failed to allocate unique ticket_no")
