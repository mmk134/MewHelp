from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import FAQ


class FAQRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def search(self, query: str, limit: int = 3) -> list[FAQ]:
        keyword = query.strip()
        if not keyword:
            return []
        statement = (
            select(FAQ)
            .where(
                or_(
                    FAQ.question.contains(keyword, autoescape=True),
                    FAQ.answer.contains(keyword, autoescape=True),
                    FAQ.category.contains(keyword, autoescape=True),
                )
            )
            .limit(limit)
        )
        result = await self.session.scalars(statement)
        return list(result)
