from app.db.models import KnowledgeChunk, QAExtractionStaging


async def test_knowledge_chunk_roundtrip(test_sessionmaker, clean_db) -> None:
    async with test_sessionmaker() as session:
        first = KnowledgeChunk(
            category="退货退款政策",
            questions="适用范围",
            answer="7 天内",
            section_path="退货退款政策 > 无理由退货 > 适用范围",
            content_type="policy",
            is_key_clause=True,
        )
        second = KnowledgeChunk(
            category="退货退款政策",
            questions="退款时效",
            answer="原路退回",
            section_path="退货退款政策 > 无理由退货 > 退款时效",
            content_type="policy",
            is_key_clause=False,
        )
        session.add_all([first, second])
        await session.flush()
        first.next_chunk_id = second.id
        second.prev_chunk_id = first.id
        await session.commit()
        await session.refresh(first)

        assert first.vectorize_status == "pending"
        assert first.vector_id is None
        assert first.is_key_clause is True
        assert first.next_chunk_id == second.id
        assert second.prev_chunk_id == first.id


async def test_staging_enum_default(test_sessionmaker, clean_db) -> None:
    async with test_sessionmaker() as session:
        row = QAExtractionStaging(
            batch_no="20261120-001",
            source_ref="conversation:1",
            question="邮费多少",
            answer="满 99 包邮",
        )
        session.add(row)
        await session.commit()
        await session.refresh(row)

        assert row.status == "extracted"
