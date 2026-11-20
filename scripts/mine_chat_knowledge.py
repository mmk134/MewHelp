"""Mine historical customer-service conversations into knowledge rows.

One run (design spec §10): read complete turns from MySQL ``conversations`` /
``messages``, group them into batches, ask the LLM for Q&A pairs, stage them,
dedupe them against the knowledge base, then ingest the survivors with
``prune=False`` (mining is incremental -- a full-source prune would delete pairs
from earlier runs).

The LLM is always built with ``temperature=0``: extraction must be deterministic
so a rerun of the same transcript produces the same pairs and the eval set stays
meaningful.

The process owns one Milvus Lite store and one HTTP embedder client and closes
both in ``finally``; the SQLAlchemy engine is disposed there too so the aiomysql
pool is closed before the interpreter shuts down (avoids a shutdown warning).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.db.engine import dispose_engine, get_sessionmaker
from app.knowledge.embedder import EmbeddingClient, build_embedding_client
from app.knowledge.mining import mine
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.llm import build_chat_model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="挖掘历史客服对话为知识库问答对（分批 → 暂存 → 去重 → 入库）",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=5,
        help="每次 LLM 调用合并的会话数（默认 5）",
    )
    parser.add_argument(
        "--max-conversations",
        type=int,
        default=None,
        metavar="N",
        help="只处理最早的前 N 个会话（缺省全部）",
    )
    parser.add_argument(
        "--dedupe-threshold",
        type=float,
        default=0.92,
        help="语义去重的余弦阈值（默认 0.92）",
    )
    return parser.parse_args(argv)


async def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    store: KnowledgeVectorStore | None = None
    embedder: EmbeddingClient | None = None
    try:
        store = KnowledgeVectorStore(
            uri=settings.knowledge_milvus_uri,
            dimension=settings.embedding_dimension,
        )
        await asyncio.to_thread(store.ensure_collection)
        embedder = build_embedding_client(settings)
        # temperature 0 is mandatory: extraction must be deterministic.
        llm = build_chat_model(settings, temperature=0)
        report = await mine(
            session_factory=get_sessionmaker(settings),
            llm=llm,
            embedder=embedder,
            store=store,
            batch_size=args.batch_size,
            dedupe_threshold=args.dedupe_threshold,
            max_conversations=args.max_conversations,
        )
        print(
            f"batches={report.batches} extracted={report.extracted} "
            f"kept={report.kept} discarded={report.discarded}"
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI boundary: report, exit non-zero
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1
    finally:
        if embedder is not None:
            await embedder.aclose()
        if store is not None:
            await asyncio.to_thread(store.close)
        await dispose_engine()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
