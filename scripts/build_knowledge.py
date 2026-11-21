"""Build the knowledge base from Markdown docs plus the MySQL ``faq`` table.

Flow (spec 8.2 / 12.4):

1. Unless ``--only-pending`` is given, every ``*.md`` file under ``--docs`` plus
   every ``faq`` row is loaded into
   :class:`~app.knowledge.models.KnowledgeRecord` objects *before* anything is
   destroyed, so a missing/broken ``--docs`` fails without dropping the
   collection or resetting the rows.
2. ``--recreate-collection`` then drops and recreates the Milvus collection and
   resets every MySQL row to ``pending`` (the vectors are gone, so every row must
   be embedded again).
3. ``--only-pending`` skips parsing entirely and only drains the pending work
   queue -- the resume path after an interrupted build.
4. Otherwise the loaded records are handed to
   :func:`~app.knowledge.ingest.ingest_records`, which upserts the rows, prunes
   the rows this rebuild no longer produces (unless ``--no-prune``) and embeds
   the pending queue.

The process owns one Milvus Lite store: it is opened once, ensured/recreated
once, and closed in ``finally`` so the client is not left open when the process
exits (the Milvus Lite data-directory lock itself is held until process exit in
this build, so ``close()`` does not release it).
A failure exits non-zero and leaves unfinished rows at ``pending`` so a rerun
(or ``--only-pending``) completes them.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings, get_settings
from app.db.engine import dispose_engine, get_sessionmaker
from app.db.models import FAQ
from app.knowledge.embedder import EmbeddingClient, build_embedding_client
from app.knowledge.ingest import (
    IngestReport,
    InjectedCrash,
    embed_pending,
    ingest_records,
)
from app.knowledge.loader import load_documents, load_faq_records
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.models import KnowledgeRecord
from app.knowledge.repository import KnowledgeChunkRepository


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="建库：把 Markdown 文档与 faq 表写入 knowledge_chunks 并向量化",
    )
    parser.add_argument(
        "--docs",
        type=Path,
        default=None,
        help="Markdown 目录，缺省取 settings.kb_docs_dir",
    )
    parser.add_argument(
        "--only-pending",
        action="store_true",
        help="只补漏向量化的块（不重新解析文档、不写行、不清理）",
    )
    parser.add_argument(
        "--recreate-collection",
        action="store_true",
        help="先删除并重建 Milvus 集合，再把所有行重置为 pending",
    )
    parser.add_argument(
        "--no-prune",
        action="store_true",
        help="不删除本次未产出的旧块（增量写入，供一个来源的增量生产者使用）",
    )
    parser.add_argument(
        "--simulate-crash-after",
        type=int,
        default=None,
        metavar="N",
        help="演示断点续跑：嵌入 N 批后故意中断（InjectedCrash）",
    )
    return parser.parse_args(argv)


async def pending_left(session_factory: async_sessionmaker[AsyncSession]) -> int:
    async with session_factory() as session:
        return (await KnowledgeChunkRepository(session).counts())["pending"]


async def _load_faq_rows(
    session_factory: async_sessionmaker[AsyncSession],
) -> list[FAQ]:
    async with session_factory() as session:
        return list(await session.scalars(select(FAQ).order_by(FAQ.id)))


def _print_report(report: IngestReport) -> None:
    print(
        f"created={report.created} updated={report.updated} "
        f"embedded={report.embedded} pruned={report.pruned} "
        f"pending_left={report.pending_left}"
    )


async def build(
    args: argparse.Namespace,
    *,
    settings: Settings,
    store: KnowledgeVectorStore,
    embedder: EmbeddingClient,
) -> int:
    session_factory = get_sessionmaker(settings)

    # Load and validate every input before destroying anything: a bad ``--docs``
    # must fail before ``--recreate-collection`` drops the collection and resets
    # every row, otherwise the knowledge base is left empty and unvectorized.
    records: list[KnowledgeRecord] = []
    faq_records: list[KnowledgeRecord] = []
    if not args.only_pending:
        docs_dir: Path = (
            args.docs if args.docs is not None else Path(settings.kb_docs_dir)
        )
        records, skipped_files = load_documents(docs_dir, settings=settings)
        for line in skipped_files:
            print(line)

        faq_rows = await _load_faq_rows(session_factory)
        faq_records, skipped_faq = load_faq_records(faq_rows)
        for line in skipped_faq:
            print(line)

        print(
            f"docs_dir={docs_dir} doc_records={len(records)} "
            f"faq_rows={len(faq_rows)} faq_records={len(faq_records)} "
            f"prune={not args.no_prune}"
        )

    if args.recreate_collection:
        await asyncio.to_thread(store.recreate)
        async with session_factory() as session:
            reset = await KnowledgeChunkRepository(session).reset_all_pending()
        print(f"recreated collection and reset {reset} row(s) to pending")
    else:
        await asyncio.to_thread(store.ensure_collection)

    if args.only_pending:
        embedded = await embed_pending(
            session_factory=session_factory,
            embedder=embedder,
            store=store,
            crash_after=args.simulate_crash_after,
        )
        _print_report(
            IngestReport(
                created=0,
                updated=0,
                embedded=embedded,
                pruned=0,
                pending_left=await pending_left(session_factory),
            )
        )
        return 0

    report = await ingest_records(
        [*records, *faq_records],
        session_factory=session_factory,
        embedder=embedder,
        store=store,
        prune=not args.no_prune,
        crash_after=args.simulate_crash_after,
    )
    _print_report(report)
    return 0


async def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    session_factory = get_sessionmaker(settings)
    store: KnowledgeVectorStore | None = None
    embedder: EmbeddingClient | None = None
    try:
        store = KnowledgeVectorStore(
            uri=settings.knowledge_milvus_uri,
            dimension=settings.embedding_dimension,
        )
        embedder = build_embedding_client(settings)
        return await build(args, settings=settings, store=store, embedder=embedder)
    except InjectedCrash as exc:
        print(f"[INJECTED_CRASH] {exc}", file=sys.stderr)
        print(
            f"pending_left={await pending_left(session_factory)} (rerun with --only-pending)",
            file=sys.stderr,
        )
        return 1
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
