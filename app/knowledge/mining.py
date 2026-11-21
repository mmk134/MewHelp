"""Historical-conversation knowledge mining.

The pipeline (design spec §10):

1. Read complete turns from MySQL ``conversations``/``messages``: a ``user``
   message answered by an ``assistant`` message that has non-empty content and no
   ``tool_calls``.  A tool-calling assistant step (and the ``tool`` result after
   it) is not an answer, so the transcript builder skips it and keeps waiting for
   the final plain answer.  A question without such an answer is skipped.
2. Group complete conversations into batches of ``batch_size`` and render each
   batch as one ``用户:``/``客服:`` transcript.  One LLM call per batch extracts
   Q&A pairs; an unparseable response is retried once and then the whole batch is
   skipped with a warning (no partial writes).
3. Stage every pair in ``qa_extraction_staging`` with
   ``batch_no = f"{YYYYMMDD}-{batch_index:03d}"`` and a batch-level
   ``source_ref``.  All batches and all conversations of the batch share one
   ``batch_no``; a same-day rerun reuses the number so ``add_batch`` can skip
   questions that were already staged.
4. Run one global dedupe pass over every staged ``extracted`` row: an exact
   :func:`normalize_question` duplicate, or a question whose cosine similarity to
   an already-kept/reference question is ``>= dedupe_threshold``, becomes
   ``discarded``.  The survivors become ``KnowledgeRecord`` rows and go through
   :func:`ingest_records` with ``prune=False`` (mining is incremental: the
   default full-source prune would delete pairs mined by earlier runs).  Like
   documents and ``faq`` rows, each survivor gets ``is_key_clause`` from the
   shared keyword rule over its answer text
   (:func:`app.knowledge.loader.is_key_clause`).
5. Mark survivors ``kept``.

Reference questions for both dedupe layers are: pairs kept earlier in this
dedupe pass, every existing ``knowledge_chunks.questions``, and every
``qa_extraction_staging`` question outside the current worklist (i.e. rows from
earlier runs, whatever their status).  Candidates and references are embedded in
one :meth:`EmbeddingClient.embed` call; the provider returns L2-normalized
vectors, so their inner product is the cosine similarity.

Logging never contains conversation text: only counts, ids and batch numbers.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, TypeAdapter
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Conversation, KnowledgeChunk, Message, QAExtractionStaging
from app.knowledge.embedder import EmbeddingClient
from app.knowledge.ingest import ingest_records
from app.knowledge.loader import is_key_clause
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.models import KnowledgeRecord
from app.knowledge.prompts import render_mining_prompt
from app.knowledge.repository import QAStagingRepository, normalize_question

logger = logging.getLogger(__name__)

#: ``category`` / ``section_path`` / ``source_root`` of every mined row.  The
#: batch number stays in staging so the natural key cannot be bypassed.
_MINED_ROOT = "历史对话挖掘"

_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\s*```", re.DOTALL | re.IGNORECASE)


@dataclass
class MinedPair:
    """One Q&A pair extracted from a batch transcript."""

    question: str
    answer: str


class _MinedPairPayload(BaseModel):
    """Validation shape of one element of the LLM's JSON array."""

    question: str
    answer: str


_PAIR_LIST = TypeAdapter(list[_MinedPairPayload])


@dataclass
class MiningReport:
    """Outcome of one :func:`mine` call.

    ``extracted`` is how many pairs the LLM produced this run;
    ``kept``/``discarded`` are the dedupe outcomes of the staging worklist, which
    normally matches ``extracted`` but also covers rows a crashed earlier run
    left at ``extracted``.
    """

    batches: int
    extracted: int
    kept: int
    discarded: int


def parse_pairs(raw: str) -> list[MinedPair]:
    """Parse the LLM response into pairs.

    A surrounding ```` ```json ```` fence is stripped first, then the payload must
    be a JSON array whose elements are objects with a string ``question`` and
    ``answer`` (validated with pydantic).  Pairs whose question or answer is blank
    are dropped: an empty pair is not knowledge.  Raises :class:`ValueError` for
    an invalid response so :func:`extract_pairs` can retry it.
    """
    payload = json.loads(_strip_code_fence(raw))
    pairs: list[MinedPair] = []
    for item in _PAIR_LIST.validate_python(payload):
        question = item.question.strip()
        answer = item.answer.strip()
        if question and answer:
            pairs.append(MinedPair(question=question, answer=answer))
    return pairs


async def extract_pairs(transcript: str, *, llm: Any) -> list[MinedPair]:
    """Ask ``llm`` for the Q&A pairs of one transcript, retrying once.

    The first invalid response (bad JSON, wrong schema or non-text content) is
    retried with the exact same prompt; a second failure logs a warning and
    returns an empty list.  Only the error type is logged, never the transcript.
    """
    prompt = render_mining_prompt(transcript)
    last_error = "unknown"
    for _attempt in range(2):
        response = await llm.ainvoke([HumanMessage(content=prompt)])
        try:
            return parse_pairs(_response_text(response))
        except ValueError as exc:
            last_error = type(exc).__name__
    logger.warning(
        "mining extraction skipped batch after retry: error=%s", last_error
    )
    return []


async def mine(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    llm: Any,
    embedder: EmbeddingClient,
    store: KnowledgeVectorStore,
    batch_size: int = 5,
    dedupe_threshold: float = 0.92,
    max_conversations: int | None = None,
) -> MiningReport:
    """Mine every stored conversation into deduplicated knowledge rows.

    Conversations are read oldest id first; with ``max_conversations`` only that
    many are considered.  Conversations without a single complete turn are
    dropped before batching, so they neither consume an LLM call nor a batch
    number.  The store must already have its collection created; its lifecycle
    stays with the caller.

    The caller owns the LLM and must pass a deterministic extraction model --
    ``build_chat_model(settings, temperature=0)`` in production.
    """
    transcripts = await _load_transcripts(
        session_factory, max_conversations=max_conversations
    )
    batches = _chunk(transcripts, batch_size)
    today = datetime.now().strftime("%Y%m%d")

    extracted = 0
    for batch_index, batch in enumerate(batches, start=1):
        pairs = await extract_pairs(_render_transcript(batch), llm=llm)
        extracted += len(pairs)
        items = [
            (_source_ref(batch), pair.question, pair.answer) for pair in pairs
        ]
        async with session_factory() as session:
            await QAStagingRepository(session).add_batch(
                f"{today}-{batch_index:03d}", items
            )

    # Load the dedupe worklist and reference set while the session is open, then
    # embed outside it: no database connection is held during the HTTP call.
    async with session_factory() as session:
        worklist = await QAStagingRepository(session).extracted()
        candidates = [(row.id, row.question, row.answer) for row in worklist]
        worklist_ids = {row_id for row_id, _, _ in candidates}
        reference_questions = (
            await _reference_questions(session, worklist_ids) if candidates else []
        )

    kept: list[tuple[int, MinedPair]] = []
    discarded_ids: list[int] = []
    if candidates:
        vectors = await embedder.embed(
            [question for _, question, _ in candidates] + reference_questions
        )
        candidate_count = len(candidates)
        kept, discarded_ids = _split_by_dedupe(
            candidates,
            reference_questions=reference_questions,
            candidate_vectors=vectors[:candidate_count],
            reference_vectors=vectors[candidate_count:],
            threshold=dedupe_threshold,
        )

    records = [
        KnowledgeRecord(
            category=_MINED_ROOT,
            questions=pair.question,
            answer=pair.answer,
            section_path=_MINED_ROOT,
            content_type="mined",
            is_key_clause=is_key_clause(pair.answer),
            source_root=_MINED_ROOT,
        )
        for _, pair in kept
    ]
    # ``prune=False`` is the incremental contract: all mined rows share one
    # source, so a full-source prune would delete pairs from earlier runs.
    # Staging is only marked after the ingest succeeded, so an ingest failure
    # leaves every candidate at ``extracted`` and a rerun can redo the pass.
    await ingest_records(
        records,
        session_factory=session_factory,
        embedder=embedder,
        store=store,
        prune=False,
    )
    async with session_factory() as session:
        staging = QAStagingRepository(session)
        await staging.mark([row_id for row_id, _ in kept], "kept")
        await staging.mark(discarded_ids, "discarded")

    return MiningReport(
        batches=len(batches),
        extracted=extracted,
        kept=len(kept),
        discarded=len(discarded_ids),
    )


async def _load_transcripts(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    max_conversations: int | None,
) -> list[tuple[int, str]]:
    """Return ``(conversation_id, transcript)`` for conversations with a turn."""
    async with session_factory() as session:
        statement = select(Conversation).order_by(Conversation.id)
        if max_conversations is not None:
            statement = statement.limit(max_conversations)
        conversations = list(await session.scalars(statement))
        if not conversations:
            return []
        conversation_ids = [conversation.id for conversation in conversations]
        messages_by_conversation: dict[int, list[Message]] = {
            conversation_id: [] for conversation_id in conversation_ids
        }
        messages = await session.scalars(
            select(Message)
            .where(Message.conversation_id.in_(conversation_ids))
            .order_by(Message.conversation_id, Message.id)
        )
        for message in messages:
            messages_by_conversation[message.conversation_id].append(message)
        transcripts: list[tuple[int, str]] = []
        for conversation_id in conversation_ids:
            transcript = _conversation_transcript(
                messages_by_conversation[conversation_id]
            )
            if transcript:
                transcripts.append((conversation_id, transcript))
        return transcripts


def _conversation_transcript(messages: Sequence[Message]) -> str:
    """Render only complete turns of one conversation as ``用户:``/``客服:`` lines.

    A turn is complete when a user message is answered by an assistant message
    that has non-empty content and no ``tool_calls``.  An assistant step that only
    calls tools, and the ``tool`` result message after it, are not answers, so
    they are skipped: the plain assistant message that follows is the answer.
    A user message that never receives such an answer is dropped.
    """
    lines: list[str] = []
    pending_question: str | None = None
    for message in messages:
        if message.role == "user":
            question = (message.content or "").strip()
            if question:
                pending_question = question
            continue
        if message.role != "assistant" or message.tool_calls:
            continue
        answer = (message.content or "").strip()
        if pending_question is None or not answer:
            continue
        lines.append(f"用户: {pending_question}")
        lines.append(f"客服: {answer}")
        pending_question = None
    return "\n".join(lines)


def _chunk(
    transcripts: Sequence[tuple[int, str]], size: int
) -> list[list[tuple[int, str]]]:
    """Split transcripts into batches of at most ``size`` conversations."""
    return [
        list(transcripts[start : start + size])
        for start in range(0, len(transcripts), size)
    ]


def _render_transcript(batch: Sequence[tuple[int, str]]) -> str:
    """Join one batch's conversations into a single prompt transcript."""
    return "\n\n".join(
        f"会话 {conversation_id}:\n{transcript}"
        for conversation_id, transcript in batch
    )


def _source_ref(batch: Sequence[tuple[int, str]]) -> str:
    """Batch-level provenance for staged rows.

    One LLM call covers ``batch_size`` conversations and its output carries no
    conversation id, so the honest reference is the conversation set.  A batch
    of one conversation yields the spec's ``conversation:<id>`` form.
    """
    return "conversation:" + ",".join(
        str(conversation_id) for conversation_id, _ in batch
    )


async def _reference_questions(
    session: AsyncSession, worklist_ids: set[int]
) -> list[str]:
    """Question texts that candidates must not duplicate.

    Every ``knowledge_chunks`` question plus every staging question outside the
    current worklist (rows left by earlier runs in any status).
    """
    knowledge_questions = list(
        await session.scalars(select(KnowledgeChunk.questions))
    )
    staging_rows = await session.execute(
        select(QAExtractionStaging.id, QAExtractionStaging.question)
    )
    earlier_questions = [
        question for row_id, question in staging_rows if row_id not in worklist_ids
    ]
    return knowledge_questions + earlier_questions


def _split_by_dedupe(
    candidates: Sequence[tuple[int, str, str]],
    *,
    reference_questions: Sequence[str],
    candidate_vectors: Sequence[Sequence[float]],
    reference_vectors: Sequence[Sequence[float]],
    threshold: float,
) -> tuple[list[tuple[int, MinedPair]], list[int]]:
    """Split candidates into kept pairs (in order) and discarded staging ids."""
    kept_keys = {normalize_question(question) for question in reference_questions}
    kept_vectors = [list(vector) for vector in reference_vectors]
    kept: list[tuple[int, MinedPair]] = []
    discarded_ids: list[int] = []
    for (row_id, question, answer), vector in zip(
        candidates, candidate_vectors, strict=True
    ):
        key = normalize_question(question)
        if key in kept_keys or any(
            _cosine(vector, kept_vector) >= threshold
            for kept_vector in kept_vectors
        ):
            discarded_ids.append(row_id)
            continue
        kept_keys.add(key)
        kept_vectors.append(list(vector))
        kept.append((row_id, MinedPair(question=question, answer=answer)))
    return kept, discarded_ids


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Inner product of two L2-normalized embedding vectors."""
    return sum(a * b for a, b in zip(left, right, strict=True))


def _strip_code_fence(raw: str) -> str:
    """Return the content of a ```json fenced block, else the stripped text."""
    match = _FENCE_RE.search(raw)
    return match.group(1).strip() if match is not None else raw.strip()


def _response_text(response: Any) -> str:
    """Return the message text, rejecting non-text content instead of guessing."""
    content = getattr(response, "content", None)
    if not isinstance(content, str):
        raise ValueError(
            f"chat model content is {type(content).__name__}, expected text"
        )
    return content
