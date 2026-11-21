"""Assemble :class:`KnowledgeRecord` rows from Markdown docs and ``faq`` rows.

The loader is the bridge between the pure Markdown splitter
(:func:`app.knowledge.chunker.split_markdown`) and the storage layer: it reads
files, applies the chunker, and derives every retrieval-facing field from spec
7.2.  It performs no database writes and no embedding -- that is ingest's job.

Field rules:

* ``section_path`` = the chunk's heading path joined by ``" > "``.  Every
  re-emission of the same path inside one document -- a leaf section split into
  several chunks, a repeated heading path, or a preamble colliding with the h1
  body -- gets the next ordinal `` #i`` (``i >= 2``) so the natural key
  ``(content_type, section_path, questions)`` stays unique per document.
* ``questions`` is always the clean leaf heading (never the ordinal), because it
  is embedded and returned to the model.
* ``category`` is the parent path joined by ``" > "``; a single-level document
  falls back to its own h1 title.
* ``content_type`` comes from the file name, ``manual`` for unknown names.
* ``is_key_clause`` is a pure keyword rule over the answer.
* ``source_root`` is the document h1 title (``FAQ 表`` for FAQ rows) and anchors
  the later "prune by source" step.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from app.config import Settings
from app.db.models import FAQ
from app.knowledge.chunker import split_markdown
from app.knowledge.models import KnowledgeRecord

_FAQ_TABLE_ROOT = "FAQ 表"

_CONTENT_TYPE_BY_FILENAME: dict[str, str] = {
    "returns-policy.md": "policy",
    "billing-shipping.md": "policy",
    "member-benefits.md": "policy",
    "product-faq.md": "faq",
    "product-specs.md": "spec",
    "after-sales-manual.md": "manual",
}
_DEFAULT_CONTENT_TYPE = "manual"

_KEY_CLAUSE_KEYWORDS = (
    "运费",
    "邮费",
    "保修",
    "退货",
    "退款",
    "时效",
    "时限",
    "不支持",
    "除外",
    "价保",
    "赔付",
    "责任",
)

# seed FAQ rows that contradict the Markdown corpus: question -> skip reason.
# Data, not logic -- the README and eval script import this same constant.
FAQ_SKIP_RULES: dict[str, str] = {
    "商品保修多久？": "文档明确电子类商品保修 12 个月、人为损坏不在保修范围",
    "发票怎么开？": "文档为收货后 30 天内可申请开票",
    "客服服务时间是什么？": "文档为每日 9:00 至 22:00",
    "运费怎么算？": "文档为满 99 元包邮、未满收取 10 元运费",
}

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")


class EmptyKnowledgeBaseError(RuntimeError):
    """Raised when a knowledge source yields no records at all."""


def build_embedding_text(record: KnowledgeRecord) -> str:
    """Return the fixed text layout that gets embedded."""
    return f"{record.category}\n{record.questions}\n{record.answer}"


def load_document(path: Path, *, settings: Settings) -> list[KnowledgeRecord]:
    """Read one Markdown file and assemble its records (read-only)."""
    text = path.read_text(encoding="utf-8")
    chunks = split_markdown(
        text,
        max_chars=settings.kb_chunk_max_chars,
        overlap_chars=settings.kb_chunk_overlap_chars,
        table_rows_per_chunk=settings.kb_table_rows_per_chunk,
    )
    root = _document_root(text, path)
    content_type = _CONTENT_TYPE_BY_FILENAME.get(path.name, _DEFAULT_CONTENT_TYPE)

    seen_paths: dict[str, int] = {}
    records: list[KnowledgeRecord] = []
    for chunk in chunks:
        section_path, questions, category = _section_fields(chunk.heading_path, root)
        # A natural key must be unique per document; the ordinal counts every
        # earlier emission of the same base path, not just one leaf run.
        ordinal = seen_paths.get(section_path, 0) + 1
        seen_paths[section_path] = ordinal
        if ordinal >= 2:
            section_path = f"{section_path} #{ordinal}"
        records.append(
            KnowledgeRecord(
                category=category,
                questions=questions,
                answer=chunk.text,
                section_path=section_path,
                content_type=content_type,
                is_key_clause=is_key_clause(chunk.text),
                source_root=root,
            )
        )
    return records


def load_documents(
    docs_dir: Path, *, settings: Settings
) -> tuple[list[KnowledgeRecord], list[str]]:
    """Load every ``*.md`` file in ``docs_dir``.

    Returns ``(records, skipped)``.  ``skipped`` holds one readable message per
    Markdown file that produces no chunk, in the form
    ``SKIP <filename> → 无可入库正文`` (symmetric with
    :func:`load_faq_records`).  Raises :class:`EmptyKnowledgeBaseError` when the
    directory is missing, when it has no Markdown file, or when no record could
    be assembled at all.
    """
    if not docs_dir.is_dir():
        raise EmptyKnowledgeBaseError(f"知识库目录不存在: {docs_dir}")

    records: list[KnowledgeRecord] = []
    skipped: list[str] = []
    for path in sorted(docs_dir.glob("*.md")):
        file_records = load_document(path, settings=settings)
        if not file_records:
            skipped.append(f"SKIP {path.name} → 无可入库正文")
            continue
        records.extend(file_records)

    if not records:
        raise EmptyKnowledgeBaseError(f"知识库目录没有可入库的记录: {docs_dir}")
    return records, skipped


def load_faq_records(rows: Iterable[FAQ]) -> tuple[list[KnowledgeRecord], list[str]]:
    """Map ``faq`` rows to records, dropping the ones that conflict with docs.

    Returns the records plus human-readable skip messages in the form
    ``SKIP faq#<id> <question> → <reason>``.
    """
    records: list[KnowledgeRecord] = []
    skipped: list[str] = []
    for row in rows:
        reason = FAQ_SKIP_RULES.get(row.question)
        if reason is not None:
            skipped.append(f"SKIP faq#{row.id} {row.question} → {reason}")
            continue
        records.append(
            KnowledgeRecord(
                category=row.category,
                questions=row.question,
                answer=row.answer,
                section_path=f"{_FAQ_TABLE_ROOT} > {row.category}",
                content_type="faq",
                is_key_clause=is_key_clause(row.answer),
                source_root=_FAQ_TABLE_ROOT,
            )
        )
    return records, skipped


def _section_fields(
    heading_path: tuple[str, ...],
    root: str,
) -> tuple[str, str, str]:
    """Return ``(section_path, questions, category)`` for one chunk.

    An empty ``heading_path`` means the chunk sits before the first heading
    (Ruling 6): it is attached to the document root, and its category is empty.
    """
    if not heading_path:
        return root, root, ""
    questions = heading_path[-1]
    category = " > ".join(heading_path[:-1]) or questions
    return " > ".join(heading_path), questions, category


def _document_root(text: str, path: Path) -> str:
    """Return the document root: first h1, else first heading, else file stem.

    Fenced code is skipped so a shell comment like ``# install deps`` can never
    become ``source_root``.
    """
    first_heading: str | None = None
    fence: str | None = None
    for line in text.splitlines():
        stripped = line.lstrip()
        if fence is not None:
            if stripped.startswith(fence):
                fence = None
            continue
        fence_match = _FENCE_RE.match(stripped)
        if fence_match is not None:
            fence = fence_match.group(1)
            continue
        match = _HEADING_RE.match(stripped)
        if match is None:
            continue
        title = match.group(2).strip()
        if len(match.group(1)) == 1:
            return title
        if first_heading is None:
            first_heading = title
    return first_heading if first_heading is not None else path.stem


def is_key_clause(answer: str) -> bool:
    """Return True when ``answer`` mentions any key-clause keyword.

    The rule is shared by every producer: Markdown documents, ``faq`` rows and
    mined Q&A pairs (``app.knowledge.mining``) all flag ``is_key_clause`` from
    their answer text.
    """
    return any(keyword in answer for keyword in _KEY_CLAUSE_KEYWORDS)
