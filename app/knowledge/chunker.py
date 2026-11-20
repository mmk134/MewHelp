"""Structure-aware Markdown splitter for the knowledge base (spec 7.1).

The splitter is pure: it turns one Markdown document into a flat list of
:class:`~app.knowledge.models.SectionChunk` slices without touching the disk.

Pipeline:

1. Scan lines into blocks -- heading, paragraph, list, table, fenced code.
   Fenced code is one indivisible block.
2. Maintain a heading stack so every block carries its heading path; heading
   text goes into the path, never into the body.
3. Attach non-heading blocks to their section.  A heading with no body of its
   own yields no chunk.
4. A section whose body fits ``max_chars`` becomes a single chunk.
5. Longer sections split greedily at block level; a block that is itself too
   long splits greedily at sentence level; a sentence that is still too long is
   hard-split at ``max_chars`` with a warning.
6. Every chunk after the first is prefixed with up to ``overlap_chars`` of the
   previous chunk's tail pushed forward to the next sentence start, so the
   overlap always begins on a whole sentence.  No sentence boundary in the tail
   means no overlap at all.
7. Tables never merge with paragraphs.  Tables with more than
   ``table_rows_per_chunk`` data rows split by rows, repeating the header in
   every chunk, and never carry overlap.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from app.knowledge.models import SectionChunk

logger = logging.getLogger(__name__)

_SENTENCE_TERMINATORS = frozenset("。！？；!?;")

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")
_TABLE_SEPARATOR_RE = re.compile(r"^\|[\s:\-|]+\|$")
_BULLET_RE = re.compile(r"^[-*]\s+")
_NUMBERED_RE = re.compile(r"^\d+\.\s+")


@dataclass(frozen=True)
class _TextBlock:
    kind: str  # "paragraph" | "list" | "code"
    path: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class _TableBlock:
    path: tuple[str, ...]
    header: str  # header line + separator line
    rows: tuple[str, ...]


_Block = _TextBlock | _TableBlock


@dataclass
class _Section:
    path: tuple[str, ...]
    blocks: list[_Block] = field(default_factory=list)


@dataclass(frozen=True)
class _Segment:
    """Smallest unit the greedy accumulator can emit."""

    text: str
    joiner: str  # separator inserted before this segment inside the same chunk


def split_markdown(
    text: str,
    *,
    max_chars: int,
    overlap_chars: int,
    table_rows_per_chunk: int,
) -> list[SectionChunk]:
    """Split ``text`` into heading-path aware chunks."""
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1")
    if table_rows_per_chunk < 1:
        raise ValueError("table_rows_per_chunk must be at least 1")

    chunks: list[SectionChunk] = []
    for section in _sections(_parse_blocks(text)):
        pending: list[_TextBlock] = []
        for block in section.blocks:
            if isinstance(block, _TableBlock):
                if pending:
                    chunks.extend(
                        _split_text(pending, section.path, max_chars, overlap_chars)
                    )
                    pending = []
                chunks.extend(_table_chunks(block, table_rows_per_chunk))
            else:
                pending.append(block)
        if pending:
            chunks.extend(_split_text(pending, section.path, max_chars, overlap_chars))
    return chunks


def _parse_blocks(text: str) -> list[_Block]:
    lines = [line.rstrip() for line in text.splitlines()]
    blocks: list[_Block] = []
    stack: list[tuple[int, str]] = []
    path: tuple[str, ...] = ()
    index = 0
    total = len(lines)
    while index < total:
        stripped = lines[index].lstrip()
        if not stripped:
            index += 1
            continue
        heading = _HEADING_RE.match(stripped)
        if heading is not None:
            level = len(heading.group(1))
            title = heading.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            path = tuple(item[1] for item in stack)
            index += 1
            continue
        fence = _FENCE_RE.match(stripped)
        if fence is not None:
            marker = fence.group(1)
            code_lines = [stripped]
            index += 1
            while index < total and not lines[index].lstrip().startswith(marker):
                code_lines.append(lines[index])
                index += 1
            if index < total:
                code_lines.append(lines[index].lstrip())
                index += 1
            blocks.append(_TextBlock(kind="code", path=path, text="\n".join(code_lines)))
            continue
        if stripped.startswith("|"):
            table_lines: list[str] = []
            while index < total and lines[index].lstrip().startswith("|"):
                table_lines.append(lines[index].lstrip())
                index += 1
            is_table = len(table_lines) >= 2 and _TABLE_SEPARATOR_RE.fullmatch(
                table_lines[1]
            )
            if is_table:
                blocks.append(
                    _TableBlock(
                        path=path,
                        header="\n".join(table_lines[:2]),
                        rows=tuple(table_lines[2:]),
                    )
                )
            else:
                if len(table_lines) >= 2:
                    logger.warning(
                        "markdown table without a separator row;"
                        " falling back to a paragraph"
                    )
                blocks.append(
                    _TextBlock(kind="paragraph", path=path, text="\n".join(table_lines))
                )
            continue
        if _is_list_item(stripped):
            list_lines: list[str] = []
            while index < total:
                current = lines[index]
                current_stripped = current.lstrip()
                if not current_stripped:
                    break
                if _is_list_item(current_stripped) or current[:1] in (" ", "\t"):
                    list_lines.append(current)
                    index += 1
                else:
                    break
            blocks.append(_TextBlock(kind="list", path=path, text="\n".join(list_lines)))
            continue
        paragraph_lines: list[str] = []
        while index < total:
            current = lines[index]
            current_stripped = current.lstrip()
            if not current_stripped:
                break
            if (
                _HEADING_RE.match(current_stripped)
                or current_stripped.startswith("|")
                or _FENCE_RE.match(current_stripped)
                or _is_list_item(current_stripped)
            ):
                break
            paragraph_lines.append(current)
            index += 1
        blocks.append(
            _TextBlock(kind="paragraph", path=path, text="\n".join(paragraph_lines))
        )
    return blocks


def _is_list_item(stripped_line: str) -> bool:
    return bool(_BULLET_RE.match(stripped_line) or _NUMBERED_RE.match(stripped_line))


def _sections(blocks: list[_Block]) -> list[_Section]:
    sections: list[_Section] = []
    for block in blocks:
        if sections and sections[-1].path == block.path:
            sections[-1].blocks.append(block)
        else:
            sections.append(_Section(path=block.path, blocks=[block]))
    return sections


def _split_text(
    blocks: list[_TextBlock],
    path: tuple[str, ...],
    max_chars: int,
    overlap_chars: int,
) -> list[SectionChunk]:
    body = "\n\n".join(block.text for block in blocks)
    if len(body) <= max_chars:
        return [SectionChunk(heading_path=path, text=body.strip())]
    texts = _greedy_chunks(_to_segments(blocks, max_chars), max_chars, overlap_chars)
    return [SectionChunk(heading_path=path, text=text) for text in texts]


def _to_segments(blocks: list[_TextBlock], max_chars: int) -> list[_Segment]:
    segments: list[_Segment] = []
    for block in blocks:
        block_joiner = "\n\n" if segments else ""
        if block.kind == "code" or len(block.text) <= max_chars:
            # Code fences are atomic: never sliced internally, sentence or not.
            segments.append(_Segment(text=block.text, joiner=block_joiner))
            continue
        for sentence_index, sentence in enumerate(_split_sentences(block.text)):
            for piece_index, piece in enumerate(_hard_split(sentence, max_chars)):
                joiner = block_joiner if sentence_index == 0 and piece_index == 0 else ""
                segments.append(_Segment(text=piece, joiner=joiner))
    return segments


def _split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    start = 0
    index = 0
    total = len(text)
    while index < total:
        if text[index] in _SENTENCE_TERMINATORS:
            end = index + 1
            while end < total and text[end] in _SENTENCE_TERMINATORS:
                end += 1
            sentences.append(text[start:end])
            start = end
            index = end
        else:
            index += 1
    if start < total:
        sentences.append(text[start:])
    return sentences


def _hard_split(sentence: str, max_chars: int) -> list[str]:
    if len(sentence) <= max_chars:
        return [sentence]
    logger.warning(
        "hard-splitting a %s-character sentence with no sentence boundary inside it "
        "(max_chars=%s)",
        len(sentence),
        max_chars,
    )
    return [
        sentence[start : start + max_chars] for start in range(0, len(sentence), max_chars)
    ]


def _greedy_chunks(
    segments: list[_Segment],
    max_chars: int,
    overlap_chars: int,
) -> list[str]:
    chunks: list[str] = []
    current = ""
    prefix = ""
    for segment in segments:
        if not current:
            current = _start_chunk(segment, prefix, max_chars)
            continue
        piece = segment.joiner + segment.text
        if len(current) + len(piece) <= max_chars:
            current += piece
            continue
        chunks.append(current.strip())
        prefix = _overlap_prefix(chunks[-1], overlap_chars)
        current = _start_chunk(segment, prefix, max_chars)
    if current:
        chunks.append(current.strip())
    return chunks


def _start_chunk(segment: _Segment, prefix: str, max_chars: int) -> str:
    if not prefix:
        return segment.text
    prefix = _trim_overlap(prefix, max_chars - len(segment.joiner) - len(segment.text))
    if not prefix:
        return segment.text
    return prefix + segment.joiner + segment.text


def _overlap_prefix(previous: str, overlap_chars: int) -> str:
    """Return a whole-sentence suffix of ``previous`` of at most ``overlap_chars``."""
    if overlap_chars <= 0 or not previous:
        return ""
    tail = previous[-overlap_chars:]
    if len(tail) == len(previous):
        return tail
    if previous[-overlap_chars - 1] in _SENTENCE_TERMINATORS:
        return tail
    for index, char in enumerate(tail):
        if char in _SENTENCE_TERMINATORS:
            return tail[index + 1 :]
    return ""


def _trim_overlap(prefix: str, available: int) -> str:
    """Drop whole leading sentences until ``prefix`` fits in ``available`` chars."""
    while prefix and len(prefix) > available:
        for index, char in enumerate(prefix):
            if char in _SENTENCE_TERMINATORS:
                prefix = prefix[index + 1 :]
                break
        else:
            return ""
    return prefix


def _table_chunks(block: _TableBlock, table_rows_per_chunk: int) -> list[SectionChunk]:
    title = block.path[-1] if block.path else ""
    intro = f"表：{title}" if title else "表"
    groups: list[tuple[str, ...]] = [
        block.rows[start : start + table_rows_per_chunk]
        for start in range(0, len(block.rows), table_rows_per_chunk)
    ]
    if not groups:
        groups = [()]
    chunks: list[SectionChunk] = []
    for group in groups:
        chunks.append(
            SectionChunk(
                heading_path=block.path,
                text="\n".join((intro, block.header, *group)),
                is_table=True,
                table_header=block.header,
            )
        )
    return chunks
