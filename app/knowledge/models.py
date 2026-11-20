from dataclasses import dataclass


@dataclass(frozen=True)
class VectorHit:
    chunk_id: int
    distance: float


@dataclass(frozen=True)
class SectionChunk:
    """One retrieval-sized slice of a Markdown section.

    ``heading_path`` is the heading stack the slice belongs to (heading text is
    never part of ``text``).  Tables are emitted as dedicated chunks: every
    table chunk repeats the header, and ``table_header`` holds the header line
    plus its separator line so the loader can rebuild a context line.
    """

    heading_path: tuple[str, ...]
    text: str
    is_table: bool = False
    table_header: str | None = None


@dataclass(frozen=True)
class KnowledgeRecord:
    """One assembled knowledge-base row, independent of any storage.

    ``section_path`` is the stable natural-key anchor (a document's block
    section path, ``FAQ 表 > <category>`` or ``历史对话挖掘``), while
    ``questions``/``answer`` are what get embedded and shown to the model.
    """

    category: str
    questions: str
    answer: str
    section_path: str
    content_type: str
    is_key_clause: bool
    source_root: str
