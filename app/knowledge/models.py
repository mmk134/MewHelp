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
