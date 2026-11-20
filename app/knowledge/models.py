from dataclasses import dataclass


@dataclass(frozen=True)
class VectorHit:
    chunk_id: int
    distance: float
