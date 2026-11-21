"""Milvus Lite backed vector store.

The store is a thin synchronous wrapper around ``pymilvus.MilvusClient``:
callers that need async behavior should wrap calls in ``asyncio.to_thread``.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence

from pymilvus import DataType, MilvusClient
from pymilvus.exceptions import ConnectionConfigException

from app.knowledge.models import VectorHit

# milvus-lite keeps an exclusive byte-range lock on <data_dir>/LOCK while a
# server is alive.  pymilvus swallows the resulting DataDirLockedError and
# raises a bare ConnectionConfigException, so we probe the lock file ourselves.
_LOCK_FILENAME = "LOCK"
_LOCKED_MESSAGE = "另一个进程正在使用同一个 Milvus Lite 库"


class MilvusLiteLockedError(RuntimeError):
    """Another process already holds the Milvus Lite data directory lock."""


class MilvusSchemaMismatchError(RuntimeError):
    """The existing collection is incompatible with this store.

    Raised when the collection's vector dimension differs from the configured
    dimension, or when it has no vector field at all.
    """


def _data_dir_locked(uri: str) -> bool:
    """Return True when another process holds the Milvus Lite lock for ``uri``."""
    lock_path = os.path.join(uri, _LOCK_FILENAME)
    if not os.path.isfile(lock_path):
        return False
    try:
        fd = os.open(lock_path, os.O_RDWR)
    except OSError:
        return False
    try:
        if sys.platform == "win32":
            import msvcrt

            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            except OSError:
                return True
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
            fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


class KnowledgeVectorStore:
    """Synchronous Milvus Lite store for knowledge chunk vectors."""

    def __init__(
        self,
        uri: str,
        dimension: int,
        collection: str = "knowledge",
    ) -> None:
        self.uri = uri
        self.dimension = dimension
        self.collection = collection
        try:
            self._client = MilvusClient(uri=uri)
        except ConnectionConfigException as exc:
            if _data_dir_locked(uri):
                raise MilvusLiteLockedError(f"{_LOCKED_MESSAGE}: {uri}") from exc
            raise

    def ensure_collection(self) -> None:
        """Create the collection when missing, otherwise validate and load it."""
        if self._client.has_collection(self.collection):
            existing_dimension = self._collection_dimension()
            if existing_dimension != self.dimension:
                raise MilvusSchemaMismatchError(
                    f"collection {self.collection!r} has vector dim "
                    f"{existing_dimension}, expected {self.dimension}; "
                    "recreate it with --recreate-collection"
                )
            # A data dir reopened by a fresh process starts in the released
            # state, so an existing collection must be loaded before use.
            self._client.load_collection(self.collection)
            return

        schema = self._client.create_schema(auto_id=False)
        schema.add_field(
            "id",
            DataType.VARCHAR,
            max_length=64,
            is_primary=True,
            auto_id=False,
        )
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self.dimension)
        schema.add_field("chunk_id", DataType.INT64)
        schema.add_field("content_type", DataType.VARCHAR, max_length=32)
        index_params = self._client.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            index_type="AUTOINDEX",
            metric_type="COSINE",
        )
        self._client.create_collection(
            self.collection,
            schema=schema,
            index_params=index_params,
        )

    def has_collection(self) -> bool:
        return self._client.has_collection(self.collection)

    def upsert(self, rows: Sequence[tuple[int, str, list[float]]]) -> None:
        if not rows:
            return
        entities = [
            {
                "id": str(chunk_id),
                "vector": [float(value) for value in vector],
                "chunk_id": int(chunk_id),
                "content_type": content_type,
            }
            for chunk_id, content_type, vector in rows
        ]
        self._client.upsert(self.collection, entities)

    def search(self, vector: list[float], limit: int) -> list[VectorHit]:
        results = self._client.search(
            self.collection,
            data=[list(vector)],
            limit=limit,
            output_fields=["chunk_id"],
            search_params={"metric_type": "COSINE"},
        )
        hits: list[VectorHit] = []
        for raw_hit in results[0]:
            entity = raw_hit.get("entity") or {}
            hits.append(
                VectorHit(
                    chunk_id=int(entity["chunk_id"]),
                    distance=float(raw_hit["distance"]),
                )
            )
        return hits

    def count(self) -> int:
        result = self._client.query(
            self.collection,
            filter="chunk_id >= 0",
            output_fields=["count(*)"],
        )
        return int(result[0]["count(*)"])

    def delete_ids(self, ids: Sequence[str]) -> None:
        if not ids:
            return
        self._client.delete(self.collection, ids=list(ids))

    def recreate(self) -> None:
        if self._client.has_collection(self.collection):
            self._client.drop_collection(self.collection)
        self.ensure_collection()

    def close(self) -> None:
        self._client.close()

    def _collection_dimension(self) -> int:
        description = self._client.describe_collection(self.collection)
        for field in description["fields"]:
            if field["name"] == "vector":
                return int(field["params"]["dim"])
        raise MilvusSchemaMismatchError(
            f"collection {self.collection!r} has no vector field"
        )
