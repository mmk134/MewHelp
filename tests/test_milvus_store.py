import os
import subprocess
import sys
from pathlib import Path

import pytest
from pymilvus import DataType, MilvusClient
from pymilvus.exceptions import MilvusException

from app.knowledge.milvus_store import (
    KnowledgeVectorStore,
    MilvusLiteLockedError,
    MilvusSchemaMismatchError,
)

DIMENSION = 4
REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_MESSAGE = "另一个进程正在使用同一个 Milvus Lite 库"


def _open_store(
    tmp_path: Path,
    *,
    dimension: int = DIMENSION,
) -> KnowledgeVectorStore:
    store = KnowledgeVectorStore(uri=str(tmp_path / "kb.db"), dimension=dimension)
    store.ensure_collection()
    return store


def _run_script(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        timeout=120,
    )


def test_ensure_collection_creates_collection_and_is_idempotent(tmp_path):
    store = _open_store(tmp_path)
    try:
        assert store.has_collection() is True
        store.ensure_collection()
        assert store.count() == 0
    finally:
        store.close()


def test_collection_schema_matches_design(tmp_path):
    data_dir = str(tmp_path / "kb.db")
    store = KnowledgeVectorStore(uri=data_dir, dimension=DIMENSION)
    store.ensure_collection()
    inspector = MilvusClient(uri=data_dir)
    try:
        description = inspector.describe_collection("knowledge")
        fields = description["fields"]
        assert [field["name"] for field in fields] == [
            "id",
            "vector",
            "chunk_id",
            "content_type",
        ]
        assert description["auto_id"] is False

        id_field = fields[0]
        assert id_field["type"] == DataType.VARCHAR
        assert id_field["params"]["max_length"] == 64
        assert id_field["is_primary"] is True

        vector_field = fields[1]
        assert vector_field["type"] == DataType.FLOAT_VECTOR
        assert vector_field["params"]["dim"] == DIMENSION

        chunk_id_field = fields[2]
        assert chunk_id_field["type"] == DataType.INT64

        content_type_field = fields[3]
        assert content_type_field["type"] == DataType.VARCHAR
        assert content_type_field["params"]["max_length"] == 32

        index = inspector.describe_index("knowledge", "vector")
        assert index["index_type"] == "AUTOINDEX"
        assert index["metric_type"] == "COSINE"
    finally:
        inspector.close()
        store.close()


def test_upsert_same_pk_is_idempotent(tmp_path):
    store = _open_store(tmp_path)
    try:
        rows = [(1, "faq", [1.0, 0.0, 0.0, 0.0])]
        store.upsert(rows)
        store.upsert(rows)
        assert store.count() == 1
    finally:
        store.close()


def test_search_orders_by_cosine(tmp_path):
    store = _open_store(tmp_path)
    try:
        store.upsert(
            [
                (1, "faq", [1.0, 0.0, 0.0, 0.0]),
                (2, "policy", [0.0, 1.0, 0.0, 0.0]),
            ]
        )
        hits = store.search([0.9, 0.1, 0.0, 0.0], limit=2)
        assert [hit.chunk_id for hit in hits] == [1, 2]
        assert hits[0].distance > hits[1].distance
    finally:
        store.close()


def test_dimension_mismatch_on_upsert_raises(tmp_path):
    store = _open_store(tmp_path)
    try:
        with pytest.raises(MilvusException):
            store.upsert([(1, "faq", [1.0, 0.0])])
    finally:
        store.close()


def test_delete_ids_removes_rows(tmp_path):
    store = _open_store(tmp_path)
    try:
        store.upsert(
            [
                (1, "faq", [1.0, 0.0, 0.0, 0.0]),
                (2, "policy", [0.0, 1.0, 0.0, 0.0]),
            ]
        )
        store.delete_ids(["1"])
        assert store.count() == 1
        hits = store.search([1.0, 0.0, 0.0, 0.0], limit=2)
        assert [hit.chunk_id for hit in hits] == [2]
    finally:
        store.close()


def test_recreate_drops_existing_rows(tmp_path):
    store = _open_store(tmp_path)
    try:
        store.upsert([(1, "faq", [1.0, 0.0, 0.0, 0.0])])
        assert store.count() == 1
        store.recreate()
        assert store.has_collection() is True
        assert store.count() == 0
    finally:
        store.close()


def test_empty_inputs_are_noops(tmp_path):
    store = _open_store(tmp_path)
    try:
        store.upsert([])
        store.delete_ids([])
        assert store.count() == 0
    finally:
        store.close()


def test_search_on_empty_collection_returns_empty_list(tmp_path):
    store = _open_store(tmp_path)
    try:
        assert store.search([1.0, 0.0, 0.0, 0.0], limit=3) == []
    finally:
        store.close()


def test_existing_collection_with_other_dimension_raises(tmp_path):
    first = _open_store(tmp_path)
    first.close()
    second = KnowledgeVectorStore(uri=str(tmp_path / "kb.db"), dimension=DIMENSION * 2)
    try:
        with pytest.raises(MilvusSchemaMismatchError) as exc_info:
            second.ensure_collection()
    finally:
        second.close()

    message = str(exc_info.value)
    assert f"vector dim {DIMENSION}" in message
    assert f"expected {DIMENSION * 2}" in message
    assert "--recreate-collection" in message


def test_second_process_gets_readable_lock_error(tmp_path):
    data_dir = str(tmp_path / "kb.db")
    first = KnowledgeVectorStore(uri=data_dir, dimension=DIMENSION)
    try:
        first.ensure_collection()
        script = (
            "from app.knowledge.milvus_store import (\n"
            "    KnowledgeVectorStore,\n"
            "    MilvusLiteLockedError,\n"
            ")\n"
            f"try:\n"
            f"    KnowledgeVectorStore(uri={data_dir!r}, dimension={DIMENSION})\n"
            f"except MilvusLiteLockedError as exc:\n"
            f"    print('LOCKED:', exc)\n"
            f"else:\n"
            f"    print('NO_ERROR')\n"
        )
        completed = _run_script(script)
        assert completed.returncode == 0, completed.stderr
        assert "LOCKED:" in completed.stdout
        assert LOCK_MESSAGE in completed.stdout
    finally:
        first.close()


def test_reopened_data_dir_is_loaded_and_readable(tmp_path):
    data_dir = str(tmp_path / "kb.db")
    create_script = (
        "from app.knowledge.milvus_store import KnowledgeVectorStore\n"
        f"store = KnowledgeVectorStore(uri={data_dir!r}, dimension={DIMENSION})\n"
        "store.ensure_collection()\n"
        "store.upsert([(7, 'faq', [1.0, 0.0, 0.0, 0.0])])\n"
        "store.close()\n"
        "print('CREATED')\n"
    )
    created = _run_script(create_script)
    assert created.returncode == 0, created.stderr
    assert "CREATED" in created.stdout

    reopen_script = (
        "from app.knowledge.milvus_store import KnowledgeVectorStore\n"
        f"store = KnowledgeVectorStore(uri={data_dir!r}, dimension={DIMENSION})\n"
        "store.ensure_collection()\n"
        "print('COUNT', store.count())\n"
        "print('HITS', [hit.chunk_id for hit in "
        "store.search([1.0, 0.0, 0.0, 0.0], limit=1)])\n"
        "store.close()\n"
    )
    reopened = _run_script(reopen_script)
    assert reopened.returncode == 0, reopened.stderr
    assert "COUNT 1" in reopened.stdout
    assert "HITS [7]" in reopened.stdout
