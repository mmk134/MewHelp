import importlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings

BASE = {
    "llm_base_url": "http://localhost:11434/v1",
    "llm_model": "test-model",
    "llm_api_key": "test-key",
    "llm_temperature": 0.3,
    "llm_max_output_tokens": 100,
    "llm_context_tokens": 1000,
    "brand_name": "MewShop",
    "service_channel": "在线客服",
    "database_url": "mysql+aiomysql://root:test@127.0.0.1:3306/mewhelp_ch02_test?charset=utf8mb4",
    "test_database_url": "mysql+aiomysql://root:test@127.0.0.1:3306/mewhelp_ch02_test?charset=utf8mb4",
    "embedding_base_url": "http://embed.local/v1",
    "embedding_model": "BAAI/bge-m3",
    "embedding_api_key": "sk-test",
    "knowledge_milvus_uri": "./data/t.db",
}


def make_settings(**overrides: object) -> Settings:
    values = {**BASE, **overrides}
    return Settings(_env_file=None, **values)


def test_settings_load_expected_values() -> None:
    settings = make_settings()

    assert settings.llm_model == "test-model"
    assert settings.llm_context_tokens == 1000
    assert settings.llm_max_output_tokens == 100


def test_context_budget_must_exceed_output_budget() -> None:
    with pytest.raises(ValidationError, match="LLM_CONTEXT_TOKENS"):
        make_settings(llm_context_tokens=100, llm_max_output_tokens=100)


def test_api_key_must_not_be_empty() -> None:
    with pytest.raises(ValidationError):
        make_settings(llm_api_key="")


def test_database_url_must_not_be_empty() -> None:
    with pytest.raises(ValidationError):
        make_settings(database_url="")


def test_api_key_is_masked_in_repr_and_dump() -> None:
    settings = make_settings()
    assert "test-key" not in repr(settings)
    assert settings.llm_api_key.get_secret_value() == "test-key"
    assert settings.model_dump()["llm_api_key"] != "test-key"


def test_kb_settings_defaults_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # ``pymilvus.load_dotenv()`` copies the local .env into ``os.environ`` on
    # import (see the test below), so a calibrated KB_MIN_SCORE written there
    # would leak into this "code default" assertion.  Remove it to test the
    # Settings default rather than the local environment.
    monkeypatch.delenv("KB_MIN_SCORE", raising=False)
    settings = make_settings()

    assert settings.embedding_dimension == 1024
    assert settings.knowledge_milvus_uri == "./data/t.db"
    assert settings.kb_docs_dir == "./data/kb"
    assert settings.kb_chunk_max_chars == 600
    assert settings.kb_chunk_overlap_chars == 80
    assert settings.kb_table_rows_per_chunk == 6
    assert settings.kb_top_k == 3
    assert settings.kb_min_score == 0.55
    assert settings.embedding_api_key.get_secret_value() == "sk-test"
    with pytest.raises(ValidationError, match="KB_CHUNK_OVERLAP_CHARS"):
        make_settings(kb_chunk_max_chars=50, kb_chunk_overlap_chars=80)
    with pytest.raises(ValidationError, match="EMBEDDING_DIMENSION"):
        make_settings(embedding_dimension=0)
    with pytest.raises(ValidationError, match="kb_top_k"):
        make_settings(kb_top_k=0)


def test_pymilvus_import_survives_project_env() -> None:
    # pymilvus.load_dotenv() reads .env at import; a MILVUS_URI key there made it
    # parse our local Milvus Lite path as a server URI and raise
    # ConnectionConfigException, so import must not see that key any more.
    importlib.import_module("pymilvus")
    env_file = Path(".env")
    if not env_file.exists():
        pytest.skip("no local .env to check")
    env_keys = {
        line.split("=", 1)[0].strip()
        for line in env_file.read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    }
    assert "MILVUS_URI" not in env_keys
