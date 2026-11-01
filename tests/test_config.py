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
