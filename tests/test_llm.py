from app.config import Settings
from app.llm import build_chat_model, build_structured_model


def make_settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_base_url="http://test.local/v1",
        llm_model="deepseek-chat",
        llm_api_key="test-key",
        llm_temperature=0.3,
        llm_max_output_tokens=100,
        llm_context_tokens=1000,
        brand_name="MewShop",
        service_channel="在线客服",
        database_url="mysql+aiomysql://root:test@127.0.0.1:3306/mewhelp_ch02_test?charset=utf8mb4",
        test_database_url="mysql+aiomysql://root:test@127.0.0.1:3306/mewhelp_ch02_test?charset=utf8mb4",
        embedding_base_url="http://embed.local/v1",
        embedding_model="BAAI/bge-m3",
        embedding_api_key="sk-test",
        knowledge_milvus_uri="./data/t.db",
    )


def test_build_chat_model_uses_configured_values() -> None:
    model = build_chat_model(make_settings(), temperature=0)

    assert model.model_name == "deepseek-chat"
    assert model.temperature == 0
    assert model.max_tokens == 100


def test_build_structured_model_returns_runnable() -> None:
    runnable = build_structured_model(make_settings())

    assert hasattr(runnable, "ainvoke")
