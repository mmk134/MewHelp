from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

from app.config import Settings, get_settings
from app.schemas import AfterSalesInfo


def build_chat_model(
    settings: Settings | None = None,
    *,
    temperature: float | None = None,
) -> ChatOpenAI:
    active = settings or get_settings()
    return ChatOpenAI(
        model=active.llm_model,
        base_url=active.llm_base_url,
        api_key=active.llm_api_key.get_secret_value(),
        temperature=(
            active.llm_temperature if temperature is None else temperature
        ),
        max_tokens=active.llm_max_output_tokens,
        timeout=60,
        max_retries=2,
    )


def build_structured_model(settings: Settings | None = None) -> Runnable:
    extraction_model = build_chat_model(settings, temperature=0)
    return extraction_model.with_structured_output(
        AfterSalesInfo,
        method="function_calling",
    )


def get_chat_model() -> ChatOpenAI:
    return build_chat_model()


def get_structured_model() -> Runnable:
    return build_structured_model()
