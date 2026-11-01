from functools import lru_cache

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    llm_base_url: str = Field(min_length=1)
    llm_model: str = Field(min_length=1)
    llm_api_key: SecretStr = Field(min_length=1)
    llm_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    llm_max_output_tokens: int = Field(default=1024, gt=0)
    llm_context_tokens: int = Field(default=4000, gt=0)
    database_url: str = Field(min_length=1)
    test_database_url: str | None = None
    tool_timeout_seconds: float = Field(default=5.0, gt=0)
    tool_max_attempts: int = Field(default=2, ge=1, le=5)
    demo_user_id: str = Field(default="web-demo", min_length=1)
    brand_name: str = Field(default="MewShop", min_length=1)
    service_channel: str = Field(default="在线客服", min_length=1)

    @model_validator(mode="after")
    def validate_token_budgets(self) -> "Settings":
        if self.llm_context_tokens <= self.llm_max_output_tokens:
            raise ValueError(
                "LLM_CONTEXT_TOKENS must be greater than LLM_MAX_OUTPUT_TOKENS"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
