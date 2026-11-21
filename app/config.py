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
    embedding_base_url: str = Field(min_length=1)
    embedding_model: str = Field(min_length=1)
    embedding_api_key: SecretStr = Field(min_length=1)
    embedding_dimension: int = 1024
    knowledge_milvus_uri: str = Field(min_length=1)
    kb_docs_dir: str = Field(default="./data/kb", min_length=1)
    kb_chunk_max_chars: int = Field(default=600, gt=0)
    kb_chunk_overlap_chars: int = Field(default=80, ge=0)
    kb_table_rows_per_chunk: int = Field(default=6, ge=1)
    kb_top_k: int = Field(default=3, ge=1)
    kb_min_score: float = Field(default=0.55, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_token_budgets(self) -> "Settings":
        if self.llm_context_tokens <= self.llm_max_output_tokens:
            raise ValueError(
                "LLM_CONTEXT_TOKENS must be greater than LLM_MAX_OUTPUT_TOKENS"
            )
        return self

    @model_validator(mode="after")
    def validate_kb_settings(self) -> "Settings":
        if self.kb_chunk_overlap_chars >= self.kb_chunk_max_chars:
            raise ValueError(
                "KB_CHUNK_OVERLAP_CHARS must be smaller than KB_CHUNK_MAX_CHARS"
            )
        if self.embedding_dimension <= 0:
            raise ValueError("EMBEDDING_DIMENSION must be positive")
        if self.kb_top_k < 1:
            raise ValueError("KB_TOP_K must be at least 1")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
