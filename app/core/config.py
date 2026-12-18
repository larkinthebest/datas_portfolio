from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, SecretStr, computed_field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from sqlalchemy.engine import URL


def _csv_ints(value: str | list[int]) -> list[int]:
    if isinstance(value, list):
        return value
    if not value.strip():
        return []
    try:
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError(
            "expected comma-separated numeric Telegram user IDs; "
            "@username values are not supported"
        ) from exc


def _csv_strings(value: str | list[str]) -> list[str]:
    if isinstance(value, list):
        return value
    return [item.strip() for item in value.split(",") if item.strip()]


class APIClient(BaseModel):
    key: SecretStr
    tenant_id: UUID
    role: Literal["admin", "accountant", "viewer"] = "viewer"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=False, extra="ignore"
    )

    app_env: Literal["development", "test", "production"] = "development"
    app_name: str = "gdrive-rag-accounting-bot"
    log_level: str = "INFO"
    api_key: SecretStr = SecretStr("")
    api_tenant_id: UUID | None = None
    api_clients: list[APIClient] = Field(default_factory=list)
    internal_api_url: str = "http://api:8000"

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "ragbot"
    postgres_user: str = "ragbot"
    postgres_password: SecretStr = SecretStr("")
    database_url: str | None = None
    redis_url: str = "redis://localhost:6379/0"

    telegram_bot_token: SecretStr = SecretStr("")
    telegram_allowed_user_ids: Annotated[list[int], NoDecode] = Field(default_factory=list)
    telegram_admin_user_ids: Annotated[list[int], NoDecode] = Field(default_factory=list)
    telegram_default_tenant_id: UUID | None = None

    google_auth_mode: Literal["service_account", "oauth2"] = "service_account"
    google_service_account_file: Path = Path("credentials/google-service-account.json")
    google_oauth_client_file: Path = Path("credentials/google-oauth-client.json")
    google_oauth_token_file: Path = Path("credentials/google-oauth-token.json")
    google_drive_root_folder_id: str = ""
    google_drive_excluded_folder_ids: Annotated[list[str], NoDecode] = Field(default_factory=list)

    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-2.5-flash"
    gemini_fallback_models: Annotated[list[str], NoDecode] = Field(default_factory=list)
    ai_external_processing_enabled: bool = True

    pinecone_api_key: SecretStr = SecretStr("")
    pinecone_index: str = ""
    pinecone_host: str = ""
    pinecone_namespace_prefix: str = "ragbot"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "eu-west-1"
    pinecone_metric: Literal["cosine"] = "cosine"
    pinecone_storage_warning_mb: int = 1500

    embedding_provider: Literal["openai", "fake"] = "openai"
    openai_api_key: SecretStr = SecretStr("")
    embedding_model: str = "text-embedding-3-large"
    embedding_dimension: int = Field(default=1024, ge=1, le=3072)
    embedding_batch_size: int = Field(default=64, ge=1, le=2048)
    cache_dir: Path = Path(".cache/ragbot")

    chunk_target_tokens: int = Field(default=700, ge=70, le=10000)
    chunk_overlap_tokens: int = Field(default=80, ge=0, le=9999)
    max_chunks_per_document: int = Field(default=6000, ge=1, le=10000)
    top_k_semantic: int = Field(default=20, ge=1, le=1000)
    top_k_lexical: int = Field(default=20, ge=1, le=1000)
    top_k_rerank: int = Field(default=8, ge=1, le=100)
    min_relevance_score: float = Field(default=0.05, ge=-1, le=1)

    ocr_enabled: bool = False
    ocr_provider: Literal["tesseract"] = "tesseract"
    ocr_languages: str = "deu+eng+rus"
    ocr_min_text_chars: int = Field(default=80, ge=1, le=10000)
    ocr_max_image_pixels: int = 40_000_000
    max_file_size_mb: int = Field(default=100, ge=1, le=1000)
    sync_concurrency: int = Field(default=2, ge=1, le=8)
    sync_poll_interval_seconds: int = Field(default=300, ge=30)
    scheduled_sync_enabled: bool = False
    initial_sync_dry_run: bool = True

    agent_max_iterations: int = 4
    agent_max_tool_calls: int = 8
    agent_timeout_seconds: int = 45

    @model_validator(mode="after")
    def validate_pipeline(self) -> Settings:
        if self.chunk_overlap_tokens >= self.chunk_target_tokens:
            raise ValueError("Chunk overlap must be smaller than target size")
        keys = [client.key.get_secret_value() for client in self.api_clients]
        if self.api_key.get_secret_value():
            keys.append(self.api_key.get_secret_value())
        if len(keys) != len(set(keys)):
            raise ValueError("Each API key must have exactly one tenant/role binding")
        return self

    @field_validator("telegram_allowed_user_ids", "telegram_admin_user_ids", mode="before")
    @classmethod
    def parse_int_csv(cls, value: str | list[int]) -> list[int]:
        return _csv_ints(value)

    @field_validator("telegram_default_tenant_id", "api_tenant_id", mode="before")
    @classmethod
    def parse_optional_uuid(cls, value: UUID | str | None) -> UUID | str | None:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("google_drive_root_folder_id", mode="before")
    @classmethod
    def parse_drive_folder_id(cls, value: str) -> str:
        value = value.strip()
        match = re.search(r"/folders/([A-Za-z0-9_-]+)", value)
        return match.group(1) if match else value

    @field_validator("gemini_fallback_models", "google_drive_excluded_folder_ids", mode="before")
    @classmethod
    def parse_string_csv(cls, value: str | list[str]) -> list[str]:
        return _csv_strings(value)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def sqlalchemy_url(self) -> str:
        if self.database_url:
            return self.database_url
        return URL.create("postgresql+asyncpg", username=self.postgres_user,
            password=self.postgres_password.get_secret_value(), host=self.postgres_host,
            port=self.postgres_port, database=self.postgres_db).render_as_string(hide_password=False)

    def validate_production(self) -> list[str]:
        errors: list[str] = []
        required = {
            "DATABASE_URL or PostgreSQL password": bool(
                self.database_url or self.postgres_password.get_secret_value()
            ),
            "TELEGRAM_BOT_TOKEN": bool(self.telegram_bot_token.get_secret_value()),
            "TELEGRAM_ALLOWED_USER_IDS": bool(self.telegram_allowed_user_ids),
            "GOOGLE_DRIVE_ROOT_FOLDER_ID": bool(self.google_drive_root_folder_id),
            "PINECONE_INDEX": bool(self.pinecone_index),
        }
        for name, valid in required.items():
            if not valid:
                errors.append(f"Missing required production setting: {name}")
        if self.ai_external_processing_enabled and not self.gemini_api_key.get_secret_value():
            errors.append("GEMINI_API_KEY is required when external AI processing is enabled")
        if self.embedding_provider == "openai" and not self.openai_api_key.get_secret_value():
            errors.append("OPENAI_API_KEY is required for OpenAI embeddings")
        return errors


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
