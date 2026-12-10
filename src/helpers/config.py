from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
    )

    APP_NAME: str
    APP_VERSION: str

    FILE_ALLOWED_TYPES: list = Field(
        validation_alias=AliasChoices("FILE_ALLOWED_TYPES", "FILE_UPLOAD_TYPES"),
    )
    FILE_MAX_SIZE: int
    FILE_DEFAULT_CHUNK_SIZE: int


def get_settings():
    return Settings()
