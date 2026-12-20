from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict



BASE_DIR = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / '.env',
        case_sensitive=False,
        extra='ignore'
    )


    CHAT_MODEL_API_KEY: str
    DATABASE_URL: str
    EMBEDDING_MODEL: str
    DIMENSIONS: int
    CHAT_MODEL: str
    CHAT_MODEL_PROVIDER: str
    MAX_DISTANCE: float = 0.55
    CHAT_MODEL_BASE_URL: str


settings = Settings()