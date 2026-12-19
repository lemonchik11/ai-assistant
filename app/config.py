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
    EMBEDDING_MODEL: str = 'gemini-embedding-001'
    DIMENSIONS: int = 768
    CHAT_MODEL: str = 'gemini-3.6-flash'
    CHAT_MODEL_PROVIDER: str = 'google_genai'
    MAX_DISTANCE: float = 0.25


settings = Settings()