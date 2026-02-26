"""
Application configuration using Pydantic BaseSettings.
All settings are loaded from environment variables or .env file.
"""

from pydantic_settings import BaseSettings
from typing import List
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Application
    ENVIRONMENT: str = "dev"
    LOG_LEVEL: str = "INFO"
    APP_TITLE: str = "NLP API Product"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = (
        "Production-grade REST API providing Spam Detection, "
        "Sentiment Analysis, Text Summarization, and Language Detection."
    )

    # Authentication
    SECRET_KEY: str = "dev-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # Database
    DATABASE_URL: str = "sqlite:///./nlp_api.db"

    # Rate Limiting
    RATE_LIMIT_PER_MINUTE_FREE: int = 10
    RATE_LIMIT_PER_MINUTE_PRO: int = 100
    REDIS_URL: str = ""

    # Model Paths
    SPAM_MODEL_PATH: str = "models/saved/spam_model.pkl"
    SPAM_VECTORIZER_PATH: str = "models/saved/spam_vectorizer.pkl"
    SENTIMENT_MODEL_PATH: str = "models/saved/sentiment_model.pkl"

    # CORS
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:8000",
    ]

    @property
    def use_fakeredis(self) -> bool:
        """Use fakeredis when no REDIS_URL is configured."""
        return not self.REDIS_URL or self.ENVIRONMENT == "test"

    @property
    def base_dir(self) -> str:
        """Return the base directory of the project."""
        return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


settings = Settings()
