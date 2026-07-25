"app/core/settings.py": """
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    GEMINI_API_KEY: str
    MODEL_NAME: str = "gemini-2.0-flash-exp"

settings = Settings()
"""