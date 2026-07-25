from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional

class Settings(BaseSettings):
    """
    Centralized configuration settings for the Multi-Agent Hospital System.

    These settings are loaded from environment variables, with defaults specified
    within the class. Pydantic's BaseSettings automatically handles reading
    from environment variables and supports .env files if python-dotenv is installed.

    Attributes:
        model_config (SettingsConfigDict): Pydantic configuration for settings.
        APP_NAME (str): Name of the application.
        ENVIRONMENT (str): Current operating environment (e.g., "development", "production").
        DEBUG_MODE (bool): Flag to enable/disable debug mode.

        GEMINI_API_KEY (str): API key for Google Gemini models. Must be provided.
        GEMINI_MODEL_NAME (str): Name of the Gemini model to use for agents.
        EMBEDDING_MODEL_NAME (str): Name of the embedding model to use for RAG.

        DATABASE_URL (str): SQLAlchemy database connection string.
        VECTOR_DB_URL (str): URL for the vector database (e.g., Qdrant).
        VECTOR_DB_COLLECTION_NAME (str): Name of the collection in the vector database.
        RAG_CHUNK_SIZE (int): Max size for text chunks in RAG.
        RAG_CHUNK_OVERLAP (int): Overlap size between consecutive RAG chunks.

        SECRET_KEY (str): Secret key for JWT signing. Must be provided for security.
        ALGORITHM (str): Hashing algorithm for JWT (e.g., "HS256").
        ACCESS_TOKEN_EXPIRE_MINUTES (int): Lifetime of access tokens in minutes.

        LOG_LEVEL (str): Minimum logging level (e.g., "INFO", "DEBUG", "WARNING").
        LOG_FILE_PATH (str): Path to the log file.

        # Example of an optional external tool API key
        EXTERNAL_SEARCH_API_KEY: Optional[str] = None
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Ignore environment variables not defined in this class
        case_sensitive=False, # Treat env vars as case-insensitive for easier config
    )

    # --- API and Application Settings ---
    APP_NAME: str = "Hospital Multi-Agent System"
    ENVIRONMENT: str = "development"
    DEBUG_MODE: bool = False

    # --- LLM Settings ---
    GEMINI_API_KEY: str # No default, must be provided via environment variable
    GEMINI_MODEL_NAME: str = "gemini-pro"
    EMBEDDING_MODEL_NAME: str = "embedding-001"

    # --- Database Settings (SQLAlchemy) ---
    # Default to SQLite for easy local development, but expect PostgreSQL in production
    DATABASE_URL: str = "sqlite+aiosqlite:///./sql_app.db"

    # --- RAG Layer Settings ---
    # Example: Qdrant client URL
    VECTOR_DB_URL: str = "http://localhost:6333"
    VECTOR_DB_COLLECTION_NAME: str = "hospital_documents"
    RAG_CHUNK_SIZE: int = 1000
    RAG_CHUNK_OVERLAP: int = 200

    # --- Security Settings (for JWT and Password Hashing) ---
    SECRET_KEY: str # No default, must be provided for production security
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 # Token expires in 60 minutes

    # --- Logging Settings ---
    LOG_LEVEL: str = "INFO"
    LOG_FILE_PATH: str = "app.log"

    # --- Tool-specific settings ---
    # Example: API key for a hypothetical external web search tool
    EXTERNAL_SEARCH_API_KEY: Optional[str] = None


# Create a singleton instance of the settings
# This instance will load values from environment variables or .env file
# and validate them according to the Settings class definition.
settings = Settings()

if __name__ == "__main__":
    # Example of how to print settings, useful for debugging
    # For this to work, you'd typically have a .env file or environment variables set.
    print("--- Application Settings ---")
    print(f"App Name: {settings.APP_NAME}")
    print(f"Environment: {settings.ENVIRONMENT}")
    print(f"Debug Mode: {settings.DEBUG_MODE}")
    print(f"Gemini API Key (masked): {settings.GEMINI_API_KEY[:4]}...")
    print(f"Gemini Model: {settings.GEMINI_MODEL_NAME}")
    print(f"Embedding Model: {settings.EMBEDDING_MODEL_NAME}")
    print(f"Database URL: {settings.DATABASE_URL}")
    print(f"Vector DB URL: {settings.VECTOR_DB_URL}")
    print(f"Vector DB Collection: {settings.VECTOR_DB_COLLECTION_NAME}")
    print(f"RAG Chunk Size: {settings.RAG_CHUNK_SIZE}")
    print(f"RAG Chunk Overlap: {settings.RAG_CHUNK_OVERLAP}")
    print(f"Secret Key (masked): {settings.SECRET_KEY[:4]}...")
    print(f"JWT Algorithm: {settings.ALGORITHM}")
    print(f"Access Token Expiry: {settings.ACCESS_TOKEN_EXPIRE_MINUTES} minutes")
    print(f"Log Level: {settings.LOG_LEVEL}")
    print(f"Log File Path: {settings.LOG_FILE_PATH}")
    print(f"External Search API Key: {settings.EXTERNAL_SEARCH_API_KEY}")

    # You can also manually set environment variables for testing:
    # import os
    # os.environ["GEMINI_API_KEY"] = "test_key_123"
    # os.environ["SECRET_KEY"] = "test_secret_abc"
    # new_settings = Settings()
    # print("\n--- Settings with OS Env Vars ---")
    # print(f"Gemini API Key (masked): {new_settings.GEMINI_API_KEY[:4]}...")
    # print(f"Secret Key (masked): {new_settings.SECRET_KEY[:4]}...")

    # If required variables are not set, Pydantic will raise a ValidationError
    # try:
    #     del os.environ["GEMINI_API_KEY"]
    #     Settings()
    # except Exception as e:
    #     print(f"\nCaught expected error for missing API key: {e}")
