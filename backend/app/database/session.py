"""
This module provides the core components for asynchronous database session management
using SQLAlchemy with FastAPI.

It sets up an asynchronous engine, a session factory (`AsyncSessionLocal`), and a
FastAPI dependency (`get_db`) to provide database sessions for requests.
Configuration is loaded from `app.config.settings`.
"""

from typing import AsyncGenerator
import logging

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.pool import NullPool

from app.config import settings

# Setup logging for this module
logger = logging.getLogger(__name__)

# Create the asynchronous engine
# The `poolclass=NullPool` is often used with serverless functions or when
# managing connections at a higher level. For a typical FastAPI application,
# a default connection pool is usually appropriate.
# The `future=True` is the default for SQLAlchemy 2.0.
# The `echo` parameter is useful for debugging SQL queries by printing them to stdout.
# We make it dependent on the DEBUG_MODE setting for easy toggling.
engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.DEBUG_MODE,  # Log all SQL statements if in debug mode
    pool_size=10,              # Default pool size, adjust as needed for concurrency
    max_overflow=20,           # Allow up to 20 connections above pool_size
)

# Create a sessionmaker for asynchronous sessions
# `autocommit=False` and `autoflush=False` are standard defaults for transactional behavior.
# `expire_on_commit=False` prevents objects from being expired after a commit,
# which allows them to be accessed further within the same session without
# needing to re-query the database. This is often convenient in web applications.
AsyncSessionLocal = async_sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    Asynchronous dependency that provides a SQLAlchemy database session.

    This generator function creates a new `AsyncSession` for each request,
    ensures it's properly closed after the request is processed, and handles
    potential exceptions by rolling back the transaction. This pattern is
    standard for FastAPI dependencies managing database sessions.

    Yields:
        AsyncSession: An asynchronous SQLAlchemy database session.
    """
    db_session: AsyncSession | None = None
    try:
        db_session = AsyncSessionLocal()
        logger.debug("Database session opened.")
        yield db_session
    except Exception as e:
        if db_session:
            await db_session.rollback()
            logger.error(f"Database session rolled back due to error: {e}")
        raise # Re-raise the exception to be caught by FastAPI's error handling
    finally:
        if db_session:
            await db_session.close()
            logger.debug("Database session closed.")

if __name__ == "__main__":
    # Example of direct usage for testing, not part of the main application flow.
    # This block allows verifying the database connection and session creation.
    import asyncio
    from sqlalchemy import text

    async def test_session_management():
        """
        Tests the database connection and session acquisition/release process.
        """
        print(f"Attempting to connect to database at: {settings.DATABASE_URL}")
        try:
            async with engine.connect() as conn:
                result = await conn.execute(text("SELECT 1"))
                print(f"Engine connection successful. Result: {result.scalar()}")
        except Exception as e:
            print(f"Engine connection failed: {e}")

        print("\nTesting session acquisition via get_db dependency:")
        try:
            async for session in get_db():
                print(f"Successfully acquired session: {session}")
                # Perform a simple query using the session
                result = await session.execute(text("SELECT 'Hello from DB'"))
                print(f"Session test query result: {result.scalar()}")
                await session.commit() # Commit changes or just let it close
                print("Session committed/closed successfully (mocked).")
                break  # Only acquire one session for the test
        except Exception as e:
            print(f"Failed to acquire or use database session: {e}")

    asyncio.run(test_session_management())
