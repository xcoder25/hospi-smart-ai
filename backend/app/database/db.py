from typing import AsyncGenerator
import logging

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.pool import NullPool

from app.config import settings

# Setup logging for this module
logger = logging.getLogger(__name__)

# Create the asynchronous engine
# The `poolclass=NullPool` is often used with serverless functions or when
# managing connections at a higher level, but for a typical FastAPI app,
# a default connection pool might be desired.
# For simplicity and to avoid potential issues with synchronous session management
# in async context, especially if the DB URL points to a database that needs it,
# we stick with a basic setup.
# The `future=True` is the default for SQLAlchemy 2.0.
# The `echo` parameter can be useful for debugging SQL queries by printing them to stdout.
# We make it dependent on the DEBUG_MODE setting.
engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.DEBUG_MODE,  # Log all SQL statements if in debug mode
    pool_size=10,  # Default pool size, adjust as needed
    max_overflow=20, # Allow up to 20 connections above pool_size
)

# Create a sessionmaker for asynchronous sessions
# `autocommit=False` and `autoflush=False` are good defaults for transactional behavior.
# `expire_on_commit=False` prevents objects from being expired after commit,
# which means they can still be accessed after the transaction commits without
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
    potential exceptions by rolling back the transaction.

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
        raise
    finally:
        if db_session:
            await db_session.close()
            logger.debug("Database session closed.")


async def init_db() -> None:
    """
    Initializes the database connection.

    This function can be used to perform initial database setup, such as creating
    tables if they don't exist. In a real application, you might use Alembic
    for migrations, but for demonstration purposes, `SQLModel.metadata.create_all`
    or similar can be used here.

    Note: This function typically does not create tables directly if `SQLModel`
    or `Base` from `app/models/base.py` is used, as table creation often involves
    importing all model definitions and calling `Base.metadata.create_all(engine)`.
    For async, this would look like `async with engine.begin() as conn: await conn.run_sync(Base.metadata.create_all)`.
    """
    logger.info("Initializing database connection...")
    try:
        # Example of how you might verify connection, not strictly necessary
        async with engine.connect() as connection:
            await connection.run_sync(lambda sync_conn: logger.info(f"Connected to database: {sync_conn.engine.url}"))
        logger.info("Database connection initialized successfully.")
    except Exception as e:
        logger.exception(f"Failed to initialize database connection: {e}")
        # Depending on the application, you might want to re-raise or handle this more gracefully
        raise

if __name__ == "__main__":
    # This block is for direct testing of the database setup if needed.
    # It won't run automatically in the FastAPI app context.
    import asyncio
    from sqlalchemy import text

    async def test_db_connection():
        print(f"Testing database connection to: {settings.DATABASE_URL}")
        try:
            async with engine.connect() as conn:
                result = await conn.execute(text("SELECT 1"))
                print(f"Database connection successful. Result: {result.scalar()}")
        except Exception as e:
            print(f"Database connection failed: {e}")

        # Test session acquisition
        try:
            async for session in get_db():
                print(f"Successfully acquired and released a database session: {session}")
                # You can perform a test query here
                # result = await session.execute(text("SELECT 'hello world'"))
                # print(f"Session test query result: {result.scalar()}")
                break # Only acquire one session for the test
        except Exception as e:
            print(f"Failed to acquire or use database session: {e}")

    asyncio.run(test_db_connection())
