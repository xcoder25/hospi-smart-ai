import logging
import sys
from logging.handlers import RotatingFileHandler
from app.core.settings import settings

def setup_logging() -> None:
    """
    Configures the application's logging system.

    This function sets up a root logger with both console (StreamHandler) and file
    (RotatingFileHandler) output. It applies a standardized format to log messages
    and sets the logging level based on application settings, defaulting to INFO.
    It also suppresses overly verbose logging from common third-party libraries.

    This function should be called once at the application's startup phase to ensure
    consistent and comprehensive logging throughout the multi-agent system.
    """
    # Get the root logger. All other loggers in the application will inherit from this.
    root_logger = logging.getLogger()

    # Determine the desired logging level from settings or default to INFO.
    # The settings object might not yet contain LOG_LEVEL, so we use getattr with a default.
    log_level_str = getattr(settings, "LOG_LEVEL", "INFO").upper()
    log_level = getattr(logging, log_level_str, logging.INFO)
    root_logger.setLevel(log_level)

    # Clear existing handlers to prevent duplicate log messages, especially if
    # this function is called multiple times or if other frameworks (like Uvicorn)
    # have already added default handlers.
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    # Define a consistent formatter for log messages.
    # Includes timestamp, logger name, log level, and the message itself.
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # --- Console Handler ---
    # Logs messages to standard output (console).
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)  # Console log level matches the root logger's level.
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # --- File Handler ---
    # Logs messages to a file, with rotation to manage file size.
    # The log file path can also be configured via settings.
    log_file_path = getattr(settings, "LOG_FILE_PATH", "app.log")
    file_handler = RotatingFileHandler(
        log_file_path,
        maxBytes=10 * 1024 * 1024,  # Rotate log file after 10 MB.
        backupCount=5,              # Keep up to 5 old log files.
        encoding="utf-8"            # Ensure proper character encoding.
    )
    file_handler.setLevel(log_level)  # File log level matches the root logger's level.
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    # --- Suppress Verbose Third-Party Library Logging ---
    # Reduce noise from libraries that log extensively at INFO/DEBUG levels.
    logging.getLogger("uvicorn").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING) # Suppress access logs
    logging.getLogger("uvicorn.error").setLevel(logging.INFO)     # Keep important Uvicorn errors visible
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING) # Reduce SQLAlchemy query logs
    logging.getLogger("httpx").setLevel(logging.WARNING)          # Suppress HTTP client request/response logs
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)        # Reduce asyncio internal logs
    logging.getLogger("watchfiles").setLevel(logging.WARNING)     # If used for auto-reloading

    root_logger.info("Application logging configured successfully.")
