import logging
from logging.handlers import RotatingFileHandler
import threading
import sys
from pathlib import Path
from .config import config


_setup_lock = threading.RLock()


def setup_logger(name: str) -> logging.Logger:
    with _setup_lock:
        return _configure_logger(name)


def _configure_logger(name: str) -> logging.Logger:
    """Setup logger with configuration."""
    logger = logging.getLogger(name)

    if logger.hasHandlers():
        return logger

    level = config.get("logging.level", "INFO")
    if not isinstance(level, str) or level.upper() not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ValueError("Invalid logging level")
    logger.setLevel(level.upper())

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        config.get(
            "logging.format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File handler
    log_file = config.get("logging.file")
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(log_file, maxBytes=5*1024*1024, backupCount=3, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(console_format)
        logger.addHandler(file_handler)

    return logger
