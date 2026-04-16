"""
core/logging_config.py
Configures Loguru as the application logger.
Intercepts standard-library `logging` so third-party libs (SQLAlchemy, uvicorn)
also route through Loguru.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from loguru import logger


class _InterceptHandler(logging.Handler):
    """Bridge stdlib logging → Loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno  # type: ignore[assignment]

        frame, depth = logging.currentframe(), 2
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back  # type: ignore[assignment]
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


def setup_logging(log_level: str = "INFO", log_dir: Path = Path("./logs")) -> None:
    """
    Call once at application startup.

    Args:
        log_level: Loguru level string (DEBUG / INFO / WARNING / ERROR).
        log_dir:   Directory where rotating log files are written.
    """
    log_dir.mkdir(parents=True, exist_ok=True)

    # Remove default handler
    logger.remove()

    # Console – coloured, human-readable
    logger.add(
        sys.stdout,
        level=log_level,
        colorize=True,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level:<8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
    )

    # File – JSON-structured for log aggregators
    logger.add(
        log_dir / "app_{time:YYYY-MM-DD}.log",
        level=log_level,
        rotation="00:00",
        retention="14 days",
        compression="gz",
        serialize=True,
        enqueue=True,
    )

    # Intercept stdlib logging
    logging.basicConfig(handlers=[_InterceptHandler()], level=0, force=True)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "sqlalchemy.engine"):
        logging.getLogger(name).handlers = [_InterceptHandler()]
        logging.getLogger(name).propagate = False

    logger.info("Logging initialised (level={})", log_level)


__all__ = ["logger", "setup_logging"]
