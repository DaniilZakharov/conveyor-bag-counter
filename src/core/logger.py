"""Structured logging configuration for development and production."""

import logging
import sys


def setup_logging(debug: bool = False) -> None:
    """Configure unified structured application logging."""
    level = logging.DEBUG if debug else logging.INFO

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] (%(name)s) %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.setLevel(level)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers = [handler]

    # Silence noisy external libraries
    for noisy in ["uvicorn.access", "multipart", "torch", "asyncio"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)
