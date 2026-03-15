"""Logging setup for experiment tracking."""

from __future__ import annotations

import logging
import sys

from rich.logging import RichHandler


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logger with Rich handler for pretty console output."""
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, markup=True)],
        force=True,
    )
    # Suppress noisy library loggers
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("datasets").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    return logging.getLogger("ortho_sae")


def get_logger(name: str) -> logging.Logger:
    """Get a named logger under the ortho_sae namespace."""
    return logging.getLogger(f"ortho_sae.{name}")
