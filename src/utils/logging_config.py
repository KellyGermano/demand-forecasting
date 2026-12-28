import logging
import sys
from typing import Any

import structlog


def configure_logger(
    level: str = "INFO",
    json_format: bool = False,
) -> None:
    """
    Configures structlog and standard logging.

    Args:
        level (str): Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        json_format (bool): If True, outputs logs in JSON format.
                            If False, outputs colorful console-friendly logs.
    """
    # 1. Configure Standard Library Logging
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=level,
    )

    # 2. Configure Structlog Processors
    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.dev.set_exc_info,
        structlog.processors.TimeStamper(fmt="iso"),
    ]

    if json_format:
        # Processors specific to JSON output (Production)
        processors = shared_processors + [
            structlog.processors.dict_tracebacks,
            structlog.processors.JSONRenderer(),
        ]
    else:
        # Processors specific to Console output (Development)
        processors = shared_processors + [
            structlog.dev.ConsoleRenderer(),
        ]

    # 3. Apply Configuration
    structlog.configure(
        processors=processors,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> Any:
    return structlog.get_logger(name)
