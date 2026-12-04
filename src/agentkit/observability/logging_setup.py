"""Structured (JSON-lines) logging configuration."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

LIBRARY_LOGGER = "agentkit"

_RESERVED = set(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON, including any `extra=` fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED:
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(app_name: str, level: str = "INFO", *, json_output: bool = True) -> None:
    """Send the app's and agentkit's log records to stderr through one handler.

    Configures the `app_name` logger hierarchy (the app's package name, so
    `logging.getLogger(__name__)` in app modules is covered) and `agentkit`'s.
    Neither propagates to the root logger, so other libraries are left alone.

    Args:
        app_name: The app's top-level logger name, e.g. its package name.
        level: Log level name, e.g. "INFO" or "DEBUG".
        json_output: Emit JSON lines when True, plain text otherwise.
    """
    handler = logging.StreamHandler()
    if json_output:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    for name in dict.fromkeys([app_name, LIBRARY_LOGGER]):
        logger = logging.getLogger(name)
        logger.handlers = [handler]
        logger.setLevel(level.upper())
        logger.propagate = False
