import json
import logging

from agentkit.observability import JsonFormatter, configure_logging


def test_json_formatter_includes_extra_fields() -> None:
    record = logging.LogRecord("agentkit.x", logging.INFO, __file__, 1, "done", None, None)
    record.tokens = 42
    payload = json.loads(JsonFormatter().format(record))
    assert payload["msg"] == "done"
    assert payload["tokens"] == 42
    assert payload["level"] == "INFO"


def test_configure_logging_sets_level_and_handler_for_app_and_library() -> None:
    configure_logging("demoapp", "debug", json_output=False)
    app, lib = logging.getLogger("demoapp"), logging.getLogger("agentkit")
    for logger in (app, lib):
        assert logger.level == logging.DEBUG
        assert len(logger.handlers) == 1
        assert not logger.propagate
        assert not isinstance(logger.handlers[0].formatter, JsonFormatter)
    assert app.handlers[0] is lib.handlers[0]  # one shared handler


def test_configure_logging_defaults_to_json() -> None:
    configure_logging("demoapp")
    assert isinstance(logging.getLogger("demoapp").handlers[0].formatter, JsonFormatter)


def test_configure_logging_is_idempotent() -> None:
    configure_logging("demoapp")
    configure_logging("demoapp")
    assert len(logging.getLogger("agentkit").handlers) == 1


def test_library_name_as_app_name_is_configured_once() -> None:
    configure_logging("agentkit", "warning")
    assert logging.getLogger("agentkit").level == logging.WARNING
