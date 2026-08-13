from __future__ import annotations
"""Tests for persistent LLM-oriented WillowChess diagnostic logging."""

import json
import logging
from pathlib import Path

import pytest

from willowchess.logging import configure_logging, log_context, log_event, traced_operation


@pytest.fixture
def configured_session(tmp_path: Path):
	"""Create an isolated JSONL session and clean its handlers after each test."""
	root_logger = logging.getLogger()
	original_handlers = root_logger.handlers[:]
	original_level = root_logger.level
	session = configure_logging(tmp_path, console_enabled=False)
	try:
		yield session
	finally:
		for handler in root_logger.handlers[:]:
			if handler not in original_handlers:
				root_logger.removeHandler(handler)
				handler.close()
		root_logger.setLevel(original_level)


def _events(events_path: Path) -> list[dict]:
	"""Read JSONL diagnostic events from one test session."""
	return [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]


def test_configure_logging_creates_traceable_llm_jsonl_session(configured_session):
	"""Persistent events include schema, correlation identifiers, and safe structured data."""
	logger = logging.getLogger("willowchess.tests.logging")
	with log_context(game_number=7, secret_token="do-not-record"):
		log_event(
			logger,
			logging.INFO,
			"test.structured_event",
			"Recorded a structured test event.",
			fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
			api_key="also-not-recorded",
		)
	events = _events(configured_session.events_path)
	event = next(item for item in events if item["event"] == "test.structured_event")
	manifest = json.loads(configured_session.manifest_path.read_text(encoding="utf-8"))
	assert manifest["session_id"] == configured_session.session_id
	assert event["schema_version"] == "willowchess.log.v1"
	assert event["session_id"] == configured_session.session_id
	assert event["operation_id"] is not None
	assert event["data"]["api_key"] == "<redacted>"
	assert event["data"]["context"]["secret_token"] == "<redacted>"
	assert event["data"]["fen"].startswith("rnbqkbnr/")


def test_configure_logging_uses_willowchess_home_directory_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
	"""The default trace location is isolated from the working directory and XDG state."""
	root_logger = logging.getLogger()
	original_handlers = root_logger.handlers[:]
	original_level = root_logger.level
	monkeypatch.setenv("HOME", str(tmp_path))
	monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
	monkeypatch.delenv("WILLOWCHESS_LOG_DIR", raising=False)
	session = configure_logging(console_enabled=False)
	try:
		assert session.directory.parent.parent == tmp_path / "WillowChess" / "logs"
	finally:
		for handler in root_logger.handlers[:]:
			if handler not in original_handlers:
				root_logger.removeHandler(handler)
				handler.close()
		root_logger.setLevel(original_level)


def test_traced_operation_records_structured_exception(configured_session):
	"""Failed operations preserve exception type, message, traceback, and timing."""
	logger = logging.getLogger("willowchess.tests.logging")
	with pytest.raises(ValueError, match="broken test operation"):
		with traced_operation(logger, "test.operation", "Running test operation.", input_size=3):
			raise ValueError("broken test operation")
	events = _events(configured_session.events_path)
	failure = next(item for item in events if item["event"] == "test.operation.failed")
	assert failure["operation_id"] is not None
	assert failure["exception"]["type"] == "ValueError"
	assert failure["exception"]["message"] == "broken test operation"
	assert failure["data"]["duration_seconds"] >= 0


def test_standard_library_loggers_are_written_to_jsonl(configured_session):
	"""Existing WillowChess logging calls are persisted without call-site migration."""
	logging.getLogger("willowchess.existing_module").warning("Existing logger warning.")
	events = _events(configured_session.events_path)
	event = next(item for item in events if item["message"] == "Existing logger warning.")
	assert event["event"] == "log.message"
	assert event["level"] == "WARNING"
	assert event["logger"] == "willowchess.existing_module"
