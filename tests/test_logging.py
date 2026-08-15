from __future__ import annotations
"""Tests for persistent human-readable AuroraChess diagnostic logging."""

import logging
from pathlib import Path

import pytest

from aurorachess.logging import TRACE, configure_logging, log_context, log_event, traced_operation


@pytest.fixture
def configured_session(tmp_path: Path):
	"""Create an isolated log session and clean its handlers after each test."""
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


def _log_text(log_path: Path) -> str:
	"""Read the complete human-readable trace from one session."""
	return log_path.read_text(encoding="utf-8")


def test_configure_logging_creates_one_verbose_human_readable_session_file(configured_session):
	"""One file contains metadata, correlated events, readable data, and redaction."""
	logger = logging.getLogger("aurorachess.tests.logging")
	with log_context(game_number=7, secret_token="do-not-record"):
		log_event(
			logger,
			logging.INFO,
			"test.structured_event",
			"Recorded a structured test event.",
			fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
			api_key="also-not-recorded",
		)
	assert configured_session.log_path == configured_session.directory / f"{configured_session.session_id}.log"
	assert list(configured_session.directory.iterdir()) == [configured_session.log_path]
	log_text = _log_text(configured_session.log_path)
	assert "AuroraChess diagnostic session" in log_text
	assert f"Session ID: {configured_session.session_id}" in log_text
	assert "[INFO] test.structured_event" in log_text
	assert "Operation ID: " in log_text
	assert "Message:\n  Recorded a structured test event." in log_text
	assert '"api_key": "<redacted>"' in log_text
	assert '"secret_token": "<redacted>"' in log_text
	assert "rnbqkbnr/" in log_text


def test_configure_logging_uses_aurorachess_log_root_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
	"""The default trace location is directly under the AuroraChess log root."""
	root_logger = logging.getLogger()
	original_handlers = root_logger.handlers[:]
	original_level = root_logger.level
	monkeypatch.setenv("HOME", str(tmp_path))
	monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
	monkeypatch.delenv("AURORACHESS_LOG_DIR", raising=False)
	session = configure_logging(console_enabled=False)
	try:
		assert session.directory == tmp_path / "AuroraChess" / "logs"
		assert session.log_path.parent == session.directory
		assert session.log_path.suffix == ".log"
	finally:
		for handler in root_logger.handlers[:]:
			if handler not in original_handlers:
				root_logger.removeHandler(handler)
				handler.close()
		root_logger.setLevel(original_level)


def test_traced_operation_records_verbose_exception_traceback(configured_session):
	"""Failed operations preserve failure metadata and their complete traceback."""
	logger = logging.getLogger("aurorachess.tests.logging")
	with pytest.raises(ValueError, match="broken test operation"):
		with traced_operation(logger, "test.operation", "Running test operation.", input_size=3):
			raise ValueError("broken test operation")
	log_text = _log_text(configured_session.log_path)
	assert "[ERROR] test.operation.failed" in log_text
	assert '"type": "ValueError"' in log_text
	assert '"message": "broken test operation"' in log_text
	assert "Traceback:" in log_text
	assert "ValueError: broken test operation" in log_text
	assert '"duration_seconds": ' in log_text


def test_standard_library_loggers_are_written_to_the_session_file(configured_session):
	"""Existing AuroraChess logging calls are persisted without call-site migration."""
	logging.getLogger("aurorachess.existing_module").warning("Existing logger warning.")
	log_text = _log_text(configured_session.log_path)
	assert "[WARNING] log.message" in log_text
	assert "Logger: aurorachess.existing_module" in log_text
	assert "Message:\n  Existing logger warning." in log_text


def test_trace_events_are_opt_in_below_the_default_debug_file_level(configured_session):
	"""Leaf-level traces do not make normal diagnostic sessions unmanageably large."""
	logger = logging.getLogger("aurorachess.tests.logging")
	log_event(logger, TRACE, "test.leaf_trace", "Recorded leaf-level trace event.")
	assert "[TRACE] test.leaf_trace" not in _log_text(configured_session.log_path)


def test_trace_file_level_records_leaf_events_when_explicitly_requested(tmp_path: Path):
	"""Explicit TRACE diagnostics retain complete per-leaf records for investigations."""
	root_logger = logging.getLogger()
	original_handlers = root_logger.handlers[:]
	original_level = root_logger.level
	session = configure_logging(tmp_path, file_level="TRACE", console_enabled=False)
	try:
		log_event(logging.getLogger("aurorachess.tests.logging"), TRACE, "test.leaf_trace", "Recorded leaf-level trace event.")
		assert "[TRACE] test.leaf_trace" in _log_text(session.log_path)
	finally:
		for handler in root_logger.handlers[:]:
			if handler not in original_handlers:
				root_logger.removeHandler(handler)
				handler.close()
		root_logger.setLevel(original_level)
