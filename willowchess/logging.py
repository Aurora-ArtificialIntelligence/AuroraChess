from __future__ import annotations
"""Structured, traceable JSONL logging for WillowChess."""

import json
import logging
import os
import re
import sys
import threading
import tempfile
import traceback
import uuid
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Generator, Mapping, Optional

_SCHEMA_VERSION = "willowchess.log.v1"
_DEFAULT_FILE_LEVEL = "DEBUG"
_DEFAULT_CONSOLE_LEVEL = "INFO"
_MAX_VALUE_LENGTH = 4_096
_SENSITIVE_KEY_PATTERN = re.compile(r"(?:api[._-]?key|authori[sz]ation|credential|pass(?:word)?|secret|token)", re.IGNORECASE)
_STANDARD_RECORD_ATTRIBUTES = frozenset(logging.makeLogRecord({}).__dict__)
_session_id: ContextVar[Optional[str]] = ContextVar("willowchess_log_session_id", default=None)
_operation_id: ContextVar[Optional[str]] = ContextVar("willowchess_log_operation_id", default=None)
_parent_event_id: ContextVar[Optional[str]] = ContextVar("willowchess_log_parent_event_id", default=None)
_context_data: ContextVar[dict[str, Any]] = ContextVar("willowchess_log_context_data", default={})
_event_counter = 0
_event_counter_lock = threading.Lock()


@dataclass(frozen=True)
class LoggingSession:
	"""Details of one persistent WillowChess diagnostic session."""

	session_id: str
	directory: Path
	events_path: Path
	manifest_path: Path


def _utc_timestamp() -> str:
	"""Return a timezone-aware, sortable timestamp for an event."""
	return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _next_event_id(session_id: str) -> str:
	"""Return a monotonically increasing event identifier within this process."""
	global _event_counter
	with _event_counter_lock:
		_event_counter += 1
		return f"{session_id}:{_event_counter:012d}"


def _normalise(value: Any, *, depth: int = 0) -> Any:
	"""Convert diagnostic values into bounded, JSON-safe data."""
	if depth >= 6:
		return "<maximum nesting depth reached>"
	if value is None or isinstance(value, (bool, int, float, str)):
		return value if not isinstance(value, str) or len(value) <= _MAX_VALUE_LENGTH else value[:_MAX_VALUE_LENGTH] + "...<truncated>"
	if isinstance(value, Path):
		return str(value)
	if isinstance(value, bytes):
		return f"<bytes length={len(value)}>"
	if isinstance(value, Mapping):
		return {
			str(key): "<redacted>" if _SENSITIVE_KEY_PATTERN.search(str(key)) else _normalise(item, depth=depth + 1)
			for key, item in value.items()
		}
	if isinstance(value, (list, tuple, set, frozenset)):
		items = list(value)
		result = [_normalise(item, depth=depth + 1) for item in items[:100]]
		if len(items) > 100:
			result.append(f"<truncated {len(items) - 100} items>")
		return result
	if hasattr(value, "tolist"):
		try:
			return _normalise(value.tolist(), depth=depth + 1)
		except (AttributeError, TypeError, ValueError):
			pass
	return str(value)[:_MAX_VALUE_LENGTH]


def _serialise_exception(error: BaseException) -> dict[str, Any]:
	"""Build a structured exception payload, including WillowChess diagnostics."""
	payload: dict[str, Any] = {
		"type": error.__class__.__name__,
		"message": str(error),
		"traceback": traceback.format_exception(type(error), error, error.__traceback__),
	}
	for attribute in ("code", "details", "context", "resolution"):
		if hasattr(error, attribute):
			payload[attribute] = _normalise(getattr(error, attribute))
	return payload


class LLMJsonFormatter(logging.Formatter):
	"""Render each log record as an independent, LLM-readable JSON object."""

	def format(self, record: logging.LogRecord) -> str:
		"""Format a record without allowing serialisation failures to hide diagnostics."""
		session_id = _session_id.get() or "unconfigured"
		event_id = _next_event_id(session_id)
		data = {
			key: "<redacted>" if _SENSITIVE_KEY_PATTERN.search(key) else _normalise(value)
			for key, value in record.__dict__.items()
			if key not in _STANDARD_RECORD_ATTRIBUTES and not key.startswith("_")
		}
		context_data = _normalise(_context_data.get())
		if context_data:
			data = {"context": context_data, **data}
		payload: dict[str, Any] = {
			"schema_version": _SCHEMA_VERSION,
			"event_id": event_id,
			"parent_event_id": _parent_event_id.get(),
			"session_id": session_id,
			"operation_id": _operation_id.get(),
			"timestamp": _utc_timestamp(),
			"level": record.levelname,
			"event": data.pop("event", "log.message"),
			"message": record.getMessage(),
			"logger": record.name,
			"source": {"file": record.pathname, "line": record.lineno, "function": record.funcName},
			"process": {"id": record.process, "name": record.processName},
			"thread": {"id": record.thread, "name": record.threadName},
			"data": data,
		}
		if record.exc_info:
			payload["exception"] = _serialise_exception(record.exc_info[1])
		_parent_event_id.set(event_id)
		try:
			return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
		except (TypeError, ValueError) as error:
			return json.dumps({"schema_version": _SCHEMA_VERSION, "event": "logging.serialisation_failed", "message": str(error)})


def _level(value: str | int) -> int:
	"""Resolve a configured logging level, rejecting unknown names clearly."""
	if isinstance(value, int):
		return value
	level = logging.getLevelName(value.upper())
	if not isinstance(level, int):
		raise ValueError(f"Unknown logging level: {value!r}")
	return level


def _default_log_directory() -> Path:
	"""Return the user-specific default directory for persistent diagnostics."""
	return Path.home() / "WillowChess" / "logs"


def _temporary_log_directory() -> Path:
	"""Return the fallback directory when the user state directory is unavailable."""
	return Path(tempfile.gettempdir()) / "willowchess" / "logs"


def _session_directory(log_directory: Path, session_id: str) -> Path:
	"""Create and return the session-scoped directory used for persistent traces."""
	directory = log_directory / "sessions" / session_id
	directory.mkdir(parents=True, exist_ok=False)
	return directory


def configure_logging(
	log_directory: str | Path | None = None,
	*,
	file_level: str | int | None = None,
	console_level: str | int | None = None,
	console_enabled: bool = True,
	force: bool = False,
) -> LoggingSession:
	"""Configure a new JSONL diagnostic session and optional human console output.

	Examples:
		configure_logging("logs", file_level="DEBUG")
	"""
	configured_directory = log_directory or os.environ.get("WILLOWCHESS_LOG_DIR")
	configured_explicitly = configured_directory is not None
	resolved_directory = Path(configured_directory or _default_log_directory()).expanduser().resolve()
	resolved_file_level = _level(file_level or os.environ.get("WILLOWCHESS_LOG_LEVEL", _DEFAULT_FILE_LEVEL))
	resolved_console_level = _level(console_level or os.environ.get("WILLOWCHESS_CONSOLE_LOG_LEVEL", _DEFAULT_CONSOLE_LEVEL))
	session_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S.%fZ}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
	fallback_error: OSError | None = None
	try:
		session_directory = _session_directory(resolved_directory, session_id)
	except OSError as error:
		if configured_explicitly:
			raise
		fallback_error = error
		resolved_directory = _temporary_log_directory().resolve()
		session_directory = _session_directory(resolved_directory, session_id)
	events_path = session_directory / "events.jsonl"
	manifest_path = session_directory / "session.json"
	manifest = {
		"schema_version": _SCHEMA_VERSION,
		"session_id": session_id,
		"started_at": _utc_timestamp(),
		"events_path": str(events_path),
		"cwd": str(Path.cwd()),
		"process_id": os.getpid(),
		"command": sys.argv,
		"python": sys.version,
	}
	manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
	root_logger = logging.getLogger()
	if force:
		for handler in root_logger.handlers[:]:
			root_logger.removeHandler(handler)
			handler.close()
	root_logger.setLevel(logging.DEBUG)
	file_handler = logging.FileHandler(events_path, mode="a", encoding="utf-8")
	file_handler.setLevel(resolved_file_level)
	file_handler.setFormatter(LLMJsonFormatter())
	root_logger.addHandler(file_handler)
	if console_enabled:
		console_handler = logging.StreamHandler()
		console_handler.setLevel(resolved_console_level)
		console_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
		root_logger.addHandler(console_handler)
	_session_id.set(session_id)
	_parent_event_id.set(None)
	if fallback_error is not None:
		logging.getLogger(__name__).warning(
			"User state directory was unavailable; persistent diagnostics are using the temporary directory.",
			extra={
				"event": "logging.default_directory_unavailable",
				"requested_directory": _default_log_directory(),
				"fallback_directory": resolved_directory,
				"error": str(fallback_error),
			},
		)
	logging.getLogger(__name__).info(
		"Structured logging session initialised.",
		extra={
			"event": "logging.session_started",
			"events_path": events_path,
			"manifest_path": manifest_path,
			"file_level": logging.getLevelName(resolved_file_level),
			"console_level": logging.getLevelName(resolved_console_level) if console_enabled else None,
		},
	)
	return LoggingSession(session_id, session_directory, events_path, manifest_path)


def log_event(
	logger: logging.Logger,
	level: int,
	event: str,
	message: str,
	*,
	exc_info: bool = False,
	**data: Any,
) -> None:
	"""Record a named event with explicit machine-readable supporting data.

	Examples:
		log_event(logger, logging.INFO, "mcts.search_started", "Starting MCTS search.", depth=12)
	"""
	logger.log(level, message, extra={"event": event, **data}, exc_info=exc_info, stacklevel=2)


@contextmanager
def log_context(**data: Any) -> Generator[None, None, None]:
	"""Temporarily attach correlation data to a logical logging operation.

	Examples:
		with log_context(game_number=4, variant="standard"):
			logger.info("Generating self-play game.")
	"""
	operation_token = _operation_id.set(str(data.pop("operation_id", _operation_id.get() or uuid.uuid4().hex)))
	context_token = _context_data.set({**_context_data.get(), **data})
	try:
		yield
	finally:
		_context_data.reset(context_token)
		_operation_id.reset(operation_token)


@contextmanager
def traced_operation(logger: logging.Logger, event: str, message: str, **data: Any) -> Generator[str, None, None]:
	"""Log the start, completion, duration, and failure of a logical operation.

	Examples:
		with traced_operation(logger, "training.generation", "Running generation.", generation=3):
			run_generation()
	"""
	operation_id = uuid.uuid4().hex
	operation_token: Token[Optional[str]] = _operation_id.set(operation_id)
	start = perf_counter()
	log_event(logger, logging.DEBUG, f"{event}.started", message, **data)
	try:
		yield operation_id
	except Exception:
		log_event(
			logger,
			logging.ERROR,
			f"{event}.failed",
			f"{message} Failed.",
			duration_seconds=round(perf_counter() - start, 6),
			**data,
			exc_info=True,
		)
		raise
	else:
		log_event(
			logger,
			logging.DEBUG,
			f"{event}.completed",
			f"{message} Completed.",
			duration_seconds=round(perf_counter() - start, 6),
			**data,
		)
	finally:
		_operation_id.reset(operation_token)
