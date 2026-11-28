from __future__ import annotations
"""Human-readable, traceable single-file logging for AuroraChess."""

import json
import logging
import os
import re
import sys
import tempfile
import threading
import traceback
import uuid
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Generator, Mapping, Optional

_SCHEMA_VERSION = "aurorachess.log.v2.text"
_DEFAULT_FILE_LEVEL = "INFO"
_DEFAULT_CONSOLE_LEVEL = "INFO"
TRACE = 5
_MAX_VALUE_LENGTH = 4_096
_SENSITIVE_KEY_PATTERN = re.compile(r"(?:api[._-]?key|authori[sz]ation|credential|pass(?:word)?|secret|token)", re.IGNORECASE)
_STANDARD_RECORD_ATTRIBUTES = frozenset(logging.makeLogRecord({}).__dict__)
_SESSION_SEPARATOR = "=" * 80
_EVENT_SEPARATOR = "-" * 80
_session_id: ContextVar[Optional[str]] = ContextVar("aurorachess_log_session_id", default=None)
_operation_id: ContextVar[Optional[str]] = ContextVar("aurorachess_log_operation_id", default=None)
_parent_event_id: ContextVar[Optional[str]] = ContextVar("aurorachess_log_parent_event_id", default=None)
_context_data: ContextVar[dict[str, Any]] = ContextVar("aurorachess_log_context_data", default={})
_event_counter = 0
_event_counter_lock = threading.Lock()

logging.addLevelName(TRACE, "TRACE")


@dataclass(frozen=True)
class LoggingSession:
	"""Details of one persistent AuroraChess diagnostic session."""

	session_id: str
	directory: Path
	log_path: Path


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
	"""Convert diagnostic values into bounded, safe data for the text log."""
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
	"""Build a complete, safe exception payload for persistent diagnostics."""
	payload: dict[str, Any] = {
		"type": error.__class__.__name__,
		"message": str(error),
		"traceback": traceback.format_exception(type(error), error, error.__traceback__),
	}
	for attribute in ("code", "details", "context", "resolution"):
		if hasattr(error, attribute):
			payload[attribute] = _normalise(getattr(error, attribute))
	return payload


def _format_data(value: Any) -> str:
	"""Render normalised data as indented, deterministic plain text."""
	return json.dumps(_normalise(value), ensure_ascii=False, indent=2, sort_keys=True, default=str)


class WillowSessionFormatter(logging.Formatter):
	"""Render standard logging records as verbose blocks in one session file."""

	def format(self, record: logging.LogRecord) -> str:
		"""Format a record without letting diagnostic rendering hide the event."""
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
		event = data.pop("event", "log.message")
		lines = [
			_EVENT_SEPARATOR,
			f"[{_utc_timestamp()}] [{record.levelname}] {event}",
			f"Event ID: {event_id}",
			f"Parent event ID: {_parent_event_id.get() or '<none>'}",
			f"Session ID: {session_id}",
			f"Operation ID: {_operation_id.get() or '<none>'}",
			f"Logger: {record.name}",
			f"Source: {record.pathname}:{record.lineno} in {record.funcName}()",
			f"Process: {record.process} ({record.processName})",
			f"Thread: {record.thread} ({record.threadName})",
			"Message:",
			f"  {record.getMessage()}",
		]
		if data:
			lines.extend(("Data:", _format_data(data)))
		if record.exc_info and record.exc_info[1] is not None:
			exception = _serialise_exception(record.exc_info[1])
			traceback_text = "".join(exception.pop("traceback"))
			lines.extend(("Exception:", _format_data(exception), "Traceback:", traceback_text.rstrip()))
		_parent_event_id.set(event_id)
		return "\n".join(lines)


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
	return Path.home() / "AuroraChess" / "logs"


def _temporary_log_directory() -> Path:
	"""Return the fallback directory when the user state directory is unavailable."""
	return Path(tempfile.gettempdir()) / "aurorachess" / "logs"


def _create_log_path(log_directory: Path, session_id: str) -> Path:
	"""Create the direct log root and return this session's only file path."""
	log_directory.mkdir(parents=True, exist_ok=True)
	return log_directory / f"{session_id}.log"


def _write_session_header(
	log_path: Path,
	*,
	session_id: str,
	file_level: int,
	console_level: int,
	console_enabled: bool,
) -> None:
	"""Write the session metadata header to the only persistent log file."""
	header = [
		_SESSION_SEPARATOR,
		"AuroraChess diagnostic session",
		_SESSION_SEPARATOR,
		f"Schema version: {_SCHEMA_VERSION}",
		f"Session ID: {session_id}",
		f"Started at: {_utc_timestamp()}",
		f"Log file: {log_path}",
		f"Working directory: {Path.cwd()}",
		f"Process ID: {os.getpid()}",
		f"Command: {_format_data(sys.argv)}",
		f"Python: {sys.version}",
		f"Persistent file level: {logging.getLevelName(file_level)}",
		f"Console level: {logging.getLevelName(console_level) if console_enabled else '<disabled>'}",
		_EVENT_SEPARATOR,
	]
	log_path.write_text("\n".join(header) + "\n", encoding="utf-8")


def configure_logging(
	log_directory: str | Path | None = None,
	*,
	file_level: str | int | None = None,
	console_level: str | int | None = None,
	console_enabled: bool = True,
	force: bool = False,
) -> LoggingSession:
	"""Configure one human-readable diagnostic file and optional console output.

	Examples:
		configure_logging("logs", file_level="DEBUG")
	"""
	configured_directory = log_directory or os.environ.get("AURORACHESS_LOG_DIR")
	configured_explicitly = configured_directory is not None
	resolved_directory = Path(configured_directory or _default_log_directory()).expanduser().resolve()
	resolved_file_level = _level(file_level or os.environ.get("AURORACHESS_LOG_LEVEL", _DEFAULT_FILE_LEVEL))
	resolved_console_level = _level(console_level or os.environ.get("AURORACHESS_CONSOLE_LOG_LEVEL", _DEFAULT_CONSOLE_LEVEL))
	session_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S.%fZ}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
	fallback_error: OSError | None = None
	try:
		log_path = _create_log_path(resolved_directory, session_id)
		_write_session_header(
			log_path,
			session_id=session_id,
			file_level=resolved_file_level,
			console_level=resolved_console_level,
			console_enabled=console_enabled,
		)
	except OSError as error:
		if configured_explicitly:
			raise
		fallback_error = error
		resolved_directory = _temporary_log_directory().resolve()
		log_path = _create_log_path(resolved_directory, session_id)
		_write_session_header(
			log_path,
			session_id=session_id,
			file_level=resolved_file_level,
			console_level=resolved_console_level,
			console_enabled=console_enabled,
		)
	root_logger = logging.getLogger()
	if force:
		for handler in root_logger.handlers[:]:
			root_logger.removeHandler(handler)
			handler.close()
	root_logger.setLevel(TRACE)
	file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
	file_handler.setLevel(resolved_file_level)
	file_handler.setFormatter(WillowSessionFormatter())
	root_logger.addHandler(file_handler)
	if console_enabled:
		console_handler = logging.StreamHandler()
		console_handler.setLevel(resolved_console_level)
		console_handler.addFilter(lambda record: not getattr(record, "file_only", False))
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
		"Human-readable logging session initialised.",
		extra={
			"event": "logging.session_started",
			"log_path": log_path,
			"file_level": logging.getLevelName(resolved_file_level),
			"console_level": logging.getLevelName(resolved_console_level) if console_enabled else None,
		},
	)
	return LoggingSession(session_id, resolved_directory, log_path)


def log_event(
	logger: logging.Logger,
	level: int,
	event: str,
	message: str,
	*,
	exc_info: bool = False,
	**data: Any,
) -> None:
	"""Record a named event with explicit supporting data.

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
