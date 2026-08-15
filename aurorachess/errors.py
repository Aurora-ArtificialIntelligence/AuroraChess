"""Centralised error handling and diagnostic code system for AuroraChess."""

from __future__ import annotations
from typing import Any, Dict, Optional

class AuroraChessError(Exception):
	"""Base exception class for all AuroraChess errors.

	Attributes:
		code: The error code identifier (e.g. 'ERR-CFG-001').
		message: Concise summary of what failed.
		details: Verbose explanation of why the failure occurred.
		context: Key-value mapping of operational parameters at failure time.
		resolution: Actionable steps to resolve or troubleshoot the error.
	"""

	code: str = "ERR-SYS-000"
	message: str = "An internal error occurred in AuroraChess."

	def __init__(
		self,
		message: Optional[str] = None,
		*,
		code: Optional[str] = None,
		details: Optional[str] = None,
		context: Optional[Dict[str, Any]] = None,
		resolution: Optional[str] = None,
	) -> None:
		if code is not None:
			self.code = code
		if message is not None:
			self.message = message
		self.details = details or ""
		self.context = context or {}
		self.resolution = resolution or ""
		formatted_msg = self.format_error()
		super().__init__(formatted_msg)

	def format_error(self) -> str:
		"""Format the error into a readable, detailed diagnostic card."""
		lines = [f"[{self.code}] {self.__class__.__name__}: {self.message}"]
		if self.details:
			lines.append(f"  ├─ Details: {self.details}")
		if self.context:
			ctx_str = ", ".join(f"{k}={v!r}" for k, v in self.context.items())
			lines.append(f"  ├─ Context: {ctx_str}")
		if self.resolution:
			lines.append(f"  └─ Resolution: {self.resolution}")
		elif len(lines) > 1:
			lines[-1] = lines[-1].replace("  ├─", "  └─", 1)
		return "\n".join(lines)

# -------------------------------------------------------------------------
# Specialized Exception Hierarchy (with multi-inheritance for compatibility)
# -------------------------------------------------------------------------

class ConfigError(AuroraChessError, ValueError):
	"""Raised when configuration validation fails or config files cannot be loaded."""

	code = "ERR-CFG-001"
	message = "Invalid configuration parameter or file structure."

class DeviceError(AuroraChessError, RuntimeError):
	"""Raised when hardware/device selection or configuration fails."""

	code = "ERR-DEV-001"
	message = "Hardware device allocation or configuration failure."

class BoardEnvironmentError(AuroraChessError, ValueError):
	"""Raised when board operations, move encoding, or decoding fail."""

	code = "ERR-ENV-001"
	message = "Board environment or move encoding/decoding failure."

class ModelError(AuroraChessError, RuntimeError):
	"""Raised when neural network architecture, forward pass, or tensor dimensions fail."""

	code = "ERR-MDL-001"
	message = "Neural network architecture or inference failure."

class MCTSError(AuroraChessError, RuntimeError):
	"""Raised when Monte Carlo Tree Search execution encounters an invalid state."""

	code = "ERR-MCT-001"
	message = "Monte Carlo Tree Search search failure."

class ReplayBufferError(AuroraChessError, RuntimeError):
	"""Raised when replay buffer capacity, sampling, or persistence fails."""

	code = "ERR-BUF-001"
	message = "Replay buffer operational failure."

class CheckpointError(AuroraChessError, RuntimeError):
	"""Raised when model checkpoint saving, loading, or promotion fails."""

	code = "ERR-CKP-001"
	message = "Model checkpoint operation failure."

class CheckpointNotFoundError(CheckpointError, FileNotFoundError):
	"""Raised specifically when a requested checkpoint generation file is missing."""

	code = "ERR-CKP-002"
	message = "Requested model checkpoint file was not found."

class CheckpointKeyError(CheckpointError, KeyError):
	"""Raised when a checkpoint file lacks mandatory state dictionary keys."""

	code = "ERR-CKP-004"
	message = "Checkpoint state dictionary is missing required keys."

class TrainingError(AuroraChessError, RuntimeError):
	"""Raised when model training or optimisation fails."""

	code = "ERR-TRN-001"
	message = "Neural network training process failure."

class InferenceError(AuroraChessError, RuntimeError):
	"""Raised when inference engine initialisation or board evaluation fails."""

	code = "ERR-INF-001"
	message = "Inference engine operation failure."

class EvaluationError(AuroraChessError, RuntimeError):
	"""Raised when model evaluation, promotion match, or Elo benchmarking fails."""

	code = "ERR-EVL-001"
	message = "Model evaluation or benchmarking failure."

class DistributedError(AuroraChessError, RuntimeError):
	"""Raised when distributed training protocol or worker communication fails."""

	code = "ERR-DIS-001"
	message = "Distributed protocol communication failure."

class CLIError(AuroraChessError, ValueError):
	"""Raised when CLI argument parsing or GUI interaction encounters invalid input."""

	code = "ERR-CLI-001"
	message = "Command-line interface or GUI interaction failure."
