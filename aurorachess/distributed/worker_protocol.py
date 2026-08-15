"""Distributed cluster worker protocols and interfaces for AuroraChess."""

from __future__ import annotations
from typing import Protocol, runtime_checkable, Any, List, Dict

# -------------------------------------------------------------------------
# Worker Protocol Interface
# -------------------------------------------------------------------------

@runtime_checkable
class WorkerProtocol(Protocol):
	"""Interface for self-play workers (local or distributed)."""

	def get_model_version(self) -> int:
		"""Get the current model version loaded by the worker."""
		...

	def update_model(self, checkpoint_path: str) -> None:
		"""Update the worker's model from a checkpoint."""
		...

	def generate_games(self, num_games: int) -> List[Any]:
		"""Generate self-play games."""
		...

# -------------------------------------------------------------------------
# Trainer Protocol Interface
# -------------------------------------------------------------------------

@runtime_checkable
class TrainerProtocol(Protocol):
	"""Interface for the training coordinator."""

	def submit_games(self, games: List[Any]) -> None:
		"""Submit generated games to the trainer."""
		...

	def get_latest_model_path(self) -> str:
		"""Get the path to the latest trained model."""
		...

	def get_training_status(self) -> Dict[str, Any]:
		"""Get the current training status."""
		...

# -------------------------------------------------------------------------
# Local Worker Subsystem
# -------------------------------------------------------------------------

class LocalWorker:
	"""Local in-process implementation of WorkerProtocol."""

	def __init__(self):
		"""Initialise the local worker."""
		self.version = 0
		self.model_path = ""

	def get_model_version(self) -> int:
		"""Get the current model version."""
		return self.version

	def update_model(self, checkpoint_path: str) -> None:
		"""Update the worker's model."""
		self.model_path = checkpoint_path
		self.version += 1

	def generate_games(self, num_games: int) -> List[Any]:
		"""Generate self-play games locally."""
		return []
