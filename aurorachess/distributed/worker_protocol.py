"""Distributed cluster worker protocols and interfaces for AuroraChess."""

from __future__ import annotations
from pathlib import Path
from typing import Protocol, runtime_checkable, Any, List, Dict, Callable, Optional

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

	def __init__(
		self,
		game_generator: Optional[Callable[[int], List[Any]]] = None,
		model_updater: Optional[Callable[[str], None]] = None,
	):
		"""Initialise the local worker."""
		self.version = 0
		self.model_path = ""
		self._game_generator = game_generator
		self._model_updater = model_updater

	def get_model_version(self) -> int:
		"""Get the current model version."""
		return self.version

	def update_model(self, checkpoint_path: str) -> None:
		"""Update the worker's model."""
		path = Path(checkpoint_path).expanduser()
		if not path.is_file():
			from aurorachess.errors import DistributedError
			raise DistributedError(
				message="Local worker received a missing model checkpoint.",
				code="ERR-DIS-001",
				details=f"Checkpoint '{path}' does not exist.",
				context={"checkpoint_path": str(path)},
				resolution="Publish a complete checkpoint before asking workers to update.",
			)
		if self._model_updater is not None:
			self._model_updater(str(path))
		self.model_path = str(path)
		self.version += 1

	def generate_games(self, num_games: int) -> List[Any]:
		"""Generate self-play games locally."""
		if num_games < 0:
			raise ValueError("num_games must be non-negative.")
		if self._game_generator is None:
			from aurorachess.errors import DistributedError
			raise DistributedError(
				message="Local worker has no self-play generator attached.",
				code="ERR-DIS-003",
				details="LocalWorker was constructed without a game_generator callback.",
				resolution="Attach SelfPlayWorker.generate_games or another WorkerProtocol-compatible generator.",
			)
		return self._game_generator(num_games)
