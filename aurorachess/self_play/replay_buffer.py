"""Experience replay buffer for storing self-play training samples in AuroraChess."""

from __future__ import annotations
import os
import random
import logging
import torch
from typing import Optional
from collections import deque
from aurorachess.self_play.worker import GameRecord, TrainingSample
from aurorachess.score import value_to_centipawns

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Replay Buffer Class
# -------------------------------------------------------------------------

class ReplayBuffer:
	"""Experience replay buffer for storing self-play games."""

	def __init__(self, capacity: int, min_buffer_size: int = 2000, persist_dir: Optional[str] = None):
		"""Initialise the replay buffer."""
		if capacity <= 0 or min_buffer_size < 0:
			from aurorachess.errors import ReplayBufferError
			raise ReplayBufferError(
				message="Invalid replay buffer capacity or minimum size.",
				code="ERR-BUF-002",
				details=f"capacity={capacity} and min_buffer_size={min_buffer_size} must be non-negative and usable.",
				context={"capacity": capacity, "min_buffer_size": min_buffer_size},
				resolution="Use a positive capacity and a non-negative minimum size.",
			)
		self._capacity = capacity
		self._min_buffer_size = min_buffer_size
		self._buffer: deque[TrainingSample] = deque(maxlen=capacity)
		self._persist_dir = persist_dir
		if self._persist_dir:
			try:
				os.makedirs(self._persist_dir, exist_ok=True)
			except OSError:
				self._persist_dir = None
		self._is_dirty = True
		self._flat_boards: Optional[torch.Tensor] = None
		self._flat_policies: Optional[torch.Tensor] = None
		self._flat_values: Optional[torch.Tensor] = None

	def add_game(self, game_record: GameRecord) -> None:
		"""Add all training samples from a game to the buffer."""
		self.add_samples(game_record.samples)

	def add_samples(self, samples: list[TrainingSample]) -> None:
		"""Add training samples directly."""
		self._buffer.extend(samples)
		self._is_dirty = True

	def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		"""Sample a random batch from the buffer."""
		if batch_size <= 0:
			from aurorachess.errors import ReplayBufferError
			raise ReplayBufferError(
				message="Replay buffer batch size must be positive.",
				code="ERR-BUF-002",
				details=f"Received batch_size={batch_size}.",
				context={"batch_size": batch_size},
				resolution="Request at least one sample per mini-batch.",
			)
		size = len(self._buffer)
		if size == 0:
			from aurorachess.errors import ReplayBufferError
			raise ReplayBufferError(
				message="Cannot sample mini-batch from an empty replay buffer.",
				code="ERR-BUF-002",
				details="ReplayBuffer size is 0. Training cannot proceed without self-play samples.",
				context={"buffer_size": 0, "min_buffer_size": self._min_buffer_size},
				resolution="Generate self-play games to populate the buffer before calling sample().",
			)
		actual_batch_size = min(batch_size, size)
		if self._is_dirty or self._flat_boards is None:
			buffer_list = list(self._buffer)
			boards = torch.stack([sample.board_tensor for sample in buffer_list])
			policies = torch.stack([sample.policy_target for sample in buffer_list])
			values = torch.tensor([sample.value_target for sample in buffer_list], dtype=torch.float32)
			if torch.cuda.is_available():
				try:
					boards = boards.pin_memory()
					policies = policies.pin_memory()
					values = values.pin_memory()
				except Exception:
					pass
			self._flat_boards = boards
			self._flat_policies = policies
			self._flat_values = values
			self._is_dirty = False
		indices = torch.randint(0, size, (actual_batch_size,))
		return (
			self._flat_boards[indices],
			self._flat_policies[indices],
			self._flat_values[indices]
		)

	def save(self, path: Optional[str] = None) -> None:
		"""Persist the buffer to disk for crash recovery."""
		if not path and not self._persist_dir:
			return
		save_path = path or os.path.join(self._persist_dir, "replay_buffer.pt")
		temp_path = save_path + ".tmp"
		os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
		torch.save({"format_version": 2, "samples": list(self._buffer)}, temp_path)
		os.replace(temp_path, save_path)

	def load(self, path: Optional[str] = None) -> bool:
		"""Load buffer from disk."""
		if not path and not self._persist_dir:
			return False
		load_path = path or os.path.join(self._persist_dir, "replay_buffer.pt")
		if not os.path.exists(load_path):
			return False
		try:
			stored = torch.load(load_path, weights_only=False)
			is_legacy = isinstance(stored, (list, tuple))
			items = stored if is_legacy else stored.get("samples") if isinstance(stored, dict) else None
			if not isinstance(items, (list, tuple)) or not all(isinstance(item, TrainingSample) for item in items):
				raise TypeError("Replay buffer file does not contain TrainingSample records.")
			if is_legacy:
				for sample in items:
					sample.value_target = value_to_centipawns(sample.value_target)
				logger.info("Migrated %d replay-buffer labels from bounded values to centipawns.", len(items))
			self._buffer = deque(items, maxlen=self._capacity)
			self._is_dirty = True
			return True
		except Exception as e:
			logger.error("[ERR-BUF-001] ReplayBufferLoadError: Failed to load replay buffer from %s: %s", load_path, e)
			return False

	@property
	def min_buffer_size(self) -> int:
		"""Get the minimum buffer size threshold."""
		return self._min_buffer_size

	@property
	def capacity(self) -> int:
		"""Get the maximum capacity of the buffer."""
		return self._capacity

	@property
	def size(self) -> int:
		"""Get the current number of samples in the buffer."""
		return len(self._buffer)

	@property
	def is_ready(self) -> bool:
		"""Check whether the buffer has enough samples for training."""
		return self.size >= self._min_buffer_size
