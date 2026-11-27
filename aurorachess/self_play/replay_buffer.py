from __future__ import annotations
"""Versioned experience replay storage for AuroraChess self-play samples."""

import os
import math
import torch
import logging
from typing import TYPE_CHECKING, Any, Optional, Sequence, cast
from dataclasses import fields, dataclass
from collections import deque
from aurorachess.errors import ReplayBufferError
from aurorachess.score import centipawns_to_value
from aurorachess.schema import (
	ACTION_CODEC_ID,
	POSITION_ENCODING_ID,
	REPLAY_SCHEMA_VERSION,
	VALUE_SEMANTICS_ID,
	LEGACY_POSITION_ENCODING_ID,
)

if TYPE_CHECKING:
	from aurorachess.self_play.worker import GameRecord, TrainingSample

logger = logging.getLogger(__name__)

_STRUCTURED_STORAGE = "encoded_position"
_LEGACY_TENSOR_STORAGE = "legacy_tensor"
_ENCODED_TENSOR_FIELDS = (
	"square_pieces",
	"square_promoted",
	"square_castling",
	"square_en_passant",
	"pocket_counts",
	"checks_remaining",
	"history_from",
	"history_to",
	"history_piece",
	"history_captured",
	"history_promotion",
	"history_flags",
	"history_valid",
)
_ENCODED_INTEGER_FIELDS = (
	"variant_id",
	"side_to_move",
	"halfmove_clock",
	"fullmove_number",
	"repetition_count",
)
_ENCODED_BOOLEAN_FIELDS = (
	"can_claim_threefold",
	"can_claim_fifty_moves",
)
_ENCODED_STRING_FIELDS = ("encoding_version",)
_ENCODED_BOOLEAN_TENSOR_FIELDS = ("history_valid",)
_ENCODED_FIELDS = (
	"square_pieces",
	"square_promoted",
	"square_castling",
	"square_en_passant",
	"variant_id",
	"side_to_move",
	"halfmove_clock",
	"fullmove_number",
	"repetition_count",
	"can_claim_threefold",
	"can_claim_fifty_moves",
	"pocket_counts",
	"checks_remaining",
	"history_from",
	"history_to",
	"history_piece",
	"history_captured",
	"history_promotion",
	"history_flags",
	"history_valid",
	"encoding_version",
)
_INTEGER_DTYPES = {
	torch.uint8,
	torch.int8,
	torch.int16,
	torch.int32,
	torch.int64,
}

# -------------------------------------------------------------------------
# Lazy Persistence Types
# -------------------------------------------------------------------------

def _training_sample_type() -> type[TrainingSample]:
	"""Return the public sample class without importing worker code eagerly."""
	from aurorachess.self_play.worker import TrainingSample
	return cast(type[TrainingSample], TrainingSample)

def _encoded_position_types() -> tuple[type[Any], type[Any]]:
	"""Return structured position types without imposing an eager dependency."""
	from aurorachess.environment.encoding import EncodedPosition, EncodedPositionBatch
	return EncodedPosition, EncodedPositionBatch

# -------------------------------------------------------------------------
# Replay Buffer Class
# -------------------------------------------------------------------------

@dataclass(frozen=True)
class _SparseSample:
	"""Compact internal policy row with a dense public compatibility view."""

	board_tensor: Any
	indices: torch.Tensor
	probabilities: torch.Tensor
	action_size: int
	value_target: float

	@property
	def policy_target(self) -> torch.Tensor:
		"""Densify one selected row."""
		policy = torch.zeros(self.action_size, dtype=self.probabilities.dtype)
		policy[self.indices] = self.probabilities
		return policy

	@classmethod
	def compact(cls, sample: TrainingSample | _SparseSample) -> _SparseSample:
		"""Copy policy data into bounded sparse storage."""
		if isinstance(sample, cls):
			return sample
		policy = sample.policy_target.detach().cpu()
		indices = policy.nonzero(as_tuple=True)[0]
		return cls(sample.board_tensor, indices, policy[indices].clone(), policy.numel(), sample.value_target)

class ReplayBuffer:
	"""Experience replay buffer with safe versioned tensor persistence."""

	def __init__(
		self,
		capacity: int,
		min_buffer_size: int = 2000,
		persist_dir: Optional[str] = None,
		expected_variant_id: Optional[int] = None,
	):
		"""Initialise the replay buffer."""
		if capacity <= 0 or min_buffer_size < 0:
			raise ReplayBufferError(
				message="Invalid replay buffer capacity or minimum size.",
				code="ERR-BUF-002",
				details=f"capacity={capacity} and min_buffer_size={min_buffer_size} must be non-negative and usable.",
				context={"capacity": capacity, "min_buffer_size": min_buffer_size},
				resolution="Use a positive capacity and a non-negative minimum size.",
			)
		self._capacity = capacity
		self._min_buffer_size = min_buffer_size
		self._expected_variant_id = expected_variant_id
		self._buffer: deque[_SparseSample] = deque(maxlen=capacity)
		self._persist_dir = persist_dir
		if self._persist_dir:
			try:
				os.makedirs(self._persist_dir, exist_ok=True)
			except OSError:
				self._persist_dir = None
		self.rules_version = "aurora.rules.2026-09-09"
		self._is_dirty = True
		self._flat_boards: Optional[Any] = None
		self._flat_policies: Optional[torch.Tensor] = None
		self._flat_values: Optional[torch.Tensor] = None

	def add_game(self, game_record: GameRecord) -> None:
		"""Add all training samples from a game to the buffer."""
		self.add_samples(game_record.samples)

	def add_samples(self, samples: list[TrainingSample]) -> None:
		"""Add compatible bounded-outcome training samples directly."""
		items = list(samples)
		self._validate_samples(items, compare_existing=True)
		self._buffer.extend(_SparseSample.compact(sample) for sample in items)
		self._is_dirty = True

	def sample(self, batch_size: int) -> tuple[Any, torch.Tensor, torch.Tensor]:
		"""Sample a random batch, retaining the active position representation."""
		if batch_size <= 0:
			raise ReplayBufferError(
				message="Replay buffer batch size must be positive.",
				code="ERR-BUF-002",
				details=f"Received batch_size={batch_size}.",
				context={"batch_size": batch_size},
				resolution="Request at least one sample per mini-batch.",
			)
		size = len(self._buffer)
		if size == 0:
			raise ReplayBufferError(
				message="Cannot sample mini-batch from an empty replay buffer.",
				code="ERR-BUF-002",
				details="ReplayBuffer size is 0. Training cannot proceed without self-play samples.",
				context={"buffer_size": 0, "min_buffer_size": self._min_buffer_size},
				resolution="Generate self-play games to populate the buffer before calling sample().",
			)
		actual_batch_size = min(batch_size, size)
		if self._is_dirty:
			self._sample_index = tuple(self._buffer)
			self._is_dirty = False
		indices = torch.randint(0, size, (actual_batch_size,))
		selected = [self._sample_index[index] for index in indices.tolist()]
		return self._stack_boards(selected), torch.stack([sample.policy_target for sample in selected]), torch.tensor([sample.value_target for sample in selected], dtype=torch.float32)

	@property
	def policy_storage_bytes(self) -> int:
		"""Return resident sparse policy tensor bytes, excluding Python containers."""
		return sum(item.indices.numel() * item.indices.element_size() + item.probabilities.numel() * item.probabilities.element_size() for item in self._buffer)

	@property
	def samples(self) -> tuple[TrainingSample, ...]:
		"""Return an immutable snapshot for validated shard merging."""
		sample_type = _training_sample_type()
		return tuple(sample_type(item.board_tensor, item.policy_target, item.value_target) for item in self._buffer)

	def save(self, path: Optional[str] = None) -> None:
		"""Persist a schema-v4 tensor-only replay file atomically."""
		if not path and not self._persist_dir:
			return
		persist_dir = cast(str, self._persist_dir)
		save_path = path or os.path.join(persist_dir, "replay_buffer.pt")
		temp_path = save_path + ".tmp"
		os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
		payload = self._serialise_v3(list(self._buffer))
		torch.save(payload, temp_path)
		os.replace(temp_path, save_path)

	def load(self, path: Optional[str] = None) -> bool:
		"""Load schema-v4 data or explicitly migrate a recognised old format."""
		if not path and not self._persist_dir:
			return False
		persist_dir = cast(str, self._persist_dir)
		load_path = path or os.path.join(persist_dir, "replay_buffer.pt")
		if not os.path.exists(load_path):
			return False
		try:
			stored = self._load_weights_only(load_path)
			items = self._decode_stored(stored)
			self.rules_version = stored.get("rules_version", "unverified") if isinstance(stored, dict) else "unverified"
			self._buffer = deque((_SparseSample.compact(sample) for sample in items), maxlen=self._capacity)
			self._is_dirty = True
			self._flat_boards = None
			self._flat_policies = None
			self._flat_values = None
			return True
		except Exception as error:
			logger.error("[ERR-BUF-001] ReplayBufferLoadError: Failed to load replay buffer from %s: %s", load_path, error)
			return False

	def _stack_boards(self, items: Sequence[TrainingSample | _SparseSample]) -> Any:
		"""Stack legacy tensors or form a structured production batch."""
		first_board = items[0].board_tensor
		if isinstance(first_board, torch.Tensor):
			legacy_boards = [sample.board_tensor for sample in items]
			if not all(isinstance(board, torch.Tensor) for board in legacy_boards):
				raise TypeError("Replay positions changed representation within one buffer.")
			return torch.stack([cast(torch.Tensor, board).detach().cpu() for board in legacy_boards])
		encoded_position, encoded_batch = _encoded_position_types()
		if isinstance(first_board, encoded_position):
			return encoded_batch.from_positions(sample.board_tensor for sample in items).to("cpu")
		raise TypeError(f"Unsupported replay position type {type(first_board).__name__}.")

	def _pin_boards(self, boards: Any) -> Any:
		"""Pin either a legacy tensor or every tensor in a structured batch."""
		if isinstance(boards, torch.Tensor):
			return boards.pin_memory()
		_, encoded_batch = _encoded_position_types()
		if not isinstance(boards, encoded_batch):
			return boards
		values = {
			field.name: getattr(boards, field.name).pin_memory() if isinstance(getattr(boards, field.name), torch.Tensor) else getattr(boards, field.name)
			for field in fields(boards)
		}
		return encoded_batch(**values)

	def _select_boards(self, indices: torch.Tensor) -> Any:
		"""Select cached board rows without flattening structured positions."""
		if isinstance(self._flat_boards, torch.Tensor):
			return self._flat_boards[indices]
		_, encoded_batch = _encoded_position_types()
		if not isinstance(self._flat_boards, encoded_batch):
			raise TypeError("Replay board cache has an unsupported representation.")
		values = {
			field.name: getattr(self._flat_boards, field.name)[indices] if isinstance(getattr(self._flat_boards, field.name), torch.Tensor) else getattr(self._flat_boards, field.name)
			for field in fields(self._flat_boards)
		}
		return encoded_batch(**values)

	def _validate_samples(self, items: Sequence[TrainingSample | _SparseSample], *, compare_existing: bool) -> None:
		"""Validate public sample compatibility and bounded value semantics."""
		if not items:
			return
		sample_type = _training_sample_type()
		storage_kinds = set()
		action_sizes = set()
		variant_ids = set()
		for index, sample in enumerate(items):
			if not isinstance(sample, (sample_type, _SparseSample)):
				raise ReplayBufferError(
					message="Replay buffer received an unsupported sample object.",
					code="ERR-BUF-001",
					details=f"Item {index} is {type(sample).__name__}, not TrainingSample.",
					resolution="Provide TrainingSample records with compatible position, policy, and value fields.",
				)
			storage_kinds.add(self._board_storage_kind(sample.board_tensor))
			encoded_position, _ = _encoded_position_types()
			if isinstance(sample.board_tensor, encoded_position):
				variant_ids.add(int(sample.board_tensor.variant_id))
			policy = sample.probabilities if isinstance(sample, _SparseSample) else sample.policy_target
			action_size = sample.action_size if isinstance(sample, _SparseSample) else (policy.numel() if isinstance(policy, torch.Tensor) else 0)
			if not isinstance(policy, torch.Tensor) or policy.ndim != 1 or policy.numel() == 0:
				raise ReplayBufferError(
					message="Replay policy target has an invalid shape.",
					code="ERR-BUF-001",
					details=f"Item {index} must contain a non-empty one-dimensional policy tensor.",
					resolution="Encode policy targets in the configured one-dimensional action space.",
				)
			if not policy.dtype.is_floating_point:
				raise ReplayBufferError(
					message="Replay policy target has an invalid dtype.",
					code="ERR-BUF-001",
					details=f"Item {index} uses {policy.dtype}; policy probabilities must use floating point.",
					resolution="Convert the policy target to torch.float32 before adding the sample.",
				)
			if not torch.isfinite(policy).all().item():
				raise ReplayBufferError(
					message="Replay policy target contains a non-finite value.",
					code="ERR-BUF-001",
					details=f"Item {index} contains NaN or infinity in its policy target.",
					resolution="Discard or regenerate the invalid self-play sample.",
				)
			if torch.any(policy < 0).item():
				raise ReplayBufferError(
					message="Replay policy target contains a negative probability.",
					code="ERR-BUF-001",
					details=f"Item {index} contains a policy value below zero.",
					resolution="Store a non-negative probability distribution over the configured action space.",
				)
			policy_sum = float(policy.to(dtype=torch.float32).sum().item())
			if not math.isclose(policy_sum, 1.0, rel_tol=1e-4, abs_tol=1e-4):
				raise ReplayBufferError(
					message="Replay policy target is not a normalised probability distribution.",
					code="ERR-BUF-001",
					details=f"Item {index} has policy sum {policy_sum}; expected 1.0.",
					resolution="Normalise legal visit counts or supervised move weights before storing the sample.",
				)
			action_sizes.add(action_size)
			self._bounded_value(sample.value_target, f"sample {index}")
		if len(storage_kinds) != 1 or len(action_sizes) != 1:
			raise ReplayBufferError(
				message="Replay samples use incompatible position or action schemas.",
				code="ERR-BUF-001",
				details=f"position_storage={sorted(storage_kinds)}, action_space_sizes={sorted(action_sizes)}.",
				resolution="Keep each replay buffer homogeneous by position encoding and action-space size.",
			)
		if len(variant_ids) > 1:
			raise ReplayBufferError(
				message="Replay samples mix incompatible chess variants.",
				code="ERR-BUF-001",
				details=f"Structured positions contain variant IDs {sorted(variant_ids)}.",
				resolution="Use one isolated replay buffer for each chess variant.",
			)
		if self._expected_variant_id is not None and variant_ids and variant_ids != {self._expected_variant_id}:
			raise ReplayBufferError(
				message="Replay samples do not match the buffer's configured variant.",
				code="ERR-BUF-001",
				details=f"Expected variant ID {self._expected_variant_id}, received {sorted(variant_ids)}.",
				resolution="Load or generate replay data for the configured model variant only.",
			)
		if compare_existing and self._buffer:
			existing = self._buffer[0]
			if self._board_storage_kind(existing.board_tensor) not in storage_kinds or existing.action_size not in action_sizes:
				raise ReplayBufferError(
					message="New replay samples do not match the active buffer schema.",
					code="ERR-BUF-001",
					details="The incoming position representation or action-space size differs from retained samples.",
					resolution="Use a separate replay buffer for each incompatible position or action schema.",
				)
			encoded_position, _ = _encoded_position_types()
			if isinstance(existing.board_tensor, encoded_position) and variant_ids != {int(existing.board_tensor.variant_id)}:
				raise ReplayBufferError(
					message="New replay samples use a different chess variant from retained data.",
					code="ERR-BUF-001",
					details=f"Retained variant ID {existing.board_tensor.variant_id}, incoming IDs {sorted(variant_ids)}.",
					resolution="Keep replay data isolated by chess variant.",
				)

	def _board_storage_kind(self, board: Any) -> str:
		"""Identify the supported in-memory position representation."""
		if isinstance(board, torch.Tensor):
			return _LEGACY_TENSOR_STORAGE
		encoded_position, _ = _encoded_position_types()
		if isinstance(board, encoded_position):
			return _STRUCTURED_STORAGE
		raise ReplayBufferError(
			message="Replay position has an unsupported representation.",
			code="ERR-BUF-001",
			details=f"Received board_tensor type {type(board).__name__}.",
			resolution="Use EncodedPosition for current data or a legacy plane tensor for migration.",
		)

	@staticmethod
	def _bounded_value(value: Any, source: str) -> float:
		"""Return a finite side-to-move outcome within the v3 value domain."""
		try:
			bounded = float(value)
		except (TypeError, ValueError) as error:
			raise ReplayBufferError(
				message="Replay value target is not numeric.",
				code="ERR-BUF-001",
				details=f"{source} has value_target={value!r}.",
				resolution="Store a finite side-to-move outcome in the range [-1, 1].",
			) from error
		if not math.isfinite(bounded) or not -1.0 <= bounded <= 1.0:
			raise ReplayBufferError(
				message="Replay value target is outside the bounded outcome domain.",
				code="ERR-BUF-001",
				details=f"{source} has value_target={bounded!r}; schema v3 requires [-1, 1].",
				resolution="Convert format-version-2 centipawns explicitly or regenerate the sample with bounded outcomes.",
			)
		return bounded

	def _serialise_v3(self, items: Sequence[TrainingSample | _SparseSample]) -> dict[str, Any]:
		"""Build a weights-only-compatible schema-v4 payload."""
		self._validate_samples(items, compare_existing=False)
		if items:
			storage_kind = self._board_storage_kind(items[0].board_tensor)
			position_encoding = POSITION_ENCODING_ID if storage_kind == _STRUCTURED_STORAGE else LEGACY_POSITION_ENCODING_ID
			first = items[0]
			action_space_size = first.action_size if isinstance(first, _SparseSample) else first.policy_target.numel()
			variant_id = int(getattr(items[0].board_tensor, "variant_id")) if storage_kind == _STRUCTURED_STORAGE else None
			boards = self._serialise_boards(items, storage_kind)
			policies = self._serialise_sparse_policies(items)
		else:
			storage_kind = _STRUCTURED_STORAGE
			position_encoding = POSITION_ENCODING_ID
			action_space_size = 0
			variant_id = self._expected_variant_id
			boards = {"storage_kind": storage_kind, "fields": {}}
			policies = {
				"action_space_size": action_space_size,
				"indices": torch.empty(0, dtype=torch.long),
				"values": torch.empty(0, dtype=torch.float32),
				"offsets": torch.zeros(1, dtype=torch.long),
			}
		return {
			"format_version": REPLAY_SCHEMA_VERSION,
			"rules_version": self.rules_version,
			"position_encoding": position_encoding,
			"action_codec": ACTION_CODEC_ID,
			"value_semantics": VALUE_SEMANTICS_ID,
			"action_space_size": action_space_size,
			"variant_id": variant_id,
			"sample_count": len(items),
			"boards": boards,
			"policies": policies,
			"values": torch.tensor([self._bounded_value(sample.value_target, "saved sample") for sample in items], dtype=torch.float32),
		}

	def _serialise_boards(self, items: Sequence[TrainingSample | _SparseSample], storage_kind: str) -> dict[str, Any]:
		"""Serialise every position field without persisting Python objects."""
		if storage_kind == _LEGACY_TENSOR_STORAGE:
			legacy_boards = [sample.board_tensor for sample in items]
			if not all(isinstance(board, torch.Tensor) for board in legacy_boards):
				raise TypeError("Legacy replay positions changed representation within one buffer.")
			return {
				"storage_kind": storage_kind,
				"tensor": torch.stack([cast(torch.Tensor, board).detach().cpu() for board in legacy_boards]),
			}
		encoded_position, _ = _encoded_position_types()
		actual_fields = tuple(field.name for field in fields(encoded_position))
		if actual_fields != _ENCODED_FIELDS:
			raise ReplayBufferError(
				message="EncodedPosition fields do not match the replay schema.",
				code="ERR-BUF-001",
				details=f"Expected {_ENCODED_FIELDS!r}, received {actual_fields!r}.",
				resolution="Increment the replay schema and add an explicit position migration.",
			)
		field_payload: dict[str, Any] = {
			name: torch.stack([getattr(sample.board_tensor, name).detach().cpu() for sample in items])
			for name in _ENCODED_TENSOR_FIELDS
		}
		for name in _ENCODED_INTEGER_FIELDS:
			field_payload[name] = torch.tensor([int(getattr(sample.board_tensor, name)) for sample in items], dtype=torch.long)
		for name in _ENCODED_BOOLEAN_FIELDS:
			field_payload[name] = torch.tensor([bool(getattr(sample.board_tensor, name)) for sample in items], dtype=torch.bool)
		for name in _ENCODED_STRING_FIELDS:
			values = {str(getattr(sample.board_tensor, name)) for sample in items}
			if len(values) != 1:
				raise ReplayBufferError(
					message="Structured replay positions use incompatible encoding versions.",
					code="ERR-BUF-001",
					details=f"Field {name} contains {sorted(values)!r}.",
					resolution="Keep only positions using the current encoding version in a schema-v4 replay buffer.",
				)
			field_payload[name] = values.pop()
		return {"storage_kind": storage_kind, "fields": field_payload}

	@staticmethod
	def _serialise_sparse_policies(items: Sequence[TrainingSample | _SparseSample]) -> dict[str, Any]:
		"""Encode dense policy targets as sparse rows with shared offsets."""
		index_parts = []
		value_parts = []
		offsets = [0]
		for sample in items:
			row = _SparseSample.compact(sample)
			index_parts.append(row.indices)
			value_parts.append(row.probabilities)
			offsets.append(offsets[-1] + row.indices.numel())
		first = _SparseSample.compact(items[0])
		return {
			"action_space_size": first.action_size,
			"indices": torch.cat(index_parts),
			"values": torch.cat(value_parts),
			"offsets": torch.tensor(offsets, dtype=torch.long),
		}

	def _load_weights_only(self, path: str) -> Any:
		"""Load safely, allowlisting TrainingSample only for recognised old files."""
		try:
			return torch.load(path, map_location="cpu", weights_only=True)
		except Exception as safe_error:
			logger.warning("Replay buffer %s requires the explicit legacy TrainingSample compatibility path; only trusted AuroraChess replay files should be migrated.", path)
			try:
				with torch.serialization.safe_globals([_training_sample_type()]):
					return torch.load(path, map_location="cpu", weights_only=True)
			except Exception as compatibility_error:
				raise ValueError(f"Weights-only loading failed: {safe_error}; compatibility loading failed: {compatibility_error}") from compatibility_error

	def _decode_stored(self, stored: Any) -> list[TrainingSample | _SparseSample]:
		"""Route one loaded payload through an explicit version decoder."""
		if isinstance(stored, (list, tuple)):
			return self._decode_legacy_list(stored)
		if not isinstance(stored, dict):
			raise TypeError("Replay buffer root must be a versioned dictionary or recognised legacy list.")
		format_version = stored.get("format_version")
		if isinstance(format_version, bool) or not isinstance(format_version, int):
			raise TypeError("Replay format_version must be a plain integer.")
		if format_version == REPLAY_SCHEMA_VERSION:
			return self._decode_v3(stored)
		if format_version == 2:
			return self._decode_v2(stored)
		raise ValueError(f"Unsupported replay-buffer format version {format_version!r}.")

	def _decode_legacy_list(self, stored: Sequence[Any]) -> list[TrainingSample | _SparseSample]:
		"""Load v1 bounded samples through an explicit logged compatibility path."""
		logger.warning("Loading legacy list replay data as explicitly bounded v1 side-to-move outcomes; out-of-range labels will be rejected rather than reinterpreted.")
		return self._copy_compatibility_samples(stored, centipawn_values=False)

	def _decode_v2(self, stored: dict[str, Any]) -> list[TrainingSample | _SparseSample]:
		"""Migrate format-version-2 centipawn targets into bounded outcomes."""
		items = stored.get("samples")
		if not isinstance(items, (list, tuple)):
			raise TypeError("Format-version-2 replay data must contain a samples list.")
		migrated = self._copy_compatibility_samples(items, centipawn_values=True)
		logger.warning("Migrated %d format-version-2 replay labels from side-to-move centipawns to bounded outcomes.", len(migrated))
		return migrated

	def _copy_compatibility_samples(self, stored: Sequence[Any], *, centipawn_values: bool) -> list[TrainingSample | _SparseSample]:
		"""Copy old public objects into current TrainingSample records."""
		sample_type = _training_sample_type()
		items: list[TrainingSample | _SparseSample] = []
		for index, sample in enumerate(stored):
			if not isinstance(sample, (sample_type, _SparseSample)):
				raise TypeError(f"Legacy replay item {index} is not a TrainingSample.")
			if not isinstance(sample.board_tensor, torch.Tensor):
				raise TypeError("Legacy replay positions must use plane tensors.")
			value = float(sample.value_target)
			if centipawn_values:
				if not math.isfinite(value):
					raise ValueError(f"Format-version-2 sample {index} has a non-finite centipawn label.")
				value = centipawns_to_value(value)
			else:
				value = self._bounded_value(value, f"legacy list sample {index}")
			items.append(sample_type(
				board_tensor=sample.board_tensor.detach().cpu(),
				policy_target=sample.policy_target.detach().cpu(),
				value_target=float(value),
			))
		self._validate_samples(items, compare_existing=False)
		return items

	def _decode_v3(self, stored: dict[str, Any]) -> list[TrainingSample | _SparseSample]:
		"""Decode and strictly validate a tensor-only schema-v4 payload."""
		if stored.get("action_codec") != ACTION_CODEC_ID:
			raise ValueError(f"Action schema mismatch: expected {ACTION_CODEC_ID!r}, received {stored.get('action_codec')!r}.")
		if stored.get("value_semantics") != VALUE_SEMANTICS_ID:
			raise ValueError(f"Value schema mismatch: expected {VALUE_SEMANTICS_ID!r}, received {stored.get('value_semantics')!r}.")
		sample_count = self._plain_non_negative_integer(stored.get("sample_count"), "sample_count")
		action_space_size = self._plain_non_negative_integer(stored.get("action_space_size"), "action_space_size")
		if sample_count and action_space_size == 0:
			raise ValueError("Non-empty replay data cannot declare an empty action space.")
		board_payload = stored.get("boards")
		if not isinstance(board_payload, dict):
			raise TypeError("Replay board payload must be a dictionary.")
		storage_kind = board_payload.get("storage_kind")
		expected_position = POSITION_ENCODING_ID if storage_kind == _STRUCTURED_STORAGE else LEGACY_POSITION_ENCODING_ID if storage_kind == _LEGACY_TENSOR_STORAGE else None
		if expected_position is None or stored.get("position_encoding") != expected_position:
			raise ValueError(f"Position schema mismatch for storage kind {storage_kind!r}: expected {expected_position!r}, received {stored.get('position_encoding')!r}.")
		boards = self._decode_boards(board_payload, sample_count)
		stored_variant_id = stored.get("variant_id")
		if storage_kind == _STRUCTURED_STORAGE:
			variant_id = self._plain_non_negative_integer(stored_variant_id, "variant_id")
			if any(int(board.variant_id) != variant_id for board in boards):
				raise ValueError("Structured replay positions do not match the declared variant ID.")
			if self._expected_variant_id is not None and variant_id != self._expected_variant_id:
				raise ValueError(
					f"Replay variant ID {variant_id} does not match configured variant ID {self._expected_variant_id}."
				)
		elif stored_variant_id is not None:
			raise ValueError("Legacy tensor replay data cannot declare structured variant metadata.")
		policies = self._decode_sparse_policies(stored.get("policies"), sample_count, action_space_size)
		values = self._decode_values(stored.get("values"), sample_count)
		if not len(boards) == len(policies) == len(values) == sample_count:
			raise ValueError("Replay sample components do not match the declared sample count.")
		sample_type = _training_sample_type()
		items: list[TrainingSample | _SparseSample] = [
			_SparseSample(board, policy[0], policy[1], action_space_size, value)
			for board, policy, value in zip(boards, policies, values)
		]
		self._validate_samples(items, compare_existing=False)
		return items

	def _decode_boards(self, payload: dict[str, Any], sample_count: int) -> list[Any]:
		"""Decode structured positions or the explicit legacy tensor adapter."""
		if payload.get("storage_kind") == _LEGACY_TENSOR_STORAGE:
			boards = payload.get("tensor")
			if not isinstance(boards, torch.Tensor) or boards.ndim < 1 or boards.shape[0] != sample_count:
				raise ValueError("Legacy replay board tensor does not match the declared sample count.")
			return [boards[index].clone() for index in range(sample_count)]
		if payload.get("storage_kind") != _STRUCTURED_STORAGE:
			raise ValueError(f"Unsupported replay board storage kind {payload.get('storage_kind')!r}.")
		field_payload = payload.get("fields")
		if not isinstance(field_payload, dict):
			raise TypeError("Structured replay board fields must be a dictionary.")
		if sample_count == 0 and not field_payload:
			return []
		if set(field_payload) != set(_ENCODED_FIELDS):
			raise ValueError("Structured replay board fields do not match EncodedPosition schema v2.")
		encoded_position, _ = _encoded_position_types()
		if tuple(field.name for field in fields(encoded_position)) != _ENCODED_FIELDS:
			raise ValueError("Installed EncodedPosition fields do not match replay schema v3.")
		for name in _ENCODED_TENSOR_FIELDS:
			field_value = field_payload[name]
			if not isinstance(field_value, torch.Tensor) or field_value.ndim < 1 or field_value.shape[0] != sample_count:
				raise ValueError(f"Structured replay field {name!r} does not match the declared sample count.")
			if name in _ENCODED_BOOLEAN_TENSOR_FIELDS and field_value.dtype != torch.bool:
				raise TypeError(f"Structured replay Boolean tensor field {name!r} must use torch.bool.")
			if name not in _ENCODED_BOOLEAN_TENSOR_FIELDS and field_value.dtype not in _INTEGER_DTYPES:
				raise TypeError(f"Structured replay integer tensor field {name!r} has dtype {field_value.dtype}.")
		for name in _ENCODED_INTEGER_FIELDS:
			field_value = field_payload[name]
			if not isinstance(field_value, torch.Tensor) or field_value.shape != (sample_count,) or field_value.dtype not in _INTEGER_DTYPES:
				raise TypeError(f"Structured replay integer field {name!r} must be a one-dimensional integer tensor.")
		for name in _ENCODED_BOOLEAN_FIELDS:
			field_value = field_payload[name]
			if not isinstance(field_value, torch.Tensor) or field_value.shape != (sample_count,) or field_value.dtype != torch.bool:
				raise TypeError(f"Structured replay Boolean field {name!r} must use torch.bool.")
		if field_payload["encoding_version"] != POSITION_ENCODING_ID:
			raise ValueError(f"Structured position encoding mismatch: expected {POSITION_ENCODING_ID!r}.")
		items = []
		for index in range(sample_count):
			values = {name: field_payload[name][index].clone() for name in _ENCODED_TENSOR_FIELDS}
			values.update({name: int(field_payload[name][index].item()) for name in _ENCODED_INTEGER_FIELDS})
			values.update({name: bool(field_payload[name][index].item()) for name in _ENCODED_BOOLEAN_FIELDS})
			values["encoding_version"] = field_payload["encoding_version"]
			items.append(encoded_position(**values))
		return items

	@staticmethod
	def _decode_sparse_policies(payload: Any, sample_count: int, action_space_size: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
		"""Validate sparse policy rows without allocating dense replay targets."""
		if not isinstance(payload, dict):
			raise TypeError("Sparse replay policy payload must be a dictionary.")
		indices = payload.get("indices")
		values = payload.get("values")
		offsets = payload.get("offsets")
		stored_action_space_size = payload.get("action_space_size")
		if isinstance(stored_action_space_size, bool) or not isinstance(stored_action_space_size, int) or stored_action_space_size != action_space_size:
			raise ValueError("Sparse policy action-space size does not match replay metadata.")
		if not isinstance(indices, torch.Tensor) or indices.ndim != 1:
			raise TypeError("Sparse policy indices must be a one-dimensional tensor.")
		if not isinstance(values, torch.Tensor) or values.ndim != 1:
			raise TypeError("Sparse policy values must be a one-dimensional tensor.")
		if not isinstance(offsets, torch.Tensor) or offsets.ndim != 1:
			raise TypeError("Sparse policy indices, values, and offsets must be one-dimensional tensors.")
		if indices.dtype not in _INTEGER_DTYPES or offsets.dtype not in _INTEGER_DTYPES:
			raise TypeError("Sparse policy indices and offsets must use integer tensors.")
		if not values.dtype.is_floating_point or not torch.isfinite(values).all().item():
			raise ValueError("Sparse policy values must be finite floating-point values.")
		if offsets.numel() != sample_count + 1 or offsets[0].item() != 0 or offsets[-1].item() != indices.numel() or indices.numel() != values.numel():
			raise ValueError("Sparse policy offsets do not match the policy tensors or sample count.")
		offset_values = [int(value) for value in offsets.tolist()]
		if any(end < start for start, end in zip(offset_values, offset_values[1:])):
			raise ValueError("Sparse policy offsets must be monotonic.")
		policies = []
		for row, (start, end) in enumerate(zip(offset_values, offset_values[1:])):
			row_indices = indices[start:end].to(dtype=torch.long)
			if row_indices.numel() and (row_indices.min().item() < 0 or row_indices.max().item() >= action_space_size):
				raise ValueError(f"Sparse policy row {row} contains an index outside action space {action_space_size}.")
			if row_indices.numel() > 1 and torch.any(row_indices[1:] <= row_indices[:-1]).item():
				raise ValueError(f"Sparse policy row {row} indices must be unique and increasing.")
			policy = values[start:end]
			policy_sum = float(policy.to(dtype=torch.float32).sum().item())
			if torch.any(policy < 0).item() or not math.isclose(policy_sum, 1.0, rel_tol=1e-4, abs_tol=1e-4):
				raise ValueError(f"Sparse policy row {row} is not a normalised non-negative distribution.")
			policies.append((row_indices.clone(), policy.clone()))
		return policies

	def _decode_values(self, values: Any, sample_count: int) -> list[float]:
		"""Validate current bounded side-to-move value targets."""
		if not isinstance(values, torch.Tensor) or values.ndim != 1 or values.numel() != sample_count:
			raise ValueError("Replay value tensor does not match the declared sample count.")
		return [self._bounded_value(value, f"schema-v4 sample {index}") for index, value in enumerate(values.tolist())]

	@staticmethod
	def _plain_non_negative_integer(value: Any, name: str) -> int:
		"""Validate plain integer metadata used for tensor dimensions."""
		if isinstance(value, bool) or not isinstance(value, int) or value < 0:
			raise TypeError(f"Replay metadata {name!r} must be a non-negative plain integer.")
		return value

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

	@property
	def persisted_path(self) -> Optional[str]:
		"""Return the configured replay file path, when persistence is enabled."""
		return os.path.join(self._persist_dir, "replay_buffer.pt") if self._persist_dir else None
