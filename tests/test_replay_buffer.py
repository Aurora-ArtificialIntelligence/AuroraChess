"""Focused tests for schema-v3 AuroraChess replay persistence."""

from __future__ import annotations
import math
from aurorachess import rules as chess
import torch
import logging
import pytest
from dataclasses import fields
from aurorachess.schema import (
	ACTION_CODEC_ID,
	POSITION_ENCODING_ID,
	REPLAY_SCHEMA_VERSION,
	VALUE_SEMANTICS_ID,
)
from aurorachess.self_play.worker import TrainingSample
from aurorachess.errors import ReplayBufferError
from aurorachess.environment.encoding import EncodedPosition, EncodedPositionBatch, PositionEncoder
from aurorachess.self_play.replay_buffer import ReplayBuffer
from aurorachess.variants import get_variant

ACTION_SPACE_SIZE = 4672

def _policy(*entries: tuple[int, float]) -> torch.Tensor:
	"""Build a sparse-in-practice dense policy target."""
	policy = torch.zeros(ACTION_SPACE_SIZE, dtype=torch.float32)
	for index, value in entries:
		policy[index] = value
	return policy

def _structured_sample(value: float = 0.5) -> TrainingSample:
	"""Build one current structured replay sample."""
	position = PositionEncoder().encode(chess.Board())
	return TrainingSample(
		board_tensor=position,
		policy_target=_policy((7, 0.25), (103, 0.75)),
		value_target=value,
	)

# -------------------------------------------------------------------------
# Current Schema Round Trip and Sparse Storage
# -------------------------------------------------------------------------

def test_replay_v3_structured_round_trip_returns_encoded_batch(tmp_path, monkeypatch):
	"""Every structured position field survives and sampling returns a batch."""
	first = _structured_sample(0.5)
	board = chess.Board()
	board.push_uci("e2e4")
	second_position = PositionEncoder().encode(board)
	second = TrainingSample(
		board_tensor=second_position,
		policy_target=_policy((20, 1.0)),
		value_target=-1.0,
	)
	path = tmp_path / "replay.pt"
	buffer = ReplayBuffer(capacity=8)
	buffer.add_samples([first, second])
	buffer.save(str(path))
	loaded = ReplayBuffer(capacity=8)
	assert loaded.load(str(path))
	monkeypatch.setattr(torch, "randint", lambda low, high, size: torch.tensor([0, 1], dtype=torch.long))
	positions, policies, values = loaded.sample(2)
	assert isinstance(positions, EncodedPositionBatch)
	assert positions.batch_size == 2
	for field in fields(EncodedPosition):
		original = getattr(first.board_tensor, field.name)
		round_tripped = getattr(positions, field.name)
		if isinstance(original, torch.Tensor):
			assert torch.equal(round_tripped[0], original)
		elif field.name == "encoding_version":
			assert round_tripped == original
		else:
			assert round_tripped[0].item() == int(original)
	assert torch.equal(policies[0], first.policy_target)
	assert torch.equal(policies[1], second.policy_target)
	assert torch.equal(values, torch.tensor([0.5, -1.0]))

def test_replay_v3_uses_sparse_policy_tensors_and_weights_only_load(tmp_path):
	"""Schema-v3 files contain sparse policy rows and no TrainingSample objects."""
	path = tmp_path / "sparse.pt"
	buffer = ReplayBuffer(capacity=8)
	buffer.add_samples([
		_structured_sample(0.0),
		TrainingSample(
			board_tensor=PositionEncoder().encode(chess.Board()),
			policy_target=_policy((3, 1.0)),
			value_target=1.0,
		),
	])
	buffer.save(str(path))
	stored = torch.load(path, map_location="cpu", weights_only=True)
	assert stored["format_version"] == REPLAY_SCHEMA_VERSION
	assert stored["position_encoding"] == POSITION_ENCODING_ID
	assert stored["action_codec"] == ACTION_CODEC_ID
	assert stored["value_semantics"] == VALUE_SEMANTICS_ID
	assert stored["action_space_size"] == ACTION_SPACE_SIZE
	assert stored["variant_id"] == PositionEncoder().variant_id
	assert "samples" not in stored
	assert set(stored["boards"]["fields"]) == {field.name for field in fields(EncodedPosition)}
	assert stored["policies"]["action_space_size"] == ACTION_SPACE_SIZE
	assert stored["policies"]["offsets"].tolist() == [0, 2, 3]
	assert stored["policies"]["indices"].tolist() == [7, 103, 3]
	assert torch.allclose(stored["policies"]["values"], torch.tensor([0.25, 0.75, 1.0]))

# -------------------------------------------------------------------------
# Explicit Migrations and Rejection Paths
# -------------------------------------------------------------------------

def test_replay_v2_centipawns_are_explicitly_migrated_to_bounded_values(tmp_path, caplog):
	"""Format-version-2 labels use the documented tanh centipawn migration."""
	v2_path = tmp_path / "v2.pt"
	torch.save({
		"format_version": 2,
		"samples": [TrainingSample(
			board_tensor=torch.zeros(20, 8, 8),
			policy_target=_policy((4, 1.0)),
			value_target=400.0,
		)],
	}, v2_path)
	buffer = ReplayBuffer(capacity=8)
	with caplog.at_level(logging.WARNING):
		assert buffer.load(str(v2_path))
	_, _, values = buffer.sample(1)
	assert values.item() == pytest.approx(math.tanh(1.0))
	assert "format-version-2" in caplog.text
	assert "centipawns to bounded outcomes" in caplog.text

@pytest.mark.parametrize(
	("field", "invalid_value"),
	(
		("position_encoding", "unknown.position"),
		("action_codec", "unknown.action"),
		("value_semantics", "unknown.value"),
		("action_space_size", 1),
		("sample_count", 2),
	),
)
def test_replay_v3_rejects_schema_and_action_mismatches(tmp_path, caplog, field, invalid_value):
	"""Metadata and tensor-shape mismatches fail closed with ERR-BUF-001."""
	path = tmp_path / f"mismatch-{field}.pt"
	buffer = ReplayBuffer(capacity=8)
	buffer.add_samples([_structured_sample()])
	buffer.save(str(path))
	stored = torch.load(path, map_location="cpu", weights_only=True)
	stored[field] = invalid_value
	torch.save(stored, path)
	loaded = ReplayBuffer(capacity=8)
	with caplog.at_level(logging.ERROR):
		assert not loaded.load(str(path))
	assert loaded.size == 0
	assert "[ERR-BUF-001]" in caplog.text

def test_replay_rejects_mixed_structured_variants() -> None:
	"""Equal-sized policies cannot make Standard and Atomic samples compatible."""
	standard = _structured_sample()
	atomic_variant = get_variant("atomic")
	atomic = TrainingSample(
		board_tensor=PositionEncoder(atomic_variant).encode(atomic_variant.create_board()),
		policy_target=_policy((3, 1.0)),
		value_target=0.0,
	)
	buffer = ReplayBuffer(capacity=8)
	with pytest.raises(ReplayBufferError) as raised:
		buffer.add_samples([standard, atomic])
	assert raised.value.code == "ERR-BUF-001"
	assert buffer.size == 0

@pytest.mark.parametrize(
	"policy",
	(
		_policy(),
		_policy((1, -0.5), (2, 1.5)),
		_policy((1, 0.25), (2, 0.25)),
	),
)
def test_replay_rejects_invalid_policy_probability_domains(policy: torch.Tensor) -> None:
	"""Replay targets must be finite, non-negative, and normalised."""
	sample = TrainingSample(
		board_tensor=PositionEncoder().encode(chess.Board()),
		policy_target=policy,
		value_target=0.0,
	)
	with pytest.raises(ReplayBufferError) as raised:
		ReplayBuffer(capacity=8).add_samples([sample])
	assert raised.value.code == "ERR-BUF-001"

def test_replay_load_rejects_a_different_configured_variant(tmp_path) -> None:
	"""Persisted variant identity must match the consuming training pipeline."""
	path = tmp_path / "standard.pt"
	standard = ReplayBuffer(capacity=8, expected_variant_id=PositionEncoder().variant_id)
	standard.add_samples([_structured_sample()])
	standard.save(str(path))
	atomic_variant = get_variant("atomic")
	atomic_id = PositionEncoder(atomic_variant).variant_id
	loaded = ReplayBuffer(capacity=8, expected_variant_id=atomic_id)
	assert not loaded.load(str(path))
	assert loaded.size == 0
