"""Unit tests for AuroraChess self-play and replay buffer."""

from __future__ import annotations
import os
from aurorachess import rules as chess
import torch
import pytest
import tempfile
from types import SimpleNamespace
from aurorachess.errors import ConfigError
from aurorachess.model import create_model
from aurorachess.self_play.replay_buffer import ReplayBuffer
from aurorachess.config import MCTSConfig, ModelConfig, SelfPlayConfig
from aurorachess.environment.board import BoardEncoder, MoveEncoder
from aurorachess.self_play.worker import GameRecord, SelfPlayWorker, TrainingSample

# -------------------------------------------------------------------------
# Self-Play Test Suite
# -------------------------------------------------------------------------

def _unit_policy() -> torch.Tensor:
	"""Return one valid normalised policy target for replay tests."""
	policy = torch.zeros(MoveEncoder.POLICY_SIZE)
	policy[0] = 1.0
	return policy

def test_self_play_worker_game_generation():
	model_config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(model_config)
	mcts_config = MCTSConfig(num_simulations=10)
	self_play_config = SelfPlayConfig(max_game_length=15)
	board_encoder = BoardEncoder()
	move_encoder = MoveEncoder()
	worker = SelfPlayWorker(
		model, mcts_config, self_play_config, board_encoder, move_encoder, torch.device("cpu")
	)
	game_record = worker.play_game()
	assert isinstance(game_record, GameRecord)
	assert len(game_record.samples) > 0
	assert game_record.result in (-1.0, 0.0, 1.0)
	assert all(sample.value_target in (-1.0, 0.0, 1.0) for sample in game_record.samples)

def test_self_play_worker_batches_configured_games():
	"""Configured batching produces complete independent records in input order."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	worker = SelfPlayWorker(
		model,
		MCTSConfig(num_simulations=2, add_noise=False),
		SelfPlayConfig(max_game_length=3, inference_batch_size=2),
		BoardEncoder(),
		MoveEncoder(),
		torch.device("cpu"),
	)
	records = worker.generate_games(2, random_position_ratio=0.0)
	assert len(records) == 2
	assert all(record.num_moves == 3 for record in records)
	assert all(record.samples for record in records)

def test_self_play_worker_handles_a_partial_final_batch():
	"""A final incomplete concurrent batch still returns every requested game."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	worker = SelfPlayWorker(
		model,
		MCTSConfig(num_simulations=1, add_noise=False),
		SelfPlayConfig(max_game_length=2, inference_batch_size=2),
		BoardEncoder(),
		MoveEncoder(),
		torch.device("cpu"),
	)
	records = worker.generate_games(3, random_position_ratio=0.0)
	assert len(records) == 3
	assert all(record.num_moves == 2 for record in records)
	assert all(record.samples for record in records)

def test_self_play_worker_uses_a_conservative_accelerator_batch_default():
	"""Automatic accelerator batching starts conservatively until target-hardware tuning."""
	worker = object.__new__(SelfPlayWorker)
	worker.device = torch.device("cuda")
	worker.self_play_config = SimpleNamespace(inference_batch_size=0)
	assert worker._resolved_inference_batch_size() == 32

@pytest.mark.parametrize(
	"overrides",
	[
		{"random_position_ratio": -0.01},
		{"random_position_ratio": 1.01},
		{"random_position_min_moves": -1},
		{"random_position_max_moves": -1},
		{"random_position_min_moves": 5, "random_position_max_moves": 4},
	],
)
def test_self_play_config_rejects_invalid_random_position_settings(overrides):
	"""Random-start ratios and move bounds fail before self-play begins."""
	with pytest.raises(ConfigError) as error:
		SelfPlayConfig(**overrides)
	assert getattr(error.value, "code", None) == "ERR-CFG-003"

def test_self_play_random_start_retries_terminal_positions(monkeypatch):
	"""A terminal random candidate is retried before the game enters the active stream."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	worker = SelfPlayWorker(
		model,
		MCTSConfig(num_simulations=1, add_noise=False),
		SelfPlayConfig(max_game_length=1, inference_batch_size=1),
		BoardEncoder(),
		MoveEncoder(),
		torch.device("cpu"),
	)
	terminal = chess.Board("7k/7Q/7K/8/8/8/8/8 b - - 0 1")
	candidates = iter((terminal, chess.Board()))
	monkeypatch.setattr(worker.random_pos_gen, "generate", lambda *args: next(candidates))
	records = worker.generate_games(1, random_position_ratio=1.0)
	assert records[0].samples
	assert records[0].starting_fen == chess.Board().fen()

def test_self_play_random_start_has_bounded_deterministic_fallback(monkeypatch):
	"""Repeated terminal random candidates fall back to the variant initial position after a fixed bound."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	worker = SelfPlayWorker(
		model,
		MCTSConfig(num_simulations=1, add_noise=False),
		SelfPlayConfig(max_game_length=1, inference_batch_size=1),
		BoardEncoder(),
		MoveEncoder(),
		torch.device("cpu"),
	)
	terminal = chess.Board("7k/7Q/7K/8/8/8/8/8 b - - 0 1")
	attempts = []
	def terminal_position(*args):
		attempts.append(args)
		return terminal.copy()
	monkeypatch.setattr(worker.random_pos_gen, "generate", terminal_position)
	records = worker.generate_games(1, random_position_ratio=1.0)
	assert len(attempts) == worker._RANDOM_POSITION_ATTEMPTS
	assert records[0].samples
	assert records[0].starting_fen == chess.Board().fen()

def test_self_play_generate_games_rejects_invalid_ratio():
	"""Call-site random-start overrides use the same inclusive ratio domain as configuration."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	worker = SelfPlayWorker(
		model,
		MCTSConfig(num_simulations=1, add_noise=False),
		SelfPlayConfig(max_game_length=1),
		BoardEncoder(),
		MoveEncoder(),
		torch.device("cpu"),
	)
	with pytest.raises(ValueError):
		worker.generate_games(1, random_position_ratio=1.1)

def test_replay_buffer_add_sample_save_load():
	with tempfile.TemporaryDirectory() as tmp_dir:
		buffer = ReplayBuffer(capacity=100, persist_dir=tmp_dir)
		sample = TrainingSample(
			board_tensor=torch.zeros(20, 8, 8),
			policy_target=_unit_policy(),
			value_target=0.5,
		)
		buffer.add_samples([sample])
		assert buffer.size == 1
		boards, policies, values = buffer.sample(batch_size=1)
		assert boards.shape == (1, 20, 8, 8)
		assert policies.shape == (1, MoveEncoder.POLICY_SIZE)
		assert values.shape == (1,)
		buffer.save()
		new_buffer = ReplayBuffer(capacity=100, persist_dir=tmp_dir)
		loaded = new_buffer.load()
		assert loaded
		assert new_buffer.size == 1

def test_replay_buffer_persists_only_in_its_configured_directory(tmp_path):
	"""Explicit persistence does not rely on the process data directory."""
	persist_dir = tmp_path / "isolated_buffer"
	buffer = ReplayBuffer(capacity=2, persist_dir=str(persist_dir))
	buffer.add_samples([TrainingSample(
		board_tensor=torch.zeros(20, 8, 8),
		policy_target=_unit_policy(),
		value_target=0.0,
	)])
	buffer.save()
	assert (persist_dir / "replay_buffer.pt").exists()
	assert list(tmp_path.iterdir()) == [persist_dir]

def test_replay_buffer_corrupt_load_handling():
	"""Test that ReplayBuffer.load handles corrupt files gracefully."""
	with tempfile.TemporaryDirectory() as tmp_dir:
		bad_path = os.path.join(tmp_dir, "corrupt.pt")
		with open(bad_path, "w") as f:
			f.write("not a torch file")
		buffer = ReplayBuffer(capacity=100)
		assert not buffer.load(bad_path)

def test_replay_buffer_loads_legacy_bounded_value_targets(tmp_path):
	"""Legacy list buffers retain their explicitly logged bounded semantics."""
	legacy_sample = TrainingSample(
		board_tensor=torch.zeros(20, 8, 8),
		policy_target=_unit_policy(),
		value_target=1.0,
	)
	legacy_path = tmp_path / "legacy_buffer.pt"
	torch.save([legacy_sample], legacy_path)
	buffer = ReplayBuffer(capacity=100)
	assert buffer.load(str(legacy_path))
	_, _, values = buffer.sample(batch_size=1)
	assert values.item() == 1.0
