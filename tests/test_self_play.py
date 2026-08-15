"""Unit tests for AuroraChess self-play and replay buffer."""

from __future__ import annotations
import os
import torch
import tempfile
from types import SimpleNamespace
from aurorachess.model import create_model
from aurorachess.self_play.replay_buffer import ReplayBuffer
from aurorachess.config import MCTSConfig, ModelConfig, SelfPlayConfig
from aurorachess.environment.board import BoardEncoder, MoveEncoder
from aurorachess.self_play.worker import GameRecord, SelfPlayWorker, TrainingSample

# -------------------------------------------------------------------------
# Self-Play Test Suite
# -------------------------------------------------------------------------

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
	assert all(sample.value_target in (-10_000.0, 0.0, 10_000.0) for sample in game_record.samples)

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

def test_self_play_worker_uses_the_tuned_cuda_batch_default():
	"""CUDA self-play defaults to the measured RTX 3050 batch width."""
	worker = object.__new__(SelfPlayWorker)
	worker.device = torch.device("cuda")
	worker.self_play_config = SimpleNamespace(inference_batch_size=0)
	assert worker._resolved_inference_batch_size() == 192

def test_replay_buffer_add_sample_save_load():
	with tempfile.TemporaryDirectory() as tmp_dir:
		buffer = ReplayBuffer(capacity=100, persist_dir=tmp_dir)
		sample = TrainingSample(
			board_tensor=torch.zeros(20, 8, 8),
			policy_target=torch.zeros(MoveEncoder.POLICY_SIZE),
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
		policy_target=torch.zeros(MoveEncoder.POLICY_SIZE),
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

def test_replay_buffer_migrates_legacy_value_targets(tmp_path):
	"""Legacy buffers convert their bounded value labels to centipawns on load."""
	legacy_sample = TrainingSample(
		board_tensor=torch.zeros(20, 8, 8),
		policy_target=torch.zeros(MoveEncoder.POLICY_SIZE),
		value_target=1.0,
	)
	legacy_path = tmp_path / "legacy_buffer.pt"
	torch.save([legacy_sample], legacy_path)
	buffer = ReplayBuffer(capacity=100)
	assert buffer.load(str(legacy_path))
	_, _, values = buffer.sample(batch_size=1)
	assert values.item() == 10_000.0
