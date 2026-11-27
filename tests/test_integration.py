"""End-to-end integration tests for AuroraChess."""

from __future__ import annotations
import torch
from aurorachess import rules as chess
import tempfile
from pathlib import Path
from aurorachess.model import create_model
from aurorachess.mcts.search import MCTS
from aurorachess.config import AuroraChessConfig, MCTSConfig, ModelConfig
from aurorachess.environment.board import BoardEncoder, MoveEncoder
from aurorachess.environment.encoding import EncodedPosition
from aurorachess.training.pipeline import TrainingPipeline

# -------------------------------------------------------------------------
# Integration Test Suite
# -------------------------------------------------------------------------

def test_full_pipeline_single_generation():
	with tempfile.TemporaryDirectory() as tmp_dir:
		config = AuroraChessConfig()
		config.model.num_blocks = 2
		config.model.num_channels = 32
		config.self_play.max_game_length = 10
		config.mcts.num_simulations = 10
		config.training.games_per_generation = 2
		config.training.training_steps_per_generation = 2
		config.training.batch_size = 2
		config.training.min_buffer_size = 1
		config.replay_buffer_dir = str(Path(tmp_dir) / "replay_buffer")
		config.evaluation.num_games = 1
		config.evaluation.simulations_per_move = 3
		config.evaluation.depth_per_move = 3
		pipeline = TrainingPipeline(config, checkpoint_dir=tmp_dir)
		result = pipeline.run_generation()
		assert result is not None
		assert "generation" in result
		assert "self_play_games" in result
		assert "train_stats" in result
		assert result["self_play_games"] == 2
		assert (Path(config.replay_buffer_dir) / "standard" / "replay_buffer.pt").exists()
		assert pipeline.trainer.global_step == 2
		pipeline._save_checkpoint(promoted=True)
		resumed = TrainingPipeline(config, checkpoint_dir=tmp_dir, verbose=False)
		assert resumed.trainer.global_step == pipeline.trainer.global_step
		assert resumed.self_play_worker is not None
		subsequent_game = resumed.self_play_worker.play_game()
		assert subsequent_game.samples
		assert isinstance(subsequent_game.samples[0].board_tensor, EncodedPosition)

def test_pipeline_initial_checkpoint_and_generations_flag():
	with tempfile.TemporaryDirectory() as tmp_dir:
		config = AuroraChessConfig()
		config.model.num_blocks = 2
		config.model.num_channels = 16
		config.self_play.max_game_length = 5
		config.mcts.num_simulations = 5
		config.training.games_per_generation = 1
		config.training.training_steps_per_generation = 1
		config.training.min_buffer_size = 1
		config.replay_buffer_dir = str(Path(tmp_dir) / "replay_buffer")
		config.evaluation.num_games = 1
		config.evaluation.simulations_per_move = 2
		pipeline = TrainingPipeline(config, checkpoint_dir=tmp_dir, verbose=False)
		ckpt_path = Path(tmp_dir)
		best_pt = ckpt_path / "best.pt"
		assert best_pt.exists()
		assert list(ckpt_path.glob("champion_000001_*.pt"))
		pipeline.run(num_generations=2)
		assert pipeline.generation == 3
		assert list(ckpt_path.glob("candidate_000002_*.pt"))

def test_pipeline_restores_nested_trainer_state(tmp_path):
	"""Pipeline resumes the trainer state stored in checkpoint metadata."""
	config = AuroraChessConfig()
	config.model.num_blocks = 1
	config.model.num_channels = 8
	config.mentor.enabled = False
	config.replay_buffer_dir = str(tmp_path / "buffer")
	pipeline = TrainingPipeline(config, checkpoint_dir=str(tmp_path), verbose=False)
	pipeline.trainer.global_step = 17
	pipeline._save_checkpoint()
	resumed = TrainingPipeline(config, checkpoint_dir=str(tmp_path), verbose=False)
	assert resumed.trainer.global_step == 17

def test_pipeline_defers_promotion_matches_until_the_configured_interval(tmp_path):
	"""Sparse evaluation leaves the champion unchanged until a due generation."""
	config = AuroraChessConfig()
	config.model.num_blocks = 1
	config.model.num_channels = 8
	config.evaluation.interval_generations = 10
	config.replay_buffer_dir = str(tmp_path / "buffer")
	pipeline = TrainingPipeline(config, checkpoint_dir=str(tmp_path), verbose=False)
	pipeline.generation = 1
	assert pipeline._evaluation_is_due() is False
	pipeline.generation = 10
	assert pipeline._evaluation_is_due() is True

def test_mcts_simulations_not_truncated_by_depth():
	model = create_model(ModelConfig(num_blocks=2, num_channels=16))
	mcts_config = MCTSConfig(depth=2, num_simulations=50)
	mcts = MCTS(model, mcts_config, BoardEncoder(), MoveEncoder(), torch.device("cpu"))
	board = chess.Board()
	visit_dist = mcts.search(board)
	total_visits = sum(mcts.last_root_node.children[move].visit_count for move in mcts.last_root_node.children)
	assert total_visits == 50
