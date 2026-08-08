"""End-to-end integration tests for WillowChess."""

import tempfile
import torch
from willowchess.config.config import WillowChessConfig
from willowchess.training.pipeline import TrainingPipeline


def test_full_pipeline_single_generation():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = WillowChessConfig()
        # Small configuration for fast test execution
        config.model.num_blocks = 2
        config.model.num_channels = 32
        config.self_play.max_game_length = 10
        config.mcts.num_simulations = 10
        config.training.games_per_generation = 2
        config.training.training_steps_per_generation = 2
        config.training.batch_size = 2
        config.training.min_buffer_size = 1
        config.evaluation.num_games = 1
        config.evaluation.simulations_per_move = 3
        config.evaluation.depth_per_move = 3

        pipeline = TrainingPipeline(config, checkpoint_dir=tmp_dir)

        # Run 1 generation
        result = pipeline.run_generation()

        assert result is not None
        assert "generation" in result
        assert "self_play_games" in result
        assert "train_stats" in result
        assert result["self_play_games"] == 2
