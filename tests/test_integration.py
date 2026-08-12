"""End-to-end integration tests for WillowChess."""

import tempfile
import torch
from willowchess.config import WillowChessConfig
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


def test_pipeline_initial_checkpoint_and_generations_flag():
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = WillowChessConfig()
        config.model.num_blocks = 2
        config.model.num_channels = 16
        config.self_play.max_game_length = 5
        config.mcts.num_simulations = 5
        config.training.games_per_generation = 1
        config.training.training_steps_per_generation = 1
        config.training.min_buffer_size = 1
        config.evaluation.num_games = 1
        config.evaluation.simulations_per_move = 2

        pipeline = TrainingPipeline(config, checkpoint_dir=tmp_dir, verbose=False)

        ckpt_path = Path(tmp_dir)
        best_pt = ckpt_path / "best.pt"
        gen_1_pt = ckpt_path / "generation_000001.pt"

        # Verify initial model saving on startup
        assert best_pt.exists()
        assert gen_1_pt.exists()

        # Test running exactly 2 generations with --generations flag
        pipeline.run(num_generations=2)
        assert pipeline.generation == 3  # Start at 1, completed 1 & 2, next is 3
        assert (ckpt_path / "generation_000002.pt").exists()


def test_mcts_simulations_not_truncated_by_depth():
    import chess
    from willowchess.config import MCTSConfig, ModelConfig
    from willowchess.environment.board import BoardEncoder, MoveEncoder
    from willowchess.mcts.search import MCTS
    from willowchess.model import create_model

    model = create_model(ModelConfig(num_blocks=2, num_channels=16))
    mcts_config = MCTSConfig(depth=2, num_simulations=50)
    mcts = MCTS(model, mcts_config, BoardEncoder(), MoveEncoder(), torch.device("cpu"))

    board = chess.Board()
    visit_dist = mcts.search(board)

    # Verify that total visits across children equal target simulation count 50 (or max_sims)
    total_visits = sum(mcts.last_root_node.children[move].visit_count for move in mcts.last_root_node.children)
    assert total_visits == 50
