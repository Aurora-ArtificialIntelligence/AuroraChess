"""Unit tests for WillowChess additional features."""

import tempfile
import chess
import torch

from willowchess.config.config import (
    DifficultyConfig,
    MentorConfig,
    ModelConfig,
    SelfPlayConfig,
    WillowChessConfig,
)
from willowchess.config.device import get_device_manager
from willowchess.environment.board import BoardEncoder, MoveEncoder
from willowchess.inference.engine import InferenceEngine, PositionEvaluation
from willowchess.model import create_model
from willowchess.self_play.worker import SelfPlayWorker
from willowchess.training.human_games import HumanGameProcessor
from willowchess.training.mentor import StockfishMentor
from willowchess.training.trainer import Trainer


def test_position_evaluation_interface():
    """Test Requirement 2: Position evaluation interface for arbitrary FENs."""
    config = ModelConfig(num_blocks=2, num_channels=32)
    model = create_model(config)
    engine = InferenceEngine.from_network(model, device="cpu", skill_level=20, num_simulations=10)

    # Standard starting position FEN
    fen_start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    eval_res = engine.evaluate_position(fen_start)
    assert isinstance(eval_res, PositionEvaluation)
    assert isinstance(eval_res.best_move, chess.Move)
    assert -1.0 <= eval_res.value <= 1.0
    assert 0.0 <= eval_res.win_probability <= 1.0
    assert eval_res.nodes_searched > 0
    assert len(eval_res.policy) > 0

    # Raw evaluation without MCTS
    raw_policy, raw_val = engine.get_raw_evaluation(chess.Board(fen_start))
    assert isinstance(raw_policy, dict)
    assert len(raw_policy) == len(list(chess.Board(fen_start).legal_moves))
    assert -1.0 <= raw_val <= 1.0


def test_difficulty_levels():
    """Test Requirement 6: Difficulty levels and degraded performance."""
    diff = DifficultyConfig(skill_level=0)
    assert diff.get_temperature_scale() > 1.0
    assert diff.get_simulation_fraction() == 0.1
    assert diff.get_random_move_probability() > 0.0

    diff_max = DifficultyConfig(skill_level=20)
    assert diff_max.get_temperature_scale() == 1.0
    assert diff_max.get_simulation_fraction() == 1.0
    assert diff_max.get_random_move_probability() == 0.0

    config = ModelConfig(num_blocks=2, num_channels=32)
    model = create_model(config)
    engine = InferenceEngine.from_network(model, device="cpu", skill_level=5, num_simulations=20)
    assert engine.skill_level == 5
    board = chess.Board()
    move = engine.get_best_move(board)
    assert move in board.legal_moves


def test_human_game_training_integration():
    """Test Requirement 3: Human game processing and live neural network training."""
    board_encoder = BoardEncoder()
    move_encoder = MoveEncoder()
    processor = HumanGameProcessor(board_encoder, move_encoder)

    pgn = """[Event "Human Match"]
[Site "Local"]
[Date "2026.08.07"]
[Round "1"]
[White "Human"]
[Black "WillowChess"]
[Result "1-0"]

1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0"""

    samples = processor.pgn_string_to_training_data(pgn)
    assert len(samples) > 0

    config = ModelConfig(num_blocks=2, num_channels=32)
    model = create_model(config)
    device_mgr = get_device_manager("cpu")
    trainer = Trainer(model, WillowChessConfig().training, device_mgr)

    metrics = trainer.train_on_human_game(samples)
    assert "total_loss" in metrics
    assert metrics["total_loss"] >= 0.0


def test_hardware_device_manager():
    """Test Requirement 4: DeviceManager hardware agnosticism (CPU/CUDA/ROCm)."""
    dm = get_device_manager("cpu")
    assert dm.device.type == "cpu"
    assert not dm.is_gpu
    assert not dm.is_rocm

    # Verify info gather
    info = dm.info
    assert info.backend == "cpu"
    assert repr(dm).startswith("DeviceManager")


def test_varied_random_starting_positions():
    """Test Requirement 1: Varied random starting positions in self-play worker."""
    model_config = ModelConfig(num_blocks=2, num_channels=32)
    model = create_model(model_config)
    mcts_config = WillowChessConfig().mcts
    mcts_config.num_simulations = 5
    self_play_config = SelfPlayConfig(max_game_length=5)

    worker = SelfPlayWorker(
        model, mcts_config, self_play_config, BoardEncoder(), MoveEncoder(), torch.device("cpu")
    )
    games = worker.generate_games(num_games=3, random_position_ratio=1.0)
    assert len(games) == 3
    # At least one game should start from a non-standard FEN
    fens = [g.starting_fen for g in games]
    start_fen = chess.Board().fen()
    assert any(f != start_fen for f in fens)


def test_stockfish_mentor_decay_schedule():
    """Test Requirement 1: Stockfish mentor decay schedule calculation."""
    m_config = MentorConfig(
        enabled=True,
        initial_mentor_ratio=0.5,
        final_mentor_ratio=0.1,
        decay_generations=100,
    )

    assert m_config.get_mentor_ratio(0) == 0.5
    assert m_config.get_mentor_ratio(50) == 0.3
    assert m_config.get_mentor_ratio(100) == 0.1
    assert m_config.get_mentor_ratio(200) == 0.1
