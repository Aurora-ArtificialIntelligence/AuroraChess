"""Unit tests for AuroraChess additional features."""

from __future__ import annotations
import tempfile
import torch
from aurorachess import rules as chess
from aurorachess.model import create_model
from aurorachess.training.trainer import Trainer
from aurorachess.training.mentor import StockfishMentor
from aurorachess.self_play.worker import SelfPlayWorker
from aurorachess.config.device import get_device_manager
from aurorachess.training.human_games import HumanGameProcessor
from aurorachess.environment.board import BoardEncoder, MoveEncoder
from aurorachess.inference.engine import InferenceEngine, PositionEvaluation
from aurorachess.config import (
	DifficultyConfig,
	MentorConfig,
	ModelConfig,
	SelfPlayConfig,
	AuroraChessConfig,
)

# -------------------------------------------------------------------------
# Features Test Suite
# -------------------------------------------------------------------------

def test_position_evaluation_interface():
	"""Test position evaluation interface for arbitrary FENs."""
	config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(config)
	engine = InferenceEngine.from_network(model, device="cpu", skill_level=20, num_simulations=10)
	fen_start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
	eval_res = engine.evaluate_position(fen_start)
	assert isinstance(eval_res, PositionEvaluation)
	assert isinstance(eval_res.best_move, chess.Move)
	assert isinstance(eval_res.centipawns, float)
	assert eval_res.value == eval_res.centipawns
	assert 0.0 <= eval_res.win_probability <= 1.0
	assert eval_res.nodes_searched > 0
	assert len(eval_res.policy) > 0
	raw_policy, raw_val = engine.get_raw_evaluation(chess.Board(fen_start))
	assert isinstance(raw_policy, dict)
	assert len(raw_policy) == len(list(chess.Board(fen_start).legal_moves))
	assert isinstance(raw_val, float)

def test_difficulty_levels():
	"""Test difficulty levels and degraded performance."""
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
	"""Test human game processing and live neural network training."""
	board_encoder = BoardEncoder()
	move_encoder = MoveEncoder()
	processor = HumanGameProcessor(board_encoder, move_encoder)
	pgn = """[Event "Human Match"]
[Site "Local"]
[Date "2026.08.07"]
[Round "1"]
[White "Human"]
[Black "AuroraChess"]
[Result "1-0"]

1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0"""
	samples = processor.pgn_string_to_training_data(pgn)
	assert len(samples) > 0
	config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(config)
	device_mgr = get_device_manager("cpu")
	trainer = Trainer(model, AuroraChessConfig().training, device_mgr)
	metrics = trainer.train_on_human_game(samples)
	assert "total_loss" in metrics
	assert metrics["total_loss"] >= 0.0

def test_hardware_device_manager():
	"""Test DeviceManager hardware agnosticism (CPU/CUDA/ROCm)."""
	dm = get_device_manager("cpu")
	assert dm.device.type == "cpu"
	assert not dm.is_gpu
	assert not dm.is_rocm
	info = dm.info
	assert info.backend == "cpu"
	assert repr(dm).startswith("DeviceManager")

def test_varied_random_starting_positions():
	"""Test varied random starting positions in self-play worker."""
	model_config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(model_config)
	mcts_config = AuroraChessConfig().mcts
	mcts_config.num_simulations = 5
	self_play_config = SelfPlayConfig(max_game_length=5)
	worker = SelfPlayWorker(
		model, mcts_config, self_play_config, BoardEncoder(), MoveEncoder(), torch.device("cpu")
	)
	games = worker.generate_games(num_games=3, random_position_ratio=1.0)
	assert len(games) == 3
	fens = [g.starting_fen for g in games]
	start_fen = chess.Board().fen()
	assert any(f != start_fen for f in fens)

def test_stockfish_mentor_decay_schedule():
	"""Test Stockfish mentor decay schedule calculation."""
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

def test_disabled_stockfish_mentor_does_not_start_an_engine():
	mentor = StockfishMentor(MentorConfig(enabled=False), BoardEncoder(), MoveEncoder())
	assert not mentor.is_available()

def test_stockfish_mentor_configures_requested_threads(monkeypatch):
	"""The documented mentor thread count reaches the external UCI process."""
	class FakeEngine:
		options = {"Threads": object()}
		def __init__(self):
			self.configured = {}
		def configure(self, options):
			self.configured.update(options)
		def quit(self):
			pass
	fake_engine = FakeEngine()
	monkeypatch.setattr("aurorachess.training.mentor.os.path.exists", lambda _path: True)
	monkeypatch.setattr("aurorachess.training.mentor.UCIClient", lambda _path: fake_engine)
	mentor = StockfishMentor(
		MentorConfig(enabled=True, stockfish_path="/fake/stockfish", threads=4),
		BoardEncoder(),
		MoveEncoder(),
	)
	assert mentor.is_available()
	assert fake_engine.configured["Threads"] == 4
	mentor.close()
