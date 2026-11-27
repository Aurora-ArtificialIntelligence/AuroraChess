"""Unit tests for AuroraChess inference engine and UCI protocol."""

from __future__ import annotations
import os
from aurorachess import rules as chess
import torch
import pytest
import threading
from concurrent.futures import ThreadPoolExecutor
from aurorachess.model import create_model
from aurorachess.config import ModelConfig
from aurorachess.inference.uci import UCIEngine
from aurorachess.inference.engine import InferenceEngine, PositionEvaluation
from aurorachess.errors import InferenceError

# -------------------------------------------------------------------------
# Inference Engine Test Suite
# -------------------------------------------------------------------------

def test_inference_engine_from_network():
	config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(config)
	engine = InferenceEngine.from_network(model, device="cpu", skill_level=20, num_simulations=10)
	assert not engine.mcts.config.add_noise
	board = chess.Board()
	move = engine.get_best_move(board)
	assert move in board.legal_moves
	eval_result = engine.evaluate_board(board)
	assert isinstance(eval_result, PositionEvaluation)
	assert isinstance(eval_result.centipawns, float)
	assert eval_result.value == eval_result.centipawns
	assert 0.0 <= eval_result.win_probability <= 1.0
	assert engine.inference_batcher.telemetry().completed > 0
	engine.close()

def test_inference_engine_difficulty():
	config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(config)
	engine = InferenceEngine.from_network(model, device="cpu", skill_level=0, num_simulations=10)
	assert engine.skill_level == 0
	board = chess.Board()
	move = engine.get_best_move(board)
	assert move in board.legal_moves
	engine.close()

def test_inference_difficulty_scales_simulation_budget(monkeypatch):
	config = ModelConfig(num_blocks=1, num_channels=8)
	engine = InferenceEngine.from_network(create_model(config), device="cpu", skill_level=0, num_simulations=20)
	captured = {}
	def get_action_probabilities(board, temperature, **kwargs):
		captured.update(kwargs)
		return next(iter(board.legal_moves)), torch.zeros(engine.move_enc.policy_size)
	monkeypatch.setattr(engine.mcts, "get_action_probabilities", get_action_probabilities)
	move = engine.get_best_move(chess.Board())
	assert move in chess.Board().legal_moves
	assert captured["num_simulations"] == 2
	engine.close()

def test_inference_restores_search_depth_after_failure(monkeypatch):
	engine = InferenceEngine.from_network(create_model(ModelConfig(num_blocks=1, num_channels=8)), device="cpu")
	original_depth = engine.mcts.config.depth
	def fail(*args, **kwargs):
		raise RuntimeError("search failed")
	monkeypatch.setattr(engine.mcts, "get_action_probabilities", fail)
	with pytest.raises(RuntimeError):
		engine.get_best_move(chess.Board(), depth=2)
	assert engine.mcts.config.depth == original_depth
	engine.close()

def test_inference_rejects_model_variant_dimension_mismatch():
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	with pytest.raises(InferenceError) as exc_info:
		InferenceEngine.from_network(model, device="cpu", variant="crazyhouse")
	assert exc_info.value.code == "ERR-INF-001"

def test_uci_options():
	uci = UCIEngine()
	assert "ModelPath" in uci.options
	assert "SkillLevel" in uci.options
	assert uci.options["SkillLevel"].value == 20
	assert "Threads" in uci.options
	assert uci.options["Threads"].value == max(1, os.cpu_count() or 1)

def test_inference_engine_missing_model_file():
	with pytest.raises(InferenceError) as exc_info:
		InferenceEngine(model_path="non_existent_model_file.pt", device="cpu", skill_level=10)
	assert exc_info.value.code == "ERR-INF-001"

def test_inference_engine_batches_concurrent_public_requests():
	"""One engine combines concurrent API requests through its owned service."""
	engine = InferenceEngine.from_network(
		create_model(ModelConfig(num_blocks=1, num_channels=8)),
		device="cpu",
		num_simulations=1,
	)
	engine.inference_batcher.maximum_delay = 0.02
	barrier = threading.Barrier(4)
	def evaluate() -> tuple[dict[chess.Move, float], float]:
		barrier.wait()
		return engine.get_raw_evaluation(chess.Board())
	with ThreadPoolExecutor(max_workers=4) as pool:
		results = list(pool.map(lambda _: evaluate(), range(4)))
	telemetry = engine.inference_batcher.telemetry()
	assert all(policy and isinstance(value, float) for policy, value in results)
	assert telemetry.completed == 4
	assert any(batch.batch_size >= 2 for batch in telemetry.recent_batches)
	engine.close()
