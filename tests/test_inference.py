"""Unit tests for WillowChess inference engine and UCI protocol."""

from __future__ import annotations
import os
import chess
import torch
import pytest
from willowchess.model import create_model
from willowchess.config import ModelConfig
from willowchess.inference.uci import UCIEngine
from willowchess.inference.engine import InferenceEngine, PositionEvaluation
from willowchess.errors import InferenceError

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

def test_inference_engine_difficulty():
	config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(config)
	engine = InferenceEngine.from_network(model, device="cpu", skill_level=0, num_simulations=10)
	assert engine.skill_level == 0
	board = chess.Board()
	move = engine.get_best_move(board)
	assert move in board.legal_moves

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

def test_inference_restores_search_depth_after_failure(monkeypatch):
	engine = InferenceEngine.from_network(create_model(ModelConfig(num_blocks=1, num_channels=8)), device="cpu")
	original_depth = engine.mcts.config.depth
	def fail(*args, **kwargs):
		raise RuntimeError("search failed")
	monkeypatch.setattr(engine.mcts, "get_action_probabilities", fail)
	with pytest.raises(RuntimeError):
		engine.get_best_move(chess.Board(), depth=2)
	assert engine.mcts.config.depth == original_depth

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
	engine = InferenceEngine(model_path="non_existent_model_file.pt", device="cpu", skill_level=10)
	assert engine is not None
	assert engine.num_simulations == 10
	board = chess.Board()
	eval_result = engine.evaluate_board(board)
	assert isinstance(eval_result, PositionEvaluation)
