"""Unit tests for WillowChess inference engine and UCI protocol."""

from __future__ import annotations
import os
import chess
from willowchess.model import create_model
from willowchess.config import ModelConfig
from willowchess.inference.uci import UCIEngine
from willowchess.inference.engine import InferenceEngine, PositionEvaluation

# -------------------------------------------------------------------------
# Inference Engine Test Suite
# -------------------------------------------------------------------------

def test_inference_engine_from_network():
	config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(config)
	engine = InferenceEngine.from_network(model, device="cpu", skill_level=20, num_simulations=10)
	board = chess.Board()
	move = engine.get_best_move(board)
	assert move in board.legal_moves
	eval_result = engine.evaluate_board(board)
	assert isinstance(eval_result, PositionEvaluation)
	assert -1.0 <= eval_result.value <= 1.0
	assert 0.0 <= eval_result.win_probability <= 1.0

def test_inference_engine_difficulty():
	config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(config)
	engine = InferenceEngine.from_network(model, device="cpu", skill_level=0, num_simulations=10)
	assert engine.skill_level == 0
	board = chess.Board()
	move = engine.get_best_move(board)
	assert move in board.legal_moves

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
	board = chess.Board()
	eval_result = engine.evaluate_board(board)
	assert isinstance(eval_result, PositionEvaluation)
