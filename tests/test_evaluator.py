from __future__ import annotations
"""Tests for batched challenger evaluation."""

import torch
from willowchess.config import EvaluationConfig, ModelConfig
from willowchess.environment.board import BoardEncoder, MoveEncoder
from willowchess.evaluation.evaluator import ModelEvaluator
from willowchess.model import create_model

# -------------------------------------------------------------------------
# Evaluation Test Suite
# -------------------------------------------------------------------------

def test_evaluator_batches_games_and_preserves_challenger_accounting(monkeypatch):
	"""Batched evaluation retains colour alternation and match-result accounting."""
	evaluator = ModelEvaluator(
		EvaluationConfig(num_games=3, inference_batch_size=2),
		BoardEncoder(), MoveEncoder(), torch.device("cpu"),
	)
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	batch_indices = []
	def fake_batch(game_indices, challenger_mcts, champion_mcts):
		batch_indices.append(game_indices)
		return [
			(game_index, game_index % 2 == 0, 1.0 if game_index != 1 else 0.5, game_index + 10)
			for game_index in game_indices
		]
	monkeypatch.setattr(evaluator, "_play_game_batch", fake_batch)
	result = evaluator.evaluate_against_champion(model, model)
	assert batch_indices == [[0, 1], [2]]
	assert (result.wins, result.draws, result.losses) == (2, 1, 0)
	assert result.total_games == 3
	assert result.avg_game_length == 11.0
