"""Unit tests for WillowChess MCTS search module."""

from __future__ import annotations
import chess
import torch
from willowchess.model import create_model
from willowchess.mcts.node import MCTSNode
from willowchess.mcts.search import MCTS
from willowchess.config import MCTSConfig, ModelConfig
from willowchess.environment.board import BoardEncoder, MoveEncoder

# -------------------------------------------------------------------------
# MCTS Search Test Suite
# -------------------------------------------------------------------------

def test_mcts_search_runs():
	model_config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(model_config)
	mcts_config = MCTSConfig(num_simulations=20)
	board_encoder = BoardEncoder()
	move_encoder = MoveEncoder()
	mcts = MCTS(model, mcts_config, board_encoder, move_encoder, torch.device("cpu"))
	board = chess.Board()
	visit_dist = mcts.search(board)
	assert len(visit_dist) > 0
	total_prob = sum(visit_dist.values())
	assert abs(total_prob - 1.0) < 1e-4

def test_mcts_action_probabilities():
	model_config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(model_config)
	mcts_config = MCTSConfig(num_simulations=20)
	board_encoder = BoardEncoder()
	move_encoder = MoveEncoder()
	mcts = MCTS(model, mcts_config, board_encoder, move_encoder, torch.device("cpu"))
	board = chess.Board()
	selected_move, policy_vector = mcts.get_action_probabilities(board, temperature=1.0)
	assert selected_move in board.legal_moves
	assert policy_vector.shape == (MoveEncoder.POLICY_SIZE,)
	assert abs(policy_vector.sum().item() - 1.0) < 1e-4

def test_mcts_backpropagation_sign():
	"""Test that _backpropagate assigns leaf node unnegated value and parent negated value."""
	model_config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(model_config)
	mcts_config = MCTSConfig(num_simulations=1)
	mcts = MCTS(model, mcts_config, BoardEncoder(), MoveEncoder(), torch.device("cpu"))
	parent = MCTSNode(prior=1.0)
	child = MCTSNode(prior=1.0, parent=parent)
	search_path = [parent, child]
	mcts._backpropagate(search_path, value=0.7)
	assert child.visit_count == 1
	assert abs(child.total_value - 0.7) < 1e-5
	assert abs(child.q_value - 0.7) < 1e-5
	assert parent.visit_count == 1
	assert abs(parent.total_value - (-0.7)) < 1e-5
	assert abs(parent.q_value - (-0.7)) < 1e-5

def test_mcts_selection_negates_child_value_for_parent_perspective():
	"""Selection favours moves good for the parent, not the child side to move."""
	parent = MCTSNode()
	parent.visit_count = 10
	winning_move = chess.Move.from_uci("e2e4")
	losing_move = chess.Move.from_uci("d2d4")
	winning_child = MCTSNode(prior=0.5, move=winning_move, parent=parent)
	losing_child = MCTSNode(prior=0.5, move=losing_move, parent=parent)
	winning_child.visit_count = 5
	winning_child.total_value = -4.0
	losing_child.visit_count = 5
	losing_child.total_value = 4.0
	parent.children = {winning_move: winning_child, losing_move: losing_child}
	selected_move, _ = parent.select_child(c_puct=0.0)
	assert selected_move == winning_move

def test_mcts_honours_preexisting_stop_request():
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	mcts = MCTS(
		model, MCTSConfig(num_simulations=10), BoardEncoder(), MoveEncoder(), torch.device("cpu")
	)
	visit_dist = mcts.search(chess.Board(), add_noise=False, should_stop=lambda: True)
	assert visit_dist
	assert mcts.last_root_node.visit_count == 0

def test_mcts_records_value_for_terminal_root():
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	mcts = MCTS(
		model, MCTSConfig(num_simulations=1), BoardEncoder(), MoveEncoder(), torch.device("cpu")
	)
	board = chess.Board("7k/7Q/7K/8/8/8/8/8 b - - 0 1")
	assert board.is_game_over(claim_draw=True)
	assert mcts.search(board) == {}
	assert mcts.last_root_value == -1.0

def test_mcts_search_many_preserves_order_and_legal_policies():
	"""Batched leaf inference keeps separate trees and valid move distributions."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	mcts = MCTS(
		model, MCTSConfig(num_simulations=3, add_noise=False), BoardEncoder(), MoveEncoder(), torch.device("cpu")
	)
	first_board = chess.Board()
	second_board = chess.Board()
	second_board.push_uci("e2e4")
	visit_distributions = mcts.search_many([first_board, second_board], add_noise=False)
	assert len(visit_distributions) == 2
	for board, visit_distribution, root in zip([first_board, second_board], visit_distributions, mcts.last_root_nodes):
		assert visit_distribution
		assert all(move in board.legal_moves for move in visit_distribution)
		assert abs(sum(visit_distribution.values()) - 1.0) < 1e-4
		assert root.visit_count == 3
