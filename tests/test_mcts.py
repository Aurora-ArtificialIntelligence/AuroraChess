"""Unit tests for WillowChess MCTS search module."""

import chess
import torch
from willowchess.config.config import MCTSConfig, ModelConfig
from willowchess.environment.board import BoardEncoder, MoveEncoder
from willowchess.mcts.search import MCTS
from willowchess.model import create_model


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
    """Test that _backpropagate assigns leaf node the unnegated value and parent the negated value."""
    from willowchess.mcts.node import MCTSNode

    model_config = ModelConfig(num_blocks=2, num_channels=32)
    model = create_model(model_config)
    mcts_config = MCTSConfig(num_simulations=1)
    mcts = MCTS(model, mcts_config, BoardEncoder(), MoveEncoder(), torch.device("cpu"))

    parent = MCTSNode(prior=1.0)
    child = MCTSNode(prior=1.0, parent=parent)
    search_path = [parent, child]

    # Backpropagate positive value 0.7 from child's perspective
    mcts._backpropagate(search_path, value=0.7)

    # Leaf (child) should receive +0.7
    assert child.visit_count == 1
    assert abs(child.total_value - 0.7) < 1e-5
    assert abs(child.q_value - 0.7) < 1e-5

    # Parent should receive -0.7 (opponent's perspective)
    assert parent.visit_count == 1
    assert abs(parent.total_value - (-0.7)) < 1e-5
    assert abs(parent.q_value - (-0.7)) < 1e-5

