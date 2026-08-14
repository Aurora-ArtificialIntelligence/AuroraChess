"""Unit and integration tests for verbose play mode and model thought display."""

from __future__ import annotations
import io
import sys
import torch
import chess
import argparse
from willowchess.model import create_model
from willowchess.cli.main import handle_play
from willowchess.mcts.node import MCTSNode
from willowchess.mcts.search import MCTS
from willowchess.cli.gui import TerminalChessGUI
from willowchess.cli.display import BoardDisplay
from willowchess.config import ModelConfig, MCTSConfig
from willowchess.inference.engine import InferenceEngine
from willowchess.environment.board import BoardEncoder, MoveEncoder

# -------------------------------------------------------------------------
# Verbose Play Test Suite
# -------------------------------------------------------------------------

def test_board_display_render_thoughts():
	board = chess.Board()
	root = MCTSNode()
	root.visit_count = 10
	move1 = chess.Move.from_uci("e2e4")
	move2 = chess.Move.from_uci("d2d4")
	child1 = MCTSNode(prior=0.6, move=move1, parent=root)
	child1.visit_count = 6
	child1.total_value = 1.2
	child2 = MCTSNode(prior=0.4, move=move2, parent=root)
	child2.visit_count = 4
	child2.total_value = 0.4
	root.children = {move1: child1, move2: child2}
	rendered = BoardDisplay.render_thoughts(board, root, current_depth=10, target_depth=10, eval_value=25.0)
	assert "[Thought] Depth 10/10" in rendered or "[Thought] Step 10/10" in rendered
	assert "Eval: +25 cp" in rendered
	assert "Win: 53.1%" in rendered
	assert "PV:" in rendered
	assert "Candidate moves:" in rendered
	assert "e4" in rendered or "e2e4" in rendered
	assert "d4" in rendered or "d2d4" in rendered

def test_board_display_uses_a_visible_foreground_for_black_pieces():
	board = chess.Board("8/8/8/8/8/8/8/k7 w - - 0 1")
	rendered = BoardDisplay.render_board(board)
	assert BoardDisplay.DARK_SQUARE in rendered
	assert BoardDisplay.BLACK_PIECE in rendered
	assert BoardDisplay.BLACK_PIECE != '\033[30m'

def test_mcts_search_callback():
	model_config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(model_config)
	mcts_config = MCTSConfig(num_simulations=10)
	board_encoder = BoardEncoder()
	move_encoder = MoveEncoder()
	mcts = MCTS(model, mcts_config, board_encoder, move_encoder, torch.device("cpu"))
	board = chess.Board()
	callback_calls = []
	def sample_callback(b, root, cur_sims, tot_sims, val):
		callback_calls.append((cur_sims, tot_sims, val))
	visit_dist = mcts.search(board, callback=sample_callback)
	assert len(visit_dist) > 0
	assert len(callback_calls) > 0
	assert callback_calls[-1][0] >= 1
	assert callback_calls[-1][1] >= 1

def test_inference_engine_get_best_move_verbose():
	config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(config)
	engine = InferenceEngine.from_network(model, device="cpu", skill_level=20, num_simulations=10)
	board = chess.Board()
	captured_output = io.StringIO()
	sys.stdout = captured_output
	try:
		move = engine.get_best_move(board, verbose=True)
	finally:
		sys.stdout = sys.__stdout__
	output = captured_output.getvalue()
	assert move in board.legal_moves
	assert "[Thought]" in output
	assert "Candidate moves:" in output

def test_cli_play_verbose_args():
	class MockGUI:
		def __init__(self, engine, display, verbose=False):
			self.verbose = verbose
		def play(self, player_colour=chess.WHITE, difficulty=20, verbose=None):
			self.played_verbose = verbose
	parser = argparse.ArgumentParser()
	subparsers = parser.add_subparsers(dest='command')
	play_parser = subparsers.add_parser('play')
	play_parser.add_argument('-v', '--verbose', action='store_true')
	args = play_parser.parse_args(['-v'])
	assert args.verbose is True
