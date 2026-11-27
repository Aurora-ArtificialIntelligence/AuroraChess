"""Unit and integration tests for verbose play mode and model thought display."""

from __future__ import annotations
import io
import sys
import torch
import time
import threading
from aurorachess import rules as chess
import argparse
from dataclasses import replace
from aurorachess.model import create_model
from aurorachess.cli.main import handle_play
from aurorachess.mcts.node import MCTSNode
from aurorachess.mcts.search import MCTS
from aurorachess.cli.gui import TerminalChessGUI
from aurorachess.cli.display import BoardDisplay
from aurorachess.config import ModelConfig, MCTSConfig
from aurorachess.inference.engine import InferenceEngine, PositionEvaluation
from aurorachess.inference.controller import ConditionalPremoveSession
from aurorachess.environment.board import BoardEncoder, MoveEncoder
from aurorachess.reasoning import ReasoningMode
from aurorachess.variants import get_variant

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
	assert "e4" in rendered or "e2e4" in rendered
	for diagnostic in ("Eval:", "Win:", "PV:", "Candidate moves:", "visits:", "Q:", "P:"):
		assert diagnostic not in rendered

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
	assert "I chose" in output
	assert engine.last_reasoning_trace.mode == ReasoningMode.LIVE
	for diagnostic in ("Eval:", "visits:", "Q:", "P:", "confidence"):
		assert diagnostic not in output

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
	assert ReasoningMode.parse("off", verbose=args.verbose) == ReasoningMode.LIVE

class _TerminalEngine:
	"""Minimal terminal-play engine double with observable diagnostics."""

	def __init__(self):
		self.evaluation_calls = 0

	def set_difficulty(self, difficulty):
		self.difficulty = difficulty

	def evaluate_board(self, board):
		self.evaluation_calls += 1
		move = next(iter(board.legal_moves))
		return PositionEvaluation(0.0, 0.5, move, {move: 1.0}, [move], 1, 1, 0.01)

def test_terminal_play_hides_raw_diagnostics_by_default(monkeypatch, tmp_path, capsys):
	"""Ordinary play does not perform or print a second diagnostic search."""
	engine = _TerminalEngine()
	gui = TerminalChessGUI(engine, BoardDisplay(), human_games_dir=str(tmp_path))
	monkeypatch.setattr(gui, "_display_game_state", lambda *args, **kwargs: None)
	monkeypatch.setattr(gui, "get_player_move", lambda: None)
	monkeypatch.setattr("aurorachess.cli.gui.time.sleep", lambda _seconds: None)
	gui.play()
	output = capsys.readouterr().out
	assert engine.evaluation_calls == 0
	assert "Eval:" not in output
	assert "Nodes:" not in output

def test_terminal_play_prints_raw_diagnostics_only_when_requested(monkeypatch, tmp_path, capsys):
	"""The explicit diagnostic path retains the former evaluation display."""
	engine = _TerminalEngine()
	gui = TerminalChessGUI(engine, BoardDisplay(), human_games_dir=str(tmp_path), diagnostics=True)
	monkeypatch.setattr(gui, "_display_game_state", lambda *args, **kwargs: None)
	monkeypatch.setattr(gui, "get_player_move", lambda: None)
	monkeypatch.setattr("aurorachess.cli.gui.time.sleep", lambda _seconds: None)
	gui.play()
	output = capsys.readouterr().out
	assert engine.evaluation_calls == 1
	assert "Eval:" in output
	assert "Nodes:" in output

def test_terminal_plays_primary_move_before_background_premoves(monkeypatch, tmp_path, capsys):
	"""Terminal input overlaps planning and an exact ready response executes automatically."""
	events = []
	published = threading.Event()
	class PremoveEngine:
		def __init__(self):
			self.active = None
		def set_difficulty(self, difficulty):
			self.difficulty = difficulty
		def get_best_move(self, board, **kwargs):
			events.append(("primary", board.fen()))
			return chess.Move.from_uci("e2e4")
		def start_conditional_premove_planning(self, board):
			events.append(("premove_started", board.peek().uci()))
			session = ConditionalPremoveSession(board, confidence=0.9, generation=len(events))
			def work(active):
				if len(board.move_stack) == 1:
					active.publish(chess.Move.from_uci("e7e5"), chess.Move.from_uci("g1f3"))
					published.set()
				while not active.should_stop():
					time.sleep(0.001)
			self.active = session.start(work)
			return self.active
		def cancel_conditional_premove_planning(self, wait=True):
			session = self.active
			self.active = None
			return session.cancel(wait=wait) if session is not None else None
	engine = PremoveEngine()
	gui = TerminalChessGUI(engine, BoardDisplay(), human_games_dir=str(tmp_path))
	move_calls = 0
	def player_move():
		nonlocal move_calls
		move_calls += 1
		if move_calls == 1:
			assert published.wait(2.0)
			events.append(("opponent_input", "e7e5"))
			return chess.Move.from_uci("e7e5")
		return None
	monkeypatch.setattr(gui, "_display_game_state", lambda *args, **kwargs: None)
	monkeypatch.setattr(gui, "get_player_move", player_move)
	monkeypatch.setattr("aurorachess.cli.gui.time.sleep", lambda _seconds: None)
	gui.play(player_colour=chess.BLACK)
	assert [event[0] for event in events[:3]] == ["primary", "premove_started", "opponent_input"]
	assert [move.uci() for move in gui.board.move_stack] == ["e2e4", "e7e5", "g1f3"]
	assert "executes its conditional premove" in capsys.readouterr().out

def test_chess960_pgn_retains_the_exact_game_start(tmp_path):
	"""PGN setup never samples a second Chess960 position during export."""
	starting_board = chess.Board.from_chess960_pos(123)
	other_board = chess.Board.from_chess960_pos(456)
	boards = [starting_board, other_board]
	def create_board():
		return boards.pop(0).copy(stack=False)
	variant = replace(get_variant("chess960"), board_factory=create_board)
	gui = TerminalChessGUI(object(), BoardDisplay(), human_games_dir=str(tmp_path), variant=variant)
	move = next(iter(gui.board.legal_moves))
	gui.board.push(move)
	pgn = gui._build_pgn("Human", "AuroraChess", "*")
	game = chess.pgn.read_game(io.StringIO(pgn))
	assert game is not None
	assert game.board().fen() == starting_board.fen()
	assert list(game.mainline_moves()) == [move]
	assert len(boards) == 1
