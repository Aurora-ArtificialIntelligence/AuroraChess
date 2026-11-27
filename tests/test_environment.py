"""Unit tests for AuroraChess environment module."""

from __future__ import annotations
import torch
import pytest
from aurorachess import rules as chess
from aurorachess.environment.board import BoardEncoder, MoveEncoder
from aurorachess.environment.game import GameResult, GameState
from aurorachess.environment.positions import RandomPositionGenerator
from aurorachess.errors import BoardEnvironmentError

# -------------------------------------------------------------------------
# Environment Test Suite
# -------------------------------------------------------------------------

def test_board_encoder_shape():
	encoder = BoardEncoder()
	board = chess.Board()
	tensor = encoder.encode(board)
	assert tensor.shape == (20, 8, 8)
	assert tensor.dtype == torch.float32

def test_board_encoder_perspective_flip():
	encoder = BoardEncoder()
	board_white = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
	board_black = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2")
	t_white = encoder.encode(board_white)
	t_black = encoder.encode(board_black)
	assert t_white[0, 3, 4] == 1.0
	assert t_black[0, 3, 4] == 1.0

def test_move_encoder_roundtrip():
	encoder = MoveEncoder()
	board = chess.Board()
	for move in board.legal_moves:
		idx = encoder.encode(move, board)
		assert 0 <= idx < MoveEncoder.POLICY_SIZE
		decoded = encoder.decode(idx, board)
		assert move == decoded

def test_move_encoder_black_perspective_roundtrip():
	encoder = MoveEncoder()
	board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2")
	for move in board.legal_moves:
		idx = encoder.encode(move, board)
		assert 0 <= idx < MoveEncoder.POLICY_SIZE
		decoded = encoder.decode(idx, board)
		assert move == decoded

def test_game_state_terminal():
	game = GameState()
	game.make_move(chess.Move.from_uci("f2f3"))
	game.make_move(chess.Move.from_uci("e7e5"))
	game.make_move(chess.Move.from_uci("g2g4"))
	game.make_move(chess.Move.from_uci("d8h4"))
	assert game.is_terminal()
	assert game.get_result(chess.WHITE) == -1.0
	assert game.get_result(chess.BLACK) == 1.0

def test_game_state_rejects_illegal_move_without_mutating_board():
	"""Public game execution rejects illegal geometry with a structured error."""
	game = GameState()
	starting_fen = game.board.fen()
	with pytest.raises(BoardEnvironmentError) as exc_info:
		game.make_move(chess.Move.from_uci("e2e5"))
	assert exc_info.value.code == "ERR-ENV-004"
	assert game.board.fen() == starting_fen
	assert game.moves_played == 0

def test_random_position_generator():
	generator = RandomPositionGenerator()
	board = generator.generate(min_moves=4, max_moves=10)
	assert isinstance(board, chess.Board)
	assert board.is_valid()
	assert not board.is_game_over()
