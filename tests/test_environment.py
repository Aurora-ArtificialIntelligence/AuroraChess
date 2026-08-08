"""Unit tests for WillowChess environment module."""

import chess
import pytest
import torch
from willowchess.environment.board import BoardEncoder, MoveEncoder
from willowchess.environment.game import GameResult, GameState
from willowchess.environment.positions import RandomPositionGenerator


def test_board_encoder_shape():
    encoder = BoardEncoder()
    board = chess.Board()
    tensor = encoder.encode(board)
    assert tensor.shape == (20, 8, 8)
    assert tensor.dtype == torch.float32


def test_board_encoder_perspective_flip():
    encoder = BoardEncoder()
    # Position where White has a pawn on e4, Black has a pawn on e5
    board_white = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    board_black = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2")

    t_white = encoder.encode(board_white)
    t_black = encoder.encode(board_black)

    # From White's perspective: current player pawn on e4 -> (rank 3, file 4)
    assert t_white[0, 3, 4] == 1.0  # White pawn plane
    # From Black's perspective: current player pawn on e5 -> flipped rank 4 (7 - 4 = 3), file 4
    assert t_black[0, 3, 4] == 1.0  # Black pawn plane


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
    # Black won, from White's perspective result is -1.0
    assert game.get_result(chess.WHITE) == -1.0
    assert game.get_result(chess.BLACK) == 1.0


def test_random_position_generator():
    generator = RandomPositionGenerator()
    board = generator.generate(min_moves=4, max_moves=10)
    assert isinstance(board, chess.Board)
    assert board.is_valid()
    assert not board.is_game_over()
