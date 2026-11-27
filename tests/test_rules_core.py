from __future__ import annotations
"""Specification-derived tests for the independently authored rules subsystem."""

import io

from aurorachess import rules as chess
from aurorachess.rules import pgn
from aurorachess.variants import built_in_variants, get_variant

def test_standard_starting_perft_matches_published_reference_counts() -> None:
	"""The standard starting tree has the canonical depths one through three."""
	board = chess.Board()
	assert [chess.perft(board, depth) for depth in (1, 2, 3)] == [20, 400, 8_902]

def test_every_variant_starting_move_reverses_byte_for_byte() -> None:
	"""Every registered initial action restores FEN, history and variant state."""
	for variant in built_in_variants():
		board = variant.create_board()
		starting_fen = board.fen(en_passant="fen", promoted=True)
		for move in tuple(board.legal_moves):
			board.push(move)
			assert board.pop() == move
			assert board.fen(en_passant="fen", promoted=True) == starting_fen
			assert not board.move_stack

def test_fen_san_uci_and_pgn_mainline_round_trip() -> None:
	"""Core notation formats preserve one complete legal mainline."""
	board = chess.Board()
	moves = []
	for san in ("e4", "e5", "Nf3", "Nc6", "Bb5"):
		move = board.parse_san(san)
		assert board.parse_uci(move.uci()) == move
		moves.append(move)
		board.push(move)
	game = pgn.Game.from_board(board)
	game.headers["White"] = "Aurora"
	game.headers["Black"] = "Test"
	text = str(game)
	parsed = pgn.read_game(io.StringIO(text))
	assert parsed is not None
	assert list(parsed.mainline_moves()) == moves
	assert parsed.board().fen() == chess.Board().fen()

def test_chess960_file_entitlements_survive_xfen() -> None:
	"""X-FEN retains the exact physical rooks that may castle."""
	board = chess.Board(None, chess960=True)
	board.set_piece_at(chess.B1, chess.Piece(chess.KING, chess.WHITE))
	board.set_piece_at(chess.D1, chess.Piece(chess.ROOK, chess.WHITE))
	board.set_piece_at(chess.E8, chess.Piece(chess.KING, chess.BLACK))
	board.castling_rights = chess.BB_D1
	fen = board.fen(shredder=True)
	restored = chess.Board(fen, chess960=True)
	assert restored.castling_rights == chess.BB_D1
	move = chess.Move.from_uci("b1d1")
	assert move in restored.legal_moves
	restored.push(move)
	assert restored.piece_at(chess.G1) == chess.Piece(chess.KING, chess.WHITE)
	assert restored.piece_at(chess.F1) == chess.Piece(chess.ROOK, chess.WHITE)

def test_antichess_mandatory_capture_suppresses_quiet_moves() -> None:
	"""A legal capture is compulsory even when quiet geometry exists."""
	board = chess.variant.AntichessBoard("7k/8/8/8/8/8/8/Rp6 w - - 0 1")
	assert tuple(move.uci() for move in board.legal_moves) == ("a1b1",)

def test_crazyhouse_promoted_capture_returns_a_pawn_to_pocket() -> None:
	"""Captured promoted pieces revert to pawns in the capturer's reserve."""
	board = chess.variant.CrazyhouseBoard("4k3/8/8/8/8/8/4Q3/4r2K b - - 0 1")
	board.promoted = chess.BB_E2
	board.push(chess.Move.from_uci("e1e2"))
	assert board.pockets[chess.BLACK].count(chess.PAWN) == 1
	assert board.pockets[chess.BLACK].count(chess.QUEEN) == 0

def test_all_variant_fens_round_trip_with_registered_board_type() -> None:
	"""Variant counters, pockets and starting arrays survive serialisation."""
	for variant in built_in_variants():
		board = variant.create_board()
		fen = board.fen(en_passant="fen", promoted=True)
		restored = type(board)(fen, chess960=board.chess960)
		assert restored.fen(en_passant="fen", promoted=True) == fen
		assert type(restored) is type(board)
