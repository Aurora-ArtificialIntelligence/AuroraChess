"""Deterministic chess-rules correctness tests across AuroraChess variants."""

from __future__ import annotations
from aurorachess import rules as chess
import pytest
from aurorachess.variants import VariantDefinition, get_variant
from aurorachess.environment.board import MoveEncoder


# -------------------------------------------------------------------------
# Shared Registry and Action-Codec Helpers
# -------------------------------------------------------------------------

def _board(variant_name: str, fen: str | None = None) -> tuple[VariantDefinition, chess.Board]:
	"""Create a board exclusively through the central variant registry."""
	variant = get_variant(variant_name)
	board = variant.create_board()
	if fen is not None:
		board.set_fen(fen)
	return variant, board


def _round_trip(variant: VariantDefinition, board: chess.Board, move: chess.Move) -> int:
	"""Assert that one legal action survives the active policy codec unchanged."""
	assert move in board.legal_moves
	encoder = MoveEncoder(variant)
	index = encoder.encode(move, board)
	assert 0 <= index < variant.policy_size
	assert encoder.decode(index, board) == move
	return index


def _push_round_trip(variant: VariantDefinition, board: chess.Board, move_uci: str) -> chess.Move:
	"""Round-trip and execute one legal UCI move."""
	move = chess.Move.from_uci(move_uci)
	_round_trip(variant, board, move)
	board.push(move)
	return move


# -------------------------------------------------------------------------
# Standard Chess Rules
# -------------------------------------------------------------------------

def test_standard_legal_and_illegal_move_execution() -> None:
	"""Standard play executes legal moves and rejects illegal co-ordinates."""
	variant, board = _board("standard")
	_push_round_trip(variant, board, "e2e4")
	assert board.piece_at(chess.E4) == chess.Piece(chess.PAWN, chess.WHITE)
	assert board.piece_at(chess.E2) is None
	illegal_board = variant.create_board()
	original_fen = illegal_board.fen()
	with pytest.raises(ValueError):
		illegal_board.push_uci("e2e5")
	assert illegal_board.fen() == original_fen


def test_standard_check_is_detected_after_legal_execution() -> None:
	"""A legal checking line reports check without being mistaken for mate."""
	variant, board = _board("standard")
	for move_uci in ("e2e4", "f7f5", "d1h5"):
		_push_round_trip(variant, board, move_uci)
	assert board.is_check()
	assert not board.is_checkmate()


def test_standard_fools_mate_is_checkmate() -> None:
	"""Fool's Mate ends with a Black checkmate and the correct outcome."""
	variant, board = _board("standard")
	for move_uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
		_push_round_trip(variant, board, move_uci)
	outcome = board.outcome()
	assert board.is_checkmate()
	assert outcome is not None
	assert outcome.winner == chess.BLACK
	assert outcome.termination == chess.Termination.CHECKMATE


def test_standard_stalemate_is_terminal_without_check() -> None:
	"""A known stalemate has no legal moves and is scored as a draw."""
	_, board = _board("standard", "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
	outcome = board.outcome()
	assert not board.is_check()
	assert not list(board.legal_moves)
	assert board.is_stalemate()
	assert outcome is not None
	assert outcome.winner is None
	assert outcome.termination == chess.Termination.STALEMATE


def test_standard_threefold_repetition_can_be_claimed() -> None:
	"""A third occurrence is exposed as a claimable threefold draw."""
	variant, board = _board("standard")
	for _ in range(2):
		for move_uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
			_push_round_trip(variant, board, move_uci)
	outcome = board.outcome(claim_draw=True)
	assert board.is_repetition(3)
	assert board.can_claim_threefold_repetition()
	assert board.can_claim_draw()
	assert outcome is not None
	assert outcome.winner is None
	assert outcome.termination == chess.Termination.THREEFOLD_REPETITION


@pytest.mark.parametrize(
	("piece_type", "suffix"),
	(
		(chess.QUEEN, "q"),
		(chess.ROOK, "r"),
		(chess.BISHOP, "b"),
		(chess.KNIGHT, "n"),
	),
)
def test_standard_all_promotion_choices_round_trip(piece_type: int, suffix: str) -> None:
	"""Queen promotion and every underpromotion retain distinct legal actions."""
	variant, board = _board("standard", "4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
	move = _push_round_trip(variant, board, f"a7a8{suffix}")
	assert move.promotion == piece_type
	assert board.piece_at(chess.A8) == chess.Piece(piece_type, chess.WHITE)


def test_standard_en_passant_round_trips_and_removes_the_passed_pawn() -> None:
	"""En passant uses the ordinary action codec and captures the bypassed pawn."""
	variant, board = _board("standard", "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
	move = chess.Move.from_uci("e5d6")
	assert board.is_en_passant(move)
	_round_trip(variant, board, move)
	board.push(move)
	assert board.piece_at(chess.D6) == chess.Piece(chess.PAWN, chess.WHITE)
	assert board.piece_at(chess.D5) is None


@pytest.mark.parametrize(
	("move_uci", "king_square", "rook_square"),
	(
		("e1g1", chess.G1, chess.F1),
		("e1c1", chess.C1, chess.D1),
	),
)
def test_standard_ordinary_castling_round_trips(
	move_uci: str,
	king_square: chess.Square,
	rook_square: chess.Square,
) -> None:
	"""Both ordinary castling directions retain correct king and rook placement."""
	variant, board = _board("standard", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
	move = chess.Move.from_uci(move_uci)
	assert board.is_castling(move)
	_round_trip(variant, board, move)
	board.push(move)
	assert board.piece_at(king_square) == chess.Piece(chess.KING, chess.WHITE)
	assert board.piece_at(rook_square) == chess.Piece(chess.ROOK, chess.WHITE)


def test_chess960_castling_round_trips_through_active_move_encoder() -> None:
	"""Native Chess960 king-to-rook castling survives Aurora's action codec."""
	variant, board = _board("chess960")
	board.clear_board()
	board.turn = chess.WHITE
	board.set_piece_at(chess.B1, chess.Piece(chess.KING, chess.WHITE))
	board.set_piece_at(chess.D1, chess.Piece(chess.ROOK, chess.WHITE))
	board.set_piece_at(chess.E8, chess.Piece(chess.KING, chess.BLACK))
	board.castling_rights = chess.BB_D1
	move = chess.Move.from_uci("b1d1")
	assert board.chess960
	assert board.is_valid()
	assert board.is_castling(move)
	_round_trip(variant, board, move)
	board.push(move)
	assert board.piece_at(chess.G1) == chess.Piece(chess.KING, chess.WHITE)
	assert board.piece_at(chess.F1) == chess.Piece(chess.ROOK, chess.WHITE)


# -------------------------------------------------------------------------
# Variant Terminal Rules
# -------------------------------------------------------------------------

def test_antichess_losing_every_piece_is_a_variant_win() -> None:
	"""Capturing the opponent's last piece gives that opponent the Antichess win."""
	variant, board = _board("antichess", "7k/8/8/8/8/8/r7/K7 b - - 0 1")
	_push_round_trip(variant, board, "a2a1")
	outcome = board.outcome()
	assert board.is_game_over()
	assert board.is_variant_win()
	assert not board.occupied_co[chess.WHITE]
	assert outcome is not None
	assert outcome.winner == chess.WHITE
	assert outcome.termination == chess.Termination.VARIANT_WIN


def test_atomic_king_explosion_is_terminal() -> None:
	"""An adjacent atomic capture explodes the king and ends the game."""
	variant, board = _board("atomic", "4k3/3p4/8/8/8/8/8/K2R4 w - - 0 1")
	_push_round_trip(variant, board, "d1d7")
	outcome = board.outcome()
	assert board.is_game_over()
	assert board.is_variant_loss()
	assert board.king(chess.BLACK) is None
	assert outcome is not None
	assert outcome.winner == chess.WHITE
	assert outcome.termination == chess.Termination.VARIANT_LOSS


def test_three_check_third_check_is_terminal() -> None:
	"""Delivering White's third check ends Three-Check immediately."""
	variant, board = _board("three-check", "4k3/8/8/8/8/8/4R3/4K3 w - - 1+3 0 1")
	_push_round_trip(variant, board, "e2e7")
	outcome = board.outcome()
	assert board.is_check()
	assert board.remaining_checks[chess.WHITE] == 0
	assert board.is_game_over()
	assert board.is_variant_loss()
	assert outcome is not None
	assert outcome.winner == chess.WHITE
	assert outcome.termination == chess.Termination.VARIANT_LOSS


def test_king_of_the_hill_centre_arrival_is_terminal() -> None:
	"""Reaching a centre square wins King of the Hill immediately."""
	variant, board = _board("king-of-the-hill", "k7/8/8/8/8/2K5/8/8 w - - 0 1")
	_push_round_trip(variant, board, "c3d4")
	outcome = board.outcome()
	assert board.king(chess.WHITE) == chess.D4
	assert board.is_game_over()
	assert board.is_variant_loss()
	assert outcome is not None
	assert outcome.winner == chess.WHITE
	assert outcome.termination == chess.Termination.VARIANT_LOSS


def test_racing_kings_back_rank_arrival_is_terminal() -> None:
	"""A king reaching the back rank wins when its rival cannot answer in kind."""
	variant, board = _board("racing-kings", "8/6K1/8/8/8/8/k7/8 w - - 0 1")
	_push_round_trip(variant, board, "g7g8")
	outcome = board.outcome()
	assert board.king(chess.WHITE) == chess.G8
	assert board.is_game_over()
	assert board.is_variant_loss()
	assert outcome is not None
	assert outcome.winner == chess.WHITE
	assert outcome.termination == chess.Termination.VARIANT_LOSS
