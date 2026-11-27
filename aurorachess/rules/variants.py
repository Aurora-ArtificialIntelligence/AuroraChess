from __future__ import annotations
"""Specification-derived AuroraChess variant board implementations."""

from collections import Counter
from typing import Iterator, Optional, Sequence

from aurorachess.rules.core import (
	BLACK, WHITE, BISHOP, KING, KNIGHT, PAWN, QUEEN, ROOK,
	BoardState, Color, Move, Outcome, Piece, Square, Termination,
	square, square_file, square_rank,
)

class AntichessBoard(BoardState):
	"""Giveaway chess with compulsory captures and non-royal kings."""

	uci_variant = "antichess"
	starting_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"
	one_king = False
	connected_kings = True
	captures_compulsory = True

	def __init__(self, fen: Optional[str] = None, chess960: bool = False) -> None:
		"""Initialise the castling-free Antichess position."""
		super().__init__(self.starting_fen if fen is None else fen, chess960)

	def generate_legal_moves(self) -> Iterator[Move]:
		"""Generate captures when available, otherwise all geometrical moves."""
		if not self.occupied_co[WHITE] or not self.occupied_co[BLACK]:
			return
		moves = tuple(self.generate_pseudo_legal_moves())
		captures = tuple(move for move in moves if self.is_capture(move))
		yield from captures or moves

	def _castling_moves(self, king_square: Square) -> Iterator[Move]:
		"""Disable castling because kings have no royal status."""
		return iter(())

	def _promotion_piece_types(self) -> tuple[int, ...]:
		"""Allow the Antichess king promotion in addition to ordinary pieces."""
		return QUEEN, ROOK, BISHOP, KNIGHT, KING

	def is_check(self) -> bool:
		"""Antichess has no check."""
		return False

	def is_checkmate(self) -> bool:
		"""Antichess has no checkmate."""
		return False

	def is_stalemate(self) -> bool:
		"""No-move positions are wins rather than orthodox stalemates."""
		return False

	def is_insufficient_material(self) -> bool:
		"""Material never triggers a draw in Antichess."""
		return False

	def _variant_outcome(self) -> Optional[Outcome]:
		"""Win by losing every piece or having no legal move."""
		if not self.occupied_co[self.turn] or not any(self.generate_legal_moves()):
			return Outcome(Termination.VARIANT_WIN, self.turn)
		return None

class AtomicBoard(BoardState):
	"""Atomic chess where captures explode a three-by-three neighbourhood."""

	uci_variant = "atomic"

	def _after_move(self, move: Move, mover: Color, captured_piece: Optional[Piece], captured_square: Square, captured_promoted: bool) -> None:
		"""Apply an explosion after every capture."""
		if captured_piece is None:
			return
		centre_file = square_file(move.to_square)
		centre_rank = square_rank(move.to_square)
		for file_step in (-1, 0, 1):
			for rank_step in (-1, 0, 1):
				file_index = centre_file + file_step
				rank_index = centre_rank + rank_step
				if not 0 <= file_index < 8 or not 0 <= rank_index < 8:
					continue
				square_index = square(file_index, rank_index)
				piece = self.piece_at(square_index)
				if piece is None:
					continue
				if square_index != move.to_square and piece.piece_type == PAWN:
					continue
				self._board[square_index] = None
				self.promoted &= ~(1 << square_index)
				self.castling_rights &= ~(1 << square_index)

	def is_attacked_by(self, color: Color, target: Square) -> bool:
		"""Adjacent kings shield each other from Atomic check."""
		king = self.king(color)
		if king is not None and max(abs(square_file(king) - square_file(target)), abs(square_rank(king) - square_rank(target))) <= 1:
			return False
		return super().is_attacked_by(color, target)

	def was_into_check(self) -> bool:
		"""Reject self-explosion and allow an immediate opposing-king explosion."""
		if self.king(not self.turn) is None:
			return True
		return self.king(self.turn) is not None and super().was_into_check()

	def _moves_terminated(self) -> bool:
		"""End move generation once a king has exploded."""
		return self.king(WHITE) is None or self.king(BLACK) is None

	def _variant_outcome(self) -> Optional[Outcome]:
		"""Losing a king to an explosion is an immediate loss."""
		white_king = self.king(WHITE)
		black_king = self.king(BLACK)
		if white_king is None and black_king is None:
			return Outcome(Termination.VARIANT_DRAW, None)
		if white_king is None:
			return Outcome(Termination.VARIANT_LOSS, BLACK)
		if black_king is None:
			return Outcome(Termination.VARIANT_LOSS, WHITE)
		return None

	def is_insufficient_material(self) -> bool:
		"""Use conservative Atomic dead-position detection."""
		return len(self.piece_map()) == 2

class Pocket:
	"""Mutable Crazyhouse reserve with piece-type counts."""

	def __init__(self, values: Optional[Counter[int]] = None) -> None:
		"""Initialise pocket counts."""
		self._pieces = Counter(values or {})

	def add(self, piece_type: int) -> None:
		"""Add one piece."""
		self._pieces[piece_type] += 1

	def remove(self, piece_type: int) -> None:
		"""Remove one piece or reject an unavailable drop."""
		if self._pieces[piece_type] <= 0:
			raise ValueError(f"Pocket contains no piece type {piece_type}.")
		self._pieces[piece_type] -= 1

	def count(self, piece_type: int) -> int:
		"""Return one piece count."""
		return self._pieces[piece_type]

	def copy(self) -> Pocket:
		"""Return an independent pocket."""
		return Pocket(self._pieces.copy())

	def __str__(self) -> str:
		"""Return compact uppercase pocket symbols."""
		symbols = {PAWN: "P", KNIGHT: "N", BISHOP: "B", ROOK: "R", QUEEN: "Q"}
		return "".join(symbols[piece_type] * self.count(piece_type) for piece_type in (PAWN, KNIGHT, BISHOP, ROOK, QUEEN))

class CrazyhouseBoard(BoardState):
	"""Crazyhouse chess with drops, pockets and promoted-piece provenance."""

	uci_variant = "crazyhouse"

	def __init__(self, fen: Optional[str] = BoardState.starting_fen, chess960: bool = False) -> None:
		"""Initialise empty pockets before parsing FEN."""
		self.pockets = (Pocket(), Pocket())
		super().__init__(fen, chess960)

	def generate_pseudo_legal_moves(self) -> Iterator[Move]:
		"""Generate ordinary moves followed by legal-geometry drops."""
		yield from super().generate_pseudo_legal_moves()
		for piece_type in (PAWN, KNIGHT, BISHOP, ROOK, QUEEN):
			if self.pockets[self.turn].count(piece_type) <= 0:
				continue
			for square_index in range(64):
				if self.piece_at(square_index) is not None:
					continue
				if piece_type == PAWN and square_rank(square_index) in (0, 7):
					continue
				yield Move(square_index, square_index, drop=piece_type)

	def _before_move(self, move: Move, moving_piece: Optional[Piece], captured_piece: Optional[Piece], captured_square: Square, captured_promoted: bool) -> None:
		"""Consume drops and add captures to the mover's pocket."""
		if move.drop is not None:
			self.pockets[self.turn].remove(move.drop)
		if captured_piece is not None:
			self.pockets[self.turn].add(PAWN if captured_promoted else captured_piece.piece_type)

	def _variant_state(self) -> object:
		"""Return immutable pocket counts."""
		pockets = getattr(self, "pockets", (Pocket(), Pocket()))
		return tuple(tuple(pockets[color].count(piece_type) for piece_type in (PAWN, KNIGHT, BISHOP, ROOK, QUEEN)) for color in (BLACK, WHITE))

	def _restore_variant_state(self, state: object) -> None:
		"""Restore pocket counts."""
		values = state if isinstance(state, tuple) else ((0,) * 5, (0,) * 5)
		self.pockets = (
			Pocket(Counter({piece_type: values[BLACK][index] for index, piece_type in enumerate((PAWN, KNIGHT, BISHOP, ROOK, QUEEN))})),
			Pocket(Counter({piece_type: values[WHITE][index] for index, piece_type in enumerate((PAWN, KNIGHT, BISHOP, ROOK, QUEEN))})),
		)

	def _fen_suffix(self) -> str:
		"""Append bracketed pockets to placement."""
		return f"[{self.pockets[WHITE]}{str(self.pockets[BLACK]).lower()}]"

	def _parse_fen_suffix(self, placement: str) -> str:
		"""Parse bracketed pockets from placement."""
		self.pockets = (Pocket(), Pocket())
		if "[" not in placement:
			return placement
		board_part, pocket_part = placement.split("[", 1)
		if not pocket_part.endswith("]"):
			raise ValueError("Crazyhouse pocket field must end with ']'.")
		for symbol in pocket_part[:-1]:
			piece = Piece.from_symbol(symbol)
			if piece.piece_type == KING:
				raise ValueError("Kings cannot appear in Crazyhouse pockets.")
			self.pockets[piece.color].add(piece.piece_type)
		return board_part

	def is_insufficient_material(self) -> bool:
		"""Drops prevent orthodox insufficient-material draws."""
		return False

class ThreeCheckBoard(BoardState):
	"""Three-Check chess with persistent checks-remaining counters."""

	uci_variant = "3check"

	def __init__(self, fen: Optional[str] = BoardState.starting_fen, chess960: bool = False) -> None:
		"""Initialise check counters before parsing FEN."""
		self.remaining_checks = [3, 3]
		super().__init__(None, chess960)
		if fen is not None:
			self.set_fen(fen)

	def set_fen(self, fen: str) -> None:
		"""Parse Three-Check's counter field between en-passant and clocks."""
		fields = fen.strip().split()
		self.remaining_checks = [3, 3]
		if len(fields) >= 7 and "+" in fields[4]:
			white, black = fields[4].split("+", 1)
			self.remaining_checks = [int(black), int(white)]
			fields = fields[:4] + fields[5:]
		super().set_fen(" ".join(fields))

	def fen(self, shredder: bool = False, en_passant: str = "legal", promoted: Optional[bool] = None) -> str:
		"""Serialise the checks-remaining field in Three-Check notation."""
		base = super().fen(shredder, en_passant, promoted).split()
		base.insert(4, f"{self.remaining_checks[WHITE]}+{self.remaining_checks[BLACK]}")
		return " ".join(base)

	def _after_move(self, move: Move, mover: Color, captured_piece: Optional[Piece], captured_square: Square, captured_promoted: bool) -> None:
		"""Decrement the mover's counter after delivering check."""
		if self.is_check():
			self.remaining_checks[mover] = max(0, self.remaining_checks[mover] - 1)

	def _variant_state(self) -> object:
		"""Return immutable check counters."""
		return tuple(getattr(self, "remaining_checks", (3, 3)))

	def _restore_variant_state(self, state: object) -> None:
		"""Restore check counters."""
		self.remaining_checks = list(state if isinstance(state, tuple) else (3, 3))

	def _moves_terminated(self) -> bool:
		"""Suppress moves following a variant victory."""
		return self._variant_outcome() is not None

	def _variant_outcome(self) -> Optional[Outcome]:
		"""End the game once either player delivers a third check."""
		if self.remaining_checks[WHITE] == 0:
			return Outcome(Termination.VARIANT_LOSS, WHITE)
		if self.remaining_checks[BLACK] == 0:
			return Outcome(Termination.VARIANT_LOSS, BLACK)
		return None

class KingOfTheHillBoard(BoardState):
	"""King of the Hill chess with central-king victory."""

	uci_variant = "kingofthehill"

	def _moves_terminated(self) -> bool:
		"""Suppress moves following a variant victory."""
		return self._variant_outcome() is not None

	def _variant_outcome(self) -> Optional[Outcome]:
		"""Return victory for a king occupying one of four centre squares."""
		centres = {square(3, 3), square(4, 3), square(3, 4), square(4, 4)}
		if self.king(WHITE) in centres:
			return Outcome(Termination.VARIANT_LOSS, WHITE)
		if self.king(BLACK) in centres:
			return Outcome(Termination.VARIANT_LOSS, BLACK)
		return None

class RacingKingsBoard(BoardState):
	"""Racing Kings with no-check moves and an equalising reply for Black."""

	uci_variant = "racingkings"
	starting_fen = "8/8/8/8/8/8/krbnNBRK/qrbnNBRQ w - - 0 1"

	def __init__(self, fen: Optional[str] = None, chess960: bool = False) -> None:
		"""Initialise the Racing Kings array unless an explicit FEN is supplied."""
		super().__init__(self.starting_fen if fen is None else fen, chess960)

	def generate_legal_moves(self) -> Iterator[Move]:
		"""Generate king-safe moves that do not give check."""
		for move in super().generate_legal_moves():
			self._push_unchecked(move)
			gives_check = self.is_check()
			self.pop()
			if not gives_check:
				yield move

	def _moves_terminated(self) -> bool:
		"""Check the finish rule using only geometrical equalising king replies."""
		white_king, black_king = self.king(WHITE), self.king(BLACK)
		if black_king is not None and square_rank(black_king) == 7:
			return True
		if white_king is None or square_rank(white_king) != 7:
			return False
		if self.turn == WHITE:
			return True
		for move in self.generate_pseudo_legal_moves():
			if move.from_square != black_king or square_rank(move.to_square) != 7:
				continue
			self._push_unchecked(move)
			legal = not self.was_into_check() and not self.is_check()
			self.pop()
			if legal:
				return False
		return True

	def _castling_moves(self, king_square: Square) -> Iterator[Move]:
		"""Racing Kings has no castling."""
		return iter(())

	def _variant_outcome(self) -> Optional[Outcome]:
		"""Resolve finish-rank arrivals and White's equalising-reply rule."""
		white_finished = self.king(WHITE) is not None and square_rank(self.king(WHITE) or 0) == 7
		black_finished = self.king(BLACK) is not None and square_rank(self.king(BLACK) or 0) == 7
		if white_finished and black_finished:
			return Outcome(Termination.VARIANT_DRAW, None)
		if black_finished:
			return Outcome(Termination.VARIANT_LOSS, BLACK)
		if white_finished and self.turn == WHITE:
			return Outcome(Termination.VARIANT_LOSS, WHITE)
		if white_finished and self.turn == BLACK:
			can_equalise = any(self.piece_at(move.from_square) == Piece(KING, BLACK) and square_rank(move.to_square) == 7 for move in self.generate_legal_moves())
			if not can_equalise:
				return Outcome(Termination.VARIANT_LOSS, WHITE)
		return None

	def is_insufficient_material(self) -> bool:
		"""Material does not determine Racing Kings outcomes."""
		return False

__all__ = [
	"AntichessBoard", "AtomicBoard", "CrazyhouseBoard", "KingOfTheHillBoard",
	"Pocket", "RacingKingsBoard", "ThreeCheckBoard",
]
