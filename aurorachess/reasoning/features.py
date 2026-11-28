"""Objective chess feature detection for AuroraChess reasoning events."""

from __future__ import annotations
from aurorachess import rules as chess
from dataclasses import dataclass


# -------------------------------------------------------------------------
# Move Feature Detection
# -------------------------------------------------------------------------

@dataclass(frozen=True)
class MoveFeatures:
	"""Objectively verifiable properties of one legal move."""

	gives_check: bool = False
	is_capture: bool = False
	is_castling: bool = False
	is_promotion: bool = False
	answers_check: bool = False
	preserves_castling: bool = False

	@property
	def reason_codes(self) -> tuple[str, ...]:
		"""Return stable reason identifiers for renderers and diagnostics."""
		codes = []
		for name in (
			"gives_check", "is_capture", "is_castling", "is_promotion",
			"answers_check", "preserves_castling",
		):
			if getattr(self, name):
				codes.append(name)
		return tuple(codes)

	def to_dict(self) -> dict[str, bool]:
		"""Return all detected facts, including false values for auditability."""
		return {
			"gives_check": self.gives_check,
			"is_capture": self.is_capture,
			"is_castling": self.is_castling,
			"is_promotion": self.is_promotion,
			"answers_check": self.answers_check,
			"preserves_castling": self.preserves_castling,
		}

	def reason_codes_against(self, alternative: MoveFeatures | None) -> tuple[str, ...]:
		"""Return verified move features absent from a searched alternative.

		Args:
			alternative:
			  - What it does: Provides the comparison move's features.
			  - Accepted values: Detected features or None if no comparison is available.
			  - Default: Required.

		Examples:
			MoveFeatures(gives_check=True).reason_codes_against(MoveFeatures())
		"""
		if alternative is None:
			return ()
		return tuple(code for code in self.reason_codes if not getattr(alternative, code))


def detect_move_features(board: chess.Board, move: chess.Move) -> MoveFeatures:
	"""Detect conservative, directly verifiable properties of a legal move."""
	if move not in board.legal_moves:
		return MoveFeatures()
	answers_check = board.is_check()
	is_capture = board.is_capture(move)
	is_castling = board.is_castling(move)
	is_promotion = move.promotion is not None
	side = board.turn
	had_kingside = board.has_kingside_castling_rights(side)
	had_queenside = board.has_queenside_castling_rights(side)
	after = board.copy(stack=False)
	after.push(move)
	gives_check = after.is_check()
	preserves_castling = (
		(had_kingside or had_queenside)
		and (not had_kingside or after.has_kingside_castling_rights(side))
		and (not had_queenside or after.has_queenside_castling_rights(side))
	)
	return MoveFeatures(
		gives_check=gives_check,
		is_capture=is_capture,
		is_castling=is_castling,
		is_promotion=is_promotion,
		answers_check=answers_check,
		preserves_castling=preserves_castling,
	)
