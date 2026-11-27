"""Structured position encoding for AuroraChess Transformer models."""

from __future__ import annotations
from aurorachess import rules as chess
import torch
from dataclasses import dataclass, fields
from typing import Iterable
from aurorachess.variants import VariantDefinition, built_in_variants, get_variant

# -------------------------------------------------------------------------
# Encoding Schema Constants
# -------------------------------------------------------------------------

POSITION_ENCODING_VERSION = "aurora.tokens.v3.control"
HISTORY_LENGTH = 8
SQUARE_COUNT = 64
SEQUENCE_LENGTH = 2 + SQUARE_COUNT + HISTORY_LENGTH
NO_SQUARE = SQUARE_COUNT
OWN_CASTLING_RIGHT = 1
OPPONENT_CASTLING_RIGHT = 2
OWN_PROMOTED_PIECE = 1
OPPONENT_PROMOTED_PIECE = 2
HISTORY_CAPTURE = 1
HISTORY_EN_PASSANT = 2
HISTORY_CASTLING = 4
HISTORY_CHECK = 8
HISTORY_DROP = 16

VARIANT_IDS = {
	"standard": 0,
	"chess960": 1,
	"antichess": 2,
	"atomic": 3,
	"crazyhouse": 4,
	"three-check": 5,
	"king-of-the-hill": 6,
	"racing-kings": 7,
}

_VARIANT_BOARD_TYPES: dict[str, type[chess.Board]] = {
	"standard": chess.Board,
	"chess960": chess.Board,
	"antichess": chess.variant.AntichessBoard,
	"atomic": chess.variant.AtomicBoard,
	"crazyhouse": chess.variant.CrazyhouseBoard,
	"three-check": chess.variant.ThreeCheckBoard,
	"king-of-the-hill": chess.variant.KingOfTheHillBoard,
	"racing-kings": chess.variant.RacingKingsBoard,
}

if set(VARIANT_IDS) != {variant.name for variant in built_in_variants()}:
	raise RuntimeError("Stable Transformer variant IDs must cover every built-in variant exactly.")

# -------------------------------------------------------------------------
# Encoded Position Containers
# -------------------------------------------------------------------------

@dataclass(frozen=True)
class EncodedPosition:
	"""Compact, lossless current-state features plus recent move history."""

	square_pieces: torch.Tensor
	square_promoted: torch.Tensor
	square_castling: torch.Tensor
	square_en_passant: torch.Tensor
	variant_id: int
	side_to_move: int
	halfmove_clock: int
	fullmove_number: int
	repetition_count: int
	can_claim_threefold: bool
	can_claim_fifty_moves: bool
	pocket_counts: torch.Tensor
	checks_remaining: torch.Tensor
	history_from: torch.Tensor
	history_to: torch.Tensor
	history_piece: torch.Tensor
	history_captured: torch.Tensor
	history_promotion: torch.Tensor
	history_flags: torch.Tensor
	history_valid: torch.Tensor
	encoding_version: str = POSITION_ENCODING_VERSION

	def __post_init__(self) -> None:
		"""Validate tensor shapes at the encoding boundary."""
		for name in ("square_pieces", "square_promoted", "square_castling", "square_en_passant"):
			if getattr(self, name).shape != (SQUARE_COUNT,):
				raise ValueError(f"{name} must have shape ({SQUARE_COUNT},).")
		if self.pocket_counts.shape != (2, 5):
			raise ValueError("pocket_counts must have shape (2, 5).")
		if self.checks_remaining.shape != (2,):
			raise ValueError("checks_remaining must have shape (2,).")
		for name in (
			"history_from", "history_to", "history_piece", "history_captured",
			"history_promotion", "history_flags", "history_valid",
		):
			if getattr(self, name).shape != (HISTORY_LENGTH,):
				raise ValueError(f"{name} must have shape ({HISTORY_LENGTH},).")
		if self.encoding_version != POSITION_ENCODING_VERSION:
			raise ValueError(f"Unsupported position encoding version {self.encoding_version!r}.")

	def as_batch(self) -> EncodedPositionBatch:
		"""Return this position as a batch of one."""
		return EncodedPositionBatch.from_positions([self])

@dataclass(frozen=True)
class EncodedPositionBatch:
	"""Batched structured features accepted by the production network path."""

	square_pieces: torch.Tensor
	square_promoted: torch.Tensor
	square_castling: torch.Tensor
	square_en_passant: torch.Tensor
	variant_id: torch.Tensor
	side_to_move: torch.Tensor
	halfmove_clock: torch.Tensor
	fullmove_number: torch.Tensor
	repetition_count: torch.Tensor
	can_claim_threefold: torch.Tensor
	can_claim_fifty_moves: torch.Tensor
	pocket_counts: torch.Tensor
	checks_remaining: torch.Tensor
	history_from: torch.Tensor
	history_to: torch.Tensor
	history_piece: torch.Tensor
	history_captured: torch.Tensor
	history_promotion: torch.Tensor
	history_flags: torch.Tensor
	history_valid: torch.Tensor
	encoding_version: str = POSITION_ENCODING_VERSION

	def __post_init__(self) -> None:
		"""Validate common batch dimensions and schema identity."""
		batch_size = self.square_pieces.shape[0]
		if self.square_pieces.shape != (batch_size, SQUARE_COUNT):
			raise ValueError(f"square_pieces must have shape (batch, {SQUARE_COUNT}).")
		for name in ("square_promoted", "square_castling", "square_en_passant"):
			if getattr(self, name).shape != (batch_size, SQUARE_COUNT):
				raise ValueError(f"{name} must have shape (batch, {SQUARE_COUNT}).")
		for name in (
			"variant_id", "side_to_move", "halfmove_clock", "fullmove_number",
			"repetition_count", "can_claim_threefold", "can_claim_fifty_moves",
		):
			if getattr(self, name).shape != (batch_size,):
				raise ValueError(f"{name} must have shape (batch,).")
		if self.pocket_counts.shape != (batch_size, 2, 5):
			raise ValueError("pocket_counts must have shape (batch, 2, 5).")
		if self.checks_remaining.shape != (batch_size, 2):
			raise ValueError("checks_remaining must have shape (batch, 2).")
		for name in (
			"history_from", "history_to", "history_piece", "history_captured",
			"history_promotion", "history_flags", "history_valid",
		):
			if getattr(self, name).shape != (batch_size, HISTORY_LENGTH):
				raise ValueError(f"{name} must have shape (batch, {HISTORY_LENGTH}).")
		if self.encoding_version != POSITION_ENCODING_VERSION:
			raise ValueError(f"Unsupported position encoding version {self.encoding_version!r}.")

	@property
	def batch_size(self) -> int:
		"""Return the number of positions in the batch."""
		return self.square_pieces.shape[0]

	@property
	def device(self) -> torch.device:
		"""Return the device containing the encoded tensors."""
		return self.square_pieces.device

	def to(self, device: torch.device | str, non_blocking: bool = False) -> EncodedPositionBatch:
		"""Move all encoded tensors to one device."""
		values = {
			field.name: (
				getattr(self, field.name).to(device, non_blocking=non_blocking)
				if isinstance(getattr(self, field.name), torch.Tensor)
				else getattr(self, field.name)
			)
			for field in fields(self)
		}
		return EncodedPositionBatch(**values)

	@classmethod
	def from_positions(cls, positions: Iterable[EncodedPosition]) -> EncodedPositionBatch:
		"""Stack encoded positions without changing their field meanings."""
		items = list(positions)
		if not items:
			raise ValueError("Cannot construct an EncodedPositionBatch from no positions.")
		if any(item.encoding_version != POSITION_ENCODING_VERSION for item in items):
			raise ValueError("All positions must use the current position encoding version.")
		tensor_names = (
			"square_pieces", "square_promoted", "square_castling", "square_en_passant",
			"pocket_counts", "checks_remaining", "history_from", "history_to",
			"history_piece", "history_captured", "history_promotion", "history_flags",
			"history_valid",
		)
		scalar_names = (
			"variant_id", "side_to_move", "halfmove_clock", "fullmove_number",
			"repetition_count", "can_claim_threefold", "can_claim_fifty_moves",
		)
		values = {
			name: torch.stack([getattr(item, name) for item in items])
			for name in tensor_names
		}
		for name in scalar_names:
			values[name] = torch.tensor([getattr(item, name) for item in items], dtype=torch.long)
		return cls(
			square_pieces=values["square_pieces"],
			square_promoted=values["square_promoted"],
			square_castling=values["square_castling"],
			square_en_passant=values["square_en_passant"],
			variant_id=values["variant_id"],
			side_to_move=values["side_to_move"],
			halfmove_clock=values["halfmove_clock"],
			fullmove_number=values["fullmove_number"],
			repetition_count=values["repetition_count"],
			can_claim_threefold=values["can_claim_threefold"],
			can_claim_fifty_moves=values["can_claim_fifty_moves"],
			pocket_counts=values["pocket_counts"],
			checks_remaining=values["checks_remaining"],
			history_from=values["history_from"],
			history_to=values["history_to"],
			history_piece=values["history_piece"],
			history_captured=values["history_captured"],
			history_promotion=values["history_promotion"],
			history_flags=values["history_flags"],
			history_valid=values["history_valid"],
		)

# -------------------------------------------------------------------------
# Position Encoder
# -------------------------------------------------------------------------

class PositionEncoder:
	"""Encode every registered AuroraChess variant into Transformer features."""

	def __init__(self, variant: VariantDefinition | str | None = None) -> None:
		"""Initialise the encoder for one registered variant."""
		self.variant = get_variant(variant) if isinstance(variant, str) or variant is None else variant
		self.variant_id = VARIANT_IDS[self.variant.name]

	def _validate_board(self, board: chess.Board) -> None:
		"""Reject boards whose rules do not match the configured variant token."""
		expected_type = _VARIANT_BOARD_TYPES[self.variant.name]
		if self.variant.name == "standard":
			compatible = type(board) is chess.Board and not board.chess960
		elif self.variant.name == "chess960":
			compatible = type(board) is chess.Board and board.chess960
		else:
			compatible = isinstance(board, expected_type)
		if compatible:
			return
		from aurorachess.errors import BoardEnvironmentError
		raise BoardEnvironmentError(
			message="Board rules do not match the configured position encoder.",
			code="ERR-ENV-001",
			details=(
				f"Encoder variant '{self.variant.name}' cannot encode board type "
				f"{type(board).__name__} with chess960={getattr(board, 'chess960', False)}."
			),
			context={
				"encoder_variant": self.variant.name,
				"board_type": type(board).__name__,
				"board_chess960": bool(getattr(board, "chess960", False)),
			},
			resolution="Construct the board through the matching AuroraChess variant definition before encoding it.",
		)

	@staticmethod
	def _orient_square(square: chess.Square, turn: chess.Color) -> int:
		"""Orient a square by rank from the current player's perspective."""
		file_index = chess.square_file(square)
		rank_index = chess.square_rank(square)
		if turn == chess.BLACK:
			rank_index = 7 - rank_index
		return rank_index * 8 + file_index

	@staticmethod
	def _repetition_count(board: chess.Board) -> int:
		"""Return the greatest currently established repetition count up to five."""
		for count in range(5, 1, -1):
			if board.is_repetition(count=count):
				return count
		return 1

	def _encode_history(self, board: chess.Board) -> tuple[torch.Tensor, ...]:
		"""Encode the eight most recent plies, most recent first."""
		history_from = torch.full((HISTORY_LENGTH,), NO_SQUARE, dtype=torch.long)
		history_to = torch.full((HISTORY_LENGTH,), NO_SQUARE, dtype=torch.long)
		history_piece = torch.zeros(HISTORY_LENGTH, dtype=torch.long)
		history_captured = torch.zeros(HISTORY_LENGTH, dtype=torch.long)
		history_promotion = torch.zeros(HISTORY_LENGTH, dtype=torch.long)
		history_flags = torch.zeros(HISTORY_LENGTH, dtype=torch.long)
		history_valid = torch.zeros(HISTORY_LENGTH, dtype=torch.bool)
		turn = board.turn
		for index, (move, features) in enumerate(zip(reversed(board.move_stack[-HISTORY_LENGTH:]), reversed(board._move_features[-HISTORY_LENGTH:]))):
			moved_piece_type, captured_piece_type, capture, en_passant, castling, check = features
			flags = (HISTORY_CAPTURE if capture else 0) | (HISTORY_EN_PASSANT if en_passant else 0) | (HISTORY_CASTLING if castling else 0) | (HISTORY_CHECK if check else 0) | (HISTORY_DROP if move.drop is not None else 0)
			if move.drop is None:
				history_from[index] = self._orient_square(move.from_square, turn)
			history_to[index] = self._orient_square(move.to_square, turn)
			history_piece[index] = moved_piece_type
			history_captured[index] = captured_piece_type
			history_promotion[index] = move.promotion or move.drop or 0
			history_flags[index] = flags
			history_valid[index] = True
		return (
			history_from, history_to, history_piece, history_captured,
			history_promotion, history_flags, history_valid,
		)

	def encode(self, board: chess.Board) -> EncodedPosition:
		"""Encode a board without discarding variant or draw-rule state."""
		self._validate_board(board)
		turn = board.turn
		square_pieces = torch.zeros(SQUARE_COUNT, dtype=torch.long)
		square_promoted = torch.zeros(SQUARE_COUNT, dtype=torch.long)
		square_castling = torch.zeros(SQUARE_COUNT, dtype=torch.long)
		square_en_passant = torch.zeros(SQUARE_COUNT, dtype=torch.long)
		promoted = getattr(board, "promoted", chess.BB_EMPTY)
		castling_rights = getattr(board, "castling_rights", chess.BB_EMPTY)
		for square, piece in board.piece_map().items():
			oriented_square = self._orient_square(square, turn)
			is_own_piece = piece.color == turn
			square_pieces[oriented_square] = piece.piece_type if is_own_piece else piece.piece_type + 6
			if promoted & chess.BB_SQUARES[square]:
				square_promoted[oriented_square] = OWN_PROMOTED_PIECE if is_own_piece else OPPONENT_PROMOTED_PIECE
			if castling_rights & chess.BB_SQUARES[square]:
				square_castling[oriented_square] = OWN_CASTLING_RIGHT if is_own_piece else OPPONENT_CASTLING_RIGHT
		if board.ep_square is not None:
			square_en_passant[self._orient_square(board.ep_square, turn)] = 1
		pocket_counts = torch.zeros((2, 5), dtype=torch.long)
		pockets = getattr(board, "pockets", None)
		if pockets is not None:
			for piece_index, piece_type in enumerate((chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)):
				pocket_counts[0, piece_index] = pockets[turn].count(piece_type)
				pocket_counts[1, piece_index] = pockets[not turn].count(piece_type)
		checks_remaining = torch.full((2,), 3, dtype=torch.long)
		remaining_checks = getattr(board, "remaining_checks", None)
		if remaining_checks is not None:
			checks_remaining[0] = remaining_checks[turn]
			checks_remaining[1] = remaining_checks[not turn]
		history = self._encode_history(board)
		return EncodedPosition(
			square_pieces=square_pieces,
			square_promoted=square_promoted,
			square_castling=square_castling,
			square_en_passant=square_en_passant,
			variant_id=self.variant_id,
			side_to_move=int(turn),
			halfmove_clock=int(board.halfmove_clock),
			fullmove_number=int(board.fullmove_number),
			repetition_count=self._repetition_count(board),
			can_claim_threefold=bool(board.can_claim_threefold_repetition()),
			can_claim_fifty_moves=bool(board.can_claim_fifty_moves()),
			pocket_counts=pocket_counts,
			checks_remaining=checks_remaining,
			history_from=history[0],
			history_to=history[1],
			history_piece=history[2],
			history_captured=history[3],
			history_promotion=history[4],
			history_flags=history[5],
			history_valid=history[6],
		)

	def encode_batch(self, boards: Iterable[chess.Board]) -> EncodedPositionBatch:
		"""Encode several positions into one structured batch."""
		return EncodedPositionBatch.from_positions(self.encode(board) for board in boards)
