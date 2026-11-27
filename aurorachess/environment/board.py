"""Board state tensor encoder and bidirectional move encoding mapping."""

from __future__ import annotations
import torch
from aurorachess import rules as chess
from typing import List, Dict, Tuple, Optional
from aurorachess.variants import VariantDefinition, get_variant

# -------------------------------------------------------------------------
# Board State Tensor Encoder
# -------------------------------------------------------------------------

class BoardEncoder:
	"""Encodes chess boards into neural network input tensors."""

	__slots__ = ('_buffer', 'variant', 'input_planes')

	def __init__(self, variant: VariantDefinition | str | None = None) -> None:
		"""Initialise an encoder using the active variant's feature layout."""
		self.variant = get_variant(variant) if isinstance(variant, str) or variant is None else variant
		self.input_planes = self.variant.input_planes
		self._buffer = torch.zeros((self.input_planes, 8, 8), dtype=torch.float32)

	PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)

	@torch.no_grad()
	def encode(self, board: chess.Board, out: Optional[torch.Tensor] = None) -> torch.Tensor:
		"""Encodes a single chess board from the perspective of the current player."""
		planes = out if out is not None else self._buffer
		planes.zero_()
		turn = board.turn
		opp = not turn
		for p_idx, p_type in enumerate(self.PIECE_TYPES):
			for sq in board.pieces(p_type, turn):
				rank = (sq >> 3) if turn == chess.WHITE else 7 - (sq >> 3)
				file = sq & 7
				planes[p_idx, rank, file] = 1.0
			for sq in board.pieces(p_type, opp):
				rank = (sq >> 3) if turn == chess.WHITE else 7 - (sq >> 3)
				file = sq & 7
				planes[p_idx + 6, rank, file] = 1.0
		w_kingside = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
		w_queenside = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
		b_kingside = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
		b_queenside = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0
		if turn == chess.WHITE:
			planes[12].fill_(w_kingside)
			planes[13].fill_(w_queenside)
			planes[14].fill_(b_kingside)
			planes[15].fill_(b_queenside)
		else:
			planes[12].fill_(b_kingside)
			planes[13].fill_(b_queenside)
			planes[14].fill_(w_kingside)
			planes[15].fill_(w_queenside)
		if board.ep_square is not None:
			ep_rank = board.ep_square >> 3
			ep_file = board.ep_square & 7
			if turn == chess.BLACK:
				ep_rank = 7 - ep_rank
			planes[16, ep_rank, ep_file] = 1.0
		planes[17].fill_(1.0 if turn == chess.WHITE else 0.0)
		planes[18].fill_(board.halfmove_clock / 100.0)
		planes[19].fill_(board.fullmove_number / 200.0)
		if self.variant.has_check_counters:
			remaining = getattr(board, "remaining_checks", (3, 3))
			own_remaining = remaining[int(turn)]
			opponent_remaining = remaining[int(not turn)]
			planes[20].fill_((3 - own_remaining) / 3.0)
			planes[21].fill_((3 - opponent_remaining) / 3.0)
		if self.variant.has_pockets:
			pockets = getattr(board, "pockets", None)
			if pockets is None:
				from aurorachess.errors import BoardEnvironmentError
				raise BoardEnvironmentError(
					message="Crazyhouse encoding requires board pocket information.",
					code="ERR-ENV-005",
					details="The active variant is Crazyhouse but the supplied board has no pockets attribute.",
					context={"board_type": type(board).__name__},
					resolution="Create boards through the central Crazyhouse variant registry.",
				)
			for index, piece_type in enumerate((chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)):
				own_count = pockets[turn].count(piece_type)
				opponent_count = pockets[not turn].count(piece_type)
				planes[20 + index].fill_(own_count / 16.0)
				planes[25 + index].fill_(opponent_count / 16.0)
			for square in chess.scan_reversed(getattr(board, "promoted", chess.BB_EMPTY)):
				piece = board.piece_at(square)
				if piece is None:
					continue
				rank = (square >> 3) if turn == chess.WHITE else 7 - (square >> 3)
				file = square & 7
				planes[30 if piece.color == turn else 31, rank, file] = 1.0
		return planes.clone() if out is None else planes

	@torch.no_grad()
	def encode_batch(self, boards: List[chess.Board]) -> torch.Tensor:
		"""Encodes a list of chess boards."""
		if not boards:
			return torch.empty((0, self.input_planes, 8, 8), dtype=torch.float32)
		batch = torch.zeros((len(boards), self.input_planes, 8, 8), dtype=torch.float32)
		for i, b in enumerate(boards):
			self.encode(b, out=batch[i])
		return batch

# -------------------------------------------------------------------------
# Move Encoder Subsystem (4672 Action Space)
# -------------------------------------------------------------------------

class MoveEncoder:
	"""Bidirectional mapping between chess.Move and policy indices (0-4671)."""

	POLICY_SIZE: int = 4672
	ANTICHESS_POLICY_SIZE: int = 4864
	CRAZYHOUSE_POLICY_SIZE: int = 4992

	_DIRECTIONS = [
		(0, 1), (1, 1), (1, 0), (1, -1),
		(0, -1), (-1, -1), (-1, 0), (-1, 1),
	]

	_KNIGHT_MOVES = [
		(2, 1), (2, -1), (-2, 1), (-2, -1),
		(1, 2), (1, -2), (-1, 2), (-1, -2),
	]

	_UNDERPROMOTION_PIECES = [chess.KNIGHT, chess.BISHOP, chess.ROOK]

	__slots__ = (
		'_direction_to_idx', '_knight_to_idx',
		'_idx_to_direction', '_idx_to_knight', '_mask_buffer', 'variant', 'policy_size'
	)

	def __init__(self, variant: VariantDefinition | str | None = None) -> None:
		"""Initialise an action encoder using the active variant's policy layout."""
		self.variant = get_variant(variant) if isinstance(variant, str) or variant is None else variant
		self.policy_size = self.variant.policy_size
		self._direction_to_idx: Dict[Tuple[int, int], int] = {
			d: i for i, d in enumerate(self._DIRECTIONS)
		}
		self._knight_to_idx: Dict[Tuple[int, int], int] = {
			m: i for i, m in enumerate(self._KNIGHT_MOVES)
		}
		self._idx_to_direction = dict(enumerate(self._DIRECTIONS))
		self._idx_to_knight = dict(enumerate(self._KNIGHT_MOVES))
		self._mask_buffer = torch.zeros(self.policy_size, dtype=torch.float32)

	@staticmethod
	def _flip_rank(rank: int, turn: chess.Color) -> int:
		"""Flip rank for Black's perspective."""
		return (7 - rank) if turn == chess.BLACK else rank

	def _to_perspective(
		self, move: chess.Move, turn: chess.Color
	) -> Tuple[int, int, int, int]:
		"""Convert a move's squares to the current player's perspective."""
		from_file = chess.square_file(move.from_square)
		from_rank = self._flip_rank(chess.square_rank(move.from_square), turn)
		to_file = chess.square_file(move.to_square)
		to_rank = self._flip_rank(chess.square_rank(move.to_square), turn)
		return from_file, from_rank, to_file, to_rank

	def encode(self, move: chess.Move, board: chess.Board) -> int:
		"""Encode a chess move into a policy index (0-4671)."""
		if move.drop is not None:
			if not self.variant.has_pockets:
				from aurorachess.errors import BoardEnvironmentError
				raise BoardEnvironmentError(
					message=f"Cannot encode drop move {move} outside Crazyhouse.",
					code="ERR-ENV-001",
					details="Drop moves require the Crazyhouse action layout.",
					context={"move": str(move), "variant": self.variant.name},
					resolution="Use the active variant's MoveEncoder with a Crazyhouse board.",
				)
			rank = self._flip_rank(chess.square_rank(move.to_square), board.turn)
			return int(self.POLICY_SIZE + (move.drop - 1) * 64 + rank * 8 + chess.square_file(move.to_square))
		turn = board.turn
		from_file = move.from_square & 7
		from_rank = move.from_square >> 3
		to_file = move.to_square & 7
		to_rank = move.to_square >> 3
		if turn == chess.BLACK:
			from_rank = 7 - from_rank
			to_rank = 7 - to_rank
		from_sq_idx = from_rank * 8 + from_file
		dx = to_file - from_file
		dy = to_rank - from_rank
		if move.promotion == chess.KING:
			if not self.variant.has_king_promotions:
				from aurorachess.errors import BoardEnvironmentError
				raise BoardEnvironmentError(
					message=f"Cannot encode king promotion {move} outside Antichess.",
					code="ERR-ENV-001",
					details="Only Antichess allows promotion to a king.",
					context={"move": str(move), "variant": self.variant.name},
					resolution="Use an Antichess board and its registered action layout.",
				)
			return int(self.POLICY_SIZE + from_sq_idx * 3 + (dx + 1))
		if move.promotion is not None and move.promotion != chess.QUEEN:
			dir_idx = dx + 1
			piece_idx = self._UNDERPROMOTION_PIECES.index(move.promotion)
			move_type = 64 + dir_idx * 3 + piece_idx
		else:
			knight_idx = self._knight_to_idx.get((dx, dy))
			if knight_idx is not None:
				move_type = 56 + knight_idx
			else:
				dist = max(abs(dx), abs(dy))
				if dist == 0:
					from aurorachess.errors import BoardEnvironmentError
					raise BoardEnvironmentError(
						message=f"Cannot encode null move {move}.",
						code="ERR-ENV-001",
						details=f"The move {move} has zero displacement (dx=0, dy=0).",
						context={"move": str(move), "dx": dx, "dy": dy},
						resolution="Provide a valid chess move with non-zero distance.",
					)
				step_x = dx // dist
				step_y = dy // dist
				direction_index = self._direction_to_idx.get((step_x, step_y))
				if direction_index is None:
					from aurorachess.errors import BoardEnvironmentError
					raise BoardEnvironmentError(
						message=f"Cannot encode move {move} with invalid direction vector.",
						code="ERR-ENV-001",
						details=f"Direction vector ({step_x}, {step_y}) is not a recognised queen/sliding direction.",
						context={"move": str(move), "step_x": step_x, "step_y": step_y},
						resolution="Verify move geometry follows valid chess sliding or jump paths.",
					)
				move_type = direction_index * 7 + (dist - 1)
		index = from_sq_idx * 73 + move_type
		assert 0 <= index < self.POLICY_SIZE, (
			f"[ERR-ENV-001] Move {move} produced out-of-range policy index {index} "
			f"(from_sq_idx={from_sq_idx}, move_type={move_type})"
		)
		return int(index)

	def decode(self, index: int, board: chess.Board) -> chess.Move:
		"""Decode a policy index (0-4671) back into a chess.Move."""
		if not 0 <= index < self.policy_size:
			from aurorachess.errors import BoardEnvironmentError
			raise BoardEnvironmentError(
				message=f"Policy index {index} is out of range.",
				code="ERR-ENV-002",
				details=f"Expected policy index in range [0, {self.policy_size}), but received {index}.",
				context={"index": index, "max_size": self.policy_size},
				resolution="Ensure index is produced by the active variant's policy output tensor.",
			)
		if index >= self.POLICY_SIZE:
			if self.variant.has_king_promotions:
				promotion_index = index - self.POLICY_SIZE
				if not 0 <= promotion_index < 64 * 3:
					raise ValueError(f"Invalid Antichess promotion policy index {index}.")
				from_sq_idx = promotion_index // 3
				dx = promotion_index % 3 - 1
				from_rank_p = from_sq_idx // 8
				from_file = from_sq_idx % 8
				to_rank_p = from_rank_p + 1
				from_rank = self._flip_rank(from_rank_p, board.turn)
				to_rank = self._flip_rank(to_rank_p, board.turn)
				return chess.Move(chess.square(from_file, from_rank), chess.square(from_file + dx, to_rank), chess.KING)
			if self.variant.has_pockets:
				drop_index = index - self.POLICY_SIZE
				piece_type = drop_index // 64 + 1
				square_index = drop_index % 64
				rank = self._flip_rank(square_index // 8, board.turn)
				return chess.Move(chess.square(square_index % 8, rank), chess.square(square_index % 8, rank), drop=piece_type)
		turn = board.turn
		from_sq_idx = index // 73
		move_type = index % 73
		from_rank_p = from_sq_idx // 8
		from_file = from_sq_idx % 8
		promotion: Optional[int] = None
		if move_type >= 64:
			sub_idx = move_type - 64
			dir_idx = sub_idx // 3
			piece_idx = sub_idx % 3
			dx = dir_idx - 1
			dy = 1
			promotion = self._UNDERPROMOTION_PIECES[piece_idx]
		elif move_type >= 56:
			dx, dy = self._idx_to_knight[move_type - 56]
		else:
			dir_idx = move_type // 7
			dist = (move_type % 7) + 1
			step_x, step_y = self._idx_to_direction[dir_idx]
			dx = step_x * dist
			dy = step_y * dist
		to_rank_p = from_rank_p + dy
		to_file = from_file + dx
		from_rank = self._flip_rank(from_rank_p, turn)
		to_rank = self._flip_rank(to_rank_p, turn)
		from_square = chess.square(from_file, from_rank)
		to_square = chess.square(to_file, to_rank)
		if promotion is None:
			piece = board.piece_at(from_square)
			if piece is not None and piece.piece_type == chess.PAWN:
				if (turn == chess.WHITE and to_rank == 7) or (
					turn == chess.BLACK and to_rank == 0
				):
					promotion = chess.QUEEN
		return chess.Move(from_square, to_square, promotion)

	@torch.no_grad()
	def get_legal_move_mask(self, board: chess.Board, out: Optional[torch.Tensor] = None) -> torch.Tensor:
		"""Return a float32 tensor of shape (4672,) marking legal moves with 1.0."""
		mask = out if out is not None else self._mask_buffer
		mask.zero_()
		indices = [self.encode(move, board) for move in board.legal_moves]
		if indices:
			mask[indices] = 1.0
		return mask.clone() if out is None else mask

	def encode_legal_moves(self, board: chess.Board) -> Dict[chess.Move, int]:
		"""Map all legal moves to their policy indices."""
		return {move: self.encode(move, board) for move in board.legal_moves}
