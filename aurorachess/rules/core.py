from __future__ import annotations
"""Independently authored chess board, move, notation and outcome rules."""

from dataclasses import dataclass, replace
from enum import Enum, auto
from random import Random
from typing import Iterable, Iterator, Optional, Sequence, overload

WHITE = True
BLACK = False
Color = bool
Square = int
PAWN = 1
KNIGHT = 2
BISHOP = 3
ROOK = 4
QUEEN = 5
KING = 6
PIECE_TYPES = (PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING)
BB_EMPTY = 0
BB_SQUARES = tuple(1 << square_index for square_index in range(64))
FILE_NAMES = "abcdefgh"
RANK_NAMES = "12345678"
SQUARE_NAMES = tuple(f"{FILE_NAMES[file]}{RANK_NAMES[rank]}" for rank in range(8) for file in range(8))
STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
_PIECE_SYMBOLS = {PAWN: "p", KNIGHT: "n", BISHOP: "b", ROOK: "r", QUEEN: "q", KING: "k"}
_SYMBOL_PIECES = {symbol: piece_type for piece_type, symbol in _PIECE_SYMBOLS.items()}
_KNIGHT_STEPS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
_KING_STEPS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
_BISHOP_STEPS = ((1, 1), (1, -1), (-1, -1), (-1, 1))
_ROOK_STEPS = ((0, 1), (1, 0), (0, -1), (-1, 0))
_CENTRE = {27, 28, 35, 36}

def square(file_index: int, rank_index: int) -> Square:
	"""Return a square index for zero-based file and rank coordinates."""
	if not 0 <= file_index < 8 or not 0 <= rank_index < 8:
		raise ValueError(f"Square coordinates are outside the board: file={file_index}, rank={rank_index}.")
	return rank_index * 8 + file_index

def square_file(square_index: Square) -> int:
	"""Return a square's zero-based file."""
	return square_index & 7

def square_rank(square_index: Square) -> int:
	"""Return a square's zero-based rank."""
	return square_index >> 3

def parse_square(name: str) -> Square:
	"""Parse algebraic square coordinates."""
	if len(name) != 2 or name[0] not in FILE_NAMES or name[1] not in RANK_NAMES:
		raise ValueError(f"Invalid square name {name!r}.")
	return square(FILE_NAMES.index(name[0]), RANK_NAMES.index(name[1]))

def square_name(square_index: Square) -> str:
	"""Return algebraic coordinates for a square."""
	if not 0 <= square_index < 64:
		raise ValueError(f"Invalid square index {square_index}.")
	return SQUARE_NAMES[square_index]

def scan_reversed(bitboard: int) -> Iterator[Square]:
	"""Yield set squares from highest to lowest index."""
	while bitboard:
		square_index = bitboard.bit_length() - 1
		yield square_index
		bitboard ^= 1 << square_index

for _square_name in SQUARE_NAMES:
	globals()[_square_name.upper()] = parse_square(_square_name)
	globals()[f"BB_{_square_name.upper()}"] = 1 << parse_square(_square_name)

@dataclass(frozen=True, slots=True)
class Piece:
	"""A coloured chess piece."""

	piece_type: int
	color: Color

	def __post_init__(self) -> None:
		"""Validate the compact piece representation."""
		if self.piece_type not in PIECE_TYPES:
			raise ValueError(f"Invalid piece type {self.piece_type}.")

	def symbol(self) -> str:
		"""Return the FEN symbol for this piece."""
		symbol = _PIECE_SYMBOLS[self.piece_type]
		return symbol.upper() if self.color == WHITE else symbol

	def unicode_symbol(self) -> str:
		"""Return the standard Unicode chess glyph."""
		glyphs = "♙♘♗♖♕♔" if self.color == WHITE else "♟♞♝♜♛♚"
		return glyphs[self.piece_type - 1]

	@classmethod
	def from_symbol(cls, symbol: str) -> Piece:
		"""Construct a piece from one FEN symbol."""
		if len(symbol) != 1 or symbol.lower() not in _SYMBOL_PIECES:
			raise ValueError(f"Invalid piece symbol {symbol!r}.")
		return cls(_SYMBOL_PIECES[symbol.lower()], symbol.isupper())

@dataclass(frozen=True, slots=True)
class Move:
	"""A coordinate move, promotion or Crazyhouse drop."""

	from_square: Square
	to_square: Square
	promotion: Optional[int] = None
	drop: Optional[int] = None

	def __post_init__(self) -> None:
		"""Validate squares and optional piece types."""
		if not 0 <= self.from_square < 64 or not 0 <= self.to_square < 64:
			raise ValueError("Move squares must be in the range 0 to 63.")
		if self.promotion is not None and self.promotion not in PIECE_TYPES:
			raise ValueError(f"Invalid promotion piece type {self.promotion}.")
		if self.drop is not None and self.drop not in (PAWN, KNIGHT, BISHOP, ROOK, QUEEN):
			raise ValueError(f"Invalid drop piece type {self.drop}.")

	def uci(self, chess960: Optional[bool] = None) -> str:
		"""Return coordinate notation, including drops and promotions."""
		if self == Move.null():
			return "0000"
		if self.drop is not None:
			return f"{_PIECE_SYMBOLS[self.drop].upper()}@{square_name(self.to_square)}"
		text = square_name(self.from_square) + square_name(self.to_square)
		return text + (_PIECE_SYMBOLS[self.promotion] if self.promotion is not None else "")

	def __str__(self) -> str:
		"""Return UCI notation."""
		return self.uci()

	@classmethod
	def from_uci(cls, text: str) -> Move:
		"""Parse standard coordinate move notation or a piece drop."""
		text = text.strip()
		if text == "0000":
			return cls.null()
		if len(text) == 4 and text[1] == "@":
			piece_type = _SYMBOL_PIECES.get(text[0].lower())
			if piece_type not in (PAWN, KNIGHT, BISHOP, ROOK, QUEEN):
				raise ValueError(f"Invalid drop move {text!r}.")
			to_square = parse_square(text[2:].lower())
			return cls(to_square, to_square, drop=piece_type)
		if len(text) not in (4, 5):
			raise ValueError(f"Invalid UCI move {text!r}.")
		from_square = parse_square(text[:2].lower())
		to_square = parse_square(text[2:4].lower())
		promotion = None
		if len(text) == 5:
			promotion = _SYMBOL_PIECES.get(text[4].lower())
			if promotion not in (KNIGHT, BISHOP, ROOK, QUEEN, KING):
				raise ValueError(f"Invalid promotion in UCI move {text!r}.")
		return cls(from_square, to_square, promotion)

	@classmethod
	def null(cls) -> Move:
		"""Return the conventional null-move marker."""
		return cls(0, 0)

class Termination(Enum):
	"""Reasons a game can end."""

	CHECKMATE = auto()
	STALEMATE = auto()
	INSUFFICIENT_MATERIAL = auto()
	SEVENTYFIVE_MOVES = auto()
	FIVEFOLD_REPETITION = auto()
	FIFTY_MOVES = auto()
	THREEFOLD_REPETITION = auto()
	VARIANT_WIN = auto()
	VARIANT_LOSS = auto()
	VARIANT_DRAW = auto()

@dataclass(frozen=True, slots=True)
class Outcome:
	"""A terminal winner and its reason, with None representing a draw."""

	termination: Termination
	winner: Optional[Color]

@dataclass(frozen=True, slots=True)
class _Snapshot:
	"""Complete reversible state captured before one move."""

	board: tuple[Optional[Piece], ...]
	turn: Color
	castling_rights: int
	ep_square: Optional[Square]
	halfmove_clock: int
	fullmove_number: int
	promoted: int
	variant_state: object
	position_key_count: int

class LegalMoveView(Sequence[Move]):
	"""A fresh, immutable view of moves legal in the current position."""

	def __init__(self, board: BoardState) -> None:
		"""Generate the current legal moves."""
		self._moves = tuple(board.generate_legal_moves())

	def __iter__(self) -> Iterator[Move]:
		"""Iterate over legal moves."""
		return iter(self._moves)

	def __len__(self) -> int:
		"""Return the move count."""
		return len(self._moves)

	@overload
	def __getitem__(self, index: int) -> Move: ...

	@overload
	def __getitem__(self, index: slice) -> Sequence[Move]: ...

	def __getitem__(self, index: int | slice) -> Move | Sequence[Move]:
		"""Return one move or a slice."""
		return self._moves[index]

	def __contains__(self, move: object) -> bool:
		"""Report whether a move is legal."""
		return move in self._moves

class BoardState:
	"""Mutable chess state with reversible moves and complete legal-move checks."""

	starting_fen = STARTING_FEN
	uci_variant = "chess"
	one_king = True
	connected_kings = False
	captures_compulsory = False

	def __init__(self, fen: Optional[str] = STARTING_FEN, chess960: bool = False) -> None:
		"""Initialise a standard or Chess960-capable board."""
		self.chess960 = chess960
		self._board: list[Optional[Piece]] = [None] * 64
		self.turn: Color = WHITE
		self.castling_rights = BB_EMPTY
		self.ep_square: Optional[Square] = None
		self.halfmove_clock = 0
		self.fullmove_number = 1
		self.promoted = BB_EMPTY
		self.move_stack: list[Move] = []
		self._stack: list[_Snapshot] = []
		self._position_keys: list[tuple[object, ...]] = []
		self._move_features: list[tuple[int, int, bool, bool, bool, bool]] = []
		self._position_counts: dict[tuple[object, ...], int] = {}
		if fen is not None:
			self.set_fen(fen)
		else:
			self.clear()

	@property
	def legal_moves(self) -> LegalMoveView:
		"""Return moves legal for the side to move."""
		return LegalMoveView(self)

	@property
	def pseudo_legal_moves(self) -> tuple[Move, ...]:
		"""Return moves before king-safety filtering."""
		return tuple(self.generate_pseudo_legal_moves())

	@property
	def occupied_co(self) -> tuple[int, int]:
		"""Return occupied bitboards indexed by colour."""
		black = 0
		white = 0
		for square_index, piece in enumerate(self._board):
			if piece is not None:
				if piece.color == WHITE:
					white |= 1 << square_index
				else:
					black |= 1 << square_index
		return black, white

	def clear(self) -> None:
		"""Clear all pieces and history."""
		self._board = [None] * 64
		self.turn = WHITE
		self.castling_rights = BB_EMPTY
		self.ep_square = None
		self.halfmove_clock = 0
		self.fullmove_number = 1
		self.promoted = BB_EMPTY
		self.move_stack = []
		self._stack = []
		self._position_keys = [self._transposition_key()]
		self._position_counts = {self._position_keys[0]: 1}
		self._move_features = []

	def clear_board(self) -> None:
		"""Compatibility spelling for clearing every piece and entitlement."""
		self.clear()

	def reset(self) -> None:
		"""Restore the variant's initial position."""
		self.set_fen(self.starting_fen)

	def copy(self, stack: bool | int = True) -> BoardState:
		"""Return an isolated copy, optionally retaining recent history."""
		clone = type(self)(None, chess960=self.chess960)
		clone._board = self._board.copy()
		clone.turn = self.turn
		clone.castling_rights = self.castling_rights
		clone.ep_square = self.ep_square
		clone.halfmove_clock = self.halfmove_clock
		clone.fullmove_number = self.fullmove_number
		clone.promoted = self.promoted
		clone._restore_variant_state(self._variant_state())
		if stack:
			count = len(self.move_stack) if stack is True else min(len(self.move_stack), int(stack))
			clone.move_stack = self.move_stack[-count:].copy() if count else []
			offset = len(self.move_stack) - count
			clone._stack = [replace(snapshot, position_key_count=snapshot.position_key_count - offset) if offset else snapshot for snapshot in self._stack[-count:]] if count else []
			clone._position_keys = self._position_keys[-(count + 1):].copy()
			clone._move_features = self._move_features[-count:].copy() if count else []
		else:
			clone.move_stack = []
			clone._stack = []
			clone._position_keys = [clone._transposition_key()]
		clone._position_counts = self._position_counts.copy() if stack is True else {}
		if stack is not True:
			for key in clone._position_keys:
				clone._position_counts[key] = clone._position_counts.get(key, 0) + 1
		return clone

	@staticmethod
	def _copy_snapshot(snapshot: _Snapshot) -> _Snapshot:
		"""Share an immutable reversible snapshot safely."""
		return snapshot

	def piece_at(self, square_index: Square) -> Optional[Piece]:
		"""Return the piece occupying a square."""
		return self._board[square_index]

	def set_piece_at(self, square_index: Square, piece: Optional[Piece], promoted: bool = False) -> None:
		"""Set or remove one piece and its promoted provenance."""
		self._board[square_index] = piece
		if promoted and piece is not None:
			self.promoted |= 1 << square_index
		else:
			self.promoted &= ~(1 << square_index)
		self._replace_current_key()

	def remove_piece_at(self, square_index: Square) -> Optional[Piece]:
		"""Remove and return one piece."""
		piece = self._board[square_index]
		self.set_piece_at(square_index, None)
		return piece

	def piece_map(self) -> dict[Square, Piece]:
		"""Return occupied squares and pieces."""
		return {square_index: piece for square_index, piece in enumerate(self._board) if piece is not None}

	def board_fen(self, promoted: Optional[bool] = None) -> str:
		"""Return only the board-placement portion of FEN."""
		return self.fen(promoted=promoted).split()[0].split("[")[0]

	def is_valid(self) -> bool:
		"""Perform structural validation suitable for explicit setup positions."""
		if self.one_king and (len(self.pieces(KING, WHITE)) != 1 or len(self.pieces(KING, BLACK)) != 1):
			return False
		if any(square_rank(item) in (0, 7) for item in self.pieces(PAWN, WHITE) | self.pieces(PAWN, BLACK)):
			return False
		return all(self.piece_at(item) == Piece(ROOK, square_rank(item) == 0) for item in scan_reversed(self.castling_rights))

	def pieces(self, piece_type: int, color: Color) -> set[Square]:
		"""Return squares occupied by one piece type and colour."""
		return {square_index for square_index, piece in enumerate(self._board) if piece == Piece(piece_type, color)}

	def king(self, color: Color) -> Optional[Square]:
		"""Return a colour's royal king square."""
		return next(iter(self.pieces(KING, color)), None)

	def attackers(self, color: Color, target: Square) -> set[Square]:
		"""Return pieces of a colour attacking a target square."""
		attackers: set[Square] = set()
		for square_index, piece in self.piece_map().items():
			if piece.color == color and target in self.attacks(square_index):
				attackers.add(square_index)
		return attackers

	def attacks(self, source: Square) -> set[Square]:
		"""Return squares attacked by the piece on source."""
		piece = self.piece_at(source)
		if piece is None:
			return set()
		file_index = square_file(source)
		rank_index = square_rank(source)
		attacks: set[Square] = set()
		if piece.piece_type == PAWN:
			direction = 1 if piece.color == WHITE else -1
			for file_step in (-1, 1):
				to_file = file_index + file_step
				to_rank = rank_index + direction
				if 0 <= to_file < 8 and 0 <= to_rank < 8:
					attacks.add(square(to_file, to_rank))
			return attacks
		steps: tuple[tuple[int, int], ...]
		if piece.piece_type == KNIGHT:
			steps = _KNIGHT_STEPS
		elif piece.piece_type == KING:
			steps = _KING_STEPS
		else:
			steps = _BISHOP_STEPS if piece.piece_type == BISHOP else _ROOK_STEPS if piece.piece_type == ROOK else _BISHOP_STEPS + _ROOK_STEPS
		for file_step, rank_step in steps:
			to_file = file_index + file_step
			to_rank = rank_index + rank_step
			while 0 <= to_file < 8 and 0 <= to_rank < 8:
				to_square = square(to_file, to_rank)
				attacks.add(to_square)
				if self.piece_at(to_square) is not None or piece.piece_type in (KNIGHT, KING):
					break
				to_file += file_step
				to_rank += rank_step
		return attacks

	def is_attacked_by(self, color: Color, target: Square) -> bool:
		"""Report whether a colour attacks a target square."""
		return bool(self.attackers(color, target))

	def is_check(self) -> bool:
		"""Report whether the side to move's king is attacked."""
		king_square = self.king(self.turn)
		return king_square is not None and self.is_attacked_by(not self.turn, king_square)

	def was_into_check(self) -> bool:
		"""Report whether the side that just moved left its king attacked."""
		king_square = self.king(not self.turn)
		return king_square is not None and self.is_attacked_by(self.turn, king_square)

	def generate_pseudo_legal_moves(self) -> Iterator[Move]:
		"""Generate moves obeying piece geometry but not final king safety."""
		for from_square, piece in tuple(self.piece_map().items()):
			if piece.color != self.turn:
				continue
			if piece.piece_type == PAWN:
				yield from self._pawn_moves(from_square, piece)
			elif piece.piece_type == KNIGHT:
				yield from self._step_moves(from_square, _KNIGHT_STEPS)
			elif piece.piece_type == BISHOP:
				yield from self._sliding_moves(from_square, _BISHOP_STEPS)
			elif piece.piece_type == ROOK:
				yield from self._sliding_moves(from_square, _ROOK_STEPS)
			elif piece.piece_type == QUEEN:
				yield from self._sliding_moves(from_square, _BISHOP_STEPS + _ROOK_STEPS)
			else:
				yield from self._step_moves(from_square, _KING_STEPS)
				yield from self._castling_moves(from_square)

	def generate_legal_moves(self) -> Iterator[Move]:
		"""Generate moves that leave the mover's king safe."""
		if self._moves_terminated():
			return
		for move in self.generate_pseudo_legal_moves():
			self._push_unchecked(move)
			legal = not self.was_into_check()
			self.pop()
			if legal:
				yield move

	def _moves_terminated(self) -> bool:
		"""Check variant termination without recursing through legal moves."""
		return False

	def _step_moves(self, from_square: Square, steps: Iterable[tuple[int, int]]) -> Iterator[Move]:
		"""Generate non-sliding moves."""
		from_file = square_file(from_square)
		from_rank = square_rank(from_square)
		for file_step, rank_step in steps:
			to_file = from_file + file_step
			to_rank = from_rank + rank_step
			if not 0 <= to_file < 8 or not 0 <= to_rank < 8:
				continue
			to_square = square(to_file, to_rank)
			occupant = self.piece_at(to_square)
			if occupant is None or occupant.color != self.turn:
				yield Move(from_square, to_square)

	def _sliding_moves(self, from_square: Square, steps: Iterable[tuple[int, int]]) -> Iterator[Move]:
		"""Generate ray moves until the first occupied square."""
		from_file = square_file(from_square)
		from_rank = square_rank(from_square)
		for file_step, rank_step in steps:
			to_file = from_file + file_step
			to_rank = from_rank + rank_step
			while 0 <= to_file < 8 and 0 <= to_rank < 8:
				to_square = square(to_file, to_rank)
				occupant = self.piece_at(to_square)
				if occupant is None:
					yield Move(from_square, to_square)
				else:
					if occupant.color != self.turn:
						yield Move(from_square, to_square)
					break
				to_file += file_step
				to_rank += rank_step

	def _pawn_moves(self, from_square: Square, piece: Piece) -> Iterator[Move]:
		"""Generate pawn advances, captures, en passant and promotions."""
		direction = 1 if piece.color == WHITE else -1
		from_file = square_file(from_square)
		from_rank = square_rank(from_square)
		promotion_rank = 7 if piece.color == WHITE else 0
		start_rank = 1 if piece.color == WHITE else 6
		to_rank = from_rank + direction
		if 0 <= to_rank < 8:
			to_square = square(from_file, to_rank)
			if self.piece_at(to_square) is None:
				yield from self._pawn_move_variants(from_square, to_square, to_rank == promotion_rank)
				if from_rank == start_rank:
					double_square = square(from_file, from_rank + 2 * direction)
					if self.piece_at(double_square) is None:
						yield Move(from_square, double_square)
		for file_step in (-1, 1):
			to_file = from_file + file_step
			if not 0 <= to_file < 8 or not 0 <= to_rank < 8:
				continue
			to_square = square(to_file, to_rank)
			occupant = self.piece_at(to_square)
			if occupant is not None and occupant.color != piece.color or to_square == self.ep_square:
				yield from self._pawn_move_variants(from_square, to_square, to_rank == promotion_rank)

	def _pawn_move_variants(self, from_square: Square, to_square: Square, promotion: bool) -> Iterator[Move]:
		"""Yield one pawn move or every permitted promotion choice."""
		if promotion:
			for piece_type in self._promotion_piece_types():
				yield Move(from_square, to_square, piece_type)
		else:
			yield Move(from_square, to_square)

	def _promotion_piece_types(self) -> tuple[int, ...]:
		"""Return legal promotion pieces for this ruleset."""
		return QUEEN, ROOK, BISHOP, KNIGHT

	def _castling_moves(self, king_square: Square) -> Iterator[Move]:
		"""Generate orthodox or Chess960 castling with exact rook rights."""
		king_piece = self.piece_at(king_square)
		if king_piece != Piece(KING, self.turn) or self.is_check():
			return
		home_rank = 0 if self.turn == WHITE else 7
		if square_rank(king_square) != home_rank:
			return
		for rook_square in scan_reversed(self.castling_rights):
			rook = self.piece_at(rook_square)
			if rook != Piece(ROOK, self.turn) or square_rank(rook_square) != home_rank:
				continue
			kingside = square_file(rook_square) > square_file(king_square)
			king_target = square(6 if kingside else 2, home_rank)
			rook_target = square(5 if kingside else 3, home_rank)
			between = self._rank_path(king_square, rook_square)[1:-1]
			if any(self.piece_at(item) is not None for item in between):
				continue
			occupied_targets = {item for item in (king_target, rook_target) if item not in (king_square, rook_square)}
			if any(self.piece_at(item) is not None for item in occupied_targets):
				continue
			king_path = self._rank_path(king_square, king_target)
			if any(self.is_attacked_by(not self.turn, item) for item in king_path):
				continue
			yield Move(king_square, rook_square if self.chess960 else king_target)

	@staticmethod
	def _rank_path(start: Square, end: Square) -> list[Square]:
		"""Return an inclusive horizontal square path."""
		step = 1 if end > start else -1
		return list(range(start, end + step, step))

	def is_capture(self, move: Move) -> bool:
		"""Report whether a move captures a piece."""
		return move.drop is None and (self.piece_at(move.to_square) is not None or self.is_en_passant(move))

	def is_en_passant(self, move: Move) -> bool:
		"""Report whether a move is an en-passant capture."""
		piece = self.piece_at(move.from_square)
		return piece is not None and piece.piece_type == PAWN and move.to_square == self.ep_square and self.piece_at(move.to_square) is None and square_file(move.from_square) != square_file(move.to_square)

	def is_castling(self, move: Move) -> bool:
		"""Report whether a move is a castling move."""
		piece = self.piece_at(move.from_square)
		if piece is None or piece.piece_type != KING or move.drop is not None:
			return False
		return bool(self.chess960 and self.castling_rights & (1 << move.to_square) or abs(square_file(move.to_square) - square_file(move.from_square)) > 1)

	def is_legal(self, move: Move) -> bool:
		"""Report whether a move is currently legal."""
		return move in self.legal_moves

	def is_pseudo_legal(self, move: Move) -> bool:
		"""Report whether a move obeys movement geometry."""
		return move in self.pseudo_legal_moves

	def gives_check(self, move: Move) -> bool:
		"""Report whether a legal or pseudo-legal move checks the opponent."""
		if not self.is_pseudo_legal(move):
			return False
		self._push_unchecked(move)
		result = self.is_check()
		self.pop()
		return result

	def push(self, move: Move) -> None:
		"""Apply a legal move and retain enough state for exact reversal."""
		if move not in self.legal_moves:
			raise ValueError(f"Illegal move {move.uci()} in {self.fen()}.")
		self._push_unchecked(move)

	def push_uci(self, text: str) -> Move:
		"""Parse, apply and return one legal coordinate move."""
		move = self.parse_uci(text)
		self.push(move)
		return move

	def push_san(self, text: str) -> Move:
		"""Parse, apply and return one legal SAN move."""
		move = self.parse_san(text)
		self.push(move)
		return move

	def _push_unchecked(self, move: Move) -> None:
		"""Apply a generated move without regenerating legality."""
		snapshot = _Snapshot(tuple(self._board), self.turn, self.castling_rights, self.ep_square, self.halfmove_clock, self.fullmove_number, self.promoted, self._variant_state(), len(self._position_keys))
		self._stack.append(snapshot)
		self.move_stack.append(move)
		moving_piece = self.piece_at(move.from_square)
		captured_square = move.to_square
		if move.drop is None and moving_piece is None:
			raise ValueError(f"No piece on {square_name(move.from_square)}.")
		was_capture = self.is_capture(move)
		was_en_passant = self.is_en_passant(move)
		if self.is_en_passant(move):
			captured_square = move.to_square - 8 if self.turn == WHITE else move.to_square + 8
		captured_piece = self.piece_at(captured_square)
		captured_promoted = bool(self.promoted & (1 << captured_square))
		castling = self.is_castling(move)
		self._before_move(move, moving_piece, captured_piece, captured_square, captured_promoted)
		self.ep_square = None
		if move.drop is not None:
			self._board[move.to_square] = Piece(move.drop, self.turn)
			self.promoted &= ~(1 << move.to_square)
		else:
			assert moving_piece is not None
			was_promoted = bool(self.promoted & (1 << move.from_square))
			self._board[move.from_square] = None
			self.promoted &= ~(1 << move.from_square)
			if captured_square != move.to_square:
				self._board[captured_square] = None
				self.promoted &= ~(1 << captured_square)
			if castling:
				self._apply_castling(move, moving_piece)
			else:
				self._board[move.to_square] = Piece(move.promotion or moving_piece.piece_type, moving_piece.color)
				if move.promotion is not None or was_promoted:
					self.promoted |= 1 << move.to_square
				else:
					self.promoted &= ~(1 << move.to_square)
			if moving_piece.piece_type == PAWN and abs(move.to_square - move.from_square) == 16:
				self.ep_square = (move.from_square + move.to_square) // 2
		self._update_castling_rights(move, moving_piece, captured_square)
		self.halfmove_clock = 0 if was_capture or moving_piece is not None and moving_piece.piece_type == PAWN or move.drop is not None else self.halfmove_clock + 1
		if self.turn == BLACK:
			self.fullmove_number += 1
		mover = self.turn
		self.turn = not self.turn
		self._after_move(move, mover, captured_piece, captured_square, captured_promoted)
		key = self._transposition_key()
		self._position_keys.append(key)
		self._position_counts[key] = self._position_counts.get(key, 0) + 1
		self._move_features.append((move.drop or (moving_piece.piece_type if moving_piece else 0), PAWN if was_en_passant else (captured_piece.piece_type if captured_piece else 0), was_capture, was_en_passant, castling, self.is_check()))

	def _apply_castling(self, move: Move, king_piece: Piece) -> None:
		"""Move king and entitled rook to their castled destinations."""
		home_rank = 0 if king_piece.color == WHITE else 7
		if self.chess960:
			rook_square = move.to_square
			kingside = square_file(rook_square) > square_file(move.from_square)
		else:
			kingside = square_file(move.to_square) > square_file(move.from_square)
			candidates = [item for item in scan_reversed(self.castling_rights) if square_rank(item) == home_rank and (square_file(item) > square_file(move.from_square)) == kingside]
			rook_square = max(candidates) if kingside else min(candidates)
		king_target = square(6 if kingside else 2, home_rank)
		rook_target = square(5 if kingside else 3, home_rank)
		self._board[rook_square] = None
		self._board[king_target] = king_piece
		self._board[rook_target] = Piece(ROOK, king_piece.color)
		self.promoted &= ~((1 << rook_square) | (1 << king_target) | (1 << rook_target))

	def _update_castling_rights(self, move: Move, moving_piece: Optional[Piece], captured_square: Square) -> None:
		"""Remove castling entitlements after king or rook movement and rook capture."""
		if moving_piece is not None and moving_piece.piece_type == KING:
			home_rank = 0 if moving_piece.color == WHITE else 7
			for right in tuple(scan_reversed(self.castling_rights)):
				if square_rank(right) == home_rank:
					self.castling_rights &= ~(1 << right)
		if moving_piece is not None and moving_piece.piece_type == ROOK:
			self.castling_rights &= ~(1 << move.from_square)
		self.castling_rights &= ~(1 << captured_square)

	def _before_move(self, move: Move, moving_piece: Optional[Piece], captured_piece: Optional[Piece], captured_square: Square, captured_promoted: bool) -> None:
		"""Allow variants to record or transform pre-move state."""

	def _after_move(self, move: Move, mover: Color, captured_piece: Optional[Piece], captured_square: Square, captured_promoted: bool) -> None:
		"""Allow variants to transform post-move state."""

	def pop(self) -> Move:
		"""Undo and return the latest move exactly."""
		if not self._stack:
			raise IndexError("No move to pop.")
		move = self.move_stack.pop()
		snapshot = self._stack.pop()
		self._board = list(snapshot.board)
		self.turn = snapshot.turn
		self.castling_rights = snapshot.castling_rights
		self.ep_square = snapshot.ep_square
		self.halfmove_clock = snapshot.halfmove_clock
		self.fullmove_number = snapshot.fullmove_number
		self.promoted = snapshot.promoted
		self._restore_variant_state(snapshot.variant_state)
		for key in self._position_keys[snapshot.position_key_count:]:
			count = self._position_counts.get(key, 0) - 1
			if count > 0:
				self._position_counts[key] = count
			else:
				self._position_counts.pop(key, None)
		del self._position_keys[snapshot.position_key_count:]
		if self._move_features:
			self._move_features.pop()
		return move

	def peek(self) -> Move:
		"""Return the latest move without undoing it."""
		if not self.move_stack:
			raise IndexError("No move has been played.")
		return self.move_stack[-1]

	def parse_uci(self, text: str) -> Move:
		"""Parse coordinate notation and resolve castling conventions."""
		move = Move.from_uci(text)
		if move in self.legal_moves:
			return move
		if not self.chess960:
			return move
		piece = self.piece_at(move.from_square)
		if piece == Piece(KING, self.turn):
			for candidate in self.legal_moves:
				if self.is_castling(candidate):
					home_rank = 0 if self.turn == WHITE else 7
					kingside = square_file(candidate.to_square) > square_file(candidate.from_square)
					if move.to_square == square(6 if kingside else 2, home_rank):
						return candidate
		return move

	def san(self, move: Move) -> str:
		"""Return Standard Algebraic Notation for a legal move."""
		if move not in self.legal_moves:
			raise ValueError(f"Cannot format illegal move {move.uci()}.")
		if self.is_castling(move):
			text = "O-O" if square_file(move.to_square) > square_file(move.from_square) else "O-O-O"
		elif move.drop is not None:
			text = f"{_PIECE_SYMBOLS[move.drop].upper()}@{square_name(move.to_square)}"
		else:
			piece = self.piece_at(move.from_square)
			assert piece is not None
			capture = self.is_capture(move)
			if piece.piece_type == PAWN:
				prefix = FILE_NAMES[square_file(move.from_square)] if capture else ""
			else:
				prefix = _PIECE_SYMBOLS[piece.piece_type].upper() + self._san_disambiguation(move, piece)
			text = prefix + ("x" if capture else "") + square_name(move.to_square)
			if move.promotion is not None:
				text += f"={_PIECE_SYMBOLS[move.promotion].upper()}"
		self._push_unchecked(move)
		if self.is_checkmate():
			text += "#"
		elif self.is_check():
			text += "+"
		self.pop()
		return text

	def _san_disambiguation(self, move: Move, piece: Piece) -> str:
		"""Return the shortest file/rank disambiguation for SAN."""
		others = [candidate for candidate in self.legal_moves if candidate != move and candidate.to_square == move.to_square and self.piece_at(candidate.from_square) == piece]
		if not others:
			return ""
		file_unique = all(square_file(candidate.from_square) != square_file(move.from_square) for candidate in others)
		rank_unique = all(square_rank(candidate.from_square) != square_rank(move.from_square) for candidate in others)
		if file_unique:
			return FILE_NAMES[square_file(move.from_square)]
		if rank_unique:
			return RANK_NAMES[square_rank(move.from_square)]
		return square_name(move.from_square)

	def parse_san(self, text: str) -> Move:
		"""Parse SAN by comparison with generated legal moves."""
		normalised = text.strip().replace("0-0-0", "O-O-O").replace("0-0", "O-O")
		normalised = normalised.rstrip("!?+#")
		matches = [move for move in self.legal_moves if self.san(move).rstrip("+#") == normalised]
		if len(matches) != 1:
			raise ValueError(f"Invalid or ambiguous SAN move {text!r} in {self.fen()}.")
		return matches[0]

	def variation_san(self, variation: Iterable[Move]) -> str:
		"""Format a legal mainline sequence as numbered SAN."""
		board = self.copy(stack=False)
		parts: list[str] = []
		for move in variation:
			if board.turn == WHITE:
				parts.append(f"{board.fullmove_number}.")
			elif not parts:
				parts.append(f"{board.fullmove_number}...")
			parts.append(board.san(move))
			board.push(move)
		return " ".join(parts)

	def is_checkmate(self) -> bool:
		"""Report orthodox checkmate."""
		return self.is_check() and not any(self.generate_legal_moves())

	def is_stalemate(self) -> bool:
		"""Report orthodox stalemate."""
		return not self.is_check() and not any(self.generate_legal_moves())

	def is_insufficient_material(self) -> bool:
		"""Detect positions where mate cannot be forced by any sequence."""
		pieces = [(square_index, piece) for square_index, piece in self.piece_map().items() if piece.piece_type != KING]
		if not pieces:
			return True
		if any(piece.piece_type in (PAWN, ROOK, QUEEN) for _, piece in pieces):
			return False
		if len(pieces) == 1:
			return pieces[0][1].piece_type in (BISHOP, KNIGHT)
		if all(piece.piece_type == BISHOP for _, piece in pieces):
			return len({(square_file(square_index) + square_rank(square_index)) & 1 for square_index, _ in pieces}) == 1
		return False

	def is_fifty_moves(self) -> bool:
		"""Report an immediately claimable fifty-move draw."""
		return self.halfmove_clock >= 100 and any(self.generate_legal_moves())

	def is_seventyfive_moves(self) -> bool:
		"""Report the automatic seventy-five-move draw."""
		return self.halfmove_clock >= 150 and any(self.generate_legal_moves())

	def can_claim_fifty_moves(self) -> bool:
		"""Report whether the fifty-move rule is claimable now or after one move."""
		if self.is_fifty_moves():
			return True
		if self.halfmove_clock < 99:
			return False
		for move in self.generate_legal_moves():
			if self.is_capture(move) or self.piece_at(move.from_square) == Piece(PAWN, self.turn):
				continue
			self._push_unchecked(move)
			claim = self.is_fifty_moves()
			self.pop()
			if claim:
				return True
		return False

	def is_repetition(self, count: int = 3) -> bool:
		"""Report whether the current position occurred at least count times."""
		key = self._transposition_key()
		return self._position_counts.get(key, 0) >= count

	def can_claim_threefold_repetition(self) -> bool:
		"""Report whether repetition is claimable now or by one legal move."""
		if self.is_repetition(3):
			return True
		if len(self._position_keys) < 4 or len(self._position_counts) == len(self._position_keys):
			return False
		for move in self.generate_legal_moves():
			self._push_unchecked(move)
			claim = self.is_repetition(3)
			self.pop()
			if claim:
				return True
		return False

	def can_claim_draw(self) -> bool:
		"""Report whether either claimable draw rule is available."""
		return self.can_claim_fifty_moves() or self.can_claim_threefold_repetition()

	def outcome(self, claim_draw: bool = False) -> Optional[Outcome]:
		"""Return the terminal outcome, including optional claimable draws."""
		variant_outcome = self._variant_outcome()
		if variant_outcome is not None:
			return variant_outcome
		if self.is_checkmate():
			return Outcome(Termination.CHECKMATE, not self.turn)
		if self.is_stalemate():
			return Outcome(Termination.STALEMATE, None)
		if self.is_insufficient_material():
			return Outcome(Termination.INSUFFICIENT_MATERIAL, None)
		if self.is_seventyfive_moves():
			return Outcome(Termination.SEVENTYFIVE_MOVES, None)
		if self.is_repetition(5):
			return Outcome(Termination.FIVEFOLD_REPETITION, None)
		if claim_draw and self.can_claim_fifty_moves():
			return Outcome(Termination.FIFTY_MOVES, None)
		if claim_draw and self.can_claim_threefold_repetition():
			return Outcome(Termination.THREEFOLD_REPETITION, None)
		return None

	def is_game_over(self, claim_draw: bool = False) -> bool:
		"""Report whether this position has a terminal outcome."""
		return self.outcome(claim_draw) is not None

	def result(self, claim_draw: bool = False) -> str:
		"""Return the conventional PGN result marker."""
		outcome = self.outcome(claim_draw)
		if outcome is None:
			return "*"
		if outcome.winner is None:
			return "1/2-1/2"
		return "1-0" if outcome.winner == WHITE else "0-1"

	def is_variant_win(self) -> bool:
		"""Report whether the side to move has achieved a variant win."""
		outcome = self._variant_outcome()
		return outcome is not None and outcome.winner == self.turn

	def is_variant_loss(self) -> bool:
		"""Report whether the side to move has suffered a variant loss."""
		outcome = self._variant_outcome()
		return outcome is not None and outcome.winner == (not self.turn)

	def is_variant_draw(self) -> bool:
		"""Report a variant-specific draw."""
		outcome = self._variant_outcome()
		return outcome is not None and outcome.winner is None

	def _variant_outcome(self) -> Optional[Outcome]:
		"""Return a variant-specific terminal result."""
		return None

	def fen(self, shredder: bool = False, en_passant: str = "legal", promoted: Optional[bool] = None) -> str:
		"""Serialise the complete position as FEN or X-FEN."""
		rows: list[str] = []
		for rank_index in range(7, -1, -1):
			empty = 0
			row = ""
			for file_index in range(8):
				square_index = square(file_index, rank_index)
				piece = self.piece_at(square_index)
				if piece is None:
					empty += 1
					continue
				if empty:
					row += str(empty)
					empty = 0
				row += piece.symbol()
				if promoted and self.promoted & (1 << square_index):
					row += "~"
			if empty:
				row += str(empty)
			rows.append(row)
		placement = "/".join(rows) + self._fen_suffix()
		castling = self._castling_fen(shredder)
		ep = "-" if self.ep_square is None or en_passant == "legal" and not self._has_legal_en_passant() else square_name(self.ep_square)
		fields = [placement, "w" if self.turn == WHITE else "b", castling, ep, str(self.halfmove_clock), str(self.fullmove_number)]
		return " ".join(fields + self._extra_fen_fields())

	def _fen_suffix(self) -> str:
		"""Return notation appended to piece placement by a variant."""
		return ""

	def _extra_fen_fields(self) -> list[str]:
		"""Return variant fields after the fullmove number."""
		return []

	def _castling_fen(self, shredder: bool) -> str:
		"""Serialise exact rook entitlements."""
		if not self.castling_rights:
			return "-"
		parts: list[str] = []
		for color in (WHITE, BLACK):
			home_rank = 0 if color == WHITE else 7
			king_square = self.king(color)
			rook_squares = [item for item in scan_reversed(self.castling_rights) if square_rank(item) == home_rank]
			if not shredder and king_square is not None:
				rook_squares.sort(key=lambda item: square_file(item) < square_file(king_square))
			else:
				rook_squares.sort()
			for rook_square in rook_squares:
				file_index = square_file(rook_square)
				if not shredder and king_square is not None and file_index == 7:
					letter = "K"
				elif not shredder and king_square is not None and file_index == 0:
					letter = "Q"
				else:
					letter = FILE_NAMES[file_index].upper()
				parts.append(letter if color == WHITE else letter.lower())
		return "".join(parts) or "-"

	def set_fen(self, fen: str) -> None:
		"""Replace the board with validated FEN or X-FEN state."""
		fields = fen.strip().split()
		if len(fields) < 4:
			raise ValueError("FEN must contain at least four fields.")
		placement, turn, castling, ep = fields[:4]
		self._board = [None] * 64
		self.promoted = BB_EMPTY
		placement = self._parse_fen_suffix(placement)
		rows = placement.split("/")
		if len(rows) != 8:
			raise ValueError("FEN placement must contain eight ranks.")
		for row_index, row in enumerate(rows):
			file_index = 0
			promote_next = False
			for token in row:
				if token.isdigit():
					file_index += int(token)
					continue
				if token == "~":
					if file_index == 0:
						raise ValueError("Promoted marker has no preceding piece.")
					self.promoted |= 1 << square(file_index - 1, 7 - row_index)
					continue
				piece = Piece.from_symbol(token)
				if file_index >= 8:
					raise ValueError("FEN rank overflows eight files.")
				self._board[square(file_index, 7 - row_index)] = piece
				file_index += 1
			if file_index != 8:
				raise ValueError("Every FEN rank must describe eight files.")
		if turn not in ("w", "b"):
			raise ValueError("FEN side to move must be 'w' or 'b'.")
		self.turn = turn == "w"
		self.castling_rights = self._parse_castling_fen(castling)
		self.ep_square = None if ep == "-" else parse_square(ep)
		self.halfmove_clock = int(fields[4]) if len(fields) > 4 else 0
		self.fullmove_number = int(fields[5]) if len(fields) > 5 else 1
		self._parse_extra_fen_fields(fields[6:])
		self.move_stack = []
		self._stack = []
		self._position_keys = [self._transposition_key()]
		self._position_counts = {self._position_keys[0]: 1}
		self._move_features = []

	def _parse_fen_suffix(self, placement: str) -> str:
		"""Parse and remove a variant suffix from placement."""
		return placement

	def _parse_extra_fen_fields(self, fields: Sequence[str]) -> None:
		"""Parse variant fields following the fullmove number."""
		if fields:
			raise ValueError(f"Unexpected FEN fields: {' '.join(fields)}.")

	def _parse_castling_fen(self, castling: str) -> int:
		"""Parse orthodox or file-letter rook entitlements."""
		if castling == "-":
			return BB_EMPTY
		rights = 0
		for letter in castling:
			if not letter.isalpha():
				raise ValueError(f"Invalid castling field {castling!r}.")
			color = letter.isupper()
			home_rank = 0 if color == WHITE else 7
			king_square = self.king(color)
			if letter.lower() in ("k", "q"):
				if king_square is None:
					raise ValueError("Castling rights require a king.")
				kingside = letter.lower() == "k"
				rooks = [item for item in self.pieces(ROOK, color) if square_rank(item) == home_rank and (square_file(item) > square_file(king_square)) == kingside]
				if not rooks:
					raise ValueError(f"Castling right {letter!r} has no entitled rook.")
				rook_square = max(rooks) if kingside else min(rooks)
			else:
				file_index = FILE_NAMES.index(letter.lower())
				rook_square = square(file_index, home_rank)
				if self.piece_at(rook_square) != Piece(ROOK, color):
					raise ValueError(f"Castling file {letter!r} has no rook.")
			rights |= 1 << rook_square
		return rights

	def _has_legal_en_passant(self) -> bool:
		"""Report whether at least one legal en-passant capture exists."""
		if self.ep_square is None or not self._has_pseudo_en_passant() or self._moves_terminated():
			return False
		for move in self.generate_pseudo_legal_moves():
			if not self.is_en_passant(move):
				continue
			self._push_unchecked(move)
			legal = self.captures_compulsory or not self.was_into_check()
			self.pop()
			if legal:
				return True
		return False

	def has_kingside_castling_rights(self, color: Color) -> bool:
		"""Report a rook entitlement to the king's right."""
		king_square = self.king(color)
		return king_square is not None and any(square_rank(item) == (0 if color else 7) and square_file(item) > square_file(king_square) for item in scan_reversed(self.castling_rights))

	def has_queenside_castling_rights(self, color: Color) -> bool:
		"""Report a rook entitlement to the king's left."""
		king_square = self.king(color)
		return king_square is not None and any(square_rank(item) == (0 if color else 7) and square_file(item) < square_file(king_square) for item in scan_reversed(self.castling_rights))

	def set_chess960_pos(self, index: int) -> None:
		"""Set one of the 960 Fischer Random starting positions."""
		if not 0 <= index < 960:
			raise ValueError("Chess960 position index must be from 0 to 959.")
		files: list[Optional[int]] = [None] * 8
		value = index
		light_bishop = (value % 4) * 2 + 1
		value //= 4
		dark_bishop = (value % 4) * 2
		value //= 4
		files[light_bishop] = BISHOP
		files[dark_bishop] = BISHOP
		empty = [file_index for file_index, item in enumerate(files) if item is None]
		queen_slot = value % 6
		value //= 6
		files[empty[queen_slot]] = QUEEN
		empty = [file_index for file_index, item in enumerate(files) if item is None]
		knight_pairs = ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4))
		first, second = knight_pairs[value]
		files[empty[first]] = KNIGHT
		files[empty[second]] = KNIGHT
		empty = [file_index for file_index, item in enumerate(files) if item is None]
		files[empty[0]] = ROOK
		files[empty[1]] = KING
		files[empty[2]] = ROOK
		self.clear()
		for file_index, piece_type in enumerate(files):
			assert piece_type is not None
			self._board[square(file_index, 0)] = Piece(piece_type, WHITE)
			self._board[square(file_index, 1)] = Piece(PAWN, WHITE)
			self._board[square(file_index, 6)] = Piece(PAWN, BLACK)
			self._board[square(file_index, 7)] = Piece(piece_type, BLACK)
		for rook_square in self.pieces(ROOK, WHITE) | self.pieces(ROOK, BLACK):
			self.castling_rights |= 1 << rook_square
		self.chess960 = True
		self._position_keys = [self._transposition_key()]
		self._position_counts = {self._position_keys[0]: 1}
		self._move_features = []

	@classmethod
	def from_chess960_pos(cls, index: int) -> BoardState:
		"""Construct one Chess960 starting position."""
		board = cls(None, chess960=True)
		board.set_chess960_pos(index)
		return board

	def _variant_state(self) -> object:
		"""Return immutable variant state for reversal and repetition."""
		return None

	def _restore_variant_state(self, state: object) -> None:
		"""Restore variant state from a snapshot."""

	def _transposition_key(self) -> tuple[object, ...]:
		"""Return every state component relevant to repetition."""
		pieces = tuple(piece.symbol() if piece is not None else None for piece in self._board)
		ep_square = self.ep_square if self.ep_square is not None and self._has_legal_en_passant() else None
		return pieces, self.turn, self.castling_rights, ep_square, self.promoted, self._variant_state()

	def _has_pseudo_en_passant(self) -> bool:
		"""Report whether the side to move has a geometrical en-passant capture."""
		if self.ep_square is None:
			return False
		rank_step = -1 if self.turn == WHITE else 1
		origin_rank = square_rank(self.ep_square) + rank_step
		for file_step in (-1, 1):
			origin_file = square_file(self.ep_square) + file_step
			if 0 <= origin_file < 8 and 0 <= origin_rank < 8 and self.piece_at(square(origin_file, origin_rank)) == Piece(PAWN, self.turn):
				return True
		return False

	def _replace_current_key(self) -> None:
		"""Refresh repetition identity after direct setup mutation."""
		key = self._transposition_key()
		if self._position_keys:
			self._position_keys[-1] = key
		else:
			self._position_keys = [key]
		self._position_counts = {}
		for item in self._position_keys:
			self._position_counts[item] = self._position_counts.get(item, 0) + 1

	def root(self) -> BoardState:
		"""Return the initial position at the base of retained history."""
		board = self.copy()
		while board.move_stack:
			board.pop()
		return board

	def ply(self) -> int:
		"""Return the game ply inferred from counters and side to move."""
		return 2 * (self.fullmove_number - 1) + (0 if self.turn == WHITE else 1)

	def __str__(self) -> str:
		"""Render an uncoloured text board."""
		rows = []
		for rank_index in range(7, -1, -1):
			row = []
			for file_index in range(8):
				piece = self.piece_at(square(file_index, rank_index))
				row.append(piece.symbol() if piece is not None else ".")
			rows.append(" ".join(row))
		return "\n".join(rows)

Board = BoardState

def perft(board: BoardState, depth: int) -> int:
	"""Count legal leaf nodes at a fixed depth for rules verification."""
	if depth < 0:
		raise ValueError("Perft depth cannot be negative.")
	if depth == 0:
		return 1
	count = 0
	for move in tuple(board.generate_legal_moves()):
		board._push_unchecked(move)
		count += perft(board, depth - 1)
		board.pop()
	return count
