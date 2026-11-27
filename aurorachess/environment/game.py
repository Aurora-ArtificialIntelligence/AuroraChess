"""Game state wrapper and outcome tracking for AuroraChess."""

from __future__ import annotations
from aurorachess import rules as chess
from enum import Enum
from typing import Optional
from aurorachess.variants import VariantDefinition, get_variant

# -------------------------------------------------------------------------
# Game Result Enumeration
# -------------------------------------------------------------------------

class GameResult(Enum):
	"""Represents the result of a game."""

	WHITE_WIN = 1
	BLACK_WIN = -1
	DRAW = 0
	IN_PROGRESS = None

# -------------------------------------------------------------------------
# Game State Wrapper
# -------------------------------------------------------------------------

class GameState:
	"""Wraps chess.Board with game-level tracking."""

	def __init__(self, board: Optional[chess.Board] = None, max_length: int = 512,
			 variant: VariantDefinition | str | None = None) -> None:
		if board is None:
			active_variant = get_variant(variant) if isinstance(variant, str) or variant is None else variant
			self.board = active_variant.create_board()
		else:
			self.board = board.copy()
		self.max_length = max_length
		self.moves_played = 0

	def make_move(self, move: chess.Move) -> None:
		"""Play one legal move on the board."""
		if move not in self.board.legal_moves:
			from aurorachess.errors import BoardEnvironmentError
			raise BoardEnvironmentError(
				message="Cannot execute an illegal move.",
				code="ERR-ENV-004",
				details=f"Move '{move.uci()}' is not legal in the current position.",
				context={"move": move.uci(), "fen": self.board.fen()},
				resolution="Choose a move from the board's current legal-move generator.",
			)
		self.board.push(move)
		self.moves_played += 1

	def is_terminal(self) -> bool:
		"""Checks all termination conditions."""
		if self.moves_played >= self.max_length:
			return True
		return self.board.is_game_over(claim_draw=True)

	def get_result(self, perspective: chess.Color) -> float:
		"""Returns +1 win, -1 loss, 0 draw for the given perspective."""
		if not self.is_terminal():
			return 0.0
		if self.moves_played >= self.max_length and not self.board.is_game_over(claim_draw=True):
			return 0.0
		outcome = self.board.outcome(claim_draw=True)
		if outcome is None or outcome.winner is None:
			return 0.0
		if outcome.winner == perspective:
			return 1.0
		return -1.0

	def get_result_string(self) -> str:
		"""Return human-readable result string."""
		if not self.is_terminal():
			return "*"
		if self.moves_played >= self.max_length and not self.board.is_game_over(claim_draw=True):
			return "1/2-1/2"
		outcome = self.board.outcome(claim_draw=True)
		if outcome is None:
			return "*"
		if outcome.winner == chess.WHITE:
			return "1-0"
		elif outcome.winner == chess.BLACK:
			return "0-1"
		else:
			return "1/2-1/2"

	def to_pgn(self, white_name: str = "White", black_name: str = "Black") -> str:
		"""Export game as PGN string."""
		game = chess.pgn.Game.from_board(self.board)
		game.headers["White"] = white_name
		game.headers["Black"] = black_name
		game.headers["Result"] = self.get_result_string()
		aliases = getattr(self.board, "aliases", ())
		if aliases:
			game.headers["Variant"] = aliases[0]
		exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
		return game.accept(exporter)

	def copy(self) -> GameState:
		"""Deep copy of the game state."""
		new_state = GameState(self.board, self.max_length)
		new_state.moves_played = self.moves_played
		return new_state
