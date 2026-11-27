"""Random position generation for self-play diversity in AuroraChess."""

from __future__ import annotations
from aurorachess import rules as chess
import random
from typing import List
from aurorachess.variants import VariantDefinition, get_variant

# -------------------------------------------------------------------------
# Random Position Generator
# -------------------------------------------------------------------------

class RandomPositionGenerator:
	"""Generates valid, legal chess positions for anti-overfitting during self-play."""

	def __init__(self, variant: VariantDefinition | str | None = None) -> None:
		"""Initialise a generator that preserves one variant's game rules."""
		self.variant = get_variant(variant) if isinstance(variant, str) or variant is None else variant

	def generate(self, min_moves: int = 8, max_moves: int = 20) -> chess.Board:
		"""Generates one random position by playing a random number of moves."""
		board = self.variant.create_board()
		num_moves = random.randint(min_moves, max_moves)
		for _ in range(num_moves):
			if board.is_game_over():
				break
			legal_moves = list(board.legal_moves)
			if not legal_moves:
				break
			move = random.choice(legal_moves)
			board.push(move)
		return board

	def generate_batch(self, count: int, min_moves: int = 8, max_moves: int = 20) -> List[chess.Board]:
		"""Generates multiple random positions."""
		return [self.generate(min_moves, max_moves) for _ in range(count)]
