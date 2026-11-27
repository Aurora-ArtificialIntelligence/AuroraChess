"""Monte Carlo Tree Search node structure and PUCT selection for AuroraChess."""

from __future__ import annotations
import math
from aurorachess import rules as chess
from typing import Dict, Optional, Tuple

# -------------------------------------------------------------------------
# MCTS Node Class
# -------------------------------------------------------------------------

class MCTSNode:
	"""A node in the MCTS search tree."""

	__slots__ = [
		'visit_count', 'total_value', 'prior', 'children',
		'parent', 'move', 'is_terminal', 'terminal_value', 'depth',
		'virtual_visit_count', 'virtual_value'
	]

	def __init__(self, prior: float = 0.0, move: Optional[chess.Move] = None,
				 parent: Optional[MCTSNode] = None, depth: int = 0):
		"""Initialise a new MCTS node."""
		self.visit_count: int = 0
		self.total_value: float = 0.0
		self.prior: float = prior
		self.children: Dict[chess.Move, MCTSNode] = {}
		self.parent: Optional[MCTSNode] = parent
		self.move: Optional[chess.Move] = move
		self.is_terminal: bool = False
		self.terminal_value: Optional[float] = None
		self.depth: int = depth
		self.virtual_visit_count: int = 0
		self.virtual_value: float = 0.0

	def get_max_depth(self) -> int:
		"""Get maximum depth of the search tree rooted at this node."""
		if not self.children:
			return self.depth
		return max(child.get_max_depth() for child in self.children.values())

	@property
	def q_value(self) -> float:
		"""Mean action value Q(s,a) = W(s,a) / N(s,a)."""
		if self.visit_count == 0:
			return 0.0
		return self.total_value / self.visit_count

	def is_expanded(self) -> bool:
		"""Check if this node has been expanded (has children)."""
		return bool(self.children)

	def select_child(self, c_puct: float, fpu_value: float = -1.0) -> Tuple[chess.Move, MCTSNode]:
		"""Select child using PUCT formula."""
		best_score = -float('inf')
		best_move = None
		best_child = None
		parent_visits = max(1, self.visit_count)
		exploration_factor = c_puct * math.sqrt(parent_visits)
		for move, child in self.children.items():
			effective_visits = child.visit_count + child.virtual_visit_count
			if effective_visits > 0:
				# Values are recorded from the perspective of the player to move at
				# each node. A child therefore represents the opponent's perspective.
				q = -(child.total_value + child.virtual_value) / effective_visits
			else:
				q = fpu_value
			u = exploration_factor * child.prior / (1 + effective_visits)
			score = q + u
			if score > best_score:
				best_score = score
				best_move = move
				best_child = child
		if best_move is None or best_child is None:
			raise RuntimeError("Expanded MCTS node did not contain a selectable child.")
		return best_move, best_child

	def apply_virtual_loss(self, amount: float) -> None:
		"""Temporarily discourage another parallel selection from choosing this node."""
		self.virtual_visit_count += 1
		self.virtual_value += amount

	def revert_virtual_loss(self, amount: float) -> None:
		"""Remove one temporary virtual-loss reservation."""
		if self.virtual_visit_count <= 0:
			from aurorachess.errors import MCTSError
			raise MCTSError(
				message="Cannot release an unreserved MCTS virtual loss.",
				code="ERR-MCT-004",
				details="The node has no outstanding virtual visit reservation.",
				context={"move": self.move.uci() if self.move is not None else None, "depth": self.depth},
				resolution="Balance every parallel leaf reservation with exactly one release before applying its value.",
			)
		self.virtual_visit_count -= 1
		self.virtual_value -= amount
