"""Principal-variation extraction shared by inference and presentation layers."""

from __future__ import annotations
from aurorachess import rules as chess
from typing import Any


def extract_principal_variation(
	root_node: Any,
	board: chess.Board,
	max_depth: int = 8,
) -> list[chess.Move]:
	"""Follow the most visited legal continuation without mutating the caller board."""
	if max_depth <= 0:
		return []
	line: list[chess.Move] = []
	node = root_node
	position = board.copy(stack=False)
	seen_positions = {position.fen(en_passant="fen")}
	for _ in range(max_depth):
		children = getattr(node, "children", None)
		if not children or position.is_game_over(claim_draw=True):
			break
		ordered = sorted(
			children.items(),
			key=lambda item: (getattr(item[1], "visit_count", 0), getattr(item[1], "prior", 0.0)),
			reverse=True,
		)
		selected = next(
			((move, child) for move, child in ordered if move in position.legal_moves and getattr(child, "visit_count", 0) > 0),
			None,
		)
		if selected is None:
			break
		move, node = selected
		line.append(move)
		position.push(move)
		key = position.fen(en_passant="fen")
		if key in seen_positions:
			break
		seen_positions.add(key)
	return line
