"""Board display utilities for the AuroraChess terminal CLI."""

from __future__ import annotations
from aurorachess import rules as chess
from typing import Any, Optional, TYPE_CHECKING
from aurorachess.score import centipawns_to_value, format_centipawns
from aurorachess.reasoning.events import ReasoningEvidence, ReasoningEvent, ReasoningEventType
from aurorachess.reasoning.features import detect_move_features
from aurorachess.reasoning.pv import extract_principal_variation
from aurorachess.reasoning.renderer import render_event

if TYPE_CHECKING:
	from aurorachess.inference.engine import PositionEvaluation

# -------------------------------------------------------------------------
# Terminal Board Display Subsystem
# -------------------------------------------------------------------------

class BoardDisplay:
	"""Renders chess boards and game information in the terminal."""

	SQUARE_WIDTH = 5
	SQUARE_HEIGHT = 2

	PIECES = {
		'P': '♙', 'N': '♘', 'B': '♗', 'R': '♖', 'Q': '♕', 'K': '♔',
		'p': '♟', 'n': '♞', 'b': '♝', 'r': '♜', 'q': '♛', 'k': '♚',
	}

	LIGHT_SQUARE = '\033[48;5;180m'
	DARK_SQUARE = '\033[48;5;95m'
	WHITE_PIECE = '\033[97m'
	# Light grey preserves Black's distinct Unicode glyphs while remaining legible
	# against the dark-square background in terminals.
	BLACK_PIECE = '\033[38;5;250m'
	BOLD = '\033[1m'
	RESET = '\033[0m'
	HIGHLIGHT = '\033[48;5;220m'

	@staticmethod
	def render_board(board: chess.Board, flipped: bool = False,
					 last_move: Optional[chess.Move] = None) -> str:
		"""Render the board as a coloured Unicode string."""
		ranks = range(8) if flipped else range(7, -1, -1)
		files = range(7, -1, -1) if flipped else range(8)
		output = []
		highlight_squares = set()
		if last_move:
			highlight_squares.add(last_move.from_square)
			highlight_squares.add(last_move.to_square)
		for rank in ranks:
			row_str = f" {rank + 1} "
			lower_row = " " * 3
			for file in files:
				square = chess.square(file, rank)
				piece = board.piece_at(square)
				is_light_square = (rank + file) % 2 != 0
				if square in highlight_squares:
					bg_col = BoardDisplay.HIGHLIGHT
				elif is_light_square:
					bg_col = BoardDisplay.LIGHT_SQUARE
				else:
					bg_col = BoardDisplay.DARK_SQUARE
				if piece:
					piece_char = BoardDisplay.PIECES[piece.symbol()]
					fg_col = BoardDisplay.WHITE_PIECE if piece.color == chess.WHITE else BoardDisplay.BLACK_PIECE
					square_str = f"{bg_col}{fg_col}{BoardDisplay.BOLD}  {piece_char}  {BoardDisplay.RESET}"
				else:
					 square_str = f"{bg_col}{' ' * BoardDisplay.SQUARE_WIDTH}{BoardDisplay.RESET}"
				row_str += square_str
				lower_bg = BoardDisplay.HIGHLIGHT if square in highlight_squares else BoardDisplay.LIGHT_SQUARE if is_light_square else BoardDisplay.DARK_SQUARE
				lower_row += f"{lower_bg}{' ' * BoardDisplay.SQUARE_WIDTH}{BoardDisplay.RESET}"
			output.append(row_str)
			output.extend([lower_row] * (BoardDisplay.SQUARE_HEIGHT - 1))
		file_labels = "   "
		for file in files:
			file_labels += f"  {chr(ord('a') + file)}  "
		output.append(file_labels)
		return "\n".join(output)

	@staticmethod
	def render_evaluation_bar(centipawns: float, width: int = 30) -> str:
		"""Render a simple evaluation bar."""
		fill_proportion = (centipawns_to_value(centipawns) + 1.0) / 2.0
		fill_chars = int(round(fill_proportion * width))
		bar = f"[{'#' * fill_chars}{' ' * (width - fill_chars)}] {format_centipawns(centipawns)}"
		return bar

	@staticmethod
	def render_move_history(moves: list[str], current_move: int) -> str:
		"""Render move history in standard notation."""
		output = []
		for i in range(0, len(moves), 2):
			move_num = (i // 2) + 1
			w_move = moves[i]
			b_move = moves[i+1] if i + 1 < len(moves) else ""
			output.append(f"{move_num}. {w_move} {b_move}".strip())
		return " ".join(output)

	@staticmethod
	def render_search_info(evaluation: PositionEvaluation) -> str:
		"""Render search information."""
		info = f"Eval: {format_centipawns(evaluation.centipawns)} | "
		if hasattr(evaluation, 'depth'):
			info += f"Depth: {evaluation.depth} | "
		if hasattr(evaluation, 'nodes_searched'):
			info += f"Nodes: {evaluation.nodes_searched} | "
		elif hasattr(evaluation, 'nodes'):
			info += f"Nodes: {evaluation.nodes} | "
		if hasattr(evaluation, 'evaluation_time'):
			info += f"Time: {evaluation.evaluation_time:.2f}s | "
		elif hasattr(evaluation, 'time'):
			info += f"Time: {evaluation.time:.2f}s | "
		if hasattr(evaluation, 'principal_variation') and evaluation.principal_variation:
			pv_str = " ".join(m.uci() if hasattr(m, 'uci') else str(m) for m in evaluation.principal_variation[:5])
			info += f"PV: {pv_str}"
		return info

	@staticmethod
	def get_principal_variation(root_node: Any, board: chess.Board, max_depth: int = 5) -> list[str]:
		"""Extract the principal variation move sequence from an MCTS root node."""
		pv = []
		temp_board = board.copy()
		for best_move in extract_principal_variation(root_node, board, max_depth=max_depth):
			try:
				move_san = temp_board.san(best_move)
			except (AssertionError, ValueError):
				move_san = best_move.uci()
			pv.append(move_san)
			temp_board.push(best_move)
		return pv

	@staticmethod
	def render_thoughts(board: chess.Board, root_node: Any,
						current_depth: int, target_depth: int,
						eval_value: float, top_n: int = 5,
						current_sims: Optional[int] = None) -> str:
		"""Render a compatibility thought without exposing raw search diagnostics."""
		children = getattr(root_node, "children", None) or {}
		if not children:
			return "My search has not identified a stable candidate yet."
		move, _ = max(
			children.items(),
			key=lambda item: (getattr(item[1], "visit_count", 0), getattr(item[1], "prior", 0.0)),
		)
		try:
			move_san = board.san(move)
		except (AssertionError, ValueError):
			move_san = move.uci()
		features = detect_move_features(board, move)
		pv = extract_principal_variation(root_node, board, max_depth=5)
		event = ReasoningEvent(
			event_type=ReasoningEventType.CANDIDATE_EMERGED,
			move_uci=move.uci(),
			move_san=move_san,
			significance=0.5,
			reason_codes=features.reason_codes,
			principal_variation=tuple(item.uci() for item in pv),
			evidence=(
				ReasoningEvidence("objective_move_features", features.to_dict()),
				ReasoningEvidence("principal_variation", {"moves": [item.uci() for item in pv]}),
			),
		)
		return str(render_event(event))

	@staticmethod
	def render_game_header(white_name: str, black_name: str,
						   time_control: str = 'Unlimited') -> str:
		"""Render the game header with player names."""
		header = f"{white_name} (White) vs {black_name} (Black)\n"
		header += f"Time Control: {time_control}\n"
		header += "-" * 40
		return header
