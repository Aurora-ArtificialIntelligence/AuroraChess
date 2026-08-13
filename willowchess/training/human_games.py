"""Processor for human-played chess games in WillowChess."""

from __future__ import annotations
import io
import uuid
import chess
import torch
import logging
import chess.pgn
from pathlib import Path
from typing import Union
from willowchess.self_play.worker import TrainingSample
from willowchess.environment.board import BoardEncoder, MoveEncoder
from willowchess.score import result_to_centipawns

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Human Game Processor Subsystem
# -------------------------------------------------------------------------

class HumanGameProcessor:
	"""Processes human-played games into training data."""

	def __init__(self, board_encoder: BoardEncoder, move_encoder: MoveEncoder):
		"""Initialise the human game processor."""
		self.board_encoder = board_encoder
		self.move_encoder = move_encoder

	def _parse_result(self, result: str, turn: chess.Color) -> float:
		"""Parse a PGN result into a centipawn mate score for the current turn."""
		if result == '1-0':
			return result_to_centipawns(1.0 if turn == chess.WHITE else -1.0)
		elif result == '0-1':
			return result_to_centipawns(-1.0 if turn == chess.WHITE else 1.0)
		else:
			return 0.0

	def pgn_to_training_data(self, pgn_path: Union[str, Path]) -> list[TrainingSample]:
		"""Convert a PGN file to training samples."""
		samples = []
		try:
			with open(pgn_path, 'r', encoding='utf-8') as f:
				while True:
					game = chess.pgn.read_game(f)
					if game is None:
						break
					samples.extend(self._process_game(game))
		except Exception as e:
			logger.error("[ERR-TRN-004] PGNParseError: Failed to parse PGN file %s: %s", pgn_path, e)
		return samples

	def pgn_string_to_training_data(self, pgn_string: str) -> list[TrainingSample]:
		"""Convert a PGN string to training samples."""
		samples = []
		try:
			f = io.StringIO(pgn_string)
			while True:
				game = chess.pgn.read_game(f)
				if game is None:
					break
				samples.extend(self._process_game(game))
		except Exception as e:
			logger.error("[ERR-TRN-004] PGNParseError: Failed to parse PGN string: %s", e)
		return samples

	def _process_game(self, game: chess.pgn.Game) -> list[TrainingSample]:
		"""Process a single game into training samples."""
		samples = []
		board = game.board()
		result_str = game.headers.get("Result", "*")
		if result_str == "*":
			return samples
		for move in game.mainline_moves():
			value_target = self._parse_result(result_str, board.turn)
			board_tensor = self.board_encoder.encode(board)
			policy_target = torch.zeros(self.move_encoder.policy_size)
			move_idx = self.move_encoder.encode(move, board)
			if move_idx is not None:
				policy_target[move_idx] = 1.0
				samples.append(TrainingSample(
					board_tensor=board_tensor,
					policy_target=policy_target,
					value_target=value_target
				))
			board.push(move)
		return samples

	def load_game_directory(self, dir_path: Union[str, Path]) -> list[TrainingSample]:
		"""Load all PGN files from a directory."""
		dir_path = Path(dir_path)
		samples = []
		if not dir_path.exists() or not dir_path.is_dir():
			logger.warning("Directory %s does not exist or is not a directory.", dir_path)
			return samples
		for pgn_file in dir_path.glob("*.pgn"):
			samples.extend(self.pgn_to_training_data(pgn_file))
		return samples

	def save_game(self, pgn_string: str, output_dir: Union[str, Path]) -> Path:
		"""Save a PGN game to the output directory with a unique filename."""
		output_dir = Path(output_dir)
		output_dir.mkdir(parents=True, exist_ok=True)
		filename = f"human_game_{uuid.uuid4().hex[:8]}.pgn"
		file_path = output_dir / filename
		with open(file_path, "w", encoding="utf-8") as f:
			f.write(pgn_string)
		return file_path
