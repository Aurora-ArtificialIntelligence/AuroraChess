"""Stockfish mentor for generating high-quality training data in WillowChess."""

from __future__ import annotations
import os
import torch
import shutil
import logging
import chess
import chess.engine
from typing import Optional, Any
from willowchess.config import MentorConfig
from willowchess.model.network import ChessNetwork
from willowchess.self_play.worker import TrainingSample
from willowchess.environment.board import BoardEncoder, MoveEncoder

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Stockfish Mentor Subsystem
# -------------------------------------------------------------------------

class StockfishMentor:
	"""Generates training data using Stockfish as a mentor."""

	def __init__(self, config: MentorConfig, board_encoder: BoardEncoder,
				 move_encoder: MoveEncoder):
		"""Initialise the Stockfish mentor."""
		self.config = config
		self.board_encoder = board_encoder
		self.move_encoder = move_encoder
		self._engine = self._init_stockfish(config)

	def _init_stockfish(self, config: MentorConfig) -> Optional[chess.engine.SimpleEngine]:
		"""Initialise the Stockfish engine process."""
		stockfish_path = getattr(config, 'stockfish_path', None) or 'stockfish'
		if stockfish_path == 'stockfish' or not os.path.exists(stockfish_path):
			found_path = shutil.which('stockfish')
			if found_path:
				stockfish_path = found_path
			else:
				logger.warning("[ERR-TRN-002] StockfishMentorError: Stockfish binary not found. Mentor will be disabled.")
				return None
		try:
			engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
			threads = getattr(config, 'threads', 1)
			hash_size = getattr(config, 'hash', 16)
			engine.configure({"Threads": threads, "Hash": hash_size})
			logger.info("Successfully initialised Stockfish mentor at %s", stockfish_path)
			return engine
		except Exception as e:
			logger.warning("[ERR-TRN-002] StockfishMentorError: Failed to start Stockfish at %s: %s. Mentor will be disabled.", stockfish_path, e)
			return None

	def generate_training_data(
		self, model: ChessNetwork, device: torch.device,
		generation: int
	) -> list[TrainingSample]:
		"""Generate mentor training samples."""
		if not self.is_available():
			return []
		mentor_ratio = self.config.get_mentor_ratio(generation)
		max_positions = getattr(self.config, 'positions_per_generation', 50)
		num_positions = max(1, int(max_positions * mentor_ratio)) if mentor_ratio > 0 else 0
		if num_positions <= 0:
			return []
		positions = self._generate_challenging_positions(num_positions)
		samples = []
		for board in positions:
			analysis, value = self._analyse_position(board)
			if not analysis:
				continue
			policy_target = torch.zeros(self.move_encoder.POLICY_SIZE)
			total_prob = sum(analysis.values())
			if total_prob > 0:
				for move, prob in analysis.items():
					move_idx = self.move_encoder.encode(move, board)
					if move_idx is not None:
						policy_target[move_idx] = prob / total_prob
			board_tensor = self.board_encoder.encode(board)
			samples.append(TrainingSample(
				board_tensor=board_tensor,
				policy_target=policy_target,
				value_target=value
			))
		return samples

	def _generate_challenging_positions(self, count: int) -> list[chess.Board]:
		"""Generate positions that are instructive for training using random ply walks."""
		from willowchess.environment.positions import RandomPositionGenerator
		generator = RandomPositionGenerator()
		return [generator.generate(min_moves=4, max_moves=25) for _ in range(count)]

	def _analyse_position(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
		"""Get Stockfish analysis."""
		if not self._engine:
			return {}, 0.0
		depth = getattr(self.config, 'analysis_depth', 15)
		limit = chess.engine.Limit(depth=depth)
		try:
			info = self._engine.analyse(board, limit, multipv=3)
			if not info:
				return {}, 0.0
			moves = []
			scores = []
			for pv_info in info:
				if 'pv' in pv_info and len(pv_info['pv']) > 0:
					move = pv_info['pv'][0]
					score = pv_info['score'].pov(board.turn).score(mate_score=10000)
					moves.append(move)
					scores.append(score if score is not None else 0.0)
			if not moves:
				return {}, 0.0
			scores_t = torch.tensor(scores, dtype=torch.float32) / 100.0
			probs = torch.softmax(scores_t, dim=0).tolist()
			analysis = {m: p for m, p in zip(moves, probs)}
			best_score = scores[0]
			value = torch.tanh(torch.tensor(best_score / 400.0, dtype=torch.float32)).item()
			return analysis, value
		except Exception as e:
			logger.warning("Error analysing position: %s", e)
			return {}, 0.0

	def is_available(self) -> bool:
		"""Check if Stockfish is available."""
		return self._engine is not None

	def close(self) -> None:
		"""Clean up Stockfish process."""
		if self._engine:
			try:
				self._engine.quit()
			except (chess.engine.EngineTerminatedError, Exception):
				logger.debug("Engine already terminated, nothing to quit.")
			self._engine = None

	def __enter__(self) -> StockfishMentor:
		"""Context manager entry."""
		return self

	def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
		"""Context manager exit with resource cleanup."""
		self.close()

	def __del__(self) -> None:
		"""Destructor to ensure process cleanup."""
		self.close()
