"""Stockfish mentor for generating high-quality training data in AuroraChess."""

from __future__ import annotations
import os
import torch
import shutil
import logging
from aurorachess import rules as chess
from typing import Optional, Any
from aurorachess.config import MentorConfig
from aurorachess.model.network import ChessNetwork
from aurorachess.self_play.worker import TrainingSample
from aurorachess.environment.board import BoardEncoder, MoveEncoder
from aurorachess.environment.encoding import PositionEncoder
from aurorachess.score import centipawns_to_value
from aurorachess.variants import VariantDefinition, get_variant
from aurorachess.rules.uci import UCIClient

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Stockfish Mentor Subsystem
# -------------------------------------------------------------------------

class StockfishMentor:
	"""Generates mentor data through an external Stockfish-family UCI process."""

	def __init__(self, config: MentorConfig, board_encoder: BoardEncoder | PositionEncoder,
				 move_encoder: MoveEncoder,
				 variant: VariantDefinition | str | None = None):
		"""Initialise the Stockfish mentor."""
		self.config = config
		self.board_encoder = board_encoder
		self.move_encoder = move_encoder
		self.variant = get_variant(variant) if isinstance(variant, str) or variant is None else variant
		self._engine = self._init_stockfish(config)

	def _init_stockfish(self, config: MentorConfig) -> Optional[UCIClient]:
		"""Initialise the Stockfish engine process."""
		if not config.enabled:
			logger.info("Stockfish mentor disabled by configuration.")
			return None
		is_fairy_variant = not self.variant.stockfish_supported
		configured_path = getattr(config, 'fairy_stockfish_path', None) if is_fairy_variant else getattr(config, 'stockfish_path', None)
		default_binary = 'fairy-stockfish' if is_fairy_variant else 'stockfish'
		stockfish_path = configured_path or default_binary
		if stockfish_path == default_binary or not os.path.exists(stockfish_path):
			found_path = shutil.which(default_binary)
			if found_path:
				stockfish_path = found_path
			else:
				logger.warning("[ERR-TRN-002] StockfishMentorError: %s binary not found. Mentor will be disabled.", default_binary)
				return None
		try:
			engine = UCIClient(stockfish_path)
			options: dict[str, Any] = {}
			if 'Threads' in engine.options:
				options['Threads'] = max(1, int(config.threads))
			if self.variant.name == 'chess960' and 'UCI_Chess960' in engine.options:
				options['UCI_Chess960'] = True
			if is_fairy_variant and self.variant.fairy_stockfish_variant and 'UCI_Variant' in engine.options:
				options['UCI_Variant'] = self.variant.fairy_stockfish_variant
			if options:
				engine.configure(options)
			logger.info("Successfully initialised external mentor at %s for %s", stockfish_path, self.variant.name)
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
			policy_target = torch.zeros(self.move_encoder.policy_size)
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
		from aurorachess.environment.positions import RandomPositionGenerator
		generator = RandomPositionGenerator(self.variant)
		return [generator.generate(min_moves=4, max_moves=25) for _ in range(count)]

	def _analyse_position(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
		"""Get Stockfish analysis."""
		if not self._engine:
			return {}, 0.0
		depth = getattr(self.config, 'analysis_depth', 15)
		time_limit = getattr(self.config, 'analysis_time_limit', None)
		try:
			info = self._engine.analyse(board, depth=depth, time_limit=time_limit, multipv=3)
			if not info:
				return {}, 0.0
			moves = []
			scores = []
			for pv_info in info:
				if pv_info.pv:
					moves.append(pv_info.pv[0])
					scores.append(float(pv_info.score_cp))
			if not moves:
				return {}, 0.0
			scores_t = torch.tensor(scores, dtype=torch.float32) / 100.0
			probs = torch.softmax(scores_t, dim=0).tolist()
			analysis = {m: p for m, p in zip(moves, probs)}
			best_score = scores[0]
			return analysis, centipawns_to_value(float(best_score))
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
			except Exception:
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
