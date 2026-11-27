from __future__ import annotations
"""Self-play worker pipeline for generating training game records for AuroraChess."""

import random
import inspect
import time
import torch
from aurorachess import rules as chess
import logging
from dataclasses import dataclass
from typing import Optional, Callable, Any
from aurorachess.config import MCTSConfig, SelfPlayConfig
from aurorachess.model.network import ChessNetwork
from aurorachess.mcts.search import MCTS
from aurorachess.environment.board import BoardEncoder, MoveEncoder
from aurorachess.environment.encoding import EncodedPosition, PositionEncoder
from aurorachess.environment.game import GameState
from aurorachess.environment.positions import RandomPositionGenerator
from aurorachess.variants import VariantDefinition, get_variant
from aurorachess.logging import log_event, traced_operation

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Training Sample & Game Record Containers
# -------------------------------------------------------------------------

@dataclass
class TrainingSample:
	"""A training sample with a bounded side-to-move outcome target."""
	board_tensor: torch.Tensor | EncodedPosition
	policy_target: torch.Tensor
	value_target: float

@dataclass
class GameRecord:
	"""A complete self-play game record."""
	samples: list[TrainingSample]
	result: float
	num_moves: int
	pgn: str
	starting_fen: str

# -------------------------------------------------------------------------
# Self-Play Worker
# -------------------------------------------------------------------------

class SelfPlayWorker:
	"""Generates self-play games for training."""

	_RANDOM_POSITION_ATTEMPTS = 8

	def __init__(self, network: ChessNetwork, mcts_config: MCTSConfig,
				 self_play_config: SelfPlayConfig, board_encoder: BoardEncoder | PositionEncoder,
				 move_encoder: MoveEncoder, device: torch.device,
				 variant: VariantDefinition | str | None = None):
		"""Initialise the self-play worker."""
		self.mcts = MCTS(network, mcts_config, board_encoder, move_encoder, device)
		self.self_play_config = self_play_config
		self.board_encoder = board_encoder
		self.move_encoder = move_encoder
		self.device = device
		self.mcts_config = mcts_config
		self.variant = get_variant(variant) if isinstance(variant, str) or variant is None else variant
		self.random_pos_gen = RandomPositionGenerator(self.variant)
		self.last_generation_profile: dict[str, float | int] = {}

	def _record_mcts_profile(self) -> None:
		"""Accumulate MCTS timing and batch-width telemetry for the active generation."""
		stats = self.mcts.last_batch_stats
		if not stats:
			return
		self.last_generation_profile["search_calls"] = int(self.last_generation_profile.get("search_calls", 0)) + 1
		for key, value in stats.items():
			if not isinstance(value, (int, float)):
				continue
			if key.endswith("_seconds"):
				self.last_generation_profile[key] = float(self.last_generation_profile.get(key, 0.0)) + float(value)
			elif key in {"active_searches", "average_leaves_per_forward"}:
				self.last_generation_profile[key] = float(self.last_generation_profile.get(key, 0.0)) + float(value)
			elif key.startswith("accelerator_"):
				self.last_generation_profile[key] = float(value)

	def play_game(self, starting_position: Optional[chess.Board] = None) -> GameRecord:
		"""Play a complete self-play game."""
		game = GameState(starting_position, max_length=self.self_play_config.max_game_length, variant=self.variant)
		starting_fen = game.board.fen()
		log_event(
			logger,
			logging.DEBUG,
			"self_play.game_started",
			"Started self-play game.",
			variant=self.variant.name,
			starting_fen=starting_fen,
			maximum_moves=self.self_play_config.max_game_length,
		)
		samples: list[tuple[torch.Tensor | EncodedPosition, torch.Tensor, bool]] = []
		while not game.is_terminal():
			board_tensor = self.board_encoder.encode(game.board)
			temp = self.mcts_config.temperature if game.moves_played < self.mcts_config.temperature_threshold else self.mcts_config.temperature_final
			mcts_result = self.mcts.search(game.board)
			move, policy_tensor = self.mcts.get_action_probabilities(game.board, temp, visit_dist=mcts_result)
			log_event(
				logger,
				logging.DEBUG,
				"self_play.move_selected",
				"Selected self-play move from MCTS visit distribution.",
				ply=game.moves_played + 1,
				fen=game.board.fen(),
				move=move.uci(),
				temperature=temp,
				candidate_moves=len(mcts_result),
			)
			samples.append((board_tensor, policy_tensor, game.board.turn))
			game.make_move(move)
		final_result = game.get_result(chess.WHITE)
		training_samples = []
		for board_tensor, policy_target, player_to_move in samples:
			result = final_result if player_to_move == chess.WHITE else -final_result
			training_samples.append(TrainingSample(
				board_tensor=board_tensor,
				policy_target=policy_target,
				value_target=float(result)
			))
		if hasattr(game, "to_pgn"):
			pgn_str = game.to_pgn()
		else:
			pgn_node = chess.pgn.Game.from_board(game.board)
			pgn_str = str(pgn_node)
		record = GameRecord(
			samples=training_samples,
			result=float(final_result),
			num_moves=game.moves_played,
			pgn=pgn_str,
			starting_fen=starting_fen
		)
		log_event(
			logger,
			logging.DEBUG,
			"self_play.game_completed",
			"Completed self-play game.",
			variant=self.variant.name,
			result=record.result,
			moves=record.num_moves,
			samples=len(record.samples),
			final_fen=game.board.fen(),
		)
		return record

	def _resolved_inference_batch_size(self) -> int:
		"""Resolve automatic batching without changing CPU single-game behaviour."""
		configured_size = self.self_play_config.inference_batch_size
		if configured_size > 0:
			return configured_size
		return 32 if self.device.type == "cuda" else 1

	def _generate_viable_random_position(self) -> Optional[chess.Board]:
		"""Return a non-terminal random start or deterministically fall back to the initial board."""
		minimum_moves = self.self_play_config.random_position_min_moves
		maximum_moves = self.self_play_config.random_position_max_moves
		for _ in range(self._RANDOM_POSITION_ATTEMPTS):
			position = self.random_pos_gen.generate(minimum_moves, maximum_moves)
			if not position.is_game_over(claim_draw=True) and any(position.legal_moves):
				return position
		log_event(
			logger,
			logging.WARNING,
			"self_play.random_position_fallback",
			"Random position generation repeatedly produced terminal starts; using the variant initial position.",
			attempts=self._RANDOM_POSITION_ATTEMPTS,
			variant=self.variant.name,
		)
		return None

	def _finalise_batched_game(
		self,
		game: GameState,
		game_samples: list[tuple[torch.Tensor | EncodedPosition, torch.Tensor, bool]],
		starting_fen: str,
	) -> GameRecord:
		"""Convert a completed batched game into bounded training samples."""
		final_result = game.get_result(chess.WHITE)
		training_samples = [
			TrainingSample(
				board_tensor=board_tensor,
				policy_target=policy_target,
				value_target=float(final_result if player_to_move == chess.WHITE else -final_result),
			)
			for board_tensor, policy_target, player_to_move in game_samples
		]
		pgn_str = game.to_pgn() if hasattr(game, "to_pgn") else str(chess.pgn.Game.from_board(game.board))
		record = GameRecord(
			samples=training_samples,
			result=float(final_result),
			num_moves=game.moves_played,
			pgn=pgn_str,
			starting_fen=starting_fen,
		)
		log_event(
			logger,
			logging.DEBUG,
			"self_play.game_completed",
			"Completed batched self-play game.",
			variant=self.variant.name,
			result=record.result,
			moves=record.num_moves,
			samples=len(record.samples),
			final_fen=game.board.fen(),
		)
		return record

	def _play_game_stream(
		self,
		starting_positions: list[Optional[chess.Board]],
		concurrency: int,
		completed: Optional[Callable] = None,
	) -> list[GameRecord]:
		"""Keep concurrent self-play slots occupied until all requested games finish."""
		if not starting_positions:
			return []
		concurrency = max(1, min(concurrency, len(starting_positions)))
		records: list[Optional[GameRecord]] = [None] * len(starting_positions)
		active: dict[int, tuple[GameState, str, list[tuple[torch.Tensor | EncodedPosition, torch.Tensor, bool]]]] = {}
		next_index = 0
		def fill_slots() -> None:
			nonlocal next_index
			while next_index < len(starting_positions) and len(active) < concurrency:
				index = next_index
				next_index += 1
				game = GameState(
					starting_positions[index],
					max_length=self.self_play_config.max_game_length,
					variant=self.variant,
				)
				starting_fen = game.board.fen()
				log_event(
					logger,
					logging.DEBUG,
					"self_play.game_started",
					"Started streamed self-play game.",
					variant=self.variant.name,
					game_index=index,
					starting_fen=starting_fen,
					maximum_moves=self.self_play_config.max_game_length,
				)
				if game.is_terminal():
					records[index] = self._finalise_batched_game(game, [], starting_fen)
					if completed is not None:
						completed(records[index])
				else:
					active[index] = (game, starting_fen, [])
		fill_slots()
		while active:
			active_indices = list(active)
			active_boards = [active[index][0].board for index in active_indices]
			visit_distributions = self.mcts.search_many(active_boards)
			self._record_mcts_profile()
			completed_indices = []
			for index, visit_distribution in zip(active_indices, visit_distributions):
				game, starting_fen, game_samples = active[index]
				board_tensor = self.board_encoder.encode(game.board)
				temperature = self.mcts_config.temperature if game.moves_played < self.mcts_config.temperature_threshold else self.mcts_config.temperature_final
				move, policy_tensor = self.mcts.get_action_probabilities(
					game.board, temperature, visit_dist=visit_distribution
				)
				log_event(
					logger,
					logging.DEBUG,
					"self_play.move_selected",
					"Selected self-play move from streamed MCTS visit distribution.",
					game_index=index,
					ply=game.moves_played + 1,
					fen=game.board.fen(),
					move=move.uci(),
					temperature=temperature,
					candidate_moves=len(visit_distribution),
				)
				game_samples.append((board_tensor, policy_tensor, game.board.turn))
				game.make_move(move)
				if game.is_terminal():
					records[index] = self._finalise_batched_game(game, game_samples, starting_fen)
					if completed is not None:
						completed(records[index])
					completed_indices.append(index)
			for index in completed_indices:
				del active[index]
			fill_slots()
		if any(record is None for record in records):
			raise RuntimeError("Self-play stream ended before every requested game produced a record.")
		return [record for record in records if record is not None]

	def _play_game_batch(self, starting_positions: list[Optional[chess.Board]]) -> list[GameRecord]:
		"""Play one fixed set of independent games through the streamed scheduler."""
		return self._play_game_stream(starting_positions, max(1, len(starting_positions)))

	def generate_games(self, num_games: int,
					   random_position_ratio: float = 0.05,
					   progress_callback: Optional[Callable] = None) -> list[GameRecord]:
		"""Generate multiple self-play games."""
		if not 0.0 <= random_position_ratio <= 1.0:
			raise ValueError("random_position_ratio must be in the inclusive range [0, 1].")
		generation_started = time.perf_counter()
		self.last_generation_profile = {}
		if self.device.type == "cuda":
			torch.cuda.reset_peak_memory_stats(self.device)
		batch_size = self._resolved_inference_batch_size()
		log_event(
			logger,
			logging.INFO,
			"self_play.batch_started",
			"Generating self-play games.",
			variant=self.variant.name,
			games_requested=num_games,
			random_position_ratio=random_position_ratio,
			inference_batch_size=batch_size,
		)
		starting_positions = []
		random_state = random.getstate() if self.mcts_config.deterministic else None
		if random_state is not None:
			random.seed(0)
		try:
			for _ in range(num_games):
				use_random_position = random.random() < random_position_ratio
				starting_positions.append(self._generate_viable_random_position() if use_random_position else None)
		finally:
			if random_state is not None:
				random.setstate(random_state)
		callback_type = 1
		if progress_callback is not None:
			try:
				inspect.signature(progress_callback).bind(None)
			except TypeError:
				inspect.signature(progress_callback).bind(1, num_games)
				callback_type = 2
		completed_count = 0
		def completed(record: GameRecord) -> None:
			nonlocal completed_count
			completed_count += 1
			if progress_callback is not None:
				if callback_type == 1:
					progress_callback(record)
				else:
					progress_callback(completed_count, num_games)
		with traced_operation(logger, "self_play.game_stream", "Generating streamed self-play games.", games_requested=num_games, maximum_concurrency=min(batch_size, max(0, num_games))):
			if batch_size > 1:
				games = self._play_game_stream(starting_positions, batch_size, completed)
			else:
				games = []
				for position in starting_positions:
					record = self.play_game(position)
					games.append(record)
					completed(record)
		duration_seconds = time.perf_counter() - generation_started
		total_samples = sum(len(record.samples) for record in games)
		search_calls = int(self.last_generation_profile.get("search_calls", 0))
		if search_calls:
			for key in ("active_searches", "average_leaves_per_forward"):
				if key in self.last_generation_profile:
					self.last_generation_profile[key] = round(float(self.last_generation_profile[key]) / search_calls, 3)
		log_event(
			logger,
			logging.INFO,
			"self_play.batch_completed",
			"Completed self-play game batch.",
			games_completed=len(games),
			total_samples=total_samples,
			inference_batch_size=batch_size,
			duration_seconds=round(duration_seconds, 6),
			samples_per_second=round(total_samples / max(1e-6, duration_seconds), 3),
			mcts_profile=self.last_generation_profile,
		)
		return games
