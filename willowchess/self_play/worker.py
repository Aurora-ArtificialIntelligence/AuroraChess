"""Self-play worker pipeline for generating training game records for WillowChess."""

from __future__ import annotations
import random
import time
import torch
import chess
import logging
import chess.pgn
from dataclasses import dataclass
from typing import Optional, Callable, Any
from willowchess.config import MCTSConfig, SelfPlayConfig
from willowchess.model.network import ChessNetwork
from willowchess.mcts.search import MCTS
from willowchess.environment.board import BoardEncoder, MoveEncoder
from willowchess.environment.game import GameState
from willowchess.environment.positions import RandomPositionGenerator
from willowchess.score import result_to_centipawns
from willowchess.variants import VariantDefinition, get_variant
from willowchess.logging import log_event, traced_operation

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Training Sample & Game Record Containers
# -------------------------------------------------------------------------

@dataclass
class TrainingSample:
	"""A training sample with a side-to-move centipawn value target."""
	board_tensor: torch.Tensor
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

	def __init__(self, network: ChessNetwork, mcts_config: MCTSConfig,
				 self_play_config: SelfPlayConfig, board_encoder: BoardEncoder,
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
			elif key.startswith("cuda_"):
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
		samples: list[tuple[torch.Tensor, torch.Tensor, bool]] = []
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
			val_target = result_to_centipawns(result)
			training_samples.append(TrainingSample(
				board_tensor=board_tensor,
				policy_target=policy_target,
				value_target=float(val_target)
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
		return 192 if self.device.type == "cuda" else 1

	def _play_game_batch(self, starting_positions: list[Optional[chess.Board]]) -> list[GameRecord]:
		"""Play independent games in lockstep so MCTS leaves can be batched."""
		games = [
			GameState(position, max_length=self.self_play_config.max_game_length, variant=self.variant)
			for position in starting_positions
		]
		starting_fens = [game.board.fen() for game in games]
		samples: list[list[tuple[torch.Tensor, torch.Tensor, bool]]] = [[] for _ in games]
		for game, starting_fen in zip(games, starting_fens):
			log_event(
				logger,
				logging.DEBUG,
				"self_play.game_started",
				"Started batched self-play game.",
				variant=self.variant.name,
				starting_fen=starting_fen,
				maximum_moves=self.self_play_config.max_game_length,
			)
		active_indices = [index for index, game in enumerate(games) if not game.is_terminal()]
		while active_indices:
			active_boards = [games[index].board for index in active_indices]
			visit_distributions = self.mcts.search_many(active_boards)
			self._record_mcts_profile()
			for index, visit_distribution in zip(active_indices, visit_distributions):
				game = games[index]
				board_tensor = self.board_encoder.encode(game.board)
				temperature = self.mcts_config.temperature if game.moves_played < self.mcts_config.temperature_threshold else self.mcts_config.temperature_final
				move, policy_tensor = self.mcts.get_action_probabilities(
					game.board, temperature, visit_dist=visit_distribution
				)
				log_event(
					logger,
					logging.DEBUG,
					"self_play.move_selected",
					"Selected self-play move from batched MCTS visit distribution.",
					ply=game.moves_played + 1,
					fen=game.board.fen(),
					move=move.uci(),
					temperature=temperature,
					candidate_moves=len(visit_distribution),
				)
				samples[index].append((board_tensor, policy_tensor, game.board.turn))
				game.make_move(move)
			active_indices = [index for index in active_indices if not games[index].is_terminal()]
		records = []
		for game, game_samples, starting_fen in zip(games, samples, starting_fens):
			final_result = game.get_result(chess.WHITE)
			training_samples = [
				TrainingSample(
					board_tensor=board_tensor,
					policy_target=policy_target,
					value_target=float(result_to_centipawns(
						final_result if player_to_move == chess.WHITE else -final_result
					)),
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
			records.append(record)
		return records

	def generate_games(self, num_games: int,
					   random_position_ratio: float = 0.05,
					   progress_callback: Optional[Callable] = None) -> list[GameRecord]:
		"""Generate multiple self-play games."""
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
		games = []
		callback_type = 0
		for first_game in range(0, num_games, batch_size):
			batch_count = min(batch_size, num_games - first_game)
			starting_positions = []
			for _ in range(batch_count):
				use_random_position = random.random() < random_position_ratio
				if use_random_position:
					min_moves = self.self_play_config.random_position_min_moves
					max_moves = self.self_play_config.random_position_max_moves
					starting_positions.append(self.random_pos_gen.generate(min_moves, max_moves))
				else:
					starting_positions.append(None)
			with traced_operation(
				logger,
				"self_play.game_batch",
				"Generating self-play game batch.",
				first_game=first_game + 1,
				games_in_batch=batch_count,
				games_requested=num_games,
			):
				records = self._play_game_batch(starting_positions) if batch_size > 1 else [
					self.play_game(starting_positions[0])
				]
			for offset, record in enumerate(records):
				game_number = first_game + offset + 1
				games.append(record)
				if progress_callback is not None:
					if callback_type == 1:
						progress_callback(record)
					elif callback_type == 2:
						progress_callback(game_number, num_games)
					else:
						try:
							progress_callback(record)
							callback_type = 1
						except TypeError:
							progress_callback(game_number, num_games)
							callback_type = 2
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
