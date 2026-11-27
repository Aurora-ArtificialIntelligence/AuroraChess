"""Model evaluation module for comparing networks."""

from __future__ import annotations
import math
import random
import time
import logging
from aurorachess import rules as chess
import torch
from dataclasses import dataclass
from typing import Any, Optional
from aurorachess.config import EvaluationConfig, MCTSConfig
from aurorachess.environment.board import BoardEncoder, MoveEncoder
from aurorachess.environment.encoding import PositionEncoder
from aurorachess.environment.positions import RandomPositionGenerator
from aurorachess.mcts.search import MCTS
from aurorachess.model.network import ChessNetwork
from aurorachess.variants import VariantDefinition, get_variant
from aurorachess.logging import log_event

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Match Result Data Container
# -------------------------------------------------------------------------

@dataclass
class MatchResult:
	"""Results from a match between two models."""

	wins: int
	draws: int
	losses: int
	total_games: int
	avg_game_length: float

	@property
	def win_rate(self) -> float:
		"""Calculate the win rate (draws count as 0.5)."""
		return (self.wins + 0.5 * self.draws) / max(1, self.total_games)

	def __repr__(self) -> str:
		return (
			f"MatchResult(W={self.wins} D={self.draws} L={self.losses}, "
			f"win_rate={self.win_rate * 100:.1f}%, avg_len={self.avg_game_length:.1f})"
		)

# -------------------------------------------------------------------------
# Model Evaluator Subsystem
# -------------------------------------------------------------------------

class ModelEvaluator:
	"""Evaluates neural networks against each other in head-to-head matches."""

	def __init__(
		self,
		config: EvaluationConfig,
		board_encoder: BoardEncoder | PositionEncoder,
		move_encoder: MoveEncoder,
		device: torch.device,
		variant: VariantDefinition | str | None = None,
	):
		"""Initialise the evaluator."""
		self.config = config
		self.board_encoder = board_encoder
		self.move_encoder = move_encoder
		self.device = device
		self.variant = get_variant(variant) if isinstance(variant, str) or variant is None else variant
		self.random_pos_gen = RandomPositionGenerator(self.variant)
		self._eval_mcts_config = MCTSConfig(
			depth=getattr(config, "depth_per_move", getattr(config, "depth", 64)),
			num_simulations=getattr(config, "simulations_per_move", getattr(config, "simulations", 400)),
			c_puct=2.5,
			dirichlet_alpha=0.3,
			dirichlet_epsilon=0.0,
			temperature=0.05,
			temperature_threshold=0,
			temperature_final=0.05,
			add_noise=False,
		)

	def evaluate_against_champion(
		self,
		challenger: ChessNetwork,
		champion: ChessNetwork,
		num_games: Optional[int] = None,
	) -> MatchResult:
		"""Play challenger vs champion, alternating colours."""
		games_to_play = num_games if num_games is not None else self.config.num_games
		wins = 0
		draws = 0
		losses = 0
		total_moves = 0
		challenger.eval()
		champion.eval()
		challenger_mcts = MCTS(
			challenger,
			self._eval_mcts_config,
			self.board_encoder,
			self.move_encoder,
			self.device,
		)
		champion_mcts = MCTS(
			champion,
			self._eval_mcts_config,
			self.board_encoder,
			self.move_encoder,
			self.device,
		)
		batch_size = self._resolved_inference_batch_size()
		for first_game in range(0, games_to_play, batch_size):
			game_indices = range(first_game, min(games_to_play, first_game + batch_size))
			if batch_size == 1:
				game_idx = first_game
				challenger_is_white = game_idx % 2 == 0
				white_mcts = challenger_mcts if challenger_is_white else champion_mcts
				black_mcts = champion_mcts if challenger_is_white else challenger_mcts
				result_for_white, num_moves = self.play_single_game(
					white_mcts, black_mcts, opening_random_moves=(game_idx // 2) % 5 * 2
				)
				batch_results = [(game_idx, challenger_is_white, result_for_white, num_moves)]
			else:
				batch_results = self._play_game_batch(
					list(game_indices), challenger_mcts, champion_mcts
				)
			for game_idx, challenger_is_white, result_for_white, num_moves in batch_results:
				total_moves += num_moves
				if result_for_white == 0.5:
					draws += 1
				elif (result_for_white == 1.0) == challenger_is_white:
					wins += 1
				else:
					losses += 1
				logger.info(
					"Evaluation game %d/%d: %s (%d moves)",
					game_idx + 1,
					games_to_play,
					"challenger win"
					if (result_for_white == 1.0) == challenger_is_white
					else ("champion win" if (result_for_white == 0.0) == challenger_is_white else "draw"),
					num_moves,
				)
		return MatchResult(
			wins=wins,
			draws=draws,
			losses=losses,
			total_games=games_to_play,
			avg_game_length=total_moves / max(1, games_to_play),
		)

	def should_promote(self, result: MatchResult) -> bool:
		"""Whether the challenger should become the new best model."""
		return result.win_rate >= self.config.promotion_threshold

	def _resolved_inference_batch_size(self) -> int:
		"""Resolve the evaluation batch size for the active compute device."""
		configured_size = getattr(self.config, "inference_batch_size", 0)
		if configured_size > 0:
			return configured_size
		return 32 if self.device.type == "cuda" else 1

	def _play_game_batch(
		self,
		game_indices: list[int],
		challenger_mcts: MCTS,
		champion_mcts: MCTS,
	) -> list[tuple[int, bool, float, int]]:
		"""Play evaluation games in lockstep, batching each model's searches."""
		batch_started = time.perf_counter()
		games: list[dict[str, Any]] = []
		for game_idx in game_indices:
			board = self.variant.create_board()
			num_moves = 0
			for _ in range((game_idx // 2) % 5 * 2):
				if board.is_game_over(claim_draw=True) or num_moves >= 512:
					break
				legal_moves = list(board.legal_moves)
				if not legal_moves:
					break
				board.push(random.choice(legal_moves))
				num_moves += 1
			games.append({
				"game_idx": game_idx,
				"board": board,
				"challenger_is_white": game_idx % 2 == 0,
				"num_moves": num_moves,
			})
		active_games = [game for game in games if not game["board"].is_game_over(claim_draw=True) and game["num_moves"] < 512]
		while active_games:
			search_groups: dict[MCTS, list[dict[str, Any]]] = {
				challenger_mcts: [],
				champion_mcts: [],
			}
			for game in active_games:
				is_challenger_turn = game["challenger_is_white"] == (game["board"].turn == chess.WHITE)
				search_groups[challenger_mcts if is_challenger_turn else champion_mcts].append(game)
			for mcts, grouped_games in search_groups.items():
				if not grouped_games:
					continue
				boards = [game["board"] for game in grouped_games]
				visit_distributions = mcts.search_many(boards, add_noise=False) if len(boards) > 1 else [
					mcts.search(boards[0], add_noise=False)
				]
				for game, visit_distribution in zip(grouped_games, visit_distributions):
					if visit_distribution:
						move = max(visit_distribution, key=lambda candidate: visit_distribution[candidate])
					else:
						legal_moves = list(game["board"].legal_moves)
						if not legal_moves:
							continue
						move = legal_moves[0]
					game["board"].push(move)
					game["num_moves"] += 1
			active_games = [
				game for game in active_games
				if not game["board"].is_game_over(claim_draw=True) and game["num_moves"] < 512
			]
		results = []
		for game in games:
			outcome = game["board"].outcome(claim_draw=True)
			result_for_white = 0.5 if outcome is None or outcome.winner is None else (
				1.0 if outcome.winner == chess.WHITE else 0.0
			)
			results.append((game["game_idx"], game["challenger_is_white"], result_for_white, game["num_moves"]))
		log_event(
			logger,
			logging.DEBUG,
			"evaluation.game_batch_completed",
			"Completed batched challenger evaluation games.",
			games=len(games),
			duration_seconds=round(time.perf_counter() - batch_started, 6),
		)
		return results

	def play_single_game(
		self,
		white_mcts: MCTS,
		black_mcts: MCTS,
		starting_board: Optional[chess.Board] = None,
		opening_random_moves: int = 0,
	) -> tuple[float, int]:
		"""Play one game using MCTS for both sides."""
		board = starting_board.copy() if starting_board is not None else self.variant.create_board()
		num_moves = 0
		max_moves = 512
		for _ in range(opening_random_moves):
			if board.is_game_over(claim_draw=True) or num_moves >= max_moves:
				break
			legal_moves = list(board.legal_moves)
			if not legal_moves:
				break
			move = random.choice(legal_moves)
			board.push(move)
			num_moves += 1
		while not board.is_game_over(claim_draw=True) and num_moves < max_moves:
			mcts = white_mcts if board.turn == chess.WHITE else black_mcts
			visit_dist = mcts.search(board, add_noise=False)
			if visit_dist:
				best_move = max(visit_dist, key=lambda candidate: visit_dist[candidate])
			else:
				legal_moves = list(board.legal_moves)
				if not legal_moves:
					break
				best_move = legal_moves[0]
			board.push(best_move)
			num_moves += 1
		outcome = board.outcome(claim_draw=True)
		if outcome is None or outcome.winner is None:
			result = 0.5
		else:
			result = 1.0 if outcome.winner == chess.WHITE else 0.0
		return result, num_moves
