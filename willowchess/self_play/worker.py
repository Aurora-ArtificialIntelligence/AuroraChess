"""Self-play worker pipeline for generating training game records for WillowChess."""

from __future__ import annotations
import random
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

	def generate_games(self, num_games: int,
					   random_position_ratio: float = 0.05,
					   progress_callback: Optional[Callable] = None) -> list[GameRecord]:
		"""Generate multiple self-play games."""
		log_event(
			logger,
			logging.INFO,
			"self_play.batch_started",
			"Generating self-play games.",
			variant=self.variant.name,
			games_requested=num_games,
			random_position_ratio=random_position_ratio,
		)
		games = []
		callback_type = 0
		for i in range(num_games):
			start_board = None
			use_random_position = random.random() < random_position_ratio
			if use_random_position:
				min_moves = self.self_play_config.random_position_min_moves
				max_moves = self.self_play_config.random_position_max_moves
				start_board = self.random_pos_gen.generate(min_moves, max_moves)
			with traced_operation(
				logger,
				"self_play.game",
				"Generating self-play game.",
				game_number=i + 1,
				games_requested=num_games,
				used_random_start=use_random_position,
			):
				record = self.play_game(start_board)
			games.append(record)
			if progress_callback is not None:
				if callback_type == 1:
					progress_callback(record)
				elif callback_type == 2:
					progress_callback(i + 1, num_games)
				else:
					try:
						progress_callback(record)
						callback_type = 1
					except TypeError:
						progress_callback(i + 1, num_games)
						callback_type = 2
		log_event(
			logger,
			logging.INFO,
			"self_play.batch_completed",
			"Completed self-play game batch.",
			games_completed=len(games),
			total_samples=sum(len(record.samples) for record in games),
		)
		return games
