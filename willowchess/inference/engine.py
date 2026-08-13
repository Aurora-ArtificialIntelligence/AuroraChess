"""Inference engine for position evaluation and gameplay in WillowChess."""

from __future__ import annotations
import time
import torch
import random
import logging
import chess
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Optional, Dict, List, Tuple
from willowchess.config import ModelConfig, DifficultyConfig, MCTSConfig
from willowchess.config.device import DeviceManager
from willowchess.score import centipawns_to_value
from willowchess.model.network import ChessNetwork
from willowchess.environment.board import BoardEncoder, MoveEncoder
from willowchess.mcts.search import MCTS
from willowchess.variants import VariantDefinition, get_variant
from willowchess.logging import log_event

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Position Evaluation Data Container
# -------------------------------------------------------------------------

@dataclass
class PositionEvaluation:
	"""Result of evaluating a chess position."""
	centipawns: float
	win_probability: float
	best_move: chess.Move
	policy: Dict[chess.Move, float]
	principal_variation: List[chess.Move]
	depth: int
	nodes_searched: int
	evaluation_time: float

	@property
	def value(self) -> float:
		"""Return the position score in centipawns for compatibility."""
		return self.centipawns

# -------------------------------------------------------------------------
# Inference Engine Subsystem
# -------------------------------------------------------------------------

class InferenceEngine:
	"""High-level inference engine for playing and analysis."""

	_shared_board_enc = BoardEncoder()
	_shared_move_enc = MoveEncoder()

	def __init__(self, model_path: str, device: str = 'cuda',
				 skill_level: int = 20, depth: Optional[int] = 15,
				 num_simulations: Optional[int] = None,
				 variant: VariantDefinition | str | None = None):
		"""Initialise the inference engine."""
		self.device_manager = DeviceManager(device_override=device if device != 'auto' else None)
		self.device = self.device_manager.device
		self.skill_level = skill_level
		self.depth = depth or 15
		self.num_simulations = num_simulations if num_simulations is not None else MCTSConfig().num_simulations
		self.variant = get_variant(variant) if isinstance(variant, str) or variant is None else variant
		try:
			checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
			if variant is None:
				extra = checkpoint.get('extra', {})
				stored_variant = extra.get('variant') if isinstance(extra, dict) else None
				if isinstance(stored_variant, str):
					self.variant = get_variant(stored_variant)
			config_dict = checkpoint.get('model_config', {})
			config = ModelConfig(**config_dict) if config_dict else ModelConfig()
			self.network = ChessNetwork(config)
			if 'model_state_dict' in checkpoint:
				self.network.load_state_dict(checkpoint['model_state_dict'])
		except Exception as e:
			if model_path != "mock" and Path(model_path).exists():
				logger.warning("Failed to load checkpoint from %s: %s. Using untrained weights.", model_path, e)
			else:
				logger.info("Initialising engine with default untrained weights (model_path=%s).", model_path)
			config = ModelConfig(input_planes=self.variant.input_planes, policy_output_size=self.variant.policy_size)
			self.network = ChessNetwork(config)
			if num_simulations is None:
				self.num_simulations = 10
		self._init_common()

	def _init_common(self):
		"""Common initialisation for all constructors."""
		if self.network.config.input_planes != self.variant.input_planes or self.network.config.policy_output_size != self.variant.policy_size:
			from willowchess.errors import InferenceError
			raise InferenceError(
				message="Model architecture does not match the selected chess variant.",
				code="ERR-INF-001",
				details=(
					f"Model expects {self.network.config.input_planes} input planes and "
					f"{self.network.config.policy_output_size} policy actions, while {self.variant.name} requires "
					f"{self.variant.input_planes} planes and {self.variant.policy_size} actions."
				),
				context={"variant": self.variant.name},
				resolution="Select the model's matching variant or load a checkpoint with compatible dimensions.",
			)
		self.network.to(self.device)
		self.network.eval()
		if self.device.type == 'cpu':
			self.device_manager.optimise_for_inference()
		self.board_enc = BoardEncoder(self.variant)
		self.move_enc = MoveEncoder(self.variant)
		self.mcts_config = MCTSConfig(
			depth=self.depth, num_simulations=self.num_simulations, c_puct=1.5, add_noise=False
		)
		self.mcts = MCTS(self.network, self.mcts_config, self.board_enc, self.move_enc, self.device)
		self.difficulty_config = DifficultyConfig()
		self.set_difficulty(self.skill_level)
		self._min_tensor = torch.tensor(-1e9, device=self.device)

	@classmethod
	def from_checkpoint(cls, checkpoint: dict, device: str = 'cuda', **kwargs):
		"""Create from an already-loaded checkpoint dict."""
		instance = cls.__new__(cls)
		instance.device_manager = DeviceManager(device_override=device if device != 'auto' else None)
		instance.device = instance.device_manager.device
		instance.skill_level = kwargs.get('skill_level', 20)
		instance.depth = kwargs.get('depth', 15)
		requested_simulations = kwargs.get('num_simulations')
		instance.num_simulations = requested_simulations if requested_simulations is not None else MCTSConfig().num_simulations
		instance.variant = get_variant(kwargs.get('variant'))
		config_dict = checkpoint.get('model_config', {})
		config = ModelConfig(**config_dict) if config_dict else ModelConfig()
		instance.network = ChessNetwork(config)
		if 'model_state_dict' in checkpoint:
			instance.network.load_state_dict(checkpoint['model_state_dict'])
		instance._init_common()
		return instance

	@classmethod
	def from_network(cls, network: ChessNetwork, device: str = 'cuda', **kwargs):
		"""Create from an existing network."""
		instance = cls.__new__(cls)
		instance.device_manager = DeviceManager(device_override=device if device != 'auto' else None)
		instance.device = instance.device_manager.device
		instance.skill_level = kwargs.get('skill_level', 20)
		instance.depth = kwargs.get('depth', 15)
		requested_simulations = kwargs.get('num_simulations')
		instance.num_simulations = requested_simulations if requested_simulations is not None else MCTSConfig().num_simulations
		instance.variant = get_variant(kwargs.get('variant'))
		instance.network = network
		instance._init_common()
		return instance

	def set_difficulty(self, skill_level: int) -> None:
		"""Set the difficulty level (0-20)."""
		self.skill_level = max(0, min(20, skill_level))
		self.difficulty_config.skill_level = self.skill_level
		self.mcts.config.depth = max(1, int(self.depth * self.difficulty_config.get_depth_fraction()))
		if self.num_simulations is not None:
			self.mcts.config.num_simulations = self._scaled_simulations(self.num_simulations)

	def _scaled_simulations(self, num_simulations: Optional[int]) -> Optional[int]:
		"""Scale an optional simulation budget for the configured difficulty."""
		if num_simulations is None:
			return None
		return max(1, int(num_simulations * self.difficulty_config.get_simulation_fraction()))

	@torch.inference_mode()
	def get_best_move(self, board: chess.Board,
					   time_limit: Optional[float] = None,
					   depth: Optional[int] = None,
					   num_simulations: Optional[int] = None,
					   verbose: bool = False,
					   callback: Optional[Any] = None) -> chess.Move:
		"""Get the best move for the current position."""
		log_event(
			logger,
			logging.DEBUG,
			"inference.move_search_started",
			"Starting inference move search.",
			fen=board.fen(),
			variant=self.variant.name,
			requested_depth=depth,
			requested_simulations=num_simulations,
			time_limit_seconds=time_limit,
			skill_level=self.skill_level,
		)
		target_depth = depth if depth is not None else self.mcts.config.depth
		original_depth = self.mcts.config.depth
		self.mcts.config.depth = target_depth
		search_callback = callback
		if verbose and search_callback is None:
			from willowchess.cli.display import BoardDisplay
			def default_verbose_callback(b, root, cur_d, target_d, val, *args):
				print(BoardDisplay.render_thoughts(b, root, cur_d, target_d, val))
			search_callback = default_verbose_callback
		temp = 0.0 if self.skill_level == 20 else self.difficulty_config.get_temperature_scale()
		try:
			selected_move, _ = self.mcts.get_action_probabilities(
				board, temp, depth=target_depth,
				num_simulations=self._scaled_simulations(
					num_simulations if num_simulations is not None else self.num_simulations
				),
				callback=search_callback, time_limit=time_limit
			)
		finally:
			self.mcts.config.depth = original_depth
		rand_prob = getattr(self.difficulty_config, 'get_random_move_probability', lambda: 0.0)()
		if rand_prob > 0 and random.random() < rand_prob:
			legal_moves = list(board.legal_moves)
			if legal_moves:
				random_move = random.choice(legal_moves)
				log_event(
					logger,
					logging.DEBUG,
					"inference.random_move_selected",
					"Selected deliberate difficulty-limited random move.",
					move=random_move.uci(),
					random_move_probability=rand_prob,
				)
				return random_move
		log_event(
			logger,
			logging.DEBUG,
			"inference.move_search_completed",
			"Completed inference move search.",
			move=selected_move.uci(),
			root_centipawns=getattr(self.mcts, 'last_root_centipawns', None),
		)
		return selected_move

	@torch.inference_mode()
	def evaluate_position(self, fen: str) -> PositionEvaluation:
		"""Evaluate a position given as a FEN string."""
		try:
			board = self.variant.create_board()
			board.set_fen(fen)
		except ValueError as e:
			from willowchess.errors import BoardEnvironmentError
			raise BoardEnvironmentError(
				message=f"Invalid FEN position string provided: '{fen}'.",
				code="ERR-ENV-003",
				details=f"chess.Board failed to parse FEN string with exception: {e}",
				context={"fen": fen},
				resolution="Ensure FEN string conforms to standard Forsyth-Edwards Notation.",
			) from e
		return self.evaluate_board(board)

	@torch.inference_mode()
	def evaluate_board(self, board: chess.Board, time_limit: Optional[float] = None,
					   num_simulations: Optional[int] = None,
					   should_stop: Optional[Any] = None) -> PositionEvaluation:
		"""Evaluate a chess.Board position."""
		start_time = time.time()
		log_event(
			logger,
			logging.DEBUG,
			"inference.position_evaluation_started",
			"Starting position evaluation.",
			fen=board.fen(),
			variant=self.variant.name,
			time_limit_seconds=time_limit,
			requested_simulations=num_simulations,
		)
		target_depth = self.mcts.config.depth
		target_simulations = self._scaled_simulations(
			num_simulations if num_simulations is not None else self.num_simulations
		)
		visit_dist = self.mcts.search(
			board, depth=target_depth, num_simulations=target_simulations,
			time_limit=time_limit, should_stop=should_stop
		)
		best_move, _ = self.mcts.get_action_probabilities(
			board, 0.0, depth=target_depth, num_simulations=target_simulations,
			visit_dist=visit_dist
		)
		centipawns = self.mcts.last_root_centipawns
		pv = [best_move]
		eval_time = time.time() - start_time
		root_node = getattr(self.mcts, 'last_root_node', None)
		reached_depth = root_node.get_max_depth() if root_node else 0
		nodes_cnt = root_node.visit_count if root_node else 0
		evaluation = PositionEvaluation(
			centipawns=centipawns,
			win_probability=(centipawns_to_value(centipawns) + 1) / 2.0,
			best_move=best_move,
			policy=visit_dist,
			principal_variation=pv,
			depth=reached_depth,
			nodes_searched=nodes_cnt,
			evaluation_time=eval_time
		)
		log_event(
			logger,
			logging.DEBUG,
			"inference.position_evaluation_completed",
			"Completed position evaluation.",
			fen=board.fen(),
			best_move=best_move.uci(),
			centipawns=centipawns,
			nodes_searched=nodes_cnt,
			reached_depth=reached_depth,
			duration_seconds=round(eval_time, 6),
		)
		return evaluation

	@torch.inference_mode()
	def get_raw_evaluation(self, board: chess.Board) -> Tuple[Dict[chess.Move, float], float]:
		"""Get raw policy and value from the neural network."""
		x = self.board_enc.encode(board).unsqueeze(0).to(self.device)
		policy_logits, value = self.network(x)
		mask = self.move_enc.get_legal_move_mask(board).to(self.device)
		masked_logits = torch.where(mask > 0, policy_logits.squeeze(0), self._min_tensor)
		probs = torch.softmax(masked_logits, dim=0).cpu()
		policy_dict = {}
		for move in board.legal_moves:
			idx = self.move_enc.encode(move, board)
			policy_dict[move] = probs[idx].item()
		return policy_dict, value.item()
