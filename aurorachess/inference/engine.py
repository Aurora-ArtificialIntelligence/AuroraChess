"""Inference engine for position evaluation and gameplay in AuroraChess."""

from __future__ import annotations
import time
import math
import torch
import random
import logging
import threading
from aurorachess import rules as chess
from pathlib import Path
from dataclasses import dataclass, replace
from concurrent.futures import CancelledError, TimeoutError as FutureTimeoutError
from typing import Any, Callable, Optional, Dict, List, Tuple, Sequence, cast
from aurorachess.config import ModelConfig, DifficultyConfig, MCTSConfig
from aurorachess.config.device import DeviceManager
from aurorachess.score import MATE_CENTIPAWNS, VALUE_SCALE_CENTIPAWNS, centipawns_to_value
from aurorachess.schema import ACTION_CODEC_ID, POSITION_ENCODING_ID, VALUE_SEMANTICS_ID
from aurorachess.model.network import ChessNetwork
from aurorachess.environment.board import MoveEncoder
from aurorachess.environment.encoding import EncodedPosition, EncodedPositionBatch, PositionEncoder
from aurorachess.checkpoints.manager import CheckpointManager
from aurorachess.errors import AuroraChessError, InferenceError
from aurorachess.inference.batcher import DynamicBatcher
from aurorachess.inference.protocol import InferenceBatchKey, InferenceRequest
from aurorachess.inference.controller import ConditionalPremove, ConditionalPremoveSession, ControllerDecision, SearchAction, SearchControlContext
from aurorachess.mcts.search import MCTS
from aurorachess.variants import VariantDefinition, get_variant
from aurorachess.logging import log_event
from aurorachess.reasoning import ReasoningMode, ReasoningTrace, SearchReasoningObserver
from aurorachess.reasoning.pv import extract_principal_variation

logger = logging.getLogger(__name__)

PRIMARY_INFERENCE_PRIORITY = 100
PREMOVE_INFERENCE_PRIORITY = -100


# -------------------------------------------------------------------------
# Value Semantics Compatibility
# -------------------------------------------------------------------------

def _model_value_semantics(network: torch.nn.Module) -> str:
	"""Return the declared raw value domain, retaining legacy centipawns."""
	config = getattr(network, "config", None)
	semantics = config.get("value_semantics") if isinstance(config, dict) else getattr(config, "value_semantics", None)
	if semantics is None:
		semantics = getattr(network, "VALUE_SEMANTICS", "centipawns")
	return str(getattr(semantics, "value", semantics)).strip().lower()


def _to_centipawn_tensor(value: torch.Tensor, semantics: str) -> torch.Tensor:
	"""Convert a declared bounded model value into the public centipawn domain."""
	if semantics not in {VALUE_SEMANTICS_ID, "bounded", "bounded_value", "outcome", "scalar", "wdl_scalar", "[-1,1]"}:
		return value
	bounded = value.clamp(-1.0, 1.0)
	interior = VALUE_SCALE_CENTIPAWNS * torch.atanh(bounded.clamp(-0.999999, 0.999999))
	return torch.where(
		bounded >= 1.0,
		torch.full_like(interior, float(MATE_CENTIPAWNS)),
		torch.where(bounded <= -1.0, torch.full_like(interior, float(-MATE_CENTIPAWNS)), interior),
	)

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

	_shared_board_enc = PositionEncoder()
	_shared_move_enc = MoveEncoder()

	def __init__(self, model_path: str, device: str = 'auto',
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
		if model_path == "mock":
			config = ModelConfig(input_planes=self.variant.input_planes, policy_output_size=self.variant.policy_size)
			self.network = ChessNetwork(config)
			self._model_version = "mock"
			if num_simulations is None:
				self.num_simulations = 10
			self._init_common()
			return
		checkpoint_path = Path(model_path).expanduser()
		if not checkpoint_path.is_file():
			raise InferenceError(
				message="Inference checkpoint file does not exist.",
				code="ERR-INF-001",
				details=f"No checkpoint file was found at '{checkpoint_path}'.",
				context={"model_path": str(checkpoint_path)},
				resolution="Select a versioned AuroraChess Transformer checkpoint or use model_path='mock' only in tests.",
			)
		try:
			checkpoint = CheckpointManager.load_weights_only(checkpoint_path)
			if not isinstance(checkpoint, dict):
				raise TypeError("Checkpoint root is not a dictionary.")
			if variant is None:
				extra = checkpoint.get('extra', {})
				stored_variant = extra.get('variant') if isinstance(extra, dict) else None
				if isinstance(stored_variant, str):
					self.variant = get_variant(stored_variant)
			config_dict = checkpoint.get('model_config', {})
			if not isinstance(config_dict, dict):
				raise TypeError("Checkpoint model_config is not a dictionary.")
			config = ModelConfig(**config_dict) if config_dict else ModelConfig(
				input_planes=self.variant.input_planes,
				policy_output_size=self.variant.policy_size,
			)
			CheckpointManager.validate_for_model(checkpoint, config, self.variant.name)
			self.network = ChessNetwork(config)
			model_state = checkpoint.get('model_state_dict')
			if not isinstance(model_state, dict):
				raise KeyError("model_state_dict")
			self.network.load_state_dict(model_state)
			lineage = checkpoint.get("lineage", {})
			lineage_digest = lineage.get("model_sha256") if isinstance(lineage, dict) else None
			self._model_version = str(lineage_digest or checkpoint.get("generation", checkpoint_path.name))
		except AuroraChessError:
			raise
		except (OSError, RuntimeError, TypeError, ValueError, KeyError) as error:
			raise InferenceError(
				message="Inference checkpoint could not be loaded safely.",
				code="ERR-INF-001",
				details=f"Loading '{checkpoint_path}' failed: {error}",
				context={"model_path": str(checkpoint_path)},
				resolution="Use a complete schema-v3 checkpoint whose model, controller and variant metadata match this runtime.",
			) from error
		self._init_common()

	def _init_common(self) -> None:
		"""Common initialisation for all constructors."""
		if self.network.config.input_planes != self.variant.input_planes or self.network.config.policy_output_size != self.variant.policy_size:
			from aurorachess.errors import InferenceError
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
		self.board_enc = PositionEncoder(self.variant)
		self.move_enc = MoveEncoder(self.variant)
		self.mcts_config = MCTSConfig(
			depth=self.depth, num_simulations=self.num_simulations, c_puct=1.5, add_noise=False
		)
		self.inference_key = InferenceBatchKey(
			model=self.variant.name,
			version=getattr(self, "_model_version", "in-memory"),
			position_schema=POSITION_ENCODING_ID,
			action_schema=ACTION_CODEC_ID,
		)
		maximum_batch_size = self.mcts_config.maximum_inference_batch_size
		self.inference_batcher: DynamicBatcher[EncodedPosition, tuple[torch.Tensor, torch.Tensor]] = DynamicBatcher(
			self._evaluate_inference_payloads,
			maximum_batch_size=maximum_batch_size,
			maximum_delay=0.001,
			queue_capacity=maximum_batch_size * 4,
			name=f"aurorachess-{self.variant.name}-inference",
		)
		self.mcts = MCTS(
			self.network,
			self.mcts_config,
			self.board_enc,
			self.move_enc,
			self.device,
			runtime_context=self.device_manager.runtime_context,
			inference_client=self.inference_batcher,
			inference_key=self.inference_key,
			inference_priority=PRIMARY_INFERENCE_PRIORITY,
		)
		self.difficulty_config = DifficultyConfig()
		self.set_difficulty(self.skill_level)
		self._min_tensor = torch.tensor(-1e9, device=self.device)
		self.last_reasoning_trace = ReasoningTrace(ReasoningMode.OFF)
		self.last_controller_decisions: list[ControllerDecision] = []
		self.last_control_contexts: list[SearchControlContext] = []
		self._premove_lock = threading.RLock()
		self._premove_generation = 0
		self._premove_session: Optional[ConditionalPremoveSession] = None

	def _make_control_callback(
		self,
		board: chess.Board,
		target_simulations: Optional[int],
		time_limit: Optional[float],
		clock_state: Optional[Any] = None,
		*,
		mcts: Optional[MCTS] = None,
		record_primary: bool = True,
	) -> Any:
		"""Build a live Transformer controller callback with hard ceilings outside the model."""
		search = self.mcts if mcts is None else mcts
		previous_action = SearchAction.CONTINUE
		decisions: list[ControllerDecision] = []
		contexts: list[SearchControlContext] = []
		if record_primary:
			self.last_controller_decisions = decisions
			self.last_control_contexts = contexts
		def decide(root: Any, simulations: int, elapsed_seconds: float) -> ControllerDecision:
			nonlocal previous_action
			visit_distribution = search._get_visit_distribution(root)
			remaining_clock = getattr(clock_state, "remaining_ms", None)
			if remaining_clock is not None:
				remaining_clock = max(0.0, float(remaining_clock) - elapsed_seconds * 1000.0)
			deadline_remaining = None if time_limit is None else max(0.0, time_limit * 1000.0 - elapsed_seconds * 1000.0)
			progress = 0.0 if not target_simulations else min(1.0, simulations / max(1, target_simulations))
			profile = getattr(search, "_profile", {})
			context = SearchControlContext.from_search(
				visit_distribution,
				remaining_clock_ms=remaining_clock,
				increment_ms=float(getattr(clock_state, "increment_ms", 0.0)),
				moves_to_go=getattr(clock_state, "moves_to_go", None),
				elapsed_search_ms=elapsed_seconds * 1000.0,
				recent_inference_latency_ms=float(profile.get("inference_seconds", 0.0)) * 1000.0 / max(1, simulations),
				recent_mcts_latency_ms=elapsed_seconds * 1000.0 / max(1, simulations),
				accelerator_batch_capacity=self.mcts_config.maximum_inference_batch_size,
				root_visits=int(getattr(root, "visit_count", simulations)),
				policy_entropy=-sum(probability * math.log(max(probability, 1e-12)) for probability in visit_distribution.values()),
				value=float(getattr(search, "last_root_value", 0.0)),
				search_progress=progress,
				clock_reliable=bool(getattr(clock_state, "reliable", False)),
				deadline_remaining_ms=deadline_remaining,
				legal_move_count=len(root.children),
				previous_action=previous_action,
				batch_index=len(decisions),
			)
			position = self.board_enc.encode(board)
			_, _, output = self.network.forward_with_control(position, [context])
			decision = ControllerDecision.from_output(output)
			if (
				remaining_clock is not None
				and bool(getattr(clock_state, "reliable", False))
				and decision.clock_confidence >= 0.5
				and elapsed_seconds * 1000.0 >= max(0.0, float(getattr(clock_state, "remaining_ms", remaining_clock))) * decision.remaining_clock_fraction
			):
				decision = ControllerDecision(SearchAction.STOP, decision.leaf_batch_size, decision.exploration_scale, decision.remaining_clock_fraction, decision.clock_confidence, decision.premove_confidence)
			if deadline_remaining is not None and deadline_remaining <= 0.0:
				decision = ControllerDecision(SearchAction.STOP, decision.leaf_batch_size, decision.exploration_scale, decision.remaining_clock_fraction, decision.clock_confidence, decision.premove_confidence)
			contexts.append(context)
			decisions.append(decision)
			previous_action = decision.action
			return decision
		return decide

	@classmethod
	def from_checkpoint(
		cls,
		checkpoint: dict[str, Any],
		device: str = 'auto',
		**kwargs: Any,
	) -> InferenceEngine:
		"""Create from an already-loaded checkpoint dict."""
		instance = cls.__new__(cls)
		instance.device_manager = DeviceManager(device_override=device if device != 'auto' else None)
		instance.device = instance.device_manager.device
		instance.skill_level = kwargs.get('skill_level', 20)
		instance.depth = kwargs.get('depth', 15)
		requested_simulations = kwargs.get('num_simulations')
		instance.num_simulations = requested_simulations if requested_simulations is not None else MCTSConfig().num_simulations
		requested_variant = kwargs.get('variant')
		stored_extra = checkpoint.get('extra', {}) if isinstance(checkpoint, dict) else {}
		stored_variant = stored_extra.get('variant') if isinstance(stored_extra, dict) else None
		instance.variant = get_variant(requested_variant if requested_variant is not None else stored_variant)
		config_dict = checkpoint.get('model_config', {})
		config = ModelConfig(**config_dict) if config_dict else ModelConfig()
		CheckpointManager.validate_for_model(checkpoint, config, instance.variant.name)
		instance.network = ChessNetwork(config)
		model_state = checkpoint.get('model_state_dict')
		if not isinstance(model_state, dict):
			raise InferenceError(
				message="Checkpoint is missing model parameters.",
				code="ERR-INF-001",
				details="The checkpoint contains no model_state_dict mapping.",
				resolution="Load a complete AuroraChess checkpoint produced by CheckpointManager.",
			)
		instance.network.load_state_dict(model_state)
		lineage = checkpoint.get("lineage", {})
		lineage_digest = lineage.get("model_sha256") if isinstance(lineage, dict) else None
		instance._model_version = str(lineage_digest or checkpoint.get("generation", "checkpoint"))
		instance._init_common()
		return instance

	@classmethod
	def from_network(
		cls,
		network: ChessNetwork,
		device: str = 'auto',
		**kwargs: Any,
	) -> InferenceEngine:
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
		instance._model_version = str(kwargs.get("model_version", f"in-memory-{id(network)}"))
		instance._init_common()
		return instance

	@torch.inference_mode()
	def _evaluate_inference_payloads(
		self,
		key: InferenceBatchKey,
		payloads: Sequence[EncodedPosition],
	) -> list[tuple[torch.Tensor, torch.Tensor]]:
		"""Evaluate one schema-compatible service batch without legal-move coupling."""
		if key != self.inference_key:
			raise InferenceError(
				message="Inference request does not match the loaded model contract.",
				code="ERR-INF-007",
				details=f"Expected {self.inference_key!r}, received {key!r}.",
				resolution="Route requests only to the model version and schemas named by their compatibility key.",
			)
		batch = EncodedPositionBatch.from_positions(payloads).to(
			self.device,
			non_blocking=self.device_manager.runtime_context.capabilities.supports_non_blocking_transfer,
		)
		dtype = self.device_manager.get_amp_dtype()
		with torch.amp.autocast(
			device_type=self.device_manager.runtime_context.autocast_device_type,
			dtype=dtype,
			enabled=self.device_manager.get_amp_enabled(),
		):
			policy_logits, values = self.network(batch)
		return [
			(policy_row.detach(), value.detach())
			for policy_row, value in zip(policy_logits.unbind(0), values.reshape(-1).unbind(0))
		]

	def close(self) -> None:
		"""Drain and close the owned inference service."""
		self.cancel_conditional_premove_planning(wait=True)
		batcher = getattr(self, "inference_batcher", None)
		if batcher is not None:
			batcher.close(wait=True, cancel_pending=False)

	def cancel_conditional_premove_planning(self, wait: bool = True) -> Optional[ConditionalPremove]:
		"""Cancel the active speculative session and return its completed snapshot."""
		lock = getattr(self, "_premove_lock", None)
		if lock is None:
			return None
		with lock:
			session = self._premove_session
			self._premove_session = None
		if session is None:
			return None
		was_done = session.done()
		snapshot = session.cancel(wait=wait)
		log_event(
			logger,
			logging.INFO,
			"inference.premove_planning_retired" if was_done else "inference.premove_planning_cancelled",
			"Retired completed conditional premove planning." if was_done else "Cancelled conditional premove planning.",
			file_only=True,
			generation=session.generation,
			waited=wait,
			proposed_responses=len(snapshot.responses),
		)
		return snapshot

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
						   callback: Optional[Any] = None,
						   reasoning: ReasoningMode | str | None = None,
						   reasoning_callback: Optional[Any] = None) -> chess.Move:
		"""Get the best move for the current position."""
		self.cancel_conditional_premove_planning(wait=True)
		reasoning_mode = ReasoningMode.parse(reasoning, verbose=verbose)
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
		observer = None
		if reasoning_mode != ReasoningMode.OFF:
			observer = SearchReasoningObserver(board, reasoning_mode, output=reasoning_callback)
		def search_callback(b, root, cur_d, target_d, val, *args):
			if observer is not None:
				observer.observe(b, root, cur_d, target_d, val, *args)
			if callback is not None:
				callback(b, root, cur_d, target_d, val, *args)
		temp = 0.0 if self.skill_level == 20 else self.difficulty_config.get_temperature_scale()
		try:
			resolved_simulations = self._scaled_simulations(
				num_simulations if num_simulations is not None else self.num_simulations
			)
			selected_move, _ = self.mcts.get_action_probabilities(
				board, temp, depth=target_depth,
				num_simulations=resolved_simulations,
				callback=search_callback if observer is not None or callback is not None else None,
				time_limit=time_limit,
				control_callback=self._make_control_callback(board, resolved_simulations, time_limit),
			)
		finally:
			self.mcts.config.depth = original_depth
		selection_basis = "search"
		sampled = temp >= 1e-3 and not getattr(self.mcts.config, "deterministic", False)
		if getattr(self.mcts, "last_control_action", None) == SearchAction.DIRECT_POLICY:
			selection_basis = "direct_policy_sample" if sampled else "direct_policy"
		elif sampled:
			selection_basis = "search_sample"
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
				selected_move = random_move
				selection_basis = "difficulty_randomisation"
		if observer is not None:
			self.last_reasoning_trace = observer.finish(
				selected_move,
				getattr(self.mcts, "last_root_node", None),
				selection_basis=selection_basis,
			)
		else:
			self.last_reasoning_trace = ReasoningTrace(ReasoningMode.OFF, selected_move_uci=selected_move.uci())
		log_event(
			logger,
			logging.DEBUG,
			"inference.move_search_completed",
			"Completed inference move search.",
			move=selected_move.uci(),
			root_centipawns=getattr(self.mcts, 'last_root_centipawns', None),
		)
		return cast(chess.Move, selected_move)

	@torch.inference_mode()
	def get_fast_move(self, board: chess.Board) -> chess.Move:
		"""Return a legal policy move for severe time pressure, with a safe fallback."""
		legal_moves = list(board.legal_moves)
		if not legal_moves:
			return chess.Move.null()
		try:
			policy, _ = self.get_raw_evaluation(board)
			return max(legal_moves, key=lambda move: policy.get(move, 0.0))
		except (RuntimeError, ValueError, TypeError):
			return legal_moves[0]

	@torch.inference_mode()
	def prepare_conditional_premove(
		self,
		board: chess.Board,
		likely_replies: Optional[Sequence[chess.Move]] = None,
		minimum_confidence: float = 0.70,
	) -> Optional[ConditionalPremove]:
		"""Synchronously prepare every eligible reply through the background planner."""
		session = self._start_conditional_premove_planning(
			board,
			minimum_confidence=minimum_confidence,
			likely_replies=likely_replies,
		)
		if session is None:
			return None
		session.wait()
		if session.failure is not None:
			raise session.failure
		snapshot = session.snapshot()
		with self._premove_lock:
			if self._premove_session is session:
				self._premove_session = None
		return snapshot if snapshot.responses else None

	def start_conditional_premove_planning(
		self,
		board: chess.Board,
		minimum_confidence: float = 0.70,
		*,
		on_response: Optional[Callable[[chess.Move, chess.Move, bool], None]] = None,
	) -> Optional[ConditionalPremoveSession]:
		"""Start next-reply planning after the primary move has been played.

		Args:
			board:
			  - What it does: Supplies the position before the opponent's turn.
			  - Accepted values: An AuroraChess board.
			  - Default: Required.
			minimum_confidence:
			  - What it does: Sets the controller threshold for starting planning.
			  - Accepted values: A confidence between 0 and 1.
			  - Default: 0.70.
			on_response:
			  - What it does: Receives each published reply and response, with whether MCTS refined it.
			  - Accepted values: A worker-thread callback or None.
			  - Default: None.

		Examples:
			engine.start_conditional_premove_planning(board)
		"""
		return self._start_conditional_premove_planning(
			board,
			minimum_confidence=minimum_confidence,
			likely_replies=None,
			on_response=on_response,
		)

	def _start_conditional_premove_planning(
		self,
		board: chess.Board,
		*,
		minimum_confidence: float,
		likely_replies: Optional[Sequence[chess.Move]],
		on_response: Optional[Callable[[chess.Move, chess.Move, bool], None]] = None,
	) -> Optional[ConditionalPremoveSession]:
		"""Create and publish one background planning generation."""
		self.cancel_conditional_premove_planning(wait=True)
		confidence = self.last_controller_decisions[-1].premove_confidence if self.last_controller_decisions else 0.0
		if confidence < minimum_confidence or board.is_game_over(claim_draw=True):
			return None
		position = board.copy()
		with self._premove_lock:
			self._premove_generation += 1
			generation = self._premove_generation
			session = ConditionalPremoveSession(position, confidence, generation)
			self._premove_session = session
		eligible_replies = None if likely_replies is None else tuple(likely_replies)
		log_event(
			logger,
			logging.INFO,
			"inference.premove_planning_started",
			"Started conditional premove planning after the primary move.",
			file_only=True,
			generation=generation,
			position_fen=position.fen(),
			confidence=confidence,
			legal_replies=len(list(position.legal_moves)),
		)
		session.start(
			lambda active: self._plan_conditional_premoves(active, position, eligible_replies, on_response),
			name=f"aurorachess-premove-{generation}",
		)
		return session

	@torch.inference_mode()
	def _plan_conditional_premoves(
		self,
		session: ConditionalPremoveSession,
		board: chess.Board,
		likely_replies: Optional[Sequence[chess.Move]],
		on_response: Optional[Callable[[chess.Move, chess.Move, bool], None]],
	) -> None:
		"""Publish fast responses for all replies, then refine them with isolated MCTS."""
		cancelled = False
		try:
			legal_replies = list(board.legal_moves)
			if likely_replies is not None:
				allowed = set(legal_replies)
				legal_replies = [move for move in likely_replies if move in allowed]
			if not legal_replies:
				return
			opponent_policy, _ = self._get_raw_evaluations(
				[board],
				priority=PREMOVE_INFERENCE_PRIORITY,
				should_stop=session.should_stop,
			)[0]
			legal_replies.sort(key=lambda move: opponent_policy.get(move, 0.0), reverse=True)
			positions: list[chess.Board] = []
			for reply in legal_replies:
				position = board.copy()
				position.push(reply)
				positions.append(position)
			batch_size = max(1, self.mcts_config.maximum_inference_batch_size)
			for offset in range(0, len(positions), batch_size):
				if session.should_stop():
					cancelled = True
					return
				position_batch = positions[offset:offset + batch_size]
				evaluations = self._get_raw_evaluations(
					position_batch,
					priority=PREMOVE_INFERENCE_PRIORITY,
					should_stop=session.should_stop,
				)
				for reply, position, (policy, _) in zip(
					legal_replies[offset:offset + batch_size],
					position_batch,
					evaluations,
				):
					legal_responses = list(position.legal_moves)
					if session.should_stop():
						cancelled = True
						return
					if not legal_responses:
						continue
					response = max(legal_responses, key=lambda move: policy.get(move, 0.0))
					if session._publish_validated(reply, response):
						if on_response is not None:
							on_response(reply, response, False)
						log_event(
							logger,
							logging.DEBUG,
							"inference.premove_candidate_published",
							"Published a policy-based conditional premove candidate.",
							generation=session.generation,
							opponent_move=reply.uci(),
							response=response.uci(),
						)
			premove_mcts = MCTS(
				self.network,
				replace(self.mcts.config, add_noise=False),
				self.board_enc,
				self.move_enc,
				self.device,
				runtime_context=self.device_manager.runtime_context,
				inference_client=self.inference_batcher,
				inference_key=self.inference_key,
				inference_priority=PREMOVE_INFERENCE_PRIORITY,
			)
			target_simulations = self._scaled_simulations(self.num_simulations)
			for reply, position in zip(legal_replies, positions):
				if session.should_stop():
					cancelled = True
					return
				visit_distribution = premove_mcts.search(
					position,
					depth=premove_mcts.config.depth,
					num_simulations=target_simulations,
					should_stop=session.should_stop,
					control_callback=self._make_control_callback(
						position,
						target_simulations,
						None,
						mcts=premove_mcts,
						record_primary=False,
					),
				)
				if session.should_stop() or not visit_distribution:
					cancelled = session.should_stop()
					if cancelled:
						return
					continue
				response = max(visit_distribution, key=lambda move: visit_distribution[move])
				if session._publish_validated(reply, response):
					if on_response is not None:
						on_response(reply, response, True)
					log_event(
						logger,
						logging.DEBUG,
						"inference.premove_candidate_refined",
						"Refined a conditional premove candidate with MCTS.",
						generation=session.generation,
						opponent_move=reply.uci(),
						response=response.uci(),
					)
		except CancelledError:
			cancelled = True
		except Exception:
			log_event(
				logger,
				logging.ERROR,
				"inference.premove_planning_failed",
				"Conditional premove planning failed in the background.",
				generation=session.generation,
				exc_info=True,
			)
			raise
		finally:
			snapshot = session.snapshot()
			log_event(
				logger,
				logging.INFO,
				"inference.premove_planning_finished",
				"Finished conditional premove planning.",
				file_only=True,
				generation=session.generation,
				cancelled=cancelled or session.should_stop(),
				proposed_responses=len(snapshot.responses),
			)

	@torch.inference_mode()
	def evaluate_position(self, fen: str) -> PositionEvaluation:
		"""Evaluate a position given as a FEN string."""
		try:
			board = self.variant.create_board()
			board.set_fen(fen)
		except ValueError as e:
			from aurorachess.errors import BoardEnvironmentError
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
						   should_stop: Optional[Any] = None,
						   depth: Optional[int] = None,
						   soft_time_limit: Optional[float] = None,
						   clock_state: Optional[Any] = None) -> PositionEvaluation:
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
		target_depth = depth if depth is not None else self.mcts.config.depth
		target_simulations = self._scaled_simulations(
			num_simulations if num_simulations is not None else self.num_simulations
		)
		search_started = time.monotonic()
		def combined_stop() -> bool:
			if should_stop is not None and should_stop():
				return True
			return soft_time_limit is not None and time.monotonic() - search_started >= soft_time_limit
		visit_dist = self.mcts.search(
			board, depth=target_depth, num_simulations=target_simulations,
			time_limit=time_limit,
			should_stop=combined_stop if should_stop is not None or soft_time_limit is not None else None,
			control_callback=self._make_control_callback(board, target_simulations, time_limit, clock_state),
		)
		best_move, _ = self.mcts.get_action_probabilities(
			board, 0.0, depth=target_depth, num_simulations=target_simulations,
			visit_dist=visit_dist
		)
		centipawns = self.mcts.last_root_centipawns
		root_node = getattr(self.mcts, 'last_root_node', None)
		pv = extract_principal_variation(root_node, board, max_depth=8)
		if not pv and best_move != chess.Move.null():
			pv = [best_move]
		eval_time = time.time() - start_time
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
		"""Get one primary-priority raw policy and value evaluation."""
		return self._get_raw_evaluations([board], priority=PRIMARY_INFERENCE_PRIORITY)[0]

	@torch.inference_mode()
	def _get_raw_evaluations(
		self,
		boards: Sequence[chess.Board],
		*,
		priority: int,
		should_stop: Optional[Any] = None,
	) -> list[Tuple[Dict[chess.Move, float], float]]:
		"""Evaluate a cancellable group through the bounded shared inference service."""
		if not boards:
			return []
		positions = [self.board_enc.encode(board) for board in boards]
		handles = self.inference_batcher.submit_many(
			[
				InferenceRequest(self.inference_key, position, priority=priority)
				for position in positions
			],
			block=True,
		)
		outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
		for handle in handles:
			while True:
				if should_stop is not None and should_stop():
					for pending in handles:
						if not pending.done():
							pending.cancel()
					raise CancelledError("Conditional premove inference was cancelled.")
				try:
					outputs.append(handle.result(timeout=0.01).value)
					break
				except FutureTimeoutError:
					continue
		results = []
		semantics = _model_value_semantics(self.network)
		for board, (policy_logits, value) in zip(boards, outputs):
			mask = self.move_enc.get_legal_move_mask(board).to(policy_logits.device)
			masked_logits = torch.where(mask > 0, policy_logits.float(), self._min_tensor.to(policy_logits.device))
			probabilities = torch.softmax(masked_logits, dim=0).cpu()
			policy = {}
			for move in board.legal_moves:
				index = self.move_enc.encode(move, board)
				policy[move] = probabilities[index].item()
			centipawn_value = _to_centipawn_tensor(value, semantics)
			results.append((policy, centipawn_value.item()))
		return results
