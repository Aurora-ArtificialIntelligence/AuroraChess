"""Monte Carlo Tree Search search algorithm for AuroraChess."""

from __future__ import annotations
import math
import time
from aurorachess import rules as chess
import torch
import logging
import torch.nn as nn
import torch.nn.functional as F
from concurrent.futures import CancelledError, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Tuple, Optional
from aurorachess.config import MCTSConfig
from aurorachess.score import MATE_CENTIPAWNS, centipawns_to_value, value_to_centipawns
from aurorachess.schema import ACTION_CODEC_ID, POSITION_ENCODING_ID, VALUE_SEMANTICS_ID
from aurorachess.environment.board import BoardEncoder, MoveEncoder
from aurorachess.environment.encoding import EncodedPosition, EncodedPositionBatch, PositionEncoder
from aurorachess.logging import TRACE, log_event
from aurorachess.runtime import RuntimeContext, resolve_runtime_context
from .node import MCTSNode

if TYPE_CHECKING:
	from aurorachess.inference.protocol import InferenceBatchKey, InferenceClient

logger = logging.getLogger(__name__)

@dataclass
class PositionEvaluation:
	"""Neural-network output restricted to a position's legal moves."""
	legal_moves: list[chess.Move]
	priors: list[float]
	value: float
	centipawns: float

# -------------------------------------------------------------------------
# MCTS Search Engine
# -------------------------------------------------------------------------

class MCTS:
	"""Monte Carlo Tree Search guided by a neural network."""

	def __init__(self, network: nn.Module, config: MCTSConfig,
				 board_encoder: BoardEncoder | PositionEncoder, move_encoder: MoveEncoder,
				 device: torch.device, runtime_context: Optional[RuntimeContext] = None,
				 inference_client: Optional[InferenceClient[Any, Any]] = None,
				 inference_key: Optional[InferenceBatchKey] = None,
				 inference_priority: int = 0):
		"""Initialise MCTS."""
		if (inference_client is None) != (inference_key is None):
			raise ValueError("inference_client and inference_key must be supplied together.")
		if inference_client is not None and not isinstance(board_encoder, PositionEncoder):
			raise ValueError("Shared inference clients require the current PositionEncoder schema.")
		if inference_key is not None and (
			inference_key.position_schema != POSITION_ENCODING_ID
			or inference_key.action_schema != ACTION_CODEC_ID
		):
			raise ValueError("The shared inference key does not match the production position and action schemas.")
		self.network = network
		self.config = config
		self.board_encoder = board_encoder
		self.move_encoder = move_encoder
		self.device = device
		if runtime_context is None:
			device_request = "cpu"
			if device.type == "cuda":
				device_request = "gpu" if device.index is None else f"gpu:{device.index}"
			runtime_context = resolve_runtime_context(device_request, allow_fallback=False)
		if runtime_context.device.type != device.type:
			raise ValueError("The supplied runtime context and MCTS device use different device families.")
		self.runtime_context = runtime_context
		self.inference_dtype = runtime_context.precision.dtype_for(runtime_context.capabilities)
		self.use_mixed_precision = (
			runtime_context.capabilities.supports_amp
			and self.inference_dtype != torch.float32
		)
		self.inference_client = inference_client
		self.inference_key = inference_key
		self.inference_priority = int(inference_priority)
		self.network.eval()
		self.network.to(self.device)
		# The float32 masking path uses an exact sentinel for padded legal actions.
		self.neg_inf = float("-inf")
		self._board_buffer: Optional[torch.Tensor] = None
		self._legal_index_buffer: Optional[torch.Tensor] = None
		self._legal_valid_buffer: Optional[torch.Tensor] = None
		self._profile: Dict[str, float] = {}
		self.last_batch_stats: Dict[str, Any] = {}

	@torch.inference_mode()
	def _evaluate(
		self,
		board: chess.Board,
		deadline: Optional[float] = None,
		should_stop: Optional[Any] = None,
	) -> PositionEvaluation:
		"""Evaluate a board position using the neural network."""
		return self._evaluate_batch([board], deadline=deadline, should_stop=should_stop)[0]

	def _reset_profile(self) -> None:
		"""Start a fresh set of MCTS phase timings."""
		self._profile = {
			"selection_seconds": 0.0,
			"board_encoding_seconds": 0.0,
			"legal_move_preparation_seconds": 0.0,
			"host_to_device_seconds": 0.0,
			"inference_seconds": 0.0,
			"device_to_host_seconds": 0.0,
			"expansion_seconds": 0.0,
			"backpropagation_seconds": 0.0,
		}

	def _profile_phase(self, phase: str, started: float) -> None:
		"""Accumulate a CPU wall-clock duration for one MCTS phase."""
		self._profile[phase] = self._profile.get(phase, 0.0) + (time.perf_counter() - started)

	def _profile_seconds(self, phase: str, seconds: float) -> None:
		"""Accumulate an already measured portable phase duration."""
		self._profile[phase] = self._profile.get(phase, 0.0) + seconds

	def _interpret_network_value(self, raw_value: float) -> tuple[float, float]:
		"""Return bounded search value and public centipawns for the model's declared semantics."""
		semantics = getattr(
			getattr(self.network, 'config', None),
			'value_semantics',
			getattr(self.network, 'VALUE_SEMANTICS', None),
		)
		if semantics == VALUE_SEMANTICS_ID:
			value = max(-1.0, min(1.0, float(raw_value)))
			return value, value_to_centipawns(value)
		centipawns = float(raw_value)
		return centipawns_to_value(centipawns), centipawns

	def _ensure_host_buffers(self, batch_size: int, max_legal_moves: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		"""Return reusable host buffers large enough for one leaf-evaluation batch."""
		if not isinstance(self.board_encoder, BoardEncoder):
			raise TypeError("Legacy host buffers require BoardEncoder input planes.")
		board_shape = (batch_size, self.board_encoder.input_planes, 8, 8)
		legal_shape = (batch_size, max(1, max_legal_moves))
		pin_memory = self.runtime_context.capabilities.supports_pinned_memory
		if self._board_buffer is None or any(
			current < required for current, required in zip(self._board_buffer.shape, board_shape)
		):
			self._board_buffer = torch.empty(board_shape, dtype=torch.float32, pin_memory=pin_memory)
		if self._legal_index_buffer is None or any(
			current < required for current, required in zip(self._legal_index_buffer.shape, legal_shape)
		):
			self._legal_index_buffer = torch.empty(legal_shape, dtype=torch.long, pin_memory=pin_memory)
		if self._legal_valid_buffer is None or any(
			current < required for current, required in zip(self._legal_valid_buffer.shape, legal_shape)
		):
			self._legal_valid_buffer = torch.empty(legal_shape, dtype=torch.bool, pin_memory=pin_memory)
		assert self._board_buffer is not None
		assert self._legal_index_buffer is not None
		assert self._legal_valid_buffer is not None
		return (
			self._board_buffer[:batch_size],
			self._legal_index_buffer[:batch_size, :max(1, max_legal_moves)],
			self._legal_valid_buffer[:batch_size, :max(1, max_legal_moves)],
		)

	@torch.inference_mode()
	def _evaluate_batch(
		self,
		boards: List[chess.Board],
		deadline: Optional[float] = None,
		should_stop: Optional[Any] = None,
	) -> List[PositionEvaluation]:
		"""Evaluate positions through a shared client or one direct portable forward."""
		if not boards:
			return []
		start_time = time.perf_counter()
		if self.network is None:
			from aurorachess.errors import MCTSError
			raise MCTSError(
				message="MCTS search initiated without a valid neural network model.",
				code="ERR-MCT-001",
				details="self.network is None. A ChessNetwork model must be attached to MCTS before running search.",
				context={"board_fen": boards[0].fen()},
				resolution="Assign a valid ChessNetwork instance to MCTS.network prior to running search.",
			)
		legal_preparation_started = time.perf_counter()
		legal_moves = [list(board.legal_moves) for board in boards]
		legal_indices = [
			[self.move_encoder.encode(move, board) for move in moves]
			for board, moves in zip(boards, legal_moves)
		]
		self._profile_phase("legal_move_preparation_seconds", legal_preparation_started)
		encoding_started = time.perf_counter()
		max_legal_moves = max(len(indices) for indices in legal_indices)
		encoded_positions: Optional[list[EncodedPosition]] = None
		host_boards: torch.Tensor | EncodedPositionBatch | None
		host_indices: torch.Tensor
		host_valid: torch.Tensor
		if isinstance(self.board_encoder, PositionEncoder):
			legal_shape = (len(boards), max(1, max_legal_moves))
			pin_memory = self.runtime_context.capabilities.supports_pinned_memory
			if self._legal_index_buffer is None or any(
				current < required for current, required in zip(self._legal_index_buffer.shape, legal_shape)
			):
				self._legal_index_buffer = torch.empty(legal_shape, dtype=torch.long, pin_memory=pin_memory)
			if self._legal_valid_buffer is None or any(
				current < required for current, required in zip(self._legal_valid_buffer.shape, legal_shape)
			):
				self._legal_valid_buffer = torch.empty(legal_shape, dtype=torch.bool, pin_memory=pin_memory)
			assert self._legal_index_buffer is not None
			assert self._legal_valid_buffer is not None
			host_indices = self._legal_index_buffer[:len(boards), :max(1, max_legal_moves)]
			host_valid = self._legal_valid_buffer[:len(boards), :max(1, max_legal_moves)]
			encoded_positions = [self.board_encoder.encode(board) for board in boards]
			host_boards = (
				EncodedPositionBatch.from_positions(encoded_positions)
				if self.inference_client is None
				else None
			)
		else:
			host_boards, host_indices, host_valid = self._ensure_host_buffers(len(boards), max_legal_moves)
		host_indices.zero_()
		host_valid.zero_()
		for index, (board, indices) in enumerate(zip(boards, legal_indices)):
			if isinstance(self.board_encoder, BoardEncoder):
				assert isinstance(host_boards, torch.Tensor)
				self.board_encoder.encode(board, out=host_boards[index])
			if indices:
				host_indices[index, :len(indices)] = torch.as_tensor(indices, dtype=torch.long)
				host_valid[index, :len(indices)] = True
		self._profile_phase("board_encoding_seconds", encoding_started)
		if self.inference_client is not None:
			if encoded_positions is None or self.inference_key is None:
				raise RuntimeError("Shared inference requires structured positions and a compatibility key.")
			from aurorachess.inference.protocol import InferenceRequest
			inference_started = time.perf_counter()
			requests = [
				InferenceRequest(
					self.inference_key,
					position,
					deadline=deadline,
					priority=self.inference_priority,
				)
				for position in encoded_positions
			]
			submission_timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
			handles = self.inference_client.submit_many(
				requests,
				block=True,
				timeout=submission_timeout,
			)
			responses = []
			for handle in handles:
				while True:
					if should_stop is not None and should_stop():
						for queued_handle in handles:
							if not queued_handle.done():
								queued_handle.cancel()
						raise CancelledError("MCTS inference was cancelled by an external stop request.")
					remaining = None if deadline is None else deadline - time.monotonic()
					if remaining is not None and remaining <= 0:
						for queued_handle in handles:
							if not queued_handle.done():
								queued_handle.cancel()
						from aurorachess.inference.protocol import InferenceDeadlineExceeded
						raise InferenceDeadlineExceeded("MCTS inference exceeded its monotonic search deadline.")
					poll_timeout = 0.01 if remaining is None else min(0.01, remaining)
					try:
						responses.append(handle.result(timeout=poll_timeout))
						break
					except FutureTimeoutError:
						continue
			outputs = [response.value for response in responses]
			policy_rows = []
			raw_values = []
			for output in outputs:
				if not isinstance(output, (tuple, list)) or len(output) != 2:
					raise TypeError("Shared inference results must contain one policy tensor and one scalar value.")
				policy_row, raw_value = output
				if not isinstance(policy_row, torch.Tensor) or not isinstance(raw_value, torch.Tensor):
					raise TypeError("Shared inference policy and value results must be tensors.")
				if policy_row.ndim == 2 and policy_row.shape[0] == 1:
					policy_row = policy_row.squeeze(0)
				if policy_row.ndim != 1 or raw_value.numel() != 1:
					raise ValueError("Shared inference returned an invalid policy or value tensor shape.")
				policy_rows.append(policy_row.detach().to("cpu", dtype=torch.float32))
				raw_values.append(float(raw_value.detach().to("cpu", dtype=torch.float32).item()))
			logits = torch.stack(policy_rows)
			legal_logits = logits.gather(1, host_indices)
			legal_logits = legal_logits.masked_fill(~host_valid, self.neg_inf)
			prior_batches = F.softmax(legal_logits, dim=1, dtype=torch.float32)
			self._profile_phase("inference_seconds", inference_started)
		else:
			if host_boards is None:
				raise RuntimeError("Direct inference did not produce an encoded position batch.")
			non_blocking = self.runtime_context.capabilities.supports_non_blocking_transfer
			if self.runtime_context.is_accelerator:
				transfer_start_event = torch.cuda.Event(enable_timing=True)
				transfer_end_event = torch.cuda.Event(enable_timing=True)
				inference_start_event = torch.cuda.Event(enable_timing=True)
				inference_end_event = torch.cuda.Event(enable_timing=True)
				return_start_event = torch.cuda.Event(enable_timing=True)
				return_end_event = torch.cuda.Event(enable_timing=True)
				transfer_start_event.record()
			else:
				transfer_started = time.perf_counter()
			board_batch = host_boards.to(self.device, non_blocking=non_blocking)
			index_batch = host_indices.to(self.device, non_blocking=non_blocking)
			valid_batch = host_valid.to(self.device, non_blocking=non_blocking)
			if self.runtime_context.is_accelerator:
				transfer_end_event.record()
				inference_start_event.record()
			else:
				self._profile_phase("host_to_device_seconds", transfer_started)
				inference_started = time.perf_counter()
			with torch.amp.autocast(
				device_type=self.runtime_context.autocast_device_type,
				dtype=self.inference_dtype,
				enabled=self.use_mixed_precision,
			):
				logits, value_tensor = self.network(board_batch)
			legal_logits = logits.float().gather(1, index_batch)
			legal_logits = legal_logits.masked_fill(~valid_batch, self.neg_inf)
			legal_policies = F.softmax(legal_logits, dim=1, dtype=torch.float32)
			if self.runtime_context.is_accelerator:
				inference_end_event.record()
				return_start_event.record()
			else:
				self._profile_phase("inference_seconds", inference_started)
				device_to_host_started = time.perf_counter()
			prior_batches = legal_policies.to("cpu", dtype=torch.float32)
			raw_value_tensor = value_tensor.reshape(-1).float().to("cpu")
			raw_values = raw_value_tensor.tolist()
			if self.runtime_context.is_accelerator:
				return_end_event.record()
				return_end_event.synchronize()
				self._profile_seconds(
					"host_to_device_seconds",
					transfer_start_event.elapsed_time(transfer_end_event) / 1000.0,
				)
				self._profile_seconds(
					"inference_seconds",
					inference_start_event.elapsed_time(inference_end_event) / 1000.0,
				)
				self._profile_seconds(
					"device_to_host_seconds",
					return_start_event.elapsed_time(return_end_event) / 1000.0,
				)
			else:
				self._profile_phase("device_to_host_seconds", device_to_host_started)
		results = []
		for board, moves, priors, raw_value in zip(boards, legal_moves, prior_batches, raw_values):
			value, centipawns_float = self._interpret_network_value(float(raw_value))
			results.append(PositionEvaluation(
				legal_moves=moves,
				priors=priors[:len(moves)].tolist(),
				value=value,
				centipawns=centipawns_float,
			))
			if logger.isEnabledFor(TRACE):
				log_event(
					logger,
					TRACE,
					"mcts.position_evaluated",
					"Neural network evaluated MCTS position.",
					fen=board.fen(),
					legal_move_count=len(moves),
					centipawns=centipawns_float,
					value=value,
					duration_seconds=round(time.perf_counter() - start_time, 6),
				)
		return results

	def _evaluate_bounded_batch(
		self,
		boards: List[chess.Board],
	) -> tuple[List[PositionEvaluation], int, int]:
		"""Evaluate positions in globally bounded chunks and report batch telemetry."""
		maximum_batch_size = max(1, int(getattr(self.config, "maximum_inference_batch_size", 256)))
		results = []
		batch_count = 0
		maximum_observed = 0
		for first_index in range(0, len(boards), maximum_batch_size):
			chunk = boards[first_index:first_index + maximum_batch_size]
			results.extend(self._evaluate_batch(chunk))
			batch_count += 1
			maximum_observed = max(maximum_observed, len(chunk))
		return results, batch_count, maximum_observed

	def _expand(self, node: MCTSNode, legal_moves: list[chess.Move], priors: list[float]) -> None:
		"""Expand a node in the MCTS tree."""
		if not legal_moves:
			return
		for move, prob in zip(legal_moves, priors):
			node.children[move] = MCTSNode(prior=prob, move=move, parent=node, depth=node.depth + 1)

	def _add_dirichlet_noise(self, node: MCTSNode) -> None:
		"""Add Dirichlet noise to the root node's children priors."""
		if not node.is_expanded():
			return
		num_children = len(node.children)
		if num_children == 0:
			return
		alpha = getattr(self.config, 'dirichlet_alpha', 0.3)
		epsilon = getattr(self.config, 'dirichlet_epsilon', 0.25)
		if alpha <= 0 or not (0.0 <= epsilon <= 1.0):
			from aurorachess.errors import MCTSError
			raise MCTSError(
				message="Invalid Dirichlet noise parameters configured for MCTS.",
				code="ERR-MCT-003",
				details=f"Alpha must be > 0 (got {alpha}) and epsilon must be in [0.0, 1.0] (got {epsilon}).",
				context={"alpha": alpha, "epsilon": epsilon},
				resolution="Set dirichlet_alpha > 0 and 0.0 <= dirichlet_epsilon <= 1.0 in MCTSConfig.",
			)
		noise = torch.distributions.Dirichlet(torch.full((num_children,), alpha)).sample().tolist()
		for i, child in enumerate(node.children.values()):
			child.prior = (1 - epsilon) * child.prior + epsilon * noise[i]

	def _get_terminal_value(self, board: chess.Board) -> float:
		"""Get the game-theoretic value of a terminal board state."""
		outcome = board.outcome(claim_draw=True)
		if outcome is None or outcome.winner is None:
			return 0.0
		return 1.0 if outcome.winner == board.turn else -1.0

	def _backpropagate(self, search_path: List[MCTSNode], value: float) -> None:
		"""Backpropagate the value up the search tree."""
		for node in reversed(search_path):
			node.visit_count += 1
			node.total_value += value
			value = -value

	def _apply_virtual_loss(self, search_path: List[MCTSNode]) -> None:
		"""Reserve a selected path until its asynchronous-style batch result arrives."""
		amount = float(getattr(self.config, 'virtual_loss', 0.0))
		for node in search_path:
			node.apply_virtual_loss(amount)

	def _revert_virtual_loss(self, search_path: List[MCTSNode]) -> None:
		"""Release a path reservation before applying its real search value."""
		amount = float(getattr(self.config, 'virtual_loss', 0.0))
		for node in search_path:
			node.revert_virtual_loss(amount)

	def _get_visit_distribution(self, root: MCTSNode) -> Dict[chess.Move, float]:
		"""Get the proportion of visits each child node received."""
		if not root.children:
			return {}
		visits = {move: child.visit_count for move, child in root.children.items()}
		total_visits = sum(visits.values())
		if total_visits == 0:
			return {move: 1.0 / len(visits) for move in visits}
		return {move: count / total_visits for move, count in visits.items()}

	def search_many(self, boards: List[chess.Board], depth: Optional[int] = None,
					num_simulations: Optional[int] = None,
					add_noise: Optional[bool] = None) -> List[Dict[chess.Move, float]]:
		"""Search several independent positions with batched leaf inference."""
		if not boards:
			return []
		target_depth = depth if depth is not None else getattr(self.config, 'depth', 15)
		max_sims = num_simulations if num_simulations is not None else getattr(self.config, 'num_simulations', None)
		if target_depth <= 0 or (max_sims is not None and max_sims <= 0):
			from aurorachess.errors import MCTSError
			raise MCTSError(
				message="MCTS batch search received invalid search limits.",
				code="ERR-MCT-002",
				details=f"depth={target_depth}, num_simulations={max_sims}.",
				context={"depth": target_depth, "num_simulations": max_sims},
				resolution="Provide a positive depth and a positive simulation count when specified.",
			)
		max_sim_cap = max_sims if max_sims is not None else 2000
		deterministic = bool(getattr(self.config, 'deterministic', False))
		requested_noise = add_noise if add_noise is not None else getattr(self.config, 'add_noise', True)
		should_add_noise = bool(requested_noise and not deterministic)
		leaf_batch_size = 1 if deterministic else max(
			1, int(getattr(self.config, 'leaf_batch_size', 1))
		)
		maximum_inference_batch_size = max(
			1, int(getattr(self.config, 'maximum_inference_batch_size', 256))
		)
		search_started = time.perf_counter()
		self._reset_profile()
		results: List[Dict[chess.Move, float]] = [{} for _ in boards]
		states: List[Dict[str, Any]] = []
		non_terminal_indices = []
		leaf_evaluations = 0
		forward_passes = 0
		maximum_observed_inference_batch = 0
		for index, board in enumerate(boards):
			root = MCTSNode()
			if board.is_game_over(claim_draw=True):
				results[index] = {}
				continue
			states.append({
				"index": index,
				"root": root,
				"board": board.copy(),
				"simulations": 0,
				"max_depth": 0,
			})
			non_terminal_indices.append(index)
		if not states:
			self.last_root_nodes = []
			return results
		initial_evaluations, initial_batches, initial_maximum = self._evaluate_bounded_batch(
			[boards[index] for index in non_terminal_indices]
		)
		leaf_evaluations += len(initial_evaluations)
		forward_passes += initial_batches
		maximum_observed_inference_batch = max(maximum_observed_inference_batch, initial_maximum)
		for state, evaluation in zip(states, initial_evaluations):
			expansion_started = time.perf_counter()
			self._expand(state["root"], evaluation.legal_moves, evaluation.priors)
			self._profile_phase("expansion_seconds", expansion_started)
			state["root_value"] = evaluation.value
			state["root_centipawns"] = evaluation.centipawns
			if should_add_noise:
				self._add_dirichlet_noise(state["root"])
		state_cursor = 0
		while any(state["simulations"] < max_sim_cap for state in states):
			pending: list[tuple[Dict[str, Any], MCTSNode, List[MCTSNode], chess.Board]] = []
			selection_started = time.perf_counter()
			scheduling_start = state_cursor
			next_state_cursor = state_cursor
			for offset in range(len(states)):
				state_index = (scheduling_start + offset) % len(states)
				state = states[state_index]
				remaining = max_sim_cap - state["simulations"]
				available_capacity = maximum_inference_batch_size - len(pending)
				for _ in range(min(leaf_batch_size, remaining, available_capacity)):
					state["simulations"] += 1
					node = state["root"]
					search_path = [node]
					moves_pushed = 0
					scratch_board = state["board"]
					while node.is_expanded() and not node.is_terminal:
						if node.depth >= target_depth:
							break
						move, node = node.select_child(self.config.c_puct, self.config.fpu_value)
						scratch_board.push(move)
						moves_pushed += 1
						search_path.append(node)
					state["max_depth"] = max(state["max_depth"], node.depth)
					if node.is_terminal:
						self._backpropagate(search_path, float(node.terminal_value or 0.0))
					elif scratch_board.is_game_over(claim_draw=True):
						value = self._get_terminal_value(scratch_board)
						node.is_terminal = True
						node.terminal_value = value
						self._backpropagate(search_path, value)
					else:
						self._apply_virtual_loss(search_path)
						pending.append((state, node, search_path, scratch_board.copy()))
					for _ in range(moves_pushed):
						scratch_board.pop()
				next_state_cursor = (state_index + 1) % len(states)
				if len(pending) >= maximum_inference_batch_size:
					break
			state_cursor = next_state_cursor
			self._profile_phase("selection_seconds", selection_started)
			if pending:
				try:
					evaluations, evaluated_batches, evaluated_maximum = self._evaluate_bounded_batch(
						[item[3] for item in pending]
					)
				except BaseException:
					for _, _, search_path, _ in pending:
						self._revert_virtual_loss(search_path)
					raise
				leaf_evaluations += len(evaluations)
				forward_passes += evaluated_batches
				maximum_observed_inference_batch = max(
					maximum_observed_inference_batch,
					evaluated_maximum,
				)
				for (state, node, search_path, _), evaluation in zip(pending, evaluations):
					self._revert_virtual_loss(search_path)
					if not node.is_expanded() and node.depth < target_depth:
						expansion_started = time.perf_counter()
						self._expand(node, evaluation.legal_moves, evaluation.priors)
						self._profile_phase("expansion_seconds", expansion_started)
					backpropagation_started = time.perf_counter()
					self._backpropagate(search_path, evaluation.value)
					self._profile_phase("backpropagation_seconds", backpropagation_started)
		for state in states:
			results[state["index"]] = self._get_visit_distribution(state["root"])
		self.last_root_nodes = [state["root"] for state in states]
		self.last_root_node = self.last_root_nodes[-1]
		self.last_root_value = states[-1]["root_value"]
		self.last_root_centipawns = states[-1]["root_centipawns"]
		duration_seconds = time.perf_counter() - search_started
		total_simulations = sum(state["simulations"] for state in states)
		self.last_batch_stats = {
			"active_searches": len(states),
			"simulations": total_simulations,
			"leaf_evaluations": leaf_evaluations,
			"forward_passes": forward_passes,
			"average_leaves_per_forward": leaf_evaluations / max(1, forward_passes),
			"maximum_inference_batch_size": maximum_inference_batch_size,
			"maximum_observed_inference_batch": maximum_observed_inference_batch,
			"nodes_per_second": total_simulations / max(1e-6, duration_seconds),
			"duration_seconds": duration_seconds,
			**{key: round(value, 6) for key, value in self._profile.items()},
		}
		if self.runtime_context.is_accelerator:
			self.last_batch_stats["accelerator_memory_allocated_mb"] = round(
				torch.cuda.memory_allocated(self.device) / (1024 * 1024), 3
			)
			self.last_batch_stats["accelerator_peak_memory_mb"] = round(
				torch.cuda.max_memory_allocated(self.device) / (1024 * 1024), 3
			)
		log_event(
			logger,
			logging.DEBUG,
			"mcts.batch_search_completed",
			"Completed batched MCTS search.",
			**self.last_batch_stats,
		)
		return results

	def search(self, board: chess.Board, depth: Optional[int] = None,
			   num_simulations: Optional[int] = None,
			   add_noise: Optional[bool] = None,
			   callback: Optional[Any] = None,
			   time_limit: Optional[float] = None,
			   should_stop: Optional[Any] = None,
			   control_callback: Optional[Any] = None) -> Dict[chess.Move, float]:
		"""Run MCTS from the given position."""
		leaf_batch_size = 1 if getattr(self.config, 'deterministic', False) else int(
			getattr(self.config, 'leaf_batch_size', 1)
		)
		if (
			leaf_batch_size > 1
			and callback is None
			and control_callback is None
			and time_limit is None
			and should_stop is None
			and not board.is_game_over(claim_draw=True)
		):
			return self.search_many([board], depth, num_simulations, add_noise)[0]
		search_started = time.perf_counter()
		if time_limit is not None and time_limit < 0:
			from aurorachess.errors import MCTSError
			raise MCTSError(
				message="MCTS time limit cannot be negative.",
				code="ERR-MCT-002",
				details=f"Received time limit {time_limit} seconds.",
				context={"time_limit": time_limit},
				resolution="Provide a non-negative time limit or None.",
			)
		search_deadline = None if time_limit is None else time.monotonic() + time_limit
		self._reset_profile()
		root = MCTSNode()
		self.last_root_node = root
		if board.is_game_over(claim_draw=True):
			self.last_root_value = self._get_terminal_value(board)
			self.last_root_centipawns = self.last_root_value * MATE_CENTIPAWNS
			log_event(
				logger,
				logging.DEBUG,
				"mcts.search_terminal_position",
				"MCTS search skipped because the position is terminal.",
				fen=board.fen(),
				value=self.last_root_value,
				centipawns=self.last_root_centipawns,
			)
			return {}
		evaluation = self._evaluate(board, deadline=search_deadline, should_stop=should_stop)
		expansion_started = time.perf_counter()
		self._expand(root, evaluation.legal_moves, evaluation.priors)
		self._profile_phase("expansion_seconds", expansion_started)
		self.last_root_value = evaluation.value
		self.last_root_centipawns = evaluation.centipawns
		requested_noise = add_noise if add_noise is not None else getattr(self.config, 'add_noise', True)
		should_add_noise = bool(requested_noise and not getattr(self.config, 'deterministic', False))
		if should_add_noise:
			self._add_dirichlet_noise(root)
		target_depth = depth if depth is not None else getattr(self.config, 'depth', 15)
		max_sims = num_simulations if num_simulations is not None else getattr(self.config, 'num_simulations', None)
		if target_depth <= 0:
			from aurorachess.errors import MCTSError
			raise MCTSError(
				message="MCTS search depth must be positive.",
				code="ERR-MCT-002",
				details=f"Received target depth {target_depth}.",
				context={"depth": target_depth},
				resolution="Provide a positive search depth.",
			)
		if max_sims is not None and max_sims <= 0:
			from aurorachess.errors import MCTSError
			raise MCTSError(
				message="MCTS simulation count must be positive when specified.",
				code="ERR-MCT-002",
				details=f"Received simulation count {max_sims}.",
				context={"num_simulations": max_sims},
				resolution="Provide a positive simulation count or None.",
			)
		max_sim_cap = max_sims if max_sims is not None else 2000
		log_event(
			logger,
			logging.DEBUG,
			"mcts.search_started",
			"Starting MCTS search.",
			fen=board.fen(),
			depth=target_depth,
			max_simulations=max_sims,
			time_limit_seconds=time_limit,
			add_noise=should_add_noise,
			root_centipawns=evaluation.centipawns,
			root_legal_moves=len(root.children),
		)
		sim_i = 0
		current_max_depth = root.depth
		scratch_board = board.copy()
		stop_reason = "simulation_cap"
		control_batch_size = 1
		next_control_simulation = control_batch_size
		control_exploration_scale = 1.0
		self.last_control_action = None
		while True:
			if should_stop is not None and should_stop():
				stop_reason = "external_stop"
				break
			if search_deadline is not None and time.monotonic() >= search_deadline:
				stop_reason = "time_limit"
				break
			if max_sims is not None and sim_i >= max_sims:
				stop_reason = "requested_simulations"
				break
			if sim_i >= max_sim_cap:
				stop_reason = "safety_simulation_cap"
				break
			sim_i += 1
			selection_started = time.perf_counter()
			node = root
			search_path = [node]
			moves_pushed = 0
			while node.is_expanded() and not node.is_terminal:
				if node.depth >= target_depth:
					break
				move, node = node.select_child(self.config.c_puct * control_exploration_scale, self.config.fpu_value)
				scratch_board.push(move)
				moves_pushed += 1
				search_path.append(node)
			current_max_depth = max(current_max_depth, node.depth)
			self._profile_phase("selection_seconds", selection_started)
			if node.is_terminal:
				value = float(node.terminal_value or 0.0)
			else:
				if scratch_board.is_game_over(claim_draw=True):
					value = self._get_terminal_value(scratch_board)
					node.is_terminal = True
					node.terminal_value = value
				else:
					try:
						evaluation = self._evaluate(
							scratch_board,
							deadline=search_deadline,
							should_stop=should_stop,
						)
					except CancelledError:
						for _ in range(moves_pushed):
							scratch_board.pop()
						stop_reason = "external_stop"
						break
					except Exception as error:
						if getattr(error, "code", None) != "ERR-INF-005":
							raise
						for _ in range(moves_pushed):
							scratch_board.pop()
						stop_reason = "time_limit"
						break
					value = evaluation.value
					if not node.is_expanded() and node.depth < target_depth:
						expansion_started = time.perf_counter()
						self._expand(node, evaluation.legal_moves, evaluation.priors)
						self._profile_phase("expansion_seconds", expansion_started)
			backpropagation_started = time.perf_counter()
			self._backpropagate(search_path, value)
			self._profile_phase("backpropagation_seconds", backpropagation_started)
			for _ in range(moves_pushed):
				scratch_board.pop()
			if control_callback is not None and sim_i >= next_control_simulation:
				decision = control_callback(root, sim_i, time.perf_counter() - search_started)
				self.last_control_action = getattr(decision, "action", None)
				action_value = int(getattr(decision, "action", 0))
				if action_value == 1:
					stop_reason = "controller_stop"
					break
				if action_value == 2:
					stop_reason = "controller_direct_policy"
					break
				control_batch_size = max(1, int(getattr(decision, "leaf_batch_size", 1)))
				control_exploration_scale = max(0.25, min(2.0, float(getattr(decision, "exploration_scale", 1.0))))
				next_control_simulation = sim_i + control_batch_size
			if callback and (sim_i % 25 == 0 or sim_i >= max_sim_cap):
				callback(board, root, current_max_depth, target_depth, self.last_root_centipawns)
		if callback:
			callback(board, root, current_max_depth, target_depth, self.last_root_centipawns)
		if stop_reason == "controller_direct_policy":
			total_prior = sum(max(0.0, child.prior) for child in root.children.values())
			visit_distribution = {
				move: max(0.0, child.prior) / total_prior
				for move, child in root.children.items()
			} if total_prior > 0 else self._get_visit_distribution(root)
		else:
			visit_distribution = self._get_visit_distribution(root)
		top_moves = sorted(visit_distribution.items(), key=lambda item: item[1], reverse=True)[:5]
		log_event(
			logger,
			logging.DEBUG,
			"mcts.search_completed",
			"Completed MCTS search.",
			fen=board.fen(),
			simulations=sim_i,
			max_depth=current_max_depth,
			root_visits=root.visit_count,
			profile={key: round(value, 6) for key, value in self._profile.items()},
			stop_reason=stop_reason,
			duration_seconds=round(time.perf_counter() - search_started, 6),
			top_moves=[{"move": move.uci(), "visit_probability": probability} for move, probability in top_moves],
		)
		return visit_distribution

	def search_with_value(self, board: chess.Board, depth: Optional[int] = None,
						  num_simulations: Optional[int] = None,
						  add_noise: Optional[bool] = None,
						  callback: Optional[Any] = None,
						  time_limit: Optional[float] = None,
						  should_stop: Optional[Any] = None,
						  control_callback: Optional[Any] = None) -> Tuple[Dict[chess.Move, float], float]:
		"""Run MCTS search and return visit distribution with root centipawns."""
		visit_dist = self.search(
			board, depth=depth, num_simulations=num_simulations, add_noise=add_noise,
			callback=callback, time_limit=time_limit, should_stop=should_stop,
			control_callback=control_callback,
		)
		return visit_dist, getattr(self, 'last_root_centipawns', 0.0)

	def get_action_probabilities(self, board: chess.Board, temperature: float = 1.0,
								 depth: Optional[int] = None,
								 num_simulations: Optional[int] = None,
								 callback: Optional[Any] = None,
								 visit_dist: Optional[Dict[chess.Move, float]] = None,
								 time_limit: Optional[float] = None,
								 should_stop: Optional[Any] = None,
								 control_callback: Optional[Any] = None) -> Tuple[chess.Move, torch.Tensor]:
		"""Run MCTS and select a move with temperature."""
		if visit_dist is None:
			visit_dist = self.search(
				board, depth=depth, num_simulations=num_simulations, callback=callback,
				time_limit=time_limit, should_stop=should_stop,
				control_callback=control_callback,
			)
		if not visit_dist:
			policy_vector = torch.zeros(self.move_encoder.policy_size, dtype=torch.float32)
			return list(board.legal_moves)[0] if board.legal_moves else chess.Move.null(), policy_vector
		moves = list(visit_dist.keys())
		probs = torch.tensor(list(visit_dist.values()), dtype=torch.float32)
		if getattr(self.config, 'deterministic', False) or temperature < 1e-3:
			best_idx = int(torch.argmax(probs).item())
			selected_move = moves[best_idx]
		else:
			if temperature != 1.0:
				probs = probs ** (1.0 / temperature)
				probs = probs / probs.sum()
			idx = int(torch.multinomial(probs, 1).item())
			selected_move = moves[idx]
		policy_vector = torch.zeros(self.move_encoder.policy_size, dtype=torch.float32)
		for move, prob in visit_dist.items():
			idx = self.move_encoder.encode(move, board)
			policy_vector[idx] = prob
		return selected_move, policy_vector
