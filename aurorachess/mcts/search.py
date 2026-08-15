"""Monte Carlo Tree Search search algorithm for AuroraChess."""

from __future__ import annotations
import math
import time
import chess
import torch
import logging
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional
from aurorachess.config import MCTSConfig
from aurorachess.score import MATE_CENTIPAWNS, centipawns_to_value
from aurorachess.environment.board import BoardEncoder, MoveEncoder
from aurorachess.logging import TRACE, log_event
from .node import MCTSNode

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
				 board_encoder: BoardEncoder, move_encoder: MoveEncoder,
				 device: torch.device):
		"""Initialise MCTS."""
		self.network = network
		self.config = config
		self.board_encoder = board_encoder
		self.move_encoder = move_encoder
		self.device = device
		self.network.eval()
		self.network.to(self.device)
		# Use an IEEE negative infinity sentinel so autocast float16 logits can
		# represent it while softmax still assigns zero probability to padding.
		self.neg_inf = float("-inf")
		self._board_buffer = None
		self._legal_index_buffer = None
		self._legal_valid_buffer = None
		self._profile: Dict[str, float] = {}
		self.last_batch_stats: Dict[str, float | int] = {}

	@torch.inference_mode()
	def _evaluate(self, board: chess.Board) -> PositionEvaluation:
		"""Evaluate a board position using the neural network."""
		return self._evaluate_batch([board])[0]

	def _reset_profile(self) -> None:
		"""Start a fresh set of MCTS phase timings."""
		self._profile = {
			"selection_seconds": 0.0,
			"board_encoding_seconds": 0.0,
			"legal_move_preparation_seconds": 0.0,
			"host_to_device_seconds": 0.0,
			"cuda_forward_seconds": 0.0,
			"device_to_host_seconds": 0.0,
			"expansion_seconds": 0.0,
			"backpropagation_seconds": 0.0,
		}

	def _profile_phase(self, phase: str, started: float) -> None:
		"""Accumulate a CPU wall-clock duration for one MCTS phase."""
		self._profile[phase] = self._profile.get(phase, 0.0) + (time.perf_counter() - started)

	def _ensure_host_buffers(self, batch_size: int, max_legal_moves: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		"""Return reusable host buffers large enough for one leaf-evaluation batch."""
		board_shape = (batch_size, self.board_encoder.input_planes, 8, 8)
		legal_shape = (batch_size, max(1, max_legal_moves))
		pin_memory = self.device.type == "cuda"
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
		return (
			self._board_buffer[:batch_size],
			self._legal_index_buffer[:batch_size, :max(1, max_legal_moves)],
			self._legal_valid_buffer[:batch_size, :max(1, max_legal_moves)],
		)

	@torch.inference_mode()
	def _evaluate_batch(self, boards: List[chess.Board]) -> List[PositionEvaluation]:
		"""Evaluate positions in one network forward pass, preserving input order."""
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
		host_boards, host_indices, host_valid = self._ensure_host_buffers(len(boards), max_legal_moves)
		host_indices.zero_()
		host_valid.zero_()
		for index, (board, indices) in enumerate(zip(boards, legal_indices)):
			self.board_encoder.encode(board, out=host_boards[index])
			if indices:
				host_indices[index, :len(indices)] = torch.as_tensor(indices, dtype=torch.long)
				host_valid[index, :len(indices)] = True
		self._profile_phase("board_encoding_seconds", encoding_started)
		transfer_started = time.perf_counter()
		board_batch = host_boards.to(self.device, non_blocking=self.device.type == "cuda")
		index_batch = host_indices.to(self.device, non_blocking=self.device.type == "cuda")
		valid_batch = host_valid.to(self.device, non_blocking=self.device.type == "cuda")
		self._profile_phase("host_to_device_seconds", transfer_started)
		forward_started = time.perf_counter()
		if self.device.type == 'cuda':
			with torch.amp.autocast(device_type='cuda'):
				logits, value_tensor = self.network(board_batch)
		else:
			logits, value_tensor = self.network(board_batch)
		legal_logits = logits.gather(1, index_batch)
		legal_logits = legal_logits.masked_fill(~valid_batch, self.neg_inf)
		legal_policies = F.softmax(legal_logits, dim=1)
		self._profile_phase("cuda_forward_seconds", forward_started)
		device_to_host_started = time.perf_counter()
		prior_batches = legal_policies.to("cpu", dtype=torch.float32)
		centipawns_values = value_tensor.reshape(-1).to("cpu", dtype=torch.float32).tolist()
		self._profile_phase("device_to_host_seconds", device_to_host_started)
		results = []
		for board, moves, priors, centipawns in zip(boards, legal_moves, prior_batches, centipawns_values):
			centipawns_float = float(centipawns)
			value = centipawns_to_value(centipawns_float)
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
		if len(boards) <= 1:
			return [self.search(boards[0], depth, num_simulations, add_noise)] if boards else []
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
		should_add_noise = add_noise if add_noise is not None else getattr(self.config, 'add_noise', True)
		search_started = time.perf_counter()
		self._reset_profile()
		results: List[Dict[chess.Move, float]] = [{} for _ in boards]
		states: List[Dict[str, Any]] = []
		non_terminal_indices = []
		leaf_evaluations = 0
		forward_passes = 0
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
		initial_evaluations = self._evaluate_batch([boards[index] for index in non_terminal_indices])
		leaf_evaluations += len(initial_evaluations)
		forward_passes += 1
		for state, evaluation in zip(states, initial_evaluations):
			expansion_started = time.perf_counter()
			self._expand(state["root"], evaluation.legal_moves, evaluation.priors)
			self._profile_phase("expansion_seconds", expansion_started)
			state["root_value"] = evaluation.value
			state["root_centipawns"] = evaluation.centipawns
			if should_add_noise:
				self._add_dirichlet_noise(state["root"])
		while any(state["simulations"] < max_sim_cap for state in states):
			pending = []
			selection_started = time.perf_counter()
			for state in states:
				if state["simulations"] >= max_sim_cap:
					continue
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
					self._backpropagate(search_path, node.terminal_value)
					for _ in range(moves_pushed):
						scratch_board.pop()
				elif scratch_board.is_game_over(claim_draw=True):
					value = self._get_terminal_value(scratch_board)
					node.is_terminal = True
					node.terminal_value = value
					self._backpropagate(search_path, value)
					for _ in range(moves_pushed):
						scratch_board.pop()
				else:
					pending.append((state, node, search_path, scratch_board.copy()))
					for _ in range(moves_pushed):
						scratch_board.pop()
			self._profile_phase("selection_seconds", selection_started)
			if pending:
				evaluations = self._evaluate_batch([item[3] for item in pending])
				leaf_evaluations += len(evaluations)
				forward_passes += 1
				for (state, node, search_path, _), evaluation in zip(pending, evaluations):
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
			"nodes_per_second": total_simulations / max(1e-6, duration_seconds),
			"duration_seconds": duration_seconds,
			**{key: round(value, 6) for key, value in self._profile.items()},
		}
		if self.device.type == "cuda":
			self.last_batch_stats["cuda_memory_allocated_mb"] = round(
				torch.cuda.memory_allocated(self.device) / (1024 * 1024), 3
			)
			self.last_batch_stats["cuda_peak_memory_mb"] = round(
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
			   should_stop: Optional[Any] = None) -> Dict[chess.Move, float]:
		"""Run MCTS from the given position."""
		search_started = time.perf_counter()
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
		evaluation = self._evaluate(board)
		expansion_started = time.perf_counter()
		self._expand(root, evaluation.legal_moves, evaluation.priors)
		self._profile_phase("expansion_seconds", expansion_started)
		self.last_root_value = evaluation.value
		self.last_root_centipawns = evaluation.centipawns
		should_add_noise = add_noise if add_noise is not None else getattr(self.config, 'add_noise', True)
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
		if time_limit is not None and time_limit < 0:
			from aurorachess.errors import MCTSError
			raise MCTSError(
				message="MCTS time limit cannot be negative.",
				code="ERR-MCT-002",
				details=f"Received time limit {time_limit} seconds.",
				context={"time_limit": time_limit},
				resolution="Provide a non-negative time limit or None.",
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
		start_time = time.perf_counter()
		current_max_depth = root.depth
		scratch_board = board.copy()
		stop_reason = "simulation_cap"
		while True:
			if should_stop is not None and should_stop():
				stop_reason = "external_stop"
				break
			if time_limit is not None and time.perf_counter() - start_time >= time_limit:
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
				move, node = node.select_child(self.config.c_puct, self.config.fpu_value)
				scratch_board.push(move)
				moves_pushed += 1
				search_path.append(node)
			current_max_depth = max(current_max_depth, node.depth)
			self._profile_phase("selection_seconds", selection_started)
			if node.is_terminal:
				value = node.terminal_value
			else:
				if scratch_board.is_game_over(claim_draw=True):
					value = self._get_terminal_value(scratch_board)
					node.is_terminal = True
					node.terminal_value = value
				else:
					evaluation = self._evaluate(scratch_board)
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
			if callback and (sim_i % 25 == 0 or sim_i >= max_sim_cap):
				callback(board, root, current_max_depth, target_depth, self.last_root_centipawns)
		if callback:
			callback(board, root, current_max_depth, target_depth, self.last_root_centipawns)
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
						  should_stop: Optional[Any] = None) -> Tuple[Dict[chess.Move, float], float]:
		"""Run MCTS search and return visit distribution with root centipawns."""
		visit_dist = self.search(
			board, depth=depth, num_simulations=num_simulations, add_noise=add_noise,
			callback=callback, time_limit=time_limit, should_stop=should_stop
		)
		return visit_dist, getattr(self, 'last_root_centipawns', 0.0)

	def get_action_probabilities(self, board: chess.Board, temperature: float = 1.0,
								 depth: Optional[int] = None,
								 num_simulations: Optional[int] = None,
								 callback: Optional[Any] = None,
								 visit_dist: Optional[Dict[chess.Move, float]] = None,
								 time_limit: Optional[float] = None,
								 should_stop: Optional[Any] = None) -> Tuple[chess.Move, torch.Tensor]:
		"""Run MCTS and select a move with temperature."""
		if visit_dist is None:
			visit_dist = self.search(
				board, depth=depth, num_simulations=num_simulations, callback=callback,
				time_limit=time_limit, should_stop=should_stop
			)
		if not visit_dist:
			policy_vector = torch.zeros(self.move_encoder.policy_size, dtype=torch.float32)
			return list(board.legal_moves)[0] if board.legal_moves else chess.Move.null(), policy_vector
		moves = list(visit_dist.keys())
		probs = torch.tensor(list(visit_dist.values()), dtype=torch.float32)
		if temperature < 1e-3:
			best_idx = torch.argmax(probs).item()
			selected_move = moves[best_idx]
		else:
			if temperature != 1.0:
				probs = probs ** (1.0 / temperature)
				probs = probs / probs.sum()
			idx = torch.multinomial(probs, 1).item()
			selected_move = moves[idx]
		policy_vector = torch.zeros(self.move_encoder.policy_size, dtype=torch.float32)
		for move, prob in visit_dist.items():
			idx = self.move_encoder.encode(move, board)
			policy_vector[idx] = prob
		return selected_move, policy_vector
