"""Monte Carlo Tree Search search algorithm for WillowChess."""

from __future__ import annotations
import math
import time
import chess
import torch
import logging
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Tuple, Optional, cast
from willowchess.config import MCTSConfig
from willowchess.score import MATE_CENTIPAWNS, centipawns_to_value
from willowchess.environment.board import BoardEncoder, MoveEncoder
from willowchess.logging import log_event
from .node import MCTSNode

logger = logging.getLogger(__name__)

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
		self.neg_inf = torch.tensor(-1e9, device=self.device)
		self._board_buffer = None

	@torch.inference_mode()
	def _evaluate(self, board: chess.Board) -> Tuple[torch.Tensor, float, float]:
		"""Evaluate a board position using the neural network."""
		return cast(Tuple[torch.Tensor, float, float], self._evaluate_batch([board])[0])

	@torch.inference_mode()
	def _evaluate_batch(self, boards: List[chess.Board]) -> List[Tuple[torch.Tensor, float, float]]:
		"""Evaluate positions in one network forward pass, preserving input order."""
		if not boards:
			return []
		start_time = time.perf_counter()
		if self.network is None:
			from willowchess.errors import MCTSError
			raise MCTSError(
				message="MCTS search initiated without a valid neural network model.",
				code="ERR-MCT-001",
				details="self.network is None. A ChessNetwork model must be attached to MCTS before running search.",
				context={"board_fen": boards[0].fen()},
				resolution="Assign a valid ChessNetwork instance to MCTS.network prior to running search.",
			)
		board_tensors = [self.board_encoder.encode(board) for board in boards]
		board_batch = torch.stack(board_tensors).to(self.device, non_blocking=self.device.type == "cuda")
		if self.device.type == 'cuda':
			with torch.amp.autocast(device_type='cuda'):
				logits, value_tensor = self.network(board_batch)
		else:
			logits, value_tensor = self.network(board_batch)
		mask = torch.stack([
			self.move_encoder.get_legal_move_mask(board) for board in boards
		]).to(self.device, non_blocking=self.device.type == "cuda")
		logits = torch.where(mask > 0, logits, self.neg_inf)
		policies = F.softmax(logits, dim=1).to("cpu")
		centipawns_values = value_tensor.reshape(-1).to("cpu", dtype=torch.float32).tolist()
		results = []
		for board, policy, centipawns in zip(boards, policies, centipawns_values):
			centipawns_float = float(centipawns)
			value = centipawns_to_value(centipawns_float)
			results.append((policy, value, centipawns_float))
			if logger.isEnabledFor(logging.DEBUG):
				log_event(
					logger,
					logging.DEBUG,
					"mcts.position_evaluated",
					"Neural network evaluated MCTS position.",
					fen=board.fen(),
					legal_move_count=int(self.move_encoder.get_legal_move_mask(board).sum().item()),
					centipawns=centipawns_float,
					value=value,
					duration_seconds=round(time.perf_counter() - start_time, 6),
				)
		return results

	def _expand(self, node: MCTSNode, board: chess.Board, policy: torch.Tensor) -> None:
		"""Expand a node in the MCTS tree."""
		legal_moves = list(board.legal_moves)
		if not legal_moves:
			return
		indices = [self.move_encoder.encode(move, board) for move in legal_moves]
		probs = policy[indices].tolist()
		for move, prob in zip(legal_moves, probs):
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
			from willowchess.errors import MCTSError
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
			from willowchess.errors import MCTSError
			raise MCTSError(
				message="MCTS batch search received invalid search limits.",
				code="ERR-MCT-002",
				details=f"depth={target_depth}, num_simulations={max_sims}.",
				context={"depth": target_depth, "num_simulations": max_sims},
				resolution="Provide a positive depth and a positive simulation count when specified.",
			)
		max_sim_cap = max_sims if max_sims is not None else 2000
		should_add_noise = add_noise if add_noise is not None else getattr(self.config, 'add_noise', True)
		results: List[Dict[chess.Move, float]] = [{} for _ in boards]
		states: List[Dict[str, Any]] = []
		non_terminal_indices = []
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
		for state, (policy, value, centipawns) in zip(states, initial_evaluations):
			self._expand(state["root"], boards[state["index"]], policy)
			state["root_value"] = value
			state["root_centipawns"] = centipawns
			if should_add_noise:
				self._add_dirichlet_noise(state["root"])
		while any(state["simulations"] < max_sim_cap for state in states):
			pending = []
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
					pending.append((state, node, search_path, moves_pushed))
			if pending:
				evaluations = self._evaluate_batch([item[0]["board"] for item in pending])
				for (state, node, search_path, moves_pushed), (policy, value, _) in zip(pending, evaluations):
					if not node.is_expanded() and node.depth < target_depth:
						self._expand(node, state["board"], policy)
					self._backpropagate(search_path, value)
					for _ in range(moves_pushed):
						state["board"].pop()
		for state in states:
			results[state["index"]] = self._get_visit_distribution(state["root"])
		self.last_root_nodes = [state["root"] for state in states]
		self.last_root_node = self.last_root_nodes[-1]
		self.last_root_value = states[-1]["root_value"]
		self.last_root_centipawns = states[-1]["root_centipawns"]
		return results

	def search(self, board: chess.Board, depth: Optional[int] = None,
			   num_simulations: Optional[int] = None,
			   add_noise: Optional[bool] = None,
			   callback: Optional[Any] = None,
			   time_limit: Optional[float] = None,
			   should_stop: Optional[Any] = None) -> Dict[chess.Move, float]:
		"""Run MCTS from the given position."""
		search_started = time.perf_counter()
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
		policy, value, centipawns = self._evaluate(board)
		self._expand(root, board, policy)
		self.last_root_value = value
		self.last_root_centipawns = centipawns
		should_add_noise = add_noise if add_noise is not None else getattr(self.config, 'add_noise', True)
		if should_add_noise:
			self._add_dirichlet_noise(root)
		target_depth = depth if depth is not None else getattr(self.config, 'depth', 15)
		max_sims = num_simulations if num_simulations is not None else getattr(self.config, 'num_simulations', None)
		if target_depth <= 0:
			from willowchess.errors import MCTSError
			raise MCTSError(
				message="MCTS search depth must be positive.",
				code="ERR-MCT-002",
				details=f"Received target depth {target_depth}.",
				context={"depth": target_depth},
				resolution="Provide a positive search depth.",
			)
		if max_sims is not None and max_sims <= 0:
			from willowchess.errors import MCTSError
			raise MCTSError(
				message="MCTS simulation count must be positive when specified.",
				code="ERR-MCT-002",
				details=f"Received simulation count {max_sims}.",
				context={"num_simulations": max_sims},
				resolution="Provide a positive simulation count or None.",
			)
		if time_limit is not None and time_limit < 0:
			from willowchess.errors import MCTSError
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
			root_centipawns=centipawns,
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
			if node.is_terminal:
				value = node.terminal_value
			else:
				if scratch_board.is_game_over(claim_draw=True):
					value = self._get_terminal_value(scratch_board)
					node.is_terminal = True
					node.terminal_value = value
				else:
					policy, value, _ = self._evaluate(scratch_board)
					if not node.is_expanded() and node.depth < target_depth:
						self._expand(node, scratch_board, policy)
			self._backpropagate(search_path, value)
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
