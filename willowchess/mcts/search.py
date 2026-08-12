import math
from typing import Any, Dict, List, Optional, Tuple

import chess
import torch
import torch.nn.functional as F

from willowchess.config import MCTSConfig
from willowchess.environment.board import BoardEncoder, MoveEncoder
# The exact name for the network might be ChessNetwork or we just use nn.Module
import torch.nn as nn

from .node import MCTSNode


class MCTS:
    """Monte Carlo Tree Search guided by a neural network."""
    
    def __init__(self, network: nn.Module, config: MCTSConfig,
                 board_encoder: BoardEncoder, move_encoder: MoveEncoder,
                 device: torch.device):
        """Initialise MCTS.
        
        Args:
            network: The neural network to guide the search.
            config: MCTS configuration.
            board_encoder: Encoder to convert board to tensor.
            move_encoder: Encoder to convert moves to/from indices.
            device: Device to run network on.
        """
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
    def _evaluate(self, board: chess.Board) -> Tuple[torch.Tensor, float]:
        """Evaluate a board position using the neural network."""
        if self.network is None:
            from willowchess.errors import MCTSError
            raise MCTSError(
                message="MCTS search initiated without a valid neural network model.",
                code="ERR-MCT-001",
                details="self.network is None. A ChessNetwork model must be attached to MCTS before running search.",
                context={"board_fen": board.fen()},
                resolution="Assign a valid ChessNetwork instance to MCTS.network prior to running search.",
            )

        board_tensor = self.board_encoder.encode(board)
        if self._board_buffer is None:
            self._board_buffer = torch.empty((1, *board_tensor.shape), device=self.device)
        self._board_buffer[0].copy_(board_tensor)
        
        if self.device.type == 'cuda':
            with torch.amp.autocast(device_type='cuda'):
                logits, value_tensor = self.network(self._board_buffer)
        else:
            logits, value_tensor = self.network(self._board_buffer)
        
        # Apply legal move mask
        mask = self.move_encoder.get_legal_move_mask(board).to(self.device, non_blocking=True)
        
        logits = logits.squeeze(0)
        logits = torch.where(mask > 0, logits, self.neg_inf)
        
        # Softmax over legal moves
        policy = F.softmax(logits, dim=0)
        value = value_tensor.item()
        
        # Move back to CPU for tree processing
        return policy.cpu(), value
        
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
        
        # Generate noise using Gamma directly for speed
        noise = torch.distributions.Dirichlet(torch.full((num_children,), alpha)).sample().tolist()
        
        # Mix noise into priors
        for i, child in enumerate(node.children.values()):
            child.prior = (1 - epsilon) * child.prior + epsilon * noise[i]
            
    def _get_terminal_value(self, board: chess.Board) -> float:
        """Get the game-theoretic value of a terminal board state."""
        if board.is_checkmate():
            return -1.0
        return 0.0
        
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
            # Fallback if no simulations were run
            return {move: 1.0 / len(visits) for move in visits}
            
        return {move: count / total_visits for move, count in visits.items()}

    def search(self, board: chess.Board, depth: Optional[int] = None,
               num_simulations: Optional[int] = None,
               add_noise: Optional[bool] = None,
               callback: Optional[Any] = None) -> Dict[chess.Move, float]:
        """Run MCTS from the given position."""
        root = MCTSNode()
        self.last_root_node = root
        
        # Check if already terminal before starting
        if board.is_game_over(claim_draw=True):
            return {}
            
        # Evaluate root position
        policy, value = self._evaluate(board)
        self._expand(root, board, policy)
        
        # Track root evaluation value
        self.last_root_value = value
        
        # Add Dirichlet noise at root
        should_add_noise = add_noise if add_noise is not None else getattr(self.config, 'add_noise', True)
        if should_add_noise:
            self._add_dirichlet_noise(root)
            
        target_depth = depth if depth is not None else getattr(self.config, 'depth', 15)
        max_sims = num_simulations if num_simulations is not None else getattr(self.config, 'num_simulations', None)
        max_sim_cap = max_sims if max_sims is not None else 2000
        
        sim_i = 0
        current_max_depth = root.depth
        scratch_board = board.copy()
        
        # Continuous search loop until target simulation count is reached
        while True:
            if max_sims is not None and sim_i >= max_sims:
                break
            if sim_i >= max_sim_cap:
                break

            sim_i += 1
            node = root
            search_path = [node]
            moves_pushed = 0
            
            # SELECT: traverse tree using PUCT up to target_depth
            while node.is_expanded() and not node.is_terminal:
                if node.depth >= target_depth:
                    break
                move, node = node.select_child(self.config.c_puct, self.config.fpu_value)
                scratch_board.push(move)
                moves_pushed += 1
                search_path.append(node)
            
            current_max_depth = max(current_max_depth, node.depth)
            
            # EVALUATE and EXPAND
            if node.is_terminal:
                value = node.terminal_value
            else:
                # Check if game is over
                if scratch_board.is_game_over(claim_draw=True):
                    value = self._get_terminal_value(scratch_board)
                    node.is_terminal = True
                    node.terminal_value = value
                else:
                    policy, value = self._evaluate(scratch_board)
                    self._expand(node, scratch_board, policy)
            
            # BACKPROPAGATE
            self._backpropagate(search_path, value)
            
            # Undo pushed moves to return scratch_board to root position
            for _ in range(moves_pushed):
                scratch_board.pop()
            
            if callback and (sim_i % 25 == 0 or sim_i >= max_sim_cap):
                callback(board, root, current_max_depth, target_depth, self.last_root_value)
        
        # Final callback trigger
        if callback:
            callback(board, root, current_max_depth, target_depth, self.last_root_value)

        # Return visit count distribution
        return self._get_visit_distribution(root)

    def search_with_value(self, board: chess.Board, depth: Optional[int] = None,
                          num_simulations: Optional[int] = None,
                          add_noise: Optional[bool] = None,
                          callback: Optional[Any] = None) -> Tuple[Dict[chess.Move, float], float]:
        """Run MCTS search and return both visit distribution and root evaluation value."""
        visit_dist = self.search(board, depth=depth, num_simulations=num_simulations, add_noise=add_noise, callback=callback)
        return visit_dist, getattr(self, 'last_root_value', 0.0)

    def get_action_probabilities(self, board: chess.Board, temperature: float = 1.0,
                                 depth: Optional[int] = None,
                                 num_simulations: Optional[int] = None,
                                 callback: Optional[Any] = None,
                                 visit_dist: Optional[Dict[chess.Move, float]] = None) -> Tuple[chess.Move, torch.Tensor]:
        """Run MCTS and select a move with temperature."""
        if visit_dist is None:
            visit_dist = self.search(board, depth=depth, num_simulations=num_simulations, callback=callback)
        
        if not visit_dist:
            # Game is over or no legal moves
            policy_vector = torch.zeros(self.move_encoder.POLICY_SIZE, dtype=torch.float32)
            return list(board.legal_moves)[0] if board.legal_moves else chess.Move.null(), policy_vector
            
        # Apply temperature
        moves = list(visit_dist.keys())
        probs = torch.tensor(list(visit_dist.values()), dtype=torch.float32)
        
        if temperature < 1e-3:
            # Greedy selection
            best_idx = torch.argmax(probs).item()
            selected_move = moves[best_idx]
        else:
            # Temperature scaling
            if temperature != 1.0:
                probs = probs ** (1.0 / temperature)
                probs = probs / probs.sum()
                
            # Sample move
            idx = torch.multinomial(probs, 1).item()
            selected_move = moves[idx]
            
        # Create full policy vector only when needed
        policy_vector = torch.zeros(self.move_encoder.POLICY_SIZE, dtype=torch.float32)
        for move, prob in visit_dist.items():
            idx = self.move_encoder.encode(move, board)
            policy_vector[idx] = prob
            
        return selected_move, policy_vector

