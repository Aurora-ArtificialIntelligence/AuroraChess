import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Dict, List, Tuple

import chess
import torch

from willowchess.config import ModelConfig, DifficultyConfig, MCTSConfig
from willowchess.config.device import DeviceManager
from willowchess.model.network import ChessNetwork
from willowchess.environment.board import BoardEncoder, MoveEncoder
from willowchess.mcts.search import MCTS

logger = logging.getLogger(__name__)


@dataclass
class PositionEvaluation:
    """Result of evaluating a chess position."""
    value: float            # Neural network value (-1 to 1)
    win_probability: float  # Estimated win probability (0 to 1)
    best_move: chess.Move
    policy: Dict[chess.Move, float]  # Move -> probability
    principal_variation: List[chess.Move]  # Best line of play
    depth: int              # Search depth reached (max tree ply depth)
    nodes_searched: int     # Total nodes / simulations searched
    evaluation_time: float  # Seconds


class InferenceEngine:
    """High-level inference engine for playing and analysis.
    
    Loads a trained model and provides methods for position evaluation,
    move selection, and game analysis. Optimised for CPU inference.
    """
    
    _shared_board_enc = BoardEncoder()
    _shared_move_enc = MoveEncoder()
    
    def __init__(self, model_path: str, device: str = 'auto',
                 skill_level: int = 20, depth: Optional[int] = 15,
                 num_simulations: Optional[int] = None):
        """Initialise the inference engine.
        
        Args:
            model_path: Path to the model checkpoint.
            device: Device to use ('cpu', 'cuda', 'auto').
            skill_level: Skill level from 0 to 20.
            depth: Target search depth per move.
            num_simulations: Optional override for number of MCTS simulations.
        """
        self.device_manager = DeviceManager(device_override=device if device != 'auto' else None)
        self.device = self.device_manager.device if device == 'auto' else torch.device(device)
        self.skill_level = skill_level
        self.depth = depth or 15
        self.num_simulations = num_simulations
        
        # We assume CheckpointManager is available or we load directly with torch
        # A full implementation would use CheckpointManager, here we mock the load
        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            config_dict = checkpoint.get('model_config', {})
            config = ModelConfig(**config_dict) if config_dict else ModelConfig()
            self.network = ChessNetwork(config)
            if 'model_state_dict' in checkpoint:
                self.network.load_state_dict(checkpoint['model_state_dict'])
        except Exception as e:
            if model_path != "mock" and Path(model_path).exists():
                logger.warning("Failed to load checkpoint from %s: %s. Using untrained weights.", model_path, e)
            else:
                logger.info("Initializing engine with default untrained weights (model_path=%s).", model_path)
            config = ModelConfig()
            self.network = ChessNetwork(config)
            
        self._init_common()

    def _init_common(self):
        """Common initialization for all constructors."""
        self.network.to(self.device)
        self.network.eval()
        
        if self.device.type == 'cpu':
            self.device_manager.optimise_for_inference()
            
        self.board_enc = self._shared_board_enc
        self.move_enc = self._shared_move_enc
        
        self.mcts_config = MCTSConfig(depth=self.depth, num_simulations=self.num_simulations, c_puct=1.5)
        self.mcts = MCTS(self.network, self.mcts_config, self.board_enc, self.move_enc, self.device)
        self.difficulty_config = DifficultyConfig()
        self.set_difficulty(self.skill_level)
        self._min_tensor = torch.tensor(-1e9, device=self.device)

    @classmethod
    def from_checkpoint(cls, checkpoint: dict, device: str = 'auto', **kwargs):
        """Create from an already-loaded checkpoint dict."""
        instance = cls.__new__(cls)
        instance.device_manager = DeviceManager()
        instance.device = instance.device_manager.device if device == 'auto' else torch.device(device)
        instance.skill_level = kwargs.get('skill_level', 20)
        instance.depth = kwargs.get('depth', 15)
        instance.num_simulations = kwargs.get('num_simulations', None)
        
        config_dict = checkpoint.get('model_config', {})
        config = ModelConfig(**config_dict) if config_dict else ModelConfig()
        instance.network = ChessNetwork(config)
        if 'model_state_dict' in checkpoint:
            instance.network.load_state_dict(checkpoint['model_state_dict'])
        
        instance._init_common()
        return instance

    @classmethod
    def from_network(cls, network: ChessNetwork, device: str = 'auto', **kwargs):
        """Create from an existing network (e.g., during training)."""
        instance = cls.__new__(cls)
        instance.device_manager = DeviceManager()
        instance.device = instance.device_manager.device if device == 'auto' else torch.device(device)
        instance.skill_level = kwargs.get('skill_level', 20)
        instance.depth = kwargs.get('depth', 15)
        instance.num_simulations = kwargs.get('num_simulations', None)
        
        instance.network = network
        instance._init_common()
        return instance
    
    def set_difficulty(self, skill_level: int) -> None:
        """Set the difficulty level (0-20)."""
        self.skill_level = max(0, min(20, skill_level))
        self.difficulty_config.skill_level = self.skill_level
        self.mcts.config.depth = max(1, int(self.depth * self.difficulty_config.get_depth_fraction()))

    @torch.inference_mode()
    def get_best_move(self, board: chess.Board, 
                       time_limit: Optional[float] = None,
                       depth: Optional[int] = None,
                       num_simulations: Optional[int] = None,
                       verbose: bool = False,
                       callback: Optional[Any] = None) -> chess.Move:
        """Get the best move for the current position."""
        target_depth = depth if depth is not None else self.mcts.config.depth
        
        # Temp overrides
        original_depth = self.mcts.config.depth
        self.mcts.config.depth = target_depth
        
        search_callback = callback
        if verbose and search_callback is None:
            from willowchess.cli.display import BoardDisplay
            def default_verbose_callback(b, root, cur_d, target_d, val, *args):
                print(BoardDisplay.render_thoughts(b, root, cur_d, target_d, val))
            search_callback = default_verbose_callback
            
        temp = 0.0 if self.skill_level == 20 else self.difficulty_config.get_temperature_scale()
        selected_move, _ = self.mcts.get_action_probabilities(
            board, temp, depth=target_depth, num_simulations=num_simulations, callback=search_callback
        )
        
        # Restore
        self.mcts.config.depth = original_depth
        
        rand_prob = getattr(self.difficulty_config, 'get_random_move_probability', lambda: 0.0)()
        if rand_prob > 0 and random.random() < rand_prob:
            legal_moves = list(board.legal_moves)
            if legal_moves:
                return random.choice(legal_moves)

        return selected_move


    @torch.inference_mode()
    def evaluate_position(self, fen: str) -> PositionEvaluation:
        """Evaluate a position given as a FEN string."""
        try:
            board = chess.Board(fen)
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
    def evaluate_board(self, board: chess.Board) -> PositionEvaluation:
        """Evaluate a chess.Board position."""
        start_time = time.time()
        visit_dist = self.mcts.search(board, depth=self.depth, num_simulations=self.num_simulations)
        best_move, policy_vector = self.mcts.get_action_probabilities(board, 0.0, depth=self.depth, num_simulations=self.num_simulations, visit_dist=visit_dist)
        
        # Get raw value
        value = self.mcts.last_root_value
        
        pv = [best_move]
        eval_time = time.time() - start_time
        
        root_node = getattr(self.mcts, 'last_root_node', None)
        reached_depth = root_node.get_max_depth() if root_node else 0
        nodes_cnt = root_node.visit_count if root_node else 0
        
        return PositionEvaluation(
            value=value,
            win_probability=(value + 1) / 2.0,
            best_move=best_move,
            policy=visit_dist,
            principal_variation=pv,
            depth=reached_depth,
            nodes_searched=nodes_cnt,
            evaluation_time=eval_time
        )

    @torch.inference_mode()
    def get_raw_evaluation(self, board: chess.Board) -> Tuple[Dict[chess.Move, float], float]:
        """Get raw policy and value from the neural network (no MCTS)."""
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
