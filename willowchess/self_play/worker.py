import random
import torch
import chess
import chess.pgn
from dataclasses import dataclass
from typing import Optional, Callable, Any

from willowchess.config.config import MCTSConfig, SelfPlayConfig
from willowchess.model.network import ChessNetwork
from willowchess.mcts.search import MCTS
from willowchess.environment.board import BoardEncoder, MoveEncoder
from willowchess.environment.game import GameState
from willowchess.environment.positions import RandomPositionGenerator

@dataclass
class TrainingSample:
    """A single sample for neural network training."""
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
    was_resigned: bool

class SelfPlayWorker:
    """Generates self-play games for training."""

    def __init__(self, network: ChessNetwork, mcts_config: MCTSConfig,
                 self_play_config: SelfPlayConfig, board_encoder: BoardEncoder,
                 move_encoder: MoveEncoder, device: torch.device):
        """Initialise the self-play worker."""
        self.mcts = MCTS(network, mcts_config, board_encoder, move_encoder, device)
        self.self_play_config = self_play_config
        self.board_encoder = board_encoder
        self.move_encoder = move_encoder
        self.device = device
        self.mcts_config = mcts_config
        self.random_pos_gen = RandomPositionGenerator()

    def play_game(self, starting_position: Optional[chess.Board] = None) -> GameRecord:
        """Play a complete self-play game."""
        game = GameState(starting_position, max_length=self.self_play_config.max_game_length)
        starting_fen = game.board.fen()
        samples: list[tuple[torch.Tensor, torch.Tensor, bool]] = []
        was_resigned = False
        consecutive_resign_moves = 0
        
        full_game = random.random() < self.self_play_config.full_game_ratio

        while not game.is_terminal():
            board_tensor = self.board_encoder.encode(game.board)
            temp = self.mcts_config.temperature if game.moves_played < self.mcts_config.temperature_threshold else self.mcts_config.temperature_final
            
            # MCTS search
            mcts_result = self.mcts.search(game.board)
            move, policy_tensor = self.mcts.get_action_probabilities(game.board, temp, visit_dist=mcts_result)
            
            # Resignation logic
            root_value = getattr(self.mcts, 'last_root_value', 0.0)
            if not full_game and root_value < self.self_play_config.resignation_threshold:
                consecutive_resign_moves += 1
                if consecutive_resign_moves >= self.self_play_config.resignation_check_moves:
                    was_resigned = True
                    break
            else:
                consecutive_resign_moves = 0
                
            samples.append((board_tensor, policy_tensor, game.board.turn))
            
            game.make_move(move)

        # Backfill values
        # If game was resigned, the side to move loses.
        # So value from their perspective is -1.
        if was_resigned:
            # game.board.turn lost
            resigned_colour = game.board.turn
            final_result = -1.0 if resigned_colour == chess.WHITE else 1.0
        else:
            final_result = game.get_result(chess.WHITE) # +1 if white wins, -1 if black wins, 0 if draw

        training_samples = []
        for board_tensor, policy_target, player_to_move in samples:
            # from perspective of player_to_move
            # if final_result > 0 (White won): if player is White -> +1.0, Black -> -1.0
            # so value_target = final_result if player_to_move == chess.WHITE else -final_result
            val_target = final_result if player_to_move == chess.WHITE else -final_result
            
            training_samples.append(TrainingSample(
                board_tensor=board_tensor,
                policy_target=policy_target,
                value_target=float(val_target)
            ))
            
        # PGN generation (try to use game's method or build from game.board)
        if hasattr(game, "to_pgn"):
            pgn_str = game.to_pgn()
        else:
            pgn_node = chess.pgn.Game.from_board(game.board)
            if was_resigned:
                pgn_node.headers["Result"] = "0-1" if game.board.turn == chess.WHITE else "1-0"
            pgn_str = str(pgn_node)

        return GameRecord(
            samples=training_samples,
            result=float(final_result),
            num_moves=game.moves_played,
            pgn=pgn_str,
            starting_fen=starting_fen,
            was_resigned=was_resigned
        )

    def generate_games(self, num_games: int,
                       random_position_ratio: float = 0.05,
                       progress_callback: Optional[Callable] = None) -> list[GameRecord]:
        """Generate multiple self-play games."""
        games = []
        callback_type = 0  # 0 = unknown, 1 = 1 arg (record), 2 = 2 args (i, n)
        
        for i in range(num_games):
            start_board = None
            if random.random() < random_position_ratio:
                min_moves = self.self_play_config.random_position_min_moves
                max_moves = self.self_play_config.random_position_max_moves
                start_board = self.random_pos_gen.generate(min_moves, max_moves)
            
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
                
        return games
