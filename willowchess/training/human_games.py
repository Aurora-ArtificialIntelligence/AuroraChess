"""Processor for human-played chess games."""

import io
import logging
from pathlib import Path
from typing import Union
import uuid

import chess
import chess.pgn
import torch

from willowchess.environment.board import BoardEncoder, MoveEncoder
from willowchess.self_play.worker import TrainingSample

logger = logging.getLogger(__name__)

class HumanGameProcessor:
    """Processes human-played games into training data."""
    
    def __init__(self, board_encoder: BoardEncoder, move_encoder: MoveEncoder):
        """Initialise the human game processor.
        
        Args:
            board_encoder: Encoder for converting boards to tensors.
            move_encoder: Encoder for converting moves to policy targets.
        """
        self.board_encoder = board_encoder
        self.move_encoder = move_encoder
        
    def _parse_result(self, result: str, turn: chess.Color) -> float:
        """Parse PGN result string into a value from current player's perspective.
        
        Args:
            result: PGN result string ('1-0', '0-1', '1/2-1/2').
            turn: Current player's turn.
            
        Returns:
            Value in [-1.0, 1.0].
        """
        if result == '1-0':
            return 1.0 if turn == chess.WHITE else -1.0
        elif result == '0-1':
            return -1.0 if turn == chess.WHITE else 1.0
        else:
            return 0.0
            
    def pgn_to_training_data(self, pgn_path: Union[str, Path]) -> list[TrainingSample]:
        """Convert a PGN file to training samples.
        
        Args:
            pgn_path: Path to the PGN file.
            
        Returns:
            A list of training samples extracted from all games in the file.
        """
        samples = []
        try:
            with open(pgn_path, 'r', encoding='utf-8') as f:
                while True:
                    game = chess.pgn.read_game(f)
                    if game is None:
                        break
                    samples.extend(self._process_game(game))
        except Exception as e:
            logger.error("[ERR-TRN-004] PGNParseError: Failed to parse PGN file %s: %s", pgn_path, e)
            
        return samples
        
    def pgn_string_to_training_data(self, pgn_string: str) -> list[TrainingSample]:
        """Convert a PGN string to training samples.
        
        Args:
            pgn_string: The PGN string containing one or more games.
            
        Returns:
            A list of training samples.
        """
        samples = []
        try:
            f = io.StringIO(pgn_string)
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                samples.extend(self._process_game(game))
        except Exception as e:
            logger.error("[ERR-TRN-004] PGNParseError: Failed to parse PGN string: %s", e)
            
        return samples
        
    def _process_game(self, game: chess.pgn.Game) -> list[TrainingSample]:
        """Process a single game into training samples.
        
        Args:
            game: The chess game.
            
        Returns:
            A list of training samples.
        """
        samples = []
        board = game.board()
        result_str = game.headers.get("Result", "*")
        
        if result_str == "*":
            return samples # Ignore games with unknown results
            
        for move in game.mainline_moves():
            value_target = self._parse_result(result_str, board.turn)
            board_tensor = self.board_encoder.encode(board)
            
            # Policy target: one-hot on the move actually played
            policy_target = torch.zeros(self.move_encoder.POLICY_SIZE)
            move_idx = self.move_encoder.encode(move, board)

            if move_idx is not None:
                policy_target[move_idx] = 1.0
                
                samples.append(TrainingSample(
                    board_tensor=board_tensor,
                    policy_target=policy_target,
                    value_target=value_target
                ))
                
            board.push(move)
            
        return samples
        
    def load_game_directory(self, dir_path: Union[str, Path]) -> list[TrainingSample]:
        """Load all PGN files from a directory.
        
        Args:
            dir_path: Path to the directory containing PGN files.
            
        Returns:
            A list of training samples from all games in the directory.
        """
        dir_path = Path(dir_path)
        samples = []
        
        if not dir_path.exists() or not dir_path.is_dir():
            logger.warning("Directory %s does not exist or is not a directory.", dir_path)
            return samples
            
        for pgn_file in dir_path.glob("*.pgn"):
            samples.extend(self.pgn_to_training_data(pgn_file))
            
        return samples
        
    def save_game(self, pgn_string: str, output_dir: Union[str, Path]) -> Path:
        """Save a PGN game to the output directory with a unique filename.
        
        Args:
            pgn_string: The PGN string to save.
            output_dir: The directory to save to.
            
        Returns:
            The path to the saved file.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"human_game_{uuid.uuid4().hex[:8]}.pgn"
        file_path = output_dir / filename
        
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(pgn_string)
            
        return file_path
