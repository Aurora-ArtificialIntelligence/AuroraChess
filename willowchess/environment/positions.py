import chess
import random
from typing import List

class RandomPositionGenerator:
    """
    Generates valid, legal chess positions for anti-overfitting during self-play.
    """
    def __init__(self) -> None:
        pass

    def generate(self, min_moves: int = 8, max_moves: int = 20) -> chess.Board:
        """
        Generates one random position by playing a random number of moves.
        """
        board = chess.Board()
        num_moves = random.randint(min_moves, max_moves)
        
        for _ in range(num_moves):
            if board.is_game_over():
                break
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                break
            # To avoid trivially decided positions in simple random play,
            # this basic strategy just picks random moves.
            move = random.choice(legal_moves)
            board.push(move)
            
        return board

    def generate_batch(self, count: int, min_moves: int = 8, max_moves: int = 20) -> List[chess.Board]:
        """
        Generates multiple random positions.
        """
        return [self.generate(min_moves, max_moves) for _ in range(count)]
