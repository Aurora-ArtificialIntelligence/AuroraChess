"""
Elo rating tracking for model generations.
"""

import json
import math
from pathlib import Path

from willowchess.evaluation.evaluator import MatchResult

class EloTracker:
    """Tracks Elo ratings across model generations."""
    
    def __init__(self, initial_elo: float = 0.0):
        """Initialise the Elo tracker.
        
        Args:
            initial_elo: Starting Elo rating for generation 0.
        """
        self._history: list[dict[str, float | int]] = []
        self._initial_elo = initial_elo
    
    def update(
        self, generation: int, match_result: MatchResult, 
        opponent_elo: float
    ) -> float:
        """Update Elo after a match.
        
        Args:
            generation: The model generation number.
            match_result: Result of the match.
            opponent_elo: Elo of the opponent model.
            
        Returns:
            The new Elo rating.
        """
        estimated_elo = self.estimate_elo_from_match(
            match_result.wins, match_result.draws, match_result.losses,
            opponent_elo
        )
        
        self._history.append({
            "generation": generation,
            "elo": estimated_elo,
            "opponent_elo": opponent_elo,
            "win_rate": match_result.win_rate
        })
        
        return estimated_elo
    
    def estimate_elo_from_match(
        self, wins: int, draws: int, losses: int,
        opponent_elo: float, k_factor: float = 32.0
    ) -> float:
        """Estimate Elo from match results.
        
        E = 1 / (1 + 10^((R_opponent - R_self) / 400))
        
        Args:
            wins: Number of wins.
            draws: Number of draws.
            losses: Number of losses.
            opponent_elo: Elo of the opponent.
            k_factor: Elo K-factor for scaling the update.
            
        Returns:
            The estimated Elo rating.
        """
        total = wins + draws + losses
        if total == 0:
            return opponent_elo
            
        score = wins + 0.5 * draws
        expected_score = score / total
        
        # Avoid log(0) domain errors by capping win rate
        epsilon = 1e-6
        expected_score = max(epsilon, min(1.0 - epsilon, expected_score))
        
        diff = -400.0 * math.log10((1.0 - expected_score) / expected_score)
        
        return opponent_elo + diff
    
    def get_history(self) -> list[dict[str, float | int]]:
        """Return full Elo history.
        
        Returns:
            A list of Elo history records.
        """
        return self._history
    
    def save(self, path: str | Path) -> None:
        """Save Elo history to a JSON file.
        
        Args:
            path: Path to save the history to.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump({
                "initial_elo": self._initial_elo,
                "history": self._history
            }, f, indent=4)
            
    def load(self, path: str | Path) -> None:
        """Load Elo history from a JSON file.
        
        Args:
            path: Path to load the history from.
        """
        with open(path, 'r') as f:
            data = json.load(f)
            
        self._initial_elo = data.get("initial_elo", 0.0)
        self._history = data.get("history", [])
