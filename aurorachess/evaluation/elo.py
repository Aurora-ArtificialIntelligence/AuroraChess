"""Elo rating tracking for model generations in AuroraChess."""

from __future__ import annotations
import json
import math
from pathlib import Path
from aurorachess.evaluation.evaluator import MatchResult

# -------------------------------------------------------------------------
# Elo Tracker Subsystem
# -------------------------------------------------------------------------

class EloTracker:
	"""Tracks Elo ratings across model generations."""

	def __init__(self, initial_elo: float = 0.0):
		"""Initialise the Elo tracker."""
		self._history: list[dict[str, float | int]] = []
		self._initial_elo = initial_elo

	def update(
		self, generation: int, match_result: MatchResult,
		opponent_elo: float
	) -> float:
		"""Update Elo after a match."""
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
		"""Estimate Elo from match results."""
		total = wins + draws + losses
		if total == 0:
			return opponent_elo
		score = wins + 0.5 * draws
		expected_score = score / total
		epsilon = 1e-6
		expected_score = max(epsilon, min(1.0 - epsilon, expected_score))
		diff = -400.0 * math.log10((1.0 - expected_score) / expected_score)
		return opponent_elo + diff

	def get_history(self) -> list[dict[str, float | int]]:
		"""Return full Elo history."""
		return self._history

	def save(self, path: str | Path) -> None:
		"""Save Elo history to a JSON file."""
		path = Path(path)
		path.parent.mkdir(parents=True, exist_ok=True)
		with open(path, 'w') as f:
			json.dump({
				"initial_elo": self._initial_elo,
				"history": self._history
			}, f, indent=4)

	def load(self, path: str | Path) -> None:
		"""Load Elo history from a JSON file."""
		with open(path, 'r') as f:
			data = json.load(f)
		self._initial_elo = data.get("initial_elo", 0.0)
		self._history = data.get("history", [])
