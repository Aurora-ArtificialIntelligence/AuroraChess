"""Training module for AuroraChess."""

from __future__ import annotations
from aurorachess.training.trainer import Trainer
from aurorachess.training.pipeline import TrainingPipeline
from aurorachess.training.mentor import StockfishMentor
from aurorachess.training.human_games import HumanGameProcessor

__all__ = [
    "Trainer",
    "TrainingPipeline",
    "StockfishMentor",
    "HumanGameProcessor",
]
