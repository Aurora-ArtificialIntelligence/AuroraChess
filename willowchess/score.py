"""Centipawn score conversion utilities for WillowChess."""

from __future__ import annotations
import math
import torch

# -------------------------------------------------------------------------
# Centipawn Score Conventions
# -------------------------------------------------------------------------

MATE_CENTIPAWNS = 10_000
VALUE_SCALE_CENTIPAWNS = 400.0

def centipawns_to_value(centipawns: float) -> float:
	"""Map a centipawn score to MCTS's bounded value domain.

	Examples:
		>>> centipawns_to_value(0)
		0.0
	"""
	return math.tanh(float(centipawns) / VALUE_SCALE_CENTIPAWNS)

def centipawns_to_value_tensor(centipawns: torch.Tensor) -> torch.Tensor:
	"""Map centipawn tensors to the bounded value domain used for loss.

	Examples:
		>>> centipawns_to_value_tensor(torch.tensor([0.0])).item()
		0.0
	"""
	return torch.tanh(centipawns / VALUE_SCALE_CENTIPAWNS)

def value_to_centipawns(value: float) -> float:
	"""Convert a bounded MCTS value to its equivalent centipawn score.

	Examples:
		>>> value_to_centipawns(0.0)
		0.0
	"""
	if value >= 1.0:
		return float(MATE_CENTIPAWNS)
	if value <= -1.0:
		return float(-MATE_CENTIPAWNS)
	return VALUE_SCALE_CENTIPAWNS * math.atanh(float(value))

def result_to_centipawns(result: float) -> float:
	"""Convert a terminal result to the conventional mate-score sentinel.

	Examples:
		>>> result_to_centipawns(1.0)
		10000.0
	"""
	if result > 0:
		return float(MATE_CENTIPAWNS)
	if result < 0:
		return float(-MATE_CENTIPAWNS)
	return 0.0

def format_centipawns(centipawns: float) -> str:
	"""Format a centipawn score for human-facing output.

	Examples:
		>>> format_centipawns(25)
		'+25 cp'
	"""
	return f"{int(round(centipawns)):+d} cp"
