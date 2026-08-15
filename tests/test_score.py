"""Unit tests for centipawn score conversions."""

from __future__ import annotations
import torch
import pytest
from aurorachess.score import (
	MATE_CENTIPAWNS,
	centipawns_to_value,
	centipawns_to_value_tensor,
	format_centipawns,
	result_to_centipawns,
	value_to_centipawns,
)

# -------------------------------------------------------------------------
# Centipawn Score Test Suite
# -------------------------------------------------------------------------

def test_centipawn_value_conversions_are_consistent():
	assert value_to_centipawns(centipawns_to_value(125.0)) == pytest.approx(125.0)
	assert centipawns_to_value_tensor(torch.tensor([125.0])).item() == pytest.approx(centipawns_to_value(125.0))

def test_terminal_results_use_mate_score_sentinels():
	assert result_to_centipawns(1.0) == MATE_CENTIPAWNS
	assert result_to_centipawns(-1.0) == -MATE_CENTIPAWNS
	assert result_to_centipawns(0.0) == 0.0
	assert format_centipawns(125.4) == "+125 cp"
