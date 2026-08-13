"""Unit tests for WillowChess benchmark module."""

from __future__ import annotations
from willowchess.evaluation.benchmark import run_benchmarks

# -------------------------------------------------------------------------
# Benchmark Test Suite
# -------------------------------------------------------------------------

def test_run_benchmarks():
	"""Test running benchmarks with low eval count."""
	results = run_benchmarks(model_path="mock", device="cpu", num_evals=2, num_simulations=2)
	assert isinstance(results, dict)
	assert "device" in results
	assert "boards_per_sec" in results
	assert "evals_per_sec" in results
	assert "batched_evals_per_sec" in results
	assert "mcts_nps" in results
	assert "batched_mcts_nps" in results
	assert "self_play_samples_per_sec" in results
	assert "timings_seconds" in results
	assert results["variant"] == "standard"
	assert results["boards_per_sec"] > 0
	assert results["evals_per_sec"] > 0
	assert results["mcts_nps"] > 0
	assert results["self_play_samples_per_sec"] > 0
