"""Unit tests for AuroraChess benchmark module."""

from __future__ import annotations
from aurorachess.config import MCTSConfig
from aurorachess.evaluation.benchmark import run_benchmarks

# -------------------------------------------------------------------------
# Benchmark Test Suite
# -------------------------------------------------------------------------

def test_run_benchmarks():
	"""Test running benchmarks with low eval count."""
	results = run_benchmarks(
		model_path="mock",
		device="cpu",
		num_evals=2,
		num_simulations=2,
		mcts_config=MCTSConfig(leaf_batch_size=2),
	)
	assert isinstance(results, dict)
	assert "device" in results
	assert "boards_per_sec" in results
	assert set(results["batch_profiles"]) == {"1", "2"}
	assert results["batch_profiles"]["2"]["average_leaves_per_forward"] >= 1.0
	assert results["batch_profiles"]["1"]["average_leaves_per_forward"] > 1.0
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

def test_run_benchmarks_accepts_explicit_batch_widths():
	"""Custom widths permit machine-specific batch-size tuning."""
	results = run_benchmarks(
		model_path="mock", device="cpu", num_evals=2, num_simulations=1, batch_sizes=(1, 3)
	)
	assert set(results["batch_profiles"]) == {"1", "3"}
