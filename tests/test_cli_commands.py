"""Unit tests for WillowChess CLI command handlers."""

from __future__ import annotations
import argparse
from unittest.mock import patch
from willowchess.cli.main import (
	handle_info,
	handle_analyse,
	handle_evaluate,
	handle_benchmark,
	main,
)

# -------------------------------------------------------------------------
# CLI Command Test Suite
# -------------------------------------------------------------------------

def test_cli_handle_info(capsys):
	"""Test 'willowchess info' CLI command."""
	args = argparse.Namespace(model=None)
	handle_info(args)
	captured = capsys.readouterr()
	assert "WillowChess Engine Information" in captured.out
	assert "PyTorch Version" in captured.out

def test_cli_handle_analyse(capsys):
	"""Test 'willowchess analyse' CLI command."""
	fen_start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
	args = argparse.Namespace(fen=fen_start, model="mock", depth=2, simulations=5, device="cpu")
	handle_analyse(args)
	captured = capsys.readouterr()
	assert "Analysing position:" in captured.out
	assert "Eval:" in captured.out

def test_cli_handle_evaluate(capsys):
	"""Test 'willowchess evaluate' CLI command with mock models."""
	args = argparse.Namespace(model1="mock", model2="mock", games=1, depth=2, device="cpu")
	with patch("willowchess.evaluation.evaluator.ModelEvaluator.play_single_game", return_value=(1.0, 10)):
		handle_evaluate(args)
	captured = capsys.readouterr()
	assert "Evaluating mock vs mock over 1 games..." in captured.out
	assert "MatchResult" in captured.out

def test_cli_handle_benchmark(capsys):
	"""Test 'willowchess benchmark' CLI command."""
	args = argparse.Namespace(model="mock", device="cpu", optimise=False)
	with patch("willowchess.evaluation.benchmark.run_benchmarks", return_value={}) as mock_bench:
		handle_benchmark(args)
		mock_bench.assert_called_once_with(model_path="mock", device="cpu")
	captured = capsys.readouterr()
	assert "Running benchmarks using model mock" in captured.out

def test_cli_handle_benchmark_optimise_runs_training_tuner(capsys):
	"""The optimisation flag routes through the adaptive batch tuner."""
	args = argparse.Namespace(model="mock", device="cpu", optimise=True)
	with patch(
		"willowchess.evaluation.training_benchmark.run_training_benchmark",
		return_value=0,
	) as mock_tuner:
		handle_benchmark(args)
		mock_tuner.assert_called_once_with(show_banner=False)
	captured = capsys.readouterr()
	assert "Optimising CUDA self-play batching" in captured.out

def test_cli_play_defaults_to_cuda_device_selection(monkeypatch, tmp_path):
	"""The play command initialises its data tree and defaults to CUDA."""
	monkeypatch.setenv("HOME", str(tmp_path))
	with patch("sys.argv", ["willowchess", "play"]), \
		patch("willowchess.cli.main.print_startup_banner"), \
		patch("willowchess.cli.main.handle_play") as mock_handle_play:
		main()
	args = mock_handle_play.call_args.args[0]
	assert args.device == "cuda"
	for directory_name in ("models/custom", "replay_buffer/standard", "human_games", "logs"):
		assert (tmp_path / "WillowChess" / directory_name).is_dir()
