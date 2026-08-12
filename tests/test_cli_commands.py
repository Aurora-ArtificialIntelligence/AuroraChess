"""Unit tests for WillowChess CLI command handlers."""

from __future__ import annotations
import argparse
from unittest.mock import patch
from willowchess.cli.main import (
	handle_info,
	handle_analyse,
	handle_evaluate,
	handle_benchmark,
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
	args = argparse.Namespace(model="mock", device="cpu")
	with patch("willowchess.evaluation.benchmark.run_benchmarks", return_value={}) as mock_bench:
		handle_benchmark(args)
		mock_bench.assert_called_once_with(model_path="mock", device="cpu")
	captured = capsys.readouterr()
	assert "Running benchmarks using model mock" in captured.out
