"""Unit tests for AuroraChess CLI command handlers."""

from __future__ import annotations
import argparse
import pytest
from aurorachess import rules as chess
from types import SimpleNamespace
from unittest.mock import patch
from aurorachess.cli.main import (
	handle_info,
	handle_play,
	handle_analyse,
	handle_evaluate,
	handle_benchmark,
	load_engine,
	main,
)
from aurorachess.inference.engine import PositionEvaluation
from aurorachess.errors import InferenceError
from aurorachess.variants import get_variant

# -------------------------------------------------------------------------
# CLI Command Test Suite
# -------------------------------------------------------------------------

def test_cli_handle_info(capsys):
	"""Test 'aurorachess info' CLI command."""
	args = argparse.Namespace(model=None)
	handle_info(args)
	captured = capsys.readouterr()
	assert "AuroraChess Engine Information" in captured.out
	assert "PyTorch Version" in captured.out

def test_cli_handle_analyse(capsys):
	"""Test 'aurorachess analyse' CLI command."""
	fen_start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
	args = argparse.Namespace(fen=fen_start, model="mock", depth=2, simulations=5, device="cpu")
	handle_analyse(args)
	captured = capsys.readouterr()
	assert "Analysing position:" in captured.out
	assert "Eval:" in captured.out

def test_cli_handle_evaluate(capsys):
	"""Test 'aurorachess evaluate' CLI command with mock models."""
	args = argparse.Namespace(model1="mock", model2="mock", games=1, depth=2, device="cpu")
	with patch("aurorachess.evaluation.evaluator.ModelEvaluator.play_single_game", return_value=(1.0, 10)):
		handle_evaluate(args)
	captured = capsys.readouterr()
	assert "Evaluating mock vs mock over 1 games..." in captured.out
	assert "MatchResult" in captured.out

def test_cli_handle_benchmark(capsys):
	"""Test 'aurorachess benchmark' CLI command."""
	args = argparse.Namespace(model="mock", device="cpu", optimise=False)
	with patch("aurorachess.evaluation.benchmark.run_benchmarks", return_value={}) as mock_bench:
		handle_benchmark(args)
		mock_bench.assert_called_once_with(model_path="mock", device="cpu")
	captured = capsys.readouterr()
	assert "Running benchmarks using model mock" in captured.out

def test_cli_handle_benchmark_optimise_runs_training_tuner(capsys):
	"""The optimisation flag routes through the adaptive batch tuner."""
	args = argparse.Namespace(model="mock", device="cpu", optimise=True)
	with patch(
		"aurorachess.evaluation.training_benchmark.run_training_benchmark",
		return_value=0,
	) as mock_tuner:
		handle_benchmark(args)
		mock_tuner.assert_called_once_with(show_banner=False)
	captured = capsys.readouterr()
	assert "Optimising accelerator self-play batching" in captured.out

def test_cli_play_defaults_to_automatic_device_selection(monkeypatch, tmp_path):
	"""The play command initialises its data tree and selects the runtime automatically."""
	monkeypatch.setenv("HOME", str(tmp_path))
	with patch("sys.argv", ["aurorachess", "play"]), \
		patch("aurorachess.cli.main.print_startup_banner"), \
		patch("aurorachess.cli.main.handle_play") as mock_handle_play:
		main()
	args = mock_handle_play.call_args.args[0]
	assert args.device == "auto"
	assert args.reasoning == "final"
	assert args.show_pondering is False
	for directory_name in ("models/custom", "replay_buffer/standard", "human_games", "logs"):
		assert (tmp_path / "AuroraChess" / directory_name).is_dir()

def test_cli_play_can_show_pondering_without_reasoning(monkeypatch, tmp_path):
	"""Pondering output has its own switch."""
	monkeypatch.setenv("HOME", str(tmp_path))
	with patch("sys.argv", ["aurorachess", "play", "--show-pondering", "--reasoning", "off"]), \
		patch("aurorachess.cli.main.print_startup_banner"), \
		patch("aurorachess.cli.main.handle_play") as mock_handle_play:
		main()
	args = mock_handle_play.call_args.args[0]
	assert args.show_pondering is True
	assert args.reasoning == "off"

def test_cli_reasoning_default_can_be_changed_in_config(monkeypatch, tmp_path):
	"""The CLI reads the reasoning default from the selected configuration file."""
	monkeypatch.setenv("HOME", str(tmp_path))
	config_path = tmp_path / "custom.yaml"
	config_path.write_text("cli:\n  reasoning: off\n", encoding="utf-8")
	with (
		patch("sys.argv", ["aurorachess", "play", "--config", str(config_path)]),
		patch("aurorachess.cli.main.print_startup_banner"),
		patch("aurorachess.cli.main.handle_play") as mock_handle_play,
	):
		main()
	assert mock_handle_play.call_args.args[0].reasoning == "off"

def test_cli_custom_model_play_uses_its_checkpoint_with_standard_rules(monkeypatch, tmp_path):
	"""A custom PGN model resolves from custom storage without becoming a fake variant."""
	monkeypatch.setenv("HOME", str(tmp_path))
	custom_dir = tmp_path / "AuroraChess" / "models" / "custom" / "practice"
	custom_dir.mkdir(parents=True)
	captured = {}
	class FakeGUI:
		def __init__(self, engine, display, **kwargs):
			captured["gui_kwargs"] = kwargs
		def play(self, **kwargs):
			captured["play_kwargs"] = kwargs
	args = argparse.Namespace(
		model=None,
		variant="practice",
		device="cpu",
		difficulty=20,
		depth=5,
		verbose=False,
		reasoning="off",
		diagnostics=False,
		colour="white",
	)
	with (
		patch("aurorachess.cli.main.load_engine", return_value=object()) as mock_load,
		patch("aurorachess.cli.main.TerminalChessGUI", FakeGUI),
	):
		handle_play(args)
	assert mock_load.call_args.args[0] == str(custom_dir / "best.pt")
	assert mock_load.call_args.kwargs["variant"] == "standard"
	assert mock_load.call_args.kwargs["stored_custom_name"] == "practice"
	assert captured["gui_kwargs"]["variant"].name == "standard"

def test_load_engine_adapts_a_verified_custom_checkpoint_to_standard_rules():
	"""Only the in-memory variant label is adapted after checking custom identity."""
	checkpoint = {"model_state_dict": {}, "extra": {"variant": "practice", "generation": 3}}
	engine = object()
	with (
		patch("torch.load", return_value=checkpoint),
		patch("aurorachess.inference.engine.InferenceEngine.from_checkpoint", return_value=engine) as from_checkpoint,
	):
		loaded = load_engine(
			"/tmp/practice.pt",
			"cpu",
			variant="standard",
			stored_custom_name="practice",
		)
	adapted = from_checkpoint.call_args.args[0]
	assert loaded is engine
	assert adapted["extra"]["variant"] == "standard"
	assert adapted["extra"]["generation"] == 3
	assert checkpoint["extra"]["variant"] == "practice"

def test_load_engine_displays_structured_checkpoint_errors(capsys):
	"""Checkpoint validation failures are printed without a Python traceback."""
	with patch(
		"aurorachess.inference.engine.InferenceEngine",
		side_effect=InferenceError(
			message="Inference checkpoint could not be loaded safely.",
			code="ERR-INF-001",
			details="The checkpoint schema is incompatible.",
			resolution="Select a compatible checkpoint.",
		),
	):
		with pytest.raises(SystemExit) as exit_info:
			load_engine("/tmp/legacy.pt", "cpu")
	assert exit_info.value.code == 1
	assert "[ERR-INF-001]" in capsys.readouterr().out

def test_cli_analyse_uses_existing_reasoning_api(capsys):
	"""Analysis reasoning invokes the evidence-backed move API before reporting results."""
	board = chess.Board()
	move = chess.Move.from_uci("e2e4")
	class FakeEngine:
		variant = get_variant("standard")
		mcts = SimpleNamespace(config=SimpleNamespace(num_simulations=10))
		def get_best_move(self, supplied_board, **kwargs):
			assert supplied_board.fen() == board.fen()
			assert kwargs["reasoning"] == "final"
			print("I chose e4 because its continuations remained the most convincing in my search.")
			return move
		def evaluate_board(self, supplied_board):
			return PositionEvaluation(15.0, 0.52, move, {move: 1.0}, [move], 2, 8, 0.01)
	args = argparse.Namespace(
		fen=board.fen(),
		model="mock",
		depth=2,
		simulations=8,
		device="cpu",
		variant="standard",
		reasoning="final",
	)
	with patch("aurorachess.cli.main.load_engine", return_value=FakeEngine()):
		handle_analyse(args)
	output = capsys.readouterr().out
	assert "Reasoning:" in output
	assert "I chose e4" in output
	assert "Best move: e4" in output

def test_cli_analyse_parser_accepts_reasoning(monkeypatch, tmp_path):
	"""The public analysis command exposes all three reasoning modes."""
	monkeypatch.setenv("HOME", str(tmp_path))
	with (
		patch("sys.argv", ["aurorachess", "analyse", chess.Board().fen(), "--reasoning", "live"]),
		patch("aurorachess.cli.main.print_startup_banner"),
		patch("aurorachess.cli.main.handle_analyse") as mock_handle_analyse,
	):
		main()
	assert mock_handle_analyse.call_args.args[0].reasoning == "live"
