"""Tests for the standalone adaptive training batch tuner."""

from __future__ import annotations
from pathlib import Path

from aurorachess.evaluation.training_benchmark import BatchMeasurement
from aurorachess.evaluation.training_benchmark import percentage_gain
from aurorachess.evaluation.training_benchmark import TUNING_BATCH_SIZES
from aurorachess.evaluation.training_benchmark import tuning_result_from_batch_profiles
from aurorachess.evaluation.training_benchmark import update_self_play_batch_size
from aurorachess.evaluation.training_benchmark import update_training_batch_size
from aurorachess.evaluation.training_benchmark import wait_for_keypress

# -------------------------------------------------------------------------
# Adaptive Batch Tuner Test Suite
# -------------------------------------------------------------------------

def _measurement(batch_size: int, *values: float) -> BatchMeasurement:
	"""Build a compact synthetic measurement for deterministic search tests."""
	return BatchMeasurement(batch_size, values)

def test_batch_measurement_uses_the_median_throughput():
	"""One unusually slow or fast run does not determine the selected score."""
	assert _measurement(8, 10.0, 50.0, 20.0).median_samples_per_second == 20.0

def test_tuning_result_selects_the_fastest_normal_benchmark_profile():
	"""The normal benchmark profiles determine the saved concurrent-game width."""
	profiles = {
		str(batch_size): {"self_play_samples_per_sec": float(batch_size)}
		for batch_size in TUNING_BATCH_SIZES
	}
	profiles["192"]["self_play_samples_per_sec"] = 300.0
	result = tuning_result_from_batch_profiles(profiles)
	assert set(result.measurements) == set(TUNING_BATCH_SIZES)
	assert result.best_batch_size == 192
	assert result.gain_percent == 29900.0

def test_tuning_result_rejects_an_incomplete_benchmark_profile():
	"""A partial benchmark cannot silently select a width from missing data."""
	profiles = {"1": {"self_play_samples_per_sec": 10.0}}
	try:
		tuning_result_from_batch_profiles(profiles)
	except ValueError as error:
		assert "batch 8" in str(error)
	else:
		raise AssertionError("Expected an incomplete benchmark profile to fail.")

def test_update_self_play_batch_size_preserves_other_yaml_content(tmp_path: Path):
	"""The atomic update changes only the self-play batch count and preserves comments."""
	config_path = tmp_path / "config.yaml"
	original = (
		"# Custom header\n"
		"self_play:\n"
		"  max_game_length: 384 # Preserve this comment\n"
		"  inference_batch_size: 32 # Replace only this value\n"
		"training:\n"
		"  batch_size: 64 # Gradient batch remains separate\n"
	)
	config_path.write_text(original, encoding="utf-8")
	update_self_play_batch_size(config_path, 96)
	updated = config_path.read_text(encoding="utf-8")
	assert "  inference_batch_size: 96 # Replace only this value\n" in updated
	assert updated.replace("  inference_batch_size: 96", "  inference_batch_size: 32") == original

def test_update_training_batch_size_preserves_other_yaml_content(tmp_path: Path):
	"""The gradient tuner changes only training.batch_size."""
	config_path = tmp_path / "config.yaml"
	original = (
		"self_play:\n"
		"  inference_batch_size: 48 # Keep this value\n"
		"training:\n"
		"  batch_size: 64 # Replace only this value\n"
	)
	config_path.write_text(original, encoding="utf-8")
	update_training_batch_size(config_path, 96)
	updated = config_path.read_text(encoding="utf-8")
	assert "  batch_size: 96 # Replace only this value\n" in updated
	assert updated.replace("  batch_size: 96", "  batch_size: 64") == original

def test_wait_for_keypress_does_not_block_without_an_interactive_terminal(monkeypatch):
	"""Automated runs exit without waiting for input."""
	class NonInteractiveInput:
		def isatty(self) -> bool:
			return False
	monkeypatch.setattr(
		"aurorachess.evaluation.training_benchmark.sys.stdin",
		NonInteractiveInput(),
	)
	wait_for_keypress()

def test_wait_for_keypress_handles_control_c_cleanly(monkeypatch, capsys):
	"""Interrupting the exit prompt restores the terminal without a traceback."""
	class InteractiveInput:
		def isatty(self) -> bool:
			return True
		def fileno(self) -> int:
			return 0
		def read(self, _: int) -> str:
			raise KeyboardInterrupt
	monkeypatch.setattr(
		"aurorachess.evaluation.training_benchmark.sys.stdin",
		InteractiveInput(),
	)
	monkeypatch.setattr(
		"aurorachess.evaluation.training_benchmark.termios.tcgetattr",
		lambda _: ["saved"],
	)
	restored = []
	monkeypatch.setattr(
		"aurorachess.evaluation.training_benchmark.termios.tcsetattr",
		lambda *args: restored.append(args),
	)
	monkeypatch.setattr("aurorachess.evaluation.training_benchmark.tty.setcbreak", lambda _: None)
	wait_for_keypress()
	assert restored == [(0, 1, ["saved"])]
	assert capsys.readouterr().out.endswith("\n")
