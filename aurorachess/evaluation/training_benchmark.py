"""Tune AuroraChess self-play and training batches for the active accelerator."""

from __future__ import annotations
import os
import re
import sys
import tty
import stat
import time
import termios
import tempfile
import torch
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import Optional

from aurorachess.config import DEFAULT_CONFIG_PATH
from aurorachess.config import AuroraChessConfig
from aurorachess.config import get_device_manager
from aurorachess.config.device import DeviceManager
from aurorachess.evaluation.benchmark import run_benchmarks
from aurorachess.environment.encoding import PositionEncoder
from aurorachess.model.network import ChessNetwork
from aurorachess.training.trainer import Trainer

TUNING_BATCH_SIZES = (1, 8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256)
TRAINING_BATCH_SIZES = (64, 96, 128)
PROGRAM_BANNER = """====================================================================
AuroraChess is an AlphaZero-style Chess Engine in PyTorch by Aurora AI
===================================================================="""

# -------------------------------------------------------------------------
# Batch Measurement Models
# -------------------------------------------------------------------------

@dataclass(frozen=True)
class BatchMeasurement:
	"""Measured self-play throughput for a single concurrent-game width."""

	batch_size: int
	samples_per_second: tuple[float, ...]

	@property
	def median_samples_per_second(self) -> float:
		"""Return the noise-resistant representative throughput."""
		return float(median(self.samples_per_second))

@dataclass(frozen=True)
class TuningResult:
	"""Complete normal-benchmark batch-size selection outcome."""

	measurements: dict[int, BatchMeasurement]
	best_batch_size: int
	out_of_memory_batch_size: Optional[int]

	@property
	def baseline(self) -> BatchMeasurement:
		"""Return the one-game baseline measurement."""
		return self.measurements[1]

	@property
	def best_measurement(self) -> BatchMeasurement:
		"""Return the selected best measurement."""
		return self.measurements[self.best_batch_size]

	@property
	def gain_percent(self) -> float:
		"""Return selected throughput gain compared with one concurrent game."""
		return percentage_gain(
			self.baseline.median_samples_per_second,
			self.best_measurement.median_samples_per_second,
		)

# -------------------------------------------------------------------------
# Benchmark Result Selection
# -------------------------------------------------------------------------

def percentage_gain(baseline: float, candidate: float) -> float:
	"""Calculate percentage throughput gain over the one-game baseline."""
	if baseline <= 0:
		raise ValueError("Baseline throughput must be positive.")
	return (candidate - baseline) / baseline * 100.0

def tuning_result_from_batch_profiles(
	batch_profiles: dict[str, dict[str, float | int]],
) -> TuningResult:
	"""Select the fastest self-play width from normal benchmark profiles."""
	measurements = {}
	for batch_size in TUNING_BATCH_SIZES:
		profile = batch_profiles.get(str(batch_size))
		if profile is None:
			raise ValueError(f"Benchmark did not return a profile for batch {batch_size}.")
		throughput = float(profile["self_play_samples_per_sec"])
		measurements[batch_size] = BatchMeasurement(batch_size, (throughput,))
	best_batch_size = max(
		measurements,
		key=lambda batch_size: measurements[batch_size].median_samples_per_second,
	)
	return TuningResult(measurements, best_batch_size, None)

# -------------------------------------------------------------------------
# Configuration Update and Terminal Control
# -------------------------------------------------------------------------

def update_self_play_batch_size(config_path: Path, batch_size: int) -> None:
	"""Atomically update only self_play.inference_batch_size while preserving comments."""
	if batch_size <= 0:
		raise ValueError("Batch size must be positive.")
	lines = config_path.read_text(encoding="utf-8").splitlines(keepends=True)
	in_self_play = False
	updated = False
	for index, line in enumerate(lines):
		if re.match(r"^self_play:\s*(?:#.*)?$", line):
			in_self_play = True
			continue
		if in_self_play and line and not line[0].isspace() and not line.startswith("#"):
			in_self_play = False
		if not in_self_play:
			continue
		match = re.match(
			r"^(?P<prefix>\s*inference_batch_size:\s*)(?P<value>[^#\r\n]*)(?P<comment>#.*)?$",
			line,
		)
		if match is not None:
			line_ending = "\n" if line.endswith("\n") else ""
			value_spacing = match.group("value")[len(match.group("value").rstrip()):]
			comment = match.group("comment") or ""
			lines[index] = f"{match.group('prefix')}{batch_size}{value_spacing}{comment}{line_ending}"
			updated = True
			break
	if not updated:
		raise RuntimeError("Could not find self_play.inference_batch_size in config.yaml.")
	file_mode = stat.S_IMODE(config_path.stat().st_mode)
	with tempfile.NamedTemporaryFile(
		mode="w",
		encoding="utf-8",
		dir=config_path.parent,
		prefix=f".{config_path.name}.",
		delete=False,
	) as temporary_file:
		temporary_file.writelines(lines)
		temporary_file.flush()
		os.fsync(temporary_file.fileno())
		temporary_path = Path(temporary_file.name)
	os.chmod(temporary_path, file_mode)
	os.replace(temporary_path, config_path)

def update_training_batch_size(config_path: Path, batch_size: int) -> None:
	"""Atomically update only training.batch_size while preserving comments."""
	if batch_size <= 0:
		raise ValueError("Batch size must be positive.")
	lines = config_path.read_text(encoding="utf-8").splitlines(keepends=True)
	in_training = False
	for index, line in enumerate(lines):
		if re.match(r"^training:\s*(?:#.*)?$", line):
			in_training = True
			continue
		if in_training and line and not line[0].isspace() and not line.startswith("#"):
			in_training = False
		if not in_training:
			continue
		match = re.match(r"^(?P<prefix>\s*batch_size:\s*)(?P<value>[^#\r\n]*)(?P<comment>#.*)?$", line)
		if match is None:
			continue
		line_ending = "\n" if line.endswith("\n") else ""
		value_spacing = match.group("value")[len(match.group("value").rstrip()):]
		lines[index] = f"{match.group('prefix')}{batch_size}{value_spacing}{match.group('comment') or ''}{line_ending}"
		file_mode = stat.S_IMODE(config_path.stat().st_mode)
		with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=config_path.parent, prefix=f".{config_path.name}.", delete=False) as temporary_file:
			temporary_file.writelines(lines)
			temporary_file.flush()
			os.fsync(temporary_file.fileno())
			temporary_path = Path(temporary_file.name)
		os.chmod(temporary_path, file_mode)
		os.replace(temporary_path, config_path)
		return
	raise RuntimeError("Could not find training.batch_size in config.yaml.")

def tune_gradient_batch_size(
	config: AuroraChessConfig,
	device_manager: DeviceManager,
) -> tuple[dict[int, float], Optional[int]]:
	"""Measure full AMP gradient steps and return throughput with the fastest safe batch."""
	device = device_manager.device
	measurements: dict[int, float] = {}
	for batch_size in TRAINING_BATCH_SIZES:
		try:
			if device_manager.is_gpu:
				torch.cuda.empty_cache()
				torch.cuda.reset_peak_memory_stats(device)
			training_config = replace(config.training, batch_size=batch_size)
			model = ChessNetwork(config.model).to(device)
			trainer = Trainer(model, training_config, device_manager)
			board = PositionEncoder().variant.create_board()
			boards = PositionEncoder().encode_batch([board] * batch_size)
			policies = torch.zeros((batch_size, config.model.policy_output_size), dtype=torch.float32)
			policies[:, 0] = 1.0
			values = torch.zeros(batch_size, dtype=torch.float32)
			for _ in range(3):
				trainer.train_step((boards, policies, values), sync_metrics=False)
			if device_manager.is_gpu:
				torch.cuda.synchronize(device)
			started = time.perf_counter()
			for _ in range(8):
				trainer.train_step((boards, policies, values), sync_metrics=False)
			if device_manager.is_gpu:
				torch.cuda.synchronize(device)
			measurements[batch_size] = 8 / max(1e-6, time.perf_counter() - started)
		except torch.OutOfMemoryError:
			if device_manager.is_gpu:
				torch.cuda.empty_cache()
			continue
		finally:
			if "trainer" in locals():
				del trainer
			if "model" in locals():
				del model
	best_batch_size = max(measurements, key=lambda batch_size: measurements[batch_size]) if measurements else None
	return measurements, best_batch_size

def wait_for_keypress() -> None:
	"""Wait for one keypress when attached to an interactive Linux terminal."""
	if not sys.stdin.isatty():
		return
	print("\nPress any key to exit.", end="", flush=True)
	file_descriptor = sys.stdin.fileno()
	old_settings = termios.tcgetattr(file_descriptor)
	try:
		tty.setcbreak(file_descriptor)
		sys.stdin.read(1)
	except KeyboardInterrupt:
		pass
	finally:
		termios.tcsetattr(file_descriptor, termios.TCSADRAIN, old_settings)
		print()

# -------------------------------------------------------------------------
# Program Entry Point
# -------------------------------------------------------------------------

def print_results(result: TuningResult) -> None:
	"""Print all measurements and the selected batch-size gain."""
	print("\nSelf-play throughput results")
	for batch_size in sorted(result.measurements):
		measurement = result.measurements[batch_size]
		values = ", ".join(f"{value:.1f}" for value in measurement.samples_per_second)
		print(
			f"  Batch {batch_size:4d}: median {measurement.median_samples_per_second:.1f} samples/s "
			f"({values})"
		)
	if result.out_of_memory_batch_size is not None:
		print(f"  Batch {result.out_of_memory_batch_size}: accelerator out of memory")
	print(
		f"\nSelected batch size: {result.best_batch_size} "
		f"({result.gain_percent:+.1f}% compared with batch 1)."
	)

def run_training_benchmark(show_banner: bool = True) -> int:
	"""Run the normal accelerator benchmark and persist measured batch choices."""
	if show_banner:
		print(PROGRAM_BANNER)
	print("\nProfiling Standard self-play with a bounded tuning workload and the configured MCTS batching policy.")
	print(f"Testing concurrent-game widths: {', '.join(str(size) for size in TUNING_BATCH_SIZES)}.")
	status = 1
	try:
		config = AuroraChessConfig.load(DEFAULT_CONFIG_PATH)
		device_manager = get_device_manager(config.device)
		device = device_manager.device
		if not device_manager.is_gpu:
			print("No CUDA or ROCm accelerator is available. No configuration changes were made.")
		else:
			benchmark_results = run_benchmarks(
				model_path=None,
				device=config.device,
				num_evals=max(TUNING_BATCH_SIZES),
				num_simulations=int(config.mcts.num_simulations or 400),
				batch_sizes=TUNING_BATCH_SIZES,
				mcts_config=config.mcts,
			)
			result = tuning_result_from_batch_profiles(benchmark_results["batch_profiles"])
			print_results(result)
			update_self_play_batch_size(DEFAULT_CONFIG_PATH, result.best_batch_size)
			print(f"Updated {DEFAULT_CONFIG_PATH} self_play.inference_batch_size to {result.best_batch_size}.")
			gradient_measurements, best_gradient_batch = tune_gradient_batch_size(config, device_manager)
			if best_gradient_batch is None:
				print("No gradient batch size completed without accelerator out-of-memory.")
			else:
				for batch_size, steps_per_second in sorted(gradient_measurements.items()):
					print(f"  Gradient batch {batch_size:4d}: {steps_per_second:.2f} steps/s")
				update_training_batch_size(DEFAULT_CONFIG_PATH, best_gradient_batch)
				print(f"Updated {DEFAULT_CONFIG_PATH} training.batch_size to {best_gradient_batch}.")
			status = 0
	except KeyboardInterrupt:
		print("\nTraining batch benchmark interrupted by user. Goodbye!")
		status = 130
	except Exception as error:
		print(f"\nTraining batch benchmark failed: {error}", file=sys.stderr)
		status = 1
	finally:
		if status == 0:
			wait_for_keypress()
	return status

def main() -> int:
	"""Run the standalone accelerator batch-size profiler."""
	return run_training_benchmark()

if __name__ == "__main__":
	raise SystemExit(main())
