"""Variant-aware performance benchmarks for AuroraChess."""

from __future__ import annotations
import time
import torch
from aurorachess import rules as chess
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, Sequence, TypeVar, cast
from aurorachess.config import MCTSConfig, ModelConfig, SelfPlayConfig
from aurorachess.config.device import get_device_manager
from aurorachess.environment.board import MoveEncoder
from aurorachess.environment.encoding import PositionEncoder
from aurorachess.checkpoints.manager import CheckpointManager
from aurorachess.mcts.search import MCTS
from aurorachess.model.network import ChessNetwork
from aurorachess.self_play.worker import SelfPlayWorker
from aurorachess.variants import ModelStore, VariantDefinition, get_variant
T = TypeVar("T")

# -------------------------------------------------------------------------
# Benchmark Execution Engine
# -------------------------------------------------------------------------

def _synchronise(device: torch.device) -> None:
	"""Synchronise CUDA work before measuring an elapsed interval."""
	if device.type == "cuda":
		torch.cuda.synchronize(device)

def _measure(device: torch.device, operation: Callable[[], T]) -> tuple[T, float]:
	"""Run an operation and return its CUDA-safe elapsed duration."""
	_synchronise(device)
	started = time.perf_counter()
	result = operation()
	_synchronise(device)
	return result, time.perf_counter() - started

def _load_network(model_path: str, device: torch.device, variant: VariantDefinition) -> ChessNetwork:
	"""Load a compatible model or the explicit compact mock network."""
	benchmark_config = ModelConfig(
		num_blocks=4,
		num_channels=64,
		input_planes=variant.input_planes,
		policy_output_size=variant.policy_size,
	)
	if model_path == "mock":
		network = ChessNetwork(benchmark_config)
		return cast(ChessNetwork, network.to(device).eval())
	path = Path(model_path).expanduser()
	if not path.is_file():
		raise FileNotFoundError(f"Benchmark checkpoint does not exist: {path}")
	checkpoint = CheckpointManager.load_weights_only(path)
	if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_config"), dict):
		raise TypeError("Benchmark checkpoint is missing a model_config mapping.")
	model_config = ModelConfig(**checkpoint["model_config"])
	CheckpointManager.validate_for_model(checkpoint, model_config, variant.name)
	if model_config.input_planes != variant.input_planes or model_config.policy_output_size != variant.policy_size:
		raise ValueError("Checkpoint model dimensions do not match the selected variant.")
	network = ChessNetwork(model_config)
	model_state = checkpoint.get("model_state_dict")
	if not isinstance(model_state, dict):
		raise KeyError("model_state_dict")
	network.load_state_dict(model_state)
	return cast(ChessNetwork, network.to(device).eval())

def _run_forwards(network: ChessNetwork, tensor: Any, count: int) -> None:
	"""Run repeated network forwards without autograd allocations."""
	with torch.inference_mode():
		for _ in range(count):
			_ = network(tensor)

def run_benchmarks(
	model_path: str | None = None,
	device: str = "auto",
	num_evals: int = 100,
	num_simulations: int = 400,
	variant: VariantDefinition | str | None = None,
	batch_sizes: Sequence[int] | None = None,
	mcts_config: MCTSConfig | None = None,
) -> Dict[str, Any]:
	"""Run structured, variant-aware engine performance benchmarks."""
	if num_evals <= 0 or num_simulations <= 0:
		raise ValueError("num_evals and num_simulations must both be positive.")
	device_mgr = get_device_manager(device)
	target_device = device_mgr.device
	runtime_variant = get_variant(variant) if isinstance(variant, str) or variant is None else variant
	if model_path is None:
		model_path = str(ModelStore().resolve(runtime_variant.name).best_checkpoint)
	board_encoder = PositionEncoder(runtime_variant)
	move_encoder = MoveEncoder(runtime_variant)
	board = runtime_variant.create_board()
	network = _load_network(model_path, target_device, runtime_variant)
	base_mcts_config = mcts_config or MCTSConfig()
	if target_device.type == "cuda":
		torch.cuda.reset_peak_memory_stats(target_device)
	forward_batch_size = min(8, max(2, num_evals))
	if batch_sizes is None:
		profile_batch_sizes = [size for size in (1, 8, 16, 32, 64) if size <= num_evals]
		if num_evals not in profile_batch_sizes:
			profile_batch_sizes.append(num_evals)
	else:
		profile_batch_sizes = list(dict.fromkeys(int(size) for size in batch_sizes))
		if not profile_batch_sizes or any(size <= 0 for size in profile_batch_sizes):
			raise ValueError("batch_sizes must contain one or more positive integers.")
	_, encoding_time = _measure(target_device, lambda: [board_encoder.encode(board) for _ in range(num_evals)])
	_, masking_time = _measure(target_device, lambda: [move_encoder.get_legal_move_mask(board) for _ in range(num_evals)])
	dummy_input = board_encoder.encode_batch([board]).to(target_device)
	dummy_batch = board_encoder.encode_batch([board] * forward_batch_size).to(target_device)
	_run_forwards(network, dummy_input, 10)
	_run_forwards(network, dummy_batch, 10)
	_, single_forward_time = _measure(target_device, lambda: _run_forwards(network, dummy_input, num_evals))
	batch_count = max(1, num_evals // forward_batch_size)
	_, batched_forward_time = _measure(target_device, lambda: _run_forwards(network, dummy_batch, batch_count))
	batch_profiles: Dict[str, Dict[str, float | int]] = {}
	for profile_batch_size in profile_batch_sizes:
		profile_mcts_config = replace(
			base_mcts_config,
			num_simulations=num_simulations,
			add_noise=False,
		)
		mcts = MCTS(
			network, profile_mcts_config,
			board_encoder, move_encoder, target_device,
		)
		batch_boards = [runtime_variant.create_board() for _ in range(profile_batch_size)]
		_, mcts_time = _measure(
			target_device,
			lambda: mcts.search_many(
				batch_boards, depth=1000, num_simulations=num_simulations, add_noise=False
			),
		)
		self_play_worker = SelfPlayWorker(
			network,
			replace(profile_mcts_config),
			SelfPlayConfig(max_game_length=4, inference_batch_size=profile_batch_size),
			board_encoder,
			move_encoder,
			target_device,
			runtime_variant,
		)
		self_play_records, self_play_time = _measure(
			target_device,
			lambda: self_play_worker.generate_games(profile_batch_size, random_position_ratio=0.0),
		)
		self_play_samples = sum(len(record.samples) for record in self_play_records)
		batch_profiles[str(profile_batch_size)] = {
			"batch_size": profile_batch_size,
			"mcts_seconds": mcts_time,
			"mcts_nps": (profile_batch_size * num_simulations) / max(1e-6, mcts_time),
			"self_play_seconds": self_play_time,
			"self_play_samples_per_sec": self_play_samples / max(1e-6, self_play_time),
			"average_leaves_per_forward": mcts.last_batch_stats.get("average_leaves_per_forward", 1.0),
		}
	serial_profile = batch_profiles.get("1", batch_profiles[str(profile_batch_sizes[0])])
	configured_profile = batch_profiles.get("8", serial_profile)
	timings = {
		"board_encoding": encoding_time,
		"legal_mask": masking_time,
		"single_forward": single_forward_time,
		"batched_forward": batched_forward_time,
		"mcts": float(serial_profile["mcts_seconds"]),
		"batched_mcts": float(configured_profile["mcts_seconds"]),
		"self_play": float(configured_profile["self_play_seconds"]),
	}
	results = {
		"device": str(target_device),
		"variant": runtime_variant.name,
		"boards_per_sec": num_evals / max(1e-6, encoding_time),
		"legal_masks_per_sec": num_evals / max(1e-6, masking_time),
		"evals_per_sec": num_evals / max(1e-6, single_forward_time),
		"batched_evals_per_sec": (batch_count * forward_batch_size) / max(1e-6, batched_forward_time),
		"mcts_nps": float(serial_profile["mcts_nps"]),
		"batched_mcts_nps": float(configured_profile["mcts_nps"]),
		"self_play_samples_per_sec": float(configured_profile["self_play_samples_per_sec"]),
		"timings_seconds": timings,
		"batch_size": forward_batch_size,
		"batch_profiles": batch_profiles,
		"device_info": {
			"name": device_mgr.info.name,
			"backend": device_mgr.info.backend,
			"memory_total_mb": device_mgr.info.memory_total_mb,
			"memory_available_mb": device_mgr.info.memory_available_mb,
			"supports_amp": device_mgr.info.supports_amp,
		},
		"peak_memory_mb": (
			torch.cuda.max_memory_allocated(target_device) / (1024 * 1024)
			if target_device.type == "cuda" else None
		),
	}
	print(f"=== AuroraChess benchmark: {runtime_variant.display_name} on {target_device} ===")
	print(f"[Encoding] {results['boards_per_sec']:.1f} boards/sec")
	for profile in batch_profiles.values():
		print(
			f"[Batch {profile['batch_size']}] {profile['mcts_nps']:.1f} MCTS nodes/sec, "
			f"{profile['self_play_samples_per_sec']:.1f} self-play samples/sec, "
			f"{profile['average_leaves_per_forward']:.1f} leaves/forward"
		)
	return results
