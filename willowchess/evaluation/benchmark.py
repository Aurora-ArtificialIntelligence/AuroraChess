"""Variant-aware performance benchmarks for WillowChess."""

from __future__ import annotations
import time
import torch
import chess
import logging
from pathlib import Path
from typing import Any, Callable, Dict, TypeVar, cast
from willowchess.config import MCTSConfig, ModelConfig, SelfPlayConfig
from willowchess.config.device import get_device_manager
from willowchess.environment.board import BoardEncoder, MoveEncoder
from willowchess.mcts.search import MCTS
from willowchess.model.network import ChessNetwork
from willowchess.self_play.worker import SelfPlayWorker
from willowchess.variants import ModelStore, VariantDefinition, get_variant

logger = logging.getLogger(__name__)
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
	"""Load a compatible model or build a compact benchmark network."""
	benchmark_config = ModelConfig(
		num_blocks=4,
		num_channels=64,
		input_planes=variant.input_planes,
		policy_output_size=variant.policy_size,
	)
	if model_path == "mock" or not Path(model_path).exists():
		network = ChessNetwork(benchmark_config)
		return cast(ChessNetwork, network.to(device).eval())
	try:
		checkpoint = torch.load(model_path, map_location=device, weights_only=False)
		model_config = ModelConfig(**checkpoint.get("model_config", {}))
		if model_config.input_planes != variant.input_planes or model_config.policy_output_size != variant.policy_size:
			raise ValueError("Checkpoint model dimensions do not match the selected variant.")
		network = ChessNetwork(model_config)
		network.load_state_dict(checkpoint["model_state_dict"])
		return cast(ChessNetwork, network.to(device).eval())
	except Exception as error:
		logger.warning("Failed to load compatible benchmark model %s: %s. Using compact random weights.", model_path, error)
		network = ChessNetwork(benchmark_config)
		return cast(ChessNetwork, network.to(device).eval())

def _run_forwards(network: ChessNetwork, tensor: torch.Tensor, count: int) -> None:
	"""Run repeated network forwards without autograd allocations."""
	with torch.inference_mode():
		for _ in range(count):
			_ = network(tensor)

def run_benchmarks(
	model_path: str | None = None,
	device: str = "cuda",
	num_evals: int = 100,
	num_simulations: int = 400,
	variant: VariantDefinition | str | None = None,
) -> Dict[str, Any]:
	"""Run structured, variant-aware engine performance benchmarks."""
	if num_evals <= 0 or num_simulations <= 0:
		raise ValueError("num_evals and num_simulations must both be positive.")
	device_mgr = get_device_manager(device)
	target_device = device_mgr.device
	runtime_variant = get_variant(variant) if isinstance(variant, str) or variant is None else variant
	if model_path is None:
		model_path = str(ModelStore().resolve(runtime_variant.name).best_checkpoint)
	board_encoder = BoardEncoder(runtime_variant)
	move_encoder = MoveEncoder(runtime_variant)
	board = runtime_variant.create_board()
	network = _load_network(model_path, target_device, runtime_variant)
	if target_device.type == "cuda":
		torch.cuda.reset_peak_memory_stats(target_device)
	batch_size = min(8, max(2, num_evals))
	_, encoding_time = _measure(target_device, lambda: [board_encoder.encode(board) for _ in range(num_evals)])
	_, masking_time = _measure(target_device, lambda: [move_encoder.get_legal_move_mask(board) for _ in range(num_evals)])
	dummy_input = torch.randn((1, runtime_variant.input_planes, 8, 8), device=target_device)
	dummy_batch = torch.randn((batch_size, runtime_variant.input_planes, 8, 8), device=target_device)
	_run_forwards(network, dummy_input, 10)
	_, single_forward_time = _measure(target_device, lambda: _run_forwards(network, dummy_input, num_evals))
	batch_count = max(1, num_evals // batch_size)
	_, batched_forward_time = _measure(target_device, lambda: _run_forwards(network, dummy_batch, batch_count))
	mcts_config = MCTSConfig(num_simulations=num_simulations, add_noise=False)
	mcts = MCTS(network, mcts_config, board_encoder, move_encoder, target_device)
	_, mcts_time = _measure(target_device, lambda: mcts.search(board, depth=1000, num_simulations=num_simulations, add_noise=False))
	batch_boards = [runtime_variant.create_board() for _ in range(batch_size)]
	_, batched_mcts_time = _measure(
		target_device,
		lambda: mcts.search_many(batch_boards, depth=1000, num_simulations=num_simulations, add_noise=False),
	)
	self_play_worker = SelfPlayWorker(
		network,
		MCTSConfig(num_simulations=num_simulations, add_noise=False),
		SelfPlayConfig(max_game_length=4, inference_batch_size=batch_size),
		board_encoder,
		move_encoder,
		target_device,
		runtime_variant,
	)
	self_play_records, self_play_time = _measure(
		target_device,
		lambda: self_play_worker.generate_games(batch_size, random_position_ratio=0.0),
	)
	self_play_samples = sum(len(record.samples) for record in self_play_records)
	timings = {
		"board_encoding": encoding_time,
		"legal_mask": masking_time,
		"single_forward": single_forward_time,
		"batched_forward": batched_forward_time,
		"mcts": mcts_time,
		"batched_mcts": batched_mcts_time,
		"self_play": self_play_time,
	}
	results = {
		"device": str(target_device),
		"variant": runtime_variant.name,
		"boards_per_sec": num_evals / max(1e-6, encoding_time),
		"legal_masks_per_sec": num_evals / max(1e-6, masking_time),
		"evals_per_sec": num_evals / max(1e-6, single_forward_time),
		"batched_evals_per_sec": (batch_count * batch_size) / max(1e-6, batched_forward_time),
		"mcts_nps": num_simulations / max(1e-6, mcts_time),
		"batched_mcts_nps": (batch_size * num_simulations) / max(1e-6, batched_mcts_time),
		"self_play_samples_per_sec": self_play_samples / max(1e-6, self_play_time),
		"timings_seconds": timings,
		"batch_size": batch_size,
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
	print(f"=== WillowChess benchmark: {runtime_variant.display_name} on {target_device} ===")
	print(f"[Encoding] {results['boards_per_sec']:.1f} boards/sec")
	print(f"[MCTS] {results['mcts_nps']:.1f} nodes/sec ({results['batched_mcts_nps']:.1f} batched)")
	print(f"[Self-play] {results['self_play_samples_per_sec']:.1f} samples/sec")
	return results
