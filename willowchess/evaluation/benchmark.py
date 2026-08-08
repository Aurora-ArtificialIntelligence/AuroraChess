"""
Benchmark utilities for WillowChess.

Measures position encoding speed, neural network forward pass throughput,
and MCTS search nodes-per-second (NPS).
"""

from __future__ import annotations

import time
import logging
from pathlib import Path
from typing import Dict, Any

import chess
import torch

from willowchess.config.config import MCTSConfig, ModelConfig
from willowchess.config.device import get_device_manager
from willowchess.environment.board import BoardEncoder, MoveEncoder
from willowchess.mcts.search import MCTS
from willowchess.model.network import ChessNetwork

logger = logging.getLogger(__name__)


def run_benchmarks(
    model_path: str = "models/best.pt",
    device: str = "auto",
    num_evals: int = 100,
    num_simulations: int = 400,
) -> Dict[str, Any]:
    """Run performance benchmarks for WillowChess engine.

    Args:
        model_path: Path to model checkpoint file (or 'mock').
        device: Target compute device ('auto', 'cpu', 'cuda').
        num_evals: Number of neural network forward evaluations to benchmark.
        num_simulations: Number of MCTS search simulations for search speed test.

    Returns:
        Dict containing benchmark results and throughput metrics.
    """
    device_mgr = get_device_manager(device)
    target_device = device_mgr.device
    print(f"=== Running WillowChess Benchmarks on device: {target_device} ===")

    board_encoder = BoardEncoder()
    move_encoder = MoveEncoder()

    # 1. Benchmark Board Encoding Speed
    board = chess.Board()
    t0 = time.perf_counter()
    for _ in range(num_evals):
        _ = board_encoder.encode(board)
    t1 = time.perf_counter()
    encoding_time = t1 - t0
    encodings_per_sec = num_evals / max(1e-6, encoding_time)
    print(f"[Board Encoding] {num_evals} encodings in {encoding_time:.4f}s ({encodings_per_sec:.1f} boards/sec)")

    # 2. Benchmark Neural Network Forward Pass
    if model_path != "mock" and Path(model_path).exists():
        try:
            checkpoint = torch.load(model_path, map_location=target_device, weights_only=False)
            model_config = ModelConfig(**checkpoint.get("model_config", {}))
            network = ChessNetwork(model_config)
            network.load_state_dict(checkpoint["model_state_dict"])
        except Exception as e:
            logger.warning("Failed to load %s: %s. Using default model architecture.", model_path, e)
            network = ChessNetwork(ModelConfig())
    else:
        network = ChessNetwork(ModelConfig(num_blocks=4, num_channels=64))

    network.to(target_device)
    network.eval()

    dummy_input = torch.randn((1, 20, 8, 8), device=target_device)

    # Warmup
    with torch.inference_mode():
        for _ in range(10):
            _ = network(dummy_input)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(num_evals):
            _ = network(dummy_input)
    t1 = time.perf_counter()
    nn_time = t1 - t0
    evals_per_sec = num_evals / max(1e-6, nn_time)
    print(f"[Neural Network] {num_evals} evaluations in {nn_time:.4f}s ({evals_per_sec:.1f} evals/sec)")

    # Batch 32 throughput test
    dummy_batch = torch.randn((32, 20, 8, 8), device=target_device)
    num_batches = max(1, num_evals // 10)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(num_batches):
            _ = network(dummy_batch)
    t1 = time.perf_counter()
    batch_time = t1 - t0
    batch_throughput = (num_batches * 32) / max(1e-6, batch_time)
    print(f"[Batched Forward] {num_batches * 32} items in {batch_time:.4f}s ({batch_throughput:.1f} items/sec)")

    # 3. Benchmark MCTS Search Speed (NPS)
    mcts_config = MCTSConfig(num_simulations=num_simulations, add_noise=False)
    mcts = MCTS(network, mcts_config, board_encoder, move_encoder, target_device)

    t0 = time.perf_counter()
    _ = mcts.search(board, depth=1000, num_simulations=num_simulations)
    t1 = time.perf_counter()
    mcts_time = t1 - t0
    nps = num_simulations / max(1e-6, mcts_time)
    print(f"[MCTS Search] {num_simulations} simulations in {mcts_time:.4f}s ({nps:.1f} NPS)")

    results = {
        "device": str(target_device),
        "boards_per_sec": encodings_per_sec,
        "evals_per_sec": evals_per_sec,
        "batched_evals_per_sec": batch_throughput,
        "mcts_nps": nps,
    }
    return results
