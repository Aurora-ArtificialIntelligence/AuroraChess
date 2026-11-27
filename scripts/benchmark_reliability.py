from __future__ import annotations
"""Repeatable independent batch sweeps for the current rules and training lineage."""

import json
import time
import tempfile
import platform
import statistics
from pathlib import Path
from dataclasses import asdict

BANNER = '====================================================================\nAuroraChess is an AlphaZero-style Chess Engine in PyTorch by Aurora AI\n===================================================================='


def main() -> None:
	"""Measure three warm-ups and five trials per independent batch setting.

	Examples:
		venv/bin/python scripts/benchmark_reliability.py
	"""
	import os
	import torch
	from aurorachess.config import AuroraChessConfig, ModelConfig
	from aurorachess.training.pipeline import TrainingPipeline
	from aurorachess.checkpoints.manager import CheckpointManager
	print(BANNER, flush=True)
	device = os.environ.get('AURORA_BENCH_DEVICE', 'cpu')
	settings = [('baseline', 1, 1, 2), ('concurrent-2', 2, 1, 2), ('concurrent-4', 4, 1, 2), ('leaves-2', 1, 2, 2), ('leaves-4', 1, 4, 2), ('gradients-4', 1, 1, 4), ('gradients-8', 1, 1, 8)]
	report = {'platform': platform.platform(), 'torch': str(torch.__version__), 'device': device, 'cpu_threads': 1, 'cuda': torch.version.cuda, 'rocm': torch.version.hip, 'warmups': 3, 'trials': 5, 'settings': {}}
	with tempfile.TemporaryDirectory(prefix='aurora-benchmark-') as root:
		for name, concurrent, leaves, gradient in settings:
			trials = []
			for trial in range(8):
				folder = Path(root) / name / str(trial)
				config = AuroraChessConfig()
				config.model = ModelConfig(num_blocks=1, num_channels=8, num_heads=2, ffn_hidden=16)
				config.mentor.enabled = False
				config.replay_buffer_dir = str(folder / 'replay')
				config.training.games_per_generation = 4
				config.training.min_buffer_size = 1
				config.training.batch_size = gradient
				config.training.training_steps_per_generation = 4
				config.training.use_amp = False
				config.evaluation.interval_generations = 100
				config.self_play.max_game_length = 4
				config.self_play.random_position_ratio = 0
				config.self_play.inference_batch_size = concurrent
				config.mcts.num_simulations = 4
				config.mcts.leaf_batch_size = leaves
				pipeline = TrainingPipeline(config, checkpoint_dir=str(folder / 'models'), device=device, verbose=False)
				torch.set_num_threads(1)
				initial_digest = CheckpointManager.model_digest(pipeline.challenger_model)
				measurements = {}
				original_train = pipeline.trainer.train_on_buffer
				def train(buffer):
					start = time.perf_counter()
					metrics = original_train(buffer)
					if device != 'cpu':
						torch.cuda.synchronize()
					measurements['gradient_seconds'] = time.perf_counter() - start
					return metrics
				pipeline.trainer.train_on_buffer = train
				assert pipeline.self_play_worker is not None
				original_play = pipeline.self_play_worker.generate_games
				def play(*args, **kwargs):
					start = time.perf_counter()
					records = original_play(*args, **kwargs)
					measurements['self_play_seconds'] = time.perf_counter() - start
					return records
				pipeline.self_play_worker.generate_games = play
				start = time.perf_counter()
				pipeline.run_generation()
				duration = time.perf_counter() - start
				if trial >= 3:
					trials.append({'initial_model_digest': initial_digest, 'positions_per_second': pipeline.replay_buffer.size / measurements['self_play_seconds'], 'gradient_steps_per_second': 4 / measurements['gradient_seconds'], 'generation_seconds': duration, 'policy_storage_bytes': pipeline.replay_buffer.policy_storage_bytes, 'peak_device_bytes': torch.cuda.max_memory_allocated() if device != 'cpu' else 0, 'batch_utilisation': pipeline.self_play_worker.last_generation_profile})
				pipeline.close()
			assert len({trial['initial_model_digest'] for trial in trials}) == 1
			report['settings'][name] = {'configuration': asdict(config), 'trials': trials, 'median': {key: statistics.median(trial[key] for trial in trials) for key in ('positions_per_second', 'gradient_steps_per_second', 'generation_seconds', 'policy_storage_bytes', 'peak_device_bytes')}}
			print(name, report['settings'][name]['median'], flush=True)
	try:
		import resource
		report['process_peak_host_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
	except ImportError:
		report['process_peak_host_kib'] = None
	path = Path(os.environ.get('AURORA_BENCH_OUTPUT', '/tmp/aurora-reliability-benchmark.json'))
	path.write_text(json.dumps(report, indent=2), encoding='utf-8')
	print(path)


if __name__ == '__main__':
	main()
