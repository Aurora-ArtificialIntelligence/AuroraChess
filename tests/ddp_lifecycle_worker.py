from __future__ import annotations
"""Exercise shared publication, all-variant scheduling and distributed restart."""

import os
import json
from pathlib import Path
import torch
import torch.distributed as dist
from aurorachess.config import AuroraChessConfig, ModelConfig
from aurorachess.logging import configure_logging
from aurorachess.training.pipeline import TrainingPipeline, AllVariantTrainingPipeline
from aurorachess.checkpoints.manager import CheckpointManager


def main() -> None:
	"""Run two generations across a shutdown and verify rank agreement."""
	print('====================================================================\nAuroraChess is an AlphaZero-style Chess Engine in PyTorch by Aurora AI\n====================================================================', flush=True)
	torch.set_num_threads(1)
	root = Path(os.environ['AURORA_LIFECYCLE_ROOT'])
	rank = int(os.environ['RANK'])
	configure_logging(root / 'logs' / str(rank), file_level='DEBUG', console_enabled=False)
	config = AuroraChessConfig()
	config.model = ModelConfig(num_blocks=1, num_channels=8, num_heads=2, ffn_hidden=16)
	config.distributed.enabled = True
	config.distributed.backend = 'gloo'
	config.mentor.enabled = False
	config.replay_buffer_dir = str(root / 'replay')
	config.training.games_per_generation = 2
	config.training.batch_size = 1
	config.training.min_buffer_size = 1
	config.training.training_steps_per_generation = 1
	config.training.use_amp = False
	config.self_play.max_game_length = 2
	config.self_play.random_position_ratio = 0
	config.mcts.num_simulations = 1
	config.evaluation.interval_generations = 100
	config.training.seed = 1
	config.training.variant_weights = {'standard': 1, 'chess960': 0, 'antichess': 0, 'atomic': 1, 'crazyhouse': 0, 'three-check': 0, 'king-of-the-hill': 0, 'racing-kings': 0}
	writer_calls = []
	original = CheckpointManager.save
	def save(manager, *args, **kwargs):
		assert rank == 0, 'Only rank zero may publish shared model files'
		writer_calls.append(kwargs.get('generation'))
		return original(manager, *args, **kwargs)
	CheckpointManager.save = save
	iterations = range(2) if os.environ.get('AURORA_LIFECYCLE_IN_PROCESS') else [int(os.environ.get('AURORA_LIFECYCLE_ITERATION', '0'))]
	for iteration in iterations:
		scheduler = AllVariantTrainingPipeline(config, checkpoint_dir=str(root / 'models'), device='cpu', verbose=False)
		assert scheduler.generation == iteration * 2 + 1
		observed = []
		digests = []
		original_generation = scheduler.run_generation
		def generation():
			nonlocal digests
			result = original_generation()
			observed.append(result['variant'])
			pipeline = scheduler.pipelines[result['variant']]
			assert pipeline.generation == iteration + 2
			assert pipeline.trainer.global_step == iteration + 1
			digests = scheduler.distributed_runtime.gather_objects(CheckpointManager.model_digest(pipeline.challenger_model))
			assert len(set(digests)) == 1, digests
			return result
		scheduler.run_generation = generation
		scheduler.run(2)
		assert observed == (['standard', 'atomic'] if iteration == 0 else ['atomic', 'standard'])
		assert not dist.is_initialized()
	Path(root / f'rank-{rank}.json').write_text(json.dumps({'writes': writer_calls, 'digest': digests[0]}))


if __name__ == '__main__':
	main()
