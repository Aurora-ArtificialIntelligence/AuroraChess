from __future__ import annotations
"""Orchestrates the full AuroraChess training lifecycle."""

import os
import uuid
import json
import time
import signal
import random
import torch
import logging
from pathlib import Path
from dataclasses import replace
from typing import Any, Optional, cast
from aurorachess.config import AuroraChessConfig
from aurorachess.config.device import get_device_manager
from aurorachess.environment.board import MoveEncoder
from aurorachess.environment.encoding import PositionEncoder
from aurorachess.model.network import ChessNetwork
from aurorachess.self_play.replay_buffer import ReplayBuffer
from aurorachess.self_play.worker import SelfPlayWorker
from aurorachess.training.trainer import Trainer
from aurorachess.training.mentor import StockfishMentor
from aurorachess.checkpoints.manager import CheckpointManager
from aurorachess.evaluation.evaluator import ModelEvaluator
from aurorachess.utils.affinity import set_cpu_affinity
from aurorachess.training.monitor import TrainingMonitor
from aurorachess.training.human_games import HumanGameProcessor
from aurorachess.variants import ModelLocation, ModelStore, VariantDefinition, choose_training_variant, get_variant
from aurorachess.distributed.runtime import DistributedRuntime
from aurorachess.logging import log_event
from aurorachess.training.state import capture_rng, file_digest, write_manifest, run_training, restore_rng

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Training Pipeline Subsystem
# -------------------------------------------------------------------------

class TrainingPipeline:
	"""Orchestrates the full self-play -> training -> evaluation -> promotion cycle."""

	def __init__(
		self,
		config: AuroraChessConfig,
		checkpoint_dir: Optional[str] = None,
		device: Optional[str] = None,
		cpu_pin: Optional[str] = None,
		verbose: bool = True,
		variant: VariantDefinition | str | None = None,
		games_folder: Optional[str] = None,
		monitor: Optional[TrainingMonitor] = None,
	):
		"""Initialise the training pipeline."""
		self.config = config
		self.model_store = ModelStore(checkpoint_dir or getattr(config, 'checkpoint_dir', 'models'))
		self.model_location = self.model_store.resolve(variant if isinstance(variant, str) else getattr(variant, 'name', None), create=True)
		if checkpoint_dir is not None and (variant is None or getattr(variant, 'name', variant) == 'standard'):
			self.model_location = ModelLocation('standard', Path(checkpoint_dir).expanduser(), False, get_variant('standard'))
		self.variant = self.model_location.variant
		self.is_custom = self.model_location.is_custom
		self.games_folder = Path(games_folder) if games_folder is not None else None
		if self.is_custom and self.games_folder is None:
			from aurorachess.errors import TrainingError
			raise TrainingError(
				message=f"Custom model '{self.model_location.name}' requires a games folder.",
				code="ERR-TRN-004",
				details="Custom models cannot be trained through self-play.",
				context={"model": self.model_location.name},
				resolution="Pass --games-folder containing one or more .pgn files.",
			)
		self.runtime_variant = self.variant or get_variant("standard")
		self.model_config = replace(
			config.model,
			input_planes=self.runtime_variant.input_planes,
			policy_output_size=self.runtime_variant.policy_size,
		)
		pin_spec = cpu_pin if cpu_pin is not None else getattr(config.training, "cpu_pin", None)
		self.pinned_cores = set_cpu_affinity(pin_spec) if pin_spec else []
		device_spec = device if device is not None else getattr(config, "device", None)
		self.device_manager = get_device_manager(device_override=device_spec)
		self.distributed_runtime = DistributedRuntime(config.distributed, self.device_manager)
		self.distributed_state = self.distributed_runtime.initialise()
		if self.distributed_state.enabled and self.device_manager.is_gpu:
			self.device_manager = get_device_manager(device_override=f"cuda:{self.distributed_state.local_rank}")
			self.distributed_runtime.device_manager = self.device_manager
		try:
			self.board_encoder = PositionEncoder(self.runtime_variant)
			self.move_encoder = MoveEncoder(self.runtime_variant)
			self.checkpoint_manager = CheckpointManager(self.model_location.path)
			rank_seed = self.distributed_runtime.rank_seed(int(getattr(config.training, "seed", 0)))
			random.seed(rank_seed)
			torch.manual_seed(rank_seed)
			self.champion_model = ChessNetwork(self.model_config).to(self.device_manager.device)
			self.challenger_model = ChessNetwork(self.model_config).to(self.device_manager.device)
			self.challenger_model.load_state_dict(self.champion_model.state_dict())
			self.training_model = self.distributed_runtime.wrap_model(self.challenger_model)
			self.champion_model.load_state_dict(self.challenger_model.state_dict())
			self.champion_generation: Optional[int] = None
			self._replay_root = Path(getattr(config, 'replay_buffer_dir', 'replay_buffer')) / self.model_location.name
			self._replay_path = self._replay_root / (f"rank-{self.distributed_state.rank:05d}" if self.distributed_state.enabled else "") / "replay_buffer.pt"
			self.replay_buffer = ReplayBuffer(
				capacity=getattr(config.training, 'replay_buffer_size', 500_000),
				min_buffer_size=getattr(config.training, 'min_buffer_size', 2000),
				persist_dir=str(self._replay_path.parent),
				expected_variant_id=self.board_encoder.variant_id,
			)
			self.trainer = Trainer(self.training_model, config.training, self.device_manager)
			self.mentor = StockfishMentor(
				config.mentor,
				self.board_encoder,
				self.move_encoder,
				self.runtime_variant,
			) if self.variant and config.mentor.enabled else None
			self.evaluator = ModelEvaluator(
				config.evaluation, self.board_encoder, self.move_encoder, self.device_manager.device, self.runtime_variant
			) if self.variant is not None and self.distributed_runtime.is_primary else None
			self.self_play_worker = SelfPlayWorker(
				self.champion_model, config.mcts, config.self_play,
				self.board_encoder, self.move_encoder, self.device_manager.device, self.runtime_variant
			) if not self.is_custom else None
			self.verbose = verbose
			self.monitor = monitor or TrainingMonitor(verbose=verbose)
			self.monitor.set_hardware_info(
				device_name=self.device_manager.info.name,
				device_type=self.device_manager.info.backend,
				pinned_cores=self.pinned_cores,
			)
			self._scheduler_generation: Optional[int] = None
			self._total_generations: Optional[int] = None
			self.generation = 1
			self._controller_state: Optional[dict[str, Any]] = None
			self.completed_generation = 0
			self._manifest_path = self.model_location.path / "training-manifest.json"
			self._running = False
			resumed = self._try_resume()
			if not resumed:
				logger.info("Saving initial model checkpoint to models directory.")
				self.distributed_runtime.collective_call(self._save_initial_champion, primary_only=True)
			self.distributed_runtime.barrier()
			if not resumed:
				self._save_initial_manifest()
			metadata = self.distributed_runtime.broadcast_object((self.generation, self.champion_generation), source=0)
			self.generation, self.champion_generation = metadata
			self.distributed_runtime.broadcast_model(self.challenger_model)
			self.distributed_runtime.broadcast_model(self.champion_model)
			self._rng_state = capture_rng()
		except BaseException:
			try:
				mentor = getattr(self, 'mentor', None)
				if mentor is not None:
					mentor.close()
			finally:
				self.distributed_runtime.close()
			raise

	@staticmethod
	def _model_state(checkpoint: dict[str, Any]) -> dict[str, Any]:
		"""Return the mandatory model state mapping from a checkpoint."""
		model_state = checkpoint.get('model_state_dict', checkpoint.get('model_state'))
		if isinstance(model_state, dict):
			return cast(dict[str, Any], model_state)
		from aurorachess.errors import CheckpointKeyError
		raise CheckpointKeyError(
			message="Checkpoint state dictionary lacks model parameters key.",
			code="ERR-CKP-004",
			details="Checkpoint dictionary contains neither 'model_state_dict' nor 'model_state'.",
			context={"available_keys": list(checkpoint.keys())},
			resolution="Ensure checkpoint was saved by CheckpointManager or contains valid state dict keys.",
		)

	@staticmethod
	def _require_checkpoint_role(checkpoint: dict, expected_role: str) -> None:
		"""Reject a candidate/champion swap at the training boundary."""
		if checkpoint.get("checkpoint_role") == expected_role:
			return
		from aurorachess.errors import CheckpointError
		raise CheckpointError(
			message=f"Training expected a {expected_role} checkpoint.",
			code="ERR-CKP-006",
			details=f"Loaded checkpoint role is {checkpoint.get('checkpoint_role')!r}.",
			context={"expected_role": expected_role, "actual_role": checkpoint.get("checkpoint_role")},
			resolution="Restore best.pt from a champion checkpoint and latest candidate metadata from a candidate checkpoint.",
		)

	def _restore_trainer_and_rng(self, checkpoint: dict) -> None:
		"""Restore optimisation and random state from the resumable candidate."""
		extra = checkpoint.get('extra', {})
		self._controller_state = extra.get('controller_state')
		trainer_state = checkpoint.get('trainer_state')
		if trainer_state is None and isinstance(extra, dict):
			trainer_state = extra.get('trainer_state')
		if trainer_state is not None:
			self.trainer.load_state(trainer_state)
		elif 'optimiser_state_dict' in checkpoint:
			self.trainer.optimiser.load_state_dict(checkpoint['optimiser_state_dict'])
		rng_states = extra.get('rank_rng_states', [])
		if not rng_states and self.distributed_state.enabled and self.distributed_state.rank != 0:
			logger.warning('Historical checkpoint has no rank-specific RNG state; retaining the seeded local stream.')
			return
		rng_state = rng_states[self.distributed_state.rank] if rng_states else checkpoint.get('rng_state', {})
		if isinstance(rng_state, dict):
			if rng_state.get('python') is not None:
				random.setstate(rng_state['python'])
			if rng_state.get('torch') is not None:
				torch.set_rng_state(rng_state['torch'])
			if torch.cuda.is_available() and rng_state.get('cuda'):
				torch.cuda.set_rng_state_all(rng_state['cuda'])

	def _try_resume(self) -> bool:
		"""Restore the champion from best and optimisation state from latest candidate."""
		champion_state: Optional[dict[str, Any]]
		candidate_state: Optional[dict[str, Any]]
		manifest = None
		if self._manifest_path.exists():
			manifest = json.loads(self._manifest_path.read_text(encoding='utf-8'))
			if manifest.get('version') != 1 or len(manifest.get('replay', [])) != self.distributed_state.world_size:
				from aurorachess.errors import CheckpointError
				raise CheckpointError(message="Training manifest is incompatible.", code="ERR-CKP-007", details="Manifest version or rank count differs from this run.", resolution="Resume with the original rank count and a valid generation manifest.")
			for entry in [item for item in [manifest['candidate'], manifest['champion'], *manifest['replay']] if item is not None]:
				if not Path(entry['path']).is_file() or file_digest(Path(entry['path'])) != entry['sha256']:
					from aurorachess.errors import CheckpointError
					raise CheckpointError(message="Training snapshot integrity failed.", code="ERR-CKP-007", details=f"Invalid snapshot: {entry['path']}", resolution="Restore the complete checkpoint and replay snapshot named by the manifest.")
			champion_state = self.checkpoint_manager.load(manifest['champion']['path'])
			candidate_state = self.checkpoint_manager.load(manifest['candidate']['path']) if manifest['candidate'] is not None else None
		else:
			champion_state = self.checkpoint_manager.load_best()
			candidate_state = self.checkpoint_manager.load_latest()
		if champion_state is None and candidate_state is None:
			logger.info("No checkpoint found. Starting from generation 1.")
			return False
		if champion_state is None:
			from aurorachess.errors import CheckpointError
			raise CheckpointError(
				message="A latest candidate exists without a promoted champion.",
				code="ERR-CKP-006",
				details="Candidate optimisation state cannot establish the self-play champion after restart.",
				context={"latest_candidate_generation": candidate_state.get("generation") if candidate_state else None},
				resolution="Restore a valid best.pt champion or explicitly begin a fresh model lineage.",
			)
		self.checkpoint_manager.validate_for_model(champion_state, self.model_config, self.model_location.name)
		self._require_checkpoint_role(champion_state, "champion")
		self.champion_model.load_state_dict(self._model_state(champion_state))
		self.champion_generation = int(champion_state['generation'])
		self._champion_path = Path(manifest['champion']['path']) if manifest else (self.model_location.path / 'best.pt').resolve()
		resume_state = candidate_state or champion_state
		if candidate_state is not None:
			self.checkpoint_manager.validate_for_model(candidate_state, self.model_config, self.model_location.name)
			self._require_checkpoint_role(candidate_state, "candidate")
		self.challenger_model.load_state_dict(self._model_state(resume_state))
		training_state = resume_state.get('extra', {}).get('training_state', {})
		if training_state and (not isinstance(training_state, dict) or training_state.get('version') != 1 or not isinstance(training_state.get('completed_generation'), int) or training_state['completed_generation'] < 0 or training_state.get('next_generation') != training_state['completed_generation'] + 1):
			from aurorachess.errors import CheckpointError
			raise CheckpointError(message='Training generation metadata is invalid.', code='ERR-CKP-007', details=str(training_state), resolution='Restore a compatible completed-generation checkpoint.')
		legacy_completed = int(resume_state['generation']) if candidate_state is not None or resume_state.get('source_candidate') or resume_state.get('parent_champion_generation') is not None or int(resume_state['generation']) > 1 else 0
		self.completed_generation = int(training_state.get('completed_generation', legacy_completed))
		self.generation = int(training_state.get('next_generation', self.completed_generation + 1))
		logger.info(
			"Resuming champion generation %d with %s generation %d.",
			self.champion_generation,
			resume_state['checkpoint_role'],
			self.generation,
		)
		replay_path = manifest['replay'][self.distributed_state.rank]['path'] if manifest else None
		replay_loaded = self.replay_buffer.load(replay_path)
		if (manifest is not None or self._replay_path.exists()) and not replay_loaded:
			from aurorachess.errors import ReplayBufferError
			raise ReplayBufferError(
				message="Existing replay data could not be restored safely.",
				code="ERR-BUF-001",
				details=f"Replay buffer '{self._replay_path}' exists but failed schema or integrity validation.",
				context={"replay_path": str(self._replay_path), "variant": self.model_location.name},
				resolution="Repair or explicitly remove the incompatible replay file before resuming training.",
			)
		self._restore_trainer_and_rng(resume_state)
		return True

	def _save_initial_champion(self) -> None:
		"""Persist the identical initial model as the first promoted champion."""
		path = self.checkpoint_manager.save(
			model=self.champion_model,
			optimiser=self.trainer.optimiser,
			generation=self.generation,
			training_stats={'generation': self.generation, 'time': time.time()},
			config=self.model_config,
			extra={'trainer_state': self.trainer.get_state(), 'variant': self.model_location.name, 'training_state': {'version': 1, 'completed_generation': 0, 'next_generation': 1}},
			checkpoint_role="champion",
			parent_champion_generation=None,
		)
		self._champion_path = self.checkpoint_manager.promote(path)
		self.champion_generation = self.generation
		self.replay_buffer.save()

	def _save_initial_manifest(self) -> None:
		"""Protect generation zero before a first candidate can be written."""
		snapshot = self._replay_path.parent / f"initial-{uuid.uuid4().hex[:12]}.pt"
		self.distributed_runtime.collective_call(lambda: self.replay_buffer.save(str(snapshot)))
		replay = self.distributed_runtime.gather_objects({'path': str(snapshot.resolve()), 'sha256': file_digest(snapshot)})
		def publish() -> None:
			write_manifest(self._manifest_path, {'version': 1, 'completed_generation': 0, 'candidate': None,
				'champion': {'path': str(self._champion_path.resolve()), 'sha256': file_digest(self._champion_path)}, 'replay': replay})
		self.distributed_runtime.collective_call(publish, primary_only=True)

	def _merge_generation_shards(self, samples: list[Any]) -> None:
		"""Persist rank-local generation data and merge validated shards on rank zero."""
		if not self.distributed_state.enabled:
			return
		shard_path = self._replay_root / "shards" / f"generation-{self.generation:08d}-rank-{self.distributed_state.rank:05d}.pt"
		shard = ReplayBuffer(
			capacity=max(1, len(samples)),
			min_buffer_size=1,
			expected_variant_id=self.board_encoder.variant_id,
		)
		if samples:
			shard.add_samples(samples)
		shard.save(str(shard_path))
		self.replay_buffer.save()
		self.distributed_runtime.barrier()
		if self.distributed_runtime.is_primary:
			merged_path = self._replay_root / "merged" / "replay_buffer.pt"
			merged = ReplayBuffer(
				capacity=getattr(self.config.training, 'replay_buffer_size', 500_000),
				min_buffer_size=getattr(self.config.training, 'min_buffer_size', 2000),
				expected_variant_id=self.board_encoder.variant_id,
			)
			merged.load(str(merged_path))
			for rank in range(self.distributed_state.world_size):
				path = self._replay_root / "shards" / f"generation-{self.generation:08d}-rank-{rank:05d}.pt"
				rank_shard = ReplayBuffer(capacity=max(1, getattr(self.config.training, 'replay_buffer_size', 500_000)), min_buffer_size=1, expected_variant_id=self.board_encoder.variant_id)
				if not rank_shard.load(str(path)):
					raise RuntimeError(f"Validated replay shard is unavailable: {path}")
				merged.add_samples(list(rank_shard.samples))
			merged.save(str(merged_path))
		self.distributed_runtime.barrier()

	def _save_checkpoint(self, promoted: bool = False) -> None:
		"""Commit matching replay, candidate and champion snapshots on rank zero."""
		snapshot = self._replay_path.parent / f"generation-{self.generation:08d}-{uuid.uuid4().hex[:12]}.pt"
		self.distributed_runtime.collective_call(lambda: self.replay_buffer.save(str(snapshot)))
		rank_data = self.distributed_runtime.gather_objects({'path': str(snapshot.resolve()), 'sha256': file_digest(snapshot), 'rng': capture_rng()})
		def publish() -> None:
			path = self.checkpoint_manager.save(
				model=self.challenger_model, optimiser=self.trainer.optimiser,
				generation=self.generation, training_stats={'generation': self.generation}, config=self.model_config,
				extra={'trainer_state': self.trainer.get_state(), 'variant': self.model_location.name,
					'training_state': {'version': 1, 'completed_generation': self.generation, 'next_generation': self.generation + 1},
					'rank_rng_states': [entry['rng'] for entry in rank_data], 'controller_state': self._controller_state},
				checkpoint_role="candidate", parent_champion_generation=self.champion_generation,
			)
			if promoted:
				self._champion_path = self.checkpoint_manager.promote(path)
			champion_path = self._champion_path.resolve()
			write_manifest(self._manifest_path, {'version': 1, 'completed_generation': self.generation,
				'candidate': {'path': str(path.resolve()), 'sha256': file_digest(path)},
				'champion': {'path': str(champion_path), 'sha256': file_digest(champion_path)},
				'scheduler_generation': getattr(self, '_scheduler_generation', None),
				'replay': [{key: value for key, value in entry.items() if key != 'rng'} for entry in rank_data]})
		self.distributed_runtime.collective_call(publish, primary_only=True)
		if promoted:
			self.champion_model.load_state_dict(self.challenger_model.state_dict())
			self.champion_generation = self.generation
		self.completed_generation = self.generation
		self._rng_state = capture_rng()
		self.distributed_runtime.barrier()

	def close(self) -> None:
		"""Close monitors, mentors and the process group owned by this pipeline."""
		try:
			self.monitor.stop()
		finally:
			try:
				if self.mentor is not None:
					self.mentor.close()
			finally:
				self.distributed_runtime.close()

	def _handle_signal(self, signum, frame):
		"""Handle SIGINT/SIGTERM for graceful shutdown."""
		logger.info('Received signal %d, stopping after current generation...', signum)
		self._running = False

	def _evaluation_is_due(self) -> bool:
		"""Return whether this generation should run a promotion match."""
		return self.evaluator is not None and self.generation % getattr(
			self.config.evaluation, "interval_generations", 1
		) == 0

	def run(self, num_generations: Optional[int] = None) -> None:
		"""Run training with generation-boundary persistence and cleanup."""
		run_training(self, num_generations)

	def run_generation(self) -> dict:
		"""Single generation: self-play -> train -> evaluate -> maybe promote."""
		start_time = time.time()
		logger.info("--- Generation %d ---", self.generation)
		num_games = getattr(self.config.training, 'games_per_generation', getattr(self.config.self_play, 'games_per_generation', 50))
		local_num_games = len(self.distributed_runtime.local_slots(num_games))
		random_pos_ratio = getattr(self.config.self_play, 'random_position_ratio', 0.05)
		self.monitor.update_generation(self.generation, getattr(self, "_total_generations", None), num_games, self.model_location.name)
		def _on_game_record(record):
			num_moves = getattr(record, 'num_moves', 0)
			self.monitor.record_game_completed(num_moves)
			log_event(logger, logging.INFO, 'training.game_completed', 'Self-play game completed.', generation=self.generation, moves=num_moves)
		controller_boards: list[Any] = []
		new_samples = 0
		generation_samples: list[Any] = []
		if self.is_custom:
			self.monitor.update_phase("Loading Custom PGN Data")
			if self.replay_buffer.size == 0:
				games_folder = self.games_folder
				if games_folder is None:
					from aurorachess.errors import TrainingError
					raise TrainingError(
						message="Custom model training requires an initialised games folder.",
						code="ERR-TRN-004",
						details="The custom-model invariant was lost before PGN data loading.",
						context={"model": self.model_location.name},
						resolution="Construct the training pipeline with --games-folder for a custom model.",
					)
				samples = HumanGameProcessor(self.board_encoder, self.move_encoder).load_game_directory(games_folder)
				if not samples:
					from aurorachess.errors import TrainingError
					raise TrainingError(
						message=f"No usable PGN samples found in '{self.games_folder}'.",
						code="ERR-TRN-004",
						details="No completed games with encodable moves were loaded.",
						context={"games_folder": str(self.games_folder)},
						resolution="Provide valid .pgn files containing completed games compatible with this model.",
					)
				self.replay_buffer.add_samples(samples)
				new_samples = len(samples)
		else:
			self.monitor.update_phase(f"Self-Play ({num_games} games)")
			logger.info("Generating %s self-play games for %s...", num_games, self.runtime_variant.display_name)
			assert self.self_play_worker is not None
			self.self_play_worker.mcts.network = self.champion_model
			records = self.self_play_worker.generate_games(
				local_num_games,
				random_position_ratio=random_pos_ratio,
				progress_callback=_on_game_record,
			)
			if self.config.training.controller_training_mode != 'off' and self.distributed_runtime.is_primary:
				import io
				from aurorachess.rules.pgn import read_game
				for record in records:
					game = read_game(io.StringIO(record.pgn))
					if game is None:
						continue
					board = game.board()
					for move in game.mainline_moves():
						if len(controller_boards) >= self.config.training.controller_positions_per_generation:
							break
						controller_boards.append(board.copy())
						board.push(move)
			for record in records:
				self.replay_buffer.add_game(record)
				new_samples += len(record.samples)
				generation_samples.extend(record.samples)
		self.monitor.stats.replay_buffer_size = self.replay_buffer.size
		self.monitor.stats.replay_buffer_capacity = self.replay_buffer.capacity
		if self.mentor is not None and self.mentor.is_available():
			self.monitor.update_phase("Mentor Data Generation")
			logger.info("Generating mentor data...")
			mentor_samples = self.mentor.generate_training_data(
				self.champion_model, self.device_manager.device, self.generation
			)
			if mentor_samples:
				self.replay_buffer.add_samples(mentor_samples)
				new_samples += len(mentor_samples)
				generation_samples.extend(mentor_samples)
				self.monitor.stats.replay_buffer_size = self.replay_buffer.size
		log_event(logger, logging.INFO, "training.replay_ready", "Generation replay data is ready.", generation=self.generation, samples=self.replay_buffer.size, new_samples=new_samples, policy_storage_bytes=self.replay_buffer.policy_storage_bytes, rules_version=self.replay_buffer.rules_version)
		self._merge_generation_shards(generation_samples)
		phase_started = time.perf_counter()
		ready_states = self.distributed_runtime.gather_objects(self.replay_buffer.is_ready)
		all_ranks_ready = all(bool(item) for item in ready_states)
		if all_ranks_ready:
			self.monitor.update_phase("Training Neural Network")
			logger.info("Training on replay buffer...")
			train_metrics = self.trainer.train_on_buffer(self.replay_buffer)
			train_metrics = self.distributed_runtime.reduce_metrics(train_metrics)
			self.monitor.update_train_metrics(train_metrics)
			logger.info("Training metrics: %s", train_metrics)
		else:
			logger.info("Buffer not ready (%d < %d), skipping training.",
						self.replay_buffer.size, self.replay_buffer.min_buffer_size)
			train_metrics = {}
		log_event(logger, logging.INFO, 'training.phase_completed', 'Gradient phase completed.', generation=self.generation, phase='gradients', duration_seconds=time.perf_counter() - phase_started, trained=all_ranks_ready)
		if self.config.training.controller_training_mode != 'off':
			from aurorachess.training.control_phase import train_controller_candidate
			controller_metrics = self.distributed_runtime.collective_call(lambda: train_controller_candidate(self, controller_boards), primary_only=True)
			train_metrics.update(controller_metrics)
			self.distributed_runtime.broadcast_model(self.challenger_model)
		evaluation_interval = getattr(self.config.evaluation, "interval_generations", 1)
		evaluator = self.evaluator
		self.distributed_runtime.barrier()
		should_evaluate = self.distributed_runtime.is_primary and self._evaluation_is_due()
		if should_evaluate and evaluator is not None:
			self.monitor.update_phase("Evaluating Challenger vs Champion")
			logger.info("Evaluating challenger against champion...")
			match_result = evaluator.evaluate_against_champion(self.challenger_model, self.champion_model)
			logger.info("Evaluation result: Win rate %.2f%% (W: %d, D: %d, L: %d)", match_result.win_rate * 100, match_result.wins, match_result.draws, match_result.losses)
			promoted = evaluator.should_promote(match_result)
			self.monitor.update_eval_result(win_rate=match_result.win_rate, wins=match_result.wins, draws=match_result.draws, losses=match_result.losses, promoted=promoted)
		elif evaluator is not None:
			match_result = None
			promoted = False
			self.monitor.update_phase("Evaluation Deferred")
			logger.info(
				"Deferring challenger evaluation until generation %d (interval: %d).",
				self.generation + (evaluation_interval - self.generation % evaluation_interval),
				evaluation_interval,
			)
		elif self.distributed_runtime.is_primary:
			match_result = None
			promoted = True
			self.monitor.update_phase("Evaluation disabled for variant")
		else:
			match_result = None
			promoted = False
		if promoted:
			logger.info("Challenger promoted! Updating champion model.")
		self.monitor.update_phase("Checkpointing")
		promoted = bool(self.distributed_runtime.broadcast_object(promoted, source=0))
		self._save_checkpoint(promoted=promoted)
		self.distributed_runtime.broadcast_model(self.champion_model)
		self.distributed_runtime.barrier()
		duration = time.time() - start_time
		log_event(logger, logging.INFO, "training.generation_completed", "Training generation committed.", generation=self.generation, next_generation=self.generation + 1, duration_seconds=duration, manifest=str(self._manifest_path), promoted=promoted)
		return {
			'generation': self.generation,
			'self_play_games': 0 if self.is_custom else local_num_games,
			'train_metrics': train_metrics,
			'train_stats': train_metrics,
			'win_rate': match_result.win_rate if match_result is not None else None,
			'promoted': promoted,
			'duration': duration
		}

# -------------------------------------------------------------------------
# All-Variant Training Pipeline
# -------------------------------------------------------------------------

class AllVariantTrainingPipeline:
	"""Schedules lazily constructed built-in variant pipelines by configured weights."""

	def __init__(self, config: AuroraChessConfig, checkpoint_dir: Optional[str] = None,
			 device: Optional[str] = None, cpu_pin: Optional[str] = None, verbose: bool = True):
		"""Initialise one isolated pipeline per supported built-in variant."""
		self.config = config
		self.monitor = TrainingMonitor(verbose=verbose)
		self.checkpoint_dir = checkpoint_dir
		self.device = device
		self.cpu_pin = cpu_pin
		self.verbose = verbose
		self.pipelines: dict[str, TrainingPipeline] = {}
		self.distributed_runtime = DistributedRuntime(config.distributed, get_device_manager(device_override=device))
		self.distributed_runtime.initialise()
		self._scheduler_rng = random.Random(getattr(config.training, 'seed', 0))
		self._scheduler_path = Path(checkpoint_dir or config.checkpoint_dir).expanduser() / 'scheduler.pt'
		self.generation = 1
		self._pending: Optional[dict[str, Any]] = None
		if self._scheduler_path.exists():
			state = CheckpointManager.load_weights_only(self._scheduler_path)
			self._scheduler_rng.setstate(state['rng'])
			self.generation = state['next_generation']
			self._pending = state.get('pending')
			if self._pending is not None:
				manifest_path = Path(self._pending['manifest'])
				if manifest_path.exists():
					manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
					if manifest.get('scheduler_generation') == self.generation:
						self.generation += 1
						self._pending = None
		self._running = False

	def _save_scheduler(self, next_generation: int) -> None:
		"""Persist the selected transaction before work and clear it after commit."""
		if self.distributed_runtime.is_primary:
			self._scheduler_path.parent.mkdir(parents=True, exist_ok=True)
			temporary = self._scheduler_path.with_suffix('.tmp')
			torch.save({'rng': self._scheduler_rng.getstate(), 'next_generation': next_generation, 'pending': self._pending}, temporary)
			os.replace(temporary, self._scheduler_path)

	def _pipeline_for(self, variant: VariantDefinition) -> TrainingPipeline:
		"""Create a variant pipeline only when its generation is first selected."""
		pipeline = self.pipelines.get(variant.name)
		if pipeline is None:
			pipeline = TrainingPipeline(
				self.config,
				self.checkpoint_dir,
				self.device,
				self.cpu_pin,
				self.verbose,
				variant,
				monitor=self.monitor,
			)
			self.pipelines[variant.name] = pipeline
		return pipeline

	def run_generation(self) -> dict:
		"""Train exactly one selected built-in variant generation."""
		variant_name = self._pending['variant'] if self._pending else None
		if self.distributed_runtime.is_primary and variant_name is None:
			variant_name = choose_training_variant(self.config.training.variant_weights, rng=self._scheduler_rng).name
		variant = get_variant(self.distributed_runtime.broadcast_object(variant_name))
		pipeline = self._pipeline_for(variant)
		pipeline._total_generations = getattr(self, '_total_generations', None)
		pipeline._scheduler_generation = self.generation
		self._pending = {'variant': variant.name, 'manifest': str(pipeline._manifest_path.resolve())}
		self._save_scheduler(self.generation)
		restore_rng(pipeline._rng_state)
		result = pipeline.run_generation()
		pipeline.generation += 1
		result['variant'] = variant.name
		self._pending = None
		self._save_scheduler(self.generation + 1)
		return result

	def run(self, num_generations: Optional[int] = None) -> None:
		"""Run scheduled generations through the shared lifecycle coordinator."""
		run_training(self, num_generations)

	def close(self) -> None:
		"""Release all variant resources and the scheduler's process group."""
		try:
			for pipeline in self.pipelines.values():
				pipeline.close()
		finally:
			self.monitor.stop()
			self.distributed_runtime.close()
