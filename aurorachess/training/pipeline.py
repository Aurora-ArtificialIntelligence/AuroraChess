"""Orchestrates the full AuroraChess training lifecycle."""

from __future__ import annotations
import time
import signal
import torch
import logging
from pathlib import Path
from dataclasses import replace
from typing import Optional
from aurorachess.config import AuroraChessConfig
from aurorachess.config.device import get_device_manager
from aurorachess.environment.board import BoardEncoder, MoveEncoder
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
from aurorachess.variants import ModelLocation, ModelStore, VariantDefinition, built_in_variants, choose_training_variant, get_variant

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
		self.board_encoder = BoardEncoder(self.runtime_variant)
		self.move_encoder = MoveEncoder(self.runtime_variant)
		self.checkpoint_manager = CheckpointManager(self.model_location.path)
		self.champion_model = ChessNetwork(self.model_config).to(self.device_manager.device)
		self.challenger_model = ChessNetwork(self.model_config).to(self.device_manager.device)
		self.replay_buffer = ReplayBuffer(
			capacity=getattr(config.training, 'replay_buffer_size', 500_000),
			min_buffer_size=getattr(config.training, 'min_buffer_size', 2000),
			persist_dir=str(Path(getattr(config, 'replay_buffer_dir', 'replay_buffer')) / self.model_location.name)
		)
		self.trainer = Trainer(self.challenger_model, config.training, self.device_manager)
		self.mentor = StockfishMentor(config.mentor, self.board_encoder, self.move_encoder) if (
			self.variant and self.variant.stockfish_supported and config.mentor.enabled
		) else None
		self.evaluator = ModelEvaluator(
			config.evaluation, self.board_encoder, self.move_encoder, self.device_manager.device, self.runtime_variant
		) if self.variant and self.variant.stockfish_supported else None
		self.self_play_worker = SelfPlayWorker(
			self.challenger_model, config.mcts, config.self_play,
			self.board_encoder, self.move_encoder, self.device_manager.device, self.runtime_variant
		) if not self.is_custom else None
		self.verbose = verbose
		self.monitor = monitor or TrainingMonitor(verbose=verbose)
		self.monitor.set_hardware_info(
			device_name=self.device_manager.info.name,
			device_type=self.device_manager.info.backend,
			pinned_cores=self.pinned_cores,
		)
		self.generation = 1
		self._running = False
		resumed = self._try_resume()
		if not resumed:
			logger.info("Saving initial model checkpoint to models directory.")
			self._save_checkpoint(promoted=True)

	def _try_resume(self) -> bool:
		"""Try to resume from latest checkpoint."""
		state = self.checkpoint_manager.load_latest()
		if not state:
			logger.info("No checkpoint found. Starting from generation 1.")
			return False
		logger.info("Resuming from checkpoint generation %d", state['generation'])
		self.generation = state['generation']
		model_state = state.get('model_state_dict', state.get('model_state'))
		if model_state is None:
			from aurorachess.errors import CheckpointKeyError
			raise CheckpointKeyError(
				message="Checkpoint state dictionary lacks model parameters key.",
				code="ERR-CKP-004",
				details="Checkpoint dictionary contains neither 'model_state_dict' nor 'model_state'.",
				context={"available_keys": list(state.keys())},
				resolution="Ensure checkpoint was saved by CheckpointManager or contains valid state dict keys.",
			)
		self.champion_model.load_state_dict(model_state)
		self.challenger_model.load_state_dict(model_state)
		extra = state.get('extra', {})
		trainer_state = state.get('trainer_state')
		if trainer_state is None and isinstance(extra, dict):
			trainer_state = extra.get('trainer_state')
		if trainer_state is not None:
			self.trainer.load_state(trainer_state)
		elif 'optimiser_state_dict' in state:
			self.trainer.optimiser.load_state_dict(state['optimiser_state_dict'])
		self.replay_buffer.load()
		return True

	def _save_checkpoint(self, promoted: bool = False) -> None:
		"""Save current state."""
		path = self.checkpoint_manager.save(
			model=self.challenger_model,
			optimiser=self.trainer.optimiser,
			generation=self.generation,
			training_stats={'generation': self.generation, 'time': time.time()},
			config=self.model_config,
			extra={'trainer_state': self.trainer.get_state(), 'variant': self.model_location.name}
		)
		if promoted:
			self.checkpoint_manager.promote(self.generation)
		self.replay_buffer.save()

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
		"""Run training."""
		if num_generations is not None and num_generations <= 0:
			return
		self._running = True
		signal.signal(signal.SIGINT, self._handle_signal)
		signal.signal(signal.SIGTERM, self._handle_signal)
		start_gen = self.generation
		target_gen = (start_gen + num_generations - 1) if num_generations is not None else None
		self._total_generations = target_gen
		logger.info("Starting training loop from generation %d", self.generation)
		self.monitor.start()
		try:
			while self._running:
				self.run_generation()
				if target_gen is not None and self.generation >= target_gen:
					self._save_checkpoint()
					self.generation += 1
					break
				self.generation += 1
		finally:
			self.monitor.stop()
			if self.mentor is not None:
				self.mentor.close()
		if self._running is False:
			logger.info("Graceful shutdown. Saving final checkpoint.")
			self._save_checkpoint()

	def run_generation(self) -> dict:
		"""Single generation: self-play -> train -> evaluate -> maybe promote."""
		start_time = time.time()
		logger.info("--- Generation %d ---", self.generation)
		num_games = getattr(self.config.training, 'games_per_generation', getattr(self.config.self_play, 'games_per_generation', 50))
		random_pos_ratio = getattr(self.config.self_play, 'random_position_ratio', 0.05)
		self.monitor.update_generation(self.generation, getattr(self, "_total_generations", None), num_games, self.model_location.name)
		def _on_game_record(record):
			num_moves = getattr(record, 'num_moves', 0)
			self.monitor.record_game_completed(num_moves)
		new_samples = 0
		if self.is_custom:
			self.monitor.update_phase("Loading Custom PGN Data")
			if self.replay_buffer.size == 0:
				samples = HumanGameProcessor(self.board_encoder, self.move_encoder).load_game_directory(self.games_folder)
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
				num_games,
				random_position_ratio=random_pos_ratio,
				progress_callback=_on_game_record,
			)
			for record in records:
				self.replay_buffer.add_game(record)
				new_samples += len(record.samples)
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
				self.monitor.stats.replay_buffer_size = self.replay_buffer.size
		logger.info("Added %d new samples. Buffer size: %d", new_samples, self.replay_buffer.size)
		if self.replay_buffer.is_ready:
			self.monitor.update_phase("Training Neural Network")
			logger.info("Training on replay buffer...")
			train_metrics = self.trainer.train_on_buffer(self.replay_buffer)
			self.monitor.update_train_metrics(train_metrics)
			logger.info("Training metrics: %s", train_metrics)
		else:
			logger.info("Buffer not ready (%d < %d), skipping training.",
						self.replay_buffer.size, self.replay_buffer.min_buffer_size)
			train_metrics = {}
		evaluation_interval = getattr(self.config.evaluation, "interval_generations", 1)
		should_evaluate = self._evaluation_is_due()
		if should_evaluate:
			self.monitor.update_phase("Evaluating Challenger vs Champion")
			logger.info("Evaluating challenger against champion...")
			match_result = self.evaluator.evaluate_against_champion(self.challenger_model, self.champion_model)
			logger.info("Evaluation result: Win rate %.2f%% (W: %d, D: %d, L: %d)", match_result.win_rate * 100, match_result.wins, match_result.draws, match_result.losses)
			promoted = self.evaluator.should_promote(match_result)
			self.monitor.update_eval_result(win_rate=match_result.win_rate, wins=match_result.wins, draws=match_result.draws, losses=match_result.losses, promoted=promoted)
		elif self.evaluator is not None:
			match_result = None
			promoted = False
			self.monitor.update_phase("Evaluation Deferred")
			logger.info(
				"Deferring challenger evaluation until generation %d (interval: %d).",
				self.generation + (evaluation_interval - self.generation % evaluation_interval),
				evaluation_interval,
			)
		else:
			match_result = None
			promoted = True
			self.monitor.update_phase("Evaluation disabled for variant")
		if promoted:
			logger.info("Challenger promoted! Updating champion model.")
			self.champion_model.load_state_dict(self.challenger_model.state_dict())
		self.monitor.update_phase("Checkpointing")
		save_freq = getattr(self.config.training, 'checkpoint_interval', 100)
		if promoted or self.generation % save_freq == 0:
			self._save_checkpoint(promoted=promoted)
		duration = time.time() - start_time
		logger.info("Generation %d completed in %.2fs", self.generation, duration)
		return {
			'generation': self.generation,
			'self_play_games': 0 if self.is_custom else num_games,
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
	"""Schedules independent built-in variant model pipelines by configured weights."""

	def __init__(self, config: AuroraChessConfig, checkpoint_dir: Optional[str] = None,
			 device: Optional[str] = None, cpu_pin: Optional[str] = None, verbose: bool = True):
		"""Initialise one isolated pipeline per supported built-in variant."""
		self.config = config
		self.monitor = TrainingMonitor(verbose=verbose)
		self.pipelines = {
			variant.name: TrainingPipeline(config, checkpoint_dir, device, cpu_pin, verbose, variant, monitor=self.monitor)
			for variant in built_in_variants()
		}
		self.generation = 1
		self._running = False

	def run_generation(self) -> dict:
		"""Train exactly one selected built-in variant generation."""
		variant = choose_training_variant(getattr(self.config.training, 'variant_weights', None))
		pipeline = self.pipelines[variant.name]
		pipeline._total_generations = getattr(self, '_total_generations', None)
		result = pipeline.run_generation()
		pipeline.generation += 1
		result['variant'] = variant.name
		return result

	def run(self, num_generations: Optional[int] = None) -> None:
		"""Run scheduled variant generations while keeping dashboard state shared."""
		if num_generations is not None and num_generations <= 0:
			return
		self._running = True
		self._total_generations = num_generations
		self.monitor.start()
		try:
			completed = 0
			while self._running and (num_generations is None or completed < num_generations):
				self.run_generation()
				self.generation += 1
				completed += 1
		finally:
			self.monitor.stop()
			for pipeline in self.pipelines.values():
				if pipeline.mentor is not None:
					pipeline.mentor.close()
