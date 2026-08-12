"""Orchestrates the full WillowChess training lifecycle."""

import logging
import signal
import time
from pathlib import Path
from typing import Optional

import torch

from willowchess.config import WillowChessConfig
from willowchess.config.device import get_device_manager
from willowchess.environment.board import BoardEncoder, MoveEncoder
from willowchess.model.network import ChessNetwork
from willowchess.self_play.replay_buffer import ReplayBuffer
from willowchess.self_play.worker import SelfPlayWorker
from willowchess.training.trainer import Trainer
from willowchess.training.mentor import StockfishMentor
from willowchess.checkpoints.manager import CheckpointManager
from willowchess.evaluation.evaluator import ModelEvaluator

from willowchess.utils.affinity import set_cpu_affinity
from willowchess.training.monitor import TrainingMonitor

logger = logging.getLogger(__name__)

class TrainingPipeline:
    """Orchestrates the full self-play → training → evaluation → promotion cycle."""
    
    def __init__(
        self,
        config: WillowChessConfig,
        checkpoint_dir: Optional[str] = None,
        device: Optional[str] = None,
        cpu_pin: Optional[str] = None,
        verbose: bool = True,
    ):
        """Initialise the training pipeline.
        
        Args:
            config: Full configuration for WillowChess.
            checkpoint_dir: Override directory for checkpoints.
            device: Compute device ('cpu', 'cuda', 'auto', etc.).
            cpu_pin: CPU core pinning spec ('auto', '0-3', '0,1,2,3', None).
            verbose: Whether to display live terminal dashboard.
        """
        self.config = config
        
        # Apply CPU core pinning if specified or configured
        pin_spec = cpu_pin if cpu_pin is not None else getattr(config.training, "cpu_pin", None)
        self.pinned_cores = set_cpu_affinity(pin_spec) if pin_spec else []
        
        # Determine device
        device_spec = device if device is not None else getattr(config, "device", None)
        self.device_manager = get_device_manager(device_override=device_spec)
        
        self.board_encoder = BoardEncoder()
        self.move_encoder = MoveEncoder()
        
        # Determine checkpoint directory
        ckpt_dir = checkpoint_dir or getattr(config, 'checkpoint_dir', 'models')
        self.checkpoint_manager = CheckpointManager(Path(ckpt_dir))
        
        # Initialise networks
        self.champion_model = ChessNetwork(config.model).to(self.device_manager.device)
        self.challenger_model = ChessNetwork(config.model).to(self.device_manager.device)
        
        # Initialise components
        self.replay_buffer = ReplayBuffer(
            capacity=getattr(config.training, 'replay_buffer_size', 500_000),
            min_buffer_size=getattr(config.training, 'min_buffer_size', 2000),
            persist_dir=getattr(config, 'replay_buffer_dir', None)
        )
        
        self.trainer = Trainer(self.challenger_model, config.training, self.device_manager)
        self.mentor = StockfishMentor(config.mentor, self.board_encoder, self.move_encoder)
        self.evaluator = ModelEvaluator(
            config.evaluation, self.board_encoder, self.move_encoder, self.device_manager.device
        )
        self.self_play_worker = SelfPlayWorker(
            self.challenger_model, config.mcts, config.self_play,
            self.board_encoder, self.move_encoder, self.device_manager.device
        )
        
        self.verbose = verbose
        self.monitor = TrainingMonitor(verbose=verbose)
        self.monitor.set_hardware_info(
            device_name=self.device_manager.info.name,
            device_type=self.device_manager.info.backend,
            pinned_cores=self.pinned_cores,
        )

        self.generation = 1
        self._running = False
        
        # Try to resume
        resumed = self._try_resume()
        if not resumed:
            logger.info("Saving initial model checkpoint to models directory.")
            self._save_checkpoint(promoted=True)
        
    def _try_resume(self) -> bool:
        """Try to resume from latest checkpoint. Returns True if successful."""
        state = self.checkpoint_manager.load_latest()
        if not state:
            logger.info("No checkpoint found. Starting from generation 1.")
            return False
            
        logger.info("Resuming from checkpoint generation %d", state['generation'])
        self.generation = state['generation']
        model_state = state.get('model_state_dict', state.get('model_state'))
        if model_state is None:
            from willowchess.errors import CheckpointKeyError
            raise CheckpointKeyError(
                message="Checkpoint state dictionary lacks model parameters key.",
                code="ERR-CKP-004",
                details="Checkpoint dictionary contains neither 'model_state_dict' nor 'model_state'.",
                context={"available_keys": list(state.keys())},
                resolution="Ensure checkpoint was saved by CheckpointManager or contains valid state dict keys.",
            )
        self.champion_model.load_state_dict(model_state)
        self.challenger_model.load_state_dict(model_state)
        
        if 'trainer_state' in state:
            self.trainer.load_state(state['trainer_state'])
            
        self.replay_buffer.load()
        return True
        
    def _save_checkpoint(self, promoted: bool = False) -> None:
        """Save current state."""
        path = self.checkpoint_manager.save(
            model=self.challenger_model,
            optimiser=self.trainer.optimiser,
            generation=self.generation,
            training_stats={'generation': self.generation, 'time': time.time()},
            config=self.config.model,
            extra={'trainer_state': self.trainer.get_state()}
        )
        if promoted:
            self.checkpoint_manager.promote(self.generation)
        self.replay_buffer.save()
        
    def _handle_signal(self, signum, frame):
        """Handle SIGINT/SIGTERM for graceful shutdown."""
        logger.info('Received signal %d, stopping after current generation...', signum)
        self._running = False
        
    def run(self, num_generations: Optional[int] = None) -> None:
        """Run training. None = run indefinitely until stopped."""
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
            self.mentor.close()
            
        # Save final checkpoint if we were stopped via signal/graceful shutdown
        if self._running is False:
            logger.info("Graceful shutdown. Saving final checkpoint.")
            self._save_checkpoint()

    def run_generation(self) -> dict:
        """Single generation: self-play → train → evaluate → maybe promote."""
        start_time = time.time()
        logger.info("--- Generation %d ---", self.generation)
        
        num_games = getattr(self.config.training, 'games_per_generation', getattr(self.config.self_play, 'games_per_generation', 50))
        random_pos_ratio = getattr(self.config.self_play, 'random_position_ratio', 0.05)

        self.monitor.update_generation(self.generation, getattr(self, "_total_generations", None), num_games)
        
        # 1. Generate self-play games using champion model
        self.monitor.update_phase(f"Self-Play ({num_games} games)")
        logger.info("Generating self-play games...")
        
        self.self_play_worker.mcts.network = self.champion_model
        
        def _on_game_record(record):
            num_moves = getattr(record, 'num_moves', 0)
            self.monitor.record_game_completed(num_moves)

        records = self.self_play_worker.generate_games(
            num_games,
            random_position_ratio=random_pos_ratio,
            progress_callback=_on_game_record,
        )
        
        new_samples = 0
        for record in records:
            self.replay_buffer.add_game(record)
            new_samples += len(record.samples)
            
        self.monitor.stats.replay_buffer_size = self.replay_buffer.size
        self.monitor.stats.replay_buffer_capacity = self.replay_buffer.capacity

        # 3. Optionally generate mentor data
        if self.mentor.is_available():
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
        
        # 4. Train on replay buffer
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
            
        # 5. Evaluate against champion
        self.monitor.update_phase("Evaluating Challenger vs Champion")
        logger.info("Evaluating challenger against champion...")
        match_result = self.evaluator.evaluate_against_champion(
            self.challenger_model, self.champion_model
        )
        
        logger.info("Evaluation result: Win rate %.2f%% (W: %d, D: %d, L: %d)",
                    match_result.win_rate * 100, match_result.wins, 
                    match_result.draws, match_result.losses)
                    
        # 6. Promote if challenger wins
        promoted = self.evaluator.should_promote(match_result)
        self.monitor.update_eval_result(
            win_rate=match_result.win_rate,
            wins=match_result.wins,
            draws=match_result.draws,
            losses=match_result.losses,
            promoted=promoted,
        )
        if promoted:
            logger.info("Challenger promoted! Updating champion model.")
            self.champion_model.load_state_dict(self.challenger_model.state_dict())
            
        # 7. Checkpoint
        self.monitor.update_phase("Checkpointing")
        save_freq = getattr(self.config.training, 'checkpoint_interval', 100)
        if promoted or self.generation % save_freq == 0:
            self._save_checkpoint(promoted=promoted)
            
        duration = time.time() - start_time
        logger.info("Generation %d completed in %.2fs", self.generation, duration)
        
        return {
            'generation': self.generation,
            'self_play_games': num_games,
            'train_metrics': train_metrics,
            'train_stats': train_metrics,
            'win_rate': match_result.win_rate,
            'promoted': promoted,
            'duration': duration
        }
