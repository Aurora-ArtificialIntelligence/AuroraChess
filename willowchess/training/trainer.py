"""Trainer for the WillowChess network using AlphaZero loss function."""

from __future__ import annotations
import torch
import torch.nn.functional as F
import logging
from typing import Optional, Any
from willowchess.config import TrainingConfig
from willowchess.model.network import ChessNetwork
from willowchess.config.device import DeviceManager
from willowchess.score import centipawns_to_value_tensor
from willowchess.self_play.replay_buffer import ReplayBuffer
from willowchess.logging import log_event

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Trainer Subsystem
# -------------------------------------------------------------------------

class Trainer:
	"""Handles neural network training with the AlphaZero loss function."""

	def __init__(self, model: ChessNetwork, training_config: TrainingConfig,
				 device_manager: DeviceManager):
		"""Initialise the trainer."""
		self.device = device_manager.device
		self.model = model.to(self.device)
		self.config = training_config
		self.optimiser = torch.optim.AdamW(
			self.model.parameters(),
			lr=training_config.learning_rate,
			weight_decay=training_config.weight_decay
		)
		self.scheduler = self._create_scheduler()
		use_amp = training_config.use_amp
		if use_amp is None:
			use_amp = device_manager.get_amp_enabled()
		self.use_amp = use_amp
		self.scaler = torch.amp.GradScaler('cuda', enabled=use_amp and self.device.type == 'cuda')
		self.global_step = 0
		self.policy_loss_weight = getattr(self.config, 'policy_loss_weight', 1.0)
		self.value_loss_weight = getattr(self.config, 'value_loss_weight', 1.0)
		self.max_grad_norm = getattr(self.config, 'max_grad_norm', 1.0)

	def _create_scheduler(self) -> torch.optim.lr_scheduler.LRScheduler:
		"""Create the learning rate scheduler."""
		schedule = getattr(self.config, 'lr_schedule', 'constant').lower()
		if schedule == 'constant':
			return torch.optim.lr_scheduler.LambdaLR(self.optimiser, lr_lambda=lambda _: 1.0)
		if schedule == 'cosine':
			return torch.optim.lr_scheduler.CosineAnnealingLR(
				self.optimiser, T_max=self.config.lr_cosine_t_max
			)
		if schedule == 'step':
			return torch.optim.lr_scheduler.MultiStepLR(
				self.optimiser,
				milestones=self.config.lr_step_milestones,
				gamma=self.config.lr_step_gamma,
			)
		from willowchess.errors import ConfigError
		raise ConfigError(
			message="Unsupported learning rate schedule in TrainingConfig.",
			code="ERR-CFG-003",
			details=f"Received lr_schedule={schedule!r}.",
			context={"lr_schedule": schedule},
			resolution="Use one of: cosine, step, or constant.",
		)

	def train_step(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], sync_metrics: bool = True) -> dict[str, Any]:
		"""Single gradient update step."""
		boards, policy_targets, value_targets = batch
		boards = boards.to(self.device, non_blocking=True)
		policy_targets = policy_targets.to(self.device, non_blocking=True)
		value_targets = value_targets.to(self.device, non_blocking=True)
		self.optimiser.zero_grad(set_to_none=True)
		device_type = 'cuda' if self.device.type == 'cuda' else 'cpu'
		with torch.amp.autocast(device_type=device_type, enabled=self.use_amp):
			policy_logits, value = self.model(boards)
			log_probs = F.log_softmax(policy_logits, dim=1)
			policy_loss = -torch.sum(policy_targets * log_probs) / boards.size(0)
			value = value.view(-1)
			value_loss = F.mse_loss(
				centipawns_to_value_tensor(value),
				centipawns_to_value_tensor(value_targets),
			)
			total_loss = (self.policy_loss_weight * policy_loss + self.value_loss_weight * value_loss)
		self.scaler.scale(total_loss).backward()
		self.scaler.unscale_(self.optimiser)
		torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
		self.scaler.step(self.optimiser)
		self.scaler.update()
		self.scheduler.step()
		self.global_step += 1
		if sync_metrics:
			metrics: dict[str, Any] = {
				'total_loss': total_loss.item(),
				'policy_loss': policy_loss.item(),
				'value_loss': value_loss.item(),
				'learning_rate': self.optimiser.param_groups[0]['lr'],
			}
			log_event(
				logger,
				logging.DEBUG,
				"training.step_completed",
				"Completed neural network training step.",
				global_step=self.global_step,
				batch_size=boards.size(0),
				device=str(self.device),
				metrics=metrics,
			)
			return metrics
		else:
			log_event(
				logger,
				logging.DEBUG,
				"training.step_completed",
				"Completed neural network training step; metrics remain on the training device.",
				global_step=self.global_step,
				batch_size=boards.size(0),
				device=str(self.device),
				metrics_synchronised=False,
			)
			return {
				'total_loss': total_loss.detach(),
				'policy_loss': policy_loss.detach(),
				'value_loss': value_loss.detach(),
			}

	def train_on_buffer(self, replay_buffer: ReplayBuffer, num_steps: Optional[int] = None) -> dict[str, float]:
		"""Run multiple training steps on the replay buffer."""
		self.model.train()
		steps = num_steps if num_steps is not None else getattr(
			self.config, 'training_steps_per_generation', getattr(self.config, 'training_steps', 100)
		)
		batch_size = getattr(self.config, 'batch_size', 256)
		if replay_buffer.size == 0:
			log_event(logger, logging.WARNING, "training.buffer_empty", "Skipped training because replay buffer is empty.")
			return {'total_loss': 0.0, 'policy_loss': 0.0, 'value_loss': 0.0}
		log_event(
			logger,
			logging.INFO,
			"training.buffer_started",
			"Starting replay-buffer training pass.",
			global_step=self.global_step,
			replay_buffer_size=replay_buffer.size,
			steps=steps,
			batch_size=batch_size,
		)
		total_loss_sum = torch.zeros((), device=self.device)
		policy_loss_sum = torch.zeros((), device=self.device)
		value_loss_sum = torch.zeros((), device=self.device)
		for _ in range(steps):
			batch = replay_buffer.sample(batch_size)
			step_metrics = self.train_step(batch, sync_metrics=False)
			total_loss_sum += step_metrics['total_loss']
			policy_loss_sum += step_metrics['policy_loss']
			value_loss_sum += step_metrics['value_loss']
		divisor = max(1, steps)
		metrics = {
			'total_loss': (total_loss_sum / divisor).item(),
			'policy_loss': (policy_loss_sum / divisor).item(),
			'value_loss': (value_loss_sum / divisor).item()
		}
		log_event(
			logger,
			logging.INFO,
			"training.buffer_completed",
			"Completed replay-buffer training pass.",
			global_step=self.global_step,
			steps=steps,
			metrics=metrics,
		)
		return metrics

	def train_on_human_game(self, samples: list[Any]) -> dict[str, float]:
		"""Train on samples from a human game (immediate update)."""
		self.model.train()
		if not samples:
			return {'total_loss': 0.0, 'policy_loss': 0.0, 'value_loss': 0.0}
		boards = torch.stack([s.board_tensor for s in samples])
		policies = torch.stack([s.policy_target for s in samples])
		values = torch.tensor([s.value_target for s in samples], dtype=torch.float32)
		return self.train_step((boards, policies, values))

	def get_state(self) -> dict[str, Any]:
		"""Get trainer state for checkpointing."""
		return {
			'global_step': self.global_step,
			'model_state': self.model.state_dict(),
			'optimiser_state': self.optimiser.state_dict(),
			'scheduler_state': self.scheduler.state_dict(),
			'scaler_state': self.scaler.state_dict() if self.use_amp else None
		}

	def load_state(self, state: dict[str, Any]) -> None:
		"""Restore trainer state from checkpoint."""
		self.global_step = state.get('global_step', 0)
		if 'model_state' in state:
			self.model.load_state_dict(state['model_state'])
		if 'optimiser_state' in state:
			self.optimiser.load_state_dict(state['optimiser_state'])
		if 'scheduler_state' in state:
			self.scheduler.load_state_dict(state['scheduler_state'])
		if 'scaler_state' in state and self.use_amp and state['scaler_state'] is not None:
			self.scaler.load_state_dict(state['scaler_state'])
