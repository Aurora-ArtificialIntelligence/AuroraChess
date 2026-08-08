"""Trainer for the WillowChess network."""

from typing import Optional, Any
import torch
import torch.nn.functional as F

from willowchess.config.config import TrainingConfig
from willowchess.model.network import ChessNetwork
from willowchess.config.device import DeviceManager
from willowchess.self_play.replay_buffer import ReplayBuffer

class Trainer:
    """Handles neural network training with the AlphaZero loss function."""
    
    def __init__(self, model: ChessNetwork, training_config: TrainingConfig,
                 device_manager: DeviceManager):
        """Initialise the trainer.
        
        Args:
            model: The neural network to train.
            training_config: Configuration for training.
            device_manager: Hardware device manager.
        """
        self.model = model
        self.config = training_config
        self.device = device_manager.device
        
        # Optimiser: AdamW with weight decay
        self.optimiser = torch.optim.AdamW(
            model.parameters(),
            lr=training_config.learning_rate,
            weight_decay=training_config.weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = self._create_scheduler()
        
        # Mixed precision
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
        return torch.optim.lr_scheduler.StepLR(
            self.optimiser,
            step_size=self.config.lr_decay_steps if hasattr(self.config, 'lr_decay_steps') else 10000,
            gamma=0.1
        )
    
    def train_step(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], sync_metrics: bool = True) -> dict[str, Any]:
        """Single gradient update step.
        
        Args:
            batch: Tuple of (boards, policy_targets, value_targets) tensors.
            sync_metrics: Whether to synchronize CUDA stream and return Python floats via .item().
                Setting False returns detached GPU tensors to avoid CPU-GPU synchronization stalls.
        
        Returns:
            Dictionary with 'total_loss', 'policy_loss', 'value_loss'.
        """
        boards, policy_targets, value_targets = batch
        boards = boards.to(self.device, non_blocking=True)
        policy_targets = policy_targets.to(self.device, non_blocking=True)
        value_targets = value_targets.to(self.device, non_blocking=True)
        
        self.optimiser.zero_grad(set_to_none=True)
        
        device_type = 'cuda' if self.device.type == 'cuda' else 'cpu'
        with torch.amp.autocast(device_type=device_type, enabled=self.use_amp):
            policy_logits, value = self.model(boards)
            
            # Policy loss: cross-entropy with soft targets
            log_probs = F.log_softmax(policy_logits, dim=1)
            policy_loss = -torch.sum(policy_targets * log_probs) / boards.size(0)
            
            # Value loss: MSE
            value = value.view(-1)
            value_loss = F.mse_loss(value, value_targets)
            
            total_loss = (self.policy_loss_weight * policy_loss + self.value_loss_weight * value_loss)
            
        self.scaler.scale(total_loss).backward()
        self.scaler.unscale_(self.optimiser)
        
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        
        self.scaler.step(self.optimiser)
        self.scaler.update()
        
        self.scheduler.step()
        self.global_step += 1
        
        if sync_metrics:
            return {
                'total_loss': total_loss.item(),
                'policy_loss': policy_loss.item(),
                'value_loss': value_loss.item(),
            }
        else:
            return {
                'total_loss': total_loss.detach(),
                'policy_loss': policy_loss.detach(),
                'value_loss': value_loss.detach(),
            }
    
    def train_on_buffer(self, replay_buffer: ReplayBuffer, num_steps: Optional[int] = None) -> dict[str, float]:
        """Run multiple training steps on the replay buffer.
        
        Args:
            replay_buffer: The replay buffer to sample from.
            num_steps: Optional number of steps to run. Uses config.training_steps_per_generation if None.
            
        Returns:
            Dictionary with averaged metrics over the steps.
        """
        self.model.train()
        steps = num_steps if num_steps is not None else getattr(
            self.config, 'training_steps_per_generation', getattr(self.config, 'training_steps', 100)
        )
        batch_size = getattr(self.config, 'batch_size', 256)
        
        if replay_buffer.size == 0:
            return {'total_loss': 0.0, 'policy_loss': 0.0, 'value_loss': 0.0}
            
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
        return {
            'total_loss': (total_loss_sum / divisor).item(),
            'policy_loss': (policy_loss_sum / divisor).item(),
            'value_loss': (value_loss_sum / divisor).item()
        }
    
    def train_on_human_game(self, samples: list[Any]) -> dict[str, float]:
        """Train on samples from a human game (immediate update).
        
        Args:
            samples: List of TrainingSample objects.
            
        Returns:
            Dictionary of metrics from the training step.
        """
        self.model.train()
        if not samples:
            return {'total_loss': 0.0, 'policy_loss': 0.0, 'value_loss': 0.0}
            
        boards = torch.stack([s.board_tensor for s in samples])
        policies = torch.stack([s.policy_target for s in samples])
        values = torch.tensor([s.value_target for s in samples], dtype=torch.float32)
        
        return self.train_step((boards, policies, values))
    
    def get_state(self) -> dict[str, Any]:
        """Get trainer state for checkpointing.
        
        Returns:
            Dictionary containing model, optimiser, and scheduler states.
        """
        return {
            'global_step': self.global_step,
            'model_state': self.model.state_dict(),
            'optimiser_state': self.optimiser.state_dict(),
            'scheduler_state': self.scheduler.state_dict(),
            'scaler_state': self.scaler.state_dict() if self.use_amp else None
        }
    
    def load_state(self, state: dict[str, Any]) -> None:
        """Restore trainer state from checkpoint.
        
        Args:
            state: Dictionary containing the trainer state.
        """
        self.global_step = state.get('global_step', 0)
        if 'model_state' in state:
            self.model.load_state_dict(state['model_state'])
        if 'optimiser_state' in state:
            self.optimiser.load_state_dict(state['optimiser_state'])
        if 'scheduler_state' in state:
            self.scheduler.load_state_dict(state['scheduler_state'])
        if 'scaler_state' in state and self.use_amp and state['scaler_state'] is not None:
            self.scaler.load_state_dict(state['scaler_state'])
