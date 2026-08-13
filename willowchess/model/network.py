"""PyTorch dual-headed residual neural network architecture for WillowChess."""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from willowchess.config import ModelConfig
from willowchess.score import VALUE_SCALE_CENTIPAWNS

# -------------------------------------------------------------------------
# Residual Block Component
# -------------------------------------------------------------------------

class ResidualBlock(nn.Module):
	"""Residual block for the AlphaZero-style network."""

	def __init__(self, channels: int):
		"""Initialise a residual block."""
		super().__init__()
		self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
		self.bn1 = nn.BatchNorm2d(channels)
		self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
		self.bn2 = nn.BatchNorm2d(channels)
		self.residual_path = nn.Sequential(
			self.conv1,
			self.bn1,
			nn.ReLU(inplace=True),
			self.conv2,
			self.bn2
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		"""Forward pass of the residual block."""
		residual = x
		out = self.residual_path(x)
		out += residual
		return F.relu(out, inplace=True)

# -------------------------------------------------------------------------
# Policy Head Component
# -------------------------------------------------------------------------

class PolicyHead(nn.Module):
	"""Policy head to output move probabilities."""

	def __init__(self, config: ModelConfig):
		"""Initialise the policy head."""
		super().__init__()
		self.conv = nn.Conv2d(config.num_channels, config.policy_head_channels, 1, bias=False)
		self.bn = nn.BatchNorm2d(config.policy_head_channels)
		self.fc = nn.Linear(config.policy_head_channels * 64, config.policy_output_size)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		"""Forward pass of the policy head."""
		out = F.relu(self.bn(self.conv(x)), inplace=True)
		out = torch.flatten(out, 1)
		return self.fc(out)

# -------------------------------------------------------------------------
# Value Head Component
# -------------------------------------------------------------------------

class ValueHead(nn.Module):
	"""Value head to output a side-to-move centipawn evaluation."""

	def __init__(self, config: ModelConfig):
		"""Initialise the value head."""
		super().__init__()
		self.conv = nn.Conv2d(config.num_channels, config.value_head_channels, 1, bias=False)
		self.bn = nn.BatchNorm2d(config.value_head_channels)
		self.fc1 = nn.Linear(config.value_head_channels * 64, config.value_head_hidden)
		self.fc2 = nn.Linear(config.value_head_hidden, 1)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		"""Forward pass of the value head."""
		out = F.relu(self.bn(self.conv(x)), inplace=True)
		out = torch.flatten(out, 1)
		out = F.relu(self.fc1(out), inplace=True)
		return VALUE_SCALE_CENTIPAWNS * self.fc2(out)

# -------------------------------------------------------------------------
# Main Chess Network Architecture
# -------------------------------------------------------------------------

class ChessNetwork(nn.Module):
	"""Main neural network for WillowChess."""

	def __init__(self, config: ModelConfig):
		"""Initialise the chess network."""
		super().__init__()
		self.config = config
		self.conv_initial = nn.Conv2d(config.input_planes, config.num_channels, 3, padding=1, bias=False)
		self.bn_initial = nn.BatchNorm2d(config.num_channels)
		self.residual_tower = nn.Sequential(*[
			ResidualBlock(config.num_channels) for _ in range(config.num_blocks)
		])
		self.policy_head = PolicyHead(config)
		self.value_head = ValueHead(config)
		self._initialise_weights()

	def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
		"""Forward pass of the full network."""
		if x.ndim != 4 or x.shape[1] != self.config.input_planes or x.shape[2:] != (8, 8):
			from willowchess.errors import ModelError
			raise ModelError(
				message="Invalid input tensor shape passed to ChessNetwork.",
				code="ERR-MDL-001",
				details=(
					f"Expected tensor shape (batch, {self.config.input_planes}, 8, 8), "
					f"but received shape {tuple(x.shape)}."
				),
				context={"expected_shape": f"(*, {self.config.input_planes}, 8, 8)", "actual_shape": tuple(x.shape)},
				resolution="Encode positions with the BoardEncoder registered for this model's active variant.",
			)
		out = F.relu(self.bn_initial(self.conv_initial(x)), inplace=True)
		out = self.residual_tower(out)
		policy_logits = self.policy_head(out)
		value = self.value_head(out)
		return policy_logits, value.squeeze(-1)

	def _initialise_weights(self) -> None:
		"""Initialise weights for the network."""
		for m in self.modules():
			if isinstance(m, nn.Conv2d):
				nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
			elif isinstance(m, nn.BatchNorm2d):
				nn.init.constant_(m.weight, 1)
				nn.init.constant_(m.bias, 0)
			elif isinstance(m, nn.Linear):
				nn.init.xavier_normal_(m.weight)
				if m.bias is not None:
					nn.init.constant_(m.bias, 0)

	def count_parameters(self) -> int:
		"""Count total trainable parameters in the model."""
		return sum(p.numel() for p in self.parameters() if p.requires_grad)

	def get_config(self) -> ModelConfig:
		"""Get the model configuration."""
		return self.config
