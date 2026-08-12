"""Model utilities and architectural parameter summaries for WillowChess."""

from __future__ import annotations
import torch
import torch.nn as nn
from willowchess.config import ModelConfig
from willowchess.model.network import ChessNetwork

# -------------------------------------------------------------------------
# Parameter Counting & Summarisation
# -------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> dict[str, int]:
	"""Count total and trainable parameters in the model."""
	total = 0
	trainable = 0
	for p in model.parameters():
		numel = p.numel()
		total += numel
		if p.requires_grad:
			trainable += numel
	return {'total': total, 'trainable': trainable}

def model_summary(model: ChessNetwork) -> str:
	"""Generate a human-readable model summary."""
	config = model.get_config()
	params = count_parameters(model)
	summary = []
	summary.append("=== WillowChess Network Summary ===")
	summary.append(f"Input planes: {config.input_planes}")
	summary.append(f"Channels: {config.num_channels}")
	summary.append(f"Residual blocks: {config.num_blocks}")
	summary.append(f"Policy head channels: {config.policy_head_channels}")
	summary.append(f"Value head channels: {config.value_head_channels}")
	summary.append(f"Value head hidden: {config.value_head_hidden}")
	summary.append("-----------------------------------")
	summary.append(f"Total parameters: {params['total']:,}")
	summary.append(f"Trainable parameters: {params['trainable']:,}")
	summary.append("===================================")
	return "\n".join(summary)

# -------------------------------------------------------------------------
# Factory Function
# -------------------------------------------------------------------------

def create_model(config: ModelConfig, device: torch.device = torch.device('cpu')) -> ChessNetwork:
	"""Create a new ChessNetwork from config and move to device."""
	model = ChessNetwork(config)
	model.to(device)
	return model
