"""Model utilities and architectural parameter summaries for AuroraChess."""

from __future__ import annotations
import torch
import torch.nn as nn
from aurorachess.config import ModelConfig
from aurorachess.model.network import ChessNetwork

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
	summary.append("=== AuroraChess Network Summary ===")
	summary.append(f"Architecture: {config.architecture}")
	summary.append(f"Position encoding: {model.POSITION_ENCODING}")
	summary.append(f"Transformer width: {config.num_channels}")
	summary.append(f"Transformer residual blocks: {config.num_blocks}")
	summary.append(f"Attention heads: {model.num_heads} (requested {config.num_heads})")
	summary.append(f"Feed-forward width: {config.ffn_hidden}")
	summary.append(f"Legacy input planes: {config.input_planes}")
	summary.append(f"Policy actions: {config.policy_output_size}")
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
