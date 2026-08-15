"""Unit tests for AuroraChess checkpoint management."""

from __future__ import annotations
import torch
import tempfile
from aurorachess.model import create_model
from aurorachess.config import ModelConfig
from aurorachess.checkpoints.manager import CheckpointManager

# -------------------------------------------------------------------------
# Checkpoint Manager Test Suite
# -------------------------------------------------------------------------

def test_checkpoint_save_and_load():
	"""Test saving, loading, and promoting model checkpoints."""
	with tempfile.TemporaryDirectory() as tmp_dir:
		manager = CheckpointManager(tmp_dir)
		config = ModelConfig(num_blocks=2, num_channels=32)
		model = create_model(config)
		optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
		path = manager.save(
			model=model,
			optimiser=optimiser,
			generation=1,
			training_stats={"loss": 0.5},
			config=config,
		)
		assert path.exists()
		checkpoint = manager.load(path)
		assert checkpoint["generation"] == 1
		assert checkpoint["model_config"]["num_blocks"] == 2
		assert "model_state_dict" in checkpoint
		latest = manager.load_latest()
		assert latest is not None
		assert latest["generation"] == 1
		manager.promote(1)
		best = manager.load_best()
		assert best is not None
		assert best["generation"] == 1
