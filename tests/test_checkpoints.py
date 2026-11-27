"""Unit tests for AuroraChess checkpoint management."""

from __future__ import annotations
import torch
import pytest
import tempfile
from aurorachess.model import create_model
from aurorachess.config import ModelConfig
from aurorachess.checkpoints.manager import CheckpointManager
from aurorachess.errors import CheckpointError
from aurorachess.schema import CHECKPOINT_SCHEMA_VERSION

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
			extra={"variant": "standard"},
		)
		assert path.exists()
		checkpoint = manager.load(path)
		assert checkpoint["generation"] == 1
		assert checkpoint["checkpoint_schema"] == CHECKPOINT_SCHEMA_VERSION
		assert checkpoint["architecture"] == config.architecture
		assert checkpoint["position_encoding"] == config.position_encoding
		assert checkpoint["action_codec"] == config.action_codec
		assert checkpoint["value_semantics"] == config.value_semantics
		assert checkpoint["checkpoint_role"] == "candidate"
		assert checkpoint["parent_champion_generation"] is None
		assert len(checkpoint["model_digest"]) == 64
		assert checkpoint["model_config"]["num_blocks"] == 2
		assert "model_state_dict" in checkpoint
		latest = manager.load_latest()
		assert latest is not None
		assert latest["generation"] == 1
		manager.promote(1)
		best = manager.load_best()
		assert best is not None
		assert best["generation"] == 1
		assert best["checkpoint_role"] == "champion"

def test_checkpoint_loader_accepts_pytorch_version_metadata(tmp_path):
	"""Safe loading accepts legacy checkpoints storing PyTorch's version object."""
	path = tmp_path / "torch-version.pt"
	torch.save({"pytorch_version": torch.__version__}, path)
	checkpoint = CheckpointManager.load_weights_only(path)
	assert checkpoint["pytorch_version"] == torch.__version__

def test_checkpoint_rejects_unversioned_cnn_resume(tmp_path):
	"""Legacy residual weights are never silently reinterpreted as Transformer weights."""
	manager = CheckpointManager(tmp_path)
	with pytest.raises(CheckpointError) as error:
		manager.validate_for_model({"model_state_dict": {}}, ModelConfig())
	assert error.value.code == "ERR-CKP-006"
