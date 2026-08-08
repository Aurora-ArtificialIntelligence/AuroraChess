"""Unit tests for WillowChess checkpoint management."""

import tempfile
import torch
from willowchess.checkpoints.manager import CheckpointManager
from willowchess.config.config import ModelConfig
from willowchess.model import create_model


def test_checkpoint_save_and_load():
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
