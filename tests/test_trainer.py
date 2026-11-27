"""Unit tests for AuroraChess trainer and human game processing."""

from __future__ import annotations
import io
import torch
from aurorachess import rules as chess
import pytest
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, MultiStepLR
from aurorachess.model import create_model
from aurorachess.training.trainer import Trainer
from aurorachess.config.device import DeviceManager
from aurorachess.config import ModelConfig, TrainingConfig
from aurorachess.training.human_games import HumanGameProcessor
from aurorachess.environment.board import BoardEncoder, MoveEncoder

# -------------------------------------------------------------------------
# Trainer Test Suite
# -------------------------------------------------------------------------

def test_trainer_train_step():
	model_config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(model_config)
	training_config = TrainingConfig(batch_size=2)
	device_manager = DeviceManager("cpu")
	trainer = Trainer(model, training_config, device_manager)
	assert trainer.amp_dtype == torch.float32
	assert not trainer.use_amp
	boards = torch.randn(2, 20, 8, 8)
	policies = torch.zeros(2, MoveEncoder.POLICY_SIZE)
	policies[:, 0] = 1.0
	values = torch.tensor([100.0, -100.0])
	stats = trainer.train_step((boards, policies, values))
	assert "total_loss" in stats
	assert "policy_loss" in stats
	assert "value_loss" in stats
	assert stats["total_loss"] >= 0.0

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this device-placement test")
def test_trainer_moves_cpu_model_to_cuda_before_human_game_training():
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	processor = HumanGameProcessor(BoardEncoder(), MoveEncoder())
	samples = processor.pgn_string_to_training_data("""[Result "1-0"]

1. e4 e5 1-0""")
	trainer = Trainer(model, TrainingConfig(batch_size=2), DeviceManager("cuda"))
	metrics = trainer.train_on_human_game(samples)
	assert next(model.parameters()).device.type == "cuda"
	assert metrics["total_loss"] >= 0.0

def test_trainer_uses_configured_learning_rate_schedule():
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	device_manager = DeviceManager("cpu")
	assert isinstance(Trainer(model, TrainingConfig(lr_schedule="cosine"), device_manager).scheduler, CosineAnnealingLR)
	assert isinstance(Trainer(model, TrainingConfig(lr_schedule="step"), device_manager).scheduler, MultiStepLR)
	assert isinstance(Trainer(model, TrainingConfig(lr_schedule="constant"), device_manager).scheduler, LambdaLR)

def test_human_game_processor():
	board_encoder = BoardEncoder()
	move_encoder = MoveEncoder()
	processor = HumanGameProcessor(board_encoder, move_encoder)
	pgn_text = """[Event "Test"]
[Site "Local"]
[Date "2026.01.01"]
[Round "1"]
[White "Player1"]
[Black "Player2"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 1-0"""
	samples = processor.pgn_string_to_training_data(pgn_text)
	assert len(samples) == 4
	for sample in samples:
		assert sample.board_tensor.shape == (20, 8, 8)
		assert sample.policy_target.shape == (MoveEncoder.POLICY_SIZE,)
		assert sample.value_target in (-1.0, 1.0)
