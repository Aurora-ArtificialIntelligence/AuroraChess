"""Tests for AuroraChess error handling, custom exception hierarchy, and error code system."""

from __future__ import annotations
from aurorachess import rules as chess
import torch
import pytest
from aurorachess.checkpoints.manager import CheckpointManager
from aurorachess.environment.board import MoveEncoder, BoardEncoder
from aurorachess.model.network import ChessNetwork
from aurorachess.config import ModelConfig, MCTSConfig, TrainingConfig, DifficultyConfig, AuroraChessConfig
from aurorachess.errors import (
	AuroraChessError,
	ConfigError,
	DeviceError,
	BoardEnvironmentError,
	ModelError,
	MCTSError,
	ReplayBufferError,
	CheckpointError,
	CheckpointNotFoundError,
	CheckpointKeyError,
	TrainingError,
	InferenceError,
	EvaluationError,
	CLIError,
)

# -------------------------------------------------------------------------
# Error Handling Test Suite
# -------------------------------------------------------------------------

def test_base_error_formatting():
	err = AuroraChessError(
		message="Test failure message",
		code="ERR-TST-999",
		details="Verbose explanation of failure.",
		context={"param1": 123, "param2": "value"},
		resolution="Fix the test parameter.",
	)
	formatted = str(err)
	assert "[ERR-TST-999] AuroraChessError: Test failure message" in formatted
	assert "Details: Verbose explanation of failure." in formatted
	assert "Context: param1=123, param2='value'" in formatted
	assert "Resolution: Fix the test parameter." in formatted

def test_exception_inheritance_backwards_compatibility():
	cfg_err = ConfigError("Bad config")
	assert isinstance(cfg_err, ValueError)
	assert isinstance(cfg_err, AuroraChessError)
	ckp_not_found = CheckpointNotFoundError("Missing checkpoint")
	assert isinstance(ckp_not_found, FileNotFoundError)
	assert isinstance(ckp_not_found, CheckpointError)
	assert isinstance(ckp_not_found, AuroraChessError)
	ckp_key = CheckpointKeyError("Missing state dict key")
	assert isinstance(ckp_key, KeyError)
	assert isinstance(ckp_key, CheckpointError)
	board_err = BoardEnvironmentError("Bad move")
	assert isinstance(board_err, ValueError)
	dev_err = DeviceError("CUDA error")
	assert isinstance(dev_err, RuntimeError)

def test_config_validation_errors():
	with pytest.raises(ConfigError) as exc_info:
		ModelConfig(num_blocks=0)
	assert exc_info.value.code == "ERR-CFG-001"
	assert "ERR-CFG-001" in str(exc_info.value)
	with pytest.raises(ConfigError) as exc_info:
		MCTSConfig(depth=0)
	assert exc_info.value.code == "ERR-CFG-002"
	with pytest.raises(ConfigError) as exc_info:
		TrainingConfig(batch_size=-10)
	assert exc_info.value.code == "ERR-CFG-003"
	with pytest.raises(ConfigError) as exc_info:
		DifficultyConfig(skill_level=99)
	assert exc_info.value.code == "ERR-CFG-005"

def test_board_environment_errors():
	encoder = MoveEncoder()
	board = chess.Board()
	with pytest.raises(BoardEnvironmentError) as exc_info:
		encoder.decode(-1, board)
	assert exc_info.value.code == "ERR-ENV-002"
	with pytest.raises(BoardEnvironmentError) as exc_info:
		encoder.decode(99999, board)
	assert exc_info.value.code == "ERR-ENV-002"

def test_model_tensor_shape_error():
	model = ChessNetwork(ModelConfig())
	invalid_tensor = torch.randn((1, 10, 8, 8))
	with pytest.raises(ModelError) as exc_info:
		model(invalid_tensor)
	assert exc_info.value.code == "ERR-MDL-001"
	assert "actual_shape=(1, 10, 8, 8)" in str(exc_info.value)

def test_checkpoint_not_found_error(tmp_path):
	mgr = CheckpointManager(tmp_path)
	with pytest.raises(FileNotFoundError) as exc_info:
		mgr.promote(999)
	assert isinstance(exc_info.value, CheckpointNotFoundError)
	assert exc_info.value.code == "ERR-CKP-002"
