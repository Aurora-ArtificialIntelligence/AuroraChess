"""Tests for WillowChess error handling, custom exception hierarchy, and error code system."""

import pytest
import torch
import chess

from willowchess.errors import (
    WillowChessError,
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
from willowchess.config import ModelConfig, MCTSConfig, TrainingConfig, DifficultyConfig, WillowChessConfig
from willowchess.environment.board import MoveEncoder, BoardEncoder
from willowchess.model.network import ChessNetwork
from willowchess.checkpoints.manager import CheckpointManager


def test_base_error_formatting():
    err = WillowChessError(
        message="Test failure message",
        code="ERR-TST-999",
        details="Verbose explanation of failure.",
        context={"param1": 123, "param2": "value"},
        resolution="Fix the test parameter.",
    )
    formatted = str(err)
    assert "[ERR-TST-999] WillowChessError: Test failure message" in formatted
    assert "Details: Verbose explanation of failure." in formatted
    assert "Context: param1=123, param2='value'" in formatted
    assert "Resolution: Fix the test parameter." in formatted


def test_exception_inheritance_backwards_compatibility():
    # Verify custom exceptions inherit from standard Python exceptions
    cfg_err = ConfigError("Bad config")
    assert isinstance(cfg_err, ValueError)
    assert isinstance(cfg_err, WillowChessError)

    ckp_not_found = CheckpointNotFoundError("Missing checkpoint")
    assert isinstance(ckp_not_found, FileNotFoundError)
    assert isinstance(ckp_not_found, CheckpointError)
    assert isinstance(ckp_not_found, WillowChessError)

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
    invalid_tensor = torch.randn((1, 10, 8, 8))  # expects 20 planes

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
