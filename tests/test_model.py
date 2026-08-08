"""Unit tests for WillowChess neural network model."""

import pytest
import torch
from willowchess.config.config import ModelConfig
from willowchess.model import create_model
from willowchess.model.network import ChessNetwork
from willowchess.model.utils import count_parameters, model_summary


def test_chess_network_forward_shape():
    config = ModelConfig(num_blocks=2, num_channels=32, input_planes=20, policy_output_size=4672)
    model = ChessNetwork(config)
    x = torch.randn(4, 20, 8, 8)
    policy_logits, value = model(x)

    assert policy_logits.shape == (4, 4672)
    assert value.shape == (4,)
    assert torch.all(value >= -1.0) and torch.all(value <= 1.0)


def test_parameter_counting():
    config = ModelConfig(num_blocks=4, num_channels=64)
    model = create_model(config)
    counts = count_parameters(model)
    assert counts["total"] > 0
    assert counts["trainable"] == counts["total"]

    summary = model_summary(model)
    assert "residual blocks" in summary.lower()
    assert "parameters" in summary.lower()
