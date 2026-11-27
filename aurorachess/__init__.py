"""AuroraChess is an AlphaZero-style chess engine that learns through self-play."""

from __future__ import annotations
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
    DistributedError,
    CLIError,
)

__version__ = "0.1.0"
__author__ = "Aurora AI"

__all__ = [
    "AuroraChessError",
    "ConfigError",
    "DeviceError",
    "BoardEnvironmentError",
    "ModelError",
    "MCTSError",
    "ReplayBufferError",
    "CheckpointError",
    "CheckpointNotFoundError",
    "CheckpointKeyError",
    "TrainingError",
    "InferenceError",
    "EvaluationError",
    "DistributedError",
    "CLIError",
]
