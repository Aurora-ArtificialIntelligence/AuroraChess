"""WillowChess — An AlphaZero-style chess engine that learns through self-play."""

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
    DistributedError,
    CLIError,
)

__version__ = "0.1.0"
__author__ = "Willow"

__all__ = [
    "WillowChessError",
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
