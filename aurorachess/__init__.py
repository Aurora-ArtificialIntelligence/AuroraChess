"""AuroraChess — An AlphaZero-style chess engine that learns through self-play."""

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
__author__ = "Aurora"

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
