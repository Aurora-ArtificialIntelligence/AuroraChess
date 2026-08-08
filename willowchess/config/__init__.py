"""Configuration and device management for WillowChess."""

from willowchess.config.config import (
    DifficultyConfig,
    DistributedConfig,
    EvaluationConfig,
    MCTSConfig,
    MentorConfig,
    ModelConfig,
    SelfPlayConfig,
    TrainingConfig,
    WillowChessConfig,
)
from willowchess.config.device import DeviceManager, get_device_manager

__all__ = [
    "DifficultyConfig",
    "DistributedConfig",
    "EvaluationConfig",
    "MCTSConfig",
    "MentorConfig",
    "ModelConfig",
    "SelfPlayConfig",
    "TrainingConfig",
    "WillowChessConfig",
    "DeviceManager",
    "get_device_manager",
]
