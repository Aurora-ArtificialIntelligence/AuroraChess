"""
Self-play module for WillowChess.

This module provides the core components for generating self-play games
and maintaining the replay buffer for training the neural network.
"""

from willowchess.self_play.worker import SelfPlayWorker, GameRecord, TrainingSample
from willowchess.self_play.replay_buffer import ReplayBuffer

__all__ = [
    "SelfPlayWorker",
    "GameRecord",
    "TrainingSample",
    "ReplayBuffer",
]
