"""Tests for WillowChess configuration and data directory resolution."""

import os
from pathlib import Path
from willowchess.config.config import WillowChessConfig, get_data_dir


def test_get_data_dir_default():
    """Test get_data_dir without XDG_DATA_HOME set."""
    env = os.environ.copy()
    env.pop("XDG_DATA_HOME", None)
    
    # Save current env
    old_xdg = os.environ.pop("XDG_DATA_HOME", None)
    try:
        expected = Path.home() / ".local" / "share" / "WillowChess"
        assert get_data_dir() == expected
    finally:
        if old_xdg is not None:
            os.environ["XDG_DATA_HOME"] = old_xdg


def test_get_data_dir_xdg(tmp_path):
    """Test get_data_dir with XDG_DATA_HOME set."""
    old_xdg = os.environ.get("XDG_DATA_HOME")
    os.environ["XDG_DATA_HOME"] = str(tmp_path)
    try:
        expected = tmp_path / "WillowChess"
        assert get_data_dir() == expected
    finally:
        if old_xdg is not None:
            os.environ["XDG_DATA_HOME"] = old_xdg
        else:
            os.environ.pop("XDG_DATA_HOME", None)


def test_willowchess_config_data_paths():
    """Test WillowChessConfig default data directory paths."""
    config = WillowChessConfig()
    base_data_dir = get_data_dir()
    
    assert Path(config.replay_buffer_dir) == base_data_dir / "replay_buffer"
    assert Path(config.human_games_dir) == base_data_dir / "human_games"


def test_willowchess_config_threads_default():
    """Test that self-play worker count and mentor thread count default to all available CPU threads."""
    config = WillowChessConfig()
    expected_threads = max(1, os.cpu_count() or 1)
    assert config.self_play.num_workers == expected_threads
    assert config.mentor.threads == expected_threads
