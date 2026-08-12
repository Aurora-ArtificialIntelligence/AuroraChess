"""Tests for WillowChess configuration and data directory resolution."""

from __future__ import annotations
import os
from pathlib import Path
from willowchess.config import WillowChessConfig, get_data_dir

# -------------------------------------------------------------------------
# Configuration Test Suite
# -------------------------------------------------------------------------

def test_get_data_dir_default():
	"""Test get_data_dir without XDG_DATA_HOME set."""
	env = os.environ.copy()
	env.pop("XDG_DATA_HOME", None)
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

def test_root_config_yaml_load():
	"""Test loading configuration from the root config.yaml file."""
	config = WillowChessConfig.load()
	assert isinstance(config, WillowChessConfig)
	assert config.model.num_blocks > 0
	assert config.model.num_channels > 0
	assert config.model.input_planes > 0
	assert config.training.batch_size > 0

def test_yaml_save_and_load(tmp_path):
	"""Test saving to and loading from a custom YAML file."""
	config = WillowChessConfig()
	config.model.num_blocks = 12
	config.training.batch_size = 256
	yaml_path = tmp_path / "custom_config.yaml"
	config.save(yaml_path)
	assert yaml_path.exists()
	loaded_config = WillowChessConfig.load(yaml_path)
	assert loaded_config.model.num_blocks == 12
	assert loaded_config.training.batch_size == 256

def test_json_save_and_load(tmp_path):
	"""Test saving to and loading from a custom JSON file."""
	config = WillowChessConfig()
	config.model.num_blocks = 8
	json_path = tmp_path / "custom_config.json"
	config.save(json_path)
	assert json_path.exists()
	loaded_config = WillowChessConfig.load(json_path)
	assert loaded_config.model.num_blocks == 8

def test_load_nonexistent_file(tmp_path):
	"""Test loading a non-existent file falls back to default WillowChessConfig."""
	missing_path = tmp_path / "nonexistent.yaml"
	config = WillowChessConfig.load(missing_path)
	assert isinstance(config, WillowChessConfig)
	assert config.model.num_blocks == 10
