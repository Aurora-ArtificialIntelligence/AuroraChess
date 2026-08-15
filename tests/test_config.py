"""Tests for AuroraChess configuration and data directory resolution."""

from __future__ import annotations
import os
from pathlib import Path
from aurorachess.config import AuroraChessConfig, get_data_dir, initialise_data_directories
from aurorachess.variants import ModelStore, built_in_variants

# -------------------------------------------------------------------------
# Configuration Test Suite
# -------------------------------------------------------------------------

def test_get_data_dir_is_home_directory_location(monkeypatch, tmp_path):
	"""Test runtime data stays under the user's AuroraChess home directory."""
	monkeypatch.setenv("HOME", str(tmp_path))
	monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "other_data"))
	assert get_data_dir() == tmp_path / "AuroraChess"
	assert ModelStore().root == tmp_path / "AuroraChess" / "models"

def test_initialise_data_directories_creates_complete_layout(monkeypatch, tmp_path):
	"""Test startup initialisation creates every known runtime data directory."""
	monkeypatch.setenv("HOME", str(tmp_path))
	data_directory = initialise_data_directories()
	assert data_directory == tmp_path / "AuroraChess"
	for directory_name in ("human_games", "logs", "models", "models/custom", "replay_buffer"):
		assert (data_directory / directory_name).is_dir()
	model_store = ModelStore(data_directory / "models")
	for variant in built_in_variants():
		assert model_store.resolve(variant.name).path.is_dir()
		assert (data_directory / "replay_buffer" / variant.name).is_dir()

def test_aurorachess_config_data_paths():
	"""Test AuroraChessConfig default data directory paths."""
	config = AuroraChessConfig()
	base_data_dir = get_data_dir()
	assert Path(config.replay_buffer_dir) == base_data_dir / "replay_buffer"
	assert Path(config.human_games_dir) == base_data_dir / "human_games"
	assert Path(config.checkpoint_dir) == base_data_dir / "models"
	assert Path(config.log_dir) == base_data_dir / "logs"
	assert config.device == "cuda"

def test_aurorachess_config_threads_default():
	"""Test that compatibility worker and mentor thread counts default to CPU threads."""
	config = AuroraChessConfig()
	expected_threads = max(1, os.cpu_count() or 1)
	assert config.self_play.num_workers == expected_threads
	assert config.mentor.threads == expected_threads

def test_root_config_yaml_load():
	"""Test loading configuration from the root config.yaml file."""
	config = AuroraChessConfig.load()
	assert isinstance(config, AuroraChessConfig)
	assert config.model.num_blocks > 0
	assert config.model.num_channels > 0
	assert config.model.input_planes > 0
	assert config.training.batch_size > 0
	assert config.mcts.num_simulations == 64
	assert config.training.games_per_generation == 48
	assert config.evaluation.interval_generations == 10
	assert Path(config.checkpoint_dir).expanduser() == get_data_dir() / "models"
	assert Path(config.log_dir).expanduser() == get_data_dir() / "logs"

def test_yaml_save_and_load(tmp_path):
	"""Test saving to and loading from a custom YAML file."""
	config = AuroraChessConfig()
	config.model.num_blocks = 12
	config.training.batch_size = 256
	yaml_path = tmp_path / "custom_config.yaml"
	config.save(yaml_path)
	assert yaml_path.exists()
	loaded_config = AuroraChessConfig.load(yaml_path)
	assert loaded_config.model.num_blocks == 12
	assert loaded_config.training.batch_size == 256

def test_json_save_and_load(tmp_path):
	"""Test saving to and loading from a custom JSON file."""
	config = AuroraChessConfig()
	config.model.num_blocks = 8
	json_path = tmp_path / "custom_config.json"
	config.save(json_path)
	assert json_path.exists()
	loaded_config = AuroraChessConfig.load(json_path)
	assert loaded_config.model.num_blocks == 8

def test_load_nonexistent_file(tmp_path):
	"""Test loading a non-existent file falls back to default AuroraChessConfig."""
	missing_path = tmp_path / "nonexistent.yaml"
	config = AuroraChessConfig.load(missing_path)
	assert isinstance(config, AuroraChessConfig)
	assert config.model.num_blocks == 10
