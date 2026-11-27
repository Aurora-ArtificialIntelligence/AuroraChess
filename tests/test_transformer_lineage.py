"""Focused lineage and fail-closed position-contract tests."""

from __future__ import annotations
import json
from aurorachess import rules as chess
import torch
import pytest
from aurorachess.errors import BoardEnvironmentError, CheckpointError
from aurorachess.model import create_model
from aurorachess.config import AuroraChessConfig, ModelConfig
from aurorachess.training.pipeline import TrainingPipeline
from aurorachess.checkpoints.manager import CheckpointManager
from aurorachess.environment.encoding import PositionEncoder, VARIANT_IDS

# -------------------------------------------------------------------------
# Checkpoint Lineage Contracts
# -------------------------------------------------------------------------

def _model_config() -> ModelConfig:
	"""Return a small Transformer configuration for checkpoint tests."""
	return ModelConfig(
		num_blocks=1,
		num_channels=8,
		num_heads=2,
		ffn_hidden=16,
		value_head_hidden=8,
	)

def _pipeline_config(tmp_path) -> AuroraChessConfig:
	"""Return a small isolated pipeline configuration."""
	config = AuroraChessConfig()
	config.model = _model_config()
	config.mentor.enabled = False
	config.replay_buffer_dir = str(tmp_path / "replay")
	return config

def test_candidate_save_cannot_mutate_promoted_best_and_lineage_records_digests(tmp_path):
	"""Candidate and champion artefacts remain distinct even within one generation."""
	manager = CheckpointManager(tmp_path)
	config = _model_config()
	model = create_model(config)
	optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
	initial_path = manager.save(
		model, optimiser, 1, {}, config,
		extra={"variant": "standard"},
		checkpoint_role="champion",
	)
	manager.promote(initial_path)
	initial_best_path = (tmp_path / "best.pt").resolve()
	initial_best = manager.load_best()
	assert initial_best is not None
	initial_digest = initial_best["model_digest"]
	with torch.no_grad():
		next(model.parameters()).add_(1.0)
	candidate_path = manager.save(
		model, optimiser, 1, {}, config,
		extra={"variant": "standard"},
		checkpoint_role="candidate",
		parent_champion_generation=1,
	)
	assert candidate_path.name.startswith("candidate_000001_")
	assert (tmp_path / "best.pt").resolve() == initial_best_path
	assert manager.load_best()["model_digest"] == initial_digest
	candidate = manager.load_latest()
	assert candidate is not None
	assert candidate["checkpoint_role"] == "candidate"
	assert candidate["parent_champion_generation"] == 1
	assert candidate["model_digest"] != initial_digest
	champion_path = manager.promote(candidate_path)
	assert champion_path.name.startswith("champion_000001_")
	assert manager.load_best()["model_digest"] == candidate["model_digest"]
	metadata = json.loads((tmp_path / "metadata.json").read_text())
	assert metadata["best_model_digest"] == candidate["model_digest"]
	assert {entry["role"] for entry in metadata["lineage"]} == {"candidate", "champion"}
	assert all(
		"checkpoint_role" in entry and "parent_champion_generation" in entry and "model_digest" in entry
		for entry in metadata["lineage"]
	)

def test_current_checkpoint_requires_exact_variant_and_digest_metadata(tmp_path):
	"""Current schema cannot cross-load when variant or digest identity is absent."""
	manager = CheckpointManager(tmp_path)
	config = _model_config()
	model = create_model(config)
	optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
	with pytest.raises(CheckpointError) as save_error:
		manager.save(model, optimiser, 1, {}, config)
	assert save_error.value.code == "ERR-CKP-006"
	path = manager.save(model, optimiser, 1, {}, config, extra={"variant": "standard"})
	checkpoint = manager.load(path)
	checkpoint["extra"].pop("variant")
	with pytest.raises(CheckpointError) as variant_error:
		manager.validate_for_model(checkpoint, config, "atomic")
	assert variant_error.value.code == "ERR-CKP-006"
	checkpoint["extra"]["variant"] = "standard"
	checkpoint["model_digest"] = "0" * 64
	with pytest.raises(CheckpointError) as digest_error:
		manager.validate_for_model(checkpoint, config, "standard")
	assert digest_error.value.code == "ERR-CKP-006"

def test_pipeline_restart_keeps_unpromoted_candidate_out_of_self_play_champion(tmp_path):
	"""Restart restores best for self-play and latest only for continued optimisation."""
	config = _pipeline_config(tmp_path)
	pipeline = TrainingPipeline(config, checkpoint_dir=str(tmp_path / "models"), device="cpu", verbose=False)
	assert CheckpointManager.model_digest(pipeline.champion_model) == CheckpointManager.model_digest(pipeline.challenger_model)
	champion_digest = CheckpointManager.model_digest(pipeline.champion_model)
	with torch.no_grad():
		next(pipeline.challenger_model.parameters()).add_(0.5)
	candidate_digest = CheckpointManager.model_digest(pipeline.challenger_model)
	pipeline._save_checkpoint(promoted=False)
	assert candidate_digest != champion_digest
	assert pipeline.checkpoint_manager.load_best()["model_digest"] == champion_digest
	resumed = TrainingPipeline(config, checkpoint_dir=str(tmp_path / "models"), device="cpu", verbose=False)
	assert CheckpointManager.model_digest(resumed.champion_model) == champion_digest
	assert CheckpointManager.model_digest(resumed.challenger_model) == candidate_digest
	assert resumed.self_play_worker is not None
	assert resumed.self_play_worker.mcts.network is resumed.champion_model
	assert CheckpointManager.model_digest(resumed.self_play_worker.mcts.network) == champion_digest

# -------------------------------------------------------------------------
# Stable Variant and Board Contracts
# -------------------------------------------------------------------------

def test_variant_token_ids_are_explicit_and_stable():
	"""Persisted variant token meanings do not depend on registry order."""
	assert VARIANT_IDS == {
		"standard": 0,
		"chess960": 1,
		"antichess": 2,
		"atomic": 3,
		"crazyhouse": 4,
		"three-check": 5,
		"king-of-the-hill": 6,
		"racing-kings": 7,
	}

@pytest.mark.parametrize(
	("encoder_variant", "board"),
	(
		("standard", chess.variant.AtomicBoard()),
		("standard", chess.Board(chess960=True)),
		("chess960", chess.Board()),
		("crazyhouse", chess.Board()),
		("three-check", chess.variant.CrazyhouseBoard()),
	),
)
def test_position_encoder_rejects_board_rules_mismatch(encoder_variant, board):
	"""Variant tokens cannot be attached to a board governed by different rules."""
	with pytest.raises(BoardEnvironmentError) as error:
		PositionEncoder(encoder_variant).encode(board)
	assert error.value.code == "ERR-ENV-001"

@pytest.mark.parametrize("variant", tuple(VARIANT_IDS))
def test_position_encoder_accepts_each_matching_variant_board(variant):
	"""Every registered board factory satisfies its encoder's fail-closed contract."""
	encoder = PositionEncoder(variant)
	encoded = encoder.encode(encoder.variant.create_board())
	assert encoded.variant_id == VARIANT_IDS[variant]
