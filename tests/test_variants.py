"""Tests for registry-driven AuroraChess variant support."""

from __future__ import annotations
from aurorachess import rules as chess
import torch
import pytest
from aurorachess.variants import ModelStore, built_in_variants, choose_training_variant, get_variant
from aurorachess.environment.board import BoardEncoder, MoveEncoder
from aurorachess.environment.encoding import EncodedPosition, PositionEncoder
from aurorachess.training.monitor import TrainingMonitor
from aurorachess.config import AuroraChessConfig
from aurorachess.training.pipeline import TrainingPipeline
from aurorachess.config import MCTSConfig, ModelConfig, SelfPlayConfig
from aurorachess.model.network import ChessNetwork
from aurorachess.self_play.worker import SelfPlayWorker
from aurorachess.mcts.search import MCTS

# -------------------------------------------------------------------------
# Variant Registry and Storage Tests
# -------------------------------------------------------------------------

def test_variant_registry_resolves_aliases_and_legal_initial_boards():
	"""Every built-in variant resolves aliases and constructs its own board class."""
	assert get_variant("Fischer Random").name == "chess960"
	assert get_variant("3check").name == "three-check"
	assert get_variant("KOTH").name == "king-of-the-hill"
	for variant in built_in_variants():
		board = variant.create_board()
		assert not board.is_game_over()
		assert list(board.legal_moves)
	assert get_variant("racing-kings").create_board().board_fen() == "8/8/8/8/8/8/krbnNBRK/qrbnNBRQ"

def test_model_store_uses_builtins_before_custom_models(tmp_path):
	"""Built-in names always use their isolated registry-defined directories."""
	store = ModelStore(tmp_path)
	assert store.resolve().path == tmp_path / "standard"
	assert store.resolve("three check").path == tmp_path / "variants" / "three-check"
	custom = store.resolve("practice", create=True)
	assert custom.is_custom
	assert custom.path == tmp_path / "custom" / "practice"
	with pytest.raises(ValueError):
		store.resolve("missing-custom")
	with pytest.raises(ValueError):
		store.resolve("../../outside", create=True)

def test_all_training_sampler_uses_central_descending_weights(monkeypatch):
	"""The all scheduler exposes its prioritised weights in one registry call."""
	captured = {}
	def pick(population, weights, k):
		captured["names"] = [variant.name for variant in population]
		captured["weights"] = weights
		return [population[0]]
	monkeypatch.setattr("aurorachess.variants.random.choices", pick)
	assert choose_training_variant().name == "standard"
	assert captured["names"] == [variant.name for variant in built_in_variants()]
	assert captured["weights"] == sorted(captured["weights"], reverse=True)
	assert captured["weights"][0] > sum(captured["weights"][1:])

def test_dashboard_tracks_current_generation_variant():
	"""The dashboard state stores the model currently being trained."""
	monitor = TrainingMonitor(verbose=False)
	monitor.update_generation(7, 20, 12, "crazyhouse")
	assert monitor.stats.generation == 7
	assert monitor.stats.variant == "crazyhouse"

def test_fairy_variant_uses_its_own_model_shape_and_evaluation(tmp_path):
	"""Fairy training isolates its model shape and keeps model-versus-model evaluation."""
	config = AuroraChessConfig()
	config.model.num_blocks = 1
	config.model.num_channels = 8
	config.replay_buffer_dir = str(tmp_path / "buffer")
	pipeline = TrainingPipeline(config, checkpoint_dir=str(tmp_path), variant="crazyhouse", verbose=False)
	assert pipeline.checkpoint_manager._dir == tmp_path / "variants" / "crazyhouse"
	assert pipeline.champion_model.config.input_planes == 32
	assert pipeline.champion_model.config.policy_output_size == 4992
	assert pipeline.mentor is None
	assert pipeline.evaluator is not None

def test_custom_model_trains_from_pgn_without_self_play(tmp_path):
	"""Custom models load supervised PGNs and never create a self-play worker."""
	games_folder = tmp_path / "games"
	games_folder.mkdir()
	(games_folder / "game.pgn").write_text(
		"""[Event "Custom"]
[Result "1-0"]

1. e4 e5 1-0
""",
		encoding="utf-8",
	)
	config = AuroraChessConfig()
	config.model.num_blocks = 1
	config.model.num_channels = 8
	config.replay_buffer_dir = str(tmp_path / "buffer")
	config.training.min_buffer_size = 1
	config.training.batch_size = 1
	config.training.training_steps_per_generation = 1
	pipeline = TrainingPipeline(config, checkpoint_dir=str(tmp_path), variant="practice", games_folder=str(games_folder), verbose=False)
	assert pipeline.is_custom
	assert pipeline.self_play_worker is None
	result = pipeline.run_generation()
	assert result["self_play_games"] == 0
	assert pipeline.replay_buffer.size == 2

# -------------------------------------------------------------------------
# Variant Encoding Tests
# -------------------------------------------------------------------------

def test_crazyhouse_drop_actions_and_pocket_features_round_trip():
	"""Crazyhouse pocket drops use dedicated policy actions and feature planes."""
	variant = get_variant("crazyhouse")
	board = chess.variant.CrazyhouseBoard("4k3/8/8/8/8/8/4P3/4K3[P] w - - 0 1")
	move = next(move for move in board.legal_moves if move.drop is not None)
	encoder = MoveEncoder(variant)
	index = encoder.encode(move, board)
	assert index >= MoveEncoder.POLICY_SIZE
	assert encoder.decode(index, board) == move
	assert BoardEncoder(variant).encode(board).shape == (32, 8, 8)

def test_antichess_king_promotions_have_unique_actions():
	"""Antichess legal king promotions do not collide with queen promotions."""
	variant = get_variant("antichess")
	board = chess.variant.AntichessBoard("8/P7/8/8/8/8/8/k6K w - - 0 1")
	move = chess.Move.from_uci("a7a8k")
	assert move in board.legal_moves
	encoder = MoveEncoder(variant)
	index = encoder.encode(move, board)
	assert index >= MoveEncoder.POLICY_SIZE
	assert encoder.decode(index, board) == move

def test_variant_self_play_uses_the_registered_action_space():
	"""Variant self-play labels retain non-standard policy dimensions end-to-end."""
	variant = get_variant("crazyhouse")
	model = ChessNetwork(ModelConfig(num_blocks=1, num_channels=8, input_planes=32, policy_output_size=4992))
	worker = SelfPlayWorker(
		model, MCTSConfig(depth=1, num_simulations=1), SelfPlayConfig(max_game_length=1),
		PositionEncoder(variant), MoveEncoder(variant), torch.device("cpu"), variant,
	)
	record = worker.play_game()
	assert isinstance(record.samples[0].board_tensor, EncodedPosition)
	assert record.samples[0].board_tensor.pocket_counts.shape == (2, 5)
	assert record.samples[0].policy_target.shape == (4992,)

def test_registered_variants_support_a_batched_mcts_search():
	"""Every registry shape supports the shared batched MCTS contract."""
	for variant in built_in_variants():
		model = ChessNetwork(ModelConfig(
			num_blocks=1,
			num_channels=8,
			input_planes=variant.input_planes,
			policy_output_size=variant.policy_size,
		))
		mcts = MCTS(
			model,
			MCTSConfig(num_simulations=1, add_noise=False),
			PositionEncoder(variant),
			MoveEncoder(variant),
			torch.device("cpu"),
		)
		boards = [variant.create_board(), variant.create_board()]
		visit_distributions = mcts.search_many(boards, add_noise=False)
		assert len(visit_distributions) == 2
		for board, visit_distribution in zip(boards, visit_distributions):
			assert visit_distribution
			assert all(move in board.legal_moves for move in visit_distribution)

def test_every_registered_starting_move_round_trips_through_its_action_codec() -> None:
	"""No legal starting action is lost by a variant-specific policy layout."""
	for variant in built_in_variants():
		board = variant.create_board()
		encoder = MoveEncoder(variant)
		for move in board.legal_moves:
			index = encoder.encode(move, board)
			assert 0 <= index < variant.policy_size
			assert encoder.decode(index, board) == move
