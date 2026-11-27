"""Focused tests for structured position encoding and the spatial Transformer."""

from __future__ import annotations
from aurorachess import rules as chess
import torch
import pytest
import torch.nn.functional as F
from aurorachess.config import ModelConfig
from aurorachess.model.network import ChessNetwork
from aurorachess.model.transformer import ResidualBlock
from aurorachess.environment.encoding import PositionEncoder, SEQUENCE_LENGTH

# -------------------------------------------------------------------------
# Structured Encoding Fidelity
# -------------------------------------------------------------------------

def test_chess960_castling_entitlement_retains_the_exact_rook_squares():
	"""Chess960 positions retain which physical rooks still own castling rights."""
	board = chess.Board(None, chess960=True)
	board.set_piece_at(chess.E1, chess.Piece(chess.KING, chess.WHITE))
	board.set_piece_at(chess.E8, chess.Piece(chess.KING, chess.BLACK))
	board.set_piece_at(chess.A1, chess.Piece(chess.ROOK, chess.WHITE))
	board.set_piece_at(chess.H1, chess.Piece(chess.ROOK, chess.WHITE))
	board.castling_rights = chess.BB_A1 | chess.BB_H1
	encoded = PositionEncoder("chess960").encode(board)
	assert encoded.square_castling[chess.A1].item() == 1
	assert encoded.square_castling[chess.H1].item() == 1
	board.castling_rights = chess.BB_H1
	changed = PositionEncoder("chess960").encode(board)
	assert changed.square_castling[chess.A1].item() == 0
	assert changed.square_castling[chess.H1].item() == 1

def test_crazyhouse_pockets_and_promoted_provenance_are_explicit():
	"""Crazyhouse state outside ordinary piece placement survives encoding."""
	board = chess.variant.CrazyhouseBoard("4k3/8/8/8/8/8/4Q3/4K3[PNq] w - - 0 1")
	board.promoted = chess.BB_E2
	encoded = PositionEncoder("crazyhouse").encode(board)
	assert encoded.pocket_counts[0].tolist() == [1, 1, 0, 0, 0]
	assert encoded.pocket_counts[1].tolist() == [0, 0, 0, 0, 1]
	assert encoded.square_promoted[chess.E2].item() == 1

def test_three_check_counts_are_oriented_to_the_player_to_move():
	"""Three-Check records checks each side has left to deliver without swapping them."""
	board = chess.variant.ThreeCheckBoard()
	for move in ("e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"):
		board.push_uci(move)
	encoded = PositionEncoder("three-check").encode(board)
	assert board.turn == chess.BLACK
	assert encoded.checks_remaining.tolist() == [3, 2]

def test_repetition_and_eight_recent_plies_are_preserved():
	"""Structured state records claimable repetition and ordered recent history."""
	board = chess.Board()
	for move in ("g1f3", "g8f6", "f3g1", "f6g8") * 2:
		board.push_uci(move)
	encoded = PositionEncoder().encode(board)
	assert encoded.repetition_count == 3
	assert encoded.can_claim_threefold
	assert encoded.history_valid.sum().item() == 8
	assert encoded.history_from[0].item() == chess.F6
	assert encoded.history_to[0].item() == chess.G8

# -------------------------------------------------------------------------
# Transformer and Policy Contracts
# -------------------------------------------------------------------------

def _small_config(policy_size: int = 4672, input_planes: int = 20) -> ModelConfig:
	"""Return a fast configuration that still exercises 2D multi-head attention."""
	return ModelConfig(
		num_blocks=1,
		num_channels=16,
		num_heads=8,
		ffn_hidden=32,
		input_planes=input_planes,
		policy_output_size=policy_size,
		value_head_hidden=16,
	)

def test_small_width_resolves_a_valid_two_dimensional_rope_head_count():
	"""Legacy test widths remain valid without creating one-dimensional heads."""
	assert ModelConfig(num_channels=8, num_heads=8).resolved_num_heads() == 2
	assert ModelConfig(num_channels=16, num_heads=8).resolved_num_heads() == 4

def test_residual_block_retains_the_public_width_only_constructor():
	"""Legacy callers can still construct the now-Transformer residual block by width."""
	block = ResidualBlock(32)
	inputs = torch.randn(2, SEQUENCE_LENGTH, 32)
	assert block(inputs).shape == inputs.shape

@pytest.mark.parametrize("policy_size", (4672, 4864, 4992))
def test_parameter_estimate_matches_the_materialised_network(policy_size):
	"""Configuration reports the exact trainable parameter count for every action head."""
	config = _small_config(policy_size)
	assert config.estimate_parameters() == ChessNetwork(config).count_parameters()

def test_structured_forward_uses_sdpa_and_exactly_seventy_three_tokens(monkeypatch):
	"""The production path dispatches through PyTorch SDPA over the fixed sequence."""
	called = []
	original_sdpa = F.scaled_dot_product_attention
	def recording_sdpa(*args, **kwargs):
		called.append((args, kwargs))
		return original_sdpa(*args, **kwargs)
	monkeypatch.setattr(F, "scaled_dot_product_attention", recording_sdpa)
	model = ChessNetwork(_small_config())
	position = PositionEncoder().encode(chess.Board())
	tokens = model.encode_tokens(position)
	policy_logits, value = model(position)
	assert tokens.shape == (1, SEQUENCE_LENGTH, 16)
	assert policy_logits.shape == (1, 4672)
	assert value.shape == (1,)
	assert value.abs().max().item() <= 1.0
	assert len(called) == 1

@pytest.mark.parametrize(
	("variant", "policy_size", "input_planes"),
	(("standard", 4672, 20), ("antichess", 4864, 20), ("crazyhouse", 4992, 32)),
)
def test_action_heads_match_every_existing_policy_layout(variant, policy_size, input_planes):
	"""Normal, king-promotion and drop heads preserve exact existing dimensions."""
	encoder = PositionEncoder(variant)
	board = encoder.variant.create_board()
	batch = encoder.encode_batch([board, board])
	policy_logits, value = ChessNetwork(_small_config(policy_size, input_planes))(batch)
	assert policy_logits.shape == (2, policy_size)
	assert value.shape == (2,)

@pytest.mark.parametrize("batch_size", (1, 3))
def test_legacy_plane_adapter_supports_variable_batches(batch_size):
	"""Existing plane-based public callers retain an explicit compatibility path."""
	model = ChessNetwork(_small_config())
	policy_logits, value = model(torch.randn(batch_size, 20, 8, 8))
	assert policy_logits.shape == (batch_size, 4672)
	assert value.shape == (batch_size,)
	assert torch.isfinite(policy_logits).all()
	assert torch.isfinite(value).all()
