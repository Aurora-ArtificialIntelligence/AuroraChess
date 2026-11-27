"""Unit tests for AuroraChess MCTS search module."""

from __future__ import annotations
import time
from aurorachess import rules as chess
import torch
import pytest
import torch.nn.functional as F
from concurrent.futures import CancelledError, Future
from aurorachess.model import create_model
from aurorachess.mcts.node import MCTSNode
from aurorachess.mcts.search import MCTS
from aurorachess.config import MCTSConfig, ModelConfig
from aurorachess.environment.board import BoardEncoder, MoveEncoder
from aurorachess.environment.encoding import PositionEncoder
from aurorachess.inference.protocol import InferenceBatchKey, InferenceHandle, InferenceResponse
from aurorachess.schema import ACTION_CODEC_ID, POSITION_ENCODING_ID
from aurorachess.variants import built_in_variants

# -------------------------------------------------------------------------
# MCTS Search Test Suite
# -------------------------------------------------------------------------

class _TensorInferenceClient:
	"""Small controllable shared-client double for MCTS transport tests."""

	def __init__(self, *, fail_call: int | None = None, pending: bool = False) -> None:
		self.fail_call = fail_call
		self.pending = pending
		self.calls = 0
		self.requests = []
		self.handles = []

	def submit_many(self, requests, *, block=False, timeout=None):
		self.calls += 1
		self.requests.extend(requests)
		handles = []
		for request in requests:
			future = Future()
			if self.fail_call == self.calls:
				future.set_exception(RuntimeError("shared evaluator failed"))
			elif not self.pending:
				future.set_result(InferenceResponse(
					request_id=request.request_id,
					key=request.key,
					value=(
						torch.zeros(MoveEncoder.POLICY_SIZE, dtype=torch.float16),
						torch.tensor(0.0, dtype=torch.float16),
					),
					batch_id=self.calls,
					queue_seconds=0.0,
					evaluation_seconds=0.0,
					completed_at=time.monotonic(),
				))
			handle = InferenceHandle(request.request_id, future, future.cancel)
			handles.append(handle)
		self.handles.extend(handles)
		return handles

def _shared_inference_key() -> InferenceBatchKey:
	"""Return the production schema key used by shared-client MCTS tests."""
	return InferenceBatchKey(
		model="test-model",
		version="1",
		position_schema=POSITION_ENCODING_ID,
		action_schema=ACTION_CODEC_ID,
	)

def test_mcts_search_runs():
	model_config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(model_config)
	mcts_config = MCTSConfig(num_simulations=20)
	board_encoder = BoardEncoder()
	move_encoder = MoveEncoder()
	mcts = MCTS(model, mcts_config, board_encoder, move_encoder, torch.device("cpu"))
	board = chess.Board()
	visit_dist = mcts.search(board)
	assert len(visit_dist) > 0
	total_prob = sum(visit_dist.values())
	assert abs(total_prob - 1.0) < 1e-4

def test_mcts_action_probabilities():
	model_config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(model_config)
	mcts_config = MCTSConfig(num_simulations=20)
	board_encoder = BoardEncoder()
	move_encoder = MoveEncoder()
	mcts = MCTS(model, mcts_config, board_encoder, move_encoder, torch.device("cpu"))
	board = chess.Board()
	selected_move, policy_vector = mcts.get_action_probabilities(board, temperature=1.0)
	assert selected_move in board.legal_moves
	assert policy_vector.shape == (MoveEncoder.POLICY_SIZE,)
	assert abs(policy_vector.sum().item() - 1.0) < 1e-4

def test_mcts_backpropagation_sign():
	"""Test that _backpropagate assigns leaf node unnegated value and parent negated value."""
	model_config = ModelConfig(num_blocks=2, num_channels=32)
	model = create_model(model_config)
	mcts_config = MCTSConfig(num_simulations=1)
	mcts = MCTS(model, mcts_config, BoardEncoder(), MoveEncoder(), torch.device("cpu"))
	parent = MCTSNode(prior=1.0)
	child = MCTSNode(prior=1.0, parent=parent)
	search_path = [parent, child]
	mcts._backpropagate(search_path, value=0.7)
	assert child.visit_count == 1
	assert abs(child.total_value - 0.7) < 1e-5
	assert abs(child.q_value - 0.7) < 1e-5
	assert parent.visit_count == 1
	assert abs(parent.total_value - (-0.7)) < 1e-5
	assert abs(parent.q_value - (-0.7)) < 1e-5

def test_mcts_selection_negates_child_value_for_parent_perspective():
	"""Selection favours moves good for the parent, not the child side to move."""
	parent = MCTSNode()
	parent.visit_count = 10
	winning_move = chess.Move.from_uci("e2e4")
	losing_move = chess.Move.from_uci("d2d4")
	winning_child = MCTSNode(prior=0.5, move=winning_move, parent=parent)
	losing_child = MCTSNode(prior=0.5, move=losing_move, parent=parent)
	winning_child.visit_count = 5
	winning_child.total_value = -4.0
	losing_child.visit_count = 5
	losing_child.total_value = 4.0
	parent.children = {winning_move: winning_child, losing_move: losing_child}
	selected_move, _ = parent.select_child(c_puct=0.0)
	assert selected_move == winning_move

def test_mcts_honours_preexisting_stop_request():
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	mcts = MCTS(
		model, MCTSConfig(num_simulations=10), BoardEncoder(), MoveEncoder(), torch.device("cpu")
	)
	visit_dist = mcts.search(chess.Board(), add_noise=False, should_stop=lambda: True)
	assert visit_dist
	assert mcts.last_root_node.visit_count == 0

def test_mcts_records_value_for_terminal_root():
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	mcts = MCTS(
		model, MCTSConfig(num_simulations=1), BoardEncoder(), MoveEncoder(), torch.device("cpu")
	)
	board = chess.Board("7k/7Q/7K/8/8/8/8/8 b - - 0 1")
	assert board.is_game_over(claim_draw=True)
	assert mcts.search(board) == {}
	assert mcts.last_root_value == -1.0

def test_mcts_search_many_preserves_order_and_legal_policies():
	"""Batched leaf inference keeps separate trees and valid move distributions."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	mcts = MCTS(
		model, MCTSConfig(num_simulations=3, add_noise=False), BoardEncoder(), MoveEncoder(), torch.device("cpu")
	)
	first_board = chess.Board()
	second_board = chess.Board()
	second_board.push_uci("e2e4")
	visit_distributions = mcts.search_many([first_board, second_board], add_noise=False)
	assert len(visit_distributions) == 2
	for board, visit_distribution, root in zip([first_board, second_board], visit_distributions, mcts.last_root_nodes):
		assert visit_distribution
		assert all(move in board.legal_moves for move in visit_distribution)
		assert abs(sum(visit_distribution.values()) - 1.0) < 1e-4
		assert root.visit_count == 3

def test_mcts_search_many_matches_independent_searches_and_preserves_boards():
	"""Batched searches evaluate their selected leaves without altering caller boards."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	config = MCTSConfig(num_simulations=4, add_noise=False)
	first_board = chess.Board()
	second_board = chess.Board()
	second_board.push_uci("e2e4")
	original_fens = [first_board.fen(), second_board.fen()]
	serial = MCTS(model, config, BoardEncoder(), MoveEncoder(), torch.device("cpu"))
	expected = [serial.search(board, add_noise=False) for board in [first_board, second_board]]
	batched = MCTS(model, config, BoardEncoder(), MoveEncoder(), torch.device("cpu"))
	evaluated_fens = []
	original_evaluate_batch = batched._evaluate_batch
	def record_leaf_evaluations(boards):
		evaluated_fens.extend(board.fen() for board in boards)
		return original_evaluate_batch(boards)
	batched._evaluate_batch = record_leaf_evaluations
	actual = batched.search_many([first_board, second_board], add_noise=False)
	assert [first_board.fen(), second_board.fen()] == original_fens
	assert any(fen not in original_fens for fen in evaluated_fens)
	for expected_distribution, actual_distribution in zip(expected, actual):
		assert actual_distribution.keys() == expected_distribution.keys()
		for move, probability in expected_distribution.items():
			assert actual_distribution[move] == pytest.approx(probability)

def test_mcts_search_many_keeps_terminal_results_aligned_with_active_boards():
	"""Terminal boards remain empty while active boards retain their result slot."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	mcts = MCTS(model, MCTSConfig(num_simulations=2, add_noise=False), BoardEncoder(), MoveEncoder(), torch.device("cpu"))
	terminal_board = chess.Board("7k/7Q/7K/8/8/8/8/8 b - - 0 1")
	active_board = chess.Board()
	visit_distributions = mcts.search_many([terminal_board, active_board], add_noise=False)
	assert visit_distributions[0] == {}
	assert visit_distributions[1]

def test_mcts_leaf_evaluations_contain_only_legal_moves_and_normalised_priors():
	"""Sparse leaf outputs retain every legal action without a dense policy transfer."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	board = chess.Board()
	mcts = MCTS(model, MCTSConfig(num_simulations=1, add_noise=False), BoardEncoder(), MoveEncoder(), torch.device("cpu"))
	evaluation = mcts._evaluate_batch([board])[0]
	assert evaluation.legal_moves == list(board.legal_moves)
	assert len(evaluation.priors) == len(evaluation.legal_moves)
	assert all(move in board.legal_moves for move in evaluation.legal_moves)
	assert sum(evaluation.priors) == pytest.approx(1.0)

def test_mcts_padding_mask_is_safe_for_float16_logits():
	"""Padding masks remain representable when CUDA autocast emits float16 logits."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	mcts = MCTS(model, MCTSConfig(num_simulations=1, add_noise=False), BoardEncoder(), MoveEncoder(), torch.device("cpu"))
	legal_logits = torch.tensor([[1.0, -2.0]], dtype=torch.float16)
	valid_moves = torch.tensor([[True, False]])
	masked_logits = legal_logits.masked_fill(~valid_moves, mcts.neg_inf)
	assert torch.isneginf(masked_logits[0, 1])
	probabilities = F.softmax(masked_logits, dim=1)
	assert probabilities[0, 0].item() == pytest.approx(1.0)
	assert probabilities[0, 1].item() == pytest.approx(0.0)

def test_mcts_batch_stats_include_phase_timings():
	"""Batched production telemetry separates CPU, transfer and network phases."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	mcts = MCTS(model, MCTSConfig(num_simulations=2, add_noise=False), BoardEncoder(), MoveEncoder(), torch.device("cpu"))
	mcts.search_many([chess.Board(), chess.Board()], add_noise=False)
	for key in (
		"selection_seconds", "board_encoding_seconds", "legal_move_preparation_seconds",
		"host_to_device_seconds", "inference_seconds", "device_to_host_seconds",
		"expansion_seconds", "backpropagation_seconds",
	):
		assert key in mcts.last_batch_stats
		assert mcts.last_batch_stats[key] >= 0.0

def test_parallel_leaf_batching_releases_every_virtual_loss() -> None:
	"""One search evaluates several reserved leaves per forward and leaves no stale reservations."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	mcts = MCTS(
		model,
		MCTSConfig(num_simulations=8, leaf_batch_size=4, virtual_loss=3, add_noise=False),
		PositionEncoder(),
		MoveEncoder(),
		torch.device("cpu"),
	)
	mcts.search(chess.Board(), add_noise=False)
	assert mcts.last_batch_stats["average_leaves_per_forward"] > 1.0
	pending = [mcts.last_root_node]
	while pending:
		node = pending.pop()
		assert node.virtual_visit_count == 0
		assert node.virtual_value == pytest.approx(0.0)
		pending.extend(node.children.values())

def test_deterministic_mode_forces_serial_leaf_order() -> None:
	"""Deterministic search ignores wider leaf batches for repeatable scheduling."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	mcts = MCTS(
		model,
		MCTSConfig(num_simulations=4, leaf_batch_size=4, deterministic=True, add_noise=False),
		PositionEncoder(),
		MoveEncoder(),
		torch.device("cpu"),
	)
	mcts.search_many([chess.Board()], add_noise=False)
	assert mcts.last_batch_stats["average_leaves_per_forward"] == pytest.approx(1.0)

def test_global_inference_batch_limit_bounds_root_and_leaf_forwards() -> None:
	"""No direct MCTS evaluator call exceeds the configured global position cap."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	mcts = MCTS(
		model,
		MCTSConfig(
			num_simulations=4,
			leaf_batch_size=4,
			maximum_inference_batch_size=3,
			add_noise=False,
		),
		PositionEncoder(),
		MoveEncoder(),
		torch.device("cpu"),
	)
	observed_sizes = []
	original_evaluate_batch = mcts._evaluate_batch
	def record_batch(boards, deadline=None, should_stop=None):
		observed_sizes.append(len(boards))
		return original_evaluate_batch(boards, deadline=deadline, should_stop=should_stop)
	mcts._evaluate_batch = record_batch
	mcts.search_many([chess.Board() for _ in range(5)], add_noise=False)
	assert observed_sizes
	assert max(observed_sizes) <= 3
	assert mcts.last_batch_stats["maximum_observed_inference_batch"] <= 3

def test_deterministic_mode_disables_noise_and_temperature_sampling() -> None:
	"""Regression mode neither perturbs root priors nor samples a lower-probability move."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	mcts = MCTS(
		model,
		MCTSConfig(num_simulations=1, deterministic=True, add_noise=True),
		PositionEncoder(),
		MoveEncoder(),
		torch.device("cpu"),
	)
	mcts._add_dirichlet_noise = lambda root: pytest.fail("deterministic search added root noise")
	mcts.search(chess.Board(), add_noise=True)
	board = chess.Board()
	first_move = chess.Move.from_uci("e2e4")
	second_move = chess.Move.from_uci("d2d4")
	selected_move, _ = mcts.get_action_probabilities(
		board,
		temperature=1.0,
		visit_dist={first_move: 0.25, second_move: 0.75},
	)
	assert selected_move == second_move

def test_shared_inference_client_preserves_order_and_uses_float32_softmax(monkeypatch) -> None:
	"""Structured shared inference keeps request order and normalises legal logits in float32."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	client = _TensorInferenceClient()
	mcts = MCTS(
		model,
		MCTSConfig(num_simulations=1, add_noise=False),
		PositionEncoder(),
		MoveEncoder(),
		torch.device("cpu"),
		inference_client=client,
		inference_key=_shared_inference_key(),
	)
	observed_dtypes = []
	original_softmax = F.softmax
	def record_softmax(inputs, *args, **kwargs):
		observed_dtypes.append(inputs.dtype)
		return original_softmax(inputs, *args, **kwargs)
	monkeypatch.setattr(F, "softmax", record_softmax)
	results = mcts.search_many([chess.Board(), chess.Board()], add_noise=False)
	assert len(results) == 2
	assert observed_dtypes and set(observed_dtypes) == {torch.float32}
	assert all(request.key.action_schema == ACTION_CODEC_ID for request in client.requests)

def test_shared_inference_requests_receive_search_deadlines() -> None:
	"""A time-limited search propagates one monotonic deadline to every shared request."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	client = _TensorInferenceClient()
	mcts = MCTS(
		model,
		MCTSConfig(num_simulations=1, add_noise=False),
		PositionEncoder(),
		MoveEncoder(),
		torch.device("cpu"),
		inference_client=client,
		inference_key=_shared_inference_key(),
	)
	started = time.monotonic()
	mcts.search(chess.Board(), time_limit=1.0, add_noise=False)
	assert client.requests
	assert all(request.deadline is not None and request.deadline > started for request in client.requests)

def test_shared_inference_cancels_queued_handles_on_external_stop() -> None:
	"""An external stop cancels every still-queued shared request before returning control."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	client = _TensorInferenceClient(pending=True)
	mcts = MCTS(
		model,
		MCTSConfig(num_simulations=1, add_noise=False),
		PositionEncoder(),
		MoveEncoder(),
		torch.device("cpu"),
		inference_client=client,
		inference_key=_shared_inference_key(),
	)
	with pytest.raises(CancelledError):
		mcts.search(chess.Board(), should_stop=lambda: True, add_noise=False)
	assert client.handles
	assert all(handle.cancelled() for handle in client.handles)

def test_shared_inference_failure_reverts_all_virtual_losses() -> None:
	"""A failed shared leaf batch releases every reservation before propagating the failure."""
	model = create_model(ModelConfig(num_blocks=1, num_channels=8))
	client = _TensorInferenceClient(fail_call=2)
	mcts = MCTS(
		model,
		MCTSConfig(num_simulations=2, leaf_batch_size=2, virtual_loss=3, add_noise=False),
		PositionEncoder(),
		MoveEncoder(),
		torch.device("cpu"),
		inference_client=client,
		inference_key=_shared_inference_key(),
	)
	reserved_nodes = []
	original_apply_virtual_loss = mcts._apply_virtual_loss
	def record_virtual_loss(search_path):
		reserved_nodes.extend(search_path)
		original_apply_virtual_loss(search_path)
	mcts._apply_virtual_loss = record_virtual_loss
	with pytest.raises(RuntimeError, match="shared evaluator failed"):
		mcts.search_many([chess.Board()], add_noise=False)
	assert reserved_nodes
	assert all(node.virtual_visit_count == 0 for node in reserved_nodes)

@pytest.mark.parametrize("variant", built_in_variants(), ids=lambda variant: variant.name)
def test_sparse_leaf_evaluation_supports_every_registered_policy_shape(variant):
	"""Every built-in variant receives only legal priors at its active policy size."""
	model = create_model(ModelConfig(
		num_blocks=1,
		num_channels=8,
		input_planes=variant.input_planes,
		policy_output_size=variant.policy_size,
	))
	board = variant.create_board()
	mcts = MCTS(
		model, MCTSConfig(num_simulations=1, add_noise=False),
		BoardEncoder(variant), MoveEncoder(variant), torch.device("cpu"),
	)
	evaluation = mcts._evaluate_batch([board])[0]
	assert set(evaluation.legal_moves) == set(board.legal_moves)
	assert len(evaluation.priors) == len(evaluation.legal_moves)
	assert sum(evaluation.priors) == pytest.approx(1.0)
