from __future__ import annotations
"""Tests for Transformer-controlled computation, traces and premoves."""

import torch
import time
import pytest
import inspect
import threading
from concurrent.futures import CancelledError

from aurorachess import rules as chess
from aurorachess.config import ModelConfig
from aurorachess.environment.encoding import PositionEncoder, SEQUENCE_LENGTH
from aurorachess.inference.controller import (
	CONTROL_FEATURE_COUNT,
	ConditionalPremove,
	ConditionalPremoveSession,
	ControlHeadOutput,
	ControllerDecision,
	ControllerTarget,
	ControllerTrace,
	ControllerTraceStore,
	SearchAction,
	SearchControlContext,
)
from aurorachess.model.network import ChessNetwork
from aurorachess.inference.engine import InferenceEngine, PREMOVE_INFERENCE_PRIORITY, PRIMARY_INFERENCE_PRIORITY
from aurorachess.training.controller import (
	ControllerTrainer,
	TeacherBudgetResult,
	generate_teacher_traces,
	smallest_safe_teacher_budget,
)

def _model() -> ChessNetwork:
	"""Return a small control-capable model."""
	return ChessNetwork(ModelConfig(num_blocks=1, num_channels=8, ffn_hidden=16))

def _trace(context: SearchControlContext) -> ControllerTrace:
	"""Return one valid supervised trace."""
	return ControllerTrace(
		position_fen=chess.Board().fen(),
		variant="standard",
		context=context,
		target=ControllerTarget(0, 2, 2, 0.05, 1.0, 0.0),
		teacher_budget=4,
		high_budget_move="e2e4",
		selected_move="e2e4",
		high_budget_value=0.1,
		selected_value=0.08,
	)

def test_control_context_is_finite_normalised_and_explicit_about_missing_clock() -> None:
	"""No-clock fallback remains a deterministic finite feature vector."""
	features = SearchControlContext().normalised()
	assert features.shape == (CONTROL_FEATURE_COUNT,)
	assert torch.isfinite(features).all()
	assert torch.all((0.0 <= features) & (features <= 1.0))
	assert features[13].item() == 0.0

def test_integrated_control_heads_have_stable_shapes_and_decisions() -> None:
	"""One control token emits every documented categorical and scalar head."""
	model = _model().eval()
	position = PositionEncoder().encode(chess.Board())
	tokens = model.encode_tokens(position, [SearchControlContext(clock_reliable=True)])
	policy, value, output = model.forward_with_control(position, [SearchControlContext(clock_reliable=True)])
	assert tokens.shape == (1, SEQUENCE_LENGTH, 8)
	assert SEQUENCE_LENGTH == 74
	assert policy.shape == (1, 4672)
	assert value.shape == (1,)
	assert output.action_logits.shape == (1, 3)
	assert output.leaf_batch_logits.shape == (1, 6)
	assert output.exploration_logits.shape == (1, 5)
	assert ControllerDecision.from_output(output) == ControllerDecision.from_output(output)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this device-placement test")
def test_cuda_live_search_evaluates_the_controller_and_returns_a_legal_move() -> None:
	"""Live search sends its controller position to the accelerator."""
	board = chess.Board()
	board.push_san("e4")
	engine = InferenceEngine.from_network(_model(), device="cuda", num_simulations=4)
	try:
		move = engine.get_best_move(board, depth=1, reasoning="live", reasoning_callback=lambda _: None)
		assert move in board.legal_moves
		assert engine.last_controller_decisions
	finally:
		engine.close()

def test_controller_trace_store_round_trips_separately_from_replay(tmp_path) -> None:
	"""Controller supervision uses its own strict JSONL schema."""
	store = ControllerTraceStore(tmp_path / "controller.jsonl")
	trace = _trace(SearchControlContext(remaining_clock_ms=10_000, clock_reliable=True))
	assert store.append([trace]) == 1
	assert store.load() == [trace]

def test_teacher_selects_smallest_safe_quality_preserving_budget() -> None:
	"""Teacher labels use the first budget matching the high-budget move and value."""
	result = smallest_safe_teacher_budget((
		TeacherBudgetResult(1, "d2d4", 0.0),
		TeacherBudgetResult(4, "e2e4", 0.12),
		TeacherBudgetResult(16, "e2e4", 0.15),
	))
	assert result.budget == 4

def test_teacher_trace_generation_evaluates_each_simulated_clock_and_budget() -> None:
	"""Teacher generation emits controller-only targets from multi-budget searches."""
	calls = []
	def evaluate(fen, variant, context, budget):
		calls.append((fen, variant, context.remaining_clock_ms, budget))
		move = "d2d4" if budget == 1 else "e2e4"
		return TeacherBudgetResult(budget, move, 0.1 + budget / 1_000)
	contexts = (
		SearchControlContext(remaining_clock_ms=1_000, clock_reliable=True, root_visits=0, accelerator_batch_capacity=4),
		SearchControlContext(remaining_clock_ms=10_000, clock_reliable=True, root_visits=4, accelerator_batch_capacity=8),
	)
	traces = generate_teacher_traces(chess.Board().fen(), "standard", contexts, (1, 4, 16), evaluate)
	assert len(calls) == 6
	assert [trace.teacher_budget for trace in traces] == [4, 4]
	assert [trace.target.action for trace in traces] == [SearchAction.CONTINUE, SearchAction.STOP]
	assert all(trace.target.clock_confidence == 1.0 for trace in traces)

def test_controller_training_does_not_change_policy_or_value_parameters() -> None:
	"""Supervised convergence updates only named controller components."""
	model = _model()
	before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
	position = PositionEncoder().encode(chess.Board())
	metrics = ControllerTrainer(model).train_step([position], [_trace(SearchControlContext())])
	assert metrics["controller_loss"] > 0
	changed = {name for name, parameter in model.named_parameters() if not torch.equal(before[name], parameter.detach())}
	assert changed
	assert all(name.startswith("control_") for name in changed)

def test_clocked_reinforcement_updates_only_controller_components() -> None:
	"""Reward refinement leaves the chess policy, value and Transformer trunk frozen."""
	model = _model()
	before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
	position = PositionEncoder().encode(chess.Board())
	contexts = (SearchControlContext(root_visits=0), SearchControlContext(root_visits=4))
	traces = [_trace(context) for context in contexts]
	metrics = ControllerTrainer(model).reinforcement_step([position, position], traces, [1.0, -0.5])
	assert metrics["mean_reward"] == 0.25
	changed = {name for name, parameter in model.named_parameters() if not torch.equal(before[name], parameter.detach())}
	assert changed
	assert all(name.startswith("control_") for name in changed)

def test_direct_policy_decision_resolves_raw_root_priors() -> None:
	"""Direct-policy mode remains legal and avoids visit-count dependence."""
	action_logits = torch.tensor(((-5.0, -5.0, 5.0),))
	output = ControlHeadOutput(action_logits, torch.zeros((1, 6)), torch.zeros((1, 5)), torch.tensor((0.1,)), torch.tensor((1.0,)), torch.tensor((0.0,)))
	assert ControllerDecision.from_output(output).action == SearchAction.DIRECT_POLICY

def test_conditional_premove_executes_only_after_named_reply_and_revalidation() -> None:
	"""Unexpected or stale replies cannot trigger a queued terminal premove."""
	board = chess.Board()
	premove = ConditionalPremove({"e2e4": "e7e5"}, confidence=0.9)
	assert premove.resolve(board, chess.Move.from_uci("d2d4")) is None
	assert premove.resolve(board, chess.Move.from_uci("e2e4")) == chess.Move.from_uci("e7e5")
	stale = ConditionalPremove({"e2e4": "e7e4"}, confidence=0.9)
	assert stale.resolve(board, chess.Move.from_uci("e2e4")) is None

def test_conditional_premove_snapshot_is_immutable_and_supports_multiple_replies() -> None:
	"""One snapshot can safely expose several exact next-reply alternatives."""
	responses = {"e2e4": "e7e5", "d2d4": "d7d5"}
	premove = ConditionalPremove(responses, confidence=0.9, generation=4)
	responses["g1f3"] = "g8f6"
	assert dict(premove.responses) == {"e2e4": "e7e5", "d2d4": "d7d5"}
	assert premove.resolve(chess.Board(), chess.Move.from_uci("e2e4")) == chess.Move.from_uci("e7e5")
	assert premove.resolve(chess.Board(), chess.Move.from_uci("d2d4")) == chess.Move.from_uci("d7d5")

def test_conditional_premove_session_publishes_atomically_and_rejects_stale_positions() -> None:
	"""Session snapshots grow atomically and resolve only against their starting position."""
	board = chess.Board()
	session = ConditionalPremoveSession(board, confidence=0.9, generation=7)
	assert session.publish(chess.Move.from_uci("e2e4"), chess.Move.from_uci("e7e5"))
	assert session.publish(chess.Move.from_uci("d2d4"), chess.Move.from_uci("d7d5"))
	assert len(session.snapshot().responses) == 2
	assert session.resolve(board, chess.Move.from_uci("e2e4")) == chess.Move.from_uci("e7e5")
	stale_board = board.copy()
	stale_board.push(chess.Move.from_uci("g1f3"))
	assert session.resolve(stale_board, chess.Move.from_uci("e2e4")) is None

def test_conditional_premove_session_cancellation_blocks_late_publication() -> None:
	"""A cancelled generation cannot publish a response after the turn changes."""
	board = chess.Board()
	session = ConditionalPremoveSession(board, confidence=0.9, generation=8)
	session.cancel(wait=False)
	assert not session.publish(chess.Move.from_uci("e2e4"), chess.Move.from_uci("e7e5"))
	assert not session.snapshot().responses

def test_engine_planner_has_no_reply_cap_and_preserves_primary_search_state(monkeypatch) -> None:
	"""All legal next replies receive candidates without mutating primary diagnostics."""
	engine = InferenceEngine.from_network(_model(), device="cpu", num_simulations=1)
	decision = ControllerDecision(SearchAction.STOP, 1, 1.0, 0.05, 1.0, 0.9)
	engine.last_controller_decisions = [decision]
	primary_trace = engine.last_reasoning_trace
	published = []
	batch_calls = []
	priorities = []
	def evaluate_many(boards, *, priority, should_stop=None):
		batch_calls.append(len(boards))
		priorities.append(priority)
		results = []
		for board in boards:
			moves = list(board.legal_moves)
			results.append(({move: float(len(moves) - index) for index, move in enumerate(moves)}, 0.0))
		return results
	class PremoveMCTS:
		def __init__(self, network, config, board_encoder, move_encoder, device, **kwargs):
			self.config = config
			priorities.append(kwargs["inference_priority"])
		def search(self, board, **kwargs):
			moves = list(board.legal_moves)
			return {moves[0]: 1.0} if moves else {}
	monkeypatch.setattr(engine, "_get_raw_evaluations", evaluate_many)
	monkeypatch.setattr("aurorachess.inference.engine.MCTS", PremoveMCTS)
	try:
		board = chess.Board()
		session = engine.start_conditional_premove_planning(
			board, on_response=lambda reply, response, refined: published.append((reply, response, refined)),
		)
		assert session is not None and session.wait(2.0)
		assert session.failure is None
		snapshot = session.snapshot()
		assert len(snapshot.responses) == len(list(board.legal_moves)) == 20
		assert len(published) == 40
		assert all(not refined for _, _, refined in published[:20])
		assert {reply.uci(): response.uci() for reply, response, refined in published if refined} == snapshot.responses
		assert batch_calls == [1, 20]
		assert all(priority == PREMOVE_INFERENCE_PRIORITY for priority in priorities)
		assert engine.mcts.inference_priority == PRIMARY_INFERENCE_PRIORITY
		assert engine.last_controller_decisions == [decision]
		assert engine.last_reasoning_trace is primary_trace
		assert "maximum_replies" not in inspect.signature(engine.prepare_conditional_premove).parameters
	finally:
		engine.close()

def test_engine_premove_cancellation_interrupts_background_batch(monkeypatch) -> None:
	"""Cancellation acknowledges queued opponent-time work before a primary search begins."""
	engine = InferenceEngine.from_network(_model(), device="cpu", num_simulations=1)
	engine.last_controller_decisions = [ControllerDecision(SearchAction.STOP, 1, 1.0, 0.05, 1.0, 0.9)]
	batch_started = threading.Event()
	def evaluate_many(boards, *, priority, should_stop=None):
		moves = list(boards[0].legal_moves)
		if len(boards) == 1:
			return [({move: 1.0 for move in moves}, 0.0)]
		batch_started.set()
		while should_stop is None or not should_stop():
			time.sleep(0.001)
		raise CancelledError("cancelled for test")
	monkeypatch.setattr(engine, "_get_raw_evaluations", evaluate_many)
	try:
		session = engine.start_conditional_premove_planning(chess.Board())
		assert session is not None and batch_started.wait(2.0)
		def primary_search(board, temperature, **kwargs):
			assert session.done()
			return chess.Move.from_uci("e2e4"), torch.zeros(engine.move_enc.policy_size)
		monkeypatch.setattr(engine.mcts, "get_action_probabilities", primary_search)
		assert engine.get_best_move(chess.Board()) == chess.Move.from_uci("e2e4")
		assert not session.snapshot().responses
		assert session.done() and session.failure is None
	finally:
		engine.close()

def test_engine_planner_covers_high_branching_crazyhouse_position(monkeypatch) -> None:
	"""Variant positions are exhausted by legality rather than a reply-count ceiling."""
	board = chess.variant.CrazyhouseBoard("4k3/8/8/8/8/8/4P3/4K3[Pp] w - - 0 1")
	model = ChessNetwork(ModelConfig(num_blocks=1, num_channels=8, ffn_hidden=16, input_planes=32, policy_output_size=4992))
	engine = InferenceEngine.from_network(model, device="cpu", variant="crazyhouse", num_simulations=1)
	engine.last_controller_decisions = [ControllerDecision(SearchAction.STOP, 1, 1.0, 0.05, 1.0, 0.9)]
	def evaluate_many(boards, *, priority, should_stop=None):
		return [({move: 1.0 for move in position.legal_moves}, 0.0) for position in boards]
	class PremoveMCTS:
		def __init__(self, network, config, board_encoder, move_encoder, device, **kwargs):
			self.config = config
		def search(self, position, **kwargs):
			moves = list(position.legal_moves)
			return {moves[0]: 1.0} if moves else {}
	monkeypatch.setattr(engine, "_get_raw_evaluations", evaluate_many)
	monkeypatch.setattr("aurorachess.inference.engine.MCTS", PremoveMCTS)
	try:
		legal_replies = list(board.legal_moves)
		expected_responses = 0
		for reply in legal_replies:
			position = board.copy()
			position.push(reply)
			expected_responses += bool(list(position.legal_moves))
		assert len(legal_replies) > 20
		session = engine.start_conditional_premove_planning(board)
		assert session is not None and session.wait(10.0)
		assert len(session.snapshot().responses) == expected_responses
	finally:
		engine.close()
