"""Focused tests for evidence-backed AuroraChess reasoning traces."""

from __future__ import annotations
from aurorachess import rules as chess
import torch
from types import SimpleNamespace
from aurorachess.mcts.node import MCTSNode
from aurorachess.reasoning import ReasoningMode, SearchReasoningObserver
from aurorachess.reasoning.features import detect_move_features
from aurorachess.schema import VALUE_SEMANTICS_ID
from aurorachess.inference.engine import _model_value_semantics, _to_centipawn_tensor


# -------------------------------------------------------------------------
# Selective Search Reasoning
# -------------------------------------------------------------------------

def _root_with_candidates(first: chess.Move, second: chess.Move) -> MCTSNode:
	"""Build a deterministic root snapshot for observer tests."""
	root = MCTSNode()
	first_child = MCTSNode(prior=0.6, move=first, parent=root)
	first_child.visit_count = 18
	first_child.total_value = 3.0
	second_child = MCTSNode(prior=0.4, move=second, parent=root)
	second_child.visit_count = 7
	second_child.total_value = 0.5
	root.children = {first: first_child, second: second_child}
	root.visit_count = 25
	return root


def test_live_reasoning_is_selective_natural_language_with_logged_evidence():
	"""Live output stays concise while trace records retain full provenance."""
	board = chess.Board()
	e4 = chess.Move.from_uci("e2e4")
	d4 = chess.Move.from_uci("d2d4")
	root = _root_with_candidates(e4, d4)
	output: list[str] = []
	observer = SearchReasoningObserver(board, ReasoningMode.LIVE, output.append)
	observer.observe(board, root, 2, 5, 12.0)
	observer.observe(board, root, 2, 5, 12.0)
	trace = observer.finish(e4, root)
	assert 2 <= len(output) <= 7
	assert 2 <= len(trace.events) - 1 <= 6
	assert trace.retrospective == output[-1]
	assert trace.events
	assert trace.events[0].evidence
	assert trace.events[0].evidence[0].source == "mcts_root_snapshot"
	assert trace.events[0].evidence[-1].source == "thought_selection"
	assert trace.events[0].evidence[-1].facts["thought_budget_maximum"] == 6
	visible = " ".join(output).lower()
	for diagnostic in ("visits", "q:", "prior", "confidence", "eval:", "source:"):
		assert diagnostic not in visible


def test_final_reasoning_emits_only_a_new_retrospective():
	"""Final mode suppresses live thoughts and emits one concise conclusion."""
	board = chess.Board()
	e4 = chess.Move.from_uci("e2e4")
	d4 = chess.Move.from_uci("d2d4")
	root = _root_with_candidates(e4, d4)
	output: list[str] = []
	observer = SearchReasoningObserver(board, ReasoningMode.FINAL, output.append)
	observer.observe(board, root, 2, 5, 15.0)
	observer.finish(e4, root)
	assert len(output) == 1
	assert output[0].startswith("I chose")
	assert "visits" not in output[0].lower()


def test_difficulty_randomisation_is_explained_without_false_search_claim():
	"""A deliberately weakened move is not described as the search favourite."""
	board = chess.Board()
	e4 = chess.Move.from_uci("e2e4")
	d4 = chess.Move.from_uci("d2d4")
	root = _root_with_candidates(e4, d4)
	output: list[str] = []
	observer = SearchReasoningObserver(board, ReasoningMode.FINAL, output.append)
	observer.observe(board, root, 2, 5, 15.0)
	observer.finish(d4, root, selection_basis="difficulty_randomisation")
	assert len(output) == 1
	assert "difficulty setting" in output[0]
	assert "first choice" in output[0]


def test_objective_feature_detector_supports_check_claim():
	"""A displayed check claim is backed by the resulting board state."""
	board = chess.Board("4k3/8/8/8/8/8/4R3/4K3 w - - 0 1")
	move = chess.Move.from_uci("e2e7")
	assert move in board.legal_moves
	features = detect_move_features(board, move)
	assert features.gives_check
	after = board.copy()
	after.push(move)
	assert after.is_check()


def test_reasoning_mode_verbose_alias_resolves_to_live():
	"""The legacy verbose flag remains a compatibility alias for live mode."""
	assert ReasoningMode.parse("off", verbose=True) == ReasoningMode.LIVE
	assert ReasoningMode.parse("final") == ReasoningMode.FINAL


def test_declared_bounded_model_value_converts_only_at_public_boundary():
	"""The model configuration selects bounded-to-centipawn conversion explicitly."""
	network = SimpleNamespace(config=SimpleNamespace(value_semantics=VALUE_SEMANTICS_ID))
	semantics = _model_value_semantics(network)
	converted = _to_centipawn_tensor(torch.tensor([0.5]), semantics)
	legacy = _to_centipawn_tensor(torch.tensor([50.0]), "centipawns")
	assert semantics == VALUE_SEMANTICS_ID
	assert converted.item() > 0.5
	assert legacy.item() == 50.0
