"""Focused tests for evidence-backed AuroraChess reasoning traces."""

from __future__ import annotations
from aurorachess import rules as chess
import torch
from types import SimpleNamespace
from aurorachess.cli.display import BoardDisplay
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

def test_opening_reasoning_omits_shared_castling_rights():
	"""After e4, retaining castling rights does not distinguish b5 from e5."""
	board = chess.Board()
	board.push_san("e4")
	b5 = board.parse_san("b5")
	e5 = board.parse_san("e5")
	root = _root_with_candidates(b5, e5)
	root.children[b5].total_value = -3.0
	reply = chess.Move.from_uci("f1b5")
	reply_node = MCTSNode(prior=1.0, move=reply, parent=root.children[b5])
	reply_node.visit_count = 6
	root.children[b5].children[reply] = reply_node
	follow_up = chess.Move.from_uci("c8b7")
	follow_up_node = MCTSNode(prior=1.0, move=follow_up, parent=reply_node)
	follow_up_node.visit_count = 5
	reply_node.children[follow_up] = follow_up_node
	output: list[str] = []
	observer = SearchReasoningObserver(board, ReasoningMode.LIVE, output.append)
	event = observer.observe(board, root, 2, 5, 12.0)
	observer.finish(b5, root)
	assert event is not None
	assert event.evidence[1].facts["preserves_castling"]
	assert "preserves_castling" not in event.reason_codes
	assert all("castling" not in message for message in output)
	assert "explored b5 more often than e5" in output[-1]
	assert "rated the positions after b5 higher on average" in output[-1]
	assert "One line was 1... b5 2. Bxb5 Bb7." in output[-1]
	assert "White can capture the pawn on b5 with Bxb5." in output[-1]
	assert "Bb7 attacks the pawn on e4." in output[-1]
	assert "castling" not in BoardDisplay.render_thoughts(board, root, 2, 5, 12.0)

def test_reasoning_mentions_castling_rights_when_the_alternative_loses_one():
	"""A rook move can lose one right while a pawn move retains both."""
	board = chess.Board("4k3/8/8/8/8/8/4P3/R3K2R w KQ - 0 1")
	pawn_move = board.parse_san("e4")
	rook_move = board.parse_san("Rh2")
	root = _root_with_candidates(pawn_move, rook_move)
	output: list[str] = []
	observer = SearchReasoningObserver(board, ReasoningMode.LIVE, output.append)
	observer.observe(board, root, 2, 5, 12.0)
	observer.finish(pawn_move, root)
	assert all("retains its castling rights" in message for message in output)
	assert all("because" not in message for message in output)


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
	assert "at random" in output[0]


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
