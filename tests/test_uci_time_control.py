"""Focused UCI tests for clock budgets, pondering and legal fallbacks."""

from __future__ import annotations
from aurorachess import rules as chess
from aurorachess.inference.engine import PositionEvaluation
from aurorachess.inference.uci import UCIEngine


class _FakeInferenceEngine:
	"""Small deterministic inference double for protocol tests."""

	num_simulations = 20

	def __init__(self):
		self.evaluated_boards: list[chess.Board] = []
		self.evaluation_kwargs: list[dict] = []
		self.fast_calls = 0
		self.closed = False

	def evaluate_board(self, board: chess.Board, **kwargs) -> PositionEvaluation:
		"""Return a legal, deterministic result while accepting all search limits."""
		self.evaluated_boards.append(board.copy())
		self.evaluation_kwargs.append(kwargs)
		e4 = chess.Move.from_uci("e2e4")
		d4 = chess.Move.from_uci("d2d4")
		return PositionEvaluation(
			centipawns=20.0,
			win_probability=0.52,
			best_move=e4,
			policy={e4: 0.75, d4: 0.25},
			principal_variation=[e4],
			depth=3,
			nodes_searched=12,
			evaluation_time=0.01,
		)

	def get_fast_move(self, board: chess.Board) -> chess.Move:
		"""Return one legal policy move for the emergency path."""
		self.fast_calls += 1
		return chess.Move.from_uci("e2e4")

	def close(self) -> None:
		"""Record lifecycle cleanup without owning background resources."""
		self.closed = True


def _uci_with_fake_engine() -> tuple[UCIEngine, list[str]]:
	"""Construct a UCI server whose protocol output is captured."""
	uci = UCIEngine()
	uci.engine = _FakeInferenceEngine()
	output: list[str] = []
	uci._send = output.append
	return uci, output


def test_uci_go_uses_clock_manager_and_emits_legal_bestmove():
	"""A normal timed search allocates a safe budget and answers once."""
	uci, output = _uci_with_fake_engine()
	uci._cmd_go("go wtime 30000 btime 30000 winc 500 binc 500 movestogo 20 depth 3 nodes 12".split())
	assert uci.search_thread is not None
	uci.search_thread.join(timeout=2.0)
	assert uci.last_clock_state is not None and uci.last_clock_state.reliable
	assert uci.last_time_budget is not None and uci.last_time_budget.hard_seconds is not None
	assert len([line for line in output if line.startswith("bestmove")]) == 1
	assert output[-1] == "bestmove e2e4"


def test_uci_ponder_defers_bestmove_until_ponderhit():
	"""Pondering retains a completed result until the standard ponderhit command."""
	uci, output = _uci_with_fake_engine()
	uci._cmd_go("go ponder wtime 30000 btime 30000 nodes 12".split())
	assert uci.search_thread is not None
	uci.search_thread.join(timeout=2.0)
	assert not any(line.startswith("bestmove") for line in output)
	uci._cmd_ponderhit(["ponderhit"])
	assert len([line for line in output if line.startswith("bestmove")]) == 1
	assert "premove" not in uci._handle_command.__code__.co_consts


def test_uci_stop_releases_deferred_infinite_result_once():
	"""Stopping an infinite search releases one result without duplication."""
	uci, output = _uci_with_fake_engine()
	uci._cmd_go(["go", "infinite"])
	assert uci.search_thread is not None
	assert uci.search_thread.is_alive()
	uci._cmd_stop(["stop"])
	uci._cmd_stop(["stop"])
	assert len([line for line in output if line.startswith("bestmove")]) == 1


def test_uci_searchmoves_never_returns_an_excluded_move():
	"""Root move restrictions retain a legal allowed bestmove."""
	uci, output = _uci_with_fake_engine()
	uci._cmd_go("go searchmoves d2d4 nodes 12".split())
	assert uci.search_thread is not None
	uci.search_thread.join(timeout=2.0)
	assert output[-1] == "bestmove d2d4"
	assert uci.engine is not None
	assert [board.peek().uci() for board in uci.engine.evaluated_boards] == ["d2d4"]

def test_uci_advertises_standard_ponder_option():
	"""GUIs can discover and enable standard UCI pondering."""
	uci, output = _uci_with_fake_engine()
	uci._cmd_uci(["uci"])
	assert "option name Ponder type check default false" in output

def test_uci_zero_clock_uses_immediate_legal_fallback():
	"""An expired clock never starts even the neural policy fast path."""
	uci, output = _uci_with_fake_engine()
	engine = uci.engine
	uci._cmd_go("go wtime 0 btime 1000".split())
	assert uci.search_thread is not None
	uci.search_thread.join(timeout=2.0)
	assert engine is not None and engine.fast_calls == 0
	assert uci.last_time_budget is not None and uci.last_time_budget.hard_seconds == 0.0
	assert output[-1].startswith("bestmove ")

def test_uci_variant_switching_keeps_automatic_model_path_and_closes_engine():
	"""Repeated variant changes follow automatic storage until a path is explicitly set."""
	uci, _ = _uci_with_fake_engine()
	first_engine = uci.engine
	uci._cmd_setoption("setoption name Variant value crazyhouse".split())
	assert first_engine is not None and first_engine.closed
	assert uci.options["ModelPath"].value.endswith("models/variants/crazyhouse/best.pt")
	uci.engine = _FakeInferenceEngine()
	uci._cmd_setoption("setoption name Variant value atomic".split())
	assert uci.options["ModelPath"].value.endswith("models/variants/atomic/best.pt")
	uci._cmd_setoption("setoption name ModelPath value /tmp/custom.pt".split())
	uci._cmd_setoption("setoption name Variant value standard".split())
	assert uci.options["ModelPath"].value == "/tmp/custom.pt"

def test_uci_mate_limit_becomes_finite_search_horizon():
	"""Mate requests influence depth without claiming an unsupported proof solver."""
	uci, _ = _uci_with_fake_engine()
	engine = uci.engine
	uci._cmd_go("go mate 3 nodes 12".split())
	assert uci.search_thread is not None
	uci.search_thread.join(timeout=2.0)
	assert engine is not None
	assert engine.evaluation_kwargs[0]["depth"] == 6
