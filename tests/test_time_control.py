"""Focused tests for frontend-neutral AuroraChess time control."""

from __future__ import annotations
from aurorachess import rules as chess
import pytest
from aurorachess.inference.time_control import ClockState, SearchLimits, TimeManager, parse_uci_go


# -------------------------------------------------------------------------
# UCI Limit Parsing
# -------------------------------------------------------------------------

def test_parse_uci_go_preserves_all_standard_limits():
	"""Clock, increment and non-clock limits survive protocol parsing."""
	clock, limits = parse_uci_go(
		"go ponder searchmoves e2e4 d2d4 wtime 60000 btime 55000 winc 1000 binc 500 movestogo 18 depth 12 nodes 900 mate 4 movetime 2500".split(),
		chess.WHITE,
	)
	assert clock.remaining_ms == 60_000
	assert clock.increment_ms == 1_000
	assert clock.moves_to_go == 18
	assert clock.reliable
	assert limits.search_moves == ("e2e4", "d2d4")
	assert limits.ponder
	assert limits.depth == 12
	assert limits.nodes == 900
	assert limits.mate == 4
	assert limits.move_time_ms == 2_500


def test_movetime_budget_reserves_protocol_overhead():
	"""An explicit movetime never allocates the entire clock to search."""
	manager = TimeManager(minimum_overhead_ms=50.0)
	clock = ClockState(chess.WHITE, reliable=False, recent_move_latency_ms=20.0)
	budget = manager.allocate(chess.Board(), clock, SearchLimits(move_time_ms=1_000))
	assert budget.source == "movetime"
	assert budget.soft_seconds is None
	assert budget.hard_seconds is not None
	assert 0 < budget.hard_seconds < 1.0
	assert budget.reserved_seconds >= 0.05


def test_unreliable_clock_falls_back_to_configured_search_limits():
	"""Missing timing data does not cause AuroraChess to invent a clock."""
	budget = TimeManager().allocate(chess.Board(), ClockState(chess.WHITE), SearchLimits(depth=8))
	assert not budget.reliable
	assert budget.soft_seconds is None
	assert budget.hard_seconds is None
	assert budget.source == "configured_limits"


def test_position_urgency_is_left_to_the_learned_controller():
	"""The safety ceiling is position-neutral because the control token spends it."""
	manager = TimeManager()
	clock = ClockState(chess.WHITE, white_time_ms=30_000, white_increment_ms=500, moves_to_go=20, reliable=True)
	calm = manager.allocate(chess.Board(), clock, SearchLimits())
	checked_board = chess.Board("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")
	checked = manager.allocate(checked_board, clock, SearchLimits())
	assert checked.urgency == calm.urgency == 1.0
	assert checked.soft_seconds is None and calm.soft_seconds is None
	assert checked.hard_seconds == calm.hard_seconds


def test_severe_time_pressure_selects_fast_legal_path():
	"""Very low remaining time requests a legal policy fallback."""
	clock = ClockState(chess.WHITE, white_time_ms=120, reliable=True)
	budget = TimeManager().allocate(chess.Board(), clock, SearchLimits())
	assert budget.use_fast_path
	assert budget.hard_seconds is not None
	assert budget.hard_seconds <= 0.025 + 1e-9

@pytest.mark.parametrize(
	("clock", "limits"),
	[
		(ClockState(chess.WHITE, white_time_ms=0, reliable=True), SearchLimits()),
		(ClockState(chess.WHITE), SearchLimits(move_time_ms=0)),
	],
)
def test_expired_clock_never_allocates_positive_search_time(clock, limits):
	"""A zero clock requests an immediate legal fallback without an overrun budget."""
	budget = TimeManager().allocate(chess.Board(), clock, limits)
	assert budget.use_fast_path
	assert budget.soft_seconds == 0.0
	assert budget.hard_seconds == 0.0

def test_sub_millisecond_budget_never_exceeds_remaining_clock():
	"""Minimum-search policy cannot override the practical clock reserve."""
	clock = ClockState(chess.WHITE, white_time_ms=1, reliable=True)
	budget = TimeManager().allocate(chess.Board(), clock, SearchLimits())
	assert budget.hard_seconds is not None
	assert budget.hard_seconds + budget.reserved_seconds <= 0.001 + 1e-12


@pytest.mark.parametrize("tokens", ["go nodes 0", "go depth nope", "go wtime -1"])
def test_invalid_uci_go_limits_fail_cleanly(tokens: str):
	"""Invalid numeric limits are rejected rather than reinterpreted."""
	with pytest.raises(ValueError):
		parse_uci_go(tokens.split(), chess.WHITE)
