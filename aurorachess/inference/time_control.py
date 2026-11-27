"""Frontend-neutral clock parsing and safe search-budget allocation."""

from __future__ import annotations
from aurorachess import rules as chess
from dataclasses import dataclass
from typing import Optional, Sequence


# -------------------------------------------------------------------------
# Clock and Search Limit Records
# -------------------------------------------------------------------------

@dataclass(frozen=True)
class ClockState:
	"""Clock information supplied by a frontend or chess protocol."""

	side_to_move: chess.Color
	white_time_ms: Optional[int] = None
	black_time_ms: Optional[int] = None
	white_increment_ms: int = 0
	black_increment_ms: int = 0
	moves_to_go: Optional[int] = None
	recent_move_latency_ms: float = 0.0
	interface_overhead_ms: float = 35.0
	reliable: bool = False

	@property
	def remaining_ms(self) -> Optional[int]:
		"""Return the active side's remaining clock."""
		return self.white_time_ms if self.side_to_move == chess.WHITE else self.black_time_ms

	@property
	def increment_ms(self) -> int:
		"""Return the active side's increment."""
		return self.white_increment_ms if self.side_to_move == chess.WHITE else self.black_increment_ms


@dataclass(frozen=True)
class SearchLimits:
	"""Protocol-neutral limits for one move search."""

	search_moves: tuple[str, ...] = ()
	ponder: bool = False
	infinite: bool = False
	move_time_ms: Optional[int] = None
	depth: Optional[int] = None
	nodes: Optional[int] = None
	mate: Optional[int] = None


@dataclass(frozen=True)
class TimeBudget:
	"""Soft and hard wall-clock limits allocated to one search."""

	soft_seconds: Optional[float]
	hard_seconds: Optional[float]
	reserved_seconds: float
	source: str
	reliable: bool
	use_fast_path: bool = False
	urgency: float = 1.0


# -------------------------------------------------------------------------
# UCI Parsing
# -------------------------------------------------------------------------

_VALUE_LIMITS = {
	"wtime", "btime", "winc", "binc", "movestogo", "depth",
	"nodes", "mate", "movetime",
}
_FLAG_LIMITS = {"ponder", "infinite"}
_ALL_LIMITS = _VALUE_LIMITS | _FLAG_LIMITS | {"searchmoves"}


def parse_uci_go(tokens: Sequence[str], side_to_move: chess.Color) -> tuple[ClockState, SearchLimits]:
	"""Parse all standard UCI go fields into clock state and search limits."""
	values: dict[str, int] = {}
	flags: set[str] = set()
	search_moves: list[str] = []
	index = 1 if tokens and tokens[0] == "go" else 0
	while index < len(tokens):
		key = tokens[index].lower()
		if key in _FLAG_LIMITS:
			flags.add(key)
			index += 1
			continue
		if key == "searchmoves":
			index += 1
			while index < len(tokens) and tokens[index].lower() not in _ALL_LIMITS:
				search_moves.append(tokens[index])
				index += 1
			continue
		if key in _VALUE_LIMITS:
			if index + 1 >= len(tokens):
				raise ValueError(f"missing value for go {key}")
			try:
				value = int(tokens[index + 1])
			except ValueError as error:
				raise ValueError(f"invalid integer for go {key}") from error
			if value < 0 or key in {"movestogo", "depth", "nodes", "mate"} and value == 0:
				raise ValueError(f"go {key} must be positive")
			values[key] = value
			index += 2
			continue
		index += 1
	clock_key = "wtime" if side_to_move == chess.WHITE else "btime"
	clock = ClockState(
		side_to_move=side_to_move,
		white_time_ms=values.get("wtime"),
		black_time_ms=values.get("btime"),
		white_increment_ms=values.get("winc", 0),
		black_increment_ms=values.get("binc", 0),
		moves_to_go=values.get("movestogo"),
		reliable=clock_key in values,
	)
	limits = SearchLimits(
		search_moves=tuple(search_moves),
		ponder="ponder" in flags,
		infinite="infinite" in flags,
		move_time_ms=values.get("movetime"),
		depth=values.get("depth"),
		nodes=values.get("nodes"),
		mate=values.get("mate"),
	)
	return clock, limits


# -------------------------------------------------------------------------
# Search Budget Allocation
# -------------------------------------------------------------------------

class TimeManager:
	"""Provide protocol safety margins and a hard compute ceiling to the controller."""

	def __init__(
		self,
		minimum_overhead_ms: float = 50.0,
		minimum_search_ms: float = 2.0,
		fast_path_threshold_ms: float = 25.0,
		maximum_clock_fraction: float = 0.25,
	) -> None:
		"""Initialise conservative clock-safety margins."""
		self.minimum_overhead_ms = max(1.0, minimum_overhead_ms)
		self.minimum_search_ms = max(1.0, minimum_search_ms)
		self.fast_path_threshold_ms = max(self.minimum_search_ms, fast_path_threshold_ms)
		self.maximum_clock_fraction = max(0.01, min(0.95, maximum_clock_fraction))

	def allocate(
		self,
		board: chess.Board,
		clock: ClockState,
		limits: SearchLimits,
	) -> TimeBudget:
		"""Allocate soft/hard limits from explicit move time or a reliable clock."""
		if limits.infinite:
			return TimeBudget(None, None, 0.0, "infinite", True)
		if limits.move_time_ms is not None:
			return self._explicit_budget(board, clock, limits.move_time_ms)
		remaining_ms = clock.remaining_ms
		if not clock.reliable or remaining_ms is None:
			return TimeBudget(None, None, 0.0, "configured_limits", False)
		if remaining_ms <= 0:
			return TimeBudget(0.0, 0.0, 0.0, "clock", True, use_fast_path=True)
		reserve_ms = self._reserve_ms(remaining_ms, clock)
		spendable_ms = max(0.0, remaining_ms - reserve_ms)
		minimum_allocation_ms = min(self.minimum_search_ms, spendable_ms)
		hard_ms = min(spendable_ms, max(minimum_allocation_ms, remaining_ms * self.maximum_clock_fraction + clock.increment_ms * 0.8))
		if clock.moves_to_go is not None:
			hard_ms = min(hard_ms, max(minimum_allocation_ms, remaining_ms / max(1, clock.moves_to_go) * 2.0 + clock.increment_ms))
		if remaining_ms < 1_000:
			hard_ms = min(hard_ms, max(minimum_allocation_ms, remaining_ms * 0.16))
		if remaining_ms < 250:
			hard_ms = min(hard_ms, self.fast_path_threshold_ms)
		use_fast_path = hard_ms <= self.fast_path_threshold_ms or len(list(board.legal_moves)) == 1
		return TimeBudget(
			soft_seconds=None,
			hard_seconds=hard_ms / 1000.0,
			reserved_seconds=reserve_ms / 1000.0,
			source="clock",
			reliable=True,
			use_fast_path=use_fast_path,
			urgency=1.0,
		)

	def _explicit_budget(self, board: chess.Board, clock: ClockState, move_time_ms: int) -> TimeBudget:
		"""Honour movetime while retaining a practical protocol margin."""
		if move_time_ms <= 0:
			return TimeBudget(0.0, 0.0, 0.0, "movetime", True, use_fast_path=True)
		reserve_ms = min(
			max(self.minimum_overhead_ms, clock.interface_overhead_ms, clock.recent_move_latency_ms * 1.5),
			max(0.0, move_time_ms * 0.35),
		)
		hard_ms = max(0.0, move_time_ms - reserve_ms)
		return TimeBudget(
			soft_seconds=None,
			hard_seconds=hard_ms / 1000.0,
			reserved_seconds=reserve_ms / 1000.0,
			source="movetime",
			reliable=True,
			use_fast_path=hard_ms <= self.fast_path_threshold_ms,
			urgency=1.0,
		)

	def _reserve_ms(self, remaining_ms: int, clock: ClockState) -> float:
		"""Reserve time for Python, device synchronisation and move submission."""
		requested = max(
			self.minimum_overhead_ms,
			clock.interface_overhead_ms,
			clock.recent_move_latency_ms * 1.5,
			remaining_ms * 0.012,
		)
		return min(requested, max(0.0, remaining_ms * 0.4))
