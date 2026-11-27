"""Selective search-snapshot observer for evidence-backed reasoning traces."""

from __future__ import annotations
import logging
from aurorachess import rules as chess
from dataclasses import dataclass
from typing import Any, Callable, Optional
from aurorachess.logging import log_event
from aurorachess.reasoning.events import (
	ReasoningEvidence,
	ReasoningEvent,
	ReasoningEventType,
	ReasoningMode,
	ReasoningTrace,
)
from aurorachess.reasoning.features import MoveFeatures, detect_move_features
from aurorachess.reasoning.pv import extract_principal_variation
from aurorachess.reasoning.renderer import render_event, render_retrospective

logger = logging.getLogger(__name__)
_VISIT_SHARE_CHANGE_THRESHOLD = 0.12


# -------------------------------------------------------------------------
# Search Snapshot Observer
# -------------------------------------------------------------------------

@dataclass(frozen=True)
class _Candidate:
	"""Internal candidate snapshot retained solely as diagnostic evidence."""

	move: chess.Move
	visits: int
	prior: float
	value: float
	share: float


class SearchReasoningObserver:
	"""Select a few significant, non-repetitive thoughts from MCTS snapshots."""

	def __init__(
		self,
		board: chess.Board,
		mode: ReasoningMode | str,
		output: Optional[Callable[[str], None]] = None,
		*,
		minimum_live_thoughts: int = 2,
		maximum_live_thoughts: int = 6,
	) -> None:
		"""Initialise one observer for one move search."""
		self.board = board.copy(stack=False)
		self.mode = ReasoningMode.parse(mode)
		self.output = output or print
		self.minimum_live_thoughts = max(0, min(minimum_live_thoughts, maximum_live_thoughts))
		self.maximum_live_thoughts = max(1, maximum_live_thoughts)
		self.trace = ReasoningTrace(self.mode)
		self._last_candidates: list[_Candidate] = []
		self._last_top_share = 0.0
		self._deduplication_keys: set[tuple[str, str, Optional[str]]] = set()
		self._thought_count = 0
		self._live_count = 0

	def observe(
		self,
		board: chess.Board,
		root_node: Any,
		current_depth: int,
		target_depth: int,
		evaluation: float,
		*args: Any,
	) -> Optional[ReasoningEvent]:
		"""Inspect one MCTS callback snapshot and emit only meaningful changes."""
		if self.mode == ReasoningMode.OFF:
			return None
		candidates = self._candidates(root_node)
		if not candidates:
			return None
		top = candidates[0]
		previous_top = self._last_candidates[0] if self._last_candidates else None
		event_type: Optional[ReasoningEventType] = None
		significance = 0.0
		alternative: Optional[_Candidate] = None
		if previous_top is None:
			event_type = ReasoningEventType.CANDIDATE_EMERGED
			significance = 0.55 + min(0.35, top.share)
		elif previous_top.move != top.move:
			event_type = ReasoningEventType.CANDIDATE_RECONSIDERED
			significance = 0.75 + min(0.2, abs(top.share - previous_top.share))
			alternative = previous_top
		elif top.share - self._last_top_share >= _VISIT_SHARE_CHANGE_THRESHOLD:
			event_type = ReasoningEventType.CANDIDATE_STRENGTHENED
			significance = 0.6 + min(0.3, top.share - self._last_top_share)
		elif current_depth >= target_depth and self._live_count < self.minimum_live_thoughts:
			event_type = ReasoningEventType.CANDIDATE_CONFIRMED
			significance = 0.55
		self._last_candidates = candidates
		self._last_top_share = top.share
		if event_type is None:
			return None
		return self._record_event(
			board,
			root_node,
			top,
			event_type,
			significance,
			alternative=alternative,
			current_depth=current_depth,
			target_depth=target_depth,
			evaluation=evaluation,
		)

	def finish(
		self,
		selected_move: chess.Move,
		root_node: Any,
		*,
		selection_basis: str = "search",
	) -> ReasoningTrace:
		"""Finalise provenance and render a newly composed retrospective."""
		if self.mode == ReasoningMode.OFF:
			return self.trace
		candidates = self._candidates(root_node)
		selected = next((candidate for candidate in candidates if candidate.move == selected_move), None)
		if selected is None:
			selected = _Candidate(selected_move, 0, 0.0, 0.0, 0.0)
		if self._thought_count == 0:
			self._record_event(
				self.board,
				root_node,
				selected,
				ReasoningEventType.CANDIDATE_EMERGED,
				0.55,
			)
		while self._thought_count < self.minimum_live_thoughts:
			before = self._thought_count
			self._record_event(
				self.board,
				root_node,
				selected,
				ReasoningEventType.CANDIDATE_CONFIRMED,
				0.55,
				alternative=self._last_candidates[0] if self._last_candidates and self._last_candidates[0].move != selected_move else None,
			)
			if self._thought_count == before:
				break
		selection_event = self._make_event(
			self.board,
			root_node,
			selected,
			ReasoningEventType.MOVE_SELECTED,
			1.0,
			alternative=self._last_candidates[0] if self._last_candidates and self._last_candidates[0].move != selected_move else None,
			selection_basis=selection_basis,
		)
		self.trace.events.append(selection_event)
		self.trace.selected_move_uci = selected_move.uci()
		self.trace.retrospective = render_retrospective(self.trace)
		self._log_event(selection_event, displayed=False)
		log_event(
			logger,
			logging.DEBUG,
			"reasoning.trace_completed",
			"Completed evidence-backed move reasoning trace.",
			reasoning_trace=self.trace.to_dict(),
		)
		if self.mode in {ReasoningMode.FINAL, ReasoningMode.LIVE} and self.trace.retrospective:
			self.output(self.trace.retrospective)
		return self.trace

	def _candidates(self, root_node: Any) -> list[_Candidate]:
		"""Extract stable root-candidate evidence from an MCTS node."""
		children = getattr(root_node, "children", None) or {}
		total_visits = sum(max(0, int(getattr(child, "visit_count", 0))) for child in children.values())
		candidates = [
			_Candidate(
				move=move,
				visits=max(0, int(getattr(child, "visit_count", 0))),
				prior=float(getattr(child, "prior", 0.0)),
				value=float(getattr(child, "q_value", 0.0)),
				share=max(0, int(getattr(child, "visit_count", 0))) / max(1, total_visits),
			)
			for move, child in children.items()
		]
		return sorted(candidates, key=lambda item: (item.visits, item.prior), reverse=True)

	def _record_event(
		self,
		board: chess.Board,
		root_node: Any,
		candidate: _Candidate,
		event_type: ReasoningEventType,
		significance: float,
		*,
		alternative: Optional[_Candidate] = None,
		current_depth: Optional[int] = None,
		target_depth: Optional[int] = None,
		evaluation: Optional[float] = None,
	) -> Optional[ReasoningEvent]:
		"""Deduplicate, retain and optionally display one selected event."""
		key = (event_type.value, candidate.move.uci(), alternative.move.uci() if alternative else None)
		if key in self._deduplication_keys or self._thought_count >= self.maximum_live_thoughts:
			return None
		event = self._make_event(
			board,
			root_node,
			candidate,
			event_type,
			significance,
			alternative=alternative,
			current_depth=current_depth,
			target_depth=target_depth,
			evaluation=evaluation,
		)
		self._deduplication_keys.add(key)
		self.trace.events.append(event)
		self._thought_count += 1
		displayed = self.mode == ReasoningMode.LIVE
		if displayed:
			self.output(render_event(event))
			self._live_count += 1
		self._log_event(event, displayed=displayed)
		return event

	def _make_event(
		self,
		board: chess.Board,
		root_node: Any,
		candidate: _Candidate,
		event_type: ReasoningEventType,
		significance: float,
		*,
		alternative: Optional[_Candidate] = None,
		current_depth: Optional[int] = None,
		target_depth: Optional[int] = None,
		evaluation: Optional[float] = None,
		selection_basis: str = "search",
	) -> ReasoningEvent:
		"""Build an event whose explanatory claims all have explicit evidence."""
		features = detect_move_features(board, candidate.move)
		move_san = self._san(board, candidate.move)
		alternative_san = self._san(board, alternative.move) if alternative is not None else None
		pv = extract_principal_variation(root_node, board, max_depth=6)
		search_facts = {
			"candidate_move": candidate.move.uci(),
			"candidate_visits": candidate.visits,
			"candidate_visit_share": candidate.share,
			"candidate_prior": candidate.prior,
			"candidate_value": candidate.value,
			"current_depth": current_depth,
			"target_depth": target_depth,
			"root_evaluation": evaluation,
		}
		selection_facts = {
			"trigger": event_type.value,
			"significance": min(1.0, max(0.0, significance)),
			"visit_share_change_threshold": (
				_VISIT_SHARE_CHANGE_THRESHOLD
				if event_type == ReasoningEventType.CANDIDATE_STRENGTHENED else None
			),
			"thought_budget_position": self._thought_count + 1,
			"thought_budget_maximum": self.maximum_live_thoughts,
			"deduplicated": False,
		}
		return ReasoningEvent(
			event_type=event_type,
			move_uci=candidate.move.uci(),
			move_san=move_san,
			significance=min(1.0, max(0.0, significance)),
			selection_basis=selection_basis,
			evidence=(
				ReasoningEvidence("mcts_root_snapshot", search_facts),
				ReasoningEvidence("objective_move_features", features.to_dict()),
				ReasoningEvidence("principal_variation", {"moves": [move.uci() for move in pv]}),
				ReasoningEvidence("thought_selection", selection_facts),
			),
			reason_codes=features.reason_codes,
			alternative_uci=alternative.move.uci() if alternative is not None else None,
			alternative_san=alternative_san,
			principal_variation=tuple(move.uci() for move in pv),
		)

	@staticmethod
	def _san(board: chess.Board, move: chess.Move) -> str:
		"""Render a legal move in SAN, retaining UCI as a safe fallback."""
		try:
			return board.san(move)
		except (AssertionError, ValueError):
			return move.uci()

	@staticmethod
	def _log_event(event: ReasoningEvent, *, displayed: bool) -> None:
		"""Persist full provenance without exposing it in ordinary output."""
		log_event(
			logger,
			logging.DEBUG,
			"reasoning.event_selected",
			"Selected an evidence-backed reasoning event.",
			displayed=displayed,
			reasoning_event=event.to_dict(),
		)
