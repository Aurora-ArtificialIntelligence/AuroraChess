"""Natural-language rendering for evidence-backed AuroraChess reasoning."""

from __future__ import annotations
from aurorachess.reasoning.events import ReasoningEvent, ReasoningEventType, ReasoningTrace


# -------------------------------------------------------------------------
# Controlled Natural-Language Rendering
# -------------------------------------------------------------------------

_REASON_PHRASES = {
	"gives_check": "it gives check",
	"is_capture": "it makes a capture",
	"is_castling": "it castles",
	"is_promotion": "it promotes a pawn",
	"answers_check": "it answers the check",
	"preserves_castling": "it retains its castling rights",
}


def _join_reasons(reason_codes: tuple[str, ...]) -> str:
	"""Render only claims backed by the feature detector."""
	phrases = [_REASON_PHRASES[code] for code in reason_codes if code in _REASON_PHRASES]
	if not phrases:
		return ""
	if len(phrases) == 1:
		return phrases[0]
	return ", ".join(phrases[:-1]) + f", and {phrases[-1]}"


def render_event(event: ReasoningEvent) -> str:
	"""Render one thought without exposing diagnostic statistics or confidence."""
	reasons = _join_reasons(event.reason_codes)
	feature_note = f" {reasons.capitalize()}." if reasons else ""
	if event.event_type == ReasoningEventType.CANDIDATE_RECONSIDERED:
		alternative = event.alternative_san or event.alternative_uci or "the earlier move"
		return f"My search has shifted from {alternative} to {event.move_san}.{feature_note}"
	if event.event_type == ReasoningEventType.CANDIDATE_STRENGTHENED:
		return f"My search is focusing more on {event.move_san}.{feature_note}"
	if event.event_type == ReasoningEventType.CANDIDATE_CONFIRMED:
		return f"The search keeps returning to {event.move_san}.{feature_note}"
	if event.event_type == ReasoningEventType.MOVE_SELECTED:
		return f"I settled on {event.move_san}."
	comparison = _explain_search(event)
	return f"My search is concentrating on {event.move_san}.{comparison}{feature_note}"


def _explain_search(event: ReasoningEvent) -> str:
	"""Describe the selection evidence without inferring the network's motives."""
	facts = next((item.facts for item in event.evidence if item.source == "mcts_root_snapshot"), {})
	if facts.get("only_legal_move"):
		return " It was the only legal move."
	if event.selection_basis == "direct_policy":
		return " I used the network's move ranking to make the choice."
	if event.selection_basis == "direct_policy_sample":
		return " I sampled from the network's move preferences at this difficulty."
	if event.selection_basis == "search_sample":
		return " I sampled from the moves the search explored at this difficulty."
	visits = facts.get("candidate_visits", 0)
	comparison_visits = facts.get("comparison_visits", 0)
	alternative = facts.get("comparison_san")
	if not visits:
		if event.event_type == ReasoningEventType.MOVE_SELECTED:
			return " The search had no explored lines to compare."
		return ""
	if alternative and visits > comparison_visits:
		explanation = f" The search explored {event.move_san} more often than {alternative}, its closest alternative."
		if event.event_type == ReasoningEventType.MOVE_SELECTED and comparison_visits >= 3 and facts.get("candidate_value_advantage", 0.0) >= 0.05:
			explanation += f" It also rated the positions after {event.move_san} higher on average."
		return explanation
	if alternative and visits == comparison_visits:
		return f" The search explored {event.move_san} and {alternative} equally often."
	if not alternative:
		return f" So far the search has only explored {event.move_san}." if event.event_type != ReasoningEventType.MOVE_SELECTED else f" The search only explored {event.move_san}."
	return ""


def render_retrospective(trace: ReasoningTrace) -> str:
	"""Compose a concise retrospective instead of concatenating live thoughts."""
	selected = trace.selected_move_uci
	selected_event = next(
		(event for event in reversed(trace.events) if event.move_uci == selected),
		trace.events[-1] if trace.events else None,
	)
	if selected_event is None:
		return ""
	chosen = selected_event.move_san
	if selected_event.selection_basis == "difficulty_randomisation":
		return f"I chose {chosen} at random to match the current difficulty setting. The search did not determine the choice."
	reasons = _join_reasons(selected_event.reason_codes)
	feature_note = f" {reasons.capitalize()}." if reasons else ""
	return f"I chose {chosen}.{_explain_search(selected_event)}{feature_note}"
