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
	"preserves_castling": "it keeps castling available",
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
	if event.event_type == ReasoningEventType.CANDIDATE_RECONSIDERED:
		alternative = event.alternative_san or event.alternative_uci or "the earlier move"
		if reasons:
			return f"I have shifted from {alternative} to {event.move_san}. {event.move_san} stands out because {reasons}."
		return f"I have shifted from {alternative} to {event.move_san} because its continuations are holding up better in the search."
	if event.event_type == ReasoningEventType.CANDIDATE_STRENGTHENED:
		if reasons:
			return f"{event.move_san} is becoming more convincing because {reasons}."
		return f"{event.move_san} is becoming more convincing as its continuations hold up in the search."
	if event.event_type == ReasoningEventType.CANDIDATE_CONFIRMED:
		if reasons:
			return f"The search keeps returning to {event.move_san}, particularly because {reasons}."
		return f"The search keeps returning to {event.move_san}; I have not found a more convincing continuation."
	if event.event_type == ReasoningEventType.MOVE_SELECTED:
		return f"I settled on {event.move_san}."
	if reasons:
		return f"{event.move_san} looks interesting because {reasons}."
	return f"My search is concentrating on {event.move_san}."


def render_retrospective(trace: ReasoningTrace) -> str:
	"""Compose a concise retrospective instead of concatenating live thoughts."""
	selected = trace.selected_move_uci
	selected_event = next(
		(event for event in reversed(trace.events) if event.move_uci == selected),
		trace.events[-1] if trace.events else None,
	)
	if selected_event is None:
		return "I chose the move whose resulting positions my search preferred."
	chosen = selected_event.move_san
	if selected_event.selection_basis == "difficulty_randomisation":
		return f"I chose {chosen} to match the current difficulty setting; it was a legal alternative rather than my search's first choice."
	reasons = _join_reasons(selected_event.reason_codes)
	alternative_event = next(
		(
			event for event in reversed(trace.events)
			if event.alternative_uci is not None and event.move_uci == selected
		),
		None,
	)
	if alternative_event is not None:
		alternative = alternative_event.alternative_san or alternative_event.alternative_uci
		if reasons:
			return f"I considered {alternative}, but its continuations held up less well. I chose {chosen} because {reasons} and the search preferred the resulting positions."
		return f"I considered {alternative}, but its continuations held up less well. I chose {chosen} because the search consistently preferred the resulting positions."
	if reasons:
		return f"I chose {chosen} because {reasons} and its continuations remained the most convincing in my search."
	return f"I chose {chosen} because its continuations remained the most convincing in my search."
