"""Structured evidence and events for human-readable AuroraChess reasoning."""

from __future__ import annotations
import time
import uuid
from enum import Enum
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional


# -------------------------------------------------------------------------
# Reasoning Modes
# -------------------------------------------------------------------------

class ReasoningMode(str, Enum):
	"""Controls whether reasoning is disabled, retrospective, or streamed."""

	OFF = "off"
	FINAL = "final"
	LIVE = "live"

	@classmethod
	def parse(cls, value: ReasoningMode | str | None, *, verbose: bool = False) -> ReasoningMode:
		"""Resolve an API or CLI value while retaining the legacy verbose alias."""
		if verbose:
			return cls.LIVE
		if isinstance(value, cls):
			return value
		if value is None:
			return cls.OFF
		try:
			return cls(str(value).strip().lower())
		except ValueError as error:
			raise ValueError("reasoning must be one of: off, final, live") from error


# -------------------------------------------------------------------------
# Evidence and Reasoning Records
# -------------------------------------------------------------------------

class ReasoningEventType(str, Enum):
	"""Semantic event types emitted by the search observer."""

	CANDIDATE_EMERGED = "candidate_emerged"
	CANDIDATE_RECONSIDERED = "candidate_reconsidered"
	CANDIDATE_STRENGTHENED = "candidate_strengthened"
	CANDIDATE_CONFIRMED = "candidate_confirmed"
	MOVE_SELECTED = "move_selected"


@dataclass(frozen=True)
class ReasoningEvidence:
	"""One auditable observation supporting a reasoning event."""

	source: str
	facts: Mapping[str, Any]

	def to_dict(self) -> dict[str, Any]:
		"""Return a serialisable evidence record for diagnostic logs."""
		return {"source": self.source, "facts": dict(self.facts)}


@dataclass(frozen=True)
class ReasoningEvent:
	"""A structured, evidence-backed search observation."""

	event_type: ReasoningEventType
	move_uci: str
	move_san: str
	significance: float
	evidence: tuple[ReasoningEvidence, ...]
	reason_codes: tuple[str, ...] = ()
	selection_basis: str = "search"
	alternative_uci: Optional[str] = None
	alternative_san: Optional[str] = None
	principal_variation: tuple[str, ...] = ()
	event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
	created_at: float = field(default_factory=time.time)

	def to_dict(self) -> dict[str, Any]:
		"""Return the full provenance record for structured diagnostics."""
		return {
			"event_id": self.event_id,
			"event_type": self.event_type.value,
			"created_at": self.created_at,
			"move": {"uci": self.move_uci, "san": self.move_san},
			"alternative": (
				{"uci": self.alternative_uci, "san": self.alternative_san}
				if self.alternative_uci is not None else None
			),
			"reason_codes": list(self.reason_codes),
			"selection_basis": self.selection_basis,
			"significance": self.significance,
			"principal_variation": list(self.principal_variation),
			"evidence": [item.to_dict() for item in self.evidence],
		}


@dataclass
class ReasoningTrace:
	"""Complete structured trace for one move search."""

	mode: ReasoningMode
	events: list[ReasoningEvent] = field(default_factory=list)
	selected_move_uci: Optional[str] = None
	retrospective: Optional[str] = None

	def to_dict(self) -> dict[str, Any]:
		"""Return a serialisable trace suitable for logging or inspection."""
		return {
			"mode": self.mode.value,
			"selected_move": self.selected_move_uci,
			"retrospective": self.retrospective,
			"events": [event.to_dict() for event in self.events],
		}
