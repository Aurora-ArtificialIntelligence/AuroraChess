from __future__ import annotations
"""Learned search-control context, decisions, traces and conditional premoves."""

import json
import math
import threading
import contextvars
from dataclasses import asdict, dataclass
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Iterable, Mapping, Optional

import torch

from aurorachess import rules as chess

CONTROL_FEATURE_COUNT = 18
CONTROL_TRACE_SCHEMA = "aurora.controller-trace.v1"
LEAF_BATCH_BUCKETS = (1, 2, 4, 8, 16, 32)
EXPLORATION_BUCKETS = (0.70, 0.85, 1.00, 1.15, 1.30)

class SearchAction(IntEnum):
	"""Controller choice after one bounded search batch."""

	CONTINUE = 0
	STOP = 1
	DIRECT_POLICY = 2

@dataclass(frozen=True)
class SearchControlContext:
	"""Frontend-neutral live search measurements consumed by the control token."""

	remaining_clock_ms: Optional[float] = None
	increment_ms: float = 0.0
	moves_to_go: Optional[int] = None
	elapsed_search_ms: float = 0.0
	recent_inference_latency_ms: float = 0.0
	recent_mcts_latency_ms: float = 0.0
	accelerator_batch_capacity: int = 1
	root_visits: int = 0
	root_entropy: float = 0.0
	root_top_probability: float = 0.0
	policy_entropy: float = 0.0
	value_uncertainty: float = 1.0
	search_progress: float = 0.0
	clock_reliable: bool = False
	deadline_remaining_ms: Optional[float] = None
	legal_move_count: int = 0
	previous_action: SearchAction = SearchAction.CONTINUE
	batch_index: int = 0

	def normalised(self) -> torch.Tensor:
		"""Return finite, clipped float32 control-token features."""
		remaining = 0.0 if self.remaining_clock_ms is None else math.log1p(max(0.0, self.remaining_clock_ms)) / math.log1p(3_600_000.0)
		deadline = 0.0 if self.deadline_remaining_ms is None else math.log1p(max(0.0, self.deadline_remaining_ms)) / math.log1p(60_000.0)
		moves = 0.0 if self.moves_to_go is None else min(1.0, max(0.0, self.moves_to_go / 80.0))
		features = (
			remaining,
			min(1.0, math.log1p(max(0.0, self.increment_ms)) / math.log1p(60_000.0)),
			moves,
			min(1.0, math.log1p(max(0.0, self.elapsed_search_ms)) / math.log1p(60_000.0)),
			min(1.0, math.log1p(max(0.0, self.recent_inference_latency_ms)) / math.log1p(10_000.0)),
			min(1.0, math.log1p(max(0.0, self.recent_mcts_latency_ms)) / math.log1p(10_000.0)),
			min(1.0, math.log2(max(1, self.accelerator_batch_capacity)) / 10.0),
			min(1.0, math.log1p(max(0, self.root_visits)) / math.log1p(1_000_000.0)),
			min(1.0, max(0.0, self.root_entropy) / math.log(256.0)),
			min(1.0, max(0.0, self.root_top_probability)),
			min(1.0, max(0.0, self.policy_entropy) / math.log(5_000.0)),
			min(1.0, max(0.0, self.value_uncertainty)),
			min(1.0, max(0.0, self.search_progress)),
			1.0 if self.clock_reliable else 0.0,
			deadline,
			min(1.0, max(0, self.legal_move_count) / 256.0),
			float(int(self.previous_action)) / 2.0,
			min(1.0, max(0, self.batch_index) / 64.0),
		)
		return torch.tensor(features, dtype=torch.float32)

	@classmethod
	def from_search(
		cls,
		visit_distribution: Mapping[chess.Move, float],
		*,
		remaining_clock_ms: Optional[float],
		increment_ms: float,
		moves_to_go: Optional[int],
		elapsed_search_ms: float,
		recent_inference_latency_ms: float,
		recent_mcts_latency_ms: float,
		accelerator_batch_capacity: int,
		root_visits: int,
		policy_entropy: float,
		value: float,
		search_progress: float,
		clock_reliable: bool,
		deadline_remaining_ms: Optional[float],
		legal_move_count: int,
		previous_action: SearchAction,
		batch_index: int,
	) -> SearchControlContext:
		"""Build context from one root snapshot and runtime measurements."""
		probabilities = [max(0.0, float(item)) for item in visit_distribution.values()]
		total = sum(probabilities)
		if total > 0:
			probabilities = [item / total for item in probabilities]
		root_entropy = -sum(item * math.log(max(item, 1e-12)) for item in probabilities)
		root_top_probability = max(probabilities, default=0.0)
		return cls(
			remaining_clock_ms=remaining_clock_ms,
			increment_ms=increment_ms,
			moves_to_go=moves_to_go,
			elapsed_search_ms=elapsed_search_ms,
			recent_inference_latency_ms=recent_inference_latency_ms,
			recent_mcts_latency_ms=recent_mcts_latency_ms,
			accelerator_batch_capacity=accelerator_batch_capacity,
			root_visits=root_visits,
			root_entropy=root_entropy,
			root_top_probability=root_top_probability,
			policy_entropy=policy_entropy,
			value_uncertainty=max(0.0, 1.0 - abs(float(value))),
			search_progress=search_progress,
			clock_reliable=clock_reliable,
			deadline_remaining_ms=deadline_remaining_ms,
			legal_move_count=legal_move_count,
			previous_action=previous_action,
			batch_index=batch_index,
		)

@dataclass(frozen=True)
class ControlHeadOutput:
	"""Raw batched tensors emitted from the control token."""

	action_logits: torch.Tensor
	leaf_batch_logits: torch.Tensor
	exploration_logits: torch.Tensor
	clock_fraction: torch.Tensor
	clock_confidence: torch.Tensor
	premove_confidence: torch.Tensor

@dataclass(frozen=True)
class ControllerDecision:
	"""Resolved deterministic decision and calibrated scalar predictions."""

	action: SearchAction
	leaf_batch_size: int
	exploration_scale: float
	remaining_clock_fraction: float
	clock_confidence: float
	premove_confidence: float

	@classmethod
	def from_output(cls, output: ControlHeadOutput, index: int = 0) -> ControllerDecision:
		"""Resolve categorical maxima and bounded scalar heads."""
		action = SearchAction(int(torch.argmax(output.action_logits[index]).item()))
		leaf_index = int(torch.argmax(output.leaf_batch_logits[index]).item())
		exploration_index = int(torch.argmax(output.exploration_logits[index]).item())
		return cls(
			action=action,
			leaf_batch_size=LEAF_BATCH_BUCKETS[leaf_index],
			exploration_scale=EXPLORATION_BUCKETS[exploration_index],
			remaining_clock_fraction=float(output.clock_fraction[index].item()),
			clock_confidence=float(output.clock_confidence[index].item()),
			premove_confidence=float(output.premove_confidence[index].item()),
		)

@dataclass(frozen=True)
class ControllerTarget:
	"""Teacher labels separated from ordinary policy/value targets."""

	action: int
	leaf_batch_bucket: int
	exploration_bucket: int
	remaining_clock_fraction: float
	clock_confidence: float
	premove_confidence: float

@dataclass(frozen=True)
class ControllerTrace:
	"""One teacher or self-play search-control observation."""

	position_fen: str
	variant: str
	context: SearchControlContext
	target: ControllerTarget
	teacher_budget: int
	high_budget_move: str
	selected_move: str
	high_budget_value: float
	selected_value: float
	schema: str = CONTROL_TRACE_SCHEMA

	def to_dict(self) -> dict[str, object]:
		"""Return a JSON-safe trace payload."""
		payload = asdict(self)
		payload["context"]["previous_action"] = int(self.context.previous_action)  # type: ignore[index]
		return payload

	@classmethod
	def from_dict(cls, payload: Mapping[str, object]) -> ControllerTrace:
		"""Validate and restore one trace payload."""
		if payload.get("schema") != CONTROL_TRACE_SCHEMA:
			raise ValueError(f"Unsupported controller trace schema {payload.get('schema')!r}.")
		context_value = payload.get("context")
		target_value = payload.get("target")
		if not isinstance(context_value, Mapping) or not isinstance(target_value, Mapping):
			raise TypeError("Controller trace context and target must be mappings.")
		context_payload = dict(context_value)
		context_payload["previous_action"] = SearchAction(int(context_payload.get("previous_action", 0)))
		teacher_budget = payload.get("teacher_budget")
		high_budget_value = payload.get("high_budget_value")
		selected_value = payload.get("selected_value")
		if not isinstance(teacher_budget, (int, float, str)) or not isinstance(high_budget_value, (int, float, str)) or not isinstance(selected_value, (int, float, str)):
			raise TypeError("Controller trace numeric fields have invalid types.")
		return cls(
			position_fen=str(payload["position_fen"]),
			variant=str(payload["variant"]),
			context=SearchControlContext(**context_payload),
			target=ControllerTarget(**dict(target_value)),  # type: ignore[arg-type]
			teacher_budget=int(teacher_budget),
			high_budget_move=str(payload["high_budget_move"]),
			selected_move=str(payload["selected_move"]),
			high_budget_value=float(high_budget_value),
			selected_value=float(selected_value),
			schema=str(payload["schema"]),
		)

class ControllerTraceStore:
	"""Append-only JSONL persistence isolated from policy/value replay."""

	def __init__(self, path: str | Path) -> None:
		"""Initialise a trace file path."""
		self.path = Path(path)

	def append(self, traces: Iterable[ControllerTrace]) -> int:
		"""Append traces and return the count written."""
		items = list(traces)
		if not items:
			return 0
		self.path.parent.mkdir(parents=True, exist_ok=True)
		with self.path.open("a", encoding="utf-8") as handle:
			for trace in items:
				handle.write(json.dumps(trace.to_dict(), sort_keys=True, separators=(",", ":")) + "\n")
		return len(items)

	def load(self) -> list[ControllerTrace]:
		"""Load and validate every complete trace line."""
		if not self.path.exists():
			return []
		with self.path.open("r", encoding="utf-8") as handle:
			return [ControllerTrace.from_dict(json.loads(line)) for line in handle if line.strip()]

@dataclass(frozen=True)
class ConditionalPremove:
	"""Immutable responses authorised only for specified opponent replies."""

	responses: Mapping[str, str]
	confidence: float
	generation: int = 0

	def __post_init__(self) -> None:
		"""Detach and freeze the supplied reply mapping."""
		object.__setattr__(self, "responses", MappingProxyType(dict(self.responses)))

	def resolve(self, board: chess.Board, opponent_move: chess.Move) -> Optional[chess.Move]:
		"""Return the queued response only after the expected reply and a legality check."""
		response_text = self.responses.get(opponent_move.uci())
		if response_text is None:
			return None
		position = board.copy(stack=False)
		if opponent_move not in position.legal_moves:
			return None
		position.push(opponent_move)
		try:
			response = position.parse_uci(response_text)
		except ValueError:
			return None
		return response if response in position.legal_moves else None

class ConditionalPremoveSession:
	"""Cancellable background construction of one turn's conditional responses."""

	def __init__(self, board: chess.Board, confidence: float, generation: int) -> None:
		"""Initialise an unpublished session against an isolated board snapshot."""
		self._board = board.copy()
		self._position_fen = self._board.fen()
		self.confidence = float(confidence)
		self.generation = int(generation)
		self._responses: dict[str, str] = {}
		self._lock = threading.RLock()
		self._cancelled = threading.Event()
		self._finished = threading.Event()
		self._thread: Optional[threading.Thread] = None
		self._failure: Optional[BaseException] = None

	def start(
		self,
		worker: Callable[[ConditionalPremoveSession], None],
		*,
		name: Optional[str] = None,
	) -> ConditionalPremoveSession:
		"""Start the owned worker exactly once and return this session."""
		with self._lock:
			if self._thread is not None:
				raise RuntimeError("Conditional premove planning has already started.")
			context = contextvars.copy_context()
			def run() -> None:
				try:
					worker(self)
				except Exception as error:
					with self._lock:
						self._failure = error
				finally:
					self._finished.set()
			self._thread = threading.Thread(
				target=lambda: context.run(run),
				name=name or f"aurorachess-premove-{self.generation}",
				daemon=True,
			)
			self._thread.start()
		return self

	def snapshot(self) -> ConditionalPremove:
		"""Return an immutable copy of every response published so far."""
		with self._lock:
			return ConditionalPremove(dict(self._responses), self.confidence, self.generation)

	def resolve(self, board: chess.Board, opponent_move: chess.Move) -> Optional[chess.Move]:
		"""Resolve an exact reply only when the session still names this position."""
		if board.fen() != self._position_fen:
			return None
		return self.snapshot().resolve(board, opponent_move)

	def cancel(self, wait: bool = True) -> ConditionalPremove:
		"""Cancel outstanding work, optionally join it, and return completed responses."""
		self._cancelled.set()
		thread = self._thread
		if wait and thread is not None and thread is not threading.current_thread():
			thread.join()
		return self.snapshot()

	def done(self) -> bool:
		"""Return whether the background worker has finished."""
		return self._finished.is_set()

	def wait(self, timeout: Optional[float] = None) -> bool:
		"""Wait for completion and return whether the worker finished in time."""
		return self._finished.wait(timeout)

	@property
	def failure(self) -> Optional[BaseException]:
		"""Return the worker failure retained for diagnostics, if any."""
		with self._lock:
			return self._failure

	def should_stop(self) -> bool:
		"""Return whether the owner has cancelled speculative work."""
		return self._cancelled.is_set()

	def publish(self, opponent_move: chess.Move, response: chess.Move) -> bool:
		"""Atomically publish one freshly revalidated conditional response."""
		if self._cancelled.is_set():
			return False
		position = self._board.copy()
		if opponent_move not in position.legal_moves:
			return False
		position.push(opponent_move)
		if response not in position.legal_moves:
			return False
		return self._publish_validated(opponent_move, response)

	def _publish_validated(self, opponent_move: chess.Move, response: chess.Move) -> bool:
		"""Publish a response already validated against the session's isolated board."""
		with self._lock:
			if self._cancelled.is_set():
				return False
			self._responses[opponent_move.uci()] = response.uci()
		return True

__all__ = [
	"CONTROL_FEATURE_COUNT", "CONTROL_TRACE_SCHEMA", "ConditionalPremove", "ConditionalPremoveSession",
	"ControlHeadOutput", "ControllerDecision", "ControllerTarget", "ControllerTrace",
	"ControllerTraceStore", "EXPLORATION_BUCKETS", "LEAF_BATCH_BUCKETS",
	"SearchAction", "SearchControlContext",
]
