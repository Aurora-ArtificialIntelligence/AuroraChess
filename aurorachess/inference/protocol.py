"""Model-agnostic request protocol for batched AuroraChess inference."""

from __future__ import annotations
import uuid
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Callable, Generic, Optional, Protocol, Sequence, TypeVar
from aurorachess.errors import InferenceError

RequestPayload = TypeVar("RequestPayload")
ResultPayload = TypeVar("ResultPayload")
RequestPayloadContra = TypeVar("RequestPayloadContra", contravariant=True)
ResultPayloadCo = TypeVar("ResultPayloadCo", covariant=True)

# -------------------------------------------------------------------------
# Inference Request and Result Models
# -------------------------------------------------------------------------

@dataclass(frozen=True, order=True, init=False)
class InferenceBatchKey:
	"""Compatibility key used to decide which requests may share a batch."""

	model: str
	version: str
	position_schema: str
	action_schema: str

	def __init__(
		self,
		model: str,
		version: str,
		schema: Optional[str] = None,
		*,
		position_schema: Optional[str] = None,
		action_schema: Optional[str] = None,
	) -> None:
		"""Initialise explicit schema identities while accepting the legacy schema name."""
		resolved_position_schema = position_schema if position_schema is not None else schema
		resolved_action_schema = action_schema if action_schema is not None else "unspecified"
		if not model or not version or not resolved_position_schema or not resolved_action_schema:
			raise ValueError(
				"Inference batch keys require non-empty model, version, position schema, and action schema values."
			)
		object.__setattr__(self, "model", model)
		object.__setattr__(self, "version", version)
		object.__setattr__(self, "position_schema", resolved_position_schema)
		object.__setattr__(self, "action_schema", resolved_action_schema)

	@property
	def schema(self) -> str:
		"""Return the legacy alias for the position schema."""
		return self.position_schema

@dataclass(frozen=True)
class InferenceRequest(Generic[RequestPayload]):
	"""One immutable inference request with an optional monotonic deadline."""

	key: InferenceBatchKey
	payload: RequestPayload
	deadline: Optional[float] = None
	priority: int = 0
	group_id: Optional[str] = None
	request_id: str = field(default_factory=lambda: uuid.uuid4().hex)

@dataclass(frozen=True)
class InferenceResponse(Generic[ResultPayload]):
	"""Successful inference result with queue and execution provenance."""

	request_id: str
	key: InferenceBatchKey
	value: ResultPayload
	batch_id: int
	queue_seconds: float
	evaluation_seconds: float
	completed_at: float

@dataclass(frozen=True)
class BatchTelemetry:
	"""Telemetry for one evaluator invocation."""

	batch_id: int
	key: InferenceBatchKey
	batch_size: int
	completed: int
	failed: int
	cancelled: int
	expired: int
	minimum_queue_seconds: float
	maximum_queue_seconds: float
	mean_queue_seconds: float
	evaluation_seconds: float
	error_type: Optional[str] = None

@dataclass(frozen=True)
class BatcherTelemetry:
	"""Immutable aggregate snapshot of dynamic batching activity."""

	submitted: int
	rejected: int
	completed: int
	failed: int
	cancelled: int
	expired: int
	batches: int
	evaluated_requests: int
	queued_requests: int
	running_requests: int
	maximum_queue_depth: int
	total_queue_seconds: float
	total_evaluation_seconds: float
	recent_batches: tuple[BatchTelemetry, ...]

	@property
	def average_batch_size(self) -> float:
		"""Return the mean number of evaluated requests per batch."""
		return self.evaluated_requests / self.batches if self.batches else 0.0

# -------------------------------------------------------------------------
# Protocols and Request Handles
# -------------------------------------------------------------------------

class BatchEvaluator(Protocol[RequestPayloadContra, ResultPayloadCo]):
	"""Callable that evaluates one compatibility-keyed payload batch."""

	def __call__(
		self,
		key: InferenceBatchKey,
		payloads: Sequence[RequestPayloadContra],
	) -> Sequence[ResultPayloadCo]:
		"""Return exactly one result for every supplied payload."""
		...

class InferenceHandle(Generic[ResultPayload]):
	"""Cancellable handle for one accepted inference request."""

	def __init__(
		self,
		request_id: str,
		future: Future[InferenceResponse[ResultPayload]],
		cancel_callback: Callable[[], bool],
	) -> None:
		"""Initialise a handle around a private completion future."""
		self.request_id = request_id
		self._future = future
		self._cancel_callback = cancel_callback

	def cancel(self) -> bool:
		"""Cancel the request if evaluation has not started."""
		return self._cancel_callback()

	def cancelled(self) -> bool:
		"""Return whether the request was cancelled before evaluation."""
		return self._future.cancelled()

	def done(self) -> bool:
		"""Return whether a response or failure is available."""
		return self._future.done()

	def result(self, timeout: Optional[float] = None) -> InferenceResponse[ResultPayload]:
		"""Wait for and return the response, raising any evaluation failure."""
		return self._future.result(timeout=timeout)

	def exception(self, timeout: Optional[float] = None) -> Optional[BaseException]:
		"""Wait for and return the request failure, if any."""
		return self._future.exception(timeout=timeout)

class InferenceClient(Protocol[RequestPayload, ResultPayload]):
	"""Bounded submission interface shared by local and future remote clients."""

	def submit(
		self,
		request: InferenceRequest[RequestPayload],
		*,
		block: bool = False,
		timeout: Optional[float] = None,
	) -> InferenceHandle[ResultPayload]:
		"""Submit one request, optionally waiting for bounded queue capacity."""
		...

	def submit_many(
		self,
		requests: Sequence[InferenceRequest[RequestPayload]],
		*,
		block: bool = False,
		timeout: Optional[float] = None,
	) -> list[InferenceHandle[ResultPayload]]:
		"""Submit a request group while retaining individual result handles."""
		...

	def telemetry(self) -> BatcherTelemetry:
		"""Return an immutable batching telemetry snapshot."""
		...

# -------------------------------------------------------------------------
# Inference Protocol Failures
# -------------------------------------------------------------------------

class InferenceProtocolError(InferenceError):
	"""Base failure for the model-agnostic inference transport."""

	code: str
	details_default = "The inference request transport could not complete its operation."
	resolution_default = "Inspect inference batching telemetry and retry the operation with valid limits."

	def __init__(
		self,
		message: str,
		*,
		details: Optional[str] = None,
		context: Optional[dict[str, Any]] = None,
		resolution: Optional[str] = None,
	) -> None:
		"""Initialise a structured inference protocol failure."""
		if type(self) is InferenceProtocolError:
			raise TypeError("InferenceProtocolError is an abstract inference transport failure.")
		super().__init__(
			message=message,
			code=self.code,
			details=details or self.details_default,
			context=context,
			resolution=resolution or self.resolution_default,
		)

class InferenceBackpressureError(InferenceProtocolError):
	"""Raised when a bounded inference queue cannot accept more work."""

	code = "ERR-INF-004"
	details_default = "The bounded inference queue has no available submission capacity."
	resolution_default = "Retry with bounded waiting, reduce producer concurrency, or increase the configured queue capacity."

class InferenceDeadlineExceeded(InferenceProtocolError):
	"""Raised when a request cannot complete before its deadline."""

	code = "ERR-INF-005"
	details_default = "The monotonic inference deadline elapsed before a usable result was available."
	resolution_default = "Use the configured fallback move or submit a later request with a safe deadline margin."

class InferenceBatcherClosed(InferenceProtocolError):
	"""Raised when work is submitted to a closed batching service."""

	code = "ERR-INF-006"
	details_default = "The inference batching service is no longer accepting or retaining queued work."
	resolution_default = "Start a new batching service before submitting further inference requests."

class InferenceBatchEvaluationError(InferenceProtocolError):
	"""Raised when an evaluator violates the one-result-per-request contract."""

	code = "ERR-INF-007"
	details_default = "The supplied evaluator did not return exactly one result for every evaluated request."
	resolution_default = "Repair the evaluator callable so output order and result count match the input payload batch."
