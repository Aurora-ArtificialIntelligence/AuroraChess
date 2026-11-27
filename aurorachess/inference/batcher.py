"""Bounded in-process dynamic inference batching for AuroraChess."""

from __future__ import annotations
import time
import threading
from collections import defaultdict, deque
from concurrent.futures import Future
from dataclasses import dataclass
from math import inf
from typing import Generic, Optional, Sequence, TypeVar, cast
from aurorachess.inference.protocol import (
	BatchEvaluator,
	BatchTelemetry,
	BatcherTelemetry,
	InferenceBackpressureError,
	InferenceBatchEvaluationError,
	InferenceBatcherClosed,
	InferenceBatchKey,
	InferenceDeadlineExceeded,
	InferenceHandle,
	InferenceRequest,
	InferenceResponse,
)

RequestPayload = TypeVar("RequestPayload")
ResultPayload = TypeVar("ResultPayload")

@dataclass
class _Pending(Generic[RequestPayload, ResultPayload]):
	"""Private queued request state owned by the batching thread."""

	request: InferenceRequest[RequestPayload]
	future: Future[InferenceResponse[ResultPayload]]
	submitted_at: float
	sequence: int

# -------------------------------------------------------------------------
# Dynamic Batching Service
# -------------------------------------------------------------------------

class DynamicBatcher(Generic[RequestPayload, ResultPayload]):
	"""Combine compatible concurrent requests into bounded evaluator batches."""

	def __init__(
		self,
		evaluator: BatchEvaluator[RequestPayload, ResultPayload],
		*,
		maximum_batch_size: int,
		maximum_delay: float,
		queue_capacity: int,
		telemetry_history: int = 128,
		name: str = "aurorachess-inference",
		autostart: bool = True,
	) -> None:
		"""Initialise one model-agnostic in-process inference service."""
		if maximum_batch_size <= 0:
			raise ValueError("maximum_batch_size must be positive.")
		if maximum_delay < 0:
			raise ValueError("maximum_delay cannot be negative.")
		if queue_capacity <= 0:
			raise ValueError("queue_capacity must be positive.")
		if telemetry_history <= 0:
			raise ValueError("telemetry_history must be positive.")
		self._evaluator = evaluator
		self.maximum_batch_size = maximum_batch_size
		self.maximum_delay = maximum_delay
		self.queue_capacity = queue_capacity
		self._condition = threading.Condition()
		self._pending: list[_Pending[RequestPayload, ResultPayload]] = []
		self._recent_batches: deque[BatchTelemetry] = deque(maxlen=telemetry_history)
		self._thread = threading.Thread(target=self._run, name=name, daemon=True)
		self._started = False
		self._accepting = True
		self._closing = False
		self._sequence = 0
		self._batch_id = 0
		self._submitted = 0
		self._rejected = 0
		self._completed = 0
		self._failed = 0
		self._cancelled = 0
		self._expired = 0
		self._batches = 0
		self._evaluated_requests = 0
		self._running_requests = 0
		self._maximum_queue_depth = 0
		self._total_queue_seconds = 0.0
		self._total_evaluation_seconds = 0.0
		if autostart:
			self.start()

	def start(self) -> None:
		"""Start the private evaluator thread exactly once."""
		with self._condition:
			if self._started:
				return
			if self._closing:
				raise InferenceBatcherClosed("Cannot start a batching service after it has closed.")
			self._started = True
			self._thread.start()

	def submit(
		self,
		request: InferenceRequest[RequestPayload],
		*,
		block: bool = False,
		timeout: Optional[float] = None,
	) -> InferenceHandle[ResultPayload]:
		"""Submit one request with explicit bounded-queue backpressure."""
		if timeout is not None and timeout < 0:
			raise ValueError("timeout cannot be negative.")
		started_waiting = time.monotonic()
		wait_deadline = started_waiting + timeout if timeout is not None else None
		with self._condition:
			if not self._accepting:
				self._rejected += 1
				raise InferenceBatcherClosed("The inference batching service is closed.")
			while len(self._pending) >= self.queue_capacity:
				if not block:
					self._rejected += 1
					raise InferenceBackpressureError("The bounded inference queue is full.")
				now = time.monotonic()
				remaining_limits = [limit - now for limit in (wait_deadline, request.deadline) if limit is not None]
				remaining = min(remaining_limits) if remaining_limits else None
				if remaining is not None and remaining <= 0:
					if request.deadline is not None and request.deadline <= now:
						self._expired += 1
						raise InferenceDeadlineExceeded("The inference request deadline passed while waiting for queue capacity.")
					self._rejected += 1
					raise InferenceBackpressureError("Queue capacity did not become available before the submission timeout.")
				self._condition.wait(timeout=remaining)
				if not self._accepting:
					self._rejected += 1
					raise InferenceBatcherClosed("The inference batching service closed while submission was waiting.")
			now = time.monotonic()
			if request.deadline is not None and request.deadline <= now:
				self._expired += 1
				raise InferenceDeadlineExceeded("The inference request deadline passed before queue admission.")
			future: Future[InferenceResponse[ResultPayload]] = Future()
			self._sequence += 1
			pending = _Pending(request=request, future=future, submitted_at=now, sequence=self._sequence)
			self._pending.append(pending)
			self._submitted += 1
			self._maximum_queue_depth = max(self._maximum_queue_depth, len(self._pending))
			self._condition.notify_all()
		return InferenceHandle(
			request.request_id,
			future,
			lambda: self._cancel(pending),
		)

	def submit_many(
		self,
		requests: Sequence[InferenceRequest[RequestPayload]],
		*,
		block: bool = False,
		timeout: Optional[float] = None,
	) -> list[InferenceHandle[ResultPayload]]:
		"""Submit one group while allowing compatible groups to share a batch."""
		started = time.monotonic()
		handles = []
		for request in requests:
			remaining = None if timeout is None else max(0.0, timeout - (time.monotonic() - started))
			handles.append(self.submit(request, block=block, timeout=remaining))
		return handles

	def telemetry(self) -> BatcherTelemetry:
		"""Return an immutable snapshot of queue and batch measurements."""
		with self._condition:
			return BatcherTelemetry(
				submitted=self._submitted,
				rejected=self._rejected,
				completed=self._completed,
				failed=self._failed,
				cancelled=self._cancelled,
				expired=self._expired,
				batches=self._batches,
				evaluated_requests=self._evaluated_requests,
				queued_requests=len(self._pending),
				running_requests=self._running_requests,
				maximum_queue_depth=self._maximum_queue_depth,
				total_queue_seconds=self._total_queue_seconds,
				total_evaluation_seconds=self._total_evaluation_seconds,
				recent_batches=tuple(self._recent_batches),
			)

	def close(self, *, wait: bool = True, cancel_pending: bool = False) -> None:
		"""Stop accepting work, optionally fail queued requests, and close."""
		with self._condition:
			if self._closing:
				thread = self._thread
			else:
				self._accepting = False
				self._closing = True
				thread = self._thread
				if cancel_pending or not self._started:
					for pending in self._pending:
						if not pending.future.done():
							pending.future.set_exception(InferenceBatcherClosed("The request was cancelled during batching-service shutdown."))
							self._cancelled += 1
					self._pending.clear()
				self._condition.notify_all()
		if wait and self._started and thread is not threading.current_thread():
			thread.join()

	def __enter__(self) -> DynamicBatcher[RequestPayload, ResultPayload]:
		"""Return this running service for context-manager use."""
		self.start()
		return self

	def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
		"""Drain accepted requests and close the service."""
		self.close()

	def _cancel(self, pending: _Pending[RequestPayload, ResultPayload]) -> bool:
		"""Cancel one queued future and wake the batching scheduler."""
		cancelled = pending.future.cancel()
		if cancelled:
			with self._condition:
				self._condition.notify_all()
		return cancelled

	def _run(self) -> None:
		"""Schedule compatible requests until the service has drained and closed."""
		while True:
			with self._condition:
				batch = self._wait_for_batch()
				if batch is None:
					return
			self._evaluate(batch)

	def _wait_for_batch(self) -> Optional[list[_Pending[RequestPayload, ResultPayload]]]:
		"""Wait under the condition lock until one compatible batch is ready."""
		while True:
			now = time.monotonic()
			self._discard_unserviceable(now)
			if not self._pending:
				if self._closing:
					return None
				self._condition.wait()
				continue
			batch = self._select_ready_batch(now)
			if batch:
				selected_sequences = {pending.sequence for pending in batch}
				self._pending = [pending for pending in self._pending if pending.sequence not in selected_sequences]
				self._condition.notify_all()
				return batch
			wake_at = min(
				min(pending.submitted_at + self.maximum_delay for pending in self._pending),
				min((pending.request.deadline for pending in self._pending if pending.request.deadline is not None), default=inf),
			)
			self._condition.wait(timeout=max(0.0, wake_at - now))

	def _discard_unserviceable(self, now: float) -> None:
		"""Discard cancelled and expired queued requests before scheduling."""
		serviceable = []
		for pending in self._pending:
			if pending.future.cancelled():
				self._cancelled += 1
				continue
			deadline = pending.request.deadline
			if deadline is not None and deadline <= now:
				pending.future.set_exception(InferenceDeadlineExceeded("The inference request expired while queued."))
				self._expired += 1
				continue
			serviceable.append(pending)
		if len(serviceable) != len(self._pending):
			self._pending = serviceable
			self._condition.notify_all()

	def _select_ready_batch(self, now: float) -> list[_Pending[RequestPayload, ResultPayload]]:
		"""Choose one ready compatibility group using deadline and priority order."""
		groups: dict[InferenceBatchKey, list[_Pending[RequestPayload, ResultPayload]]] = defaultdict(list)
		for pending in self._pending:
			groups[pending.request.key].append(pending)
		ready_groups = []
		for key, requests in groups.items():
			oldest = min(pending.submitted_at for pending in requests)
			earliest_deadline = min(
				(pending.request.deadline for pending in requests if pending.request.deadline is not None),
				default=inf,
			)
			ready = (
				self._closing
				or len(requests) >= self.maximum_batch_size
				or oldest + self.maximum_delay <= now
				or earliest_deadline <= now + self.maximum_delay
			)
			if ready:
				highest_priority = max(pending.request.priority for pending in requests)
				ready_groups.append((earliest_deadline, -highest_priority, oldest, key, requests))
		if not ready_groups:
			return []
		_, _, _, _, selected = min(ready_groups, key=lambda item: item[:4])
		selected.sort(
			key=lambda pending: (
				-pending.request.priority,
				pending.request.deadline if pending.request.deadline is not None else inf,
				pending.sequence,
			)
		)
		return selected[:self.maximum_batch_size]

	def _evaluate(self, batch: list[_Pending[RequestPayload, ResultPayload]]) -> None:
		"""Evaluate one selected batch and complete each request independently."""
		started = time.monotonic()
		active = []
		cancelled = 0
		for pending in batch:
			if pending.future.set_running_or_notify_cancel():
				active.append(pending)
			else:
				cancelled += 1
		with self._condition:
			self._cancelled += cancelled
			self._running_requests += len(active)
		if not active:
			return
		key = active[0].request.key
		error: Optional[BaseException] = None
		results: list[ResultPayload] = []
		try:
			results = list(self._evaluator(key, [pending.request.payload for pending in active]))
			if len(results) != len(active):
				raise InferenceBatchEvaluationError(
					f"Evaluator returned {len(results)} results for {len(active)} requests."
				)
		except Exception as failure:
			error = failure
		finished = time.monotonic()
		evaluation_seconds = finished - started
		completed = 0
		failed = 0
		expired = 0
		queue_times = [started - pending.submitted_at for pending in active]
		deliveries: list[tuple[_Pending[RequestPayload, ResultPayload], ResultPayload | BaseException, bool]] = []
		if error is not None:
			for pending in active:
				deliveries.append((pending, error, False))
				failed += 1
		else:
			for pending, result in zip(active, results):
				deadline = pending.request.deadline
				if deadline is not None and finished > deadline:
					deliveries.append((pending, InferenceDeadlineExceeded("The inference result completed after its deadline."), False))
					expired += 1
					continue
				deliveries.append((pending, result, True))
				completed += 1
		with self._condition:
			self._batch_id += 1
			batch_id = self._batch_id
			self._batches += 1
			self._evaluated_requests += len(active)
			self._running_requests -= len(active)
			self._completed += completed
			self._failed += failed
			self._expired += expired
			self._total_queue_seconds += sum(queue_times)
			self._total_evaluation_seconds += evaluation_seconds
			self._recent_batches.append(BatchTelemetry(
				batch_id=self._batch_id,
				key=key,
				batch_size=len(active),
				completed=completed,
				failed=failed,
				cancelled=cancelled,
				expired=expired,
				minimum_queue_seconds=min(queue_times),
				maximum_queue_seconds=max(queue_times),
				mean_queue_seconds=sum(queue_times) / len(queue_times),
				evaluation_seconds=evaluation_seconds,
				error_type=type(error).__name__ if error is not None else None,
			))
			self._condition.notify_all()
		for pending, delivery, succeeded in deliveries:
			if succeeded:
				pending.future.set_result(InferenceResponse(
					request_id=pending.request.request_id,
					key=pending.request.key,
					value=cast(ResultPayload, delivery),
					batch_id=batch_id,
					queue_seconds=started - pending.submitted_at,
					evaluation_seconds=evaluation_seconds,
					completed_at=finished,
				))
			else:
				assert isinstance(delivery, BaseException)
				pending.future.set_exception(delivery)
