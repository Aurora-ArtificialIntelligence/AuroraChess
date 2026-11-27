"""Tests for bounded in-process dynamic inference batching."""

from __future__ import annotations
import time
import threading
import pytest
from concurrent.futures import CancelledError
from aurorachess.inference.batcher import DynamicBatcher
from aurorachess.inference.protocol import (
	InferenceBackpressureError,
	InferenceBatchEvaluationError,
	InferenceBatcherClosed,
	InferenceBatchKey,
	InferenceDeadlineExceeded,
	InferenceRequest,
)

# -------------------------------------------------------------------------
# Compatible Dynamic Batch Formation
# -------------------------------------------------------------------------

def _key(
	version: str = "1",
	schema: str = "standard",
	action_schema: str = "az73",
) -> InferenceBatchKey:
	"""Build a concise compatibility key for batcher tests."""
	return InferenceBatchKey(
		model="aurora",
		version=version,
		schema=schema,
		action_schema=action_schema,
	)

def test_dynamic_batcher_combines_compatible_request_groups():
	"""Separate concurrent groups share one full compatible evaluator call."""
	batches = []
	def evaluator(key, payloads):
		batches.append((key, tuple(payloads)))
		return [value * 2 for value in payloads]
	with DynamicBatcher(evaluator, maximum_batch_size=4, maximum_delay=0.2, queue_capacity=8) as batcher:
		first = batcher.submit_many([InferenceRequest(_key(), 1, group_id="a"), InferenceRequest(_key(), 2, group_id="a")])
		second = batcher.submit_many([InferenceRequest(_key(), 3, group_id="b"), InferenceRequest(_key(), 4, group_id="b")])
		responses = [handle.result(timeout=2.0) for handle in first + second]
		telemetry = batcher.telemetry()
	assert [response.value for response in responses] == [2, 4, 6, 8]
	assert len({response.batch_id for response in responses}) == 1
	assert batches == [(_key(), (1, 2, 3, 4))]
	assert telemetry.batches == 1
	assert telemetry.average_batch_size == 4.0
	assert telemetry.completed == 4

def test_dynamic_batcher_never_mixes_incompatible_schemas():
	"""Model, version, and schema differences create separate batches."""
	batches = []
	def evaluator(key, payloads):
		batches.append((key, tuple(payloads)))
		return list(payloads)
	with DynamicBatcher(evaluator, maximum_batch_size=4, maximum_delay=0.01, queue_capacity=8) as batcher:
		first = batcher.submit(InferenceRequest(_key(schema="standard"), "a"))
		second = batcher.submit(InferenceRequest(_key(schema="crazyhouse"), "b"))
		assert first.result(timeout=2.0).value == "a"
		assert second.result(timeout=2.0).value == "b"
	assert len(batches) == 2
	assert {batch[0].schema for batch in batches} == {"standard", "crazyhouse"}

def test_dynamic_batcher_never_mixes_incompatible_action_schemas():
	"""Equal position schemas still split when action-index meanings differ."""
	batches = []
	def evaluator(key, payloads):
		batches.append((key, tuple(payloads)))
		return list(payloads)
	with DynamicBatcher(evaluator, maximum_batch_size=2, maximum_delay=0.01, queue_capacity=4) as batcher:
		first = batcher.submit(InferenceRequest(_key(action_schema="az73"), "a"))
		second = batcher.submit(InferenceRequest(_key(action_schema="other"), "b"))
		assert first.result(timeout=2.0).value == "a"
		assert second.result(timeout=2.0).value == "b"
	assert len(batches) == 2
	assert {batch[0].action_schema for batch in batches} == {"az73", "other"}

# -------------------------------------------------------------------------
# Backpressure, Cancellation, Deadlines, and Failures
# -------------------------------------------------------------------------

def test_dynamic_batcher_enforces_bounded_queue_backpressure():
	"""A full bounded queue rejects additional non-blocking submissions."""
	started = threading.Event()
	release = threading.Event()
	def evaluator(key, payloads):
		started.set()
		assert release.wait(timeout=2.0)
		return list(payloads)
	batcher = DynamicBatcher(evaluator, maximum_batch_size=1, maximum_delay=0.0, queue_capacity=1)
	try:
		first = batcher.submit(InferenceRequest(_key(), 1))
		assert started.wait(timeout=2.0)
		second = batcher.submit(InferenceRequest(_key(), 2))
		with pytest.raises(InferenceBackpressureError) as failure:
			batcher.submit(InferenceRequest(_key(), 3))
		assert failure.value.code == "ERR-INF-004"
		release.set()
		assert first.result(timeout=2.0).value == 1
		assert second.result(timeout=2.0).value == 2
		assert batcher.telemetry().rejected == 1
	finally:
		release.set()
		batcher.close(cancel_pending=True)

def test_dynamic_batcher_cancels_queued_work_before_evaluation():
	"""Cancellation removes queued work without invoking the evaluator."""
	calls = []
	def evaluator(key, payloads):
		calls.append(tuple(payloads))
		return list(payloads)
	batcher = DynamicBatcher(evaluator, maximum_batch_size=8, maximum_delay=0.2, queue_capacity=8)
	handle = batcher.submit(InferenceRequest(_key(), 1))
	assert handle.cancel()
	batcher.close()
	with pytest.raises(CancelledError):
		handle.result()
	assert calls == []
	assert batcher.telemetry().cancelled == 1

def test_dynamic_batcher_discards_results_completed_after_deadline():
	"""Late evaluator output is reported as a deadline failure, not stale data."""
	def evaluator(key, payloads):
		time.sleep(0.03)
		return list(payloads)
	with DynamicBatcher(evaluator, maximum_batch_size=1, maximum_delay=0.0, queue_capacity=2) as batcher:
		handle = batcher.submit(InferenceRequest(_key(), 1, deadline=time.monotonic() + 0.01))
		with pytest.raises(InferenceDeadlineExceeded) as failure:
			handle.result(timeout=2.0)
		assert failure.value.code == "ERR-INF-005"
		telemetry = batcher.telemetry()
	assert telemetry.expired == 1
	assert telemetry.completed == 0
	assert telemetry.recent_batches[-1].expired == 1

def test_dynamic_batcher_propagates_evaluator_failures():
	"""Every request receives the evaluator failure without killing the service."""
	def evaluator(key, payloads):
		raise ValueError("bad batch")
	with DynamicBatcher(evaluator, maximum_batch_size=2, maximum_delay=0.01, queue_capacity=4) as batcher:
		handles = batcher.submit_many([InferenceRequest(_key(), 1), InferenceRequest(_key(), 2)])
		for handle in handles:
			with pytest.raises(ValueError, match="bad batch"):
				handle.result(timeout=2.0)
		telemetry = batcher.telemetry()
	assert telemetry.failed == 2
	assert telemetry.recent_batches[-1].error_type == "ValueError"

def test_dynamic_batcher_rejects_evaluator_result_count_mismatch():
	"""Evaluator contract violations fail the whole affected batch clearly."""
	def evaluator(key, payloads):
		return []
	with DynamicBatcher(evaluator, maximum_batch_size=1, maximum_delay=0.0, queue_capacity=2) as batcher:
		handle = batcher.submit(InferenceRequest(_key(), 1))
		with pytest.raises(InferenceBatchEvaluationError) as failure:
			handle.result(timeout=2.0)
		assert failure.value.code == "ERR-INF-007"

def test_dynamic_batcher_rejects_submissions_after_close():
	"""Closed services reject new work with the dedicated structured code."""
	batcher = DynamicBatcher(lambda key, payloads: list(payloads), maximum_batch_size=1, maximum_delay=0.0, queue_capacity=1)
	batcher.close()
	with pytest.raises(InferenceBatcherClosed) as failure:
		batcher.submit(InferenceRequest(_key(), 1))
	assert failure.value.code == "ERR-INF-006"
