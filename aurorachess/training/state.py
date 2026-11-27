from __future__ import annotations
"""Atomic training boundaries, random-state capture and shared lifecycle handling."""

import os
import json
import signal
import random
import hashlib
from pathlib import Path
from typing import Any


def capture_rng() -> dict[str, Any]:
	"""Capture process-local random streams without advancing them."""
	import torch
	return {'python': random.getstate(), 'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def file_digest(path: Path) -> str:
	"""Hash a persisted snapshot with bounded memory."""
	with path.open('rb') as handle:
		digest = hashlib.sha256()
		for block in iter(lambda: handle.read(1024 * 1024), b''):
			digest.update(block)
		return digest.hexdigest()


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
	"""Publish a complete generation boundary through one atomic replacement."""
	path.parent.mkdir(parents=True, exist_ok=True)
	temporary = path.with_suffix('.tmp')
	with temporary.open('w', encoding='utf-8') as handle:
		json.dump(payload, handle, indent=2)
		handle.flush()
		os.fsync(handle.fileno())
	os.replace(temporary, path)


def run_training(owner: Any, num_generations: int | None) -> None:
	"""Run both schedulers through the same generation-boundary shutdown path."""
	if num_generations is not None and num_generations <= 0:
		owner.close()
		return
	owner._running = True
	previous = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
	def stop(signum: int, frame: Any) -> None:
		owner._running = False
	for number in previous:
		signal.signal(number, stop)
	owner._total_generations = None if num_generations is None else owner.generation + num_generations - 1
	try:
		owner.monitor.start()
		completed = 0
		while num_generations is None or completed < num_generations:
			if not all(owner.distributed_runtime.gather_objects(owner._running)):
				break
			owner.run_generation()
			owner.generation += 1
			completed += 1
	finally:
		try:
			owner.close()
		finally:
			for number, handler in previous.items():
				signal.signal(number, handler)


def restore_rng(state: dict[str, Any]) -> None:
	"""Restore process-local random streams after an isolated training phase."""
	import torch
	random.setstate(state['python'])
	torch.set_rng_state(state['torch'])
	if torch.cuda.is_available() and state.get('cuda'):
		torch.cuda.set_rng_state_all(state['cuda'])
