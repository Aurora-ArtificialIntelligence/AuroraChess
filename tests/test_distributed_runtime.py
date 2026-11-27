"""Tests for distributed boundaries and checkpoint publication."""

from __future__ import annotations
import hashlib
import os
import stat
import sys
import torch
import pytest
import subprocess
from pathlib import Path
from types import SimpleNamespace
from aurorachess.config import DistributedConfig
from aurorachess.config.device import DeviceManager
from aurorachess.distributed import CheckpointPublicationRegistry, DistributedRuntime, LocalWorker
from aurorachess.errors import DistributedError

# -------------------------------------------------------------------------
# Distributed Runtime and Publication Tests
# -------------------------------------------------------------------------

def test_disabled_distributed_runtime_is_an_inert_boundary() -> None:
	"""A one-process runtime leaves models and global process state untouched."""
	runtime = DistributedRuntime(DistributedConfig(enabled=False), DeviceManager(device_override="cpu"))
	state = runtime.initialise()
	marker = object()
	assert not state.enabled
	assert state.world_size == 1
	assert state.backend == "gloo"
	assert runtime.wrap_model(marker) is marker
	runtime.barrier()
	runtime.close()

def test_checkpoint_publication_is_versioned_hashed_and_acknowledged(tmp_path) -> None:
	"""Workers can identify an immutable publication before switching models."""
	checkpoint = tmp_path / "generation.pt"
	checkpoint.write_bytes(b"aurora-checkpoint")
	registry = CheckpointPublicationRegistry()
	first = registry.publish(checkpoint)
	second = registry.publish(checkpoint)
	checkpoint.write_bytes(b"mutated-source")
	registry.acknowledge("worker-1", second.version)
	assert first.version == 1
	assert second.version == 2
	assert second.sha256 == hashlib.sha256(b"aurora-checkpoint").hexdigest()
	assert Path(first.path) != checkpoint
	assert Path(second.path) != checkpoint
	assert Path(first.path).read_bytes() == b"aurora-checkpoint"
	assert Path(second.path).read_bytes() == b"aurora-checkpoint"
	assert not Path(first.path).stat().st_mode & stat.S_IWUSR
	assert registry.current() == second
	assert registry.acknowledged_workers(second.version) == frozenset({"worker-1"})

def test_local_worker_requires_real_callbacks_and_checkpoint(tmp_path) -> None:
	"""The local protocol performs work instead of silently returning empty data."""
	worker = LocalWorker()
	with pytest.raises(DistributedError) as missing_generator:
		worker.generate_games(1)
	assert missing_generator.value.code == "ERR-DIS-003"
	with pytest.raises(DistributedError) as missing_checkpoint:
		worker.update_model(str(tmp_path / "missing.pt"))
	assert missing_checkpoint.value.code == "ERR-DIS-001"
	checkpoint = tmp_path / "model.pt"
	checkpoint.write_bytes(b"model")
	updated = []
	worker = LocalWorker(
		game_generator=lambda count: list(range(count)),
		model_updater=updated.append,
	)
	worker.update_model(str(checkpoint))
	assert worker.get_model_version() == 1
	assert updated == [str(checkpoint)]
	assert worker.generate_games(3) == [0, 1, 2]

def test_distributed_configuration_defaults_to_a_portable_backend() -> None:
	"""Backend auto-selection is the default so CPU fallback does not attempt NCCL."""
	assert DistributedConfig().backend == "auto"

def test_distributed_runtime_moves_accelerator_model_to_local_rank(monkeypatch) -> None:
	"""DDP wrapping places model parameters on the rank device before passing device IDs."""
	class RecordingModel:
		def __init__(self) -> None:
			self.device = None
		def to(self, device):
			self.device = device
			return self
	model = RecordingModel()
	device_manager = SimpleNamespace(is_gpu=True, device=torch.device("cuda"))
	runtime = DistributedRuntime(
		DistributedConfig(enabled=True, backend="gloo", world_size=2, rank=1),
		device_manager,
	)
	monkeypatch.setattr(runtime, "initialise", lambda: runtime.state)
	captured = {}
	def fake_ddp(wrapped_model, **kwargs):
		captured.update(kwargs)
		return wrapped_model
	monkeypatch.setattr("aurorachess.distributed.runtime.DistributedDataParallel", fake_ddp)
	assert runtime.wrap_model(model) is model
	assert model.device == torch.device("cuda:1")
	assert captured == {"device_ids": [1], "output_device": 1}

def test_two_process_cpu_gloo_gradient_smoke(tmp_path) -> None:
	"""Two torchrun ranks complete one synchronised CPU gradient update."""
	if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
		pytest.skip("PyTorch Gloo is unavailable")
	marker = tmp_path / "ddp-ok.txt"
	environment = os.environ.copy()
	environment["AURORA_DDP_SMOKE_OUTPUT"] = str(marker)
	worker = Path(__file__).with_name("ddp_smoke_worker.py")
	completed = subprocess.run(
		[sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", str(worker)],
		cwd=Path(__file__).parents[1],
		env=environment,
		capture_output=True,
		text=True,
		timeout=60,
		check=False,
	)
	assert completed.returncode == 0, completed.stdout + completed.stderr
	assert marker.read_text(encoding="utf-8") == "ok\n"
