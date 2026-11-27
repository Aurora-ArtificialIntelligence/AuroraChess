"""Tests for portable AuroraChess runtime selection and policies."""

from __future__ import annotations
import random
import torch
import pytest
from dataclasses import FrozenInstanceError
from aurorachess.errors import DeviceError
from aurorachess.config.device import DeviceManager
from aurorachess.runtime import BackendKind, DeterminismPolicy, PrecisionMode, PrecisionPolicy
from aurorachess.runtime import apply_runtime_policy, parse_device_request, resolve_runtime_context

# -------------------------------------------------------------------------
# Device Parsing and Backend Resolution
# -------------------------------------------------------------------------

def test_device_request_parser_accepts_every_public_spelling():
	"""The central parser recognises all documented device families."""
	assert parse_device_request("cpu").kind == "cpu"
	assert parse_device_request("auto").kind == "auto"
	assert parse_device_request("cuda:1").index == 1
	assert parse_device_request("rocm:2").index == 2
	assert parse_device_request("gpu:3").index == 3

@pytest.mark.parametrize("requested", ["", "cuda:-1", "cpu:0", "auto:0", "mps", "cuda:any"])
def test_device_request_parser_rejects_ambiguous_or_unsupported_values(requested):
	"""Invalid device values fail before any backend probing occurs."""
	with pytest.raises(DeviceError):
		parse_device_request(requested)

def test_cpu_runtime_context_is_immutable_and_portable():
	"""CPU selection produces a frozen context with portable capabilities."""
	context = resolve_runtime_context("cpu")
	assert context.backend == BackendKind.CPU
	assert context.device == torch.device("cpu")
	assert context.autocast_device_type == "cpu"
	assert context.capabilities.distributed_backend == "gloo"
	assert context.precision.dtype_for(context.capabilities) == torch.float32
	with pytest.raises(FrozenInstanceError):
		context.fell_back = True

def test_cuda_unavailability_requires_explicit_fallback(monkeypatch):
	"""Strict requests fail while explicitly permitted requests fall back."""
	monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
	with pytest.raises(DeviceError):
		resolve_runtime_context("cuda", allow_fallback=False)
	context = resolve_runtime_context("cuda", allow_fallback=True)
	assert context.backend == BackendKind.CPU
	assert context.fell_back
	assert context.fallback_reason

def test_rocm_request_maps_to_the_pytorch_cuda_namespace(monkeypatch):
	"""ROCm is logical metadata while PyTorch retains its cuda device spelling."""
	monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
	monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
	monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
	monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
	context = resolve_runtime_context("rocm:1")
	assert context.backend == BackendKind.ROCM
	assert context.device == torch.device("cuda:1")
	assert context.capabilities.supports_bf16
	assert not context.capabilities.supports_tf32

def test_rocm_request_requires_a_hip_build(monkeypatch):
	"""A CUDA build is not silently relabelled as a ROCm runtime."""
	monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
	monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
	monkeypatch.setattr(torch.version, "hip", None, raising=False)
	with pytest.raises(DeviceError):
		resolve_runtime_context("rocm")

def test_gpu_alias_resolves_the_installed_accelerator_family(monkeypatch):
	"""The backend-neutral GPU alias derives its logical family once."""
	monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
	monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
	monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
	monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
	context = resolve_runtime_context("gpu:0")
	assert context.backend == BackendKind.ROCM
	assert context.device == torch.device("cuda:0")

def test_accelerator_index_is_validated_centrally(monkeypatch):
	"""Out-of-range device indices fail before tensor allocation."""
	monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
	monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
	monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
	with pytest.raises(DeviceError):
		resolve_runtime_context("rocm:1")

def test_precision_policy_rejects_unsupported_cpu_fp16():
	"""Explicit reduced precision never degrades silently to float32."""
	policy = PrecisionPolicy(inference=PrecisionMode.FP16)
	context = resolve_runtime_context("cpu", precision=policy)
	with pytest.raises(DeviceError):
		context.precision.dtype_for(context.capabilities)

def test_device_manager_applies_separate_training_precision_policy() -> None:
	"""Consumers can resolve training precision without reusing the inference mode accidentally."""
	policy = PrecisionPolicy(inference=PrecisionMode.FP32, training=PrecisionMode.FP32)
	manager = DeviceManager("cpu", precision_policy=policy)
	assert manager.get_amp_dtype() == torch.float32
	assert manager.get_amp_dtype(training=True) == torch.float32
	assert not manager.get_amp_enabled(training=True)

def test_runtime_determinism_seed_covers_python_and_torch_randomness() -> None:
	"""Applying one runtime seed resets both sampling sources used by AuroraChess."""
	python_state = random.getstate()
	try:
		context = resolve_runtime_context(
			"cpu",
			determinism=DeterminismPolicy(enabled=True, seed=1234),
		)
		apply_runtime_policy(context)
		first = (random.random(), torch.rand(1).item())
		apply_runtime_policy(context)
		second = (random.random(), torch.rand(1).item())
		assert first == pytest.approx(second)
	finally:
		random.setstate(python_state)
		torch.use_deterministic_algorithms(False)
