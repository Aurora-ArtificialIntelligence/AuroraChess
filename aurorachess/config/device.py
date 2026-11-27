"""Hardware-agnostic device management for AuroraChess."""

from __future__ import annotations
import os
import torch
import logging
from typing import Optional
from dataclasses import dataclass
from aurorachess.runtime import BackendKind, DeterminismPolicy, PrecisionPolicy
from aurorachess.runtime import RuntimeContext, apply_runtime_policy, resolve_runtime_context

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Device Information Data Class
# -------------------------------------------------------------------------

@dataclass(frozen=True)
class DeviceInfo:
	"""Information about the active compute device."""

	device: torch.device
	"""The torch device object."""

	device_type: str
	"""Device type string: 'cpu', 'cuda', or 'rocm'."""

	name: str
	"""Human-readable device name."""

	backend: str
	"""Backend identifier: 'cpu', 'cuda', 'rocm'."""

	memory_total_mb: Optional[float] = None
	"""Total device memory in megabytes (GPU only)."""

	memory_available_mb: Optional[float] = None
	"""Available device memory in megabytes (GPU only)."""

	supports_amp: bool = False
	"""Whether automatic mixed precision is supported."""

	supports_bf16: bool = False
	"""Whether bfloat16 is supported natively."""

	compute_capability: Optional[str] = None
	"""GPU compute capability (NVIDIA) or architecture (AMD)."""

# -------------------------------------------------------------------------
# Device Manager Subsystem
# -------------------------------------------------------------------------

class DeviceManager:
	"""Manages compute device detection, selection, and configuration."""

	def __init__(
		self,
		device_override: Optional[str] = "cuda",
		*,
		allow_fallback: bool = True,
		precision_policy: Optional[PrecisionPolicy] = None,
		determinism_policy: Optional[DeterminismPolicy] = None,
	) -> None:
		"""Initialise the device manager."""
		requested = "auto" if device_override is None else device_override
		self._runtime = resolve_runtime_context(
			requested,
			allow_fallback=allow_fallback,
			precision=precision_policy,
			determinism=determinism_policy,
		)
		self._device = self._runtime.device
		if self._runtime.fell_back:
			logger.warning(
				"[ERR-DEV-001] DeviceAllocationWarning: Requested device '%s' is unavailable: %s Falling back to CPU execution.",
				self._runtime.requested_device,
				self._runtime.fallback_reason,
			)
		self._info = self._gather_device_info()
		self._configure_for_device()
		logger.info(
			"Device initialised: %s (%s)", self._info.name, self._info.backend
		)

	@property
	def device(self) -> torch.device:
		"""The active compute device."""
		return self._device

	@property
	def info(self) -> DeviceInfo:
		"""Detailed information about the active device."""
		return self._info

	@property
	def runtime_context(self) -> RuntimeContext:
		"""The immutable runtime context used by this device manager."""
		return self._runtime

	@property
	def is_gpu(self) -> bool:
		"""Whether the active device is a GPU (CUDA or ROCm)."""
		return self._runtime.is_accelerator

	@property
	def is_rocm(self) -> bool:
		"""Whether the active device uses AMD ROCm."""
		return self._runtime.backend == BackendKind.ROCM

	@property
	def is_cuda(self) -> bool:
		"""Whether the active device uses NVIDIA CUDA (not ROCm)."""
		return self._runtime.backend == BackendKind.CUDA

	def supports_amp(self) -> bool:
		"""Whether automatic mixed precision is supported on this device."""
		return self._runtime.capabilities.supports_amp

	def get_amp_dtype(self, *, training: bool = False) -> torch.dtype:
		"""Get the policy-selected AMP dtype for inference or training."""
		return self._runtime.precision.dtype_for(self._runtime.capabilities, training=training)

	def get_amp_enabled(self, *, training: bool = False) -> bool:
		"""Whether the selected precision policy enables mixed precision."""
		return (
			self._runtime.capabilities.supports_amp
			and self.get_amp_dtype(training=training) != torch.float32
		)

	def get_distributed_backend(self) -> str:
		"""Get the recommended distributed training backend."""
		return self._runtime.capabilities.distributed_backend

	def optimise_for_inference(self, num_threads: Optional[int] = None) -> None:
		"""Configure the runtime for optimal inference performance."""
		if num_threads is None:
			cpu_count = os.cpu_count() or 4
			num_threads = max(1, cpu_count)
		torch.set_num_threads(num_threads)
		try:
			torch.set_num_interop_threads(1)
		except RuntimeError:
			pass
		logger.info(
			"Inference optimisation: %d threads, %d interop threads",
			num_threads,
			1,
		)

	def move_to_device(self, tensor_or_module: torch.Tensor | torch.nn.Module):
		"""Move a tensor or module to the active device."""
		return tensor_or_module.to(self._device)

	def _gather_device_info(self) -> DeviceInfo:
		"""Gather detailed information about the active device."""
		if self._device.type == "cuda":
			return self._gather_gpu_info()
		return self._gather_cpu_info()

	def _gather_cpu_info(self) -> DeviceInfo:
		"""Gather CPU device information."""
		import platform
		cpu_name = platform.processor() or "Unknown CPU"
		cpu_count = os.cpu_count() or 1
		return DeviceInfo(
			device=self._device,
			device_type="cpu",
			name=f"{cpu_name} ({cpu_count} threads)",
			backend="cpu",
			supports_amp=self._runtime.capabilities.supports_amp,
			supports_bf16=self._runtime.capabilities.supports_bf16,
		)

	def _gather_gpu_info(self) -> DeviceInfo:
		"""Gather GPU device information (CUDA or ROCm)."""
		idx = self._device.index or 0
		name = torch.cuda.get_device_name(idx)
		mem_total = torch.cuda.get_device_properties(idx).total_memory
		mem_total_mb = mem_total / (1024 * 1024)
		try:
			mem_free = torch.cuda.mem_get_info(idx)[0]
			mem_free_mb = mem_free / (1024 * 1024)
		except Exception:
			mem_free_mb = None
		compute_cap = None
		if self.is_cuda:
			cap = torch.cuda.get_device_capability(idx)
			compute_cap = f"{cap[0]}.{cap[1]}"
		else:
			compute_cap = getattr(torch.cuda.get_device_properties(idx), "gcnArchName", None)
		return DeviceInfo(
			device=self._device,
			device_type=self._runtime.backend.value,
			name=name,
			backend=self._runtime.backend.value,
			memory_total_mb=mem_total_mb,
			memory_available_mb=mem_free_mb,
			supports_amp=self._runtime.capabilities.supports_amp,
			supports_bf16=self._runtime.capabilities.supports_bf16,
			compute_capability=compute_cap,
		)

	def _configure_for_device(self) -> None:
		"""Apply device-specific configuration."""
		apply_runtime_policy(self._runtime)
		if self._device.type == "cpu":
			self.optimise_for_inference()

	def __repr__(self) -> str:
		return (
			f"DeviceManager(device={self._device}, "
			f"backend={self._info.backend}, "
			f"name={self._info.name!r})"
		)

# -------------------------------------------------------------------------
# Factory Function
# -------------------------------------------------------------------------

def get_device_manager(
	device_override: Optional[str] = "cuda",
	*,
	allow_fallback: bool = True,
	precision_policy: Optional[PrecisionPolicy] = None,
	determinism_policy: Optional[DeterminismPolicy] = None,
) -> DeviceManager:
	"""Create a DeviceManager with CUDA as the default device selection."""
	return DeviceManager(
		device_override=device_override,
		allow_fallback=allow_fallback,
		precision_policy=precision_policy,
		determinism_policy=determinism_policy,
	)
