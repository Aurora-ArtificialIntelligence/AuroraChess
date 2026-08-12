"""
Hardware-agnostic device management for WillowChess.

Handles detection and configuration of compute devices (CPU, NVIDIA CUDA,
AMD ROCm) transparently. All components should use DeviceManager rather
than querying torch.cuda directly.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

import torch

logger = logging.getLogger(__name__)


@dataclass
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


class DeviceManager:
    """Manages compute device detection, selection, and configuration.

    Provides a unified interface for CPU, NVIDIA CUDA, and AMD ROCm
    hardware. Components should use this class rather than querying
    torch.cuda directly to maintain hardware agnosticism.

    Usage:
        dm = DeviceManager()
        device = dm.device
        tensor = tensor.to(device)
    """

    def __init__(self, device_override: Optional[str] = None) -> None:
        """Initialise the device manager.

        Args:
            device_override: Force a specific device ('cpu', 'cuda', 'cuda:0',
                etc.). If None or 'auto', automatically detects the best available device.
        """
        if device_override and str(device_override).lower() != "auto":
            requested = str(device_override).lower()
            if requested.startswith("cuda") or requested.startswith("rocm"):
                if torch.cuda.is_available():
                    self._device = torch.device(device_override)
                else:
                    logger.warning(
                        "[ERR-DEV-001] DeviceAllocationWarning: Requested GPU device '%s', but PyTorch CUDA/GPU support is not available in this environment. Falling back to CPU execution.",
                        device_override,
                    )
                    self._device = torch.device("cpu")
            else:
                self._device = torch.device(device_override)
        else:
            self._device = self._detect_best_device()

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
    def is_gpu(self) -> bool:
        """Whether the active device is a GPU (CUDA or ROCm)."""
        return self._device.type == "cuda"

    @property
    def is_rocm(self) -> bool:
        """Whether the active device uses AMD ROCm."""
        return getattr(torch.version, "hip", None) is not None and self.is_gpu

    @property
    def is_cuda(self) -> bool:
        """Whether the active device uses NVIDIA CUDA (not ROCm)."""
        return (
            self.is_gpu
            and getattr(torch.version, "hip", None) is None
        )

    def supports_amp(self) -> bool:
        """Whether automatic mixed precision is supported on this device."""
        return self._info.supports_amp

    def get_amp_dtype(self) -> torch.dtype:
        """Get the recommended AMP dtype for this device.

        Returns:
            torch.bfloat16 if supported, otherwise torch.float16 for GPU,
            or torch.float32 for CPU (AMP has limited benefit on CPU).
        """
        if not self.is_gpu:
            return torch.float32
        if self._info.supports_bf16:
            return torch.bfloat16
        return torch.float16

    def get_amp_enabled(self) -> bool:
        """Whether AMP should be enabled by default for this device."""
        return self.is_gpu and self._info.supports_amp

    def get_distributed_backend(self) -> str:
        """Get the recommended distributed training backend.

        Returns:
            'nccl' for GPU (works with both CUDA and ROCm via RCCL),
            'gloo' for CPU.
        """
        if self.is_gpu:
            return "nccl"
        return "gloo"

    def optimise_for_inference(self, num_threads: Optional[int] = None) -> None:
        """Configure the runtime for optimal inference performance.

        Args:
            num_threads: Number of CPU threads to use. If None, uses the
                number of physical cores.
        """
        if num_threads is None:
            # Default to full system CPU threads/logical cores available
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
        """Move a tensor or module to the active device.

        Args:
            tensor_or_module: The tensor or nn.Module to move.

        Returns:
            The tensor/module on the active device.
        """
        return tensor_or_module.to(self._device)

    def _detect_best_device(self) -> torch.device:
        """Detect the best available compute device."""
        if torch.cuda.is_available():
            device = torch.device("cuda")
            gpu_name = torch.cuda.get_device_name(0)
            logger.info("GPU detected: %s", gpu_name)
            return device

        logger.info("No GPU detected, using CPU")
        return torch.device("cpu")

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
            supports_amp=False,
            supports_bf16=self._check_cpu_bf16_support(),
        )

    def _gather_gpu_info(self) -> DeviceInfo:
        """Gather GPU device information (CUDA or ROCm)."""
        idx = self._device.index or 0
        name = torch.cuda.get_device_name(idx)

        # Memory information
        mem_total = torch.cuda.get_device_properties(idx).total_memory
        mem_total_mb = mem_total / (1024 * 1024)

        try:
            mem_free = torch.cuda.mem_get_info(idx)[0]
            mem_free_mb = mem_free / (1024 * 1024)
        except Exception:
            mem_free_mb = None

        # Backend detection
        is_rocm = getattr(torch.version, "hip", None) is not None
        backend = "rocm" if is_rocm else "cuda"

        # Capability detection
        supports_bf16 = False
        compute_cap = None
        if not is_rocm:
            cap = torch.cuda.get_device_capability(idx)
            compute_cap = f"{cap[0]}.{cap[1]}"
            # bfloat16 supported on Ampere (SM 80+) and later
            supports_bf16 = cap[0] >= 8
        else:
            compute_cap = torch.cuda.get_device_properties(idx).gcnArchName
            # RDNA3 and MI300 support bfloat16
            supports_bf16 = self._check_rocm_bf16_support()

        return DeviceInfo(
            device=self._device,
            device_type="cuda",
            name=name,
            backend=backend,
            memory_total_mb=mem_total_mb,
            memory_available_mb=mem_free_mb,
            supports_amp=True,
            supports_bf16=supports_bf16,
            compute_capability=compute_cap,
        )

    def _check_cpu_bf16_support(self) -> bool:
        """Check if the CPU supports bfloat16 efficiently."""
        try:
            # Try a small bfloat16 operation — if it works without error
            # and the CPU has AVX-512 or AMX, bfloat16 should be efficient
            t = torch.tensor([1.0], dtype=torch.bfloat16)
            _ = t + t
            return True
        except Exception:
            return False

    def _check_rocm_bf16_support(self) -> bool:
        """Check if the AMD GPU supports bfloat16."""
        try:
            t = torch.tensor([1.0], dtype=torch.bfloat16, device="cuda")
            _ = t + t
            return True
        except Exception:
            return False

    def _configure_for_device(self) -> None:
        """Apply device-specific configuration."""
        if self._device.type == "cpu":
            self.optimise_for_inference()
        elif self._device.type == "cuda":
            if torch.cuda.is_available():
                torch.backends.cudnn.benchmark = True

    def __repr__(self) -> str:
        return (
            f"DeviceManager(device={self._device}, "
            f"backend={self._info.backend}, "
            f"name={self._info.name!r})"
        )


def get_device_manager(
    device_override: Optional[str] = None,
) -> DeviceManager:
    """Create a DeviceManager with automatic or specified device selection.

    This is the recommended way to obtain a DeviceManager instance.

    Args:
        device_override: Force a specific device string (e.g., 'cpu', 'cuda:0').

    Returns:
        A configured DeviceManager instance.
    """
    return DeviceManager(device_override=device_override)
