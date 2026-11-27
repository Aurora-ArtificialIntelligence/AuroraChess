"""Portable runtime selection and execution policies for AuroraChess."""

from __future__ import annotations
import re
import random
import torch
import torch.nn.functional as F
from enum import Enum
from dataclasses import dataclass
from typing import Optional
from aurorachess.errors import DeviceError

# -------------------------------------------------------------------------
# Runtime Policy Models
# -------------------------------------------------------------------------

class BackendKind(str, Enum):
	"""Logical execution backend independent of PyTorch device spelling."""

	CPU = "cpu"
	CUDA = "cuda"
	ROCM = "rocm"

class PrecisionMode(str, Enum):
	"""Supported arithmetic precision modes."""

	AUTO = "auto"
	FP32 = "float32"
	FP16 = "float16"
	BF16 = "bfloat16"

@dataclass(frozen=True)
class PrecisionPolicy:
	"""Immutable inference and training precision policy."""

	inference: PrecisionMode = PrecisionMode.AUTO
	training: PrecisionMode = PrecisionMode.AUTO
	allow_tf32: bool = False

	def dtype_for(self, capabilities: RuntimeCapabilities, *, training: bool = False) -> torch.dtype:
		"""Resolve the configured dtype against detected runtime capabilities."""
		mode = self.training if training else self.inference
		if mode == PrecisionMode.AUTO:
			if training and capabilities.supports_bf16:
				return torch.bfloat16
			if capabilities.supports_fp16:
				return torch.float16
			if capabilities.supports_bf16:
				return torch.bfloat16
			return torch.float32
		if mode == PrecisionMode.FP32:
			return torch.float32
		if mode == PrecisionMode.FP16 and capabilities.supports_fp16:
			return torch.float16
		if mode == PrecisionMode.BF16 and capabilities.supports_bf16:
			return torch.bfloat16
		raise DeviceError(
			message=f"Precision mode '{mode.value}' is unavailable on the selected backend.",
			code="ERR-DEV-001",
			details=f"Backend {capabilities.backend.value} does not advertise the required arithmetic support.",
			context={"backend": capabilities.backend.value, "precision": mode.value},
			resolution="Select a supported precision mode or use automatic precision selection.",
		)

@dataclass(frozen=True)
class DeterminismPolicy:
	"""Immutable policy controlling reproducible runtime behaviour."""

	enabled: bool = False
	warn_only: bool = False
	seed: Optional[int] = None

@dataclass(frozen=True)
class RuntimeCapabilities:
	"""Capabilities detected once for a resolved execution backend."""

	backend: BackendKind
	device_count: int
	supports_amp: bool
	supports_fp16: bool
	supports_bf16: bool
	supports_tf32: bool
	supports_pinned_memory: bool
	supports_non_blocking_transfer: bool
	supports_sdpa: bool
	supports_compile: bool
	distributed_backend: str

@dataclass(frozen=True)
class RuntimeContext:
	"""Fully resolved, immutable execution context shared by runtime clients."""

	requested_device: str
	backend: BackendKind
	device: torch.device
	capabilities: RuntimeCapabilities
	precision: PrecisionPolicy
	determinism: DeterminismPolicy
	fell_back: bool = False
	fallback_reason: Optional[str] = None

	@property
	def is_accelerator(self) -> bool:
		"""Return whether this context uses CUDA or ROCm hardware."""
		return self.backend != BackendKind.CPU

	@property
	def autocast_device_type(self) -> str:
		"""Return the PyTorch autocast namespace for this backend."""
		return "cuda" if self.is_accelerator else "cpu"

@dataclass(frozen=True)
class DeviceRequest:
	"""Parsed user-facing device request."""

	kind: str
	index: Optional[int]
	original: str

# -------------------------------------------------------------------------
# Device Request Parsing and Resolution
# -------------------------------------------------------------------------

_DEVICE_PATTERN = re.compile(r"^(?P<kind>cpu|auto|cuda|rocm|gpu)(?::(?P<index>[0-9]+))?$")

def parse_device_request(requested: Optional[str]) -> DeviceRequest:
	"""Parse one supported CPU, automatic, CUDA, ROCm, or GPU request.

	Examples:
		parse_device_request("rocm:1")
	"""
	original = "auto" if requested is None else str(requested).strip().lower()
	match = _DEVICE_PATTERN.fullmatch(original)
	if match is None:
		raise DeviceError(
			message=f"Unsupported compute device request '{requested}'.",
			code="ERR-DEV-001",
			details="Device requests must use cpu, auto, cuda[:index], rocm[:index], or gpu[:index].",
			context={"requested_device": requested},
			resolution="Choose a documented device spelling such as auto, cpu, cuda:0, rocm:0, or gpu:0.",
		)
	kind = match.group("kind")
	index_text = match.group("index")
	if kind in {"cpu", "auto"} and index_text is not None:
		raise DeviceError(
			message=f"Device request '{original}' cannot include an index.",
			code="ERR-DEV-001",
			details="Only cuda, rocm, and gpu requests accept an explicit accelerator index.",
			context={"requested_device": original},
			resolution=f"Use '{kind}' without a numeric suffix.",
		)
	return DeviceRequest(kind=kind, index=int(index_text) if index_text is not None else None, original=original)

def _logical_accelerator_backend() -> Optional[BackendKind]:
	"""Return the installed accelerator backend when usable hardware exists."""
	if not torch.cuda.is_available():
		return None
	return BackendKind.ROCM if getattr(torch.version, "hip", None) is not None else BackendKind.CUDA

def _unavailable_reason(request: DeviceRequest, installed_backend: Optional[BackendKind]) -> Optional[str]:
	"""Return why a parsed request cannot be satisfied, if applicable."""
	if request.kind in {"cpu", "auto"}:
		return None
	if installed_backend is None:
		return "PyTorch cannot access an accelerator in this environment."
	if request.kind == "cuda" and installed_backend != BackendKind.CUDA:
		return "The installed PyTorch build targets ROCm rather than NVIDIA CUDA."
	if request.kind == "rocm" and installed_backend != BackendKind.ROCM:
		return "The installed PyTorch build targets NVIDIA CUDA rather than ROCm."
	device_count = torch.cuda.device_count()
	if device_count <= 0:
		return "PyTorch reported accelerator availability but no usable devices."
	if request.index is not None and request.index >= device_count:
		return f"Accelerator index {request.index} is outside the detected device count of {device_count}."
	return None

def _detect_capabilities(backend: BackendKind, device: torch.device) -> RuntimeCapabilities:
	"""Detect portable execution capabilities for one logical backend."""
	is_accelerator = backend != BackendKind.CPU
	device_count = torch.cuda.device_count() if is_accelerator else 0
	supports_bf16 = False
	if is_accelerator:
		try:
			supports_bf16 = bool(torch.cuda.is_bf16_supported())
		except (AttributeError, RuntimeError):
			supports_bf16 = False
	supports_tf32 = False
	if backend == BackendKind.CUDA:
		try:
			major, _ = torch.cuda.get_device_capability(device)
			supports_tf32 = major >= 8
		except (AssertionError, RuntimeError):
			supports_tf32 = False
	distributed_backend = "gloo"
	if is_accelerator and torch.distributed.is_available():
		is_nccl_available = getattr(torch.distributed, "is_nccl_available", None)
		if is_nccl_available is None or is_nccl_available():
			distributed_backend = "nccl"
	return RuntimeCapabilities(
		backend=backend,
		device_count=device_count,
		supports_amp=is_accelerator,
		supports_fp16=is_accelerator,
		supports_bf16=supports_bf16,
		supports_tf32=supports_tf32,
		supports_pinned_memory=is_accelerator,
		supports_non_blocking_transfer=is_accelerator,
		supports_sdpa=hasattr(F, "scaled_dot_product_attention"),
		supports_compile=hasattr(torch, "compile"),
		distributed_backend=distributed_backend,
	)

def resolve_runtime_context(
	requested: Optional[str] = "auto",
	*,
	allow_fallback: bool = False,
	precision: Optional[PrecisionPolicy] = None,
	determinism: Optional[DeterminismPolicy] = None,
) -> RuntimeContext:
	"""Resolve a user-facing device request into an immutable runtime context.

	Examples:
		resolve_runtime_context("gpu:0", allow_fallback=True)
	"""
	request = parse_device_request(requested)
	installed_backend = _logical_accelerator_backend()
	backend = BackendKind.CPU
	fell_back = False
	fallback_reason = None
	if request.kind == "auto":
		backend = installed_backend or BackendKind.CPU
	elif request.kind == "cpu":
		backend = BackendKind.CPU
	else:
		fallback_reason = _unavailable_reason(request, installed_backend)
		if fallback_reason is None:
			backend = installed_backend or BackendKind.CPU
		elif allow_fallback:
			backend = BackendKind.CPU
			fell_back = True
		else:
			raise DeviceError(
				message=f"Requested compute device '{request.original}' is unavailable.",
				code="ERR-DEV-001",
				details=fallback_reason,
				context={"requested_device": request.original, "installed_backend": installed_backend.value if installed_backend else None},
				resolution="Install the matching PyTorch build and driver, choose an available device, or explicitly allow CPU fallback.",
			)
	index_suffix = f":{request.index}" if request.index is not None and backend != BackendKind.CPU else ""
	device = torch.device(f"cuda{index_suffix}") if backend != BackendKind.CPU else torch.device("cpu")
	capabilities = _detect_capabilities(backend, device)
	return RuntimeContext(
		requested_device=request.original,
		backend=backend,
		device=device,
		capabilities=capabilities,
		precision=precision or PrecisionPolicy(),
		determinism=determinism or DeterminismPolicy(),
		fell_back=fell_back,
		fallback_reason=fallback_reason if fell_back else None,
	)

def apply_runtime_policy(context: RuntimeContext) -> None:
	"""Apply one resolved precision and determinism policy to PyTorch."""
	policy = context.determinism
	torch.use_deterministic_algorithms(policy.enabled, warn_only=policy.warn_only)
	if policy.seed is not None:
		random.seed(policy.seed)
		torch.manual_seed(policy.seed)
		if context.is_accelerator:
			torch.cuda.manual_seed_all(policy.seed)
	if hasattr(torch.backends, "cudnn"):
		torch.backends.cudnn.benchmark = context.is_accelerator and not policy.enabled
	allow_tf32 = (
		context.backend == BackendKind.CUDA
		and context.capabilities.supports_tf32
		and context.precision.allow_tf32
		and not policy.enabled
	)
	if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
		torch.backends.cuda.matmul.allow_tf32 = allow_tf32
	if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "allow_tf32"):
		torch.backends.cudnn.allow_tf32 = allow_tf32
