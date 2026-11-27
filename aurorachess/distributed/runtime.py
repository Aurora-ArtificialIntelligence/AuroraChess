from __future__ import annotations
"""PyTorch distributed runtime boundary for AuroraChess training processes."""

import os
import torch
import torch.nn as nn
import torch.distributed as dist
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Callable
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook
from aurorachess.config import DistributedConfig
from aurorachess.config.device import DeviceManager

@dataclass(frozen=True)
class DistributedState:
	"""Resolved rank and backend information for one training process."""

	enabled: bool
	backend: str
	world_size: int
	rank: int
	local_rank: int

class DistributedRuntime:
	"""Own process-group initialisation without leaking global checks into trainers."""

	_initialisations = 0

	def __init__(self, config: DistributedConfig, device_manager: DeviceManager) -> None:
		"""Resolve distributed settings without initialising external state."""
		self.config = config
		self.device_manager = device_manager
		world_size = int(os.environ.get("WORLD_SIZE", config.world_size))
		rank = int(os.environ.get("RANK", config.rank))
		local_rank = int(os.environ.get("LOCAL_RANK", rank))
		backend = device_manager.get_distributed_backend() if config.backend == "auto" else config.backend
		enabled = bool(config.enabled and world_size > 1)
		self.state = DistributedState(enabled, backend, world_size if enabled else 1, rank if enabled else 0, local_rank if enabled else 0)
		self._owns_process_group = False

	def initialise(self) -> DistributedState:
		"""Initialise the configured process group exactly once."""
		if not self.state.enabled or dist.is_initialized():
			return self.state
		if not dist.is_available():
			from aurorachess.errors import DistributedError
			raise DistributedError(
				message="PyTorch distributed support is unavailable.",
				code="ERR-DIS-004",
				details="torch.distributed.is_available() returned false.",
				resolution="Install a PyTorch build with distributed support or disable distributed training.",
			)
		if self.state.backend == "nccl" and (
			not self.device_manager.is_gpu
			or not getattr(dist, "is_nccl_available", lambda: False)()
		):
			from aurorachess.errors import DistributedError
			raise DistributedError(
				message="The NCCL/RCCL distributed backend is unavailable for this runtime.",
				code="ERR-DIS-004",
				details="NCCL/RCCL requires an accelerator and a matching distributed PyTorch build.",
				context={"backend": self.state.backend, "device": str(self.device_manager.device)},
				resolution="Use backend='auto', install the matching distributed build, or select gloo explicitly.",
			)
		if self.state.backend == "gloo" and not getattr(dist, "is_gloo_available", lambda: False)():
			from aurorachess.errors import DistributedError
			raise DistributedError(
				message="The Gloo distributed backend is unavailable for this runtime.",
				code="ERR-DIS-004",
				details="The selected PyTorch build does not provide Gloo process groups.",
				context={"backend": self.state.backend},
				resolution="Install a PyTorch build with Gloo support or select another available backend.",
			)
		if self.device_manager.is_gpu:
			torch.cuda.set_device(self.state.local_rank)
		os.environ.setdefault("MASTER_ADDR", self.config.master_addr)
		os.environ.setdefault("MASTER_PORT", str(self.config.master_port))
		store, _, _ = next(dist.rendezvous("env://", rank=self.state.rank, world_size=self.state.world_size, timeout=timedelta(seconds=120)))
		prefixed_store = dist.PrefixStore(f"aurorachess-{type(self)._initialisations}", store)
		type(self)._initialisations += 1
		dist.init_process_group(
			store=prefixed_store,
			backend=self.state.backend,
			timeout=timedelta(seconds=120),
			rank=self.state.rank,
			world_size=self.state.world_size,
		)
		self._owns_process_group = True
		return self.state

	def wrap_model(self, model: nn.Module) -> nn.Module:
		"""Wrap a model in DDP when this runtime is distributed."""
		if not self.state.enabled:
			return model
		self.initialise()
		if self.device_manager.is_gpu:
			local_device = torch.device("cuda", self.state.local_rank)
			model = model.to(local_device)
			wrapped = DistributedDataParallel(
				model,
				device_ids=[self.state.local_rank],
				output_device=self.state.local_rank,
			)
		else:
			model = model.to(self.device_manager.device)
			wrapped = DistributedDataParallel(model)
		if hasattr(wrapped, "register_comm_hook"):
			# PyTorch's supported hook avoids a Python 3.14/Gloo default-reducer stall.
			wrapped.register_comm_hook(dist.group.WORLD, allreduce_hook)
		return wrapped

	@property
	def is_primary(self) -> bool:
		"""Return whether this process owns publication and promotion."""
		return self.state.rank == 0

	def rank_seed(self, base_seed: int) -> int:
		"""Derive a deterministic rank-specific random seed."""
		return int(base_seed) + self.state.rank * 1_000_003

	def local_slots(self, total_slots: int) -> tuple[int, ...]:
		"""Return globally unique self-play slot indices assigned to this rank."""
		return tuple(range(self.state.rank, max(0, total_slots), max(1, self.state.world_size)))

	def reduce_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
		"""Average scalar metrics across active ranks."""
		if not self.state.enabled or not dist.is_initialized() or not metrics:
			return metrics
		keys = sorted(metrics)
		values = torch.tensor([float(metrics[key]) for key in keys], dtype=torch.float64, device=self.device_manager.device)
		dist.all_reduce(values, op=dist.ReduceOp.SUM)
		values /= self.state.world_size
		return {key: float(values[index].item()) for index, key in enumerate(keys)}

	def collective_call(self, operation: Callable[[], Any], *, primary_only: bool = False) -> Any:
		"""Propagate phase failures before any rank proceeds to another collective."""
		if not self.state.enabled:
			return operation()
		result = None
		error = None
		try:
			if not primary_only or self.is_primary:
				result = operation()
		except Exception as failure:
			error = f"{type(failure).__name__}: {failure}"
		errors = self.gather_objects(error)
		if any(item is not None for item in errors):
			from aurorachess.errors import DistributedError
			raise DistributedError(message="A distributed training phase failed.", code="ERR-DIS-005", details=str(errors), resolution="Inspect the failing rank's log and restore the last committed generation.")
		return self.broadcast_object(result) if primary_only else result

	def gather_objects(self, value: Any) -> list[Any]:
		"""Gather one small Python metadata object from every rank."""
		if not self.state.enabled or not dist.is_initialized():
			return [value]
		output: list[Any] = [None] * self.state.world_size
		dist.all_gather_object(output, value)
		return output

	def broadcast_object(self, value: Any, source: int = 0) -> Any:
		"""Broadcast small control metadata from one rank."""
		if not self.state.enabled or not dist.is_initialized():
			return value
		objects = [value if self.state.rank == source else None]
		dist.broadcast_object_list(objects, src=source)
		return objects[0]

	def broadcast_model(self, model: nn.Module, source: int = 0) -> None:
		"""Broadcast every model tensor after promotion or restart."""
		if not self.state.enabled or not dist.is_initialized():
			return
		for tensor in model.state_dict().values():
			if isinstance(tensor, torch.Tensor):
				dist.broadcast(tensor, src=source)

	def barrier(self) -> None:
		"""Synchronise active ranks when a publication boundary requires it."""
		if self.state.enabled and dist.is_initialized():
			dist.barrier()

	def close(self) -> None:
		"""Destroy only a process group owned by this runtime."""
		if self._owns_process_group and dist.is_initialized():
			dist.destroy_process_group()
			self._owns_process_group = False

	def __enter__(self) -> DistributedRuntime:
		"""Initialise and return this runtime."""
		self.initialise()
		return self

	def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
		"""Release the process group on context exit."""
		self.close()
