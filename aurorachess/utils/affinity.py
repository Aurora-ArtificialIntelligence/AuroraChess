"""CPU core pinning (affinity) management for AuroraChess."""

from __future__ import annotations
import os
import torch
import logging
from typing import Optional, Set, List, Union

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Core Spec Parser & Affinity Subsystem
# -------------------------------------------------------------------------

def parse_core_spec(core_spec: Union[str, int, List[int], Set[int], None]) -> Set[int]:
	"""Parse a CPU core specification string or integer list into a set of core IDs."""
	if core_spec is None or core_spec == "":
		return set()
	if isinstance(core_spec, (list, set, tuple)):
		return {int(c) for c in core_spec}
	if isinstance(core_spec, int):
		return {core_spec}
	spec_str = str(core_spec).strip().lower()
	if spec_str in ("none", "off", "false", "0"):
		return set()
	all_cpus = set(range(os.cpu_count() or 1))
	if spec_str in ("auto", "all", "true", "1"):
		if hasattr(os, "sched_getaffinity"):
			try:
				available = os.sched_getaffinity(0)
				if available:
					return set(available)
			except Exception:
				pass
		return all_cpus
	cores: Set[int] = set()
	parts = spec_str.split(",")
	for part in parts:
		part = part.strip()
		if not part:
			continue
		if "-" in part:
			subparts = part.split("-")
			if len(subparts) == 2 and subparts[0].isdigit() and subparts[1].isdigit():
				start, end = int(subparts[0]), int(subparts[1])
				if start <= end:
					cores.update(range(start, end + 1))
				else:
					logger.warning("Invalid core range '%s' (start > end)", part)
			else:
				logger.warning("Invalid core range format '%s'", part)
		elif part.isdigit():
			cores.add(int(part))
		else:
			logger.warning("Unrecognised core spec token '%s'", part)
	valid_cores = {c for c in cores if c in all_cpus}
	if len(valid_cores) < len(cores):
		logger.warning(
			"Some specified cores (%s) exceed system CPU count (%d) and were omitted",
			sorted(cores - valid_cores),
			os.cpu_count() or 1,
		)
	return valid_cores

def set_cpu_affinity(
	core_spec: Union[str, int, List[int], Set[int], None] = "auto",
	set_torch_threads: bool = True,
) -> List[int]:
	"""Apply CPU core affinity to the current process and configure PyTorch thread counts."""
	cores = parse_core_spec(core_spec)
	if not cores:
		logger.info("CPU core pinning disabled or empty spec")
		return []
	pinned_cores: List[int] = []
	if hasattr(os, "sched_setaffinity"):
		try:
			os.sched_setaffinity(0, cores)
			pinned_cores = sorted(cores)
			logger.info("CPU core affinity set successfully: cores %s", pinned_cores)
		except Exception as e:
			logger.warning("[ERR-DEV-002] CPUAffinityWarning: Failed to set CPU affinity to cores %s: %s", sorted(cores), e)
	else:
		logger.warning(
			"[ERR-DEV-002] CPUAffinityWarning: CPU core affinity (os.sched_setaffinity) is not supported on this platform"
		)
	if set_torch_threads and cores:
		num_threads = max(1, len(cores))
		torch.set_num_threads(num_threads)
		logger.info("PyTorch thread count configured to %d based on CPU pinning", num_threads)
	return pinned_cores
