"""Manager for model checkpoints and lineage tracking."""

from __future__ import annotations
import os
import json
import torch
import tempfile
import torch.nn as nn
import willowchess
from pathlib import Path
from dataclasses import asdict
from typing import Any, Optional
from datetime import datetime, timezone
from willowchess.config import ModelConfig

# -------------------------------------------------------------------------
# Checkpoint Manager Subsystem
# -------------------------------------------------------------------------

class CheckpointManager:
	"""Manages model checkpoints with atomic saves and lineage tracking."""

	def __init__(self, checkpoint_dir: str | Path):
		"""Initialise the checkpoint manager."""
		self._dir = Path(checkpoint_dir)
		self._dir.mkdir(parents=True, exist_ok=True)
		self._metadata_path = self._dir / 'metadata.json'
		self._metadata = self._load_metadata()

	def _load_metadata(self) -> dict[str, Any]:
		"""Load checkpoint metadata from disk."""
		if self._metadata_path.exists():
			try:
				with open(self._metadata_path, 'r') as f:
					return json.load(f)
			except (json.JSONDecodeError, OSError):
				pass
		return {
			"best_generation": None,
			"latest_generation": None,
			"lineage": []
		}

	def _save_metadata(self) -> None:
		"""Save checkpoint metadata atomically."""
		fd, temp_path = tempfile.mkstemp(dir=self._dir, suffix='.json')
		with os.fdopen(fd, 'w') as f:
			json.dump(self._metadata, f, indent=4)
		os.replace(temp_path, self._metadata_path)

	def save(
		self, model: nn.Module, optimiser: torch.optim.Optimizer,
		generation: int, training_stats: dict[str, Any],
		config: ModelConfig, extra: Optional[dict[str, Any]] = None
	) -> Path:
		"""Save a checkpoint atomically."""
		checkpoint = {
			'generation': generation,
			'model_state_dict': model.state_dict(),
			'optimiser_state_dict': optimiser.state_dict(),
			'model_config': asdict(config),
			'training_stats': training_stats,
			'timestamp': datetime.now(timezone.utc).isoformat(),
			'willowchess_version': getattr(willowchess, '__version__', 'unknown'),
			'pytorch_version': torch.__version__,
			'extra': extra or {},
		}
		filename = f"generation_{generation:06d}.pt"
		final_path = self._dir / filename
		fd, temp_path = tempfile.mkstemp(dir=self._dir, suffix='.pt')
		os.close(fd)
		try:
			torch.save(checkpoint, temp_path)
			torch.load(temp_path, map_location='cpu', weights_only=False)
			os.replace(temp_path, final_path)
		except Exception as e:
			if os.path.exists(temp_path):
				os.unlink(temp_path)
			from willowchess.errors import CheckpointError
			raise CheckpointError(
				message=f"Failed to save model checkpoint for generation {generation}.",
				code="ERR-CKP-001",
				details=f"Checkpoint serialisation or file replacement failed with error: {e}",
				context={"generation": generation, "target_path": str(final_path), "temp_path": str(temp_path)},
				resolution="Check target directory write permissions and ensure sufficient disk space is available.",
			) from e
		self._metadata["latest_generation"] = generation
		lineage = self._metadata.setdefault("lineage", [])
		if not any(entry["generation"] == generation for entry in lineage):
			lineage.append({
				"generation": generation,
				"timestamp": checkpoint["timestamp"],
				"promoted": False,
				"elo_estimate": None
			})
		self._save_metadata()
		return final_path

	def load(self, path: str | Path) -> dict[str, Any]:
		"""Load and verify a checkpoint."""
		path = Path(path)
		if not path.exists():
			from willowchess.errors import CheckpointNotFoundError
			raise CheckpointNotFoundError(
				message=f"Checkpoint file not found at path '{path}'.",
				code="ERR-CKP-002",
				details=f"File '{path}' does not exist on disk.",
				context={"path": str(path)},
				resolution="Verify that the checkpoint file path exists and generation number is valid.",
			)
		try:
			return torch.load(path, map_location='cpu', weights_only=False)
		except Exception as e:
			from willowchess.errors import CheckpointError
			raise CheckpointError(
				message=f"Failed to load checkpoint file '{path}'.",
				code="ERR-CKP-003",
				details=f"PyTorch load failed with exception: {e}",
				context={"path": str(path)},
				resolution="Verify checkpoint file integrity or replace with a previous valid generation checkpoint.",
			) from e

	def load_latest(self) -> Optional[dict[str, Any]]:
		"""Find and load the most recent checkpoint."""
		latest = self._metadata.get("latest_generation")
		if latest is not None:
			path = self.get_checkpoint_path(latest)
			if path.exists():
				return self.load(path)
		generations = self.list_generations()
		if not generations:
			return None
		return self.load(self.get_checkpoint_path(max(generations)))

	def load_best(self) -> Optional[dict[str, Any]]:
		"""Load the current best model."""
		best_path = self._dir / "best.pt"
		if best_path.exists():
			try:
				return self.load(best_path)
			except Exception:
				pass
		best_gen = self._metadata.get("best_generation")
		if best_gen is not None:
			path = self.get_checkpoint_path(best_gen)
			if path.exists():
				return self.load(path)
		return None

	def promote(self, generation: int) -> None:
		"""Mark a generation as the new best model."""
		target_path = self.get_checkpoint_path(generation)
		if not target_path.exists():
			from willowchess.errors import CheckpointNotFoundError
			raise CheckpointNotFoundError(
				message=f"Cannot promote model generation {generation}: checkpoint file not found.",
				code="ERR-CKP-002",
				details=f"Expected checkpoint file '{target_path}' does not exist on disk.",
				context={"generation": generation, "target_path": str(target_path)},
				resolution="Verify generation number exists before calling promote().",
			)
		best_path = self._dir / "best.pt"
		temp_link_path = self._dir / "best.pt.tmp"
		if temp_link_path.exists():
			temp_link_path.unlink()
		try:
			os.symlink(target_path.name, temp_link_path)
			os.replace(temp_link_path, best_path)
		except Exception as e:
			from willowchess.errors import CheckpointError
			raise CheckpointError(
				message=f"Failed to create atomic best.pt symlink for generation {generation}.",
				code="ERR-CKP-005",
				details=f"Symlink operation failed: {e}",
				context={"generation": generation, "target_name": target_path.name},
				resolution="Ensure current filesystem supports symlinks and process has sufficient privileges.",
			) from e
		self._metadata["best_generation"] = generation
		for entry in self._metadata.get("lineage", []):
			if entry["generation"] == generation:
				entry["promoted"] = True
		self._save_metadata()

	def get_best_generation(self) -> Optional[int]:
		"""Get the generation number of the current best model."""
		return self._metadata.get("best_generation")

	def list_generations(self) -> list[int]:
		"""List all saved generation numbers."""
		generations = []
		for path in self._dir.glob("generation_*.pt"):
			try:
				gen_str = path.stem.split("_")[1]
				generations.append(int(gen_str))
			except (IndexError, ValueError):
				continue
		return sorted(generations)

	def get_checkpoint_path(self, generation: int) -> Path:
		"""Get the path for a specific generation's checkpoint."""
		return self._dir / f"generation_{generation:06d}.pt"
