from __future__ import annotations
"""Manager for model checkpoints and lineage tracking."""

import os
import uuid
import json
import random
import hashlib
import torch
import tempfile
import torch.nn as nn
import aurorachess
from pathlib import Path
from dataclasses import asdict
from typing import Any, Optional, cast
from datetime import datetime, timezone
from aurorachess.config import ModelConfig
from aurorachess.schema import (
	ACTION_CODEC_ID,
	ARCHITECTURE_ID,
	CHECKPOINT_SCHEMA_VERSION,
	POSITION_ENCODING_ID,
	VALUE_SEMANTICS_ID,
)

# -------------------------------------------------------------------------
# Checkpoint Manager Subsystem
# -------------------------------------------------------------------------

CHECKPOINT_ROLES = frozenset(("candidate", "champion"))

class CheckpointManager:
	"""Manages model checkpoints with atomic saves and lineage tracking."""

	def __init__(self, checkpoint_dir: str | Path):
		"""Initialise the checkpoint manager."""
		self._dir = Path(checkpoint_dir)
		self._dir.mkdir(parents=True, exist_ok=True)
		self._metadata_path = self._dir / 'metadata.json'
		self._metadata = self._load_metadata()

	@staticmethod
	def load_weights_only(path: str | Path) -> Any:
		"""Load checkpoint data while permitting PyTorch's inert version metadata."""
		with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
			return torch.load(path, map_location='cpu', weights_only=True)

	def _load_metadata(self) -> dict[str, Any]:
		"""Load checkpoint metadata from disk."""
		if self._metadata_path.exists():
			try:
				with open(self._metadata_path, 'r') as f:
					raw_metadata: Any = json.load(f)
				if not isinstance(raw_metadata, dict):
					raise ValueError("Checkpoint metadata must be a JSON object.")
				metadata = cast(dict[str, Any], raw_metadata)
				metadata.setdefault("checkpoint_schema", CHECKPOINT_SCHEMA_VERSION)
				metadata.setdefault("best_generation", None)
				metadata.setdefault("best_checkpoint", None)
				metadata.setdefault("best_model_digest", None)
				metadata.setdefault("latest_generation", None)
				metadata.setdefault("latest_checkpoint", None)
				metadata.setdefault("latest_candidate_generation", metadata.get("latest_generation"))
				metadata.setdefault("latest_candidate_checkpoint", metadata.get("latest_checkpoint"))
				metadata.setdefault("lineage", [])
				return metadata
			except (ValueError, OSError):
				pass
		return {
			"checkpoint_schema": CHECKPOINT_SCHEMA_VERSION,
			"best_generation": None,
			"best_checkpoint": None,
			"best_model_digest": None,
			"latest_generation": None,
			"latest_checkpoint": None,
			"latest_candidate_generation": None,
			"latest_candidate_checkpoint": None,
			"lineage": []
		}

	def _save_metadata(self) -> None:
		"""Save checkpoint metadata atomically."""
		fd, temp_path = tempfile.mkstemp(dir=self._dir, suffix='.json')
		with os.fdopen(fd, 'w') as f:
			json.dump(self._metadata, f, indent=4)
		os.replace(temp_path, self._metadata_path)

	@staticmethod
	def model_digest(model_or_state: nn.Module | dict[str, Any]) -> str:
		"""Return a deterministic SHA-256 digest of model parameter tensors."""
		state = model_or_state.state_dict() if isinstance(model_or_state, nn.Module) else model_or_state
		digest = hashlib.sha256()
		for name in sorted(state):
			value = state[name]
			digest.update(name.encode("utf-8"))
			if isinstance(value, torch.Tensor):
				tensor = value.detach().cpu().contiguous()
				digest.update(str(tensor.dtype).encode("ascii"))
				digest.update(str(tuple(tensor.shape)).encode("ascii"))
				digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
			else:
				digest.update(repr(value).encode("utf-8"))
		return digest.hexdigest()

	def _atomic_write_checkpoint(self, checkpoint: dict[str, Any], final_path: Path) -> None:
		"""Write and verify one checkpoint before replacing its final path."""
		fd, temp_path = tempfile.mkstemp(dir=self._dir, suffix='.pt')
		os.close(fd)
		try:
			torch.save(checkpoint, temp_path)
			self.load_weights_only(temp_path)
			os.replace(temp_path, final_path)
		except Exception as error:
			if os.path.exists(temp_path):
				os.unlink(temp_path)
			from aurorachess.errors import CheckpointError
			raise CheckpointError(
				message=f"Failed to save model checkpoint for generation {checkpoint.get('generation')}.",
				code="ERR-CKP-001",
				details=f"Checkpoint serialisation or file replacement failed with error: {error}",
				context={
					"generation": checkpoint.get('generation'),
					"role": checkpoint.get('checkpoint_role'),
					"target_path": str(final_path),
					"temp_path": str(temp_path),
				},
				resolution="Check target directory write permissions and ensure sufficient disk space is available.",
			) from error

	@staticmethod
	def _checkpoint_filename(role: str, generation: int, model_digest: str) -> str:
		"""Return an immutable role- and digest-qualified checkpoint filename."""
		return f"{role}_{generation:06d}_{model_digest[:16]}_{uuid.uuid4().hex[:12]}.pt"

	def _record_lineage(self, checkpoint: dict[str, Any], path: Path, *, promoted: bool) -> None:
		"""Record one concrete checkpoint artefact in metadata."""
		lineage = self._metadata.setdefault("lineage", [])
		entry = next((item for item in lineage if item.get("checkpoint") == path.name), None)
		values = {
			"generation": checkpoint["generation"],
			"checkpoint": path.name,
			"role": checkpoint["checkpoint_role"],
			"checkpoint_role": checkpoint["checkpoint_role"],
			"parent_champion_generation": checkpoint["parent_champion_generation"],
			"model_digest": checkpoint["model_digest"],
			"timestamp": checkpoint["timestamp"],
			"promoted": promoted,
			"elo_estimate": None,
		}
		if entry is None:
			lineage.append(values)
		else:
			entry.update(values)

	def save(
		self, model: nn.Module, optimiser: torch.optim.Optimizer,
		generation: int, training_stats: dict[str, Any],
		config: ModelConfig, extra: Optional[dict[str, Any]] = None,
		*, checkpoint_role: str = "candidate",
		parent_champion_generation: Optional[int] = None,
	) -> Path:
		"""Save a role-qualified checkpoint without aliasing the promoted best model."""
		from aurorachess.errors import CheckpointError
		metadata = dict(extra or {})
		variant = metadata.get("variant")
		if checkpoint_role not in CHECKPOINT_ROLES:
			raise CheckpointError(
				message="Checkpoint role is not recognised.",
				code="ERR-CKP-006",
				details=f"Expected one of {sorted(CHECKPOINT_ROLES)}, received {checkpoint_role!r}.",
				context={"checkpoint_role": checkpoint_role},
				resolution="Save training candidates as 'candidate' and promoted models as 'champion'.",
			)
		if not isinstance(variant, str) or not variant:
			raise CheckpointError(
				message="Current-schema checkpoints require variant metadata.",
				code="ERR-CKP-006",
				details="The checkpoint extra mapping does not contain a non-empty 'variant' string.",
				context={"variant": variant, "checkpoint_role": checkpoint_role},
				resolution="Pass the canonical built-in variant or custom model name when saving the checkpoint.",
			)
		if parent_champion_generation is not None and (
			isinstance(parent_champion_generation, bool) or not isinstance(parent_champion_generation, int)
		):
			raise CheckpointError(
				message="Checkpoint parent champion generation is invalid.",
				code="ERR-CKP-006",
				details=f"Expected an integer generation or None, received {parent_champion_generation!r}.",
				context={"parent_champion_generation": parent_champion_generation},
				resolution="Record the generation of the champion from which this candidate was trained.",
			)
		architecture = getattr(config, "architecture", ARCHITECTURE_ID)
		position_encoding = getattr(config, "position_encoding", POSITION_ENCODING_ID)
		action_codec = getattr(config, "action_codec", ACTION_CODEC_ID)
		value_semantics = getattr(config, "value_semantics", VALUE_SEMANTICS_ID)
		unwrapped = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
		model_state = unwrapped.state_dict()
		model_digest = self.model_digest(model_state)
		checkpoint = {
			'checkpoint_schema': CHECKPOINT_SCHEMA_VERSION,
			'architecture': architecture,
			'position_encoding': position_encoding,
			'action_codec': action_codec,
			'value_semantics': value_semantics,
			'checkpoint_role': checkpoint_role,
			'parent_champion_generation': parent_champion_generation,
			'model_digest': model_digest,
			'generation': generation,
			'model_state_dict': model_state,
			'optimiser_state_dict': optimiser.state_dict(),
			'model_config': asdict(config),
			'training_stats': training_stats,
			'timestamp': datetime.now(timezone.utc).isoformat(),
			'aurorachess_version': getattr(aurorachess, '__version__', 'unknown'),
			'pytorch_version': str(torch.__version__),
			'extra': metadata,
			'rng_state': {
				'python': random.getstate(),
				'torch': torch.get_rng_state(),
				'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
			},
		}
		filename = self._checkpoint_filename(checkpoint_role, generation, model_digest)
		final_path = self._dir / filename
		self._atomic_write_checkpoint(checkpoint, final_path)
		self._metadata["checkpoint_schema"] = CHECKPOINT_SCHEMA_VERSION
		self._metadata["architecture"] = architecture
		if checkpoint_role == "candidate":
			self._metadata["latest_generation"] = generation
			self._metadata["latest_checkpoint"] = final_path.name
			self._metadata["latest_candidate_generation"] = generation
			self._metadata["latest_candidate_checkpoint"] = final_path.name
		self._record_lineage(checkpoint, final_path, promoted=False)
		self._save_metadata()
		return final_path

	@staticmethod
	def validate_for_model(
		checkpoint: dict[str, Any],
		config: ModelConfig,
		variant: Optional[str] = None,
	) -> None:
		"""Reject checkpoints whose architecture or semantic schemas cannot be loaded safely."""
		from aurorachess.errors import CheckpointError
		if not isinstance(checkpoint, dict):
			raise CheckpointError(
				message="Checkpoint does not contain an AuroraChess state mapping.",
				code="ERR-CKP-006",
				details=f"Expected a dictionary envelope, received {type(checkpoint).__name__}.",
				resolution="Use an AuroraChess checkpoint or inspect the file with the migration command.",
			)
		schema = checkpoint.get('checkpoint_schema')
		if schema != CHECKPOINT_SCHEMA_VERSION:
			raise CheckpointError(
				message="Checkpoint schema is incompatible with the Transformer runtime.",
				code="ERR-CKP-006",
				details=(
					f"Expected checkpoint schema {CHECKPOINT_SCHEMA_VERSION}, received {schema!r}. "
					"Unversioned checkpoints contain the legacy residual CNN and cannot be reinterpreted as Transformer weights."
				),
				context={"expected_schema": CHECKPOINT_SCHEMA_VERSION, "actual_schema": schema},
				resolution="Start a new Transformer run or distil the legacy model with an explicit offline migration tool.",
			)
		expected = {
			'architecture': getattr(config, 'architecture', ARCHITECTURE_ID),
			'position_encoding': getattr(config, 'position_encoding', POSITION_ENCODING_ID),
			'action_codec': getattr(config, 'action_codec', ACTION_CODEC_ID),
			'value_semantics': getattr(config, 'value_semantics', VALUE_SEMANTICS_ID),
		}
		mismatches = {
			key: {"expected": value, "actual": checkpoint.get(key)}
			for key, value in expected.items()
			if checkpoint.get(key) != value
		}
		stored_variant = checkpoint.get('extra', {}).get('variant') if isinstance(checkpoint.get('extra'), dict) else None
		if not isinstance(stored_variant, str) or not stored_variant:
			mismatches['variant'] = {"expected": variant or "a non-empty variant name", "actual": stored_variant}
		elif variant is not None and stored_variant != variant:
			mismatches['variant'] = {"expected": variant, "actual": stored_variant}
		checkpoint_role = checkpoint.get('checkpoint_role')
		if checkpoint_role not in CHECKPOINT_ROLES:
			mismatches['checkpoint_role'] = {"expected": sorted(CHECKPOINT_ROLES), "actual": checkpoint_role}
		if 'parent_champion_generation' not in checkpoint:
			mismatches['parent_champion_generation'] = {"expected": "an integer or None", "actual": "missing"}
		elif checkpoint['parent_champion_generation'] is not None and (
			isinstance(checkpoint['parent_champion_generation'], bool)
			or not isinstance(checkpoint['parent_champion_generation'], int)
		):
			mismatches['parent_champion_generation'] = {
				"expected": "an integer or None",
				"actual": checkpoint['parent_champion_generation'],
			}
		model_state = checkpoint.get('model_state_dict')
		stored_digest = checkpoint.get('model_digest')
		if not isinstance(model_state, dict):
			mismatches['model_state_dict'] = {"expected": "a state mapping", "actual": type(model_state).__name__}
		else:
			actual_digest = CheckpointManager.model_digest(model_state)
		if isinstance(model_state, dict) and (not isinstance(stored_digest, str) or stored_digest != actual_digest):
			mismatches['model_digest'] = {
				"expected": actual_digest,
				"actual": stored_digest,
			}
		extra = checkpoint.get('extra')
		trainer_state = checkpoint.get('trainer_state')
		if trainer_state is None and isinstance(extra, dict):
			trainer_state = extra.get('trainer_state')
		trainer_model_state = trainer_state.get('model_state') if isinstance(trainer_state, dict) else None
		if isinstance(trainer_model_state, dict) and isinstance(stored_digest, str):
			trainer_digest = CheckpointManager.model_digest(trainer_model_state)
			if trainer_digest != stored_digest:
				mismatches['trainer_state.model_state'] = {
					"expected": stored_digest,
					"actual": trainer_digest,
				}
		if mismatches:
			raise CheckpointError(
				message="Checkpoint metadata does not match the requested model runtime.",
				code="ERR-CKP-006",
				details=f"Incompatible checkpoint fields: {mismatches}.",
				context={"mismatches": mismatches},
				resolution="Select the matching variant and schema, or use an explicit compatible migration.",
			)

	def load(self, path: str | Path) -> dict[str, Any]:
		"""Load and verify a checkpoint."""
		path = Path(path)
		if not path.exists():
			from aurorachess.errors import CheckpointNotFoundError
			raise CheckpointNotFoundError(
				message=f"Checkpoint file not found at path '{path}'.",
				code="ERR-CKP-002",
				details=f"File '{path}' does not exist on disk.",
				context={"path": str(path)},
				resolution="Verify that the checkpoint file path exists and generation number is valid.",
			)
		try:
			return cast(dict[str, Any], self.load_weights_only(path))
		except Exception as e:
			from aurorachess.errors import CheckpointError
			raise CheckpointError(
				message=f"Failed to load checkpoint file '{path}'.",
				code="ERR-CKP-003",
				details=f"PyTorch load failed with exception: {e}",
				context={"path": str(path)},
				resolution="Verify checkpoint file integrity or replace with a previous valid generation checkpoint.",
			) from e

	def load_latest(self) -> Optional[dict[str, Any]]:
		"""Load the latest resumable candidate without substituting the champion."""
		latest_name = self._metadata.get("latest_candidate_checkpoint") or self._metadata.get("latest_checkpoint")
		if isinstance(latest_name, str):
			path = self._dir / latest_name
			if path.exists():
				return self.load(path)
		latest = self._metadata.get("latest_candidate_generation")
		if latest is None:
			latest = self._metadata.get("latest_generation")
		if latest is None:
			return None
		legacy_path = self._dir / f"generation_{int(latest):06d}.pt"
		return self.load(legacy_path) if legacy_path.exists() else None

	def load_best(self) -> Optional[dict[str, Any]]:
		"""Load the current best model."""
		best_path = self._dir / "best.pt"
		if best_path.exists():
			try:
				return self.load(best_path)
			except Exception:
				pass
		best_name = self._metadata.get("best_checkpoint")
		if isinstance(best_name, str):
			path = self._dir / best_name
			if path.exists():
				return self.load(path)
		best_gen = self._metadata.get("best_generation")
		if best_gen is not None:
			legacy_path = self._dir / f"generation_{int(best_gen):06d}.pt"
			if legacy_path.exists():
				return self.load(legacy_path)
		return None

	def promote(self, checkpoint: int | str | Path) -> Path:
		"""Promote a candidate into an immutable champion checkpoint."""
		target_path = self.get_checkpoint_path(checkpoint) if isinstance(checkpoint, int) else Path(checkpoint)
		if not target_path.is_absolute() and not target_path.exists():
			target_path = self._dir / target_path
		if not target_path.exists():
			from aurorachess.errors import CheckpointNotFoundError
			raise CheckpointNotFoundError(
				message=f"Cannot promote model checkpoint '{target_path.name}': file not found.",
				code="ERR-CKP-002",
				details=f"Expected checkpoint file '{target_path}' does not exist on disk.",
				context={"checkpoint": str(checkpoint), "target_path": str(target_path)},
				resolution="Verify the candidate checkpoint exists before calling promote().",
			)
		state = self.load(target_path)
		stored_config = state.get("model_config")
		if not isinstance(stored_config, dict):
			from aurorachess.errors import CheckpointError
			raise CheckpointError(
				message="Cannot promote a checkpoint without model configuration metadata.",
				code="ERR-CKP-006",
				details=f"model_config is {type(stored_config).__name__}, not a mapping.",
				context={"target_path": str(target_path)},
				resolution="Use a complete current-schema AuroraChess checkpoint.",
			)
		try:
			stored_model_config = ModelConfig(**stored_config)
		except Exception as error:
			from aurorachess.errors import CheckpointError
			raise CheckpointError(
				message="Cannot promote a checkpoint with invalid model configuration metadata.",
				code="ERR-CKP-006",
				details=f"Stored model configuration could not be reconstructed: {error}",
				context={"target_path": str(target_path)},
				resolution="Use a checkpoint produced by the current Transformer runtime.",
			) from error
		stored_extra = state.get("extra")
		stored_variant = stored_extra.get("variant") if isinstance(stored_extra, dict) else None
		self.validate_for_model(state, stored_model_config, stored_variant)
		role = state.get("checkpoint_role")
		if role not in CHECKPOINT_ROLES:
			from aurorachess.errors import CheckpointError
			raise CheckpointError(
				message="Cannot promote a checkpoint without a recognised role.",
				code="ERR-CKP-006",
				details=f"Checkpoint role is {role!r}; expected one of {sorted(CHECKPOINT_ROLES)}.",
				context={"target_path": str(target_path), "checkpoint_role": role},
				resolution="Use a current-schema candidate or champion checkpoint.",
			)
		generation = int(state['generation'])
		if role == "candidate":
			champion_state = dict(state)
			champion_state["checkpoint_role"] = "champion"
			champion_state["promoted_at"] = datetime.now(timezone.utc).isoformat()
			champion_state["source_candidate"] = target_path.name
			champion_name = self._checkpoint_filename("champion", generation, champion_state["model_digest"])
			champion_path = self._dir / champion_name
			self._atomic_write_checkpoint(champion_state, champion_path)
			self._record_lineage(champion_state, champion_path, promoted=True)
		else:
			champion_state = state
			champion_path = target_path
		best_path = self._dir / "best.pt"
		temp_link_path = self._dir / "best.pt.tmp"
		if temp_link_path.exists():
			temp_link_path.unlink()
		try:
			os.symlink(champion_path.name, temp_link_path)
			os.replace(temp_link_path, best_path)
		except Exception as error:
			from aurorachess.errors import CheckpointError
			raise CheckpointError(
				message=f"Failed to create atomic best.pt symlink for generation {generation}.",
				code="ERR-CKP-005",
				details=f"Symlink operation failed: {error}",
				context={"generation": generation, "target_name": champion_path.name},
				resolution="Ensure current filesystem supports symlinks and process has sufficient privileges.",
			) from error
		self._metadata["best_generation"] = generation
		self._metadata["best_checkpoint"] = champion_path.name
		self._metadata["best_model_digest"] = champion_state["model_digest"]
		for entry in self._metadata.get("lineage", []):
			if entry.get("checkpoint") in {target_path.name, champion_path.name}:
				entry["promoted"] = True
		self._save_metadata()
		return champion_path

	def get_best_generation(self) -> Optional[int]:
		"""Get the generation number of the current best model."""
		return self._metadata.get("best_generation")

	def list_generations(self) -> list[int]:
		"""List all saved generation numbers."""
		generations = {
			int(entry["generation"])
			for entry in self._metadata.get("lineage", [])
			if isinstance(entry.get("generation"), int)
		}
		for path in self._dir.glob("generation_*.pt"):
			try:
				gen_str = path.stem.split("_")[1]
				generations.add(int(gen_str))
			except (IndexError, ValueError):
				continue
		return sorted(generations)

	def get_checkpoint_path(self, generation: int) -> Path:
		"""Resolve the newest candidate, champion, or legacy file for a generation."""
		entries = [
			entry for entry in self._metadata.get("lineage", [])
			if entry.get("generation") == generation and isinstance(entry.get("checkpoint"), str)
		]
		for role in ("candidate", "champion"):
			for entry in reversed(entries):
				checkpoint_name = entry.get("checkpoint")
				if entry.get("role") == role and isinstance(checkpoint_name, str):
					path = self._dir / checkpoint_name
					if path.exists():
						return path
		return self._dir / f"generation_{generation:06d}.pt"
