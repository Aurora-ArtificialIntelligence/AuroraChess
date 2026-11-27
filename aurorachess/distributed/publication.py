"""Immutable checkpoint publication and worker acknowledgement records."""

from __future__ import annotations
import os
import stat
import hashlib
import tempfile
from pathlib import Path
from threading import Lock
from dataclasses import dataclass
from datetime import datetime, timezone

@dataclass(frozen=True)
class PublishedCheckpoint:
	"""One immutable model version offered to inference or self-play workers."""

	version: int
	path: str
	sha256: str
	published_at: str

class CheckpointPublicationRegistry:
	"""Thread-safe local registry matching the future remote publication contract."""

	def __init__(self, snapshot_dir: str | Path | None = None) -> None:
		"""Initialise an empty publication registry."""
		self._lock = Lock()
		self._current: PublishedCheckpoint | None = None
		self._acknowledgements: dict[int, set[str]] = {}
		self._snapshot_dir = Path(snapshot_dir).expanduser().resolve() if snapshot_dir is not None else None

	def publish(self, checkpoint_path: str | Path) -> PublishedCheckpoint:
		"""Copy and publish one complete checkpoint as the next immutable version."""
		path = Path(checkpoint_path).expanduser().resolve()
		if not path.is_file():
			raise FileNotFoundError(path)
		with self._lock:
			version = 1 if self._current is None else self._current.version + 1
			snapshot_dir = self._snapshot_dir or path.parent / ".aurorachess-publications"
			snapshot_dir.mkdir(parents=True, exist_ok=True)
			digest = hashlib.sha256()
			temporary_path = None
			try:
				with path.open("rb") as checkpoint_file, tempfile.NamedTemporaryFile(
					mode="wb",
					dir=snapshot_dir,
					prefix=".publication-",
					delete=False,
				) as snapshot_file:
					temporary_path = Path(snapshot_file.name)
					for block in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
						digest.update(block)
						snapshot_file.write(block)
					snapshot_file.flush()
					os.fsync(snapshot_file.fileno())
				digest_text = digest.hexdigest()
				suffix = path.suffix or ".bin"
				snapshot_path = snapshot_dir / f"checkpoint-v{version:08d}-{digest_text}{suffix}"
				if snapshot_path.exists():
					existing_digest = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
					if existing_digest != digest_text:
						raise RuntimeError(f"Existing publication snapshot has invalid content: {snapshot_path}")
					temporary_path.unlink()
					temporary_path = None
				else:
					os.replace(temporary_path, snapshot_path)
					temporary_path = None
				os.chmod(snapshot_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
			except BaseException:
				if temporary_path is not None and temporary_path.exists():
					temporary_path.unlink()
				raise
			publication = PublishedCheckpoint(
				version=version,
				path=str(snapshot_path),
				sha256=digest_text,
				published_at=datetime.now(timezone.utc).isoformat(),
			)
			self._current = publication
			self._acknowledgements[version] = set()
			return publication

	def current(self) -> PublishedCheckpoint | None:
		"""Return the latest complete publication."""
		with self._lock:
			return self._current

	def acknowledge(self, worker_id: str, version: int) -> None:
		"""Record that a worker has loaded and warmed a published model version."""
		with self._lock:
			if version not in self._acknowledgements:
				raise KeyError(f"Unknown checkpoint publication version {version}.")
			self._acknowledgements[version].add(worker_id)

	def acknowledged_workers(self, version: int) -> frozenset[str]:
		"""Return the workers that confirmed one publication version."""
		with self._lock:
			return frozenset(self._acknowledgements.get(version, set()))
