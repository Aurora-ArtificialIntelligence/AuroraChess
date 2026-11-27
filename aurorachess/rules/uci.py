from __future__ import annotations
"""Small UCI-process clients for Stockfish-family analysis."""

import time
import queue
import asyncio
import threading
from collections import deque
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from aurorachess.rules.core import BoardState, Move
from aurorachess.errors import InferenceError

@dataclass(frozen=True)
class AnalysisLine:
	"""One UCI multipv line in side-to-move centipawns."""

	score_cp: int
	pv: tuple[Move, ...]
	depth: Optional[int] = None
	nodes: Optional[int] = None
	multipv: int = 1

def _parse_info(line: str, board: BoardState) -> Optional[AnalysisLine]:
	"""Parse a UCI info line with score and principal variation."""
	tokens = line.split()
	if not tokens or tokens[0] != "info" or "score" not in tokens or "pv" not in tokens:
		return None
	values: dict[str, int] = {}
	for key in ("depth", "nodes", "multipv"):
		if key in tokens:
			try:
				values[key] = int(tokens[tokens.index(key) + 1])
			except (ValueError, IndexError):
				pass
	score_index = tokens.index("score")
	try:
		score_kind = tokens[score_index + 1]
		score_value = int(tokens[score_index + 2])
	except (ValueError, IndexError):
		return None
	score_cp = score_value if score_kind == "cp" else (100_000 - min(abs(score_value), 99) * 100) * (1 if score_value > 0 else -1)
	position = board.copy(stack=False)
	pv: list[Move] = []
	for move_text in tokens[tokens.index("pv") + 1:]:
		try:
			move = position.parse_uci(move_text)
		except ValueError:
			break
		if move not in position.legal_moves:
			break
		pv.append(move)
		position.push(move)
	return AnalysisLine(score_cp, tuple(pv), values.get("depth"), values.get("nodes"), values.get("multipv", 1))

class AsyncUCIClient:
	"""Asynchronous UCI subprocess with bounded command transactions."""

	def __init__(self, executable: str | Path, timeout: float = 30.0, search_timeout: float = 300.0) -> None:
		"""Record the engine executable without starting it."""
		self.timeout = max(0.01, timeout)
		self.search_timeout = max(0.01, search_timeout)
		self.executable = str(executable)
		self.process: Optional[asyncio.subprocess.Process] = None
		self.options: set[str] = set()

	async def start(self) -> AsyncUCIClient:
		"""Start the engine and complete the UCI handshake."""
		self.process = await asyncio.create_subprocess_exec(self.executable, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
		await self._send("uci")
		for line in await self._read_until("uciok"):
			if line.startswith("option name "):
				name = line[len("option name "):].split(" type ", 1)[0]
				self.options.add(name)
		await self._send("isready")
		await self._read_until("readyok")
		return self

	async def configure(self, options: dict[str, object]) -> None:
		"""Set supported UCI options and wait for readiness."""
		for name, value in options.items():
			if self.options and name not in self.options:
				continue
			text = "true" if value is True else "false" if value is False else str(value)
			await self._send(f"setoption name {name} value {text}")
		await self._send("isready")
		await self._read_until("readyok")

	async def analyse(self, board: BoardState, depth: int = 28, time_limit: Optional[float] = None, multipv: int = 1) -> tuple[AnalysisLine, ...]:
		"""Analyse a position and return final principal variations."""
		if self.process is None:
			await self.start()
		if multipv > 1:
			await self.configure({"MultiPV": multipv})
		await self._send(f"position fen {board.fen(en_passant='fen', promoted=True)}")
		limit = f"movetime {max(1, int(time_limit * 1000))}" if time_limit is not None else f"depth {depth}"
		await self._send(f"go {limit}")
		lines: dict[int, AnalysisLine] = {}
		for text in await self._read_until("bestmove", prefix=True, timeout=min(self.search_timeout, time_limit + self.timeout) if time_limit is not None else self.search_timeout):
			analysis = _parse_info(text, board)
			if analysis is not None and analysis.pv:
				lines[analysis.multipv] = analysis
		return tuple(lines[index] for index in sorted(lines))

	async def quit(self) -> None:
		"""Request shutdown, then terminate and reap within a fixed deadline."""
		process = self.process
		if process is None:
			return
		try:
			if process.returncode is None:
				try:
					await asyncio.wait_for(self._send("quit"), timeout=0.2)
					await asyncio.wait_for(process.wait(), timeout=1.0)
				except (BrokenPipeError, ConnectionResetError, TimeoutError):
					if process.returncode is None:
						process.kill()
					await asyncio.wait_for(process.wait(), timeout=1.0)
		finally:
			self.process = None

	async def _send(self, command: str) -> None:
		"""Write one UCI command."""
		if self.process is None or self.process.stdin is None:
			raise RuntimeError("UCI engine has not been started.")
		self.process.stdin.write((command + "\n").encode("utf-8"))
		await asyncio.wait_for(self.process.stdin.drain(), self.timeout)

	async def _read_until(self, marker: str, prefix: bool = False, timeout: Optional[float] = None) -> list[str]:
		"""Bound the whole transaction, including engines that emit endless info."""
		if self.process is None or self.process.stdout is None:
			raise RuntimeError("UCI engine has not been started.")
		deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
		lines: deque[str] = deque(maxlen=4096)
		try:
			while True:
				raw = await asyncio.wait_for(self.process.stdout.readline(), max(0.0, deadline - time.monotonic()))
				if not raw:
					raise EOFError(marker)
				line = raw.decode("utf-8", errors="replace").strip()
				lines.append(line)
				if line.startswith(marker) if prefix else line == marker:
					return list(lines)
		except (TimeoutError, EOFError) as error:
			await self.quit()
			raise InferenceError(message="External UCI transaction failed.", code="ERR-INF-008", details=f"Engine did not complete {marker!r}: {type(error).__name__}.", resolution="Check the engine executable or increase its transaction timeout.") from error
		except asyncio.CancelledError:
			await self.quit()
			raise

class UCIClient:
	"""Synchronous UCI client used by the training mentor."""

	def __init__(self, executable: str | Path, timeout: float = 30.0, search_timeout: float = 300.0) -> None:
		"""Start a line-buffered UCI process."""
		self.timeout = max(0.01, timeout)
		self.search_timeout = max(0.01, search_timeout)
		self._lines: queue.Queue[str] = queue.Queue(maxsize=4096)
		self._closed = threading.Event()
		self.process = subprocess.Popen([str(executable)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1)
		self._reader = threading.Thread(target=self._pump, daemon=True)
		self._reader.start()
		self.options: set[str] = set()
		self._send("uci")
		for line in self._read_until("uciok"):
			if line.startswith("option name "):
				self.options.add(line[len("option name "):].split(" type ", 1)[0])
		self._send("isready")
		self._read_until("readyok")

	def configure(self, options: dict[str, object]) -> None:
		"""Set supported engine options."""
		for name, value in options.items():
			if self.options and name not in self.options:
				continue
			text = "true" if value is True else "false" if value is False else str(value)
			self._send(f"setoption name {name} value {text}")
		self._send("isready")
		self._read_until("readyok")

	def analyse(self, board: BoardState, depth: int = 28, time_limit: Optional[float] = None, multipv: int = 1) -> tuple[AnalysisLine, ...]:
		"""Analyse one position with depth or wall-clock bounds."""
		if multipv > 1:
			self.configure({"MultiPV": multipv})
		self._send(f"position fen {board.fen(en_passant='fen', promoted=True)}")
		limit = f"movetime {max(1, int(time_limit * 1000))}" if time_limit is not None else f"depth {depth}"
		self._send(f"go {limit}")
		lines: dict[int, AnalysisLine] = {}
		for text in self._read_until("bestmove", prefix=True, timeout=min(self.search_timeout, time_limit + self.timeout) if time_limit is not None else self.search_timeout):
			analysis = _parse_info(text, board)
			if analysis is not None and analysis.pv:
				lines[analysis.multipv] = analysis
		return tuple(lines[index] for index in sorted(lines))

	def quit(self) -> None:
		"""Stop, terminate and reap an engine within bounded shutdown waits."""
		self._closed.set()
		try:
			if self.process.poll() is None:
				try:
					self._send("stop")
					self._send("quit")
					self.process.wait(timeout=0.2)
				except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
					if self.process.poll() is None:
						self.process.terminate()
					try:
						self.process.wait(timeout=1.0)
					except subprocess.TimeoutExpired:
						self.process.kill()
						self.process.wait(timeout=1.0)
		finally:
			self._reader.join(timeout=1.0)
			if self.process.stdin is not None:
				self.process.stdin.close()
			if self.process.stdout is not None:
				self.process.stdout.close()

	def _pump(self) -> None:
		"""Read pipe output on a portable thread with bounded queue storage."""
		assert self.process.stdout is not None
		while not self._closed.is_set():
			line = self.process.stdout.readline()
			while not self._closed.is_set():
				try:
					self._lines.put(line, timeout=0.1)
					break
				except queue.Full:
					continue
			if not line:
				return

	def _send(self, command: str) -> None:
		"""Bound pipe writes as well as replies from a stalled subprocess."""
		if self.process.stdin is None:
			raise RuntimeError("UCI process stdin is unavailable.")
		errors: list[Exception] = []
		stream = self.process.stdin
		def write() -> None:
			try:
				stream.write(command + "\n")
				stream.flush()
			except Exception as error:
				errors.append(error)
		writer = threading.Thread(target=write, daemon=True)
		writer.start()
		writer.join(timeout=min(self.timeout, 0.2) if self._closed.is_set() else self.timeout)
		if writer.is_alive():
			if self.process.poll() is None:
				self.process.kill()
			self.process.wait(timeout=1.0)
			writer.join(timeout=1.0)
			raise InferenceError(message="External UCI command write timed out.", code="ERR-INF-008", details="The engine stopped consuming its command pipe.", resolution="Check the engine executable and restart the transaction.")
		if errors:
			raise errors[0]

	def _read_until(self, marker: str, prefix: bool = False, timeout: Optional[float] = None) -> list[str]:
		"""Read a bounded transaction even when the subprocess stops responding."""
		deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
		lines: deque[str] = deque(maxlen=4096)
		try:
			while True:
				if time.monotonic() >= deadline:
					raise queue.Empty
				line = self._lines.get(timeout=max(0.0, deadline - time.monotonic()))
				if not line:
					raise EOFError(marker)
				line = line.strip()
				lines.append(line)
				if line.startswith(marker) if prefix else line == marker:
					return list(lines)
		except (queue.Empty, EOFError) as error:
			self.quit()
			raise InferenceError(message="External UCI transaction failed.", code="ERR-INF-008", details=f"Engine did not complete {marker!r}: {type(error).__name__}.", resolution="Check the engine executable or increase its transaction timeout.") from error

__all__ = ["AnalysisLine", "AsyncUCIClient", "UCIClient"]
