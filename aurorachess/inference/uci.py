"""Universal Chess Interface protocol implementation for AuroraChess."""

from __future__ import annotations
import os
import sys
import time
from aurorachess import rules as chess
import logging
import threading
from dataclasses import dataclass, replace
from typing import Optional, List, Dict, Any
from aurorachess.inference.engine import InferenceEngine
from aurorachess.inference.time_control import (
	ClockState,
	SearchLimits,
	TimeBudget,
	TimeManager,
	parse_uci_go,
)
from aurorachess.variants import ModelStore, built_in_variants, get_variant
from aurorachess.logging import log_event
from aurorachess.errors import AuroraChessError

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# UCI Option Data Container
# -------------------------------------------------------------------------

@dataclass
class UCIOption:
	"""Represents a configurable UCI engine option."""

	name: str
	type: str
	default: Any
	min_val: Optional[int] = None
	max_val: Optional[int] = None
	options: Optional[List[str]] = None
	value: Any = None

	def __post_init__(self) -> None:
		"""Initialise the active value from the advertised default."""
		if self.value is None:
			self.value = self.default

	def to_uci_string(self) -> str:
		default = str(self.default).lower() if isinstance(self.default, bool) else self.default
		s = f"option name {self.name} type {self.type} default {default}"
		if self.min_val is not None:
			s += f" min {self.min_val}"
		if self.max_val is not None:
			s += f" max {self.max_val}"
		if self.options is not None:
			for opt in self.options:
				s += f" var {opt}"
		return s

@dataclass(frozen=True)
class _SearchResult:
	"""Protocol-facing summary of one unrestricted or root-restricted search."""

	best_move: chess.Move
	centipawns: float
	principal_variation: tuple[chess.Move, ...]
	depth: int
	nodes: int
	elapsed_seconds: float

# -------------------------------------------------------------------------
# UCI Engine Protocol Server
# -------------------------------------------------------------------------

class UCIEngine:
	"""UCI protocol implementation for chess GUI compatibility."""

	def __init__(self) -> None:
		"""Initialise the UCI engine."""
		self.engine: Optional[InferenceEngine] = None
		self.board = get_variant().create_board()
		default_threads = max(1, os.cpu_count() or 1)
		default_model_path = str(ModelStore().resolve().best_checkpoint)
		self.options = {
			'ModelPath': UCIOption('ModelPath', 'string', default=default_model_path),
			'Variant': UCIOption('Variant', 'combo', default='standard', options=[variant.name for variant in built_in_variants()]),
			'Depth': UCIOption('Depth', 'spin', default=15, min_val=1, max_val=100),
			'NumSimulations': UCIOption('NumSimulations', 'spin', default=400, min_val=1, max_val=10000),
			'SkillLevel': UCIOption('SkillLevel', 'spin', default=20, min_val=0, max_val=20),
			'Threads': UCIOption('Threads', 'spin', default=default_threads, min_val=1, max_val=128),
			'Ponder': UCIOption('Ponder', 'check', default=False),
		}
		self._model_path_is_automatic = True
		self.search_thread: Optional[threading.Thread] = None
		self.stop_search = threading.Event()
		self.time_manager = TimeManager()
		self.last_clock_state: Optional[ClockState] = None
		self.last_search_limits: Optional[SearchLimits] = None
		self.last_time_budget: Optional[TimeBudget] = None
		self._search_lock = threading.RLock()
		self._search_sequence = 0
		self._active_search_id: Optional[int] = None
		self._active_board: Optional[chess.Board] = None
		self._pending_result: Optional[tuple[str, str]] = None
		self._defer_bestmove = False
		self._pondering = False
		self._bestmove_sent = False
		self._recent_move_latency_ms = 0.0

	def run(self) -> None:
		"""Main UCI loop."""
		try:
			while True:
				try:
					line = sys.stdin.readline()
					if not line:
						break
					line = line.strip()
					if not line:
						continue
					self._handle_command(line)
				except EOFError:
					break
				except (OSError, RuntimeError, TypeError, ValueError):
					log_event(
						logger,
						logging.ERROR,
						"uci.command_failed",
						"Unhandled UCI command processing failure.",
						exc_info=True,
						error_code="ERR-INF-002",
					)
		finally:
			self._stop_active_search(emit_bestmove=False)
			self._close_engine()

	def _send(self, msg: str) -> None:
		"""Send a message to stdout."""
		print(msg, flush=True)

	def _handle_command(self, line: str) -> None:
		"""Parse and handle a UCI command."""
		tokens = line.split()
		if not tokens:
			return
		cmd = tokens[0]
		log_event(
			logger,
			logging.DEBUG,
			"uci.command_received",
			"Received UCI command.",
			command=cmd,
			arguments=tokens[1:],
		)
		handlers = {
			'uci': self._cmd_uci,
			'isready': self._cmd_isready,
			'setoption': self._cmd_setoption,
			'ucinewgame': self._cmd_ucinewgame,
			'position': self._cmd_position,
			'go': self._cmd_go,
			'ponderhit': self._cmd_ponderhit,
			'stop': self._cmd_stop,
			'quit': self._cmd_quit,
		}
		handler = handlers.get(cmd)
		if handler:
			handler(tokens)

	def _cmd_uci(self, tokens: List[str]) -> None:
		self._send("id name AuroraChess")
		self._send("id author Aurora AI")
		for opt in self.options.values():
			self._send(opt.to_uci_string())
		self._send("uciok")

	def _cmd_isready(self, tokens: List[str]) -> None:
		if self.engine is None:
			self._load_engine_safely()
		self._send("readyok")

	def _cmd_setoption(self, tokens: List[str]) -> None:
		try:
			name_idx = tokens.index("name") + 1
			value_idx = tokens.index("value") + 1
			name = " ".join(tokens[name_idx:value_idx-1])
			val_str = " ".join(tokens[value_idx:])
		except (IndexError, ValueError):
			self._send("info string [ERR-INF-002] Invalid setoption command.")
			return
		opt = self.options.get(name)
		if opt is None:
			self._send(f"info string [ERR-INF-002] Unknown option: {name}.")
			return
		try:
			if opt.type == 'spin':
				value: Any = int(val_str)
			elif opt.type == 'check':
				if val_str.lower() not in {'true', 'false'}:
					raise ValueError
				value = val_str.lower() == 'true'
			else:
				value = val_str
		except ValueError:
			self._send(f"info string [ERR-INF-002] Invalid value for {name}: {val_str}.")
			return
		if opt.type == 'spin' and (opt.min_val is not None and value < opt.min_val or opt.max_val is not None and value > opt.max_val):
			self._send(f"info string [ERR-INF-002] Value for {name} is out of range.")
			return
		if opt.type == 'combo' and opt.options is not None and value not in opt.options:
			self._send(f"info string [ERR-INF-002] Unsupported value for {name}: {value}.")
			return
		opt.value = value
		if name == 'Variant':
			self._stop_active_search(emit_bestmove=False)
			self._close_engine()
			self.board = get_variant(value).create_board()
			if self._model_path_is_automatic:
				self.options['ModelPath'].value = str(ModelStore().resolve(value).best_checkpoint)
			return
		if name == 'ModelPath':
			self._stop_active_search(emit_bestmove=False)
			self._close_engine()
			self._model_path_is_automatic = False
			return
		if self.engine is None:
			return
		if name == 'SkillLevel':
			self.engine.set_difficulty(value)
		elif name == 'Depth':
			self.engine.depth = value
			self.engine.set_difficulty(self.engine.skill_level)
		elif name == 'NumSimulations':
			self.engine.num_simulations = value
			self.engine.set_difficulty(self.engine.skill_level)
		elif name == 'Threads':
			self.engine.device_manager.optimise_for_inference(value)

	def _cmd_ucinewgame(self, tokens: List[str]) -> None:
		self._stop_active_search(emit_bestmove=False)
		self.board = get_variant(self.options['Variant'].value).create_board()

	def _cmd_position(self, tokens: List[str]) -> None:
		if len(tokens) < 2:
			return
		if tokens[1] == "startpos":
			self.board = get_variant(self.options['Variant'].value).create_board()
			moves_idx = 2
		elif tokens[1] == "fen":
			try:
				moves_idx = tokens.index("moves")
				fen = " ".join(tokens[2:moves_idx])
			except ValueError:
				fen = " ".join(tokens[2:])
				moves_idx = len(tokens)
			self.board = get_variant(self.options['Variant'].value).create_board()
			self.board.set_fen(fen)
		else:
			return
		if moves_idx < len(tokens) and tokens[moves_idx] == "moves":
			for move_str in tokens[moves_idx+1:]:
				try:
					self.board.push_uci(move_str)
				except ValueError:
					pass
		log_event(
			logger,
			logging.DEBUG,
			"uci.position_updated",
			"Updated UCI board position.",
			fen=self.board.fen(),
			move_count=len(self.board.move_stack),
			variant=self.options['Variant'].value,
		)

	def _cmd_go(self, tokens: List[str]) -> None:
		if self.engine is None and not self._load_engine_safely():
			legal_moves = list(self.board.legal_moves)
			fallback = legal_moves[0].uci() if legal_moves else "0000"
			self._send(f"bestmove {fallback}")
			return
		self._stop_active_search(emit_bestmove=False)
		self.stop_search.clear()
		try:
			clock, limits = parse_uci_go(tokens, self.board.turn)
		except ValueError:
			self._send("info string [ERR-INF-002] Invalid go time or node limit.")
			return
		clock = replace(clock, recent_move_latency_ms=self._recent_move_latency_ms)
		budget = self.time_manager.allocate(self.board, clock, limits)
		allowed_moves = self._resolve_search_moves(self.board, limits)
		if limits.search_moves and not allowed_moves:
			self._send("info string [ERR-INF-002] No legal go searchmoves were supplied.")
			return
		self.last_clock_state = clock
		self.last_search_limits = limits
		self.last_time_budget = budget
		with self._search_lock:
			self._search_sequence += 1
			search_id = self._search_sequence
			self._active_search_id = search_id
			self._active_board = self.board.copy()
			self._pending_result = None
			self._defer_bestmove = limits.ponder or limits.infinite
			self._pondering = limits.ponder
			self._bestmove_sent = False
		log_event(
			logger,
			logging.DEBUG,
			"uci.search_budget_allocated",
			"Allocated a clock-safe UCI search budget.",
			clock_state=clock.__dict__,
			search_limits=limits.__dict__,
			time_budget=budget.__dict__,
			position_fen=self.board.fen(),
		)
		self.search_thread = threading.Thread(
			target=self._search_worker,
			args=(self.board.copy(), limits, budget, search_id),
			daemon=True,
		)
		self.search_thread.start()

	def _search_worker(
		self,
		board: chess.Board,
		limits: SearchLimits,
		budget: TimeBudget,
		search_id: int,
	) -> None:
		"""Execute one search and publish exactly one legal UCI result."""
		worker_started = time.monotonic()
		if self.engine is None:
			return
		allowed_moves = self._resolve_search_moves(board, limits)
		legal_moves = allowed_moves or list(board.legal_moves)
		if not legal_moves:
			self._complete_search(search_id, "info depth 0 nodes 0 time 0", "bestmove 0000")
			return
		try:
			if budget.use_fast_path:
				immediate_fallback = (
					budget.hard_seconds is not None
					and budget.hard_seconds <= self.time_manager.minimum_search_ms / 1000.0
				)
				best_move = legal_moves[0] if immediate_fallback else self.engine.get_fast_move(board)
				if best_move not in legal_moves:
					best_move = legal_moves[0]
				reason = "expired-clock legal fallback" if immediate_fallback else "clock-safe policy move"
				info = f"info depth 0 nodes 0 time 0 string {reason}"
			else:
				repeat_chunks = (
					(limits.infinite or limits.ponder)
					and limits.nodes is None
					and limits.depth is None
					and limits.mate is None
					and limits.move_time_ms is None
				)
				result = self._run_search_once(board, limits, budget, legal_moves, repeated=repeat_chunks)
				accumulated_nodes = result.nodes
				while repeat_chunks and not self.stop_search.wait(0.001):
					latest = self._run_search_once(board, limits, budget, legal_moves, repeated=True)
					accumulated_nodes += latest.nodes
					result = _SearchResult(
						best_move=latest.best_move,
						centipawns=latest.centipawns,
						principal_variation=latest.principal_variation,
						depth=max(result.depth, latest.depth),
						nodes=accumulated_nodes,
						elapsed_seconds=max(0.0, time.monotonic() - worker_started),
					)
				best_move = result.best_move
				score_cp = int(round(result.centipawns))
				n_nodes = result.nodes
				reached_depth = result.depth
				nps = int(n_nodes / max(0.001, result.elapsed_seconds))
				time_ms = int(result.elapsed_seconds * 1000)
				self._recent_move_latency_ms = max(
					0.0,
					(time.monotonic() - worker_started - result.elapsed_seconds) * 1000.0,
				)
				pv_str = " ".join(move.uci() for move in result.principal_variation)
				info = f"info depth {reached_depth} score cp {score_cp} nodes {n_nodes} nps {nps} time {time_ms} pv {pv_str}"
			self._complete_search(search_id, info, f"bestmove {best_move.uci()}")
		except Exception:
			log_event(
				logger,
				logging.ERROR,
				"uci.search_failed",
				"UCI search failed; returning a legal fallback move.",
				exc_info=True,
			)
			self._complete_search(
				search_id,
				"info depth 0 nodes 0 time 0 string search failed; using legal fallback",
				f"bestmove {legal_moves[0].uci()}",
			)

	def _run_search_once(
		self,
		board: chess.Board,
		limits: SearchLimits,
		budget: TimeBudget,
		legal_moves: list[chess.Move],
		*,
		repeated: bool,
	) -> _SearchResult:
		"""Run one bounded search chunk, constraining root moves when requested."""
		assert self.engine is not None
		nodes = limits.nodes
		if nodes is None and repeated:
			nodes = max(2_000, int(self.engine.num_simulations or 0))
		depth = self._effective_depth(limits)
		if limits.search_moves:
			return self._search_restricted_root(board, legal_moves, depth, nodes, budget)
		started = time.monotonic()
		evaluation = self.engine.evaluate_board(
			board,
			time_limit=budget.hard_seconds,
			soft_time_limit=budget.soft_seconds,
			num_simulations=nodes,
			depth=depth,
			should_stop=self.stop_search.is_set,
			clock_state=self.last_clock_state,
		)
		best_move = evaluation.best_move if evaluation.best_move in legal_moves else max(
			legal_moves,
			key=lambda move: evaluation.policy.get(move, 0.0),
		)
		pv = self._legal_principal_variation(board, best_move, evaluation.principal_variation)
		return _SearchResult(
			best_move=best_move,
			centipawns=float(evaluation.centipawns),
			principal_variation=pv,
			depth=int(getattr(evaluation, 'depth', 1)),
			nodes=int(evaluation.nodes_searched),
			elapsed_seconds=max(0.0, time.monotonic() - started),
		)

	def _search_restricted_root(
		self,
		board: chess.Board,
		allowed_moves: list[chess.Move],
		depth: Optional[int],
		nodes: Optional[int],
		budget: TimeBudget,
	) -> _SearchResult:
		"""Search only supplied root moves by evaluating each resulting position."""
		assert self.engine is not None
		started = time.monotonic()
		best_move = allowed_moves[0]
		best_score = float('-inf')
		best_pv: tuple[chess.Move, ...] = (best_move,)
		best_depth = 0
		total_nodes = 0
		for index, move in enumerate(allowed_moves):
			if self.stop_search.is_set() and index > 0:
				break
			if nodes is not None:
				base_nodes, extra_nodes = divmod(nodes, len(allowed_moves))
				child_nodes = base_nodes + (1 if index < extra_nodes else 0)
				if child_nodes <= 0:
					break
			else:
				child_nodes = None
			remaining_candidates = len(allowed_moves) - index
			elapsed = time.monotonic() - started
			hard_share = self._remaining_share(budget.hard_seconds, elapsed, remaining_candidates)
			soft_share = self._remaining_share(budget.soft_seconds, elapsed, remaining_candidates)
			if hard_share is not None and hard_share <= 0.0 and index > 0:
				break
			child = board.copy()
			child.push(move)
			child_depth = max(1, depth - 1) if depth is not None else None
			evaluation = self.engine.evaluate_board(
				child,
				time_limit=hard_share,
				soft_time_limit=soft_share,
				num_simulations=child_nodes,
				depth=child_depth,
				should_stop=self.stop_search.is_set,
				clock_state=self.last_clock_state,
			)
			total_nodes += int(evaluation.nodes_searched)
			root_score = -float(evaluation.centipawns)
			if root_score > best_score:
				best_move = move
				best_score = root_score
				best_pv = self._legal_principal_variation(board, move, evaluation.principal_variation)
				best_depth = int(getattr(evaluation, 'depth', 0)) + 1
		if best_score == float('-inf'):
			best_score = 0.0
		return _SearchResult(
			best_move=best_move,
			centipawns=best_score,
			principal_variation=best_pv,
			depth=best_depth,
			nodes=total_nodes,
			elapsed_seconds=max(0.0, time.monotonic() - started),
		)

	@staticmethod
	def _remaining_share(limit: Optional[float], elapsed: float, remaining_candidates: int) -> Optional[float]:
		"""Divide the remaining wall-clock limit fairly across root candidates."""
		if limit is None:
			return None
		return max(0.0, limit - elapsed) / max(1, remaining_candidates)

	@staticmethod
	def _effective_depth(limits: SearchLimits) -> Optional[int]:
		"""Map UCI depth and mate horizons to an honest finite MCTS depth cap."""
		depth_limits = []
		if limits.depth is not None:
			depth_limits.append(limits.depth)
		if limits.mate is not None:
			depth_limits.append(max(1, limits.mate * 2))
		return min(depth_limits) if depth_limits else None

	@staticmethod
	def _legal_principal_variation(
		board: chess.Board,
		best_move: chess.Move,
		continuation: List[chess.Move],
	) -> tuple[chess.Move, ...]:
		"""Prefix and validate a principal variation before writing UCI output."""
		pv = [best_move]
		position = board.copy()
		position.push(best_move)
		for move in continuation:
			if move == best_move and len(pv) == 1:
				continue
			if move not in position.legal_moves:
				break
			pv.append(move)
			position.push(move)
		return tuple(pv)

	def _cmd_stop(self, tokens: List[str]) -> None:
		self._stop_active_search(emit_bestmove=True)

	def _cmd_ponderhit(self, tokens: List[str]) -> None:
		"""Finish the active ponder and release its best available legal result."""
		with self._search_lock:
			if not self._pondering:
				return
			self._pondering = False
			self._defer_bestmove = False
			pending = self._pending_result
			search_id = self._active_search_id
			self._pending_result = None
		self.stop_search.set()
		if pending is not None and search_id is not None:
			self._emit_result(search_id, pending)

	def _cmd_quit(self, tokens: List[str]) -> None:
		self._stop_active_search(emit_bestmove=False)
		self._close_engine()
		sys.exit(0)

	def _complete_search(self, search_id: int, info: str, bestmove: str) -> None:
		"""Store deferred results or emit an active search result exactly once."""
		result = (info, bestmove)
		with self._search_lock:
			if search_id != self._active_search_id:
				return
			if self._defer_bestmove:
				self._pending_result = result
				return
		self._emit_result(search_id, result)

	def _emit_result(self, search_id: int, result: tuple[str, str]) -> None:
		"""Emit one info/bestmove pair if the search has not already answered."""
		with self._search_lock:
			if search_id != self._active_search_id or self._bestmove_sent:
				return
			self._bestmove_sent = True
		self._send(result[0])
		self._send(result[1])

	def _stop_active_search(self, *, emit_bestmove: bool) -> None:
		"""Stop, join and retire the active worker without duplicate bestmoves."""
		if not emit_bestmove:
			with self._search_lock:
				self._active_search_id = None
		self.stop_search.set()
		thread = self.search_thread
		if thread is not None and thread.is_alive() and thread is not threading.current_thread():
			thread.join(timeout=5.0)
		with self._search_lock:
			search_id = self._active_search_id
			pending = self._pending_result
			already_sent = self._bestmove_sent
			board = self._active_board
			self._defer_bestmove = False
			self._pondering = False
			self._pending_result = None
		if emit_bestmove and search_id is not None and not already_sent:
			if pending is not None:
				self._emit_result(search_id, pending)
			elif board is not None:
				legal_moves = list(board.legal_moves)
				fallback = legal_moves[0].uci() if legal_moves else "0000"
				self._emit_result(search_id, ("info depth 0 nodes 0 time 0 string stopped", f"bestmove {fallback}"))
		with self._search_lock:
			self._active_search_id = None
			self._active_board = None
		self.search_thread = None

	@staticmethod
	def _resolve_search_moves(board: chess.Board, limits: SearchLimits) -> list[chess.Move]:
		"""Resolve UCI searchmoves to legal moves for the active variant."""
		if not limits.search_moves:
			return []
		moves = []
		for text in limits.search_moves:
			try:
				move = board.parse_uci(text)
			except ValueError:
				continue
			if move in board.legal_moves:
				moves.append(move)
		return moves

	def _close_engine(self) -> None:
		"""Release inference workers before replacing or quitting the UCI engine."""
		engine = self.engine
		self.engine = None
		close = getattr(engine, "close", None)
		if close is None:
			return
		try:
			close()
		except Exception:
			log_event(
				logger,
				logging.WARNING,
				"uci.engine_close_failed",
				"Inference engine cleanup failed while changing UCI state.",
				exc_info=True,
			)

	def _load_engine(self) -> None:
		"""Load the inference engine lazily."""
		model_path = self.options['ModelPath'].value
		skill_level = self.options['SkillLevel'].value
		depth_val = self.options['Depth'].value
		num_sims = self.options['NumSimulations'].value
		threads_val = self.options['Threads'].value
		self.engine = InferenceEngine(
			model_path=model_path,
			skill_level=skill_level,
			depth=depth_val,
			num_simulations=num_sims,
			variant=self.options['Variant'].value,
		)
		if self.engine.device.type == 'cpu':
			self.engine.device_manager.optimise_for_inference(threads_val)

	def _load_engine_safely(self) -> bool:
		"""Load the configured model while keeping UCI stdout responsive on failure."""
		try:
			self._load_engine()
			return True
		except (AuroraChessError, OSError, RuntimeError, TypeError, ValueError) as error:
			code = getattr(error, "code", "ERR-INF-001")
			log_event(
				logger,
				logging.ERROR,
				"uci.engine_load_failed",
				"Could not load the configured UCI model.",
				exc_info=True,
				error_code=code,
			)
			self.engine = None
			self._send(f"info string [{code}] Could not load the configured AuroraChess model.")
			return False
