"""Universal Chess Interface protocol implementation for WillowChess."""

from __future__ import annotations
import os
import sys
import chess
import logging
import threading
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
from willowchess.inference.engine import InferenceEngine
from willowchess.variants import ModelStore, built_in_variants, get_variant
from willowchess.logging import log_event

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

	def __post_init__(self):
		if self.value is None:
			self.value = self.default

	def to_uci_string(self) -> str:
		s = f"option name {self.name} type {self.type} default {self.default}"
		if self.min_val is not None:
			s += f" min {self.min_val}"
		if self.max_val is not None:
			s += f" max {self.max_val}"
		if self.options is not None:
			for opt in self.options:
				s += f" var {opt}"
		return s

# -------------------------------------------------------------------------
# UCI Engine Protocol Server
# -------------------------------------------------------------------------

class UCIEngine:
	"""UCI protocol implementation for chess GUI compatibility."""

	def __init__(self):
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
		}
		self.search_thread: Optional[threading.Thread] = None
		self.stop_search = threading.Event()

	def run(self) -> None:
		"""Main UCI loop."""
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
			'stop': self._cmd_stop,
			'quit': self._cmd_quit,
		}
		handler = handlers.get(cmd)
		if handler:
			handler(tokens)

	def _cmd_uci(self, tokens: List[str]) -> None:
		self._send("id name WillowChess")
		self._send("id author Willow")
		for opt in self.options.values():
			self._send(opt.to_uci_string())
		self._send("uciok")

	def _cmd_isready(self, tokens: List[str]) -> None:
		if self.engine is None:
			self._load_engine()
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
			value: Any = int(val_str) if opt.type == 'spin' else val_str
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
			self.engine = None
			self.board = get_variant(value).create_board()
			if self.options['ModelPath'].value == self.options['ModelPath'].default:
				self.options['ModelPath'].value = str(ModelStore().resolve(value).best_checkpoint)
			return
		if name == 'ModelPath':
			self.engine = None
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
		if self.engine is None:
			self._load_engine()
		if self.search_thread is not None and self.search_thread.is_alive():
			self.stop_search.set()
			self.search_thread.join(timeout=5.0)
		self.stop_search.clear()
		movetime = None
		nodes = None
		try:
			if "movetime" in tokens:
				idx = tokens.index("movetime")
				movetime = int(tokens[idx+1]) / 1000.0
			if "nodes" in tokens:
				idx = tokens.index("nodes")
				nodes = int(tokens[idx+1])
			if movetime is None:
				clock_key = "wtime" if self.board.turn == chess.WHITE else "btime"
				increment_key = "winc" if self.board.turn == chess.WHITE else "binc"
				if clock_key in tokens:
					idx = tokens.index(clock_key)
					remaining_ms = int(tokens[idx + 1])
					increment_ms = 0
					if increment_key in tokens:
						increment_idx = tokens.index(increment_key)
						increment_ms = int(tokens[increment_idx + 1])
					movetime = max(0.001, (remaining_ms / 30 + increment_ms * 0.8) / 1000.0)
		except (ValueError, IndexError):
			self._send("info string [ERR-INF-002] Invalid go time or node limit.")
			return
		if nodes is not None and nodes <= 0 or movetime is not None and movetime < 0:
			self._send("info string [ERR-INF-002] Go limits must be positive.")
			return
		self.search_thread = threading.Thread(
			target=self._search_worker,
			args=(self.board.copy(), movetime, nodes),
			daemon=True,
		)
		self.search_thread.start()

	def _search_worker(self, board: chess.Board, time_limit: Optional[float], nodes: Optional[int]) -> None:
		if self.engine is None:
			return
		try:
			eval_res = self.engine.evaluate_board(
				board, time_limit=time_limit, num_simulations=nodes,
				should_stop=self.stop_search.is_set
			)
			best_move = eval_res.best_move
			score_cp = int(round(eval_res.centipawns))
			n_nodes = eval_res.nodes_searched
			reached_depth = getattr(eval_res, 'depth', 1)
			nps = int(n_nodes / max(0.001, eval_res.evaluation_time))
			time_ms = int(eval_res.evaluation_time * 1000)
			pv_str = " ".join([m.uci() for m in eval_res.principal_variation])
			self._send(f"info depth {reached_depth} score cp {score_cp} nodes {n_nodes} nps {nps} time {time_ms} pv {pv_str}")
			self._send(f"bestmove {best_move.uci()}")
		except Exception:
			legal_moves = list(board.legal_moves)
			if legal_moves:
				self._send(f"bestmove {legal_moves[0].uci()}")

	def _cmd_stop(self, tokens: List[str]) -> None:
		self.stop_search.set()
		if self.search_thread is not None and self.search_thread.is_alive():
			self.search_thread.join(timeout=5.0)

	def _cmd_quit(self, tokens: List[str]) -> None:
		self.stop_search.set()
		sys.exit(0)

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
