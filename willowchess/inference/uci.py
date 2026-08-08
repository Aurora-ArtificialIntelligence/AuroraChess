import os
import sys
import threading
from dataclasses import dataclass
from typing import Optional, List, Dict, Any

import chess

from willowchess.inference.engine import InferenceEngine


@dataclass
class UCIOption:
    """Represents a configurable UCI engine option."""
    name: str
    type: str  # 'string', 'spin', 'check', 'combo', 'button'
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


class UCIEngine:
    """UCI protocol implementation for chess GUI compatibility.
    
    Supports standard UCI commands for use with chess GUIs such as
    Knights, Cute Chess, Banksia, and other UCI-compatible software.
    """
    
    def __init__(self):
        """Initialise the UCI engine."""
        self.engine: Optional[InferenceEngine] = None
        self.board = chess.Board()
        default_threads = max(1, os.cpu_count() or 1)
        self.options = {
            'ModelPath': UCIOption('ModelPath', 'string', default='models/best.pt'),
            'Depth': UCIOption('Depth', 'spin', default=15, min_val=1, max_val=100),
            'NumSimulations': UCIOption('NumSimulations', 'spin', default=400, min_val=1, max_val=10000),
            'SkillLevel': UCIOption('SkillLevel', 'spin', default=20, min_val=0, max_val=20),
            'Threads': UCIOption('Threads', 'spin', default=default_threads, min_val=1, max_val=128),
        }
        self.search_thread: Optional[threading.Thread] = None
        self.stop_search = threading.Event()
    
    def run(self) -> None:
        """Main UCI loop. Reads from stdin, writes to stdout."""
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
            except Exception as e:
                # Handle gracefully to not crash the GUI
                pass
    
    def _send(self, msg: str) -> None:
        """Send a message to stdout."""
        print(msg, flush=True)

    def _handle_command(self, line: str) -> None:
        """Parse and handle a UCI command."""
        tokens = line.split()
        if not tokens:
            return
            
        cmd = tokens[0]
        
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
        # Expected format: setoption name <name> value <v>
        try:
            name_idx = tokens.index("name") + 1
            value_idx = tokens.index("value") + 1
            name = " ".join(tokens[name_idx:value_idx-1])
            val_str = " ".join(tokens[value_idx:])
            
            if name in self.options:
                opt = self.options[name]
                if opt.type == 'spin':
                    opt.value = int(val_str)
                else:
                    opt.value = val_str
                    
                if self.engine is not None:
                    if name == 'SkillLevel':
                        self.engine.set_difficulty(int(val_str))
                    elif name == 'Depth':
                        self.engine.depth = int(val_str)
                        if self.engine.skill_level == 20:
                            self.engine.mcts.config.depth = int(val_str)
                    elif name == 'NumSimulations':
                        self.engine.num_simulations = int(val_str)
                        if self.engine.skill_level == 20:
                            self.engine.mcts.config.num_simulations = int(val_str)
                    elif name == 'Threads':
                        threads_val = int(val_str)
                        self.engine.device_manager.optimise_for_inference(threads_val)
        except ValueError:
            pass

    def _cmd_ucinewgame(self, tokens: List[str]) -> None:
        self.board = chess.Board()

    def _cmd_position(self, tokens: List[str]) -> None:
        if len(tokens) < 2:
            return
            
        if tokens[1] == "startpos":
            self.board = chess.Board()
            moves_idx = 2
        elif tokens[1] == "fen":
            # Find where 'moves' starts if it exists
            try:
                moves_idx = tokens.index("moves")
                fen = " ".join(tokens[2:moves_idx])
            except ValueError:
                fen = " ".join(tokens[2:])
                moves_idx = len(tokens)
            self.board = chess.Board(fen)
        else:
            return
            
        if moves_idx < len(tokens) and tokens[moves_idx] == "moves":
            for move_str in tokens[moves_idx+1:]:
                try:
                    self.board.push_uci(move_str)
                except ValueError:
                    pass

    def _cmd_go(self, tokens: List[str]) -> None:
        # Start a background search
        if self.engine is None:
            self._load_engine()
            
        self.stop_search.clear()
        
        # Parse time controls or limits
        movetime = None
        nodes = None
        # basic parsing
        try:
            if "movetime" in tokens:
                idx = tokens.index("movetime")
                movetime = int(tokens[idx+1]) / 1000.0
            if "nodes" in tokens:
                idx = tokens.index("nodes")
                nodes = int(tokens[idx+1])
        except (ValueError, IndexError):
            pass

        self.search_thread = threading.Thread(
            target=self._search_worker,
            args=(self.board.copy(), movetime, nodes)
        )
        self.search_thread.start()

    def _search_worker(self, board: chess.Board, time_limit: Optional[float], nodes: Optional[int]) -> None:
        if self.engine is None:
            return
            
        try:
            # We evaluate position to get info
            eval_res = self.engine.evaluate_board(board)
            
            best_move = eval_res.best_move
            score_cp = int(eval_res.value * 100)
            n_nodes = eval_res.nodes_searched
            reached_depth = getattr(eval_res, 'depth', 1)
            nps = int(n_nodes / max(0.001, eval_res.evaluation_time))
            time_ms = int(eval_res.evaluation_time * 1000)
            pv_str = " ".join([m.uci() for m in eval_res.principal_variation])
            
            # Send info with actual search depth
            self._send(f"info depth {reached_depth} score cp {score_cp} nodes {n_nodes} nps {nps} time {time_ms} pv {pv_str}")
            
            # Since our MCTS is mostly stubbed and not asynchronous, we just output the best move right away
            self._send(f"bestmove {best_move.uci()}")
                
        except Exception:
            # Output a legal move as fallback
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
            num_simulations=num_sims
        )
        if self.engine.device.type == 'cpu':
            self.engine.device_manager.optimise_for_inference(threads_val)
