"""Interactive terminal chess GUI for AuroraChess."""

from __future__ import annotations
import os
import sys
import time
import shutil
from aurorachess import rules as chess
from pathlib import Path
from datetime import datetime
from typing import Optional, Any
from aurorachess.config import get_data_dir
from aurorachess.cli.display import BoardDisplay
from aurorachess.variants import VariantDefinition, get_variant
from aurorachess.reasoning import ReasoningMode
from aurorachess.inference.controller import ConditionalPremove, ConditionalPremoveSession

# -------------------------------------------------------------------------
# Terminal Chess GUI Subsystem
# -------------------------------------------------------------------------

class TerminalChessGUI:
	"""Interactive command-line interface for playing chess against AuroraChess."""

	def __init__(self, engine: Any, display: BoardDisplay,
				 human_games_dir: Optional[str] = None,
				 verbose: bool = False,
				 variant: VariantDefinition | str | None = None,
				 reasoning: ReasoningMode | str | None = None,
				 diagnostics: bool = False,
				 show_pondering: bool = False):
		"""Initialise the GUI."""
		self.engine = engine
		self.display = display
		self.variant = get_variant(variant) if isinstance(variant, str) or variant is None else variant
		self.board = self.variant.create_board()
		self.initial_board = self.board.copy(stack=False)
		self.move_history: list[str] = []
		self.reasoning_history: list[str] = []
		if human_games_dir is None:
			human_games_dir = str(get_data_dir() / "human_games")
		self.human_games_dir = Path(human_games_dir)
		self.human_games_dir.mkdir(parents=True, exist_ok=True)
		self.verbose = verbose
		self.reasoning = ReasoningMode.parse(reasoning, verbose=verbose)
		self.diagnostics = diagnostics
		self.show_pondering = show_pondering
		self.conditional_premove: Optional[ConditionalPremove] = None
		self._premove_session: Optional[ConditionalPremoveSession] = None
		self._resolved_premove: Optional[chess.Move] = None

	def play(self, player_colour: chess.Color = chess.WHITE,
			 difficulty: int = 20,
			 verbose: Optional[bool] = None,
			 reasoning: ReasoningMode | str | None = None,
			 diagnostics: Optional[bool] = None) -> None:
		"""Main game loop."""
		if verbose is not None:
			self.verbose = verbose
		if reasoning is not None or verbose is not None:
			self.reasoning = ReasoningMode.parse(reasoning, verbose=bool(verbose))
		if diagnostics is not None:
			self.diagnostics = diagnostics
		self.reasoning_history.clear()
		self.engine.set_difficulty(difficulty)
		human_name = "Human"
		engine_name = f"AuroraChess (Level {difficulty})"
		white_name = human_name if player_colour == chess.WHITE else engine_name
		black_name = engine_name if player_colour == chess.WHITE else human_name
		print("====================================================================")
		print("AuroraChess is an AlphaZero-style Chess Engine in PyTorch by Aurora AI")
		print("====================================================================\n")
		print(self.display.render_game_header(white_name, black_name))
		time.sleep(1)
		game_over = False
		plan_next_turn = False
		flipped = player_colour == chess.BLACK
		while not self.board.is_game_over() and not game_over:
			last_move = self.board.peek() if self.board.move_stack else None
			self._display_game_state(last_move, flipped=flipped)
			turn_details: list[str] = []
			if self.diagnostics:
				try:
					eval_result = self.engine.evaluate_board(self.board)
					turn_details = [
						self.display.render_evaluation_bar(eval_result.value),
						self.display.render_search_info(eval_result),
					]
				except Exception as error:
					turn_details = [f"Diagnostics unavailable: {error}"]
				print(*turn_details, sep="\n")
			if self.board.turn == player_colour:
				if plan_next_turn:
					plan_next_turn = False
					try:
						self._start_conditional_premove()
					except Exception as error:
						self._cancel_conditional_premove()
						print(f"Engine encountered an error: {error}")
						game_over = True
						break
				move = self.get_player_move()
				if move is None:
					self._cancel_conditional_premove()
					game_over = True
					break
				if isinstance(move, str):
					if move == "undo":
						self._cancel_conditional_premove()
						if len(self.board.move_stack) >= 2:
							if self.reasoning_history:
								self.reasoning_history.append("The last two moves were taken back.")
							self.board.pop()
							self.board.pop()
							self.move_history.pop()
							self.move_history.pop()
							self._resolved_premove = None
						else:
							print("Cannot undo further.")
							time.sleep(1)
						continue
				else:
					self._resolved_premove = self._resolve_conditional_premove(move)
					self.move_history.append(self.board.san(move))
					self.board.push(move)
			else:
				try:
					dots = "." if self.board.turn == chess.WHITE else "..."
					move_label = f"{self.board.fullmove_number}{dots}"
					if self._resolved_premove is not None and self._resolved_premove in self.board.legal_moves:
						engine_move = self._resolved_premove
						print("\nAuroraChess executes its conditional premove.")
						if self.reasoning != ReasoningMode.OFF:
							response = self.board.san(engine_move)
							reply = self.move_history[-1]
							thought = f"{move_label} I prepared {response} specifically for your {reply} during your turn."
							self.reasoning_history.append(thought)
							if not sys.stdout.isatty():
								print(thought, flush=True)
					else:
						status = "\nAuroraChess is thinking..."
						print(status, flush=True)

						def publish_reasoning(thought: str) -> None:
							self.reasoning_history.append(f"{move_label} {thought}")
							if not sys.stdout.isatty():
								print(self.reasoning_history[-1], flush=True)
							elif self.reasoning == ReasoningMode.LIVE:
								self._display_game_state(last_move, flipped=flipped)
								print(*turn_details, status, sep="\n", flush=True)

						engine_move = self.engine.get_best_move(
							self.board, reasoning=self.reasoning, reasoning_callback=publish_reasoning,
						)
					self._resolved_premove = None
					self.move_history.append(self.board.san(engine_move))
					self.board.push(engine_move)
					plan_next_turn = True
				except Exception as error:
					self._cancel_conditional_premove()
					print(f"Engine encountered an error: {error}")
					game_over = True
					break
		self._cancel_conditional_premove()
		if not game_over or self.board.is_game_over():
			self._display_game_state(self.board.peek() if self.board.move_stack else None, flipped=flipped)
			result = self.board.result()
			print(f"\nGame over! Result: {result}")
			if self.board.is_checkmate():
				print("Checkmate!")
			elif self.board.is_stalemate():
				print("Stalemate!")
			elif self.board.is_insufficient_material():
				print("Draw by insufficient material.")
			elif self.board.is_fifty_moves():
				print("Draw by fifty-move rule.")
			elif self.board.is_repetition():
				print("Draw by threefold repetition.")
			self._post_game(self._build_pgn(white_name, black_name, result))

	def _start_conditional_premove(self) -> None:
		"""Start speculative work only after Aurora's move is on the board."""
		self._cancel_conditional_premove()
		if self.board.is_game_over():
			return
		start = getattr(self.engine, "start_conditional_premove_planning", None)
		if not callable(start):
			return
		if not self.show_pondering:
			self._premove_session = start(self.board)
			return
		position = self.board.copy(stack=False)
		displayed: dict[chess.Move, chess.Move] = {}
		def report(reply: chess.Move, response: chess.Move, refined: bool) -> None:
			previous = displayed.get(reply)
			if previous == response or (previous is None and (refined or len(displayed) >= 3)):
				return
			displayed[reply] = response
			reply_san = position.san(reply)
			after_reply = position.copy(stack=False)
			after_reply.push(reply)
			response_san = after_reply.san(response)
			plan = "I'd now play" if refined else "I'd initially play"
			print(f"\nPondering. If you play {reply_san}, {plan} {response_san}.", flush=True)
		self._premove_session = start(self.board, on_response=report)
		if self._premove_session is not None:
			print("AuroraChess is planning replies during your turn.", flush=True)

	def _resolve_conditional_premove(self, opponent_move: chess.Move) -> Optional[chess.Move]:
		"""Stop opponent-time work and resolve its exact completed response."""
		session = self._premove_session
		if session is not None:
			cancel = getattr(self.engine, "cancel_conditional_premove_planning", None)
			if callable(cancel):
				cancel(wait=True)
			else:
				session.cancel(wait=True)
			response = session.resolve(self.board, opponent_move)
			self.conditional_premove = session.snapshot()
			self._premove_session = None
			return response
		premove = self.conditional_premove
		self.conditional_premove = None
		return premove.resolve(self.board, opponent_move) if premove is not None else None

	def _cancel_conditional_premove(self) -> Optional[ConditionalPremove]:
		"""Cancel and clear all speculative state owned by terminal play."""
		session = self._premove_session
		self._premove_session = None
		if session is not None:
			cancel = getattr(self.engine, "cancel_conditional_premove_planning", None)
			self.conditional_premove = cancel(wait=True) if callable(cancel) else session.cancel(wait=True)
		snapshot = self.conditional_premove
		self.conditional_premove = None
		return snapshot

	def get_player_move(self) -> Any:
		"""Get a move from the player."""
		while True:
			try:
				user_input = input("\nEnter move (or 'help'): ").strip()
				if not user_input:
					continue
				lower_input = user_input.lower()
				if lower_input in ('quit', 'resign'):
					return None
				if lower_input == 'undo':
					return 'undo'
				if lower_input == 'reasoning' and self.reasoning != ReasoningMode.OFF:
					if self.reasoning_history:
						print("\n".join(self.reasoning_history))
					else:
						print("AuroraChess has no reasoning to show yet.")
					continue
				if lower_input == 'help':
					print("Available commands:")
					print("- Enter moves in standard algebraic notation (e.g., e4, Nf3, O-O)")
					print("- Or in co-ordinate notation (e.g., e2e4, e7e8q)")
					print("- 'undo' to take back the last move pair")
					if self.reasoning != ReasoningMode.OFF:
						print("- 'reasoning' to review AuroraChess's reasoning from this game")
					print("- 'resign' or 'quit' to end the game")
					continue
				move = self._parse_move(user_input)
				if move and move in self.board.legal_moves:
					return move
				else:
					print("Invalid or illegal move. Try again.")
			except KeyboardInterrupt:
				return None

	def _display_game_state(self, last_move: Optional[chess.Move] = None,
						flipped: bool = False) -> None:
		"""Clear screen and display current game state."""
		board_text = self.display.render_board(self.board, flipped=flipped, last_move=last_move)
		if sys.stdout.isatty():
			if os.name == 'nt':
				os.system('cls')
			else:
				print("\033[H\033[2J", end="")
			board_text = self.display.render_reasoning(board_text, self.reasoning_history, shutil.get_terminal_size().columns)
		print("\n" + board_text + "\n")
		if self.move_history:
			print("History: " + self.display.render_move_history(self.move_history, len(self.move_history)))

	def _build_pgn(self, white_name: str, black_name: str, result: str) -> str:
		"""Build a PGN whose setup is the exact board used to start this game."""
		pgn_game = chess.pgn.Game()
		pgn_game.headers["White"] = white_name
		pgn_game.headers["Black"] = black_name
		pgn_game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
		pgn_game.headers["Result"] = result
		pgn_game.headers["Variant"] = self.variant.display_name
		pgn_game.setup(self.initial_board.copy(stack=False))
		node: chess.pgn.GameNode = pgn_game
		for move in self.board.move_stack:
			node = node.add_variation(move)
		return str(pgn_game)

	def _post_game(self, pgn: str) -> None:
		"""Handle post-game actions."""
		save_choice = input("\nWould you like to save this game? [Y/n] ").strip().lower()
		if save_choice != 'n':
			timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
			filename = self.human_games_dir / f"game_{timestamp}.pgn"
			with open(filename, 'w') as f:
				f.write(pgn)
			print(f"Game saved to {filename}")
			self._offer_training_update(pgn)

	def _offer_training_update(self, pgn: str) -> None:
		"""Ask user if they want to update the neural network immediately."""
		train_choice = input("Would you like to update the neural network using this game? [y/N] ").strip().lower()
		if train_choice == 'y':
			try:
				from aurorachess.training.human_games import HumanGameProcessor
				from aurorachess.training.trainer import Trainer
				from aurorachess.config import TrainingConfig
				print("Processing game and training neural network...")
				processor = HumanGameProcessor(self.engine.board_enc, self.engine.move_enc)
				samples = processor.pgn_string_to_training_data(pgn)
				if samples:
					device_mgr = self.engine.device_manager
					trainer = Trainer(self.engine.network, TrainingConfig(learning_rate=1e-4), device_mgr)
					metrics = trainer.train_on_human_game(samples)
					print(f"Training complete! Total Loss: {metrics.get('total_loss', 0.0):.4f}")
				else:
					print("No valid training samples extracted from game.")
			except Exception as e:
				print(f"Failed to update network: {e}")

	def _parse_move(self, input_str: str) -> Optional[chess.Move]:
		"""Parse a move from various notation formats."""
		try:
			return self.board.parse_san(input_str)
		except ValueError:
			pass
		try:
			move = chess.Move.from_uci(input_str)
			if move in self.board.legal_moves:
				return move
		except ValueError:
			pass
		return None
