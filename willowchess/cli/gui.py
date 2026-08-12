"""Interactive terminal chess GUI for WillowChess."""

from __future__ import annotations
import os
import time
import chess
import chess.pgn
from pathlib import Path
from datetime import datetime
from typing import Optional, Any
from willowchess.config import get_data_dir
from willowchess.cli.display import BoardDisplay
from willowchess.variants import VariantDefinition, get_variant

# -------------------------------------------------------------------------
# Terminal Chess GUI Subsystem
# -------------------------------------------------------------------------

class TerminalChessGUI:
	"""Interactive command-line interface for playing chess against WillowChess."""

	def __init__(self, engine: Any, display: BoardDisplay,
				 human_games_dir: Optional[str] = None,
				 verbose: bool = False,
				 variant: VariantDefinition | str | None = None):
		"""Initialise the GUI."""
		self.engine = engine
		self.display = display
		self.variant = get_variant(variant) if isinstance(variant, str) or variant is None else variant
		self.board = self.variant.create_board()
		self.move_history: list[str] = []
		if human_games_dir is None:
			human_games_dir = str(get_data_dir() / "human_games")
		self.human_games_dir = Path(human_games_dir)
		self.human_games_dir.mkdir(parents=True, exist_ok=True)
		self.verbose = verbose

	def play(self, player_colour: chess.Color = chess.WHITE,
			 difficulty: int = 20,
			 verbose: Optional[bool] = None) -> None:
		"""Main game loop."""
		if verbose is not None:
			self.verbose = verbose
		self.engine.set_difficulty(difficulty)
		human_name = "Human"
		engine_name = f"WillowChess (Level {difficulty})"
		white_name = human_name if player_colour == chess.WHITE else engine_name
		black_name = engine_name if player_colour == chess.WHITE else human_name
		print("====================================================================")
		print("WillowChess is an AlphaZero-style Chess Engine in PyTorch by Willow")
		print("====================================================================\n")
		print(self.display.render_game_header(white_name, black_name))
		time.sleep(1)
		game_over = False
		while not self.board.is_game_over() and not game_over:
			last_move = self.board.peek() if self.board.move_stack else None
			self._display_game_state(last_move, flipped=(player_colour == chess.BLACK))
			try:
				eval_result = self.engine.evaluate_board(self.board)
				print(self.display.render_evaluation_bar(eval_result.value))
				print(self.display.render_search_info(eval_result))
			except Exception:
				pass
			if self.board.turn == player_colour:
				move = self.get_player_move()
				if move is None:
					game_over = True
					break
				if isinstance(move, str):
					if move == "undo":
						if len(self.board.move_stack) >= 2:
							self.board.pop()
							self.board.pop()
							self.move_history.pop()
							self.move_history.pop()
						else:
							print("Cannot undo further.")
							time.sleep(1)
						continue
				else:
					self.move_history.append(self.board.san(move))
					self.board.push(move)
			else:
				print("\nWillowChess is thinking...")
				try:
					engine_move = self.engine.get_best_move(self.board, verbose=self.verbose)
					self.move_history.append(self.board.san(engine_move))
					self.board.push(engine_move)
				except Exception as e:
					print(f"Engine encountered an error: {e}")
					game_over = True
					break
		if not game_over or self.board.is_game_over():
			self._display_game_state(self.board.peek() if self.board.move_stack else None,
									 flipped=(player_colour == chess.BLACK))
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
			pgn_game = chess.pgn.Game()
			pgn_game.headers["White"] = white_name
			pgn_game.headers["Black"] = black_name
			pgn_game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
			pgn_game.headers["Result"] = result
			pgn_game.headers["Variant"] = self.variant.display_name
			pgn_game.setup(self.variant.create_board())
			node = pgn_game
			for move in self.board.move_stack:
				node = node.add_variation(move)
			pgn_string = str(pgn_game)
			self._post_game(pgn_string)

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
				if lower_input == 'help':
					print("Available commands:")
					print("- Enter moves in standard algebraic notation (e.g., e4, Nf3, O-O)")
					print("- Or in co-ordinate notation (e.g., e2e4, e7e8q)")
					print("- 'undo' to take back the last move pair")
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
		os.system('cls' if os.name == 'nt' else 'clear')
		print("\n" + self.display.render_board(self.board, flipped=flipped, last_move=last_move) + "\n")
		if self.move_history:
			print("History: " + self.display.render_move_history(self.move_history, len(self.move_history)))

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
				from willowchess.training.human_games import HumanGameProcessor
				from willowchess.training.trainer import Trainer
				from willowchess.config.device import get_device_manager
				from willowchess.config import TrainingConfig
				print("Processing game and training neural network...")
				processor = HumanGameProcessor(self.engine.board_enc, self.engine.move_enc)
				samples = processor.pgn_string_to_training_data(pgn)
				if samples:
					device_mgr = get_device_manager()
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
