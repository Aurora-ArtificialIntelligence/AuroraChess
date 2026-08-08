"""Interactive terminal chess GUI."""

import os
import time
from pathlib import Path
from typing import Optional, Any
import chess
import chess.pgn
from datetime import datetime

from willowchess.cli.display import BoardDisplay
from willowchess.config.config import get_data_dir


class TerminalChessGUI:
    """Interactive command-line interface for playing chess against WillowChess."""
    
    def __init__(self, engine: Any, display: BoardDisplay,
                 human_games_dir: Optional[str] = None,
                 verbose: bool = False):
        """Initialise the GUI.
        
        Args:
            engine: The chess engine (InferenceEngine instance).
            display: The board display utility.
            human_games_dir: Directory to save played games for training.
            verbose: Whether to display model thoughts during search.
        """
        self.engine = engine
        self.display = display
        self.board = chess.Board()
        self.move_history: list[str] = []
        if human_games_dir is None:
            human_games_dir = str(get_data_dir() / "human_games")
        self.human_games_dir = Path(human_games_dir)
        self.human_games_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
    
    def play(self, player_colour: chess.Color = chess.WHITE,
             difficulty: int = 20,
             verbose: Optional[bool] = None) -> None:
        """Main game loop.
        
        Args:
            player_colour: The colour the human player is playing.
            difficulty: The skill level of the engine (0-20).
            verbose: Override verbose mode if provided.
        """
        if verbose is not None:
            self.verbose = verbose
            
        self.engine.set_difficulty(difficulty)
        
        # Determine names
        human_name = "Human"
        engine_name = f"WillowChess (Level {difficulty})"
        white_name = human_name if player_colour == chess.WHITE else engine_name
        black_name = engine_name if player_colour == chess.WHITE else human_name
        
        print("Welcome to WillowChess!")
        print(self.display.render_game_header(white_name, black_name))
        time.sleep(1)
        
        game_over = False
        while not self.board.is_game_over() and not game_over:
            # Display board
            last_move = self.board.peek() if self.board.move_stack else None
            self._display_game_state(last_move, flipped=(player_colour == chess.BLACK))
            
            # Show evaluation if available
            try:
                eval_result = self.engine.evaluate_board(self.board)
                print(self.display.render_evaluation_bar(eval_result.value))
                print(self.display.render_search_info(eval_result))
            except Exception:
                # If evaluation isn't implemented or fails, skip gracefully
                pass
            
            # Determine whose turn it is
            if self.board.turn == player_colour:
                # Human's turn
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
                # Engine's turn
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
            
            # Determine result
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
                
            # Create PGN
            pgn_game = chess.pgn.Game()
            pgn_game.headers["White"] = white_name
            pgn_game.headers["Black"] = black_name
            pgn_game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
            pgn_game.headers["Result"] = result
            
            node = pgn_game
            for move in self.board.move_stack:
                node = node.add_variation(move)
                
            pgn_string = str(pgn_game)
            self._post_game(pgn_string)

    def get_player_move(self) -> Any:
        """Get a move from the player.
        
        Accepts:
        - Co-ordinate notation: e2e4, e7e8q
        - Standard algebraic notation: e4, Nf3, O-O, e8=Q
        - Special commands: 'undo', 'resign', 'draw', 'eval', 'help', 'quit'
        
        Returns None if the player wants to quit/resign.
        Returns "undo" if the player wants to undo.
        """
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
                    
                # Try to parse as a move
                move = self._parse_move(user_input)
                if move and move in self.board.legal_moves:
                    return move
                else:
                    print("Invalid or illegal move. Try again.")
                    
            except KeyboardInterrupt:
                return None

    def _display_game_state(self, last_move: Optional[chess.Move] = None,
                            flipped: bool = False) -> None:
        """Clear screen and display the current game state.
        
        Args:
            last_move: The last move made, for highlighting.
            flipped: Whether to render from Black's perspective.
        """
        # Clear screen (cross-platform)
        os.system('cls' if os.name == 'nt' else 'clear')
        
        print("\n" + self.display.render_board(self.board, flipped=flipped, last_move=last_move) + "\n")
        
        if self.move_history:
            print("History: " + self.display.render_move_history(self.move_history, len(self.move_history)))

    def _post_game(self, pgn: str) -> None:
        """Handle post-game actions.
        
        Args:
            pgn: The PGN string of the played game.
        """
        save_choice = input("\nWould you like to save this game? [Y/n] ").strip().lower()
        if save_choice != 'n':
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = self.human_games_dir / f"game_{timestamp}.pgn"
            with open(filename, 'w') as f:
                f.write(pgn)
            print(f"Game saved to {filename}")
            
            self._offer_training_update(pgn)

    def _offer_training_update(self, pgn: str) -> None:
        """Ask the user if they want to update the neural network immediately.
        
        Args:
            pgn: The PGN string of the played game.
        """
        train_choice = input("Would you like to update the neural network using this game? [y/N] ").strip().lower()
        if train_choice == 'y':
            try:
                from willowchess.training.human_games import HumanGameProcessor
                from willowchess.training.trainer import Trainer
                from willowchess.config.device import get_device_manager
                from willowchess.config.config import TrainingConfig
                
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
        """Parse a move from various notation formats.
        
        Args:
            input_str: The string input from the user.
            
        Returns:
            The parsed chess.Move, or None if invalid.
        """
        try:
            # Try parsing as SAN (e.g., e4, Nf3)
            return self.board.parse_san(input_str)
        except ValueError:
            pass
            
        try:
            # Try parsing as UCI/co-ordinate notation (e.g., e2e4)
            move = chess.Move.from_uci(input_str)
            if move in self.board.legal_moves:
                return move
        except ValueError:
            pass
            
        return None
