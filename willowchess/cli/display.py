"""Board display utilities for the WillowChess terminal CLI."""

from typing import Optional
import chess


class BoardDisplay:
    """Renders chess boards and game information in the terminal."""
    
    # Unicode piece symbols
    PIECES = {
        'P': '♙', 'N': '♘', 'B': '♗', 'R': '♖', 'Q': '♕', 'K': '♔',
        'p': '♟', 'n': '♞', 'b': '♝', 'r': '♜', 'q': '♛', 'k': '♚',
    }
    
    # ANSI colour codes
    LIGHT_SQUARE = '\033[48;5;180m'  # Light tan/cream
    DARK_SQUARE = '\033[48;5;95m'    # Dark brown
    WHITE_PIECE = '\033[97m'          # Bright white
    BLACK_PIECE = '\033[30m'          # Black
    RESET = '\033[0m'
    HIGHLIGHT = '\033[48;5;220m'      # Yellow highlight for last move
    
    @staticmethod
    def render_board(board: chess.Board, flipped: bool = False,
                     last_move: Optional[chess.Move] = None) -> str:
        """Render the board as a coloured Unicode string.
        
        Shows rank/file coordinates, piece symbols with square colours,
        and highlights the last move.
        
        Args:
            board: The chess board to render.
            flipped: If True, renders from Black's perspective.
            last_move: The last move made, to highlight its squares.
            
        Returns:
            The rendered board string.
        """
        ranks = range(8) if flipped else range(7, -1, -1)
        files = range(7, -1, -1) if flipped else range(8)
        
        output = []
        
        # Highlight squares
        highlight_squares = set()
        if last_move:
            highlight_squares.add(last_move.from_square)
            highlight_squares.add(last_move.to_square)
        
        for rank in ranks:
            row_str = f" {rank + 1} "
            for file in files:
                square = chess.square(file, rank)
                piece = board.piece_at(square)
                
                # Determine square colour
                is_light_square = (rank + file) % 2 != 0
                if square in highlight_squares:
                    bg_col = BoardDisplay.HIGHLIGHT
                elif is_light_square:
                    bg_col = BoardDisplay.LIGHT_SQUARE
                else:
                    bg_col = BoardDisplay.DARK_SQUARE
                
                # Determine piece string
                if piece:
                    piece_char = BoardDisplay.PIECES[piece.symbol()]
                    fg_col = BoardDisplay.WHITE_PIECE if piece.color == chess.WHITE else BoardDisplay.BLACK_PIECE
                    square_str = f"{bg_col}{fg_col} {piece_char} {BoardDisplay.RESET}"
                else:
                    square_str = f"{bg_col}   {BoardDisplay.RESET}"
                    
                row_str += square_str
                
            output.append(row_str)
            
        # File labels
        file_labels = "   "
        for file in files:
            file_labels += f" {chr(ord('a') + file)} "
        output.append(file_labels)
        
        return "\n".join(output)
    
    @staticmethod
    def render_evaluation_bar(value: float, width: int = 30) -> str:
        """Render a simple evaluation bar.
        
        Shows a horizontal bar from White's perspective:
        [################              ] +0.45
        Full left = Black winning, full right = White winning.
        
        Args:
            value: Evaluation value in pawns (positive is good for White).
            width: Total width of the bar in characters.
            
        Returns:
            The rendered evaluation bar string.
        """
        # Clamp evaluation between -10 and +10 for display purposes
        clamped_val = max(min(value, 10.0), -10.0)
        
        # Map -10 -> 0, +10 -> width
        fill_proportion = (clamped_val + 10.0) / 20.0
        fill_chars = int(round(fill_proportion * width))
        
        bar = f"[{'#' * fill_chars}{' ' * (width - fill_chars)}] {value:+.2f}"
        return bar
    
    @staticmethod
    def render_move_history(moves: list[str], current_move: int) -> str:
        """Render move history in standard notation.
        
        Args:
            moves: List of move SAN strings.
            current_move: Current half-move number.
            
        Returns:
            A formatted string of move history.
        """
        output = []
        for i in range(0, len(moves), 2):
            move_num = (i // 2) + 1
            w_move = moves[i]
            b_move = moves[i+1] if i + 1 < len(moves) else ""
            output.append(f"{move_num}. {w_move} {b_move}".strip())
            
        return " ".join(output)
    
    @staticmethod
    def render_search_info(evaluation: 'PositionEvaluation') -> str:
        """Render search information (eval, depth, nodes, time, PV).
        
        Args:
            evaluation: The evaluation result containing PV, value, etc.
            
        Returns:
            A formatted string with search info.
        """
        info = f"Eval: {evaluation.value:+.2f} | "
        if hasattr(evaluation, 'depth'):
            info += f"Depth: {evaluation.depth} | "
        if hasattr(evaluation, 'nodes_searched'):
            info += f"Nodes: {evaluation.nodes_searched} | "
        elif hasattr(evaluation, 'nodes'):
            info += f"Nodes: {evaluation.nodes} | "
        if hasattr(evaluation, 'evaluation_time'):
            info += f"Time: {evaluation.evaluation_time:.2f}s | "
        elif hasattr(evaluation, 'time'):
            info += f"Time: {evaluation.time:.2f}s | "
            
        if hasattr(evaluation, 'principal_variation') and evaluation.principal_variation:
            pv_str = " ".join(m.uci() if hasattr(m, 'uci') else str(m) for m in evaluation.principal_variation[:5])
            info += f"PV: {pv_str}"
            
        return info
    
    @staticmethod
    def get_principal_variation(root_node: Any, board: chess.Board, max_depth: int = 5) -> list[str]:
        """Extract the principal variation move sequence from an MCTS root node."""
        pv = []
        curr = root_node
        temp_board = board.copy()
        for _ in range(max_depth):
            if not hasattr(curr, 'children') or not curr.children:
                break
            best_move, best_child = max(curr.children.items(), key=lambda item: (item[1].visit_count, item[1].prior))
            if best_child.visit_count == 0:
                break
            try:
                move_san = temp_board.san(best_move)
            except Exception:
                move_san = best_move.uci()
            pv.append(move_san)
            temp_board.push(best_move)
            curr = best_child
        return pv

    @staticmethod
    def render_thoughts(board: chess.Board, root_node: Any,
                        current_depth: int, target_depth: int,
                        eval_value: float, top_n: int = 5,
                        current_sims: Optional[int] = None) -> str:
        """Render the model's thoughts and search statistics.
        
        Args:
            board: The current chess board.
            root_node: The root MCTS node.
            current_depth: Current search depth achieved (or step count).
            target_depth: Target search depth (or total steps).
            eval_value: Root node evaluation value (-1 to 1).
            top_n: Number of candidate moves to display.
            current_sims: Optional total node visit count.
            
        Returns:
            A formatted multi-line string representing the model's thoughts.
        """
        win_prob = (eval_value + 1) / 2.0 * 100
        sim_str = f" ({current_sims} nodes)" if current_sims else ""
        output = [
            f"[Thought] Depth {current_depth}/{target_depth}{sim_str} | Eval: {eval_value:+.2f} (Win: {win_prob:.1f}%)"
        ]
        
        pv_moves = BoardDisplay.get_principal_variation(root_node, board, max_depth=5)
        if pv_moves:
            output.append(f"  PV: {' '.join(pv_moves)}")
            
        if hasattr(root_node, 'children') and root_node.children:
            total_visits = sum(child.visit_count for child in root_node.children.values())
            sorted_children = sorted(
                root_node.children.items(),
                key=lambda item: (item[1].visit_count, item[1].prior),
                reverse=True
            )[:top_n]
            
            output.append("  Candidate moves:")
            for i, (move, child) in enumerate(sorted_children, 1):
                try:
                    move_str = board.san(move)
                except Exception:
                    move_str = move.uci()
                pct = (child.visit_count / max(1, total_visits)) * 100
                output.append(
                    f"    {i}. {move_str:<6} visits: {child.visit_count:<4} ({pct:5.1f}%) | Q: {child.q_value:+.2f} | P: {child.prior*100:5.1f}%"
                )
                
        return "\n".join(output)

    @staticmethod
    def render_game_header(white_name: str, black_name: str,
                           time_control: str = 'Unlimited') -> str:
        """Render the game header with player names.
        
        Args:
            white_name: Name of the player playing White.
            black_name: Name of the player playing Black.
            time_control: The time control description.
            
        Returns:
            A formatted game header string.
        """
        header = f"{white_name} (White) vs {black_name} (Black)\n"
        header += f"Time Control: {time_control}\n"
        header += "-" * 40
        return header

