import chess
import torch
from typing import Dict, List, Optional, Tuple

class BoardEncoder:
    """
    Encodes chess boards into neural network input tensors.
    """
    __slots__ = ('_buffer',)
    def __init__(self) -> None:
        self._buffer = torch.zeros((20, 8, 8), dtype=torch.float32)

    PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)

    @torch.no_grad()
    def encode(self, board: chess.Board, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Encodes a single chess board from the perspective of the current player.
        """
        planes = out if out is not None else self._buffer
        planes.zero_()
        turn = board.turn
        opp = not turn

        # Encode piece planes (0..5 for current player, 6..11 for opponent)
        for p_idx, p_type in enumerate(self.PIECE_TYPES):
            for sq in board.pieces(p_type, turn):
                rank = (sq >> 3) if turn == chess.WHITE else 7 - (sq >> 3)
                file = sq & 7
                planes[p_idx, rank, file] = 1.0

            for sq in board.pieces(p_type, opp):
                rank = (sq >> 3) if turn == chess.WHITE else 7 - (sq >> 3)
                file = sq & 7
                planes[p_idx + 6, rank, file] = 1.0
                
        # Castling rights: 12-15 (K, Q, k, q from current player's perspective)
        w_kingside = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
        w_queenside = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
        b_kingside = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
        b_queenside = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0

        if turn == chess.WHITE:
            planes[12].fill_(w_kingside)
            planes[13].fill_(w_queenside)
            planes[14].fill_(b_kingside)
            planes[15].fill_(b_queenside)
        else:
            planes[12].fill_(b_kingside)
            planes[13].fill_(b_queenside)
            planes[14].fill_(w_kingside)
            planes[15].fill_(w_queenside)
            
        # En passant: 16
        if board.ep_square is not None:
            ep_rank = board.ep_square >> 3
            ep_file = board.ep_square & 7
            if turn == chess.BLACK:
                ep_rank = 7 - ep_rank
            planes[16, ep_rank, ep_file] = 1.0
            
        # Colour to move: 17
        planes[17].fill_(1.0 if turn == chess.WHITE else 0.0)
        
        # Halfmove clock: 18
        planes[18].fill_(board.halfmove_clock / 100.0)
        
        # Fullmove number: 19
        planes[19].fill_(board.fullmove_number / 200.0)
        
        # Clone if using internal buffer to avoid shared mutable state
        return planes.clone() if out is None else planes

    @torch.no_grad()
    def encode_batch(self, boards: List[chess.Board]) -> torch.Tensor:
        """
        Encodes a list of chess boards.
        """
        if not boards:
            return torch.empty((0, 20, 8, 8), dtype=torch.float32)
        batch = torch.zeros((len(boards), 20, 8, 8), dtype=torch.float32)
        for i, b in enumerate(boards):
            self.encode(b, out=batch[i])
        return batch


class MoveEncoder:
    """Bidirectional mapping between chess.Move and policy indices (0-4671).

    Uses the standard AlphaZero encoding: 8×8×73 = 4672 possible actions.
    Each move is encoded as: from_square_index * 73 + move_type_index

    The from_square_index is computed in perspective coordinates
    (rank * 8 + file), where ranks are flipped for Black.

    The 73 move types per source square:
      - 0-55:  Queen-type sliding moves (8 directions × 7 distances)
      - 56-63: Knight moves (8 possible L-shaped jumps)
      - 64-72: Underpromotions (3 directions × 3 piece types)

    Queen promotions are encoded as regular 1-square forward/diagonal moves.
    The board is always viewed from the current player's perspective: when
    it is Black's turn, ranks are flipped so the current player's pieces
    sit on the lower ranks.
    """

    POLICY_SIZE: int = 4672  # 64 squares × 73 move types

    # Directions ordered: N, NE, E, SE, S, SW, W, NW
    _DIRECTIONS = [
        (0, 1), (1, 1), (1, 0), (1, -1),
        (0, -1), (-1, -1), (-1, 0), (-1, 1),
    ]

    # Knight jump offsets in (file_delta, rank_delta) order
    _KNIGHT_MOVES = [
        (2, 1), (2, -1), (-2, 1), (-2, -1),
        (1, 2), (1, -2), (-1, 2), (-1, -2),
    ]

    _UNDERPROMOTION_PIECES = [chess.KNIGHT, chess.BISHOP, chess.ROOK]

    __slots__ = (
        '_direction_to_idx', '_knight_to_idx', 
        '_idx_to_direction', '_idx_to_knight', '_mask_buffer'
    )

    def __init__(self) -> None:
        self._direction_to_idx: Dict[Tuple[int, int], int] = {
            d: i for i, d in enumerate(self._DIRECTIONS)
        }
        self._knight_to_idx: Dict[Tuple[int, int], int] = {
            m: i for i, m in enumerate(self._KNIGHT_MOVES)
        }
        # Reverse lookup for decode
        self._idx_to_direction = dict(enumerate(self._DIRECTIONS))
        self._idx_to_knight = dict(enumerate(self._KNIGHT_MOVES))
        self._mask_buffer = torch.zeros(self.POLICY_SIZE, dtype=torch.float32)

    # ------------------------------------------------------------------
    # Perspective helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _flip_rank(rank: int, turn: chess.Color) -> int:
        """Flip rank for Black's perspective."""
        return (7 - rank) if turn == chess.BLACK else rank

    def _to_perspective(
        self, move: chess.Move, turn: chess.Color
    ) -> Tuple[int, int, int, int]:
        """Convert a move's squares to the current player's perspective.

        Returns (from_file, from_rank, to_file, to_rank) in perspective
        coordinates where the current player's back rank is rank 0.
        """
        from_file = chess.square_file(move.from_square)
        from_rank = self._flip_rank(chess.square_rank(move.from_square), turn)
        to_file = chess.square_file(move.to_square)
        to_rank = self._flip_rank(chess.square_rank(move.to_square), turn)
        return from_file, from_rank, to_file, to_rank

    # ------------------------------------------------------------------
    # Encode
    # ------------------------------------------------------------------

    def encode(self, move: chess.Move, board: chess.Board) -> int:
        """Encode a chess move into a policy index (0-4671).

        The move is interpreted relative to the board's current player
        perspective. Ranks are flipped for Black so that the encoding
        is always from the current player's viewpoint.
        """
        turn = board.turn
        from_file = move.from_square & 7
        from_rank = move.from_square >> 3
        to_file = move.to_square & 7
        to_rank = move.to_square >> 3

        if turn == chess.BLACK:
            from_rank = 7 - from_rank
            to_rank = 7 - to_rank

        # Source square index in perspective coordinates
        from_sq_idx = from_rank * 8 + from_file

        # Deltas in perspective space
        dx = to_file - from_file
        dy = to_rank - from_rank

        # Determine move type
        if move.promotion is not None and move.promotion != chess.QUEEN:
            # Underpromotion: 3 directions × 3 piece types = 9
            dir_idx = dx + 1  # -1 -> 0 (left capture), 0 -> 1 (straight), +1 -> 2 (right capture)
            piece_idx = self._UNDERPROMOTION_PIECES.index(move.promotion)
            move_type = 64 + dir_idx * 3 + piece_idx
        else:
            knight_idx = self._knight_to_idx.get((dx, dy))
            if knight_idx is not None:
                # Knight move
                move_type = 56 + knight_idx
            else:
                # Queen-type sliding move (includes queen promotions as 1-step forward/diagonal)
                dist = max(abs(dx), abs(dy))
                if dist == 0:
                    from willowchess.errors import BoardEnvironmentError
                    raise BoardEnvironmentError(
                        message=f"Cannot encode null move {move}.",
                        code="ERR-ENV-001",
                        details=f"The move {move} has zero displacement (dx=0, dy=0).",
                        context={"move": str(move), "dx": dx, "dy": dy},
                        resolution="Provide a valid chess move with non-zero distance.",
                    )
                step_x = dx // dist
                step_y = dy // dist
                dir_idx = self._direction_to_idx.get((step_x, step_y))
                if dir_idx is None:
                    from willowchess.errors import BoardEnvironmentError
                    raise BoardEnvironmentError(
                        message=f"Cannot encode move {move} with invalid direction vector.",
                        code="ERR-ENV-001",
                        details=f"Direction vector ({step_x}, {step_y}) is not a recognized queen/sliding direction.",
                        context={"move": str(move), "step_x": step_x, "step_y": step_y},
                        resolution="Verify move geometry follows valid chess sliding or jump paths.",
                    )
                move_type = dir_idx * 7 + (dist - 1)

        index = from_sq_idx * 73 + move_type
        assert 0 <= index < self.POLICY_SIZE, (
            f"[ERR-ENV-001] Move {move} produced out-of-range policy index {index} "
            f"(from_sq_idx={from_sq_idx}, move_type={move_type})"
        )
        return index

    # ------------------------------------------------------------------
    # Decode
    # ------------------------------------------------------------------

    def decode(self, index: int, board: chess.Board) -> chess.Move:
        """Decode a policy index (0-4671) back into a chess.Move.

        The index is interpreted from the current player's perspective
        and converted back to absolute board coordinates.
        """
        if not 0 <= index < self.POLICY_SIZE:
            from willowchess.errors import BoardEnvironmentError
            raise BoardEnvironmentError(
                message=f"Policy index {index} is out of range.",
                code="ERR-ENV-002",
                details=f"Expected policy index in range [0, {self.POLICY_SIZE}), but received {index}.",
                context={"index": index, "max_size": self.POLICY_SIZE},
                resolution="Ensure index is produced by standard 4672-dimensional policy output tensor.",
            )

        turn = board.turn

        from_sq_idx = index // 73
        move_type = index % 73

        # Source square in perspective coordinates
        from_rank_p = from_sq_idx // 8
        from_file = from_sq_idx % 8

        promotion: Optional[int] = None

        if move_type >= 64:
            # Underpromotion
            sub_idx = move_type - 64
            dir_idx = sub_idx // 3
            piece_idx = sub_idx % 3
            dx = dir_idx - 1
            dy = 1  # Promotions always move forward one rank
            promotion = self._UNDERPROMOTION_PIECES[piece_idx]
        elif move_type >= 56:
            # Knight move
            dx, dy = self._idx_to_knight[move_type - 56]
        else:
            # Queen-type sliding move
            dir_idx = move_type // 7
            dist = (move_type % 7) + 1
            step_x, step_y = self._idx_to_direction[dir_idx]
            dx = step_x * dist
            dy = step_y * dist

        # Destination in perspective coordinates
        to_rank_p = from_rank_p + dy
        to_file = from_file + dx

        # Convert from perspective coordinates back to absolute coordinates
        from_rank = self._flip_rank(from_rank_p, turn)
        to_rank = self._flip_rank(to_rank_p, turn)

        from_square = chess.square(from_file, from_rank)
        to_square = chess.square(to_file, to_rank)

        # Auto-detect queen promotion for pawns reaching the last rank
        if promotion is None:
            piece = board.piece_at(from_square)
            if piece is not None and piece.piece_type == chess.PAWN:
                if (turn == chess.WHITE and to_rank == 7) or (
                    turn == chess.BLACK and to_rank == 0
                ):
                    promotion = chess.QUEEN

        return chess.Move(from_square, to_square, promotion)

    # ------------------------------------------------------------------
    # Masks and bulk operations
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_legal_move_mask(self, board: chess.Board, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return a float32 tensor of shape (4672,) marking legal moves with 1.0."""
        mask = out if out is not None else self._mask_buffer
        mask.zero_()
        indices = [self.encode(move, board) for move in board.legal_moves]
        if indices:
            mask[indices] = 1.0
        # Clone if using internal buffer to avoid shared mutable state
        return mask.clone() if out is None else mask

    def encode_legal_moves(self, board: chess.Board) -> Dict[chess.Move, int]:
        """Map all legal moves to their policy indices."""
        return {move: self.encode(move, board) for move in board.legal_moves}
