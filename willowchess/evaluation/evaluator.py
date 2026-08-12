"""
Model evaluation module for comparing networks.

Plays matches between neural networks using MCTS to determine if a
new model should be promoted to champion status.
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from typing import Any, Optional

import chess
import torch

from willowchess.config import EvaluationConfig, MCTSConfig
from willowchess.environment.board import BoardEncoder, MoveEncoder
from willowchess.environment.positions import RandomPositionGenerator
from willowchess.mcts.search import MCTS
from willowchess.model.network import ChessNetwork

logger = logging.getLogger(__name__)


@dataclass
class MatchResult:
    """Results from a match between two models."""

    wins: int
    draws: int
    losses: int
    total_games: int
    avg_game_length: float

    @property
    def win_rate(self) -> float:
        """Calculate the win rate (draws count as 0.5)."""
        return (self.wins + 0.5 * self.draws) / max(1, self.total_games)

    def __repr__(self) -> str:
        return (
            f"MatchResult(W={self.wins} D={self.draws} L={self.losses}, "
            f"win_rate={self.win_rate * 100:.1f}%, avg_len={self.avg_game_length:.1f})"
        )


class ModelEvaluator:
    """Evaluates neural networks against each other in head-to-head matches."""

    def __init__(
        self,
        config: EvaluationConfig,
        board_encoder: BoardEncoder,
        move_encoder: MoveEncoder,
        device: torch.device,
    ):
        """Initialise the evaluator.

        Args:
            config: Evaluation configuration.
            board_encoder: Board encoder instance.
            move_encoder: Move encoder instance.
            device: Compute device.
        """
        self.config = config
        self.board_encoder = board_encoder
        self.move_encoder = move_encoder
        self.device = device
        self.random_pos_gen = RandomPositionGenerator()

        # Custom MCTS config for evaluation (more deterministic search)
        self._eval_mcts_config = MCTSConfig(
            depth=getattr(config, "depth_per_move", getattr(config, "depth", 64)),
            num_simulations=getattr(config, "simulations_per_move", getattr(config, "simulations", 400)),
            c_puct=2.5,
            dirichlet_alpha=0.3,
            dirichlet_epsilon=0.0,  # No noise during evaluation
            temperature=0.05,  # Near-greedy
            temperature_threshold=0,  # Always near-greedy
            temperature_final=0.05,
            add_noise=False,
        )

    def evaluate_against_champion(
        self,
        challenger: ChessNetwork,
        champion: ChessNetwork,
        num_games: Optional[int] = None,
    ) -> MatchResult:
        """Play challenger vs champion, alternating colours.

        Args:
            challenger: The new network to evaluate.
            champion: The current best network.
            num_games: Optional override for the number of games to play.

        Returns:
            The match result from the challenger's perspective.
        """
        games_to_play = num_games if num_games is not None else self.config.num_games

        wins = 0
        draws = 0
        losses = 0
        total_moves = 0

        challenger.eval()
        champion.eval()

        challenger_mcts = MCTS(
            challenger,
            self._eval_mcts_config,
            self.board_encoder,
            self.move_encoder,
            self.device,
        )
        champion_mcts = MCTS(
            champion,
            self._eval_mcts_config,
            self.board_encoder,
            self.move_encoder,
            self.device,
        )

        for game_idx in range(games_to_play):
            # Alternate colours
            challenger_is_white = game_idx % 2 == 0

            if challenger_is_white:
                white_mcts = challenger_mcts
                black_mcts = champion_mcts
            else:
                white_mcts = champion_mcts
                black_mcts = challenger_mcts

            # Introduce opening variations for games after initial baseline match
            opening_rand_moves = (game_idx // 2) % 5 * 2

            result_for_white, num_moves = self.play_single_game(
                white_mcts, black_mcts, opening_random_moves=opening_rand_moves
            )

            total_moves += num_moves

            if result_for_white == 0.5:
                draws += 1
            elif (result_for_white == 1.0) == challenger_is_white:
                wins += 1
            else:
                losses += 1

            logger.info(
                "Evaluation game %d/%d: %s (%d moves)",
                game_idx + 1,
                games_to_play,
                "challenger win"
                if (result_for_white == 1.0) == challenger_is_white
                else ("champion win" if (result_for_white == 0.0) == challenger_is_white else "draw"),
                num_moves,
            )

        return MatchResult(
            wins=wins,
            draws=draws,
            losses=losses,
            total_games=games_to_play,
            avg_game_length=total_moves / max(1, games_to_play),
        )

    def should_promote(self, result: MatchResult) -> bool:
        """Whether the challenger should become the new best model.

        Args:
            result: The match result.

        Returns:
            True if the challenger's win rate meets the promotion threshold.
        """
        return result.win_rate >= self.config.promotion_threshold

    def play_single_game(
        self,
        white_mcts: MCTS,
        black_mcts: MCTS,
        starting_board: Optional[chess.Board] = None,
        opening_random_moves: int = 0,
    ) -> tuple[float, int]:
        """Play one game using MCTS for both sides.

        Args:
            white_mcts: MCTS instance for White.
            black_mcts: MCTS instance for Black.
            starting_board: Optional starting board position.
            opening_random_moves: Optional random opening moves for game diversity.

        Returns:
            A tuple of (result_for_white, num_moves).
            result_for_white is 1.0 for White win, 0.0 for Black win, 0.5 for draw.
        """
        board = starting_board.copy() if starting_board is not None else chess.Board()
        num_moves = 0
        max_moves = 512

        # Play random opening moves for diversity if requested
        for _ in range(opening_random_moves):
            if board.is_game_over(claim_draw=True) or num_moves >= max_moves:
                break
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                break
            move = random.choice(legal_moves)
            board.push(move)
            num_moves += 1

        while not board.is_game_over(claim_draw=True) and num_moves < max_moves:
            # Select the appropriate MCTS engine
            mcts = white_mcts if board.turn == chess.WHITE else black_mcts

            # Run MCTS search and select greedily
            visit_dist = mcts.search(board, add_noise=False)
            if visit_dist:
                best_move = max(visit_dist, key=visit_dist.get)
            else:
                legal_moves = list(board.legal_moves)
                if not legal_moves:
                    break
                best_move = legal_moves[0]

            board.push(best_move)
            num_moves += 1

        # Determine result
        if board.is_checkmate():
            # The side to move is checkmated, so the other side won
            result = 1.0 if board.turn == chess.BLACK else 0.0
        else:
            # Draw by any means
            result = 0.5

        return result, num_moves
