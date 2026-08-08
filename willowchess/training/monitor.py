"""
Real-time training monitor and live terminal dashboard for WillowChess.

Provides 1-second periodic updates of training metrics, including rolling
Games per Minute (GpM) averages over 2.5m, 5m, and 10m (1m) windows, hardware stats,
and self-play / evaluation progress while clearing the terminal to prevent clutter.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import bisect
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List

import torch

logger = logging.getLogger(__name__)


@dataclass
class TrainingStats:
    """Snapshot of current training statistics."""

    generation: int = 1
    total_generations: Optional[int] = None
    phase: str = "Initialising"
    
    # Self-play metrics
    games_completed_gen: int = 0
    target_games_gen: int = 0
    total_games_all_time: int = 0
    total_moves_gen: int = 0
    replay_buffer_size: int = 0
    replay_buffer_capacity: int = 500_000
    
    # Loss & Training metrics
    policy_loss: Optional[float] = None
    value_loss: Optional[float] = None
    total_loss: Optional[float] = None
    learning_rate: Optional[float] = None
    
    # Evaluation metrics
    last_eval_win_rate: Optional[float] = None
    last_eval_wins: int = 0
    last_eval_draws: int = 0
    last_eval_losses: int = 0
    last_promoted: Optional[bool] = None

    # Hardware & runtime details
    device_name: str = "CPU"
    device_type: str = "cpu"
    pinned_cores: List[int] = field(default_factory=list)
    start_time: float = field(default_factory=time.time)


class TrainingMonitor:
    """Monitors training progress and renders a live, updating terminal dashboard.

    Calculates rolling Games-per-Minute (GpM) averages over 2.5, 5, and 10 minute
    windows (with 1m average) and refreshes the terminal display every second.
    """

    def __init__(self, verbose: bool = True, update_interval: float = 1.0) -> None:
        """Initialise the training monitor.

        Args:
            verbose: Whether to render the live terminal dashboard.
            update_interval: Dashboard refresh frequency in seconds (default: 1.0s).
        """
        self.verbose = verbose
        self.update_interval = update_interval
        
        self.stats = TrainingStats()
        self._game_timestamps: List[float] = []
        self._lock = threading.Lock()
        
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start the background dashboard display thread."""
        if self._running or not self.verbose:
            return
        self._running = True
        self.stats.start_time = time.time()
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the background dashboard thread and render final summary."""
        if not self._running:
            return
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        # Final refresh
        if self.verbose and sys.stdout.isatty():
            self.render()

    def record_game_completed(self, num_moves: int = 0) -> None:
        """Record a completed self-play game for GpM calculation."""
        now = time.time()
        with self._lock:
            self._game_timestamps.append(now)
            self.stats.games_completed_gen += 1
            self.stats.total_games_all_time += 1
            self.stats.total_moves_gen += num_moves

            # Prune timestamps older than 24 hours (1440 mins + buffer) to bound memory while storing long window
            cutoff = now - (1440.0 * 60.0 + 5.0)
            while self._game_timestamps and self._game_timestamps[0] < cutoff:
                self._game_timestamps.pop(0)

    def update_phase(self, phase: str) -> None:
        """Update current training phase (e.g. 'Self-Play', 'Training', 'Evaluating')."""
        with self._lock:
            self.stats.phase = phase

    def update_generation(self, gen: int, total_gen: Optional[int] = None, target_games: int = 50) -> None:
        """Update generation counter and reset per-generation counters."""
        with self._lock:
            self.stats.generation = gen
            self.stats.total_generations = total_gen
            self.stats.target_games_gen = target_games
            self.stats.games_completed_gen = 0
            self.stats.total_moves_gen = 0

    def update_train_metrics(self, metrics: Dict[str, Any]) -> None:
        """Update neural network training loss metrics."""
        with self._lock:
            if "total_loss" in metrics:
                self.stats.total_loss = metrics["total_loss"]
            if "policy_loss" in metrics:
                self.stats.policy_loss = metrics["policy_loss"]
            if "value_loss" in metrics:
                self.stats.value_loss = metrics["value_loss"]
            if "lr" in metrics:
                self.stats.learning_rate = metrics["lr"]

    def update_eval_result(self, win_rate: float, wins: int, draws: int, losses: int, promoted: bool) -> None:
        """Update evaluation match results."""
        with self._lock:
            self.stats.last_eval_win_rate = win_rate
            self.stats.last_eval_wins = wins
            self.stats.last_eval_draws = draws
            self.stats.last_eval_losses = losses
            self.stats.last_promoted = promoted

    def set_hardware_info(self, device_name: str, device_type: str, pinned_cores: List[int]) -> None:
        """Set hardware hardware and CPU core pinning details."""
        with self._lock:
            self.stats.device_name = device_name
            self.stats.device_type = device_type
            self.stats.pinned_cores = pinned_cores

    def calculate_gpm(self, window_minutes: float) -> float:
        """Calculate average games per minute (GpM) over a given time window (in minutes)."""
        now = time.time()
        window_seconds = window_minutes * 60.0
        cutoff = now - window_seconds
        with self._lock:
            if not self._game_timestamps:
                return 0.0
            games_in_window = len(self._game_timestamps) - bisect.bisect_left(self._game_timestamps, cutoff)
            elapsed_seconds = max(0.1, now - self.stats.start_time)
            effective_window_seconds = min(window_seconds, elapsed_seconds)
            effective_window_minutes = effective_window_seconds / 60.0
            return games_in_window / effective_window_minutes

    def _monitor_loop(self) -> None:
        """Background thread loop that ticks every update_interval seconds."""
        while self._running:
            time.sleep(self.update_interval)
            if self._running and self.verbose:
                self.render()

    def render(self) -> None:
        """Render the dashboard UI to stdout, clearing terminal screen."""
        if not sys.stdout.isatty():
            # If output is redirected to a log file, avoid ANSI escape sequences
            return

        gpm_all_time = self.calculate_gpm(1440.0)
        gpm_2_5 = self.calculate_gpm(2.5)
        gpm_5 = self.calculate_gpm(5.0)
        gpm_10 = self.calculate_gpm(10.0)

        with self._lock:
            s = self.stats
            now = time.time()
            elapsed_sec = int(now - s.start_time)
            hrs, remainder = divmod(elapsed_sec, 3600)
            mins, secs = divmod(remainder, 60)
            elapsed_str = f"{hrs:02d}:{mins:02d}:{secs:02d}"

            gen_str = f"{s.generation}"
            if s.total_generations:
                gen_str += f" / {s.total_generations}"
            else:
                gen_str += " / \u221e"  # infinity symbol

            pin_str = f"Cores {sorted(s.pinned_cores)}" if s.pinned_cores else "Disabled"
            avg_moves = (s.total_moves_gen / s.games_completed_gen) if s.games_completed_gen > 0 else 0.0

            pct = (s.games_completed_gen / s.target_games_gen * 100) if s.target_games_gen > 0 else 0.0

            loss_str = "N/A"
            if s.total_loss is not None:
                p_loss = f"{s.policy_loss:.4f}" if s.policy_loss is not None else "-"
                v_loss = f"{s.value_loss:.4f}" if s.value_loss is not None else "-"
                t_loss = f"{s.total_loss:.4f}"
                loss_str = f"Policy: {p_loss} | Value: {v_loss} | Total: {t_loss}"

            eval_str = "N/A"
            if s.last_eval_win_rate is not None:
                prom_str = "PROMOTED" if s.last_promoted else "RETAINED"
                eval_str = (
                    f"{s.last_eval_win_rate * 100:.1f}% "
                    f"(W:{s.last_eval_wins} D:{s.last_eval_draws} L:{s.last_eval_losses}) -> {prom_str}"
                )

            lr_str = f"{s.learning_rate:.2e}" if s.learning_rate is not None else "N/A"

        dashboard = (
            "\033[H\033[2J"  # ANSI Clear Screen and reset cursor position
            "========================================================================================\n"
            "                             WILLOWCHESS TRAINING DASHBOARD                             \n"
            "========================================================================================\n"
            f" Generation:   {gen_str:<22} Status:     [{s.phase}]\n"
            f" Elapsed Time: {elapsed_str:<22} Device:     {s.device_name} ({s.device_type})\n"
            f" CPU Pinning:  {pin_str:<22} PyTorch:    {torch.__version__}\n"
            "----------------------------------------------------------------------------------------\n"
            " PERFORMANCE (Games per Minute)\n"
            f"   Last 2.5m:  {gpm_2_5:.2f} GpM | Last 5m: {gpm_5:.2f} GpM | Last 10m: {gpm_10:.2f} GpM ({gpm_all_time:.2f} GpM All-time)\n"
            "----------------------------------------------------------------------------------------\n"
            " SELF-PLAY STATISTICS\n"
            f"   Progress:   {s.games_completed_gen} / {s.target_games_gen} games ({pct:.1f}%)\n"
            f"   Avg Moves:  {avg_moves:.1f} moves / game  (Total Gen Moves: {s.total_moves_gen})\n"
            f"   Replay Buf: {s.replay_buffer_size:,} / {s.replay_buffer_capacity:,} positions\n"
            "----------------------------------------------------------------------------------------\n"
            " TRAINING & EVALUATION METRICS\n"
            f"   Loss:       {loss_str}\n"
            f"   Eval Win:   {eval_str}\n"
            f"   Learn Rate: {lr_str}\n"
            "========================================================================================\n"
        )

        sys.stdout.write(dashboard)
        sys.stdout.flush()

