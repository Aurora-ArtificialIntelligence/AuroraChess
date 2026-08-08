"""Unit tests for real-time TrainingMonitor and GpM performance calculations."""

import time
import unittest
from willowchess.training.monitor import TrainingMonitor, TrainingStats


class TestTrainingMonitor(unittest.TestCase):
    """Test suite for TrainingMonitor rolling window calculations and dashboard state."""

    def test_gpm_rolling_windows(self):
        """Test calculation of Games per Minute (GpM) over 1m, 5m, and 10m windows."""
        monitor = TrainingMonitor(verbose=False)
        monitor.stats.start_time = time.time() - 700.0  # Run for 700s (> 10m)

        now = time.time()
        
        # Add 10 games finished right now
        for _ in range(10):
            monitor.record_game_completed(num_moves=40)

        gpm_1 = monitor.calculate_gpm(1.0)
        gpm_2_5 = monitor.calculate_gpm(2.5)
        gpm_5 = monitor.calculate_gpm(5.0)
        gpm_10 = monitor.calculate_gpm(10.0)
        gpm_all_time = monitor.calculate_gpm(1440.0)

        # 10 games in last 1m (60s) = 10 / 1.0 = 10.0 GpM
        self.assertAlmostEqual(gpm_1, 10.0, delta=0.2)
        # 10 games in last 2.5m (150s) = 10 / 2.5 = 4.0 GpM
        self.assertAlmostEqual(gpm_2_5, 4.0, delta=0.1)
        # 10 games in last 5m (300s) = 10 / 5.0 = 2.0 GpM
        self.assertAlmostEqual(gpm_5, 2.0, delta=0.1)
        # 10 games in last 10m (600s) = 10 / 10.0 = 1.0 GpM
        self.assertAlmostEqual(gpm_10, 1.0, delta=0.1)
        # 10 games elapsed over 700s (11.666m) = 10 / 11.666 = ~0.857 GpM
        self.assertAlmostEqual(gpm_all_time, 10.0 / (700.0 / 60.0), delta=0.1)

    def test_stats_update(self):
        """Test updating training stats and loss metrics."""
        monitor = TrainingMonitor(verbose=False)
        monitor.update_generation(gen=5, total_gen=100, target_games=50)
        monitor.update_train_metrics({"total_loss": 1.5, "policy_loss": 1.2, "value_loss": 0.3, "lr": 1e-3})
        monitor.update_eval_result(win_rate=0.6, wins=24, draws=8, losses=8, promoted=True)

        s = monitor.stats
        self.assertEqual(s.generation, 5)
        self.assertEqual(s.total_generations, 100)
        self.assertEqual(s.target_games_gen, 50)
        self.assertEqual(s.total_loss, 1.5)
        self.assertEqual(s.policy_loss, 1.2)
        self.assertEqual(s.value_loss, 0.3)
        self.assertEqual(s.learning_rate, 1e-3)
        self.assertEqual(s.last_eval_win_rate, 0.6)
        self.assertTrue(s.last_promoted)


if __name__ == "__main__":
    unittest.main()
