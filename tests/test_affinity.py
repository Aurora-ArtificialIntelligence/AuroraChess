"""Unit tests for CPU core pinning and affinity utilities."""

from __future__ import annotations
import os
import unittest
from unittest.mock import patch, MagicMock
from willowchess.utils.affinity import parse_core_spec, set_cpu_affinity

# -------------------------------------------------------------------------
# CPU Affinity Test Suite
# -------------------------------------------------------------------------

class TestCpuAffinity(unittest.TestCase):
	"""Test suite for core specification parsing and affinity setting."""

	def test_parse_core_spec_ranges_and_lists(self):
		"""Test parsing various string formats into core sets."""
		self.assertEqual(parse_core_spec("0-3"), {0, 1, 2, 3})
		self.assertEqual(parse_core_spec("0,1,4,5"), {0, 1, 4, 5})
		self.assertEqual(parse_core_spec("0-2,5,7-8"), {0, 1, 2, 5, 7, 8})
		self.assertEqual(parse_core_spec(3), {3})
		self.assertEqual(parse_core_spec([0, 2]), {0, 2})
		self.assertEqual(parse_core_spec(None), set())
		self.assertEqual(parse_core_spec("none"), set())

	def test_parse_core_spec_auto(self):
		"""Test 'auto' core spec returns all available CPUs."""
		cpus = parse_core_spec("auto")
		self.assertTrue(len(cpus) > 0)
		system_cpus = set(range(os.cpu_count() or 1))
		self.assertTrue(cpus.issubset(system_cpus))

	@patch("os.sched_setaffinity")
	@patch("torch.set_num_threads")
	def test_set_cpu_affinity(self, mock_set_threads, mock_sched_set):
		"""Test applying CPU affinity and setting PyTorch thread count."""
		pinned = set_cpu_affinity("0-1", set_torch_threads=True)
		if hasattr(os, "sched_setaffinity"):
			self.assertEqual(pinned, [0, 1])
			mock_sched_set.assert_called_once_with(0, {0, 1})
			mock_set_threads.assert_called_with(2)
		else:
			self.assertEqual(pinned, [])

if __name__ == "__main__":
	unittest.main()
