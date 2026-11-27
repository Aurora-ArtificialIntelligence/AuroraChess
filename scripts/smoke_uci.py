from __future__ import annotations
"""Run a native UCI subprocess against a fresh schema-compatible checkpoint."""

import sys
import tempfile
from pathlib import Path

BANNER = '====================================================================\nAuroraChess is an AlphaZero-style Chess Engine in PyTorch by Aurora AI\n===================================================================='


def main() -> None:
	"""Verify handshake, readiness, a legal search result and process cleanup.

	Examples:
		venv/bin/python scripts/smoke_uci.py
	"""
	import torch
	from aurorachess import rules as chess
	from aurorachess.config import ModelConfig
	from aurorachess.model.network import ChessNetwork
	from aurorachess.checkpoints.manager import CheckpointManager
	from aurorachess.rules.uci import UCIClient
	print(BANNER)
	with tempfile.TemporaryDirectory(prefix='aurora-uci-smoke-') as directory:
		root = Path(directory)
		config = ModelConfig(num_blocks=1, num_channels=8, num_heads=2, ffn_hidden=16)
		model = ChessNetwork(config)
		path = CheckpointManager(root).save(model, torch.optim.AdamW(model.parameters()), 1, {}, config, extra={'variant': 'standard'})
		executable = root / 'engine'
		executable.write_text(f'#!{sys.executable}\nimport sys\nfrom aurorachess.logging import configure_logging\nfrom aurorachess.inference.uci import UCIEngine\nprint({BANNER!r}, file=sys.stderr)\nconfigure_logging({str(root / "logs")!r}, console_enabled=False)\nUCIEngine().run()\n')
		executable.chmod(0o700)
		client = UCIClient(executable, timeout=15, search_timeout=15)
		try:
			client.configure({'ModelPath': str(path), 'Threads': 1, 'NumSimulations': 4})
			client._send('position startpos')
			client._send('go nodes 4')
			lines = client._read_until('bestmove', prefix=True, timeout=15)
			move = chess.Move.from_uci(lines[-1].split()[1])
			assert move in chess.Board().legal_moves
			print(f'UCI handshake, readiness and legal bestmove passed: {move.uci()}')
		finally:
			client.quit()
		assert client.process.poll() is not None


if __name__ == '__main__':
	main()
