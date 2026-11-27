from __future__ import annotations
"""Development-only legal-move parity against the optional reference oracle."""

import random
import chess
import chess.variant
from aurorachess.variants import built_in_variants
print('====================================================================\nAuroraChess is an AlphaZero-style Chess Engine in PyTorch by Aurora AI\n====================================================================')
oracle = [chess.Board, chess.Board, chess.variant.AntichessBoard, chess.variant.AtomicBoard, chess.variant.CrazyhouseBoard, chess.variant.ThreeCheckBoard, chess.variant.KingOfTheHillBoard, chess.variant.RacingKingsBoard]
rng = random.Random(19)
for variant, reference in zip(built_in_variants(), oracle):
	count = 0
	for game in range(5):
		ref = reference(chess960=variant.name == 'chess960')
		if variant.name == 'chess960': ref.set_chess960_pos(rng.randrange(960))
		own = variant.create_board()
		own.set_fen(ref.fen(en_passant='fen'))
		for ply in range(100):
			a = {move.uci() for move in own.legal_moves}
			b = {move.uci() for move in ref.legal_moves}
			assert a == b, (variant.name, ref.fen(), a-b, b-a)
			count += 1
			if not b: break
			text = rng.choice(sorted(b))
			own.push_uci(text); ref.push_uci(text)
	print(variant.name, count, flush=True)
