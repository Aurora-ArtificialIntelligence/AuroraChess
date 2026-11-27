from __future__ import annotations
"""Regression coverage for reliable rules, imports and training."""

import io
import pytest
from aurorachess import rules as chess
from aurorachess.rules import pgn, variants


def test_atomic_neighbour_capture_is_not_check() -> None:
	board = variants.AtomicBoard('rnbqkb1r/ppppp1pp/8/5p2/P2P1n2/NP6/2P1PPPP/R1BQKBNR w KQkq - 1 5')
	assert len(list(board.legal_moves)) == 26


@pytest.mark.parametrize('board', [
	variants.ThreeCheckBoard('4k3/8/8/8/8/8/8/4K3 b - - 0+3 0 1'),
	variants.KingOfTheHillBoard('4k3/8/8/8/4K3/8/8/8 b - - 0 1'),
])
def test_terminal_variant_has_no_moves(board) -> None:
	assert not list(board.legal_moves)


def test_illegal_en_passant_does_not_change_repetition() -> None:
	board = chess.Board('k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1')
	other = chess.Board('k3r3/8/8/3pP3/8/8/8/4K3 w - - 0 1')
	assert board._transposition_key() == other._transposition_key()


def test_pgn_preserves_unicode_and_comment_results() -> None:
	game = pgn.read_game(io.StringIO('[White "José"]\n\n1. e4 { 1-0\ncomment } e5 (1... c5 0-1) 2. Nf3 *\n'))
	assert game is not None
	assert game.headers['White'] == 'José'
	assert len(list(game.mainline_moves())) == 3


def test_pgn_rejects_unknown_variant() -> None:
	with pytest.raises(ValueError, match='Unsupported PGN variant'):
		pgn.read_game(io.StringIO('[Variant "Unknown"]\n\n*\n'))


def test_restart_advances_and_preserves_rng_and_optimiser(tmp_path) -> None:
	import random
	import torch
	from aurorachess.config import AuroraChessConfig, ModelConfig
	from aurorachess.training.pipeline import TrainingPipeline
	config = AuroraChessConfig()
	config.model = ModelConfig(num_blocks=1, num_channels=8, num_heads=2, ffn_hidden=16)
	config.mentor.enabled = False
	config.replay_buffer_dir = str(tmp_path / 'replay')
	pipeline = TrainingPipeline(config, checkpoint_dir=str(tmp_path / 'models'), device='cpu', verbose=False)
	pipeline.generation = 7
	pipeline.trainer.global_step = 17
	pipeline._save_checkpoint()
	expected = (random.random(), torch.rand(5))
	resumed = TrainingPipeline(config, checkpoint_dir=str(tmp_path / 'models'), device='cpu', verbose=False)
	assert resumed.generation == 8
	assert resumed.completed_generation == 7
	assert resumed.trainer.global_step == 17
	assert random.random() == expected[0]
	assert torch.equal(torch.rand(5), expected[1])
	pipeline.close()
	resumed.close()


def test_controller_preserves_outputs_modes_and_gradient_flags() -> None:
	import torch
	from aurorachess.config import ModelConfig
	from aurorachess.model.network import ChessNetwork
	from aurorachess.environment.encoding import PositionEncoder
	from aurorachess.inference.controller import ControllerTrace, ControllerTarget, SearchControlContext
	from aurorachess.training.controller import ControllerTrainer
	model = ChessNetwork(ModelConfig(num_blocks=1, num_channels=8, num_heads=2, ffn_hidden=16)).eval()
	position = PositionEncoder().encode(chess.Board())
	next(model.parameters()).requires_grad_(False)
	flags = [parameter.requires_grad for parameter in model.parameters()]
	before = model(position)
	trainer = ControllerTrainer(model)
	assert flags == [parameter.requires_grad for parameter in model.parameters()]
	trace = ControllerTrace(chess.Board().fen(), 'standard', SearchControlContext(), ControllerTarget(0, 1, 2, 0.1, 1.0, 0.0), 4, 'e2e4', 'e2e4', 0.0, 0.0)
	trainer.train_step([position], [trace])
	assert not model.training
	assert flags == [parameter.requires_grad for parameter in model.parameters()]
	after = model(position)
	assert all(torch.equal(left, right) for left, right in zip(before, after))


def test_disabled_distributed_keeps_all_slots(monkeypatch) -> None:
	from aurorachess.config import DistributedConfig
	from aurorachess.config.device import DeviceManager
	from aurorachess.distributed.runtime import DistributedRuntime
	monkeypatch.setenv('WORLD_SIZE', '8')
	monkeypatch.setenv('RANK', '3')
	runtime = DistributedRuntime(DistributedConfig(enabled=False), DeviceManager(device_override='cpu'))
	assert runtime.local_slots(10) == tuple(range(10))
	assert runtime.is_primary


def test_stalled_uci_startup_is_bounded_and_reaped(tmp_path, monkeypatch) -> None:
	import sys
	import time
	import subprocess
	from aurorachess.errors import InferenceError
	from aurorachess.rules.uci import UCIClient
	engine = tmp_path / 'stalled.py'
	engine.write_text(f'#!{sys.executable}\nimport time\ntime.sleep(60)\n')
	engine.chmod(0o700)
	processes = []
	original = subprocess.Popen
	def launch(*args, **kwargs):
		process = original(*args, **kwargs)
		processes.append(process)
		return process
	monkeypatch.setattr(subprocess, 'Popen', launch)
	start = time.monotonic()
	with pytest.raises(InferenceError, match='ERR-INF-008'):
		UCIClient(engine, timeout=0.1)
	assert time.monotonic() - start < 3
	assert processes[0].poll() is not None


def test_sparse_replay_densifies_only_selected_rows(tmp_path) -> None:
	import torch
	from aurorachess.self_play.worker import TrainingSample
	from aurorachess.self_play.replay_buffer import ReplayBuffer
	buffer = ReplayBuffer(100, min_buffer_size=1)
	policy = torch.zeros(4672)
	policy[42] = 1
	buffer.add_samples([TrainingSample(torch.zeros(19, 8, 8), policy, 0.5) for _ in range(100)])
	assert sum(item.probabilities.numel() + item.indices.numel() for item in buffer._buffer) == 200
	_, policies, values = buffer.sample(4)
	assert policies.shape == (4, 4672)
	assert torch.all(policies[:, 42] == 1)
	assert torch.all(values == 0.5)
	buffer.save(str(tmp_path / 'replay.pt'))
	loaded = ReplayBuffer(100)
	assert loaded.load(str(tmp_path / 'replay.pt'))
	assert loaded.rules_version == buffer.rules_version
	assert sum(item.probabilities.numel() for item in loaded._buffer) == 100


def test_uninterrupted_and_resumed_cpu_training_are_identical(tmp_path) -> None:
	import torch
	from aurorachess.config import AuroraChessConfig, ModelConfig
	from aurorachess.training.pipeline import TrainingPipeline
	from aurorachess.checkpoints.manager import CheckpointManager
	def configuration(root):
		config = AuroraChessConfig()
		config.model = ModelConfig(num_blocks=1, num_channels=8, num_heads=2, ffn_hidden=16)
		config.mentor.enabled = False
		config.replay_buffer_dir = str(root / 'replay')
		config.training.games_per_generation = 2
		config.training.batch_size = 2
		config.training.min_buffer_size = 1
		config.training.training_steps_per_generation = 1
		config.training.use_amp = False
		config.self_play.max_game_length = 2
		config.self_play.random_position_ratio = 0
		config.mcts.num_simulations = 1
		config.evaluation.interval_generations = 100
		return config
	full_root, split_root = tmp_path / 'full', tmp_path / 'split'
	full = TrainingPipeline(configuration(full_root), checkpoint_dir=str(full_root / 'models'), device='cpu', verbose=False)
	full.run(2)
	expected_rng = torch.get_rng_state()
	split_config = configuration(split_root)
	split = TrainingPipeline(split_config, checkpoint_dir=str(split_root / 'models'), device='cpu', verbose=False)
	split.run(1)
	resumed = TrainingPipeline(split_config, checkpoint_dir=str(split_root / 'models'), device='cpu', verbose=False)
	resumed.run(1)
	assert resumed.generation == full.generation == 3
	assert resumed.trainer.global_step == full.trainer.global_step == 2
	assert resumed.trainer.scheduler.state_dict() == full.trainer.scheduler.state_dict()
	assert torch.equal(torch.get_rng_state(), expected_rng)
	assert CheckpointManager.model_digest(full.challenger_model) == CheckpointManager.model_digest(resumed.challenger_model)
	assert all(torch.equal(left.policy_target, right.policy_target) for left, right in zip(full.replay_buffer.samples, resumed.replay_buffer.samples))


def test_teacher_phase_is_separate_and_bounded(tmp_path) -> None:
	import torch
	from aurorachess.config import AuroraChessConfig, ModelConfig
	from aurorachess.training.pipeline import TrainingPipeline
	from aurorachess.training.control_phase import train_controller_candidate
	config = AuroraChessConfig()
	config.model = ModelConfig(num_blocks=1, num_channels=8, num_heads=2, ffn_hidden=16)
	config.mentor.enabled = False
	config.replay_buffer_dir = str(tmp_path / 'replay')
	config.training.controller_training_mode = 'teacher'
	config.training.controller_teacher_budgets = [1, 2]
	config.training.controller_training_steps = 1
	config.training.controller_search_seconds = 2
	pipeline = TrainingPipeline(config, checkpoint_dir=str(tmp_path / 'models'), device='cpu', verbose=False)
	board = chess.Board()
	second = board.copy()
	second.push_uci('e2e4')
	state = torch.get_rng_state()
	metrics = train_controller_candidate(pipeline, [board, second])
	assert metrics['controller_traces'] == 3
	assert torch.equal(state, torch.get_rng_state())
	assert (tmp_path / 'models/controller/candidate-00000001.pt').exists()
	assert pipeline.replay_buffer.size == 0
	pipeline.close()


def test_pgn_same_line_games_remain_separate() -> None:
	stream = io.StringIO('1. e4 * 1. d4 *')
	first, second = pgn.read_game(stream), pgn.read_game(stream)
	assert first is not None and second is not None
	assert [move.uci() for move in first.mainline_moves()] == ['e2e4']
	assert [move.uci() for move in second.mainline_moves()] == ['d2d4']
	assert pgn.read_game(stream) is None


def test_pgn_header_shaped_comment_does_not_split_game() -> None:
	game = pgn.read_game(io.StringIO('1. e4 {\n[White "comment"]\n} e5 *'))
	assert game is not None
	assert len(list(game.mainline_moves())) == 2


def test_async_stalled_uci_is_reaped(tmp_path) -> None:
	import sys
	import asyncio
	from aurorachess.rules.uci import AsyncUCIClient
	from aurorachess.errors import InferenceError
	engine = tmp_path / 'stalled-async.py'
	engine.write_text(f'#!{sys.executable}\nimport time\ntime.sleep(60)\n')
	engine.chmod(0o700)
	async def exercise():
		client = AsyncUCIClient(engine, timeout=0.05)
		with pytest.raises(InferenceError, match='ERR-INF-008'):
			await client.start()
		assert client.process is None
	asyncio.run(exercise())


def test_progress_arrives_before_next_serial_game_and_preserves_callback_errors(monkeypatch) -> None:
	import torch
	from aurorachess.config import ModelConfig, MCTSConfig, SelfPlayConfig
	from aurorachess.model.network import ChessNetwork
	from aurorachess.environment import PositionEncoder, MoveEncoder
	from aurorachess.self_play.worker import SelfPlayWorker, GameRecord
	worker = SelfPlayWorker(ChessNetwork(ModelConfig(num_blocks=1, num_channels=8, num_heads=2, ffn_hidden=16)), MCTSConfig(num_simulations=1), SelfPlayConfig(inference_batch_size=1), PositionEncoder(), MoveEncoder(), torch.device('cpu'))
	events = []
	def play(position):
		events.append('play')
		return GameRecord([], 0.0, 0, '*', chess.Board().fen())
	monkeypatch.setattr(worker, 'play_game', play)
	worker.generate_games(2, random_position_ratio=0, progress_callback=lambda record: events.append('callback'))
	assert events == ['play', 'callback', 'play', 'callback']
	def failed_callback(record):
		raise TypeError('callback implementation failure')
	with pytest.raises(TypeError, match='callback implementation failure'):
		worker.generate_games(2, random_position_ratio=0, progress_callback=failed_callback)


def test_partial_history_copy_rebases_repetition_and_isolates_snapshots() -> None:
	from collections import Counter
	board = chess.Board()
	for move in ('g1f3', 'g8f6', 'f3g1', 'f6g8', 'g1f3', 'g8f6'):
		board.push_uci(move)
	clone = board.copy(stack=2)
	original = board.fen()
	clone.pop()
	assert clone._position_counts == Counter(clone._position_keys)
	assert len(clone._position_keys) == 2
	clone.pop()
	clone.push_uci('b1c3')
	assert board.fen() == original
	assert board._position_counts == Counter(board._position_keys)


def test_replay_manifest_rejects_corrupt_snapshot(tmp_path) -> None:
	import json
	from aurorachess.config import AuroraChessConfig, ModelConfig
	from aurorachess.training.pipeline import TrainingPipeline
	from aurorachess.errors import CheckpointError
	config = AuroraChessConfig()
	config.model = ModelConfig(num_blocks=1, num_channels=8, num_heads=2, ffn_hidden=16)
	config.mentor.enabled = False
	config.replay_buffer_dir = str(tmp_path / 'replay')
	pipeline = TrainingPipeline(config, checkpoint_dir=str(tmp_path / 'models'), device='cpu', verbose=False)
	pipeline._save_checkpoint()
	manifest = json.loads(pipeline._manifest_path.read_text())
	from pathlib import Path
	Path(manifest['replay'][0]['path']).write_bytes(b'corrupt')
	with pytest.raises(CheckpointError, match='ERR-CKP-007'):
		TrainingPipeline(config, checkpoint_dir=str(tmp_path / 'models'), device='cpu', verbose=False)
	pipeline.close()


@pytest.mark.parametrize('variant_name', ['standard', 'chess960', 'antichess', 'atomic', 'crazyhouse', 'three-check', 'king-of-the-hill', 'racing-kings'])
def test_generated_pgn_preserves_variant_identity(variant_name) -> None:
	from aurorachess.variants import get_variant
	board = get_variant(variant_name).create_board()
	board.push(next(iter(board.legal_moves)))
	game = pgn.read_game(io.StringIO(str(pgn.Game.from_board(board))))
	assert game is not None
	assert type(game.board()) is type(board)
	assert game.board().chess960 == board.chess960
	assert [move.uci() for move in game.mainline_moves()] == [move.uci() for move in board.move_stack]


def test_accelerator_staging_preserves_previous_batch_and_reuses_buffers() -> None:
	import torch
	if not torch.cuda.is_available():
		pytest.skip('An accelerator is required for pinned transfer verification')
	from aurorachess.config import ModelConfig, TrainingConfig
	from aurorachess.config.device import DeviceManager
	from aurorachess.model.network import ChessNetwork
	from aurorachess.training.trainer import Trainer
	model = ChessNetwork(ModelConfig(num_blocks=1, num_channels=8, num_heads=2, ffn_hidden=16))
	trainer = Trainer(model, TrainingConfig(batch_size=2), DeviceManager(device_override='cuda'))
	boards = torch.zeros(2, 20, 8, 8)
	policies = torch.zeros(2, 4672)
	values = torch.ones(2)
	first = trainer._transfer_batch(boards, policies, values)
	pointers = {key: tensor.data_ptr() for key, tensor in trainer._staging.items()}
	second = trainer._transfer_batch(boards + 1, policies + 1, values + 1)
	assert pointers == {key: tensor.data_ptr() for key, tensor in trainer._staging.items()}
	assert all(tensor.is_pinned() for tensor in trainer._staging.values())
	assert torch.equal(first[0].cpu(), boards)
	assert torch.equal(second[0].cpu(), boards + 1)
	assert torch.equal(first[2].cpu(), values)


@pytest.mark.parametrize('committed', [False, True])
def test_interrupted_publication_keeps_previous_committed_models(tmp_path, monkeypatch, committed) -> None:
	import torch
	from aurorachess.config import AuroraChessConfig, ModelConfig
	from aurorachess.training.pipeline import TrainingPipeline
	from aurorachess.checkpoints.manager import CheckpointManager
	config = AuroraChessConfig()
	config.model = ModelConfig(num_blocks=1, num_channels=8, num_heads=2, ffn_hidden=16)
	config.mentor.enabled = False
	config.replay_buffer_dir = str(tmp_path / 'replay')
	pipeline = TrainingPipeline(config, checkpoint_dir=str(tmp_path / 'models'), device='cpu', verbose=False)
	if committed:
		pipeline._save_checkpoint()
	expected = CheckpointManager.model_digest(pipeline.challenger_model)
	champion = CheckpointManager.model_digest(pipeline.champion_model)
	pipeline.generation = 2 if committed else 1
	with torch.no_grad():
		next(pipeline.challenger_model.parameters()).add_(0.5)
	def fail(*args):
		raise OSError('simulated manifest publication failure')
	monkeypatch.setattr('aurorachess.training.pipeline.write_manifest', fail)
	with pytest.raises(OSError, match='publication failure'):
		pipeline._save_checkpoint(promoted=True)
	resumed = TrainingPipeline(config, checkpoint_dir=str(tmp_path / 'models'), device='cpu', verbose=False)
	assert resumed.generation == (2 if committed else 1)
	assert CheckpointManager.model_digest(resumed.challenger_model) == expected
	assert CheckpointManager.model_digest(resumed.champion_model) == champion
	pipeline.close()
	resumed.close()


@pytest.mark.parametrize('variant_name', ['standard', 'chess960', 'antichess', 'atomic', 'crazyhouse', 'three-check', 'king-of-the-hill', 'racing-kings'])
def test_cached_history_matches_reconstructed_move_features(variant_name) -> None:
	from aurorachess.variants import get_variant
	board = get_variant(variant_name).create_board()
	for _ in range(10):
		moves = list(board.legal_moves)
		if not moves:
			break
		board.push(moves[-1])
	working = board.copy()
	for features in reversed(board._move_features):
		move = working.pop()
		piece, captured = working.piece_at(move.from_square), working.piece_at(move.to_square)
		expected = (move.drop or (piece.piece_type if piece else 0), chess.PAWN if working.is_en_passant(move) else (captured.piece_type if captured else 0), working.is_capture(move), working.is_en_passant(move), working.is_castling(move), working.gives_check(move))
		assert features == expected


def test_stalled_uci_search_is_bounded_after_successful_handshake(tmp_path) -> None:
	import sys
	import time
	from aurorachess.rules.uci import UCIClient
	from aurorachess.errors import InferenceError
	engine = tmp_path / 'stalled-search.py'
	engine.write_text(f'#!{sys.executable}\nimport sys, time\nfor line in sys.stdin:\n if line.strip() == "uci": print("uciok", flush=True)\n elif line.strip() == "isready": print("readyok", flush=True)\n elif line.startswith("go"):\n  while True: print("info depth 1", flush=True)\n')
	engine.chmod(0o700)
	client = UCIClient(engine, timeout=1, search_timeout=0.05)
	start = time.monotonic()
	with pytest.raises(InferenceError, match='ERR-INF-008'):
		client.analyse(chess.Board())
	assert time.monotonic() - start < 3
	assert client.process.poll() is not None


def test_reinforcement_requires_and_restores_validated_teacher_state(tmp_path) -> None:
	from aurorachess.config import AuroraChessConfig, ModelConfig
	from aurorachess.training.pipeline import TrainingPipeline
	from aurorachess.training.control_phase import train_controller_candidate
	from aurorachess.errors import TrainingError
	from aurorachess.checkpoints.manager import CheckpointManager
	config = AuroraChessConfig()
	config.model = ModelConfig(num_blocks=1, num_channels=8, num_heads=2, ffn_hidden=16)
	config.mentor.enabled = False
	config.replay_buffer_dir = str(tmp_path / 'replay')
	config.training.controller_training_mode = 'reinforcement'
	config.training.controller_teacher_budgets = [1, 2]
	config.training.controller_training_steps = 1
	config.training.controller_search_seconds = 2
	pipeline = TrainingPipeline(config, checkpoint_dir=str(tmp_path / 'models'), device='cpu', verbose=False)
	first, second = chess.Board(), chess.Board()
	second.push_uci('e2e4')
	with pytest.raises(TrainingError, match='ERR-TRN-005'):
		train_controller_candidate(pipeline, [first, second])
	config.training.controller_training_mode = 'teacher'
	assert train_controller_candidate(pipeline, [first, second])['controller_promoted']
	pipeline._save_checkpoint()
	pipeline.close()
	config.training.controller_training_mode = 'reinforcement'
	resumed = TrainingPipeline(config, checkpoint_dir=str(tmp_path / 'models'), device='cpu', verbose=False)
	metrics = train_controller_candidate(resumed, [first, second])
	assert metrics['controller_traces'] > 0
	state = CheckpointManager.load_weights_only(tmp_path / 'models/controller/candidate-00000002.pt')
	assert state['mode'] == 'reinforcement'
	assert len(state['reinforcement_rewards']) == metrics['controller_traces']
	assert resumed.replay_buffer.size == 0
	resumed.close()


def test_replay_persistence_never_densifies_internal_policies(tmp_path, monkeypatch) -> None:
	import torch
	from aurorachess.self_play.worker import TrainingSample
	from aurorachess.self_play.replay_buffer import ReplayBuffer, _SparseSample
	buffer = ReplayBuffer(10)
	policy = torch.zeros(4672)
	policy[5] = 1
	sample = TrainingSample(torch.zeros(20, 8, 8), policy, 0.0)
	buffer.add_samples([sample])
	def fail(sample):
		raise AssertionError('Persistence must keep policies sparse')
	monkeypatch.setattr(_SparseSample, 'policy_target', property(fail))
	buffer.add_samples([sample])
	buffer.save(str(tmp_path / 'sparse.pt'))
	loaded = ReplayBuffer(10)
	assert loaded.load(str(tmp_path / 'sparse.pt'))
	assert loaded.size == 2
