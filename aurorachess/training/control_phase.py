from __future__ import annotations
"""Bounded production controller training with separate traces and promotion checks."""

import os
import copy
import time
import logging
from pathlib import Path
from dataclasses import replace
from typing import Any
from aurorachess.training.state import capture_rng, restore_rng

logger = logging.getLogger(__name__)


def train_controller_candidate(pipeline: Any, boards: list[Any]) -> dict[str, Any]:
	"""Train an isolated control head and validate held-out search decisions."""
	import torch
	from aurorachess.mcts.search import MCTS
	from aurorachess.errors import TrainingError
	from aurorachess.training.controller import ControllerTrainer, TeacherBudgetResult, generate_teacher_traces, controller_reinforcement_reward
	from aurorachess.inference.controller import ControllerTraceStore, ControllerTrace, ControllerTarget, ControllerDecision, SearchAction, SearchControlContext, LEAF_BATCH_BUCKETS, EXPLORATION_BUCKETS
	from aurorachess.checkpoints.manager import CheckpointManager
	config = pipeline.config.training
	mode = config.controller_training_mode
	if mode == 'off':
		return {}
	root = pipeline.model_location.path / 'controller'
	root.mkdir(parents=True, exist_ok=True)
	latest = root / 'latest.pt'
	previous = pipeline._controller_state
	if mode == 'reinforcement' and (previous is None or not previous.get('teacher_validated')):
		raise TrainingError(message="Controller reinforcement requires a validated teacher checkpoint.", code="ERR-TRN-005", details="No teacher-validated controller checkpoint is available for this variant.", resolution="Run teacher mode and pass held-out controller promotion checks first.")
	boards = [board.copy() for board in boards if not board.is_game_over(claim_draw=True)][:config.controller_positions_per_generation]
	if len(boards) < 2:
		return {'controller_skipped': 'at least two non-terminal positions are required'}
	main_rng = capture_rng()
	try:
		if previous is not None and previous.get('rng'):
			restore_rng(previous['rng'])
		candidate = copy.deepcopy(pipeline.challenger_model).eval()
		if previous is not None:
			candidate.control_head.load_state_dict(previous['control_head'])
		trainer = ControllerTrainer(candidate)
		if previous is not None:
			trainer.optimiser.load_state_dict(previous['optimiser'])
		baseline = copy.deepcopy(candidate).eval()
		deadline = time.monotonic() + config.controller_phase_seconds
		budgets = sorted(set(config.controller_teacher_budgets))
		search_config = replace(pipeline.config.mcts, add_noise=False, deterministic=True, num_simulations=budgets[-1])
		teacher = MCTS(pipeline.challenger_model, search_config, pipeline.board_encoder, pipeline.move_encoder, pipeline.device_manager.device)
		def evaluate(board: Any, budget: int, model: Any = None, callback: Any = None) -> TeacherBudgetResult:
			remaining = min(config.controller_search_seconds, deadline - time.monotonic())
			if remaining <= 0:
				return TeacherBudgetResult(budget, '', 0.0, False)
			search = teacher if model is None else MCTS(model, search_config, pipeline.board_encoder, pipeline.move_encoder, pipeline.device_manager.device)
			start = time.monotonic()
			visits = search.search(board.copy(), num_simulations=budget, add_noise=False, time_limit=remaining, should_stop=lambda: time.monotonic() >= deadline, control_callback=callback)
			move = max(visits, key=lambda item: visits[item]) if visits else None
			safe = time.monotonic() - start <= remaining and move is not None and move in board.legal_moves
			return TeacherBudgetResult(budget, move.uci() if move is not None else '', float(search.last_root_node.q_value if search.last_root_node is not None else search.last_root_value), safe)
		training_boards, held_out = boards[:-1], boards[-1:]
		positions = []
		traces = []
		rewards = []
		for board in training_boards:
			if time.monotonic() >= deadline:
				break
			position = pipeline.board_encoder.encode(board)
			results = {budget: evaluate(board, budget) for budget in budgets}
			if not all(result.clock_safe for result in results.values()):
				continue
			contexts = [SearchControlContext(root_visits=visits, remaining_clock_ms=config.controller_search_seconds * 1000, deadline_remaining_ms=config.controller_search_seconds * 1000, clock_reliable=True, legal_move_count=len(board.legal_moves)) for visits in (0, budgets[0], budgets[-1])]
			if mode == 'teacher':
				labels = generate_teacher_traces(board.fen(en_passant='fen'), pipeline.runtime_variant.name, contexts, budgets, lambda fen, variant, context, budget: results[budget])
				traces.extend(labels)
				positions.extend([position] * len(labels))
			else:
				observations = []
				def sampled_control(node: Any, visits: int, elapsed: float) -> ControllerDecision:
					context = replace(contexts[0], root_visits=visits, elapsed_search_ms=elapsed * 1000, deadline_remaining_ms=max(0.0, (config.controller_search_seconds - elapsed) * 1000))
					with torch.no_grad():
						_, _, output = candidate.forward_with_control(position, [context])
						choices = [int(torch.distributions.Categorical(logits=logits[0]).sample().item()) for logits in (output.action_logits, output.leaf_batch_logits, output.exploration_logits)]
					decision = ControllerDecision(SearchAction(choices[0]), LEAF_BATCH_BUCKETS[choices[1]], EXPLORATION_BUCKETS[choices[2]], float(output.clock_fraction[0]), float(output.clock_confidence[0]), float(output.premove_confidence[0]))
					observations.append((context, ControllerTarget(choices[0], choices[1], choices[2], decision.remaining_clock_fraction, decision.clock_confidence, decision.premove_confidence)))
					return decision
				result = evaluate(board, budgets[-1], candidate, sampled_control)
				high = results[budgets[-1]]
				for context, target in observations:
					traces.append(ControllerTrace(board.fen(en_passant='fen'), pipeline.runtime_variant.name, context, target, budgets[-1], high.move_uci, result.move_uci, high.value, result.value))
					positions.append(position)
					rewards.append(controller_reinforcement_reward(game_result=0.0, teacher_agreement=result.move_uci == high.move_uci, time_forfeit=not result.clock_safe, compute_fraction=context.root_visits / budgets[-1]))
		if not traces:
			return {'controller_skipped': 'no complete teacher searches within the phase deadline'}
		ControllerTraceStore(root / f'{mode}-{pipeline.generation:08d}.jsonl').append(traces)
		metrics: dict[str, Any] = {}
		for _ in range(config.controller_training_steps if mode == 'teacher' else 1):
			if time.monotonic() >= deadline:
				break
			metrics = trainer.train_step(positions, traces) if mode == 'teacher' else trainer.reinforcement_step(positions, traces, rewards)
		unchanged = True
		with torch.no_grad():
			for position in positions[:2]:
				unchanged &= all(torch.equal(left, right) for left, right in zip(baseline(position), candidate(position)))
		accepted = bool(metrics) and unchanged
		validation = []
		for board in held_out:
			high = evaluate(board, budgets[-1])
			position = pipeline.board_encoder.encode(board)
			def controlled(node: Any, visits: int, elapsed: float) -> ControllerDecision:
				context = SearchControlContext(root_visits=visits, elapsed_search_ms=elapsed * 1000, remaining_clock_ms=config.controller_search_seconds * 1000, clock_reliable=True, deadline_remaining_ms=max(0.0, (config.controller_search_seconds - elapsed) * 1000), legal_move_count=len(board.legal_moves))
				with torch.no_grad():
					return ControllerDecision.from_output(candidate.forward_with_control(position, [context])[2])
			result = evaluate(board, budgets[-1], candidate, controlled)
			passed = high.clock_safe and result.clock_safe and high.move_uci == result.move_uci and abs(high.value - result.value) <= 0.08
			validation.append({'fen': board.fen(), 'passed': passed, 'teacher_move': high.move_uci, 'controller_move': result.move_uci})
			accepted &= passed
		payload = {'version': 1, 'mode': mode, 'generation': pipeline.generation, 'variant': pipeline.runtime_variant.name, 'base_model_digest': CheckpointManager.model_digest(pipeline.challenger_model), 'control_head': candidate.control_head.state_dict(), 'optimiser': trainer.optimiser.state_dict(), 'rng': capture_rng(), 'teacher_validated': accepted and (mode == 'teacher' or bool(previous and previous.get('teacher_validated'))), 'validation': validation, 'reinforcement_rewards': rewards, 'metrics': metrics}
		path = root / f'candidate-{pipeline.generation:08d}.pt'
		temporary = path.with_suffix('.tmp')
		torch.save(payload, temporary)
		os.replace(temporary, path)
		if accepted:
			pipeline.challenger_model.control_head.load_state_dict(candidate.control_head.state_dict())
			pipeline._controller_state = payload
			temporary = latest.with_suffix('.tmp')
			torch.save(payload, temporary)
			os.replace(temporary, latest)
		logger.info('Controller %s phase completed: %d traces, accepted=%s, checkpoint=%s', mode, len(traces), accepted, path)
		return {**metrics, 'controller_promoted': accepted, 'controller_traces': len(traces)}
	finally:
		restore_rng(main_rng)
