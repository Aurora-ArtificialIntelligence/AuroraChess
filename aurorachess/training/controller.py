from __future__ import annotations
"""Controller-only teacher labelling and supervised optimisation."""

from dataclasses import dataclass
from contextlib import contextmanager
from typing import Iterator
from typing import Callable, Sequence

import torch
import torch.nn.functional as F

from aurorachess.environment.encoding import EncodedPosition, EncodedPositionBatch
from aurorachess.inference.controller import (
	ControllerTarget,
	ControllerTrace,
	EXPLORATION_BUCKETS,
	LEAF_BATCH_BUCKETS,
	SearchAction,
	SearchControlContext,
)
from aurorachess.model.network import ChessNetwork

@dataclass(frozen=True)
class TeacherBudgetResult:
	"""Move and value quality observed at one search budget."""

	budget: int
	move_uci: str
	value: float
	clock_safe: bool = True

def smallest_safe_teacher_budget(
	results: Sequence[TeacherBudgetResult],
	*,
	value_tolerance: float = 0.08,
) -> TeacherBudgetResult:
	"""Choose the least compute preserving high-budget move and value quality."""
	if not results:
		raise ValueError("Teacher labelling requires at least one budget result.")
	ordered = sorted(results, key=lambda result: result.budget)
	high = ordered[-1]
	for result in ordered:
		if result.clock_safe and result.move_uci == high.move_uci and abs(result.value - high.value) <= value_tolerance:
			return result
	return high

TeacherEvaluator = Callable[[str, str, SearchControlContext, int], TeacherBudgetResult]

def generate_teacher_traces(
	position_fen: str,
	variant: str,
	contexts: Sequence[SearchControlContext],
	budgets: Sequence[int],
	evaluator: TeacherEvaluator,
	*,
	value_tolerance: float = 0.08,
) -> list[ControllerTrace]:
	"""Evaluate simulated clock contexts and label their smallest safe compute choice."""
	ordered_budgets = sorted(set(int(budget) for budget in budgets))
	if not contexts or not ordered_budgets or ordered_budgets[0] <= 0:
		raise ValueError("Teacher trace generation requires contexts and positive search budgets.")
	traces = []
	for context in contexts:
		results = [evaluator(position_fen, variant, context, budget) for budget in ordered_budgets]
		if [result.budget for result in results] != ordered_budgets:
			raise ValueError("Teacher evaluator results must preserve the requested budget identity.")
		selected = smallest_safe_teacher_budget(results, value_tolerance=value_tolerance)
		high = results[-1]
		remaining_compute = max(1, selected.budget - max(0, context.root_visits))
		batch_size = min(max(1, context.accelerator_batch_capacity), remaining_compute)
		batch_index = min(range(len(LEAF_BATCH_BUCKETS)), key=lambda index: abs(LEAF_BATCH_BUCKETS[index] - batch_size))
		action = SearchAction.CONTINUE if context.root_visits < selected.budget else SearchAction.STOP
		traces.append(ControllerTrace(
			position_fen=position_fen,
			variant=variant,
			context=context,
			target=ControllerTarget(
				action=int(action),
				leaf_batch_bucket=batch_index,
				exploration_bucket=EXPLORATION_BUCKETS.index(1.0),
				remaining_clock_fraction=min(1.0, selected.budget / high.budget),
				clock_confidence=1.0 if context.clock_reliable and selected.clock_safe else 0.0,
				premove_confidence=0.0,
			),
			teacher_budget=selected.budget,
			high_budget_move=high.move_uci,
			selected_move=selected.move_uci,
			high_budget_value=high.value,
			selected_value=selected.value,
		))
	return traces

class ControllerTrainer:
	"""Optimise only integrated control components from separate trace batches."""

	def __init__(self, model: ChessNetwork, learning_rate: float = 1e-4) -> None:
		"""Freeze policy/value/trunk parameters and initialise a controller optimiser."""
		self.model = model
		controller_parameters = [parameter for name, parameter in model.named_parameters() if name.startswith("control_head.")]
		if not controller_parameters:
			raise ValueError("Model exposes no trainable controller parameters.")
		self.optimiser = torch.optim.AdamW(controller_parameters, lr=learning_rate)

	@contextmanager
	def _isolated_update(self) -> Iterator[None]:
		"""Restore every gradient flag and module mode after a control-head update."""
		flags = [(parameter, parameter.requires_grad) for parameter in self.model.parameters()]
		modes = [(module, module.training) for module in self.model.modules()]
		try:
			for name, parameter in self.model.named_parameters():
				parameter.requires_grad_(name.startswith("control_head."))
			self.model.eval()
			yield
		finally:
			for parameter, flag in flags:
				parameter.requires_grad_(flag)
			for module, mode in modes:
				module.training = mode

	def train_step(
		self,
		positions: Sequence[EncodedPosition],
		traces: Sequence[ControllerTrace],
	) -> dict[str, float]:
		"""Apply one controller-only update without policy/value targets."""
		if len(positions) != len(traces) or not positions:
			raise ValueError("Controller positions and traces must have equal non-zero lengths.")
		with self._isolated_update():
			device = next(self.model.parameters()).device
			batch = EncodedPositionBatch.from_positions(positions).to(device)
			contexts = [trace.context for trace in traces]
			targets = [trace.target for trace in traces]
			self.optimiser.zero_grad(set_to_none=True)
			_, _, output = self.model.forward_with_control(batch, contexts)
			action_targets = torch.tensor([target.action for target in targets], dtype=torch.long, device=device)
			batch_targets = torch.tensor([target.leaf_batch_bucket for target in targets], dtype=torch.long, device=device)
			exploration_targets = torch.tensor([target.exploration_bucket for target in targets], dtype=torch.long, device=device)
			clock_fraction_targets = torch.tensor([target.remaining_clock_fraction for target in targets], dtype=torch.float32, device=device)
			clock_confidence_targets = torch.tensor([target.clock_confidence for target in targets], dtype=torch.float32, device=device)
			premove_targets = torch.tensor([target.premove_confidence for target in targets], dtype=torch.float32, device=device)
			action_loss = F.cross_entropy(output.action_logits, action_targets)
			batch_loss = F.cross_entropy(output.leaf_batch_logits, batch_targets)
			exploration_loss = F.cross_entropy(output.exploration_logits, exploration_targets)
			clock_fraction_loss = F.mse_loss(output.clock_fraction, clock_fraction_targets.clamp(0.0, 1.0))
			clock_confidence_loss = F.binary_cross_entropy(output.clock_confidence, clock_confidence_targets.clamp(0.0, 1.0))
			premove_loss = F.binary_cross_entropy(output.premove_confidence, premove_targets.clamp(0.0, 1.0))
			total_loss = action_loss + batch_loss + exploration_loss + clock_fraction_loss + clock_confidence_loss + premove_loss
			total_loss.backward()
			torch.nn.utils.clip_grad_norm_([parameter for group in self.optimiser.param_groups for parameter in group["params"]], 1.0)
			self.optimiser.step()
			return {
				"controller_loss": float(total_loss.detach().item()),
				"action_loss": float(action_loss.detach().item()),
				"batch_loss": float(batch_loss.detach().item()),
				"exploration_loss": float(exploration_loss.detach().item()),
				"clock_fraction_loss": float(clock_fraction_loss.detach().item()),
				"clock_confidence_loss": float(clock_confidence_loss.detach().item()),
				"premove_loss": float(premove_loss.detach().item()),
			}

	def reinforcement_step(
		self,
		positions: Sequence[EncodedPosition],
		traces: Sequence[ControllerTrace],
		rewards: Sequence[float],
		*,
		entropy_weight: float = 0.01,
	) -> dict[str, float]:
		"""Refine only controller choices from clocked self-play rewards."""
		if len(positions) != len(traces) or len(traces) != len(rewards) or not positions:
			raise ValueError("Controller positions, traces and rewards must have equal non-zero lengths.")
		with self._isolated_update():
			device = next(self.model.parameters()).device
			batch = EncodedPositionBatch.from_positions(positions).to(device)
			reward_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
			advantages = reward_tensor - (reward_tensor.mean() if len(rewards) > 1 else 0.0)
			self.optimiser.zero_grad(set_to_none=True)
			_, _, output = self.model.forward_with_control(batch, [trace.context for trace in traces])
			action_targets = torch.tensor([trace.target.action for trace in traces], dtype=torch.long, device=device)
			batch_targets = torch.tensor([trace.target.leaf_batch_bucket for trace in traces], dtype=torch.long, device=device)
			exploration_targets = torch.tensor([trace.target.exploration_bucket for trace in traces], dtype=torch.long, device=device)
			action_log_probs = F.log_softmax(output.action_logits, dim=1)
			batch_log_probs = F.log_softmax(output.leaf_batch_logits, dim=1)
			exploration_log_probs = F.log_softmax(output.exploration_logits, dim=1)
			indices = torch.arange(len(traces), device=device)
			chosen_log_probs = (
				action_log_probs[indices, action_targets]
				+ batch_log_probs[indices, batch_targets]
				+ exploration_log_probs[indices, exploration_targets]
			)
			entropy = -(
				action_log_probs.exp() * action_log_probs
			).sum(dim=1).mean()
			loss = -(advantages.detach() * chosen_log_probs).mean() - entropy_weight * entropy
			loss.backward()
			torch.nn.utils.clip_grad_norm_([parameter for group in self.optimiser.param_groups for parameter in group["params"]], 1.0)
			self.optimiser.step()
			return {
				"controller_reinforcement_loss": float(loss.detach().item()),
				"mean_reward": float(reward_tensor.mean().item()),
				"action_entropy": float(entropy.detach().item()),
			}

def controller_reinforcement_reward(
	*,
	game_result: float,
	teacher_agreement: bool,
	time_forfeit: bool,
	compute_fraction: float,
) -> float:
	"""Return the controller-only clocked self-play reward."""
	return (
		float(max(-1.0, min(1.0, game_result)))
		+ (0.25 if teacher_agreement else -0.10)
		- (2.0 if time_forfeit else 0.0)
		- 0.15 * max(0.0, min(1.0, compute_fraction))
	)

__all__ = [
	"ControllerTrainer", "TeacherBudgetResult", "TeacherEvaluator",
	"controller_reinforcement_reward", "generate_teacher_traces",
	"smallest_safe_teacher_budget",
]
