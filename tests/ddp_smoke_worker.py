from __future__ import annotations
"""Two-process Gloo worker used by the distributed training smoke test."""

import os
from pathlib import Path

import torch

from aurorachess import rules as chess
from aurorachess.config import DistributedConfig, ModelConfig, TrainingConfig
from aurorachess.config.device import DeviceManager
from aurorachess.distributed.runtime import DistributedRuntime
from aurorachess.environment import MoveEncoder, PositionEncoder
from aurorachess.model import ChessNetwork
from aurorachess.training import Trainer

def main() -> None:
	"""Run one Aurora training update and verify equal rank model checksums."""
	device_manager = DeviceManager(device_override="cpu")
	runtime = DistributedRuntime(DistributedConfig(enabled=True, backend="gloo"), device_manager)
	runtime.initialise()
	torch.manual_seed(17)
	model = ChessNetwork(ModelConfig(num_blocks=1, num_channels=8, ffn_hidden=16))
	wrapped = runtime.wrap_model(model)
	trainer = Trainer(
		wrapped,
		TrainingConfig(batch_size=1, learning_rate=1e-3, lr_schedule="constant", use_amp=False),
		device_manager,
	)
	board = chess.Board()
	move = chess.Move.from_uci("e2e4" if runtime.state.rank == 0 else "d2d4")
	position = PositionEncoder().encode(board)
	policy_target = torch.zeros((1, 4672), dtype=torch.float32)
	policy_target[0, MoveEncoder().encode(move, board)] = 1.0
	value_target = torch.tensor((1.0 if runtime.state.rank == 0 else -1.0,), dtype=torch.float32)
	trainer.train_step((position.as_batch(), policy_target, value_target))
	parameter_checksums = {
		name: float(parameter.detach().double().sum().item())
		for name, parameter in model.named_parameters()
	}
	checksum = sum(parameter_checksums.values())
	checksums = runtime.gather_objects(checksum)
	if max(checksums) - min(checksums) > 1e-10:
		states = runtime.gather_objects(parameter_checksums)
		gradient_checksums = {
			name: None if parameter.grad is None else float(parameter.grad.detach().double().sum().item())
			for name, parameter in model.named_parameters()
		}
		gradients = runtime.gather_objects(gradient_checksums)
		ddp_data = runtime.gather_objects(wrapped._get_ddp_logging_data())
		differences = {
			name: max(state[name] for state in states) - min(state[name] for state in states)
			for name in parameter_checksums
		}
		largest = sorted(differences.items(), key=lambda item: item[1], reverse=True)[:10]
		raise RuntimeError(f"DDP model checksums diverged: {checksums}; largest parameter differences: {largest}; value gradients: {[state['value_head.hidden.bias'] for state in gradients]}; DDP data: {ddp_data}")
	if runtime.is_primary:
		Path(os.environ["AURORA_DDP_SMOKE_OUTPUT"]).write_text("ok\n", encoding="utf-8")
	runtime.close()

if __name__ == "__main__":
	main()
