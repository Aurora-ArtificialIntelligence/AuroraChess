"""Chess-specialised spatial Transformer network for AuroraChess."""

from __future__ import annotations
import math
import torch
import torch.nn as nn
from typing import Optional, Sequence, Union, cast
from aurorachess.config import ModelConfig
from aurorachess.environment.encoding import (
	EncodedPosition,
	EncodedPositionBatch,
	HISTORY_LENGTH,
	POSITION_ENCODING_VERSION,
	SEQUENCE_LENGTH,
	SQUARE_COUNT,
)
from aurorachess.model.transformer import RMSNorm, ResidualBlock
from aurorachess.inference.controller import (
	CONTROL_FEATURE_COUNT,
	EXPLORATION_BUCKETS,
	LEAF_BATCH_BUCKETS,
	ControlHeadOutput,
	SearchControlContext,
)

# -------------------------------------------------------------------------
# Policy and Value Heads
# -------------------------------------------------------------------------

class PolicyHead(nn.Module):
	"""Square-structured policy head preserving AuroraChess action codec V1."""

	BASE_POLICY_SIZE = 4672
	ANTICHESS_POLICY_SIZE = 4864
	CRAZYHOUSE_POLICY_SIZE = 4992

	def __init__(self, config: ModelConfig) -> None:
		"""Initialise source-square and variant-extension projections."""
		super().__init__()
		width = int(config.num_channels or config.width)
		self.policy_output_size = config.policy_output_size
		self.normal_actions = nn.Linear(width, 73)
		self.king_promotions = nn.Linear(width, 3) if self.policy_output_size == self.ANTICHESS_POLICY_SIZE else None
		self.drop_actions = nn.Linear(width, 5) if self.policy_output_size == self.CRAZYHOUSE_POLICY_SIZE else None
		if self.policy_output_size not in {
			self.BASE_POLICY_SIZE, self.ANTICHESS_POLICY_SIZE, self.CRAZYHOUSE_POLICY_SIZE,
		}:
			raise ValueError(
				f"Unsupported AuroraChess policy size {self.policy_output_size}; expected 4672, 4864, or 4992."
			)

	def forward(self, square_states: torch.Tensor) -> torch.Tensor:
		"""Project square states in the exact source-major V1 action order."""
		base_logits = cast(torch.Tensor, self.normal_actions(square_states)).flatten(start_dim=1)
		if self.king_promotions is not None:
				promotions = cast(torch.Tensor, self.king_promotions(square_states)).flatten(start_dim=1)
				return torch.cat((base_logits, promotions), dim=1)
		if self.drop_actions is not None:
			drop_logits = cast(torch.Tensor, self.drop_actions(square_states)).transpose(1, 2).flatten(start_dim=1)
			return torch.cat((base_logits, drop_logits), dim=1)
		return base_logits

class ValueHead(nn.Module):
	"""Bounded game-outcome value head from the side-to-move perspective."""

	def __init__(self, config: ModelConfig) -> None:
		"""Initialise the state-token value projection."""
		super().__init__()
		width = int(config.num_channels or config.width)
		self.norm = RMSNorm(width)
		self.hidden = nn.Linear(width, config.value_head_hidden)
		self.output = nn.Linear(config.value_head_hidden, 1)

	def forward(self, state: torch.Tensor) -> torch.Tensor:
		"""Return a finite scalar constrained to the MCTS value domain."""
		value = self.output(torch.nn.functional.silu(self.hidden(self.norm(state))))
		return cast(torch.Tensor, torch.tanh(value).squeeze(-1))

class ControlHead(nn.Module):
	"""Integrated search action, batch, exploration, clock and premove heads."""

	def __init__(self, width: int) -> None:
		"""Initialise independent projections from the shared control token."""
		super().__init__()
		self.norm = RMSNorm(width)
		self.action = nn.Linear(width, 3)
		self.leaf_batch = nn.Linear(width, len(LEAF_BATCH_BUCKETS))
		self.exploration = nn.Linear(width, len(EXPLORATION_BUCKETS))
		self.clock_fraction = nn.Linear(width, 1)
		self.clock_confidence = nn.Linear(width, 1)
		self.premove_confidence = nn.Linear(width, 1)

	def forward(self, control: torch.Tensor) -> ControlHeadOutput:
		"""Return categorical logits and bounded scalar predictions."""
		control = self.norm(control)
		return ControlHeadOutput(
			action_logits=self.action(control),
			leaf_batch_logits=self.leaf_batch(control),
			exploration_logits=self.exploration(control),
			clock_fraction=torch.sigmoid(self.clock_fraction(control).squeeze(-1)),
			clock_confidence=torch.sigmoid(self.clock_confidence(control).squeeze(-1)),
			premove_confidence=torch.sigmoid(self.premove_confidence(control).squeeze(-1)),
		)

# -------------------------------------------------------------------------
# Main Chess Network
# -------------------------------------------------------------------------

NetworkInput = Union[torch.Tensor, EncodedPosition, EncodedPositionBatch]

class ChessNetwork(nn.Module):
	"""Aurora spatial Transformer with structured and legacy-plane inputs."""

	ARCHITECTURE = "aurora_spatial_transformer.v2.control"
	POSITION_ENCODING = POSITION_ENCODING_VERSION
	ACTION_ENCODING = "aurora.az73.v1"
	VALUE_SEMANTICS = "side_to_move_outcome.v1"

	def __init__(self, config: ModelConfig) -> None:
		"""Initialise chess embeddings, Transformer trunk and policy/value heads."""
		super().__init__()
		self.config = config
		self.width = int(config.num_channels or config.width)
		self.num_heads = config.resolved_num_heads()
		self.piece_embedding = nn.Embedding(13, self.width)
		self.promoted_embedding = nn.Embedding(3, self.width)
		self.castling_embedding = nn.Embedding(3, self.width)
		self.en_passant_embedding = nn.Embedding(2, self.width)
		self.rank_embedding = nn.Embedding(8, self.width)
		self.file_embedding = nn.Embedding(8, self.width)
		self.token_type_embedding = nn.Embedding(4, self.width)
		self.variant_embedding = nn.Embedding(16, self.width)
		self.side_embedding = nn.Embedding(2, self.width)
		self.halfmove_embedding = nn.Embedding(128, self.width)
		self.fullmove_embedding = nn.Embedding(256, self.width)
		self.repetition_embedding = nn.Embedding(6, self.width)
		self.threefold_embedding = nn.Embedding(2, self.width)
		self.fifty_move_embedding = nn.Embedding(2, self.width)
		self.pocket_embedding = nn.Embedding(10 * 33, self.width)
		self.check_embedding = nn.Embedding(2 * 4, self.width)
		self.history_from_embedding = nn.Embedding(SQUARE_COUNT + 1, self.width)
		self.history_to_embedding = nn.Embedding(SQUARE_COUNT + 1, self.width)
		self.history_piece_embedding = nn.Embedding(7, self.width)
		self.history_captured_embedding = nn.Embedding(7, self.width)
		self.history_promotion_embedding = nn.Embedding(7, self.width)
		self.history_flags_embedding = nn.Embedding(32, self.width)
		self.history_valid_embedding = nn.Embedding(2, self.width)
		self.history_distance_embedding = nn.Embedding(HISTORY_LENGTH, self.width)
		self.state_seed = nn.Parameter(torch.empty(self.width))
		self.control_seed = nn.Parameter(torch.empty(self.width))
		self.history_seed = nn.Parameter(torch.empty(HISTORY_LENGTH, self.width))
		self.legacy_plane_adapter = nn.Linear(config.input_planes, self.width)
		self.control_projection = nn.Linear(CONTROL_FEATURE_COUNT, self.width)
		self.input_norm = RMSNorm(self.width)
		self.residual_tower = nn.ModuleList([
			ResidualBlock(self.width, self.num_heads, config.ffn_hidden, config.dropout)
			for _ in range(config.num_blocks)
		])
		self.final_norm = RMSNorm(self.width)
		self.policy_head = PolicyHead(config)
		self.value_head = ValueHead(config)
		self.control_head = ControlHead(self.width)
		square_indices = torch.arange(SQUARE_COUNT)
		self.square_ranks: torch.Tensor
		self.square_files: torch.Tensor
		self.pocket_offsets: torch.Tensor
		self.check_offsets: torch.Tensor
		self.history_distances: torch.Tensor
		self.register_buffer("square_ranks", torch.div(square_indices, 8, rounding_mode="floor"), persistent=False)
		self.register_buffer("square_files", square_indices % 8, persistent=False)
		self.register_buffer("pocket_offsets", torch.arange(10) * 33, persistent=False)
		self.register_buffer("check_offsets", torch.arange(2) * 4, persistent=False)
		self.register_buffer("history_distances", torch.arange(HISTORY_LENGTH), persistent=False)
		self._initialise_weights()

	def _square_position_embeddings(self, device: torch.device) -> torch.Tensor:
		"""Return learned absolute rank/file context for the square tokens."""
		embeddings = self.rank_embedding(self.square_ranks.to(device)) + self.file_embedding(self.square_files.to(device))
		return cast(torch.Tensor, embeddings)

	def _control_token(
		self,
		batch_size: int,
		device: torch.device,
		contexts: Optional[Sequence[SearchControlContext]],
	) -> torch.Tensor:
		"""Embed live search controls or an explicit no-clock fallback."""
		if contexts is None:
			features = torch.zeros((batch_size, CONTROL_FEATURE_COUNT), dtype=torch.float32, device=device)
		elif len(contexts) != batch_size:
			raise ValueError(f"Expected {batch_size} search-control contexts, received {len(contexts)}.")
		else:
			features = torch.stack([context.normalised() for context in contexts]).to(device)
		return cast(torch.Tensor, self.control_seed[None, :].expand(batch_size, -1) + self.token_type_embedding.weight[1] + self.control_projection(features))

	def _structured_tokens(
		self,
		batch: EncodedPositionBatch,
		contexts: Optional[Sequence[SearchControlContext]] = None,
	) -> torch.Tensor:
		"""Embed a compact production position batch into the fixed token sequence."""
		device = batch.device
		batch_size = batch.batch_size
		square_states = self.piece_embedding(batch.square_pieces)
		square_states = square_states + self.promoted_embedding(batch.square_promoted)
		square_states = square_states + self.castling_embedding(batch.square_castling)
		square_states = square_states + self.en_passant_embedding(batch.square_en_passant)
		square_states = square_states + self._square_position_embeddings(device)[None, :, :]
		square_states = square_states + self.token_type_embedding.weight[2]
		state = self.state_seed[None, :].expand(batch_size, -1) + self.token_type_embedding.weight[0]
		state = state + self.variant_embedding(batch.variant_id.clamp(0, 15))
		state = state + self.side_embedding(batch.side_to_move.clamp(0, 1))
		state = state + self.halfmove_embedding(batch.halfmove_clock.clamp(0, 127))
		state = state + self.fullmove_embedding(batch.fullmove_number.clamp(0, 255))
		state = state + self.repetition_embedding(batch.repetition_count.clamp(0, 5))
		state = state + self.threefold_embedding(batch.can_claim_threefold.clamp(0, 1))
		state = state + self.fifty_move_embedding(batch.can_claim_fifty_moves.clamp(0, 1))
		pocket_indices = batch.pocket_counts.reshape(batch_size, 10).clamp(0, 32)
		pocket_indices = pocket_indices + self.pocket_offsets.to(device)[None, :]
		state = state + self.pocket_embedding(pocket_indices).sum(dim=1)
		check_indices = batch.checks_remaining.clamp(0, 3) + self.check_offsets.to(device)[None, :]
		state = state + self.check_embedding(check_indices).sum(dim=1)
		control = self._control_token(batch_size, device, contexts)
		history = self.history_seed[None, :, :] + self.token_type_embedding.weight[3]
		history = history + self.history_distance_embedding(self.history_distances.to(device))[None, :, :]
		history = history + self.history_from_embedding(batch.history_from.clamp(0, SQUARE_COUNT))
		history = history + self.history_to_embedding(batch.history_to.clamp(0, SQUARE_COUNT))
		history = history + self.history_piece_embedding(batch.history_piece.clamp(0, 6))
		history = history + self.history_captured_embedding(batch.history_captured.clamp(0, 6))
		history = history + self.history_promotion_embedding(batch.history_promotion.clamp(0, 6))
		history = history + self.history_flags_embedding(batch.history_flags.clamp(0, 31))
		history = history + self.history_valid_embedding(batch.history_valid.long())
		return cast(torch.Tensor, self.input_norm(torch.cat((state[:, None, :], control[:, None, :], square_states, history), dim=1)))

	def _legacy_tokens(
		self,
		planes: torch.Tensor,
		contexts: Optional[Sequence[SearchControlContext]] = None,
	) -> torch.Tensor:
		"""Adapt legacy board planes explicitly without claiming missing state fidelity."""
		if planes.ndim != 4 or planes.shape[1] != self.config.input_planes or planes.shape[2:] != (8, 8):
			from aurorachess.errors import ModelError
			raise ModelError(
				message="Invalid legacy plane tensor shape passed to ChessNetwork.",
				code="ERR-MDL-001",
				details=(
					f"Expected tensor shape (batch, {self.config.input_planes}, 8, 8), "
					f"but received shape {tuple(planes.shape)}."
				),
				context={"expected_shape": f"(*, {self.config.input_planes}, 8, 8)", "actual_shape": tuple(planes.shape)},
				resolution="Use PositionEncoder for aurora.tokens.v3.control inputs or supply the configured legacy plane shape.",
			)
		batch_size = planes.shape[0]
		device = planes.device
		square_features = planes.permute(0, 2, 3, 1).reshape(batch_size, SQUARE_COUNT, self.config.input_planes)
		square_states = self.legacy_plane_adapter(square_features.float())
		square_states = square_states + self._square_position_embeddings(device)[None, :, :]
		square_states = square_states + self.token_type_embedding.weight[2]
		state = self.state_seed[None, :].expand(batch_size, -1) + self.token_type_embedding.weight[0]
		control = self._control_token(batch_size, device, contexts)
		history = self.history_seed[None, :, :] + self.token_type_embedding.weight[3]
		history = history + self.history_distance_embedding(self.history_distances.to(device))[None, :, :]
		history = history + self.history_valid_embedding.weight[0]
		return cast(
			torch.Tensor,
			self.input_norm(torch.cat((state[:, None, :], control[:, None, :], square_states, history.expand(batch_size, -1, -1)), dim=1)),
		)

	def encode_tokens(
		self,
		inputs: NetworkInput,
		contexts: Optional[Sequence[SearchControlContext]] = None,
	) -> torch.Tensor:
		"""Construct fixed-length tokens, placing single positions on the model device."""
		if isinstance(inputs, EncodedPosition):
			inputs = inputs.as_batch().to(self.piece_embedding.weight.device)
		if isinstance(inputs, EncodedPositionBatch):
			tokens = self._structured_tokens(inputs, contexts)
		elif isinstance(inputs, torch.Tensor):
			tokens = self._legacy_tokens(inputs, contexts)
		else:
			raise TypeError("ChessNetwork expects EncodedPosition, EncodedPositionBatch, or a legacy plane tensor.")
		if tokens.shape[1] != SEQUENCE_LENGTH:
			raise RuntimeError(f"Expected {SEQUENCE_LENGTH} Transformer tokens, produced {tokens.shape[1]}.")
		return tokens

	def forward(self, inputs: NetworkInput) -> tuple[torch.Tensor, torch.Tensor]:
		"""Return action logits and a bounded side-to-move outcome value."""
		tokens = self.encode_tokens(inputs)
		for module in self.residual_tower:
			block = cast(ResidualBlock, module)
			tokens = block(tokens)
		tokens = cast(torch.Tensor, self.final_norm(tokens))
		policy_logits = cast(torch.Tensor, self.policy_head(tokens[:, 2:2 + SQUARE_COUNT]))
		value = cast(torch.Tensor, self.value_head(tokens[:, 0]))
		control = self.control_head(tokens[:, 1])
		control_link = (
			control.action_logits.sum()
			+ control.leaf_batch_logits.sum()
			+ control.exploration_logits.sum()
			+ control.clock_fraction.sum()
			+ control.clock_confidence.sum()
			+ control.premove_confidence.sum()
			+ self.legacy_plane_adapter.weight.sum()
			+ self.legacy_plane_adapter.bias.sum()
		) * 0.0
		value = value + control_link
		return policy_logits, value

	def forward_with_control(
		self,
		inputs: NetworkInput,
		contexts: Sequence[SearchControlContext],
	) -> tuple[torch.Tensor, torch.Tensor, ControlHeadOutput]:
		"""Return ordinary outputs plus decisions from refreshed live context."""
		tokens = self.encode_tokens(inputs, contexts)
		for module in self.residual_tower:
			block = cast(ResidualBlock, module)
			tokens = block(tokens)
		tokens = cast(torch.Tensor, self.final_norm(tokens))
		policy_logits = cast(torch.Tensor, self.policy_head(tokens[:, 2:2 + SQUARE_COUNT]))
		value = cast(torch.Tensor, self.value_head(tokens[:, 0]))
		return policy_logits, value, self.control_head(tokens[:, 1])

	def _initialise_weights(self) -> None:
		"""Initialise projections and depth-scale residual outputs."""
		for module in self.modules():
			if isinstance(module, nn.Linear):
				nn.init.xavier_uniform_(module.weight)
				if module.bias is not None:
					nn.init.zeros_(module.bias)
			elif isinstance(module, nn.Embedding):
				nn.init.normal_(module.weight, mean=0.0, std=0.02)
		nn.init.normal_(self.state_seed, mean=0.0, std=0.02)
		nn.init.normal_(self.control_seed, mean=0.0, std=0.02)
		nn.init.normal_(self.history_seed, mean=0.0, std=0.02)
		residual_scale = 1.0 / math.sqrt(2.0 * max(1, self.config.num_blocks))
		with torch.no_grad():
			self.control_head.action.bias.copy_(torch.tensor((3.0, -2.0, -4.0)))
			self.control_head.leaf_batch.bias[3] = 1.0
			self.control_head.exploration.bias[2] = 1.0
			for module in self.residual_tower:
				block = cast(ResidualBlock, module)
				block.attention.output.weight.mul_(residual_scale)
				block.feed_forward.output.weight.mul_(residual_scale)

	def count_parameters(self) -> int:
		"""Count total trainable parameters in the model."""
		return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

	def get_config(self) -> ModelConfig:
		"""Return the model configuration."""
		return self.config
