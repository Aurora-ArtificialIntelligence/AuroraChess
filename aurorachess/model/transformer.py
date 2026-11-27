"""Spatial Transformer building blocks for AuroraChess."""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, cast
from aurorachess.environment.encoding import SEQUENCE_LENGTH, SQUARE_COUNT

# -------------------------------------------------------------------------
# Normalisation and Rotary Geometry
# -------------------------------------------------------------------------

class RMSNorm(nn.Module):
	"""Root-mean-square normalisation compatible with supported PyTorch releases."""

	def __init__(self, width: int, epsilon: float = 1e-6) -> None:
		"""Initialise a learnable RMS scale."""
		super().__init__()
		self.epsilon = epsilon
		self.weight = nn.Parameter(torch.ones(width))

	def forward(self, inputs: torch.Tensor) -> torch.Tensor:
		"""Normalise the final dimension while preserving the input dtype."""
		variance = inputs.float().pow(2).mean(dim=-1, keepdim=True)
		normalised = inputs * torch.rsqrt(variance + self.epsilon).to(dtype=inputs.dtype)
		return normalised * self.weight.to(dtype=inputs.dtype)

class RotaryBoardGeometry(nn.Module):
	"""Apply separable rank and file rotary positions to square queries and keys."""

	def __init__(self, head_dimension: int, base: float = 10_000.0) -> None:
		"""Precompute fixed 2D rotary angles for the 74-token layout."""
		super().__init__()
		if head_dimension % 4 != 0:
			raise ValueError("2D rank/file RoPE requires an attention head dimension divisible by four.")
		axis_dimension = head_dimension // 2
		inverse_frequency = 1.0 / (
			base ** (torch.arange(0, axis_dimension, 2, dtype=torch.float32) / axis_dimension)
		)
		ranks = torch.zeros(SEQUENCE_LENGTH, dtype=torch.float32)
		files = torch.zeros(SEQUENCE_LENGTH, dtype=torch.float32)
		square_indices = torch.arange(SQUARE_COUNT)
		ranks[2:2 + SQUARE_COUNT] = torch.div(square_indices, 8, rounding_mode="floor")
		files[2:2 + SQUARE_COUNT] = square_indices % 8
		rank_angles = torch.outer(ranks, inverse_frequency).repeat_interleave(2, dim=-1)
		file_angles = torch.outer(files, inverse_frequency).repeat_interleave(2, dim=-1)
		self.axis_dimension = axis_dimension
		self.rank_cosine: torch.Tensor
		self.rank_sine: torch.Tensor
		self.file_cosine: torch.Tensor
		self.file_sine: torch.Tensor
		self.register_buffer("rank_cosine", rank_angles.cos(), persistent=False)
		self.register_buffer("rank_sine", rank_angles.sin(), persistent=False)
		self.register_buffer("file_cosine", file_angles.cos(), persistent=False)
		self.register_buffer("file_sine", file_angles.sin(), persistent=False)

	@staticmethod
	def _rotate_half(inputs: torch.Tensor) -> torch.Tensor:
		"""Rotate adjacent feature pairs by ninety degrees."""
		first = inputs[..., ::2]
		second = inputs[..., 1::2]
		return torch.stack((-second, first), dim=-1).flatten(-2)

	def _apply_axis(self, inputs: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> torch.Tensor:
		"""Apply one rotary coordinate axis."""
		cosine = cosine.to(device=inputs.device, dtype=inputs.dtype)[None, None, :, :]
		sine = sine.to(device=inputs.device, dtype=inputs.dtype)[None, None, :, :]
		return inputs * cosine + self._rotate_half(inputs) * sine

	def forward(self, query: torch.Tensor, key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
		"""Rotate rank and file halves of query and key tensors."""
		rank_query, file_query = query.split(self.axis_dimension, dim=-1)
		rank_key, file_key = key.split(self.axis_dimension, dim=-1)
		query = torch.cat((
			self._apply_axis(rank_query, self.rank_cosine, self.rank_sine),
			self._apply_axis(file_query, self.file_cosine, self.file_sine),
		), dim=-1)
		key = torch.cat((
			self._apply_axis(rank_key, self.rank_cosine, self.rank_sine),
			self._apply_axis(file_key, self.file_cosine, self.file_sine),
		), dim=-1)
		return query, key

# -------------------------------------------------------------------------
# Attention and Feed-Forward Components
# -------------------------------------------------------------------------

class SpatialSelfAttention(nn.Module):
	"""Global multi-head attention with portable PyTorch SDPA dispatch."""

	def __init__(self, width: int, num_heads: int, dropout: float) -> None:
		"""Initialise fused projections and two-dimensional rotary geometry."""
		super().__init__()
		if width % num_heads != 0:
			raise ValueError("Transformer width must be divisible by the resolved attention head count.")
		self.width = width
		self.num_heads = num_heads
		self.head_dimension = width // num_heads
		self.dropout = dropout
		self.query_key_value = nn.Linear(width, 3 * width)
		self.output = nn.Linear(width, width)
		self.geometry = RotaryBoardGeometry(self.head_dimension)

	def forward(self, inputs: torch.Tensor) -> torch.Tensor:
		"""Run one non-causal SDPA operation over all state, square and history tokens."""
		batch_size, sequence_length, _ = inputs.shape
		query_key_value = self.query_key_value(inputs)
		query_key_value = query_key_value.view(
			batch_size, sequence_length, 3, self.num_heads, self.head_dimension
		).permute(2, 0, 3, 1, 4)
		query, key, value = query_key_value.unbind(dim=0)
		query, key = self.geometry(query, key)
		attention = F.scaled_dot_product_attention(
			query,
			key,
			value,
			dropout_p=self.dropout if self.training else 0.0,
			is_causal=False,
		)
		attention = attention.transpose(1, 2).contiguous().view(batch_size, sequence_length, self.width)
		return cast(torch.Tensor, self.output(attention))

class SwiGLU(nn.Module):
	"""Gated SiLU feed-forward network."""

	def __init__(self, width: int, hidden_width: int, dropout: float) -> None:
		"""Initialise fused gate/up and output projections."""
		super().__init__()
		self.gate_and_up = nn.Linear(width, 2 * hidden_width)
		self.output = nn.Linear(hidden_width, width)
		self.dropout = dropout

	def forward(self, inputs: torch.Tensor) -> torch.Tensor:
		"""Apply a SwiGLU transformation."""
		gate, up = self.gate_and_up(inputs).chunk(2, dim=-1)
		outputs = self.output(F.silu(gate) * up)
		return F.dropout(outputs, p=self.dropout, training=self.training) if self.dropout else outputs

class ResidualBlock(nn.Module):
	"""Pre-normalised spatial Transformer residual block."""

	def __init__(
		self,
		width: int,
		num_heads: Optional[int] = None,
		ffn_hidden: Optional[int] = None,
		dropout: float = 0.0,
	) -> None:
		"""Initialise attention and feed-forward paths, retaining the old width-only constructor."""
		super().__init__()
		requested_heads = 8 if num_heads is None else num_heads
		resolved_heads = next(
			(
				candidate for candidate in range(min(width, requested_heads), 0, -1)
				if width % candidate == 0 and (width // candidate) % 4 == 0
			),
			None,
		)
		if resolved_heads is None:
			raise ValueError("Transformer width must provide a head dimension divisible by four.")
		hidden_width = width * 2 if ffn_hidden is None else ffn_hidden
		self.attention_norm = RMSNorm(width)
		self.attention = SpatialSelfAttention(width, resolved_heads, dropout)
		self.feed_forward_norm = RMSNorm(width)
		self.feed_forward = SwiGLU(width, hidden_width, dropout)

	def forward(self, inputs: torch.Tensor) -> torch.Tensor:
		"""Apply global attention followed by a gated feed-forward update."""
		inputs = inputs + self.attention(self.attention_norm(inputs))
		return cast(torch.Tensor, inputs + self.feed_forward(self.feed_forward_norm(inputs)))
