from __future__ import annotations
"""Configuration and device management for AuroraChess."""

import os
import json
import math
import yaml
import logging
from pathlib import Path
from typing import Any, Optional
from dataclasses import dataclass, field, asdict
from aurorachess.config.device import DeviceManager, get_device_manager

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.yaml"

# -------------------------------------------------------------------------
# Helper Functions
# -------------------------------------------------------------------------

def get_data_dir() -> Path:
	"""Return default root data directory."""
	return Path.home() / "AuroraChess"

def initialise_data_directories() -> Path:
	"""Create and return the complete AuroraChess runtime data directory layout."""
	from aurorachess.errors import ConfigError
	from aurorachess.variants import ModelStore, built_in_variants
	data_directory = get_data_dir()
	try:
		data_directory.mkdir(parents=True, exist_ok=True)
		model_store = ModelStore(data_directory / "models")
		model_store.initialise_layout()
		replay_buffer_directory = data_directory / "replay_buffer"
		for variant in built_in_variants():
			(replay_buffer_directory / variant.name).mkdir(parents=True, exist_ok=True)
		(data_directory / "human_games").mkdir(exist_ok=True)
		(data_directory / "logs").mkdir(parents=True, exist_ok=True)
	except OSError as error:
		raise ConfigError(
			message="Could not initialise the AuroraChess data directory.",
			code="ERR-CFG-004",
			details=f"Failed to create runtime data directories beneath '{data_directory}': {error}",
			context={"data_directory": str(data_directory)},
			resolution="Check that the home directory is writable and create the directory manually if necessary.",
		) from error
	return data_directory

# -------------------------------------------------------------------------
# Model Configuration
# -------------------------------------------------------------------------

@dataclass
class ModelConfig:
	"""Chess-specialised Transformer architecture configuration."""

	architecture: str = "aurora_spatial_transformer.v2.control"
	position_encoding: str = "aurora.tokens.v3.control"
	action_codec: str = "aurora.az73.v1"
	value_semantics: str = "side_to_move_outcome.v1"
	width: int = 256
	num_blocks: int = 8
	num_channels: Optional[int] = None
	num_heads: int = 8
	ffn_hidden: int = 512
	dropout: float = 0.0
	history_length: int = 8
	input_planes: int = 20
	policy_output_size: int = 4672
	value_head_hidden: int = 256
	policy_head_channels: int = 32
	value_head_channels: int = 1

	def __post_init__(self) -> None:
		if self.num_channels is None:
			self.num_channels = self.width
		else:
			self.width = self.num_channels
		self.validate()

	def validate(self) -> None:
		"""Validate model configuration parameters."""
		from aurorachess.errors import ConfigError
		if self.architecture != "aurora_spatial_transformer.v2.control":
			raise ConfigError(
				message="Unsupported model architecture in ModelConfig.",
				code="ERR-CFG-001",
				details=f"Expected 'aurora_spatial_transformer.v2.control', got {self.architecture!r}.",
				context={"architecture": self.architecture},
				resolution="Select the Aurora spatial Transformer architecture or use an explicit legacy checkpoint loader.",
			)
		if self.value_semantics != "side_to_move_outcome.v1":
			raise ConfigError(
				message="Unsupported model value semantics in ModelConfig.",
				code="ERR-CFG-001",
				details=f"Expected 'side_to_move_outcome.v1', got {self.value_semantics!r}.",
				context={"value_semantics": self.value_semantics},
				resolution="Use bounded side-to-move outcome values for Transformer checkpoints and MCTS.",
			)
		if self.position_encoding != "aurora.tokens.v3.control":
			raise ConfigError(
				message="Unsupported position encoding in ModelConfig.",
				code="ERR-CFG-001",
				details=f"Expected 'aurora.tokens.v3.control', got {self.position_encoding!r}.",
				context={"position_encoding": self.position_encoding},
				resolution="Use the versioned 74-token structured position and control encoding.",
			)
		if self.action_codec != "aurora.az73.v1":
			raise ConfigError(
				message="Unsupported action codec in ModelConfig.",
				code="ERR-CFG-001",
				details=f"Expected 'aurora.az73.v1', got {self.action_codec!r}.",
				context={"action_codec": self.action_codec},
				resolution="Use the preserved 4672/4864/4992 AuroraChess action layout.",
			)
		if self.num_blocks <= 0:
			raise ConfigError(
				message="Invalid Transformer blocks count in ModelConfig.",
				code="ERR-CFG-001",
				details=f"'num_blocks' must be a positive integer greater than 0, got {self.num_blocks}.",
				context={"num_blocks": self.num_blocks},
				resolution="Set 'num_blocks' to a positive integer such as 4, 8, or 12.",
			)
		if self.num_channels is None or self.num_channels < 4 or self.num_channels % 4 != 0:
			raise ConfigError(
				message="Invalid Transformer width in ModelConfig.",
				code="ERR-CFG-001",
				details=f"'width' must be a positive multiple of four, got {self.num_channels}.",
				context={"width": self.num_channels},
				resolution="Set 'width' or legacy 'num_channels' to a multiple of four such as 128 or 256.",
			)
		if self.num_heads <= 0:
			raise ConfigError(
				message="Invalid attention head count in ModelConfig.",
				code="ERR-CFG-001",
				details=f"'num_heads' must be positive, got {self.num_heads}.",
				context={"num_heads": self.num_heads},
				resolution="Set 'num_heads' to a positive preferred head count; AuroraChess resolves a compatible divisor.",
			)
		if self.ffn_hidden <= 0:
			raise ConfigError(
				message="Invalid feed-forward width in ModelConfig.",
				code="ERR-CFG-001",
				details=f"'ffn_hidden' must be positive, got {self.ffn_hidden}.",
				context={"ffn_hidden": self.ffn_hidden},
				resolution="Set 'ffn_hidden' to a positive integer such as 256 or 512.",
			)
		if not 0.0 <= self.dropout < 1.0:
			raise ConfigError(
				message="Invalid model dropout in ModelConfig.",
				code="ERR-CFG-001",
				details=f"'dropout' must be in [0.0, 1.0), got {self.dropout}.",
				context={"dropout": self.dropout},
				resolution="Use 0.0 for the default deterministic AlphaZero training path.",
			)
		if self.history_length != 8:
			raise ConfigError(
				message="Invalid Transformer history length in ModelConfig.",
				code="ERR-CFG-001",
				details=f"The aurora.tokens.v3.control schema requires exactly 8 history plies, got {self.history_length}.",
				context={"history_length": self.history_length},
				resolution="Set 'history_length' to 8 for the fixed 74-token architecture.",
			)
		if self.input_planes <= 0:
				raise ConfigError(
				message="Invalid input planes count in ModelConfig.",
				code="ERR-CFG-001",
				details=f"'input_planes' must be a positive integer greater than 0, got {self.input_planes}.",
				context={"input_planes": self.input_planes},
				resolution="Set 'input_planes' to 20 for AlphaZero-style board representations.",
			)
		if self.policy_output_size <= 0:
			raise ConfigError(
				message="Invalid policy output size in ModelConfig.",
				code="ERR-CFG-001",
				details=f"'policy_output_size' must be a positive integer greater than 0, got {self.policy_output_size}.",
				context={"policy_output_size": self.policy_output_size},
				resolution="Set 'policy_output_size' to the active variant's registered action-space size.",
			)

	def resolved_num_heads(self) -> int:
		"""Resolve the widest valid 2D-RoPE head layout up to the requested count."""
		width = int(self.num_channels or self.width)
		for head_count in range(min(width, self.num_heads), 0, -1):
			if width % head_count == 0 and (width // head_count) % 4 == 0:
				return head_count
		raise ValueError(f"No valid attention head count can be resolved for width {width}.")

	def estimate_parameters(self) -> int:
		"""Estimate the total number of trainable parameters."""
		width = int(self.num_channels or self.width)
		attention = 4 * width * width + 4 * width
		feed_forward = 3 * width * self.ffn_hidden + 2 * self.ffn_hidden + width
		norms = 2 * width
		blocks = self.num_blocks * (attention + feed_forward + norms)
		legacy_adapter = self.input_planes * width + width
		embeddings_and_seeds = 992 * width
		trunk_norms = 2 * width
		policy_head = width * 73 + 73
		if self.policy_output_size == 4864:
			policy_head += width * 3 + 3
		elif self.policy_output_size == 4992:
			policy_head += width * 5 + 5
		value_head = width + width * self.value_head_hidden + 2 * self.value_head_hidden + 1
		control_head = 18 * width + width + 3 * width + 17 * width + 17
		return blocks + legacy_adapter + embeddings_and_seeds + trunk_norms + policy_head + value_head + control_head

	def estimate_parameters_human(self) -> str:
		"""Return a human-readable parameter count estimate."""
		count = self.estimate_parameters()
		if count >= 1_000_000_000:
			return f"{count / 1_000_000_000:.1f}B"
		elif count >= 1_000_000:
			return f"{count / 1_000_000:.1f}M"
		elif count >= 1_000:
			return f"{count / 1_000:.1f}K"
		return str(count)

# -------------------------------------------------------------------------
# MCTS Configuration
# -------------------------------------------------------------------------

@dataclass
class MCTSConfig:
	"""Monte Carlo Tree Search configuration."""

	depth: int = 64
	num_simulations: Optional[int] = 400
	c_puct: float = 2.0
	dirichlet_alpha: float = 0.3
	dirichlet_epsilon: float = 0.25
	temperature_threshold: int = 30
	temperature: float = 1.0
	temperature_final: float = 0.1
	virtual_loss: int = 3
	leaf_batch_size: int = 1
	maximum_inference_batch_size: int = 256
	deterministic: bool = False
	fpu_value: float = -0.5
	add_noise: bool = True

	def __post_init__(self) -> None:
		self.validate()

	def validate(self) -> None:
		"""Validate MCTS configuration parameters."""
		from aurorachess.errors import ConfigError
		if self.depth <= 0:
			raise ConfigError(
				message="Invalid search depth in MCTSConfig.",
				code="ERR-CFG-002",
				details=f"'depth' must be a positive integer, got {self.depth}.",
				context={"depth": self.depth},
				resolution="Set 'depth' in MCTS configuration to a positive integer (e.g. 15).",
			)
		if self.num_simulations is not None and self.num_simulations <= 0:
			raise ConfigError(
				message="Invalid simulations count in MCTSConfig.",
				code="ERR-CFG-002",
				details=f"'num_simulations' must be positive if specified, got {self.num_simulations}.",
				context={"num_simulations": self.num_simulations},
				resolution="Set 'num_simulations' to None or a positive integer (e.g. 400).",
			)
		if not (0.0 <= self.dirichlet_epsilon <= 1.0):
			raise ConfigError(
				message="Invalid Dirichlet noise ratio in MCTSConfig.",
				code="ERR-CFG-002",
				details=f"'dirichlet_epsilon' must be between 0.0 and 1.0 inclusive, got {self.dirichlet_epsilon}.",
				context={"dirichlet_epsilon": self.dirichlet_epsilon},
				resolution="Set 'dirichlet_epsilon' to a float between 0.0 and 1.0 (e.g. 0.25).",
			)
		if self.virtual_loss < 0 or self.leaf_batch_size <= 0 or self.maximum_inference_batch_size <= 0:
			raise ConfigError(
				message="Invalid parallel MCTS leaf scheduling configuration.",
				code="ERR-CFG-002",
				details=(
					"'virtual_loss' must be non-negative, while 'leaf_batch_size' and "
					"'maximum_inference_batch_size' must be positive; "
					f"received virtual_loss={self.virtual_loss}, leaf_batch_size={self.leaf_batch_size}, "
					f"maximum_inference_batch_size={self.maximum_inference_batch_size}."
				),
				context={
					"virtual_loss": self.virtual_loss,
					"leaf_batch_size": self.leaf_batch_size,
					"maximum_inference_batch_size": self.maximum_inference_batch_size,
				},
				resolution="Use non-negative virtual loss and positive leaf and global inference batch limits.",
			)

# -------------------------------------------------------------------------
# Self-Play Configuration
# -------------------------------------------------------------------------

@dataclass
class SelfPlayConfig:
	"""Self-play game generation configuration."""

	max_game_length: int = 512
	random_position_ratio: float = 0.10
	random_position_min_moves: int = 8
	random_position_max_moves: int = 24
	num_workers: int = field(default_factory=lambda: max(1, os.cpu_count() or 1))
	inference_batch_size: int = 0
	"""Concurrent game-tree batch size; 0 selects 32 on an accelerator and 1 on CPU."""

	def __post_init__(self) -> None:
		"""Validate self-play configuration values."""
		from aurorachess.errors import ConfigError
		if self.max_game_length <= 0:
			raise ConfigError(
				message="Invalid maximum self-play game length.",
				code="ERR-CFG-003",
				details=f"'max_game_length' must be positive, got {self.max_game_length}.",
				context={"max_game_length": self.max_game_length},
				resolution="Set 'max_game_length' to a positive ply count.",
			)
		if not 0.0 <= self.random_position_ratio <= 1.0:
			raise ConfigError(
				message="Invalid random-position ratio for self-play.",
				code="ERR-CFG-003",
				details=f"'random_position_ratio' must be in [0, 1], got {self.random_position_ratio}.",
				context={"random_position_ratio": self.random_position_ratio},
				resolution="Use a fraction from 0.0 through 1.0 for random self-play starts.",
			)
		if (
			self.random_position_min_moves < 0
			or self.random_position_max_moves < 0
			or self.random_position_min_moves > self.random_position_max_moves
		):
			raise ConfigError(
				message="Invalid random-position move bounds for self-play.",
				code="ERR-CFG-003",
				details=(
					"Random-position move bounds must be non-negative and ordered; "
					f"received minimum={self.random_position_min_moves}, maximum={self.random_position_max_moves}."
				),
				context={
					"random_position_min_moves": self.random_position_min_moves,
					"random_position_max_moves": self.random_position_max_moves,
				},
				resolution="Use 0 <= random_position_min_moves <= random_position_max_moves.",
			)
		if self.inference_batch_size < 0:
			raise ConfigError(
				message="Invalid self-play inference batch size.",
				code="ERR-CFG-003",
				details=f"'inference_batch_size' must be 0 or positive, got {self.inference_batch_size}.",
				context={"inference_batch_size": self.inference_batch_size},
				resolution="Use 0 for automatic batching or a positive batch size.",
			)

# -------------------------------------------------------------------------
# Training Configuration
# -------------------------------------------------------------------------

@dataclass
class TrainingConfig:
	"""Training loop configuration."""

	batch_size: int = 256
	learning_rate: float = 0.001
	weight_decay: float = 0.0001
	lr_schedule: str = "cosine"
	lr_step_milestones: list[int] = field(default_factory=lambda: [100_000, 300_000, 500_000])
	lr_step_gamma: float = 0.1
	lr_cosine_t_max: int = 500
	max_grad_norm: float = 1.0
	replay_buffer_size: int = 500_000
	min_buffer_size: int = 5_000
	games_per_generation: int = 100
	training_steps_per_generation: int = 200
	checkpoint_interval: int = 50
	use_amp: Optional[bool] = True
	value_loss_weight: float = 1.0
	policy_loss_weight: float = 1.0
	cpu_pin: Optional[str] = None
	verbose: bool = True
	variant_weights: dict[str, float] = field(default_factory=dict)
	seed: int = 0
	controller_training_mode: str = "off"
	controller_positions_per_generation: int = 8
	controller_teacher_budgets: list[int] = field(default_factory=lambda: [4, 16, 64])
	controller_training_steps: int = 8
	controller_phase_seconds: float = 30.0
	controller_search_seconds: float = 1.0

	def __post_init__(self) -> None:
		self.validate()

	def validate(self) -> None:
		"""Validate training parameters."""
		from aurorachess.errors import ConfigError
		if self.controller_training_mode not in {"off", "teacher", "reinforcement"} or self.controller_positions_per_generation < 2 or self.controller_training_steps < 1 or self.controller_phase_seconds <= 0 or self.controller_search_seconds <= 0 or not self.controller_teacher_budgets or min(self.controller_teacher_budgets) < 1 or max(self.controller_teacher_budgets) > 4096:
			raise ConfigError(message="Invalid controller training configuration.", code="ERR-CFG-003", details="Use off, teacher or reinforcement with positive bounded budgets and at least two positions.", resolution="Use the default controller settings and enable teacher mode first.")
		if self.batch_size <= 0:
			raise ConfigError(
				message="Invalid batch size in TrainingConfig.",
				code="ERR-CFG-003",
				details=f"'batch_size' must be a positive integer, got {self.batch_size}.",
				context={"batch_size": self.batch_size},
				resolution="Set 'batch_size' to a positive integer (e.g. 256 or 512).",
			)
		if self.min_buffer_size > self.replay_buffer_size:
			raise ConfigError(
				message="Incompatible buffer threshold in TrainingConfig.",
				code="ERR-CFG-003",
				details=f"'min_buffer_size' ({self.min_buffer_size}) cannot exceed 'replay_buffer_size' ({self.replay_buffer_size}).",
				context={"min_buffer_size": self.min_buffer_size, "replay_buffer_size": self.replay_buffer_size},
				resolution="Ensure 'min_buffer_size' is less than or equal to 'replay_buffer_size'.",
			)
		if self.lr_schedule not in {"cosine", "step", "constant"}:
			raise ConfigError(
				message="Unsupported learning rate schedule in TrainingConfig.",
				code="ERR-CFG-003",
				details=f"'lr_schedule' must be cosine, step, or constant, got {self.lr_schedule!r}.",
				context={"lr_schedule": self.lr_schedule},
				resolution="Set 'lr_schedule' to cosine, step, or constant.",
			)
		if self.lr_cosine_t_max <= 0:
			raise ConfigError(
				message="Invalid cosine schedule period in TrainingConfig.",
				code="ERR-CFG-003",
				details=f"'lr_cosine_t_max' must be positive, got {self.lr_cosine_t_max}.",
				context={"lr_cosine_t_max": self.lr_cosine_t_max},
				resolution="Set 'lr_cosine_t_max' to a positive step count.",
			)
		if self.lr_step_gamma <= 0:
			raise ConfigError(
				message="Invalid step schedule gamma in TrainingConfig.",
				code="ERR-CFG-003",
					details=f"'lr_step_gamma' must be positive, got {self.lr_step_gamma}.",
					context={"lr_step_gamma": self.lr_step_gamma},
					resolution="Set 'lr_step_gamma' to a positive multiplier.",
				)

# -------------------------------------------------------------------------
# Evaluation Configuration
# -------------------------------------------------------------------------

@dataclass
class EvaluationConfig:
	"""Model evaluation and promotion configuration."""

	num_games: int = 200
	promotion_threshold: float = 0.55
	depth_per_move: int = 64
	simulations_per_move: int = 400
	inference_batch_size: int = 0
	"""Concurrent evaluation-game batch size; 0 selects 32 on an accelerator and 1 on CPU."""
	interval_generations: int = 1
	"""Number of training generations between challenger promotion matches."""
	stockfish_path: Optional[str] = None
	stockfish_elo: int = 1500
	stockfish_time_limit: float = 0.5
	stockfish_num_games: int = 40

	def __post_init__(self) -> None:
		"""Validate evaluation batching limits."""
		from aurorachess.errors import ConfigError
		if self.inference_batch_size < 0:
			raise ConfigError(
				message="Invalid evaluation inference batch size.",
				code="ERR-CFG-003",
				details=f"'inference_batch_size' must be 0 or positive, got {self.inference_batch_size}.",
				context={"inference_batch_size": self.inference_batch_size},
				resolution="Use 0 for automatic batching or a positive batch size.",
			)
		if self.interval_generations <= 0:
			raise ConfigError(
				message="Invalid evaluation generation interval.",
				code="ERR-CFG-003",
				details=f"'interval_generations' must be positive, got {self.interval_generations}.",
				context={"interval_generations": self.interval_generations},
				resolution="Set 'interval_generations' to at least 1.",
			)

# -------------------------------------------------------------------------
# Mentor Configuration
# -------------------------------------------------------------------------

@dataclass
class MentorConfig:
	"""Stockfish mentor training configuration."""

	enabled: bool = False
	stockfish_path: Optional[str] = None
	fairy_stockfish_path: Optional[str] = None
	positions_per_generation: int = 100
	initial_mentor_ratio: float = 0.20
	final_mentor_ratio: float = 0.02
	decay_generations: int = 300
	analysis_depth: int = 20
	analysis_time_limit: float = 0.5
	threads: int = field(default_factory=lambda: max(1, os.cpu_count() or 1))

	def get_mentor_ratio(self, generation: int) -> float:
		"""Calculate the current mentor data ratio based on decay schedule."""
		if not self.enabled:
			return 0.0
		if generation >= self.decay_generations:
			return self.final_mentor_ratio
		progress = generation / self.decay_generations
		return self.initial_mentor_ratio - progress * (
			self.initial_mentor_ratio - self.final_mentor_ratio
		)

# -------------------------------------------------------------------------
# Difficulty Configuration
# -------------------------------------------------------------------------

@dataclass
class DifficultyConfig:
	"""Difficulty level configuration for degraded play."""

	skill_level: int = 20

	def __post_init__(self) -> None:
		self.validate()

	def validate(self) -> None:
		"""Validate difficulty skill level."""
		from aurorachess.errors import ConfigError
		if not (0 <= self.skill_level <= 20):
			raise ConfigError(
				message="Invalid skill level in DifficultyConfig.",
				code="ERR-CFG-005",
				details=f"'skill_level' must be an integer between 0 and 20, got {self.skill_level}.",
				context={"skill_level": self.skill_level},
				resolution="Set 'skill_level' between 0 (beginner/random) and 20 (full strength).",
			)

	def get_temperature_scale(self) -> float:
		if self.skill_level >= 20:
			return 1.0
		return float(1.0 + 4.0 * ((20 - self.skill_level) / 20) ** 1.5)

	def get_depth_fraction(self) -> float:
		if self.skill_level >= 20:
			return 1.0
		return 0.1 + 0.9 * (self.skill_level / 20)

	def get_simulation_fraction(self) -> float:
		return self.get_depth_fraction()

	def get_random_move_probability(self) -> float:
		if self.skill_level >= 10:
			return 0.0
		return 0.2 * ((10 - self.skill_level) / 10) ** 2

# -------------------------------------------------------------------------
# Distributed Configuration
# -------------------------------------------------------------------------

@dataclass
class DistributedConfig:
	"""Distributed training configuration."""

	enabled: bool = False
	backend: str = "auto"
	world_size: int = 1
	rank: int = 0
	master_addr: str = "localhost"
	master_port: int = 29500

# -------------------------------------------------------------------------
# CLI Configuration
# -------------------------------------------------------------------------

@dataclass
class CLIConfig:
	"""Command-line interface defaults."""

	reasoning: str = "final"

	def __post_init__(self) -> None:
		if self.reasoning is False:
			self.reasoning = "off"
		if self.reasoning not in {"off", "final", "live"}:
			from aurorachess.errors import ConfigError
			raise ConfigError(
				message="Invalid reasoning mode in CLIConfig.",
				code="ERR-CFG-001",
				details=f"'reasoning' must be 'off', 'final', or 'live', got {self.reasoning!r}.",
				context={"reasoning": self.reasoning},
				resolution="Set cli.reasoning to 'off', 'final', or 'live' in the configuration file.",
			)

# -------------------------------------------------------------------------
# Master Configuration Container
# -------------------------------------------------------------------------

@dataclass
class AuroraChessConfig:
	"""Top-level configuration combining all component configurations."""

	model: ModelConfig = field(default_factory=ModelConfig)
	mcts: MCTSConfig = field(default_factory=MCTSConfig)
	self_play: SelfPlayConfig = field(default_factory=SelfPlayConfig)
	training: TrainingConfig = field(default_factory=TrainingConfig)
	evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
	mentor: MentorConfig = field(default_factory=MentorConfig)
	difficulty: DifficultyConfig = field(default_factory=DifficultyConfig)
	distributed: DistributedConfig = field(default_factory=DistributedConfig)
	cli: CLIConfig = field(default_factory=CLIConfig)

	checkpoint_dir: str = field(default_factory=lambda: str(get_data_dir() / "models"))
	device: str = "cuda"
	replay_buffer_dir: str = field(default_factory=lambda: str(get_data_dir() / "replay_buffer"))
	human_games_dir: str = field(default_factory=lambda: str(get_data_dir() / "human_games"))
	log_dir: str = field(default_factory=lambda: str(get_data_dir() / "logs"))

	def to_dict(self) -> dict[str, Any]:
		"""Serialise the entire configuration to a dictionary."""
		return asdict(self)

	@classmethod
	def from_dict(cls, data: dict[str, Any]) -> AuroraChessConfig:
		"""Deserialise a configuration from a dictionary."""
		return cls(
			model=ModelConfig(**data.get("model", {})),
			mcts=MCTSConfig(**data.get("mcts", {})),
			self_play=SelfPlayConfig(**data.get("self_play", {})),
			training=TrainingConfig(**data.get("training", {})),
			evaluation=EvaluationConfig(**data.get("evaluation", {})),
			mentor=MentorConfig(**data.get("mentor", {})),
			difficulty=DifficultyConfig(**data.get("difficulty", {})),
			distributed=DistributedConfig(**data.get("distributed", {})),
			cli=CLIConfig(**data.get("cli", {})),
			checkpoint_dir=data.get("checkpoint_dir", str(get_data_dir() / "models")),
			device=data.get("device", "cuda"),
			replay_buffer_dir=data.get("replay_buffer_dir", str(get_data_dir() / "replay_buffer")),
			human_games_dir=data.get("human_games_dir", str(get_data_dir() / "human_games")),
			log_dir=data.get("log_dir", str(get_data_dir() / "logs")),
		)

	def save(self, path: str | Path) -> None:
		"""Save configuration to a YAML or JSON file."""
		from aurorachess.errors import ConfigError
		path = Path(path)
		try:
			path.parent.mkdir(parents=True, exist_ok=True)
			data = self.to_dict()
			with open(path, "w") as f:
				if path.suffix.lower() == ".json":
					json.dump(data, f, indent=2)
				else:
					yaml.safe_dump(data, f, sort_keys=False)
		except Exception as e:
			raise ConfigError(
				message=f"Failed to save configuration to file '{path}'.",
				code="ERR-CFG-004",
				details=f"File write operation failed with exception: {e}",
				context={"path": str(path)},
				resolution="Check target directory permissions and ensure the path is valid.",
			) from e

	@classmethod
	def load(cls, path: Optional[str | Path] = None) -> AuroraChessConfig:
		"""Load configuration from a YAML or JSON file."""
		from aurorachess.errors import ConfigError
		target_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
		if not target_path.exists():
			if path is not None:
				logger.warning(
					"[ERR-CFG-004] ConfigNotFoundWarning: Configuration file not found at '%s'. Falling back to default configuration.",
					target_path,
				)
			return cls()
		try:
			with open(target_path) as f:
				if target_path.suffix.lower() == ".json":
					data = json.load(f) or {}
				else:
					data = yaml.safe_load(f) or {}
			return cls.from_dict(data)
		except Exception as e:
			raise ConfigError(
				message=f"Failed to parse configuration file '{target_path}'.",
				code="ERR-CFG-004",
				details=f"Configuration file parsing encountered an error: {e}",
				context={"target_path": str(target_path)},
				resolution="Verify that the configuration file is valid YAML or JSON.",
			) from e

__all__ = [
	"CLIConfig",
	"DifficultyConfig",
	"DistributedConfig",
	"EvaluationConfig",
	"MCTSConfig",
	"MentorConfig",
	"ModelConfig",
	"SelfPlayConfig",
	"TrainingConfig",
	"AuroraChessConfig",
	"DeviceManager",
	"get_device_manager",
	"get_data_dir",
	"initialise_data_directories",
	"DEFAULT_CONFIG_PATH",
]
