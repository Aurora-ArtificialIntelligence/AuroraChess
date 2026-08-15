"""Configuration and device management for AuroraChess."""

from __future__ import annotations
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
	"""Neural network architecture configuration."""

	num_blocks: int = 10
	num_channels: int = 128
	input_planes: int = 20
	policy_output_size: int = 4672
	value_head_hidden: int = 256
	policy_head_channels: int = 32
	value_head_channels: int = 1

	def __post_init__(self) -> None:
		self.validate()

	def validate(self) -> None:
		"""Validate model configuration parameters."""
		from aurorachess.errors import ConfigError
		if self.num_blocks <= 0:
			raise ConfigError(
				message="Invalid residual blocks count in ModelConfig.",
				code="ERR-CFG-001",
				details=f"'num_blocks' must be a positive integer greater than 0, got {self.num_blocks}.",
				context={"num_blocks": self.num_blocks},
				resolution="Set 'num_blocks' in model configuration to a positive integer (e.g., 10 or 20).",
			)
		if self.num_channels <= 0:
			raise ConfigError(
				message="Invalid convolutional channels count in ModelConfig.",
				code="ERR-CFG-001",
				details=f"'num_channels' must be a positive integer greater than 0, got {self.num_channels}.",
				context={"num_channels": self.num_channels},
				resolution="Set 'num_channels' in model configuration to a positive integer (e.g., 128 or 256).",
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

	def estimate_parameters(self) -> int:
		"""Estimate the total number of trainable parameters."""
		c = self.num_channels
		inp = self.input_planes
		initial_conv = inp * c * 9 + c * 2
		per_block = 2 * (c * c * 9) + 2 * (c * 2)
		residual_tower = self.num_blocks * per_block
		ph_c = self.policy_head_channels
		policy_head = (c * ph_c + ph_c * 2 + (ph_c * 64 + 1) * self.policy_output_size)
		vh_c = self.value_head_channels
		value_head = (c * vh_c * 1 + vh_c * 2 + vh_c * 64 * self.value_head_hidden + self.value_head_hidden + self.value_head_hidden * 1 + 1)
		return initial_conv + residual_tower + policy_head + value_head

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
	"""Concurrent game-tree batch size; 0 selects 192 on CUDA and 1 elsewhere."""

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

	def __post_init__(self) -> None:
		self.validate()

	def validate(self) -> None:
		"""Validate training parameters."""
		from aurorachess.errors import ConfigError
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
	"""Concurrent evaluation-game batch size; 0 selects 192 on CUDA and 1 elsewhere."""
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
		return 1.0 + 4.0 * ((20 - self.skill_level) / 20) ** 1.5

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
	backend: str = "nccl"
	world_size: int = 1
	rank: int = 0
	master_addr: str = "localhost"
	master_port: int = 29500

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
