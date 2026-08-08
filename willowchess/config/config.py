"""
Configuration system for WillowChess.

All configuration is defined via dataclasses, making it serialisable,
type-safe, and self-documenting. Configurations can be saved to and loaded
from YAML/JSON for checkpoint persistence.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional


def get_data_dir() -> Path:
    """Return the default root data directory (~/.local/share/WillowChess or $XDG_DATA_HOME/WillowChess)."""
    env_dir = os.environ.get("WILLOWCHESS_DATA_DIR") or os.environ.get("XDG_DATA_HOME")
    if env_dir:
        return Path(env_dir) / "WillowChess"
    return Path.home() / ".local" / "share" / "WillowChess"



@dataclass
class ModelConfig:
    """Neural network architecture configuration.

    Controls the structure and size of the ChessNetwork. All dimensions
    are driven by these values — nothing is hardcoded in the network.
    """

    num_blocks: int = 10
    """Number of residual blocks in the network trunk."""

    num_channels: int = 128
    """Number of convolutional filters (channels) throughout the network."""

    input_planes: int = 20
    """Number of input feature planes per board position."""

    policy_output_size: int = 4672
    """Size of the policy head output (64 squares × 73 move types)."""

    value_head_hidden: int = 256
    """Number of hidden units in the value head's fully connected layer."""

    policy_head_channels: int = 32
    """Number of channels in the policy head's convolutional layer."""

    value_head_channels: int = 1
    """Number of channels in the value head's convolutional layer."""

    def estimate_parameters(self) -> int:
        """Estimate the total number of trainable parameters.

        Returns an approximate count based on the architecture configuration.
        The dominant term is the residual tower.
        """
        c = self.num_channels
        inp = self.input_planes

        # Initial convolution: inp -> c with 3x3 kernel + batch norm
        initial_conv = inp * c * 9 + c * 2  # conv weights + BN params

        # Residual blocks: 2 x (c -> c with 3x3) + 2 x BN per block
        per_block = 2 * (c * c * 9) + 2 * (c * 2)
        residual_tower = self.num_blocks * per_block

        # Policy head: conv + BN + linear
        ph_c = self.policy_head_channels
        policy_head = (c * ph_c * 1 + ph_c * 2 +  # 1x1 conv + BN
                        ph_c * 64 * self.policy_output_size)  # linear

        # Value head: conv + BN + linear + linear
        vh_c = self.value_head_channels
        value_head = (c * vh_c * 1 + vh_c * 2 +  # 1x1 conv + BN
                       vh_c * 64 * self.value_head_hidden +  # linear 1
                       self.value_head_hidden +  # bias
                       self.value_head_hidden * 1 + 1)  # linear 2 + bias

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


@dataclass
class MCTSConfig:
    """Monte Carlo Tree Search configuration."""

    depth: int = 15
    """Search depth target for MCTS (maximum tree ply depth)."""

    num_simulations: Optional[int] = 400
    """Optional maximum number of MCTS simulations to run per move."""

    c_puct: float = 2.5
    """Exploration constant for the PUCT formula."""

    dirichlet_alpha: float = 0.3
    """Dirichlet noise parameter (inversely proportional to branching factor)."""

    dirichlet_epsilon: float = 0.25
    """Fraction of Dirichlet noise mixed into root prior probabilities."""

    temperature_threshold: int = 30
    """Move number after which temperature drops to near zero."""

    temperature: float = 1.0
    """Temperature for move selection during the exploratory phase."""

    temperature_final: float = 0.05
    """Temperature after the threshold move (near-greedy)."""

    virtual_loss: int = 3
    """Virtual loss applied during parallel MCTS (for future use)."""

    fpu_value: float = -1.0
    """First Play Urgency — value assigned to unvisited nodes."""

    add_noise: bool = True
    """Whether to add Dirichlet noise at the root during self-play."""


@dataclass
class SelfPlayConfig:
    """Self-play game generation configuration."""

    max_game_length: int = 512
    """Maximum number of half-moves before a game is declared a draw."""

    resignation_threshold: float = -0.9
    """Value below which the engine may resign (from current player's perspective)."""

    resignation_check_moves: int = 5
    """Number of consecutive moves below threshold before resignation."""

    full_game_ratio: float = 0.1
    """Fraction of games played without resignation (for calibration)."""

    random_position_ratio: float = 0.05
    """Fraction of games started from randomly generated positions."""

    random_position_min_moves: int = 8
    """Minimum number of random moves when generating a random starting position."""

    random_position_max_moves: int = 20
    """Maximum number of random moves when generating a random starting position."""

    num_workers: int = field(default_factory=lambda: max(1, os.cpu_count() or 1))
    """Number of self-play worker processes (defaults to all available CPU threads)."""


@dataclass
class TrainingConfig:
    """Training loop configuration."""

    batch_size: int = 512
    """Number of samples per training mini-batch."""

    learning_rate: float = 1e-3
    """Initial learning rate for the optimiser."""

    weight_decay: float = 1e-4
    """L2 regularisation coefficient (AdamW weight decay)."""

    lr_schedule: str = "cosine"
    """Learning rate schedule: 'cosine', 'step', or 'constant'."""

    lr_step_milestones: list[int] = field(default_factory=lambda: [100_000, 300_000, 500_000])
    """Step milestones for 'step' LR schedule."""

    lr_step_gamma: float = 0.1
    """Multiplicative factor for 'step' LR schedule."""

    lr_cosine_t_max: int = 1000
    """Period (in generations) for cosine annealing schedule."""

    max_grad_norm: float = 1.0
    """Maximum gradient norm for clipping."""

    replay_buffer_size: int = 500_000
    """Maximum number of positions stored in the replay buffer."""

    min_buffer_size: int = 2_000
    """Minimum buffer size before training begins."""

    games_per_generation: int = 100
    """Number of self-play games generated per training generation."""

    training_steps_per_generation: int = 200
    """Number of gradient update steps per training generation."""

    checkpoint_interval: int = 100
    """Save a checkpoint every N generations."""

    use_amp: Optional[bool] = None
    """Use automatic mixed precision. None = auto-detect GPU."""

    value_loss_weight: float = 1.0
    """Weight of the value loss component."""

    policy_loss_weight: float = 1.0
    """Weight of the policy loss component."""

    cpu_pin: Optional[str] = None
    """CPU core pinning specification ('auto', '0-3', '0,1,2,3', None)."""

    verbose: bool = True
    """Whether to display real-time training dashboard."""


@dataclass
class EvaluationConfig:
    """Model evaluation and promotion configuration."""

    num_games: int = 40
    """Number of games in an evaluation match."""

    promotion_threshold: float = 0.55
    """Win rate required for the challenger to be promoted."""

    depth_per_move: int = 15
    """MCTS search depth per move during evaluation games."""

    simulations_per_move: int = 200
    """MCTS simulations per move during evaluation games."""

    stockfish_path: Optional[str] = None
    """Path to Stockfish binary for benchmarking. None = search PATH."""

    stockfish_elo: int = 1500
    """Stockfish Elo limit for benchmarking matches."""

    stockfish_time_limit: float = 0.1
    """Time limit per move for Stockfish (seconds)."""

    stockfish_num_games: int = 20
    """Number of games to play against Stockfish for Elo estimation."""


@dataclass
class MentorConfig:
    """Stockfish mentor training configuration."""

    enabled: bool = False
    """Whether Stockfish mentorship is active."""

    stockfish_path: Optional[str] = None
    """Path to Stockfish binary. None = search PATH."""

    positions_per_generation: int = 50
    """Number of positions to generate for mentor training per generation."""

    initial_mentor_ratio: float = 0.3
    """Fraction of training data from mentor at the start of training."""

    final_mentor_ratio: float = 0.05
    """Fraction of training data from mentor after decay is complete."""

    decay_generations: int = 500
    """Number of generations over which mentor ratio decays."""

    analysis_depth: int = 20
    """Stockfish analysis depth for mentor evaluations."""

    analysis_time_limit: float = 0.5
    """Maximum time per position for Stockfish analysis (seconds)."""

    threads: int = field(default_factory=lambda: max(1, os.cpu_count() or 1))
    """Number of CPU threads for Stockfish mentor engine."""

    def get_mentor_ratio(self, generation: int) -> float:
        """Calculate the current mentor data ratio based on decay schedule.

        The ratio decreases linearly from initial_mentor_ratio to
        final_mentor_ratio over decay_generations.
        """
        if not self.enabled:
            return 0.0
        if generation >= self.decay_generations:
            return self.final_mentor_ratio
        progress = generation / self.decay_generations
        return self.initial_mentor_ratio - progress * (
            self.initial_mentor_ratio - self.final_mentor_ratio
        )


@dataclass
class DifficultyConfig:
    """Difficulty level configuration for degraded play."""

    skill_level: int = 20
    """Skill level from 0 (weakest) to 20 (full strength)."""

    def get_temperature_scale(self) -> float:
        """Get temperature multiplier based on skill level.

        Lower skill levels increase temperature, making play more random.
        """
        if self.skill_level >= 20:
            return 1.0
        # Exponential scaling: level 0 -> temp ~5.0, level 10 -> ~2.0, level 20 -> 1.0
        return 1.0 + 4.0 * ((20 - self.skill_level) / 20) ** 1.5

    def get_depth_fraction(self) -> float:
        """Get fraction of full search depth to use at this skill level.

        Lower skill levels use shallower depth.
        """
        if self.skill_level >= 20:
            return 1.0
        return 0.1 + 0.9 * (self.skill_level / 20)

    def get_simulation_fraction(self) -> float:
        """Get fraction of full simulations to use at this skill level (alias for depth fraction)."""
        return self.get_depth_fraction()

    def get_random_move_probability(self) -> float:
        """Get probability of playing a random legal move.

        Only active at very low skill levels to add obvious blunders.
        """
        if self.skill_level >= 10:
            return 0.0
        # Level 0 -> 20% random, level 5 -> 5%, level 10 -> 0%
        return 0.2 * ((10 - self.skill_level) / 10) ** 2


@dataclass
class DistributedConfig:
    """Placeholder configuration for future distributed training."""

    enabled: bool = False
    """Whether distributed training is active."""

    backend: str = "gloo"
    """PyTorch distributed backend: 'gloo' (CPU), 'nccl' (GPU)."""

    world_size: int = 1
    """Total number of processes in the distributed group."""

    rank: int = 0
    """Rank of the current process."""

    master_addr: str = "localhost"
    """Address of the master node."""

    master_port: int = 29500
    """Port of the master node."""


@dataclass
class WillowChessConfig:
    """Top-level configuration combining all component configurations."""

    model: ModelConfig = field(default_factory=ModelConfig)
    mcts: MCTSConfig = field(default_factory=MCTSConfig)
    self_play: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    mentor: MentorConfig = field(default_factory=MentorConfig)
    difficulty: DifficultyConfig = field(default_factory=DifficultyConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)

    # Paths
    checkpoint_dir: str = "models"
    """Directory for model checkpoints."""

    replay_buffer_dir: str = field(default_factory=lambda: str(get_data_dir() / "replay_buffer"))
    """Directory for replay buffer persistence."""

    human_games_dir: str = field(default_factory=lambda: str(get_data_dir() / "human_games"))
    """Directory for saved human games (PGN files)."""

    log_dir: str = "logs"
    """Directory for training logs."""

    def to_dict(self) -> dict[str, Any]:
        """Serialise the entire configuration to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WillowChessConfig:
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
            checkpoint_dir=data.get("checkpoint_dir", "models"),
            replay_buffer_dir=data.get("replay_buffer_dir", str(get_data_dir() / "replay_buffer")),
            human_games_dir=data.get("human_games_dir", str(get_data_dir() / "human_games")),
            log_dir=data.get("log_dir", "logs"),
        )

    def save(self, path: str | Path) -> None:
        """Save configuration to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> WillowChessConfig:
        """Load configuration from a JSON file."""
        with open(path) as f:
            data = json.load(f)
        return cls.from_dict(data)
