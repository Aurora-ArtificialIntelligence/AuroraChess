"""Central registry and storage resolution for AuroraChess variants."""

from __future__ import annotations
import random
from aurorachess import rules as chess
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

# -------------------------------------------------------------------------
# Variant Definition and Registry
# -------------------------------------------------------------------------

BoardFactory = Callable[[], chess.Board]

@dataclass(frozen=True)
class VariantDefinition:
	"""Describes one built-in variant and its model requirements."""

	name: str
	display_name: str
	aliases: tuple[str, ...]
	board_factory: BoardFactory
	training_weight: float
	input_planes: int = 20
	policy_size: int = 4672
	stockfish_supported: bool = False
	fairy_stockfish_variant: str | None = None
	has_pockets: bool = False
	has_check_counters: bool = False
	has_king_promotions: bool = False

	def create_board(self) -> chess.Board:
		"""Create a legal initial board for this variant."""
		return self.board_factory()

def _create_chess960_board() -> chess.Board:
	"""Create one of the 960 legal Fischer Random initial positions."""
	board = chess.Board(None, chess960=True)
	board.set_chess960_pos(random.randrange(960))
	return board

VARIANTS: tuple[VariantDefinition, ...] = (
	VariantDefinition("standard", "Standard", ("chess", "classical"), chess.Board, 64.0, stockfish_supported=True),
	VariantDefinition("chess960", "Chess960", ("chess-960", "fischer-random", "fischer random", "frc", "960"), _create_chess960_board, 16.0, stockfish_supported=True),
	VariantDefinition("antichess", "Antichess", ("anti-chess", "anti chess", "anti", "giveaway"), chess.variant.AntichessBoard, 8.0, policy_size=4864, fairy_stockfish_variant="antichess", has_king_promotions=True),
	VariantDefinition("atomic", "Atomic", ("atomic-chess", "atomic chess", "atom"), chess.variant.AtomicBoard, 4.0, fairy_stockfish_variant="atomic"),
	VariantDefinition("crazyhouse", "Crazyhouse", ("crazy-house", "crazy house", "zh"), chess.variant.CrazyhouseBoard, 2.0, input_planes=32, policy_size=4992, fairy_stockfish_variant="crazyhouse", has_pockets=True),
	VariantDefinition("three-check", "Three-Check", ("threecheck", "three check", "3check", "3-check", "3 check"), chess.variant.ThreeCheckBoard, 1.5, input_planes=22, fairy_stockfish_variant="3check", has_check_counters=True),
	VariantDefinition("king-of-the-hill", "King of the Hill", ("kingofthehill", "king of the hill", "koth"), chess.variant.KingOfTheHillBoard, 1.0, fairy_stockfish_variant="kingofthehill"),
	VariantDefinition("racing-kings", "Racing Kings", ("racingkings", "racing kings", "racing", "race"), chess.variant.RacingKingsBoard, 0.5, fairy_stockfish_variant="racingkings"),
)

_BY_NAME = {variant.name: variant for variant in VARIANTS}
_ALIASES = {
	alias.lower(): variant
	for variant in VARIANTS
	for alias in (variant.name, variant.display_name, *variant.aliases)
}

def get_variant(name: str | None = None) -> VariantDefinition:
	"""Resolve a built-in variant's canonical name or accepted alias."""
	key = (name or "standard").strip().lower()
	variant = _ALIASES.get(key)
	if variant is None:
		from aurorachess.errors import ConfigError
		raise ConfigError(
			message=f"Unsupported AuroraChess variant '{name}'.",
			code="ERR-CFG-006",
			details=f"Supported variants are: {', '.join(variant.name for variant in VARIANTS)}.",
			context={"variant": name},
			resolution="Use a supported canonical variant name or one of its registered aliases.",
		)
	return variant

def built_in_variants() -> tuple[VariantDefinition, ...]:
	"""Return built-in variants in all-training priority order."""
	return VARIANTS

def choose_training_variant(weights: Mapping[str, float] | None = None, *, rng: random.Random | None = None) -> VariantDefinition:
	"""Select a built-in variant using central or configured training weights."""
	variants = built_in_variants()
	resolved_weights = [float((weights or {}).get(variant.name, variant.training_weight)) for variant in variants]
	if any(weight < 0 for weight in resolved_weights) or not any(resolved_weights):
		from aurorachess.errors import ConfigError
		raise ConfigError(
			message="Variant training weights must contain at least one positive value.",
			code="ERR-CFG-006",
			details=f"Received weights: {dict(weights or {})}.",
			context={"weights": dict(weights or {})},
			resolution="Set non-negative weights and leave at least one built-in variant above zero.",
		)
	return (rng or random).choices(variants, weights=resolved_weights, k=1)[0]

# -------------------------------------------------------------------------
# Model Storage Resolution
# -------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelLocation:
	"""Resolved model directory, including whether it is a user custom model."""

	name: str
	path: Path
	is_custom: bool
	variant: VariantDefinition | None

	@property
	def best_checkpoint(self) -> Path:
		"""Return the conventional promoted checkpoint path."""
		return self.path / "best.pt"

class ModelStore:
	"""Resolves isolated standard, built-in variant, and custom model directories."""

	def __init__(self, root: str | Path | None = None) -> None:
		"""Initialise storage rooted at the supplied or default models directory."""
		self.root = Path(root).expanduser() if root is not None else Path.home() / "AuroraChess" / "models"

	def resolve(self, name: str | None = None, create: bool = False) -> ModelLocation:
		"""Resolve built-ins first, then an existing or newly requested custom model."""
		requested = (name or "standard").strip()
		variant = _ALIASES.get(requested.lower())
		if variant is None:
			if not requested or requested in {".", ".."} or Path(requested).name != requested or "\\" in requested:
				from aurorachess.errors import ConfigError
				raise ConfigError(
					message=f"Invalid custom model name '{name}'.",
					code="ERR-CFG-006",
					details="Custom model names must be a single directory name without path separators.",
					context={"name": name},
					resolution="Use a simple model name such as 'practice' or 'opening-lab'.",
				)
			custom_path = self.root / "custom" / requested
			if not create and not custom_path.is_dir():
				get_variant(requested)
			if create:
				custom_path.mkdir(parents=True, exist_ok=True)
			return ModelLocation(requested, custom_path, True, None)
		path = self.root / "standard" if variant.name == "standard" else self.root / "variants" / variant.name
		if create:
			path.mkdir(parents=True, exist_ok=True)
		return ModelLocation(variant.name, path, False, variant)

	def initialise_layout(self) -> None:
		"""Create the documented built-in and custom model directory tree."""
		for variant in built_in_variants():
			self.resolve(variant.name, create=True)
		(self.root / "custom").mkdir(parents=True, exist_ok=True)

def model_directories(root: str | Path | None = None) -> Iterable[Path]:
	"""Yield all documented built-in model directories in registry order."""
	store = ModelStore(root)
	return tuple(store.resolve(variant.name).path for variant in built_in_variants())
