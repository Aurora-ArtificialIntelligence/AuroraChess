"""Canonical schema identifiers shared by AuroraChess persistence boundaries."""

from __future__ import annotations

BOARD_SCHEMA_ID = "aurora.rules.v1"
ARCHITECTURE_ID = "aurora_spatial_transformer.v2.control"
POSITION_ENCODING_ID = "aurora.tokens.v3.control"
LEGACY_POSITION_ENCODING_ID = "aurora.planes.v1"
ACTION_CODEC_ID = "aurora.az73.v1"
VALUE_SEMANTICS_ID = "side_to_move_outcome.v1"
LEGACY_VALUE_SEMANTICS_ID = "side_to_move_centipawns.v1"
CHECKPOINT_SCHEMA_VERSION = 3
REPLAY_SCHEMA_VERSION = 4
CONFIG_SCHEMA_VERSION = 3

__all__ = [
	"ACTION_CODEC_ID",
	"ARCHITECTURE_ID",
	"BOARD_SCHEMA_ID",
	"CHECKPOINT_SCHEMA_VERSION",
	"CONFIG_SCHEMA_VERSION",
	"LEGACY_POSITION_ENCODING_ID",
	"LEGACY_VALUE_SEMANTICS_ID",
	"POSITION_ENCODING_ID",
	"REPLAY_SCHEMA_VERSION",
	"VALUE_SEMANTICS_ID",
]
