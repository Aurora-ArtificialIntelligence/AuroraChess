from __future__ import annotations
"""AuroraChess-owned rules, notation, variants and UCI client API."""

from aurorachess.rules.core import *
from aurorachess.rules import pgn
from aurorachess.rules import variants
from aurorachess.rules import uci

variant = variants

__all__ = [name for name in globals() if not name.startswith("_")]
