from __future__ import annotations
"""Lazy public inference API without eager model or protocol initialisation."""

from importlib import import_module
from typing import Any

_EXPORTS = {
	"BatchTelemetry": ("aurorachess.inference.protocol", "BatchTelemetry"),
	"BatcherTelemetry": ("aurorachess.inference.protocol", "BatcherTelemetry"),
	"ClockState": ("aurorachess.inference.time_control", "ClockState"),
	"ConditionalPremove": ("aurorachess.inference.controller", "ConditionalPremove"),
	"ConditionalPremoveSession": ("aurorachess.inference.controller", "ConditionalPremoveSession"),
	"DynamicBatcher": ("aurorachess.inference.batcher", "DynamicBatcher"),
	"InferenceBatchKey": ("aurorachess.inference.protocol", "InferenceBatchKey"),
	"InferenceEngine": ("aurorachess.inference.engine", "InferenceEngine"),
	"InferenceHandle": ("aurorachess.inference.protocol", "InferenceHandle"),
	"InferenceRequest": ("aurorachess.inference.protocol", "InferenceRequest"),
	"InferenceResponse": ("aurorachess.inference.protocol", "InferenceResponse"),
	"PositionEvaluation": ("aurorachess.inference.engine", "PositionEvaluation"),
	"SearchLimits": ("aurorachess.inference.time_control", "SearchLimits"),
	"TimeBudget": ("aurorachess.inference.time_control", "TimeBudget"),
	"TimeManager": ("aurorachess.inference.time_control", "TimeManager"),
	"UCIEngine": ("aurorachess.inference.uci", "UCIEngine"),
}

def __getattr__(name: str) -> Any:
	"""Resolve documented inference symbols on first access."""
	target = _EXPORTS.get(name)
	if target is None:
		raise AttributeError(name)
	value = getattr(import_module(target[0]), target[1])
	globals()[name] = value
	return value

__all__ = sorted(_EXPORTS)
