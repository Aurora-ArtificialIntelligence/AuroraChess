"""Portable execution runtime for AuroraChess."""

from __future__ import annotations
from aurorachess.runtime.backend import (
	BackendKind,
	DeviceRequest,
	PrecisionMode,
	RuntimeContext,
	PrecisionPolicy,
	DeterminismPolicy,
	RuntimeCapabilities,
	apply_runtime_policy,
	parse_device_request,
	resolve_runtime_context,
)

__all__ = [
	"BackendKind",
	"DeviceRequest",
	"PrecisionMode",
	"RuntimeContext",
	"PrecisionPolicy",
	"DeterminismPolicy",
	"RuntimeCapabilities",
	"apply_runtime_policy",
	"parse_device_request",
	"resolve_runtime_context",
]
