"""Shared runtime utilities for device/bf16 precision guards and atomic checkpoints."""

from __future__ import annotations

from ghost.runtime.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    inspect_training_checkpoint,
    load_training_checkpoint,
    save_training_checkpoint,
)
from ghost.runtime.device import (
    ResolvedRuntime,
    RuntimePrecisionConfig,
    autocast_context,
    fp32_guard_context,
    is_bf16_supported,
    resolve_runtime,
    seed_runtime,
    to_fp32_cpu_numpy,
)

__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "ResolvedRuntime",
    "RuntimePrecisionConfig",
    "autocast_context",
    "fp32_guard_context",
    "inspect_training_checkpoint",
    "is_bf16_supported",
    "load_training_checkpoint",
    "resolve_runtime",
    "save_training_checkpoint",
    "seed_runtime",
    "to_fp32_cpu_numpy",
]
