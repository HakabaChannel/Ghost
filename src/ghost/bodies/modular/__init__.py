"""Heterogeneous Phase 4 Bodies for ModularArithWorld (M8A-2)."""

from __future__ import annotations

from ghost.bodies.modular.binary_mlp import ModBinaryMLPBody
from ghost.bodies.modular.common import (
    compute_weight_l2_norm,
    evaluate_classifier,
    train_modular_classifier,
    validate_class_targets,
)
from ghost.bodies.modular.onehot_mlp import ModOneHotMLPBody
from ghost.bodies.modular.transformer import ModTransformerBody

__all__ = [
    "ModTransformerBody",
    "ModOneHotMLPBody",
    "ModBinaryMLPBody",
    "validate_class_targets",
    "evaluate_classifier",
    "train_modular_classifier",
    "compute_weight_l2_norm",
]
