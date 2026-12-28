"""Body abstractions and heterogeneous Phase 1 Bodies for Project Ghost.

Uses PEP 562 lazy imports for PyTorch-backed Bodies so that importing
``ghost.bodies.base`` (e.g., in core contract tests) never requires ``torch``.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from ghost.bodies.base import BaseBody

if TYPE_CHECKING:
    from ghost.bodies.dyck import (
        DyckGRUBody,
        DyckPairCNNBody,
        DyckTransformerBody,
    )
    from ghost.bodies.group import (
        GroupGRUBody,
        GroupPairCNNBody,
        GroupTransformerBody,
    )
    from ghost.bodies.history_seq import HistorySeqBody
    from ghost.bodies.numeric_mlp import NumericMLPBody
    from ghost.bodies.registry import (
        compute_mse,
        compute_r2,
        compute_regression_metrics,
        load_body_registry_entry,
        save_body_registry_entry,
    )
    from ghost.bodies.modular import (
        ModBinaryMLPBody,
        ModOneHotMLPBody,
        ModTransformerBody,
    )
    from ghost.bodies.vision_cnn import VisionCNNBody

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "NumericMLPBody": ("ghost.bodies.numeric_mlp", "NumericMLPBody"),
    "VisionCNNBody": ("ghost.bodies.vision_cnn", "VisionCNNBody"),
    "HistorySeqBody": ("ghost.bodies.history_seq", "HistorySeqBody"),
    "ModTransformerBody": ("ghost.bodies.modular.transformer", "ModTransformerBody"),
    "ModOneHotMLPBody": ("ghost.bodies.modular.onehot_mlp", "ModOneHotMLPBody"),
    "ModBinaryMLPBody": ("ghost.bodies.modular.binary_mlp", "ModBinaryMLPBody"),
    "DyckTransformerBody": ("ghost.bodies.dyck.transformer", "DyckTransformerBody"),
    "DyckGRUBody": ("ghost.bodies.dyck.gru", "DyckGRUBody"),
    "DyckPairCNNBody": ("ghost.bodies.dyck.pair_cnn", "DyckPairCNNBody"),
    "GroupTransformerBody": ("ghost.bodies.group.transformer", "GroupTransformerBody"),
    "GroupGRUBody": ("ghost.bodies.group.gru", "GroupGRUBody"),
    "GroupPairCNNBody": ("ghost.bodies.group.pair_cnn", "GroupPairCNNBody"),
    "save_body_registry_entry": ("ghost.bodies.registry", "save_body_registry_entry"),
    "load_body_registry_entry": ("ghost.bodies.registry", "load_body_registry_entry"),
    "compute_mse": ("ghost.bodies.registry", "compute_mse"),
    "compute_r2": ("ghost.bodies.registry", "compute_r2"),
    "compute_regression_metrics": ("ghost.bodies.registry", "compute_regression_metrics"),
}

__all__ = [
    "BaseBody",
    "NumericMLPBody",
    "VisionCNNBody",
    "HistorySeqBody",
    "ModTransformerBody",
    "ModOneHotMLPBody",
    "ModBinaryMLPBody",
    "DyckTransformerBody",
    "DyckGRUBody",
    "DyckPairCNNBody",
    "GroupTransformerBody",
    "GroupGRUBody",
    "GroupPairCNNBody",
    "save_body_registry_entry",
    "load_body_registry_entry",
    "compute_mse",
    "compute_r2",
    "compute_regression_metrics",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
