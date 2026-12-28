"""Heterogeneous Finite Group neural Bodies (R-2 / W6)."""

from ghost.bodies.group.gru import GroupGRUBody
from ghost.bodies.group.pair_cnn import GroupPairCNNBody
from ghost.bodies.group.transformer import GroupTransformerBody

__all__ = [
    "GroupGRUBody",
    "GroupPairCNNBody",
    "GroupTransformerBody",
]
