"""Discrete finite-group modular arithmetic World package for Project Ghost."""

from ghost.worlds.modular.algebra import (
    SUPPORTED_OPERATIONS,
    build_modular_knn,
    compute_modular_target,
    cyclic_distance_1d,
    decode_pair_ids,
    encode_pair_ids,
    is_prime,
    target_circle_distance_matrix,
    torus_distance_matrix,
    validate_operation,
    validate_prime_modulus,
)
from ghost.worlds.modular.renderer import (
    binary_bit_width,
    decode_binary_view,
    render_binary_view,
    render_onehot_view,
    render_token_view,
)
from ghost.worlds.modular.world import ModularArithWorld

__all__ = [
    "SUPPORTED_OPERATIONS",
    "ModularArithWorld",
    "binary_bit_width",
    "build_modular_knn",
    "compute_modular_target",
    "cyclic_distance_1d",
    "decode_binary_view",
    "decode_pair_ids",
    "encode_pair_ids",
    "is_prime",
    "render_binary_view",
    "render_onehot_view",
    "render_token_view",
    "target_circle_distance_matrix",
    "torus_distance_matrix",
    "validate_operation",
    "validate_prime_modulus",
]
