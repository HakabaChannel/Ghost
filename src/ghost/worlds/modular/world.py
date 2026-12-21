"""Discrete finite-group modular arithmetic World (Z_p) for Project Ghost Phase 4.

This module uses ONLY the Python standard library and ``numpy``.
"""

from __future__ import annotations

import math

import numpy as np

from ghost.core.types import AnchorSet, LocalChart, ObservationView
from ghost.worlds.base import BaseWorld
from ghost.worlds.modular.algebra import (
    build_modular_knn,
    compute_modular_target,
    decode_pair_ids,
    target_circle_distance_matrix,
    torus_distance_matrix,
    validate_operation,
    validate_prime_modulus,
)
from ghost.worlds.modular.renderer import (
    binary_bit_width,
    render_binary_view,
    render_onehot_view,
    render_token_view,
)


def _validate_int_range(
    value: object,
    name: str,
    *,
    min_value: int,
    max_value: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer in [{min_value}, {max_value}].")
    ival = int(value)
    if ival < min_value or ival > max_value:
        raise ValueError(
            f"{name} must be in [{min_value}, {max_value}] (got {ival})."
        )
    return ival


def _validate_seed(seed: object) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer.")
    return int(seed)


class ModularArithWorld(BaseWorld):
    """Phase 4 World: discrete modular arithmetic on ``Z_p x Z_p`` (prime ``p >= 5``).

    Provides three heterogeneous, non-leaking observation views per anchor:
    - ``"tokens"``: ``(N, 2)`` ``int64`` pair ``[a, b]``
    - ``"onehot"``: ``(N, 2 * p)`` ``float32`` concatenated ``[one_hot(a), one_hot(b)]``
    - ``"binary"``: ``(N, 2 * B)`` ``float32`` MSB-first ``[bits(a), bits(b)]``

    Provides two ground-truth local neighborhood charts:
    - ``ground_truth_chart`` (``layer_name="ground_truth_s1"``): cyclic circle
      distance ``d_S1(c_i, c_j)`` on the target residue ``c = f(a, b) mod p``.
    - ``torus_ground_truth_chart`` (``layer_name="ground_truth_t2"``): cyclic
      product-torus distance ``d_T2((a_i, b_i), (a_j, b_j))`` on the input pair.
    """

    def __init__(self, p: int = 59, operation: str = "add") -> None:
        self._p = validate_prime_modulus(p)
        self._operation = validate_operation(operation)
        self._world_id = f"modular_{self._operation}_p{self._p}_v1"

    @property
    def world_id(self) -> str:
        return self._world_id

    @property
    def p(self) -> int:
        return self._p

    @property
    def operation(self) -> str:
        return self._operation

    @property
    def n_total_pairs(self) -> int:
        return self._p * self._p

    @property
    def bit_width(self) -> int:
        return binary_bit_width(self._p)

    def _decode_anchors(self, anchors: AnchorSet) -> tuple[np.ndarray, np.ndarray]:
        if not isinstance(anchors, AnchorSet):
            raise ValueError("anchors must be an AnchorSet instance.")
        if anchors.world_id != self._world_id:
            raise ValueError(
                f"AnchorSet world_id mismatch: expected {self._world_id!r}, "
                f"got {anchors.world_id!r}."
            )
        return decode_pair_ids(anchors.anchor_ids, self._p)

    def sample_anchors(self, n: int, seed: int) -> AnchorSet:
        """Deterministically sample ``n`` unique pairs without replacement from ``Z_p x Z_p``."""
        total = self.n_total_pairs
        n_val = _validate_int_range(n, "n", min_value=1, max_value=total)
        seed_val = _validate_seed(seed)

        rng = np.random.default_rng(seed_val)
        chosen = rng.choice(total, size=n_val, replace=False)
        anchor_ids = np.sort(chosen).astype(np.int64, copy=False)

        return AnchorSet(
            world_id=self._world_id,
            anchor_ids=anchor_ids,
            metadata={
                "p": self._p,
                "operation": self._operation,
                "seed": seed_val,
                "split": "sample",
            },
        )

    def sample_split_anchors(
        self,
        train_fraction: float,
        seed: int,
    ) -> tuple[AnchorSet, AnchorSet]:
        """Deterministically partition all ``p^2`` pairs into disjoint train and val AnchorSets."""
        if isinstance(train_fraction, bool) or not isinstance(
            train_fraction, (int, float, np.integer, np.floating)
        ):
            raise ValueError("train_fraction must be a finite float strictly between 0.0 and 1.0.")
        frac = float(train_fraction)
        if not math.isfinite(frac) or frac <= 0.0 or frac >= 1.0:
            raise ValueError(
                f"train_fraction must satisfy 0.0 < train_fraction < 1.0 (got {train_fraction!r})."
            )
        seed_val = _validate_seed(seed)

        total = self.n_total_pairs
        n_train = int(round(total * frac))
        if n_train < 1 or n_train >= total:
            raise ValueError(
                f"train_fraction={frac} yields invalid split sizes "
                f"(n_train={n_train}, n_val={total - n_train}); both splits need >= 1 pair."
            )

        rng = np.random.default_rng(seed_val)
        perm = rng.permutation(total).astype(np.int64, copy=False)
        train_ids = np.sort(perm[:n_train])
        val_ids = np.sort(perm[n_train:])

        train_anchors = AnchorSet(
            world_id=self._world_id,
            anchor_ids=train_ids,
            metadata={
                "p": self._p,
                "operation": self._operation,
                "seed": seed_val,
                "split": "train",
                "train_fraction": frac,
            },
        )
        val_anchors = AnchorSet(
            world_id=self._world_id,
            anchor_ids=val_ids,
            metadata={
                "p": self._p,
                "operation": self._operation,
                "seed": seed_val,
                "split": "val",
                "train_fraction": frac,
            },
        )
        return train_anchors, val_anchors

    def subsample_anchors(
        self,
        anchors: AnchorSet,
        n: int,
        seed: int,
    ) -> AnchorSet:
        """Deterministically subsample ``n`` unique anchors without replacement from ``anchors``."""
        self._decode_anchors(anchors)
        n_val = _validate_int_range(n, "n", min_value=1, max_value=anchors.n_anchors)
        seed_val = _validate_seed(seed)

        rng = np.random.default_rng(seed_val)
        chosen_idx = rng.choice(anchors.n_anchors, size=n_val, replace=False)
        sub_ids = np.sort(anchors.anchor_ids[chosen_idx]).astype(np.int64, copy=False)

        return AnchorSet(
            world_id=self._world_id,
            anchor_ids=sub_ids,
            metadata={
                "p": self._p,
                "operation": self._operation,
                "seed": seed_val,
                "split": "subsample",
            },
        )

    def targets_for_anchors(self, anchors: AnchorSet) -> np.ndarray:
        """Return exact target residue classes ``c in [0, p)`` of shape ``(N,)``, ``int64``."""
        a, b = self._decode_anchors(anchors)
        return compute_modular_target(a, b, self._p, operation=self._operation)

    def render_views(self, anchors: AnchorSet) -> dict[str, ObservationView]:
        """Render non-leaking ``tokens``, ``onehot``, and ``binary`` views aligned to ``anchors``."""
        a, b = self._decode_anchors(anchors)

        tokens_view = ObservationView(
            view_name="tokens",
            modality="tokens",
            anchor_ids=anchors.anchor_ids,
            data=render_token_view(a, b, self._p),
        )
        onehot_view = ObservationView(
            view_name="onehot",
            modality="onehot",
            anchor_ids=anchors.anchor_ids,
            data=render_onehot_view(a, b, self._p),
        )
        binary_view = ObservationView(
            view_name="binary",
            modality="binary",
            anchor_ids=anchors.anchor_ids,
            data=render_binary_view(a, b, self._p),
        )
        return {
            "tokens": tokens_view,
            "onehot": onehot_view,
            "binary": binary_view,
        }

    def ground_truth_chart(self, anchors: AnchorSet, k: int) -> LocalChart:
        """Construct the primary target-circle ``S^1`` ground-truth k-NN ``LocalChart``."""
        a, b = self._decode_anchors(anchors)
        primary_dist = target_circle_distance_matrix(
            a, b, self._p, operation=self._operation
        )
        tiebreak_dist = torus_distance_matrix(a, b, self._p)
        neighbors, weights = build_modular_knn(
            primary_dist,
            tiebreak_dist,
            p=self._p,
            k=k,
        )
        return LocalChart(
            source_id=self._world_id,
            layer_name="ground_truth_s1",
            anchor_ids=anchors.anchor_ids,
            k=int(k),
            neighbors=neighbors,
            weights=weights,
        )

    def torus_ground_truth_chart(self, anchors: AnchorSet, k: int) -> LocalChart:
        """Construct the diagnostic input-torus ``T^2`` ground-truth k-NN ``LocalChart``."""
        a, b = self._decode_anchors(anchors)
        torus_dist = torus_distance_matrix(a, b, self._p)
        neighbors, weights = build_modular_knn(
            torus_dist,
            None,
            p=self._p,
            k=k,
        )
        return LocalChart(
            source_id=self._world_id,
            layer_name="ground_truth_t2",
            anchor_ids=anchors.anchor_ids,
            k=int(k),
            neighbors=neighbors,
            weights=weights,
        )
