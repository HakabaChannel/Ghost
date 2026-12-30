"""Action-typed cellular sheaf commutator probe with action-label permutation null.

Wraps ``ghost.core.sheaf.build_action_typed_transition_sheaf`` with strict
``edge_coverage == 1.0`` enforcement (Track G audit rule P-3) and calibrated
action-label permutation null testing.

INV-1 Strict Layer Isolation:
Only Python standard library, ``numpy``, and ``ghost.core`` are imported here.
ZERO bare ``assert`` statements.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ghost.core.sheaf import build_action_typed_transition_sheaf

_EPS: float = 1e-12
_RATIO_FLOOR: float = 1e-6
_DEGENERATE_Z_CAP: float = 1e6


def _validate_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string (got {value!r}).")
    return value


def _validate_int_min(value: Any, name: str, *, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {min_value} (got {value!r}).")
    ival = int(value)
    if ival < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {ival}).")
    return ival


def _validate_seed(value: Any, name: str = "seed") -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (got {value!r}).")
    return int(value)


@dataclass(frozen=True)
class CommutatorResult:
    """Frozen output of ``evaluate_sheaf_commutator`` with action-label null calibration."""

    world_id: str
    stalk_dim: int
    n_actions: int
    n_base_states: int
    n_transitions: int
    edge_coverage: float
    commutator_norm: float
    null_mean: float
    null_std: float
    commutator_z: float
    commutator_ratio: float
    empirical_p: float
    n_action_nulls: int
    seed: int
    action_centered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "stalk_dim": int(self.stalk_dim),
            "n_actions": int(self.n_actions),
            "n_base_states": int(self.n_base_states),
            "n_transitions": int(self.n_transitions),
            "edge_coverage": float(self.edge_coverage),
            "commutator_norm": float(self.commutator_norm),
            "null_mean": float(self.null_mean),
            "null_std": float(self.null_std),
            "commutator_z": float(self.commutator_z),
            "commutator_ratio": float(self.commutator_ratio),
            "empirical_p": float(self.empirical_p),
            "n_action_nulls": int(self.n_action_nulls),
            "seed": int(self.seed),
            "action_centered": bool(self.action_centered),
        }


def compute_transition_edge_coverage(
    transitions: np.ndarray,
    n_actions: int,
    *,
    expected_src_indices: Sequence[int] | None = None,
) -> tuple[float, int]:
    """Compute exact ``(src, action)`` transition coverage fraction and base-state count."""
    arr = np.asarray(transitions)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 1:
        raise ValueError(
            f"transitions must have shape (E >= 1, 3), got {arr.shape}."
        )
    if not np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.bool_):
        raise ValueError(f"transitions must have integer dtype (got {arr.dtype}).")
    n_act = _validate_int_min(n_actions, "n_actions", min_value=2)

    if expected_src_indices is not None:
        if isinstance(expected_src_indices, (str, bytes)):
            raise ValueError("expected_src_indices must be a sequence of integers.")
        src_list = [int(s) for s in expected_src_indices]
        src_set = set(src_list)
        if len(src_set) == 0:
            raise ValueError("expected_src_indices must be non-empty.")
    else:
        src_set = {int(s) for s in arr[:, 0].tolist()}

    expected_pairs = len(src_set) * n_act
    observed_pairs = {
        (int(u), int(a))
        for u, a in zip(arr[:, 0].tolist(), arr[:, 1].tolist())
        if int(u) in src_set and 0 <= int(a) < n_act
    }
    coverage = float(len(observed_pairs) / expected_pairs) if expected_pairs > 0 else 0.0
    return coverage, len(src_set)


def _prepare_state_features_for_stalk(
    state_features: np.ndarray,
    stalk_dim: int,
) -> np.ndarray:
    """Guard ``N < stalk_dim < D`` against economy-SVD column truncation in frozen sheaf builder.

    When ``N < stalk_dim < D``, project centered features isometrically onto their
    exact ``N``-dimensional SVD subspace (shape ``(N, N)``) with deterministic column
    signs so ``ghost.core.sheaf.build_transition_state_basis`` cleanly zero-pads
    into ``(N, stalk_dim)`` instead of slicing ``u[:, :stalk_dim]`` of width ``N``.
    """
    n_nodes, dim = state_features.shape
    if not (dim > stalk_dim and n_nodes < stalk_dim):
        return state_features

    centered = state_features - np.mean(state_features, axis=0, keepdims=True)
    scale = float(np.max(np.abs(centered)))
    if not math.isfinite(scale) or scale <= _EPS:
        return np.zeros((n_nodes, n_nodes), dtype=np.float64)

    u, s, _ = np.linalg.svd(centered / scale, full_matrices=False)
    max_idx = np.argmax(np.abs(u), axis=0)
    cols = np.arange(u.shape[1])
    signs = np.where(u[max_idx, cols] < 0.0, -1.0, 1.0)
    u_fixed = u * signs[None, :]
    return (u_fixed * (s * scale)[None, :]).astype(np.float64, copy=False)


def evaluate_sheaf_commutator(
    world_id: str,
    anchor_ids: np.ndarray,
    transitions: np.ndarray,
    action_labels: Sequence[str],
    state_features: np.ndarray,
    *,
    stalk_dim: int = 16,
    n_action_nulls: int = 25,
    seed: int = 0,
    expected_src_indices: Sequence[int] | None = None,
    center_per_action: bool = True,
) -> CommutatorResult:
    """Measure non-commutativity ``||Q_a Q_b - Q_b Q_a||_F`` and action-label permutation null.

    Enforces ``edge_coverage == 1.0`` before building ``ActionTypedGhostSheaf`` so
    Procrustes null-complement completion cannot fabricate pseudo-non-commutativity
    on commutative state-tracking tasks.

    When ``center_per_action=True`` and the ``src`` node set plus each per-action
    ``dst_a`` node set are pairwise disjoint (star-block transition layout), each
    group is mean-centered separately to remove constant action-token lexical
    offsets ``c_0, c_a`` prior to SVD projection and Procrustes estimation.
    """
    wid = _validate_non_empty_str(world_id, "world_id")
    d = _validate_int_min(stalk_dim, "stalk_dim", min_value=2)
    n_nulls = _validate_int_min(n_action_nulls, "n_action_nulls", min_value=1)
    seed_val = _validate_seed(seed, "seed")
    if not isinstance(center_per_action, bool):
        raise ValueError(f"center_per_action must be a bool (got {center_per_action!r}).")

    if isinstance(action_labels, (str, bytes)) or not isinstance(action_labels, Sequence):
        raise ValueError("action_labels must be a sequence of at least 2 unique strings.")
    labels = tuple(
        _validate_non_empty_str(lbl, f"action_labels[{i}]")
        for i, lbl in enumerate(action_labels)
    )
    if len(labels) < 2:
        raise ValueError(
            f"Commutator requires at least 2 actions (got {len(labels)})."
        )
    if len(set(labels)) != len(labels):
        raise ValueError("action_labels must not contain duplicate entries.")

    trans = np.asarray(transitions)
    if not np.issubdtype(trans.dtype, np.integer) or np.issubdtype(trans.dtype, np.bool_):
        raise ValueError(f"transitions must have integer dtype (got {trans.dtype}).")
    if trans.ndim != 2 or trans.shape[1] != 3 or trans.shape[0] < 1:
        raise ValueError(f"transitions must have shape (E >= 1, 3), got {trans.shape}.")
    trans_i64 = np.asarray(trans, dtype=np.int64)

    coverage, n_base = compute_transition_edge_coverage(
        trans_i64,
        len(labels),
        expected_src_indices=expected_src_indices,
    )
    if coverage < 1.0:
        raise ValueError(
            f"Transition edge_coverage must equal 1.0 before building ActionTypedGhostSheaf "
            f"(got {coverage:.6f} across {n_base} base states x {len(labels)} actions)."
        )
    expected_n_trans = n_base * len(labels)
    if int(trans_i64.shape[0]) != expected_n_trans:
        raise ValueError(
            f"transitions must cover every (src, action) pair exactly once without duplicates "
            f"or unexpected rows (got {int(trans_i64.shape[0])} rows for {n_base} base states x "
            f"{len(labels)} actions = {expected_n_trans})."
        )
    if expected_src_indices is not None:
        expected_src_set = {int(s) for s in expected_src_indices}
        unexpected_src = {int(u) for u in trans_i64[:, 0].tolist()} - expected_src_set
        if unexpected_src:
            raise ValueError(
                f"transitions contain unexpected src indices outside expected_src_indices: "
                f"{sorted(unexpected_src)[:5]}."
            )

    feat = np.asarray(state_features)
    if np.issubdtype(feat.dtype, np.bool_) or not (
        np.issubdtype(feat.dtype, np.integer) or np.issubdtype(feat.dtype, np.floating)
    ):
        raise ValueError(f"state_features must have real numeric dtype (got {feat.dtype}).")
    feat_f64 = np.asarray(feat, dtype=np.float64)
    if feat_f64.ndim != 2 or not bool(np.all(np.isfinite(feat_f64))):
        raise ValueError("state_features must be a finite 2D array (N, D).")

    action_centered = False
    if center_per_action:
        src_nodes = sorted({int(u) for u in trans_i64[:, 0].tolist()})
        group_sets: list[set[int]] = [set(src_nodes)]
        group_lists: list[list[int]] = [src_nodes]
        for a in range(len(labels)):
            dst_a = sorted({int(v) for v in trans_i64[trans_i64[:, 1] == a, 2].tolist()})
            group_sets.append(set(dst_a))
            group_lists.append(dst_a)

        total_members = sum(len(gs) for gs in group_sets)
        union_members = set().union(*group_sets)
        if total_members == len(union_members) and all(len(gl) >= 2 for gl in group_lists):
            feat_centered = feat_f64.copy()
            for gl in group_lists:
                idx_arr = np.asarray(gl, dtype=np.int64)
                feat_centered[idx_arr] -= np.mean(feat_centered[idx_arr], axis=0, keepdims=True)
            if len(union_members) < feat_centered.shape[0]:
                other_idx = np.asarray(
                    [i for i in range(feat_centered.shape[0]) if i not in union_members],
                    dtype=np.int64,
                )
                feat_centered[other_idx] -= np.mean(feat_centered[other_idx], axis=0, keepdims=True)
            feat_f64 = feat_centered
            action_centered = True

    feat_sheaf = _prepare_state_features_for_stalk(feat_f64, d)

    observed_sheaf = build_action_typed_transition_sheaf(
        world_id=wid,
        anchor_ids=anchor_ids,
        transitions=trans_i64,
        action_labels=labels,
        stalk_dim=d,
        transport_kind="orthogonal",
        state_features=feat_sheaf,
        seed=seed_val,
    )
    obs_norm = float(observed_sheaf.commutator_norm())

    rng = np.random.default_rng(seed_val)
    null_norms = np.empty(n_nulls, dtype=np.float64)
    for idx in range(n_nulls):
        perm_trans = trans_i64.copy()
        perm_trans[:, 1] = rng.permutation(trans_i64[:, 1])
        null_sheaf = build_action_typed_transition_sheaf(
            world_id=f"{wid}_null_{idx}",
            anchor_ids=anchor_ids,
            transitions=perm_trans,
            action_labels=labels,
            stalk_dim=d,
            transport_kind="orthogonal",
            state_features=feat_sheaf,
            seed=seed_val + 1 + idx,
        )
        null_norms[idx] = float(null_sheaf.commutator_norm())

    null_mean = float(np.mean(null_norms))
    null_std = float(np.std(null_norms, ddof=1)) if n_nulls >= 2 else 0.0

    diff = obs_norm - null_mean
    if null_std > _EPS:
        comm_z = float(diff / null_std)
    elif abs(diff) <= _EPS:
        comm_z = 0.0
    else:
        comm_z = float(math.copysign(_DEGENERATE_Z_CAP, diff))

    comm_ratio = float(obs_norm / max(null_mean, _RATIO_FLOOR))
    n_ge = int(np.count_nonzero(null_norms >= obs_norm))
    empirical_p = float((1 + n_ge) / (n_nulls + 1))

    return CommutatorResult(
        world_id=wid,
        stalk_dim=d,
        n_actions=len(labels),
        n_base_states=n_base,
        n_transitions=int(trans_i64.shape[0]),
        edge_coverage=coverage,
        commutator_norm=obs_norm,
        null_mean=null_mean,
        null_std=null_std,
        commutator_z=comm_z,
        commutator_ratio=comm_ratio,
        empirical_p=empirical_p,
        n_action_nulls=n_nulls,
        seed=seed_val,
        action_centered=action_centered,
    )
