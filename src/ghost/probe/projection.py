"""Domain-agnostic pure-NumPy Ghost projection & readout pilot engine (exp17b).

Evaluates four complementary empirical pillars on multi-body, multi-depth
representation shards without GPU training or domain/model hardcoding:
- Pillar 1: Leakage-free dual-kernel Ridge depth readout vs native outputs & Layer-0.
- Pillar 2: Pure-Ghost background readout (harmonic label propagation & Laplacian
  eigenmaps using ONLY graph adjacency, zero raw hidden vectors) + inductive control.
- Pillar 3: Cross-architecture Leave-One-Model-Out (LOMO) 0-backprop spectral
  projection ``(I + lambda L_LOMO)^{-1} H`` + inductive control.
- Pillar 4: Held-out action-typed cellular sheaf operator generalization
  (Procrustes ``Q_a`` fit strictly on train base states) and corruption collapse.

INV-1 Strict Layer Isolation:
Only Python standard library, ``numpy``, ``ghost.core``, ``ghost.eval``,
``ghost.genesis`` (``null_graphs``, ``ood_detector``), and ``ghost.probe`` are
imported here. ZERO bare ``assert`` statements; ZERO hardcoded model IDs,
scenario IDs, embedding dimensions, or run numbers.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ghost.core.consensus import extract_consensus_ghost
from ghost.core.knn import build_local_chart
from ghost.core.sheaf import build_action_typed_transition_sheaf
from ghost.core.types import EmbeddingBundle, GhostGraph, LocalChart
from ghost.genesis.null_graphs import make_rewired_null_ghost
from ghost.genesis.ood_detector import TwoAxisOODDetector
from ghost.probe.commutator import compute_transition_edge_coverage
from ghost.probe.layer_control import mask_layer0_edges
from ghost.probe.preprocess import (
    PREPROCESS_METHODS,
    ZERO_ROW_POLICIES,
    preprocess_embeddings,
)
from ghost.probe.scenarios import ScenarioSpec

PROJECTION_ANALYSIS_VERSION: str = "exp17b_projection_v1"

POOL_NAMES: tuple[str, ...] = (
    "primary_state_normal",
    "secondary_qa_normal",
    "anomaly_state_corrupt",
    "anomaly_qa_cf",
    "excluded_degenerate",
)

_EPS: float = 1e-12
_SCALE_EPS: float = 1e-15


# ---------------------------------------------------------------------------
# Strict Validation Helpers (Zero Bare Asserts)
# ---------------------------------------------------------------------------


def _validate_int_min(value: Any, name: str, *, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {min_value} (got {value!r}).")
    ival = int(value)
    if ival < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {ival}).")
    return ival


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_pos: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite real number (got {value!r}).")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r}).")
    if strict_pos and fval <= 0.0:
        raise ValueError(f"{name} must be > 0.0 (got {fval}).")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {fval}).")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {fval}).")
    return fval


def _validate_float_tuple(
    values: Any,
    name: str,
    *,
    strict_pos: bool = False,
    min_value: float | None = None,
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or len(values) == 0:
        raise ValueError(f"{name} must be a non-empty sequence of finite real numbers.")
    parsed = tuple(
        _validate_finite_float(
            v,
            f"{name}[{idx}]",
            min_value=min_value,
            strict_pos=strict_pos,
        )
        for idx, v in enumerate(values)
    )
    return parsed


def _safe_mean(values: Sequence[float]) -> float:
    if len(values) == 0:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Cannot average non-finite values.")
    return float(np.mean(arr))


def _safe_std(values: Sequence[float]) -> float:
    if len(values) == 0:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Cannot compute std of non-finite values.")
    return float(np.std(arr, ddof=0))


def _extract_embedding_array(
    raw: Any,
    *,
    expected_n: int,
    anchor_ids: np.ndarray,
    label: str,
) -> np.ndarray:
    if isinstance(raw, EmbeddingBundle):
        if raw.anchor_ids.shape != anchor_ids.shape or not np.array_equal(
            raw.anchor_ids, anchor_ids
        ):
            raise ValueError(f"Anchor ID mismatch in EmbeddingBundle for {label}.")
        arr = np.asarray(raw.embeddings, dtype=np.float64)
    else:
        if isinstance(raw, (str, bytes, bytearray, bool)):
            raise ValueError(f"{label} must be a 2D numeric array or EmbeddingBundle.")
        arr_raw = np.asarray(raw)
        if np.issubdtype(arr_raw.dtype, np.bool_) or not (
            np.issubdtype(arr_raw.dtype, np.integer)
            or np.issubdtype(arr_raw.dtype, np.floating)
        ):
            raise ValueError(f"{label} must have real numeric dtype (got {arr_raw.dtype}).")
        arr = np.asarray(arr_raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != expected_n or arr.shape[1] < 1:
        raise ValueError(
            f"{label} must have shape ({expected_n}, D >= 1), got {arr.shape}."
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{label} contains non-finite values (NaN or Inf).")
    return arr


def _encode_targets(scenario: ScenarioSpec) -> tuple[np.ndarray, tuple[str, ...]]:
    classes = tuple(sorted({p.target_answer for p in scenario.prompts}))
    cls_to_idx = {cls: i for i, cls in enumerate(classes)}
    y_idx = np.asarray(
        [cls_to_idx[p.target_answer] for p in scenario.prompts],
        dtype=np.int64,
    )
    return y_idx, classes


def _format_float_key(val: float) -> str:
    return f"{float(val):g}"


# ---------------------------------------------------------------------------
# A. Frozen Config, Scenario Pool Hygiene, & Strict CV Splitting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectionConfig:
    """Frozen configuration and pre-registered gate thresholds for exp17b."""

    analysis_depth_pct: float = 50.0
    layer0_depth_pct: float = 0.0
    n_cv_folds: int = 4
    min_class_count_threshold: int = 2
    knn_k: int = 15
    min_agreement: float = 0.60
    consensus_n_permutations: int = 50
    preprocess_method: str = "mean_center"
    zero_row_policy: str = "stabilize"
    ridge_alpha: float | None = None
    ridge_alpha_grid: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
    harmonic_gamma: float = 1.0
    n_laplacian_eigs: int = 16
    lomo_default_lambda: float = 1.0
    lomo_lambda_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
    stalk_dim: int = 16
    n_label_nulls: int = 10
    n_graph_nulls: int = 5
    n_action_nulls: int = 10
    seed: int = 0
    # Pre-registered gate thresholds (honest evaluation; never relaxed).
    gate_null_margin: float = 0.05
    gate_min_readout_gap_vs_native: float = 0.10
    gate_min_readout_gap_vs_d0: float = 0.10
    gate_min_pure_ghost_gain_vs_null: float = 0.10
    gate_min_sheaf_corrupt_auroc: float = 0.80

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "analysis_depth_pct",
            _validate_finite_float(
                self.analysis_depth_pct,
                "analysis_depth_pct",
                min_value=0.0,
                max_value=100.0,
            ),
        )
        object.__setattr__(
            self,
            "layer0_depth_pct",
            _validate_finite_float(
                self.layer0_depth_pct,
                "layer0_depth_pct",
                min_value=0.0,
                max_value=100.0,
            ),
        )
        object.__setattr__(
            self,
            "n_cv_folds",
            _validate_int_min(self.n_cv_folds, "n_cv_folds", min_value=2),
        )
        object.__setattr__(
            self,
            "min_class_count_threshold",
            _validate_int_min(
                self.min_class_count_threshold,
                "min_class_count_threshold",
                min_value=1,
            ),
        )
        object.__setattr__(
            self, "knn_k", _validate_int_min(self.knn_k, "knn_k", min_value=1)
        )
        object.__setattr__(
            self,
            "min_agreement",
            _validate_finite_float(
                self.min_agreement,
                "min_agreement",
                min_value=1e-6,
                max_value=1.0,
            ),
        )
        object.__setattr__(
            self,
            "consensus_n_permutations",
            _validate_int_min(
                self.consensus_n_permutations,
                "consensus_n_permutations",
                min_value=1,
            ),
        )
        if not isinstance(self.preprocess_method, str) or (
            self.preprocess_method not in PREPROCESS_METHODS
        ):
            raise ValueError(
                f"preprocess_method must be one of {PREPROCESS_METHODS} "
                f"(got {self.preprocess_method!r})."
            )
        if not isinstance(self.zero_row_policy, str) or (
            self.zero_row_policy not in ZERO_ROW_POLICIES
        ):
            raise ValueError(
                f"zero_row_policy must be one of {ZERO_ROW_POLICIES} "
                f"(got {self.zero_row_policy!r})."
            )
        if self.ridge_alpha is not None:
            object.__setattr__(
                self,
                "ridge_alpha",
                _validate_finite_float(
                    self.ridge_alpha, "ridge_alpha", strict_pos=True
                ),
            )
        alpha_grid = _validate_float_tuple(
            self.ridge_alpha_grid, "ridge_alpha_grid", strict_pos=True
        )
        object.__setattr__(self, "ridge_alpha_grid", alpha_grid)
        object.__setattr__(
            self,
            "harmonic_gamma",
            _validate_finite_float(
                self.harmonic_gamma, "harmonic_gamma", strict_pos=True
            ),
        )
        object.__setattr__(
            self,
            "n_laplacian_eigs",
            _validate_int_min(
                self.n_laplacian_eigs, "n_laplacian_eigs", min_value=2
            ),
        )
        lam_def = _validate_finite_float(
            self.lomo_default_lambda, "lomo_default_lambda", strict_pos=True
        )
        object.__setattr__(self, "lomo_default_lambda", lam_def)
        lam_grid = _validate_float_tuple(
            self.lomo_lambda_grid, "lomo_lambda_grid", min_value=0.0
        )
        if not any(math.isclose(v, 0.0, rel_tol=0.0, abs_tol=1e-12) for v in lam_grid):
            raise ValueError("lomo_lambda_grid must contain 0.0.")
        if not any(
            math.isclose(v, lam_def, rel_tol=1e-9, abs_tol=1e-12) for v in lam_grid
        ):
            raise ValueError(
                f"lomo_lambda_grid must contain lomo_default_lambda ({lam_def})."
            )
        object.__setattr__(self, "lomo_lambda_grid", lam_grid)
        object.__setattr__(
            self,
            "stalk_dim",
            _validate_int_min(self.stalk_dim, "stalk_dim", min_value=2),
        )
        object.__setattr__(
            self,
            "n_label_nulls",
            _validate_int_min(self.n_label_nulls, "n_label_nulls", min_value=1),
        )
        object.__setattr__(
            self,
            "n_graph_nulls",
            _validate_int_min(self.n_graph_nulls, "n_graph_nulls", min_value=1),
        )
        object.__setattr__(
            self,
            "n_action_nulls",
            _validate_int_min(self.n_action_nulls, "n_action_nulls", min_value=1),
        )
        object.__setattr__(
            self, "seed", _validate_int_min(self.seed, "seed", min_value=0)
        )
        object.__setattr__(
            self,
            "gate_null_margin",
            _validate_finite_float(
                self.gate_null_margin,
                "gate_null_margin",
                min_value=0.0,
                max_value=1.0,
            ),
        )
        object.__setattr__(
            self,
            "gate_min_readout_gap_vs_native",
            _validate_finite_float(
                self.gate_min_readout_gap_vs_native,
                "gate_min_readout_gap_vs_native",
                min_value=0.0,
                max_value=1.0,
            ),
        )
        object.__setattr__(
            self,
            "gate_min_readout_gap_vs_d0",
            _validate_finite_float(
                self.gate_min_readout_gap_vs_d0,
                "gate_min_readout_gap_vs_d0",
                min_value=0.0,
                max_value=1.0,
            ),
        )
        object.__setattr__(
            self,
            "gate_min_pure_ghost_gain_vs_null",
            _validate_finite_float(
                self.gate_min_pure_ghost_gain_vs_null,
                "gate_min_pure_ghost_gain_vs_null",
                min_value=0.0,
                max_value=1.0,
            ),
        )
        object.__setattr__(
            self,
            "gate_min_sheaf_corrupt_auroc",
            _validate_finite_float(
                self.gate_min_sheaf_corrupt_auroc,
                "gate_min_sheaf_corrupt_auroc",
                min_value=0.5,
                max_value=1.0,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_depth_pct": float(self.analysis_depth_pct),
            "layer0_depth_pct": float(self.layer0_depth_pct),
            "n_cv_folds": int(self.n_cv_folds),
            "min_class_count_threshold": int(self.min_class_count_threshold),
            "knn_k": int(self.knn_k),
            "min_agreement": float(self.min_agreement),
            "consensus_n_permutations": int(self.consensus_n_permutations),
            "preprocess_method": str(self.preprocess_method),
            "zero_row_policy": str(self.zero_row_policy),
            "ridge_alpha": None if self.ridge_alpha is None else float(self.ridge_alpha),
            "ridge_alpha_grid": [float(v) for v in self.ridge_alpha_grid],
            "harmonic_gamma": float(self.harmonic_gamma),
            "n_laplacian_eigs": int(self.n_laplacian_eigs),
            "lomo_default_lambda": float(self.lomo_default_lambda),
            "lomo_lambda_grid": [float(v) for v in self.lomo_lambda_grid],
            "stalk_dim": int(self.stalk_dim),
            "n_label_nulls": int(self.n_label_nulls),
            "n_graph_nulls": int(self.n_graph_nulls),
            "n_action_nulls": int(self.n_action_nulls),
            "seed": int(self.seed),
            "gate_null_margin": float(self.gate_null_margin),
            "gate_min_readout_gap_vs_native": float(self.gate_min_readout_gap_vs_native),
            "gate_min_readout_gap_vs_d0": float(self.gate_min_readout_gap_vs_d0),
            "gate_min_pure_ghost_gain_vs_null": float(self.gate_min_pure_ghost_gain_vs_null),
            "gate_min_sheaf_corrupt_auroc": float(self.gate_min_sheaf_corrupt_auroc),
        }


def chance_normalized_accuracy(acc: float, baseline: float) -> float:
    """Compute baseline-normalized accuracy ``(acc - baseline) / max(1 - baseline, 1e-12)``."""
    a = _validate_finite_float(acc, "acc")
    b = _validate_finite_float(baseline, "baseline")
    return float((a - b) / max(1.0 - b, _EPS))


def classify_scenario_pool(
    scenario: ScenarioSpec,
    *,
    min_class_count_threshold: int = 2,
) -> dict[str, Any]:
    """Dynamically classify a scenario into an evaluation pool from structural fields & target counts."""
    if not isinstance(scenario, ScenarioSpec):
        raise ValueError("scenario must be a ScenarioSpec instance.")
    min_thr = _validate_int_min(
        min_class_count_threshold, "min_class_count_threshold", min_value=1
    )

    n_prompts = len(scenario.prompts)
    if n_prompts < 2:
        raise ValueError(
            f"Scenario {scenario.scenario_id!r} must have at least 2 prompts."
        )

    counts: dict[str, int] = {}
    inv_cardinalities: list[float] = []
    for p in scenario.prompts:
        counts[p.target_answer] = counts.get(p.target_answer, 0) + 1
        inv_cardinalities.append(1.0 / float(len(p.candidate_answers)))

    n_targets = len(counts)
    min_class_count = int(min(counts.values()))
    max_class_count = int(max(counts.values()))
    majority_acc = float(max_class_count / n_prompts)
    uniform_chance_acc = _safe_mean(inv_cardinalities)

    if n_targets < 2 or min_class_count < min_thr:
        pool = "excluded_degenerate"
    elif scenario.is_state_tracking and scenario.anomaly_label == 0:
        pool = "primary_state_normal"
    elif scenario.is_state_tracking and scenario.anomaly_label == 1:
        pool = "anomaly_state_corrupt"
    elif (not scenario.is_state_tracking) and scenario.anomaly_label == 0:
        pool = "secondary_qa_normal"
    else:
        pool = "anomaly_qa_cf"

    return {
        "scenario_id": scenario.scenario_id,
        "family": scenario.family,
        "split": scenario.split,
        "anomaly_label": int(scenario.anomaly_label),
        "is_state_tracking": bool(scenario.is_state_tracking),
        "algebra_class": scenario.algebra_class,
        "n_anchors": int(n_prompts),
        "n_targets": int(n_targets),
        "min_class_count": int(min_class_count),
        "max_class_count": int(max_class_count),
        "majority_acc": majority_acc,
        "uniform_chance_acc": uniform_chance_acc,
        "pool": pool,
    }


def build_cv_folds(
    scenario: ScenarioSpec,
    *,
    n_folds: int = 4,
    seed: int = 0,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], float]:
    """Build deterministic leakage-free CV folds (strict GroupKFold for state-tracking)."""
    if not isinstance(scenario, ScenarioSpec):
        raise ValueError("scenario must be a ScenarioSpec instance.")
    k_folds = _validate_int_min(n_folds, "n_folds", min_value=2)
    seed_val = _validate_int_min(seed, "seed", min_value=0)

    n = len(scenario.prompts)
    if n < k_folds:
        raise ValueError(
            f"Scenario {scenario.scenario_id!r} has {n} prompts < n_folds={k_folds}."
        )

    rng = np.random.default_rng(seed_val)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    max_group_overlap_ratio = 0.0

    if scenario.is_state_tracking:
        group_to_indices: dict[int, list[int]] = {}
        for idx, p in enumerate(scenario.prompts):
            if p.base_state_idx is None:
                raise ValueError(
                    f"State-tracking scenario {scenario.scenario_id!r} prompt[{idx}] "
                    "is missing base_state_idx."
                )
            gid = int(p.base_state_idx)
            group_to_indices.setdefault(gid, []).append(idx)

        unique_groups = sorted(group_to_indices.keys())
        if len(unique_groups) < k_folds:
            raise ValueError(
                f"State-tracking scenario {scenario.scenario_id!r} has {len(unique_groups)} "
                f"unique base_state_idx groups < n_folds={k_folds}."
            )

        perm = rng.permutation(len(unique_groups))
        shuffled_groups = [unique_groups[int(i)] for i in perm]
        fold_group_lists: list[list[int]] = [
            shuffled_groups[f::k_folds] for f in range(k_folds)
        ]

        for f_groups in fold_group_lists:
            test_gset = set(f_groups)
            test_idx = np.asarray(
                sorted(i for g in test_gset for i in group_to_indices[g]),
                dtype=np.int64,
            )
            train_idx = np.asarray(
                sorted(
                    i
                    for g in unique_groups
                    if g not in test_gset
                    for i in group_to_indices[g]
                ),
                dtype=np.int64,
            )
            if train_idx.size == 0 or test_idx.size == 0:
                raise ValueError(
                    f"Empty train or test fold in scenario {scenario.scenario_id!r}."
                )
            train_groups = {
                int(scenario.prompts[int(i)].base_state_idx)  # type: ignore[arg-type]
                for i in train_idx
            }
            test_groups = {
                int(scenario.prompts[int(i)].base_state_idx)  # type: ignore[arg-type]
                for i in test_idx
            }
            overlap = float(len(train_groups & test_groups) / max(len(test_groups), 1))
            if overlap > max_group_overlap_ratio:
                max_group_overlap_ratio = overlap
            if overlap > 0.0:
                raise ValueError(
                    f"Group overlap detected ({overlap:.4f}) in scenario {scenario.scenario_id!r}."
                )
            folds.append((train_idx, test_idx))
    else:
        class_to_indices: dict[str, list[int]] = {}
        for idx, p in enumerate(scenario.prompts):
            class_to_indices.setdefault(p.target_answer, []).append(idx)

        buckets: list[list[int]] = [[] for _ in range(k_folds)]
        cursor = 0
        for cls in sorted(class_to_indices.keys()):
            idxs = class_to_indices[cls]
            perm = rng.permutation(len(idxs))
            for pi in perm:
                buckets[cursor % k_folds].append(int(idxs[int(pi)]))
                cursor += 1

        all_indices = set(range(n))
        for bucket in buckets:
            test_set = set(bucket)
            test_idx = np.asarray(sorted(test_set), dtype=np.int64)
            train_idx = np.asarray(sorted(all_indices - test_set), dtype=np.int64)
            if train_idx.size == 0 or test_idx.size == 0:
                raise ValueError(
                    f"Empty train or test fold in scenario {scenario.scenario_id!r}."
                )
            if len(set(train_idx.tolist()) & set(test_idx.tolist())) != 0:
                raise ValueError("Train and test fold indices must be disjoint.")
            folds.append((train_idx, test_idx))

    # Verify exact disjoint full partition across test folds.
    seen_test: list[int] = []
    for tr, te in folds:
        if len(set(tr.tolist()) & set(te.tolist())) != 0:
            raise ValueError("Train and test fold indices overlap.")
        seen_test.extend(te.tolist())
    if len(seen_test) != n or set(seen_test) != set(range(n)):
        raise ValueError(
            f"CV folds do not form a complete disjoint partition of 0..{n - 1}."
        )

    return folds, float(max_group_overlap_ratio)


# ---------------------------------------------------------------------------
# B. Pure-NumPy Leakage-Free Dual-Kernel Ridge
# ---------------------------------------------------------------------------


def _prepare_dual_ridge_fold_kernels(
    x_train: np.ndarray,
    x_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Fit train-only centering & RMS scaling, returning symmetric dual Gram eigendecomp."""
    x_tr = np.asarray(x_train, dtype=np.float64)
    x_te = np.asarray(x_test, dtype=np.float64)
    if x_tr.ndim != 2 or x_te.ndim != 2 or x_tr.shape[1] != x_te.shape[1]:
        raise ValueError(
            f"x_train {x_tr.shape} and x_test {x_te.shape} must be 2D with equal feature width."
        )
    if not bool(np.all(np.isfinite(x_tr))) or not bool(np.all(np.isfinite(x_te))):
        raise ValueError("x_train and x_test must contain only finite values.")

    mu = np.mean(x_tr, axis=0, keepdims=True)
    diff_tr = x_tr - mu
    max_abs = float(np.max(np.abs(diff_tr)))
    if not math.isfinite(max_abs) or max_abs <= _SCALE_EPS:
        empty = np.empty((0,), dtype=np.float64)
        return empty, empty, empty, empty, True

    scaled_tr = diff_tr / max_abs
    rms = max_abs * float(math.sqrt(float(np.mean(scaled_tr * scaled_tr))))
    if not math.isfinite(rms) or rms <= _EPS:
        empty = np.empty((0,), dtype=np.float64)
        return empty, empty, empty, empty, True

    z_tr = diff_tr / rms
    z_te = (x_te - mu) / rms
    d_scale = float(max(int(x_tr.shape[1]), 1))

    k_tr_b = (z_tr @ z_tr.T) / d_scale + 1.0
    k_tr_b = 0.5 * (k_tr_b + k_tr_b.T)
    k_te_b = (z_te @ z_tr.T) / d_scale + 1.0

    evals, evecs = np.linalg.eigh(k_tr_b)
    evals = np.maximum(evals, 0.0)
    return k_tr_b, k_te_b, evals, evecs, False


def _solve_dual_ridge_from_eig(
    k_tr_b: np.ndarray,
    k_te_b: np.ndarray,
    evals: np.ndarray,
    evecs: np.ndarray,
    is_degenerate: bool,
    y_train_idx: np.ndarray,
    n_classes: int,
    n_test: int,
    *,
    alpha: float | None,
    alpha_grid: Sequence[float],
) -> tuple[np.ndarray, float]:
    y_tr = np.asarray(y_train_idx, dtype=np.int64)
    n_tr = int(y_tr.shape[0])
    counts = np.bincount(y_tr, minlength=n_classes)
    maj_cls = int(np.argmax(counts))

    if is_degenerate:
        fallback_alpha = float(alpha) if alpha is not None else float(alpha_grid[0])
        return np.full(n_test, maj_cls, dtype=np.int64), fallback_alpha

    y_oh = np.zeros((n_tr, n_classes), dtype=np.float64)
    y_oh[np.arange(n_tr), y_tr] = 1.0

    if alpha is None:
        qt_y = evecs.T @ y_oh
        evecs_sq = evecs * evecs
        best_alpha = float(alpha_grid[0])
        best_mse = math.inf
        best_w: np.ndarray | None = None
        for cand_a in alpha_grid:
            a_val = float(cand_a)
            inv_ea = 1.0 / (evals + a_val)
            w_cand = evecs @ (inv_ea[:, None] * qt_y)
            diag_inv = evecs_sq @ inv_ea
            r_loo = w_cand / np.maximum(diag_inv[:, None], _EPS)
            loo_mse = float(np.mean(r_loo * r_loo))
            if math.isfinite(loo_mse) and loo_mse < best_mse:
                best_mse = loo_mse
                best_alpha = a_val
                best_w = w_cand
        if best_w is None:
            raise ValueError("Closed-form LOO alpha selection failed to produce finite weights.")
        w_sol = best_w
        chosen_alpha = best_alpha
    else:
        chosen_alpha = float(alpha)
        sys_mat = k_tr_b + chosen_alpha * np.eye(n_tr, dtype=np.float64)
        w_sol = np.linalg.solve(sys_mat, y_oh)

    scores = k_te_b @ w_sol
    if not bool(np.all(np.isfinite(scores))):
        raise ValueError("Dual-kernel Ridge produced non-finite test scores.")
    preds = np.argmax(scores, axis=1).astype(np.int64)
    return preds, chosen_alpha


def fit_predict_dual_ridge_fold(
    x_train: np.ndarray,
    y_train_idx: np.ndarray,
    x_test: np.ndarray,
    n_classes: int,
    *,
    alpha: float | None = None,
    alpha_grid: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> tuple[np.ndarray, float]:
    """Fit scale-safe dual-kernel Ridge strictly on ``x_train`` and predict ``x_test``."""
    c_val = _validate_int_min(n_classes, "n_classes", min_value=2)
    if alpha is not None:
        alpha = _validate_finite_float(alpha, "alpha", strict_pos=True)
    grid = _validate_float_tuple(alpha_grid, "alpha_grid", strict_pos=True)

    y_tr = np.asarray(y_train_idx, dtype=np.int64)
    if y_tr.ndim != 1 or y_tr.shape[0] != int(np.asarray(x_train).shape[0]):
        raise ValueError("y_train_idx must be 1D matching x_train rows.")
    if bool(np.any(y_tr < 0)) or bool(np.any(y_tr >= c_val)):
        raise ValueError(f"y_train_idx values must be in [0, {c_val}).")

    k_tr_b, k_te_b, evals, evecs, is_deg = _prepare_dual_ridge_fold_kernels(
        x_train, x_test
    )
    return _solve_dual_ridge_from_eig(
        k_tr_b,
        k_te_b,
        evals,
        evecs,
        is_deg,
        y_tr,
        c_val,
        int(np.asarray(x_test).shape[0]),
        alpha=alpha,
        alpha_grid=grid,
    )


def fit_predict_dual_ridge_cv(
    x: np.ndarray,
    y_idx: np.ndarray,
    n_classes: int,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    alpha: float | None = None,
    alpha_grid: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> dict[str, Any]:
    """Evaluate strictly leakage-free dual-kernel Ridge across prebuilt CV folds."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y_idx, dtype=np.int64)
    if x_arr.ndim != 2 or y_arr.ndim != 1 or x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("x (N, D) and y_idx (N,) must align on leading axis.")

    n = int(x_arr.shape[0])
    preds_all = np.full(n, -1, dtype=np.int64)
    fold_accs: list[float] = []
    chosen_alphas: list[float] = []

    for train_idx, test_idx in folds:
        preds, chosen_a = fit_predict_dual_ridge_fold(
            x_arr[train_idx],
            y_arr[train_idx],
            x_arr[test_idx],
            n_classes,
            alpha=alpha,
            alpha_grid=alpha_grid,
        )
        preds_all[test_idx] = preds
        fold_accs.append(float(np.mean(preds == y_arr[test_idx])))
        chosen_alphas.append(float(chosen_a))

    overall_acc = float(np.mean(preds_all == y_arr))
    return {
        "accuracy": overall_acc,
        "fold_accuracies": fold_accs,
        "selected_alphas": chosen_alphas,
        "selected_alpha_mean": _safe_mean(chosen_alphas),
    }


# ---------------------------------------------------------------------------
# Graph & Pure-Ghost Decoder Primitives
# ---------------------------------------------------------------------------


def ghost_to_symmetric_adjacency(ghost: GhostGraph) -> np.ndarray:
    """Convert a ``GhostGraph`` into a symmetric non-negative ``(N, N)`` adjacency matrix."""
    if not isinstance(ghost, GhostGraph):
        raise ValueError("ghost must be a GhostGraph instance.")
    n = ghost.n_anchors
    adj = np.zeros((n, n), dtype=np.float64)
    src = ghost.adjacency_indices[:, 0]
    dst = ghost.adjacency_indices[:, 1]
    adj[src, dst] = ghost.edge_weights
    w = 0.5 * (adj + adj.T)
    np.fill_diagonal(w, 0.0)
    return w


def chart_to_symmetric_adjacency(chart: LocalChart) -> np.ndarray:
    """Convert a ``LocalChart`` into a symmetric non-negative ``(N, N)`` adjacency matrix."""
    if not isinstance(chart, LocalChart):
        raise ValueError("chart must be a LocalChart instance.")
    n = chart.n_anchors
    adj = np.zeros((n, n), dtype=np.float64)
    active = chart.weights > 0.0
    rows, cols = np.nonzero(active)
    if rows.size > 0:
        adj[rows, chart.neighbors[rows, cols]] = chart.weights[rows, cols]
    w = 0.5 * (adj + adj.T)
    np.fill_diagonal(w, 0.0)
    return w


def graph_to_sym_normalized_laplacian(adjacency: np.ndarray) -> np.ndarray:
    """Compute ``L_sym = I - D^{-1/2} W D^{-1/2}`` (isolated nodes have ``L_sym[i, i] = 1``)."""
    arr = np.asarray(adjacency, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2:
        raise ValueError(
            f"adjacency must be a square (N >= 2, N) matrix, got {arr.shape}."
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("adjacency must contain only finite values.")
    if bool(np.any(arr < -_EPS)):
        raise ValueError("adjacency entries must be non-negative.")

    w = np.maximum(0.5 * (arr + arr.T), 0.0)
    np.fill_diagonal(w, 0.0)
    deg = np.sum(w, axis=1)
    inv_sqrt = np.where(deg > _EPS, 1.0 / np.sqrt(np.maximum(deg, _EPS)), 0.0)
    norm_w = (inv_sqrt[:, None] * w) * inv_sqrt[None, :]
    l_sym = np.eye(w.shape[0], dtype=np.float64) - norm_w
    l_sym = 0.5 * (l_sym + l_sym.T)
    return l_sym


def _decode_harmonic_single_fold(
    l_sym: np.ndarray,
    y_idx: np.ndarray,
    n_classes: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    gamma: float,
) -> tuple[np.ndarray, int]:
    n = int(l_sym.shape[0])
    counts = np.bincount(y_idx[train_idx], minlength=n_classes)
    train_maj = int(np.argmax(counts))

    y_masked = np.zeros((n, n_classes), dtype=np.float64)
    y_masked[train_idx, y_idx[train_idx]] = 1.0

    mat = np.eye(n, dtype=np.float64) + float(gamma) * l_sym
    f_scores = np.linalg.solve(mat, y_masked)
    if not bool(np.all(np.isfinite(f_scores))):
        raise ValueError("Harmonic label propagation produced non-finite scores.")

    te_scores = f_scores[test_idx]
    row_max_abs = np.max(np.abs(te_scores), axis=1)
    isolated_mask = row_max_abs <= _SCALE_EPS
    preds = np.argmax(te_scores, axis=1).astype(np.int64)
    if bool(np.any(isolated_mask)):
        preds[isolated_mask] = train_maj
    return preds, int(np.count_nonzero(isolated_mask))


def decode_harmonic_label_prop(
    adjacency: np.ndarray,
    y_idx: np.ndarray,
    n_classes: int,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    gamma: float = 1.0,
) -> dict[str, Any]:
    """Pure-Ghost Tikhonov harmonic decoder ``(I + gamma L_sym) F = Y_masked`` (zero H)."""
    g_val = _validate_finite_float(gamma, "gamma", strict_pos=True)
    c_val = _validate_int_min(n_classes, "n_classes", min_value=2)
    l_sym = graph_to_sym_normalized_laplacian(adjacency)
    n = int(l_sym.shape[0])
    y_arr = np.asarray(y_idx, dtype=np.int64)
    if y_arr.shape != (n,):
        raise ValueError(f"y_idx must have shape ({n},), got {y_arr.shape}.")

    preds_all = np.full(n, -1, dtype=np.int64)
    fold_accs: list[float] = []
    n_iso = 0

    for train_idx, test_idx in folds:
        preds, iso_cnt = _decode_harmonic_single_fold(
            l_sym, y_arr, c_val, train_idx, test_idx, gamma=g_val
        )
        preds_all[test_idx] = preds
        fold_accs.append(float(np.mean(preds == y_arr[test_idx])))
        n_iso += iso_cnt

    return {
        "accuracy": float(np.mean(preds_all == y_arr)),
        "fold_accuracies": fold_accs,
        "isolated_fallback_ratio": float(n_iso / max(n, 1)),
    }


def decode_laplacian_eigenmap_ridge(
    adjacency: np.ndarray,
    y_idx: np.ndarray,
    n_classes: int,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    n_eigs: int = 16,
    alpha: float | None = None,
    alpha_grid: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> dict[str, Any]:
    """Secondary pure-Ghost decoder: Ridge on bottom non-trivial ``L_sym`` eigenvectors (zero H)."""
    m_req = _validate_int_min(n_eigs, "n_eigs", min_value=2)
    l_sym = graph_to_sym_normalized_laplacian(adjacency)
    n = int(l_sym.shape[0])
    _, evecs = np.linalg.eigh(l_sym)
    m_eff = min(m_req, n - 1)
    coords = evecs[:, 1 : 1 + m_eff]
    res = fit_predict_dual_ridge_cv(
        coords,
        y_idx,
        n_classes,
        folds,
        alpha=alpha,
        alpha_grid=alpha_grid,
    )
    res["n_eigs_used"] = int(m_eff)
    return res


def spectral_project_embeddings(
    embeddings: np.ndarray,
    laplacian: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Apply 0-backprop spectral projection ``H_proj(lam) = (I + lam * L)^{-1} H``."""
    lam_val = _validate_finite_float(lam, "lam", min_value=0.0)
    h = np.asarray(embeddings, dtype=np.float64)
    l_mat = np.asarray(laplacian, dtype=np.float64)
    if h.ndim != 2 or l_mat.ndim != 2 or l_mat.shape != (h.shape[0], h.shape[0]):
        raise ValueError(
            f"Incompatible shapes for spectral projection: H={h.shape}, L={l_mat.shape}."
        )
    if not bool(np.all(np.isfinite(h))) or not bool(np.all(np.isfinite(l_mat))):
        raise ValueError("embeddings and laplacian must contain only finite values.")
    if lam_val == 0.0:
        return h.copy()
    mat = np.eye(h.shape[0], dtype=np.float64) + lam_val * l_mat
    out = np.linalg.solve(mat, h)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("Spectral projection produced non-finite embeddings.")
    return out


# ---------------------------------------------------------------------------
# Inductive (Zero Test-to-Test Edge, Train-Only Fit) Graph Construction
# ---------------------------------------------------------------------------


def _stabilize_rows_train_scale(
    processed: np.ndarray,
    original: np.ndarray,
    train_idx: np.ndarray,
    *,
    zero_row_policy: str,
    method: str,
) -> np.ndarray:
    norms = np.linalg.norm(processed, axis=1)
    tr_norms = norms[train_idx]
    max_norm = float(np.max(tr_norms))
    if not math.isfinite(max_norm) or max_norm <= _SCALE_EPS:
        raise ValueError(
            f"Degenerate zero-variance train fold after {method!r} preprocessing."
        )
    row_tol = max(1e-12 * max_norm, _SCALE_EPS)
    zero_mask = norms <= row_tol
    if not bool(np.any(zero_mask)):
        return processed
    if zero_row_policy == "raise":
        first = int(np.flatnonzero(zero_mask)[0])
        raise ValueError(
            f"Near-zero row (index={first}) in inductive fold after {method!r} preprocessing."
        )
    out = processed.copy()
    dim = int(out.shape[1])
    eps_mag = max(1e-12 * max_norm, 1e-12)
    for idx in np.flatnonzero(zero_mask):
        i = int(idx)
        orig_row = original[i]
        orig_norm = float(np.linalg.norm(orig_row))
        if math.isfinite(orig_norm) and orig_norm > _SCALE_EPS:
            out[i] = (orig_row / orig_norm) * eps_mag
        else:
            unit = np.zeros(dim, dtype=np.float64)
            unit[i % dim] = eps_mag
            out[i] = unit
    return out


def _preprocess_fold_train_only(
    raw_emb: np.ndarray,
    train_idx: np.ndarray,
    *,
    method: str,
    zero_row_policy: str,
) -> np.ndarray:
    """Fit centering / ABTT-r1 strictly on ``train_idx`` and transform all rows."""
    x = np.asarray(raw_emb, dtype=np.float64)
    if method == "raw":
        out = x.copy()
    elif method == "mean_center":
        mu_tr = np.mean(x[train_idx], axis=0, keepdims=True)
        out = x - mu_tr
    elif method == "abtt_r1":
        mu_tr = np.mean(x[train_idx], axis=0, keepdims=True)
        xc = x - mu_tr
        xc_tr = xc[train_idx]
        scale = float(np.max(np.abs(xc_tr)))
        if scale <= _SCALE_EPS:
            raise ValueError("Degenerate constant train fold before abtt_r1.")
        _, _, vt = np.linalg.svd(xc_tr / scale, full_matrices=False)
        v1 = vt[0]
        out = xc - ((xc @ v1)[:, None] * v1[None, :])
    else:
        raise ValueError(f"Unsupported preprocess_method {method!r}.")

    return _stabilize_rows_train_scale(
        out,
        x,
        train_idx,
        zero_row_policy=zero_row_policy,
        method=method,
    )


def _cosine_topk_mask_square(x_unit: np.ndarray, k: int) -> np.ndarray:
    n_sub = int(x_unit.shape[0])
    sim = x_unit @ x_unit.T
    np.clip(sim, -1.0, 1.0, out=sim)
    dist = 1.0 - sim
    np.fill_diagonal(dist, np.inf)
    order = np.argsort(dist, axis=1, kind="stable")[:, :k]
    mask = np.zeros((n_sub, n_sub), dtype=bool)
    mask[np.arange(n_sub)[:, None], order] = True
    return mask


def _cosine_topk_mask_rect(
    q_unit: np.ndarray,
    ref_unit: np.ndarray,
    k: int,
) -> np.ndarray:
    sim = q_unit @ ref_unit.T
    np.clip(sim, -1.0, 1.0, out=sim)
    dist = 1.0 - sim
    order = np.argsort(dist, axis=1, kind="stable")[:, :k]
    mask = np.zeros((q_unit.shape[0], ref_unit.shape[0]), dtype=bool)
    mask[np.arange(q_unit.shape[0])[:, None], order] = True
    return mask


def _build_inductive_consensus_adjacency_fold(
    raw_d_by_body: Mapping[str, np.ndarray],
    raw_l0_by_body: Mapping[str, np.ndarray],
    body_ids: Sequence[str],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    knn_k: int,
    min_agreement: float,
    preprocess_method: str,
    zero_row_policy: str,
) -> np.ndarray:
    """Build fold-wise Layer-0-masked consensus adjacency with ZERO test-to-test edges."""
    n = int(next(iter(raw_d_by_body.values())).shape[0])
    n_tr = int(train_idx.size)
    k_eff = min(int(knn_k), n_tr - 1)
    if k_eff < 1:
        raise ValueError(f"Inductive fold requires at least 2 train nodes (got {n_tr}).")

    agree_sum = np.zeros((n, n), dtype=np.float64)
    for bid in body_ids:
        xd = _preprocess_fold_train_only(
            raw_d_by_body[bid],
            train_idx,
            method=preprocess_method,
            zero_row_policy=zero_row_policy,
        )
        x0 = _preprocess_fold_train_only(
            raw_l0_by_body[bid],
            train_idx,
            method=preprocess_method,
            zero_row_policy=zero_row_policy,
        )
        xd_u = xd / np.maximum(np.linalg.norm(xd, axis=1, keepdims=True), _EPS)
        x0_u = x0 / np.maximum(np.linalg.norm(x0, axis=1, keepdims=True), _EPS)

        # Train-train edges (Layer-0 masked, mutualized).
        d_tr_mask = _cosine_topk_mask_square(xd_u[train_idx], k_eff)
        l0_tr_mask = _cosine_topk_mask_square(x0_u[train_idx], k_eff)
        novel_tr = d_tr_mask & (~l0_tr_mask)
        mutual_tr = novel_tr & novel_tr.T

        # Test-to-train edges ONLY (Layer-0 masked, strictly zero test-to-test edges).
        d_te_mask = _cosine_topk_mask_rect(xd_u[test_idx], xd_u[train_idx], k_eff)
        l0_te_mask = _cosine_topk_mask_rect(x0_u[test_idx], x0_u[train_idx], k_eff)
        novel_te = d_te_mask & (~l0_te_mask)

        body_mask = np.zeros((n, n), dtype=bool)
        body_mask[np.ix_(train_idx, train_idx)] = mutual_tr
        body_mask[np.ix_(test_idx, train_idx)] = novel_te
        body_mask[np.ix_(train_idx, test_idx)] = novel_te.T
        body_mask[np.ix_(test_idx, test_idx)] = False
        agree_sum += body_mask.astype(np.float64)

    n_bodies = len(body_ids)
    agree_ratio = agree_sum / float(n_bodies)
    threshold = float(min_agreement) if n_bodies >= 2 else 1.0
    w_ind = np.where(agree_ratio >= threshold, agree_ratio, 0.0)
    np.fill_diagonal(w_ind, 0.0)
    w_ind[np.ix_(test_idx, test_idx)] = 0.0
    return w_ind


# ---------------------------------------------------------------------------
# C. Pillar 1 — Depth Readout Gap
# ---------------------------------------------------------------------------


def evaluate_pillar1_depth_readout(
    scenario: ScenarioSpec,
    embeddings_by_body_and_depth: Mapping[str, Mapping[float, np.ndarray]],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    pool_info: Mapping[str, Any],
    *,
    candidate_correct_by_body: Mapping[str, Any] | None = None,
    config: ProjectionConfig | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Evaluate Pillar 1: leakage-free Ridge across depths vs native LLM & Layer-0."""
    cfg = ProjectionConfig() if config is None else config
    base_seed = cfg.seed if seed is None else _validate_int_min(seed, "seed", min_value=0)
    y_idx, classes = _encode_targets(scenario)
    n_classes = len(classes)
    n = len(scenario.prompts)
    maj_acc = float(pool_info["majority_acc"])
    uni_acc = float(pool_info["uniform_chance_acc"])

    body_ids = tuple(sorted(embeddings_by_body_and_depth.keys()))
    depth_pcts = tuple(sorted(embeddings_by_body_and_depth[body_ids[0]].keys()))
    if cfg.analysis_depth_pct not in depth_pcts or cfg.layer0_depth_pct not in depth_pcts:
        raise ValueError(
            f"Required depths ({cfg.layer0_depth_pct}, {cfg.analysis_depth_pct}) "
            f"not present in {depth_pcts}."
        )

    per_body: dict[str, dict[str, Any]] = {}
    depth_accs_accum: dict[float, list[float]] = {d: [] for d in depth_pcts}
    d_ana_list: list[float] = []
    d0_list: list[float] = []
    native_list: list[float] = []
    gap_native_list: list[float] = []
    gap_d0_list: list[float] = []
    null_list: list[float] = []

    for b_idx, bid in enumerate(body_ids):
        native_acc: float | None = None
        if candidate_correct_by_body is not None and bid in candidate_correct_by_body:
            raw_cc = candidate_correct_by_body[bid]
            if raw_cc is not None:
                cc_arr = np.asarray(raw_cc, dtype=np.float64)
                if cc_arr.ndim != 1 or cc_arr.shape[0] != n:
                    raise ValueError(
                        f"candidate_correct for ({scenario.scenario_id!r}, {bid!r}) "
                        f"must be 1D of length {n}, got {cc_arr.shape}."
                    )
                if not bool(np.all(np.isfinite(cc_arr))):
                    raise ValueError(
                        f"candidate_correct for ({scenario.scenario_id!r}, {bid!r}) "
                        "contains non-finite values."
                    )
                native_acc = float(np.mean(cc_arr))

        by_depth: dict[str, dict[str, Any]] = {}
        for d_val in depth_pcts:
            x_bd = _extract_embedding_array(
                embeddings_by_body_and_depth[bid][d_val],
                expected_n=n,
                anchor_ids=scenario.anchor_ids,
                label=f"{scenario.scenario_id}/{bid}/d{d_val:g}",
            )
            cv_res = fit_predict_dual_ridge_cv(
                x_bd,
                y_idx,
                n_classes,
                folds,
                alpha=cfg.ridge_alpha,
                alpha_grid=cfg.ridge_alpha_grid,
            )
            acc = float(cv_res["accuracy"])
            depth_accs_accum[d_val].append(acc)
            by_depth[_format_float_key(d_val)] = {
                "depth_pct": float(d_val),
                "ridge_acc": acc,
                "norm_acc_vs_majority": chance_normalized_accuracy(acc, maj_acc),
                "norm_acc_vs_uniform": chance_normalized_accuracy(acc, uni_acc),
                "selected_alpha_mean": float(cv_res["selected_alpha_mean"]),
            }

        # Label-permuted null at analysis_depth_pct (reusing fold kernels for exact speed).
        x_ana = _extract_embedding_array(
            embeddings_by_body_and_depth[bid][cfg.analysis_depth_pct],
            expected_n=n,
            anchor_ids=scenario.anchor_ids,
            label=f"{scenario.scenario_id}/{bid}/d{cfg.analysis_depth_pct:g}",
        )
        fold_kernels = [
            _prepare_dual_ridge_fold_kernels(x_ana[tr], x_ana[te])
            for tr, te in folds
        ]
        null_rng = np.random.default_rng(base_seed + 1009 + b_idx * 97)
        null_accs: list[float] = []
        for _ in range(cfg.n_label_nulls):
            y_perm = null_rng.permutation(y_idx)
            preds_perm = np.full(n, -1, dtype=np.int64)
            for (tr, te), (k_tr_b, k_te_b, evals, evecs, is_deg) in zip(
                folds, fold_kernels
            ):
                p_fold, _ = _solve_dual_ridge_from_eig(
                    k_tr_b,
                    k_te_b,
                    evals,
                    evecs,
                    is_deg,
                    y_perm[tr],
                    n_classes,
                    int(te.size),
                    alpha=cfg.ridge_alpha,
                    alpha_grid=cfg.ridge_alpha_grid,
                )
                preds_perm[te] = p_fold
            null_accs.append(float(np.mean(preds_perm == y_perm)))

        d_ana_acc = float(by_depth[_format_float_key(cfg.analysis_depth_pct)]["ridge_acc"])
        d0_acc = float(by_depth[_format_float_key(cfg.layer0_depth_pct)]["ridge_acc"])
        gap_native = None if native_acc is None else float(d_ana_acc - native_acc)
        gap_d0 = float(d_ana_acc - d0_acc)
        null_mean = _safe_mean(null_accs)
        null_std = _safe_std(null_accs)

        d_ana_list.append(d_ana_acc)
        d0_list.append(d0_acc)
        if native_acc is not None:
            native_list.append(native_acc)
        if gap_native is not None:
            gap_native_list.append(gap_native)
        gap_d0_list.append(gap_d0)
        null_list.append(null_mean)

        per_body[bid] = {
            "by_depth": by_depth,
            "analysis_depth_ridge_acc": d_ana_acc,
            "layer0_ridge_acc": d0_acc,
            "native_llm_acc": native_acc,
            "gap_vs_native": gap_native,
            "gap_vs_d0": gap_d0,
            "label_permuted_null_acc": null_mean,
            "label_permuted_null_std": null_std,
            "norm_acc_vs_majority": chance_normalized_accuracy(d_ana_acc, maj_acc),
        }

    mean_by_depth = {
        _format_float_key(d_val): _safe_mean(depth_accs_accum[d_val])
        for d_val in depth_pcts
    }
    mean_d_ana = _safe_mean(d_ana_list)
    mean_d0 = _safe_mean(d0_list)
    mean_native = _safe_mean(native_list) if len(native_list) == len(body_ids) else None
    mean_gap_native = (
        _safe_mean(gap_native_list) if len(gap_native_list) == len(body_ids) else None
    )

    return {
        "scenario_id": scenario.scenario_id,
        "pool": str(pool_info["pool"]),
        "majority_acc": maj_acc,
        "uniform_chance_acc": uni_acc,
        "mean_by_depth": mean_by_depth,
        "mean_analysis_depth_ridge_acc": mean_d_ana,
        "mean_layer0_ridge_acc": mean_d0,
        "mean_native_llm_acc": mean_native,
        "mean_gap_vs_native": mean_gap_native,
        "mean_gap_vs_d0": _safe_mean(gap_d0_list),
        "mean_label_permuted_null_acc": _safe_mean(null_list),
        "mean_norm_acc_vs_majority": chance_normalized_accuracy(mean_d_ana, maj_acc),
        "per_body": per_body,
    }


# ---------------------------------------------------------------------------
# D. Pillar 2 — Pure Ghost Background Radiation Readout
# ---------------------------------------------------------------------------


def _build_body_charts_at_depths(
    scenario: ScenarioSpec,
    embeddings_by_body_and_depth: Mapping[str, Mapping[float, np.ndarray]],
    *,
    analysis_depth_pct: float,
    layer0_depth_pct: float,
    knn_k: int,
    preprocess_method: str,
    zero_row_policy: str,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, LocalChart],
    dict[str, LocalChart],
    dict[str, LocalChart],
    dict[str, float],
]:
    n = len(scenario.prompts)
    body_ids = tuple(sorted(embeddings_by_body_and_depth.keys()))
    raw_d: dict[str, np.ndarray] = {}
    raw_l0: dict[str, np.ndarray] = {}
    charts_d: dict[str, LocalChart] = {}
    charts_l0: dict[str, LocalChart] = {}
    charts_novel: dict[str, LocalChart] = {}
    retentions: dict[str, float] = {}

    for bid in body_ids:
        arr_d = _extract_embedding_array(
            embeddings_by_body_and_depth[bid][analysis_depth_pct],
            expected_n=n,
            anchor_ids=scenario.anchor_ids,
            label=f"{scenario.scenario_id}/{bid}/d{analysis_depth_pct:g}",
        )
        arr_0 = _extract_embedding_array(
            embeddings_by_body_and_depth[bid][layer0_depth_pct],
            expected_n=n,
            anchor_ids=scenario.anchor_ids,
            label=f"{scenario.scenario_id}/{bid}/d{layer0_depth_pct:g}",
        )
        raw_d[bid] = arr_d
        raw_l0[bid] = arr_0

        proc_d = preprocess_embeddings(
            arr_d, method=preprocess_method, zero_row_policy=zero_row_policy
        )
        proc_0 = preprocess_embeddings(
            arr_0, method=preprocess_method, zero_row_policy=zero_row_policy
        )
        cd = build_local_chart(
            EmbeddingBundle(
                bid, f"d{analysis_depth_pct:g}", scenario.anchor_ids, proc_d
            ),
            k=knn_k,
            metric="cosine",
            mutual_only=False,
        )
        c0 = build_local_chart(
            EmbeddingBundle(
                bid, f"d{layer0_depth_pct:g}", scenario.anchor_ids, proc_0
            ),
            k=knn_k,
            metric="cosine",
            mutual_only=False,
        )
        c_nov, ret = mask_layer0_edges(cd, c0)
        charts_d[bid] = cd
        charts_l0[bid] = c0
        charts_novel[bid] = c_nov
        retentions[bid] = float(ret)

    return raw_d, raw_l0, charts_d, charts_l0, charts_novel, retentions


def evaluate_inductive_pure_ghost_fold(
    raw_d_by_body: Mapping[str, np.ndarray],
    raw_l0_by_body: Mapping[str, np.ndarray],
    body_ids: Sequence[str],
    y_idx: np.ndarray,
    n_classes: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    knn_k: int,
    min_agreement: float,
    preprocess_method: str,
    zero_row_policy: str,
    gamma: float,
) -> tuple[np.ndarray, int, int]:
    """Run one strictly inductive pure-Ghost fold (zero test-to-test edges)."""
    w_ind = _build_inductive_consensus_adjacency_fold(
        raw_d_by_body,
        raw_l0_by_body,
        body_ids,
        train_idx,
        test_idx,
        knn_k=knn_k,
        min_agreement=min_agreement,
        preprocess_method=preprocess_method,
        zero_row_policy=zero_row_policy,
    )
    l_sym = graph_to_sym_normalized_laplacian(w_ind)
    preds, n_iso = _decode_harmonic_single_fold(
        l_sym, y_idx, n_classes, train_idx, test_idx, gamma=gamma
    )
    n_te_tr_edges = int(np.count_nonzero(w_ind[np.ix_(test_idx, train_idx)] > 0.0))
    return preds, n_iso, n_te_tr_edges


def evaluate_pillar2_pure_ghost(
    scenario: ScenarioSpec,
    embeddings_by_body_and_depth: Mapping[str, Mapping[float, np.ndarray]],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    pool_info: Mapping[str, Any],
    *,
    config: ProjectionConfig | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Evaluate Pillar 2: pure-Ghost graph-only readout across 5 conditions + inductive ablation."""
    cfg = ProjectionConfig() if config is None else config
    base_seed = cfg.seed if seed is None else _validate_int_min(seed, "seed", min_value=0)
    y_idx, classes = _encode_targets(scenario)
    n_classes = len(classes)
    n = len(scenario.prompts)
    maj_acc = float(pool_info["majority_acc"])
    body_ids = tuple(sorted(embeddings_by_body_and_depth.keys()))
    if len(body_ids) < 2:
        raise ValueError("Pillar 2 consensus requires at least 2 bodies.")

    raw_d, raw_l0, charts_d, charts_l0, charts_novel, retentions = (
        _build_body_charts_at_depths(
            scenario,
            embeddings_by_body_and_depth,
            analysis_depth_pct=cfg.analysis_depth_pct,
            layer0_depth_pct=cfg.layer0_depth_pct,
            knn_k=cfg.knn_k,
            preprocess_method=cfg.preprocess_method,
            zero_row_policy=cfg.zero_row_policy,
        )
    )

    # 1. Controlled consensus ghost (Layer-0 edges masked).
    ctrl_cons = extract_consensus_ghost(
        world_id=f"{scenario.scenario_id}_ctrl",
        charts=[charts_novel[b] for b in body_ids],
        min_agreement=cfg.min_agreement,
        mutual=True,
        n_permutations=cfg.consensus_n_permutations,
        seed=base_seed + 11,
        mode="jaccard",
    )
    ctrl_ghost = ctrl_cons.ghost
    ctrl_collapsed = ctrl_ghost is None
    w_ctrl = (
        np.zeros((n, n), dtype=np.float64)
        if ctrl_ghost is None
        else ghost_to_symmetric_adjacency(ctrl_ghost)
    )
    ctrl_harm = decode_harmonic_label_prop(
        w_ctrl, y_idx, n_classes, folds, gamma=cfg.harmonic_gamma
    )
    ctrl_eig = decode_laplacian_eigenmap_ridge(
        w_ctrl,
        y_idx,
        n_classes,
        folds,
        n_eigs=cfg.n_laplacian_eigs,
        alpha=cfg.ridge_alpha,
        alpha_grid=cfg.ridge_alpha_grid,
    )

    # 2. Raw consensus ghost (unmasked depth charts).
    raw_cons = extract_consensus_ghost(
        world_id=f"{scenario.scenario_id}_raw",
        charts=[charts_d[b] for b in body_ids],
        min_agreement=cfg.min_agreement,
        mutual=True,
        n_permutations=cfg.consensus_n_permutations,
        seed=base_seed + 23,
        mode="jaccard",
    )
    raw_ghost = raw_cons.ghost
    raw_collapsed = raw_ghost is None
    w_raw = (
        np.zeros((n, n), dtype=np.float64)
        if raw_ghost is None
        else ghost_to_symmetric_adjacency(raw_ghost)
    )
    raw_harm = decode_harmonic_label_prop(
        w_raw, y_idx, n_classes, folds, gamma=cfg.harmonic_gamma
    )
    raw_eig = decode_laplacian_eigenmap_ridge(
        w_raw,
        y_idx,
        n_classes,
        folds,
        n_eigs=cfg.n_laplacian_eigs,
        alpha=cfg.ridge_alpha,
        alpha_grid=cfg.ridge_alpha_grid,
    )

    # 3. Single-body controlled graphs (average over individual bodies).
    single_harm_by_body: dict[str, float] = {}
    single_eig_by_body: dict[str, float] = {}
    for bid in body_ids:
        w_b = chart_to_symmetric_adjacency(charts_novel[bid])
        h_b = decode_harmonic_label_prop(
            w_b, y_idx, n_classes, folds, gamma=cfg.harmonic_gamma
        )
        e_b = decode_laplacian_eigenmap_ridge(
            w_b,
            y_idx,
            n_classes,
            folds,
            n_eigs=cfg.n_laplacian_eigs,
            alpha=cfg.ridge_alpha,
            alpha_grid=cfg.ridge_alpha_grid,
        )
        single_harm_by_body[bid] = float(h_b["accuracy"])
        single_eig_by_body[bid] = float(e_b["accuracy"])

    # 4. Layer-0 surface graph (consensus or explicit mean fallback).
    l0_cons = extract_consensus_ghost(
        world_id=f"{scenario.scenario_id}_l0",
        charts=[charts_l0[b] for b in body_ids],
        min_agreement=cfg.min_agreement,
        mutual=True,
        n_permutations=cfg.consensus_n_permutations,
        seed=base_seed + 37,
        mode="jaccard",
    )
    if l0_cons.ghost is not None:
        w_l0 = ghost_to_symmetric_adjacency(l0_cons.ghost)
        l0_graph_source = "consensus_ghost"
        l0_n_edges = int(l0_cons.ghost.n_edges)
    else:
        w_l0 = sum(chart_to_symmetric_adjacency(charts_l0[b]) for b in body_ids) / float(
            len(body_ids)
        )
        l0_graph_source = "mean_individual_charts"
        l0_n_edges = int(np.count_nonzero(w_l0 > 0.0))
    l0_harm = decode_harmonic_label_prop(
        w_l0, y_idx, n_classes, folds, gamma=cfg.harmonic_gamma
    )
    l0_eig = decode_laplacian_eigenmap_ridge(
        w_l0,
        y_idx,
        n_classes,
        folds,
        n_eigs=cfg.n_laplacian_eigs,
        alpha=cfg.ridge_alpha,
        alpha_grid=cfg.ridge_alpha_grid,
    )

    # 5. Degree-preserving Rewired Null of controlled consensus ghost.
    null_harm_accs: list[float] = []
    null_eig_accs: list[float] = []
    if ctrl_ghost is not None:
        for r_idx in range(cfg.n_graph_nulls):
            null_g = make_rewired_null_ghost(
                ctrl_ghost,
                seed=base_seed + 503 + r_idx * 17,
                mode="degree_preserving",
            )
            w_null = ghost_to_symmetric_adjacency(null_g)
            nh = decode_harmonic_label_prop(
                w_null, y_idx, n_classes, folds, gamma=cfg.harmonic_gamma
            )
            ne = decode_laplacian_eigenmap_ridge(
                w_null,
                y_idx,
                n_classes,
                folds,
                n_eigs=cfg.n_laplacian_eigs,
                alpha=cfg.ridge_alpha,
                alpha_grid=cfg.ridge_alpha_grid,
            )
            null_harm_accs.append(float(nh["accuracy"]))
            null_eig_accs.append(float(ne["accuracy"]))
    else:
        null_harm_accs.append(float(ctrl_harm["accuracy"]))
        null_eig_accs.append(float(ctrl_eig["accuracy"]))

    # 6. Mandatory inductive sanity ablation (zero test-to-test edges).
    ind_preds = np.full(n, -1, dtype=np.int64)
    ind_iso_total = 0
    ind_te_tr_edges_total = 0
    for tr, te in folds:
        p_ind, iso_f, e_cnt = evaluate_inductive_pure_ghost_fold(
            raw_d,
            raw_l0,
            body_ids,
            y_idx,
            n_classes,
            tr,
            te,
            knn_k=cfg.knn_k,
            min_agreement=cfg.min_agreement,
            preprocess_method=cfg.preprocess_method,
            zero_row_policy=cfg.zero_row_policy,
            gamma=cfg.harmonic_gamma,
        )
        ind_preds[te] = p_ind
        ind_iso_total += iso_f
        ind_te_tr_edges_total += e_cnt
    ind_harm_acc = float(np.mean(ind_preds == y_idx))

    ctrl_h_acc = float(ctrl_harm["accuracy"])
    ctrl_e_acc = float(ctrl_eig["accuracy"])
    null_h_mean = _safe_mean(null_harm_accs)
    null_e_mean = _safe_mean(null_eig_accs)

    return {
        "scenario_id": scenario.scenario_id,
        "pool": str(pool_info["pool"]),
        "majority_acc": maj_acc,
        "controlled_collapsed": bool(ctrl_collapsed),
        "controlled_n_edges": 0 if ctrl_ghost is None else int(ctrl_ghost.n_edges),
        "raw_collapsed": bool(raw_collapsed),
        "raw_n_edges": 0 if raw_ghost is None else int(raw_ghost.n_edges),
        "layer0_graph_source": l0_graph_source,
        "layer0_n_edges": int(l0_n_edges),
        "mean_novel_edge_retention": _safe_mean(list(retentions.values())),
        # Primary pre-registered pure-Ghost readout (harmonic) + secondary eigenmap.
        "controlled_harmonic_acc": ctrl_h_acc,
        "controlled_eigenmap_acc": ctrl_e_acc,
        "controlled_harmonic_norm_acc": chance_normalized_accuracy(ctrl_h_acc, maj_acc),
        "controlled_isolated_fallback_ratio": float(ctrl_harm["isolated_fallback_ratio"]),
        "raw_harmonic_acc": float(raw_harm["accuracy"]),
        "raw_eigenmap_acc": float(raw_eig["accuracy"]),
        "single_body_harmonic_acc": _safe_mean(list(single_harm_by_body.values())),
        "single_body_eigenmap_acc": _safe_mean(list(single_eig_by_body.values())),
        "single_body_harmonic_by_body": single_harm_by_body,
        "layer0_graph_harmonic_acc": float(l0_harm["accuracy"]),
        "layer0_graph_eigenmap_acc": float(l0_eig["accuracy"]),
        "rewired_null_harmonic_acc": null_h_mean,
        "rewired_null_harmonic_std": _safe_std(null_harm_accs),
        "rewired_null_eigenmap_acc": null_e_mean,
        "gain_vs_rewired_null_harmonic": float(ctrl_h_acc - null_h_mean),
        "gain_vs_layer0_harmonic": float(ctrl_h_acc - float(l0_harm["accuracy"])),
        "inductive_controlled_harmonic_acc": ind_harm_acc,
        "inductive_isolated_fallback_ratio": float(ind_iso_total / max(n, 1)),
        "inductive_total_test_to_train_edges": int(ind_te_tr_edges_total),
    }


# ---------------------------------------------------------------------------
# E. Pillar 3 — Cross-Architecture LOMO 0-Backprop Spectral Projection
# ---------------------------------------------------------------------------


def _single_chart_to_ghost(chart: LocalChart, world_id: str) -> GhostGraph | None:
    w = chart_to_symmetric_adjacency(chart)
    src, dst = np.nonzero(w > 0.0)
    if src.size == 0:
        return None
    adj = np.column_stack((src, dst)).astype(np.int64)
    ew = w[src, dst].astype(np.float64)
    return GhostGraph(
        world_id=world_id,
        anchor_ids=chart.anchor_ids,
        source_ids=(chart.source_id,),
        adjacency_indices=adj,
        edge_weights=ew,
        null_baseline_mean=0.0,
        null_baseline_std=0.0,
        calibrated_alignment_score=0.0,
    )


def evaluate_pillar3_lomo_projection(
    scenario: ScenarioSpec,
    embeddings_by_body_and_depth: Mapping[str, Mapping[float, np.ndarray]],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    pool_info: Mapping[str, Any],
    *,
    body_families: Mapping[str, str] | None = None,
    config: ProjectionConfig | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Evaluate Pillar 3: Leave-One-Model-Out 0-backprop spectral projection."""
    cfg = ProjectionConfig() if config is None else config
    base_seed = cfg.seed if seed is None else _validate_int_min(seed, "seed", min_value=0)
    y_idx, classes = _encode_targets(scenario)
    n_classes = len(classes)
    n = len(scenario.prompts)
    body_ids = tuple(sorted(embeddings_by_body_and_depth.keys()))
    if len(body_ids) < 2:
        raise ValueError("Pillar 3 LOMO projection requires at least 2 bodies.")

    raw_d, raw_l0, _, charts_l0, charts_novel, _ = _build_body_charts_at_depths(
        scenario,
        embeddings_by_body_and_depth,
        analysis_depth_pct=cfg.analysis_depth_pct,
        layer0_depth_pct=cfg.layer0_depth_pct,
        knn_k=cfg.knn_k,
        preprocess_method=cfg.preprocess_method,
        zero_row_policy=cfg.zero_row_policy,
    )

    lam_def = float(cfg.lomo_default_lambda)
    per_target: dict[str, dict[str, Any]] = {}
    unproj_list: list[float] = []
    lomo_list: list[float] = []
    self_list: list[float] = []
    l0_list: list[float] = []
    null_list: list[float] = []
    ind_lomo_list: list[float] = []
    sweep_accum: dict[str, list[float]] = {
        _format_float_key(lv): [] for lv in cfg.lomo_lambda_grid
    }

    for t_idx, target_body in enumerate(body_ids):
        donor_bodies = tuple(b for b in body_ids if b != target_body)
        h_target = raw_d[target_body]

        # Build donor-only controlled Ghost G_lomo (zero target_body participation).
        if len(donor_bodies) >= 2:
            lomo_cons = extract_consensus_ghost(
                world_id=f"{scenario.scenario_id}_lomo_ex_{target_body}",
                charts=[charts_novel[b] for b in donor_bodies],
                min_agreement=cfg.min_agreement,
                mutual=True,
                n_permutations=cfg.consensus_n_permutations,
                seed=base_seed + 701 + t_idx * 41,
                mode="jaccard",
            )
            g_lomo = lomo_cons.ghost
        else:
            g_lomo = _single_chart_to_ghost(
                charts_novel[donor_bodies[0]],
                world_id=f"{scenario.scenario_id}_lomo_ex_{target_body}",
            )

        if g_lomo is not None and target_body in g_lomo.source_ids:
            raise ValueError(
                f"LOMO leakage detected: target_body {target_body!r} found in G_lomo.source_ids."
            )

        lomo_collapsed = g_lomo is None
        w_lomo = (
            np.zeros((n, n), dtype=np.float64)
            if g_lomo is None
            else ghost_to_symmetric_adjacency(g_lomo)
        )
        l_lomo = graph_to_sym_normalized_laplacian(w_lomo)

        # Control 1: Self controlled chart.
        w_self = chart_to_symmetric_adjacency(charts_novel[target_body])
        l_self = graph_to_sym_normalized_laplacian(w_self)

        # Control 2: Donor-only Layer-0 surface graph (zero target_body participation).
        if len(donor_bodies) >= 2:
            l0_d_cons = extract_consensus_ghost(
                world_id=f"{scenario.scenario_id}_l0_ex_{target_body}",
                charts=[charts_l0[b] for b in donor_bodies],
                min_agreement=cfg.min_agreement,
                mutual=True,
                n_permutations=cfg.consensus_n_permutations,
                seed=base_seed + 809 + t_idx * 43,
                mode="jaccard",
            )
            if l0_d_cons.ghost is not None:
                w_l0_donor = ghost_to_symmetric_adjacency(l0_d_cons.ghost)
            else:
                w_l0_donor = sum(
                    chart_to_symmetric_adjacency(charts_l0[b]) for b in donor_bodies
                ) / float(len(donor_bodies))
        else:
            w_l0_donor = chart_to_symmetric_adjacency(charts_l0[donor_bodies[0]])
        l_l0_donor = graph_to_sym_normalized_laplacian(w_l0_donor)

        # Evaluate unprojected baseline (lambda == 0.0).
        unproj_res = fit_predict_dual_ridge_cv(
            h_target,
            y_idx,
            n_classes,
            folds,
            alpha=cfg.ridge_alpha,
            alpha_grid=cfg.ridge_alpha_grid,
        )
        unproj_acc = float(unproj_res["accuracy"])

        # Evaluate full lambda_sweep on G_lomo.
        lambda_sweep: dict[str, float] = {}
        lomo_def_acc: float | None = None
        for lam_val in cfg.lomo_lambda_grid:
            lkey = _format_float_key(lam_val)
            if math.isclose(lam_val, 0.0, rel_tol=0.0, abs_tol=1e-12):
                acc_l = unproj_acc
            else:
                h_proj = spectral_project_embeddings(h_target, l_lomo, lam_val)
                res_l = fit_predict_dual_ridge_cv(
                    h_proj,
                    y_idx,
                    n_classes,
                    folds,
                    alpha=cfg.ridge_alpha,
                    alpha_grid=cfg.ridge_alpha_grid,
                )
                acc_l = float(res_l["accuracy"])
            lambda_sweep[lkey] = acc_l
            sweep_accum[lkey].append(acc_l)
            if math.isclose(lam_val, lam_def, rel_tol=1e-9, abs_tol=1e-12):
                lomo_def_acc = acc_l

        if lomo_def_acc is None:
            raise ValueError(
                f"lomo_default_lambda={lam_def} was not evaluated in lambda_sweep."
            )

        # Controls evaluated strictly at pre-registered lomo_default_lambda.
        h_self = spectral_project_embeddings(h_target, l_self, lam_def)
        self_acc = float(
            fit_predict_dual_ridge_cv(
                h_self,
                y_idx,
                n_classes,
                folds,
                alpha=cfg.ridge_alpha,
                alpha_grid=cfg.ridge_alpha_grid,
            )["accuracy"]
        )

        h_l0 = spectral_project_embeddings(h_target, l_l0_donor, lam_def)
        l0_acc = float(
            fit_predict_dual_ridge_cv(
                h_l0,
                y_idx,
                n_classes,
                folds,
                alpha=cfg.ridge_alpha,
                alpha_grid=cfg.ridge_alpha_grid,
            )["accuracy"]
        )

        null_accs: list[float] = []
        if g_lomo is not None:
            for r_idx in range(cfg.n_graph_nulls):
                null_g = make_rewired_null_ghost(
                    g_lomo,
                    seed=base_seed + 907 + t_idx * 59 + r_idx * 13,
                    mode="degree_preserving",
                )
                l_null = graph_to_sym_normalized_laplacian(
                    ghost_to_symmetric_adjacency(null_g)
                )
                h_null = spectral_project_embeddings(h_target, l_null, lam_def)
                null_accs.append(
                    float(
                        fit_predict_dual_ridge_cv(
                            h_null,
                            y_idx,
                            n_classes,
                            folds,
                            alpha=cfg.ridge_alpha,
                            alpha_grid=cfg.ridge_alpha_grid,
                        )["accuracy"]
                    )
                )
        else:
            null_accs.append(unproj_acc)
        null_mean = _safe_mean(null_accs)

        # Inductive LOMO sanity check: fold-wise zero-test-to-test-edge donor L_ind + train-centered H.
        ind_preds = np.full(n, -1, dtype=np.int64)
        for tr, te in folds:
            w_ind_donor = _build_inductive_consensus_adjacency_fold(
                raw_d,
                raw_l0,
                donor_bodies,
                tr,
                te,
                knn_k=cfg.knn_k,
                min_agreement=cfg.min_agreement,
                preprocess_method=cfg.preprocess_method,
                zero_row_policy=cfg.zero_row_policy,
            )
            l_ind_donor = graph_to_sym_normalized_laplacian(w_ind_donor)
            mu_tr = np.mean(h_target[tr], axis=0, keepdims=True)
            h_centered = h_target - mu_tr
            h_ind_proj = spectral_project_embeddings(h_centered, l_ind_donor, lam_def)
            p_f, _ = fit_predict_dual_ridge_fold(
                h_ind_proj[tr],
                y_idx[tr],
                h_ind_proj[te],
                n_classes,
                alpha=cfg.ridge_alpha,
                alpha_grid=cfg.ridge_alpha_grid,
            )
            ind_preds[te] = p_f
        ind_lomo_acc = float(np.mean(ind_preds == y_idx))

        entry: dict[str, Any] = {
            "target_body": target_body,
            "donor_bodies": list(donor_bodies),
            "lomo_n_donor_bodies": int(len(donor_bodies)),
            "lomo_collapsed": bool(lomo_collapsed),
            "lomo_n_edges": 0 if g_lomo is None else int(g_lomo.n_edges),
            "default_lambda": lam_def,
            "unprojected_acc": unproj_acc,
            "lomo_controlled_acc": float(lomo_def_acc),
            "self_controlled_acc": self_acc,
            "layer0_graph_lomo_acc": l0_acc,
            "rewired_null_lomo_acc": null_mean,
            "rewired_null_lomo_std": _safe_std(null_accs),
            "inductive_lomo_controlled_acc": ind_lomo_acc,
            "gain_vs_unprojected": float(lomo_def_acc - unproj_acc),
            "gain_vs_rewired_null": float(lomo_def_acc - null_mean),
            "gain_vs_layer0": float(lomo_def_acc - l0_acc),
            "lambda_sweep": lambda_sweep,
        }
        if body_families is not None:
            t_fam = str(body_families.get(target_body, "unknown"))
            d_fams = [str(body_families.get(b, "unknown")) for b in donor_bodies]
            entry["target_family"] = t_fam
            entry["donor_families"] = d_fams
            entry["all_donors_cross_family"] = all(f != t_fam for f in d_fams)
            entry["any_donor_cross_family"] = any(f != t_fam for f in d_fams)

        per_target[target_body] = entry
        unproj_list.append(unproj_acc)
        lomo_list.append(float(lomo_def_acc))
        self_list.append(self_acc)
        l0_list.append(l0_acc)
        null_list.append(null_mean)
        ind_lomo_list.append(ind_lomo_acc)

    mean_unproj = _safe_mean(unproj_list)
    mean_lomo = _safe_mean(lomo_list)
    mean_null = _safe_mean(null_list)
    mean_l0 = _safe_mean(l0_list)

    return {
        "scenario_id": scenario.scenario_id,
        "pool": str(pool_info["pool"]),
        "default_lambda": lam_def,
        "mean_unprojected_acc": mean_unproj,
        "mean_lomo_controlled_acc": mean_lomo,
        "mean_self_controlled_acc": _safe_mean(self_list),
        "mean_layer0_graph_lomo_acc": mean_l0,
        "mean_rewired_null_lomo_acc": mean_null,
        "mean_inductive_lomo_controlled_acc": _safe_mean(ind_lomo_list),
        "mean_gain_vs_unprojected": float(mean_lomo - mean_unproj),
        "mean_gain_vs_rewired_null": float(mean_lomo - mean_null),
        "mean_gain_vs_layer0": float(mean_lomo - mean_l0),
        "mean_lambda_sweep": {k: _safe_mean(v) for k, v in sweep_accum.items()},
        "per_target_body": per_target,
    }


# ---------------------------------------------------------------------------
# F. Pillar 4 — Sheaf Action Operator Generalization & Corruption Collapse
# ---------------------------------------------------------------------------


def _fit_train_svd_right_basis(
    x_train_centered: np.ndarray,
    stalk_dim: int,
) -> np.ndarray:
    """Fit deterministic sign-fixed economy SVD right singular vectors on train fold only."""
    dim = int(x_train_centered.shape[1])
    scale = float(np.max(np.abs(x_train_centered)))
    if not math.isfinite(scale) or scale <= _SCALE_EPS:
        return np.zeros((dim, 0), dtype=np.float64)

    _, _, vt = np.linalg.svd(x_train_centered / scale, full_matrices=False)
    r_eff = min(int(stalk_dim), int(vt.shape[0]))
    vt_r = vt[:r_eff].copy()
    max_cols = np.argmax(np.abs(vt_r), axis=1)
    pivots = vt_r[np.arange(r_eff), max_cols]
    signs = np.where(pivots < 0.0, -1.0, 1.0)
    vt_r *= signs[:, None]
    return vt_r.T.astype(np.float64, copy=False)


def _project_to_stalk_coords(
    x_centered: np.ndarray,
    v_basis: np.ndarray,
    stalk_dim: int,
) -> np.ndarray:
    out = np.zeros((x_centered.shape[0], stalk_dim), dtype=np.float64)
    r_eff = int(v_basis.shape[1])
    if r_eff > 0:
        out[:, :r_eff] = x_centered @ v_basis
    return out


def _evaluate_transition_predictions(
    z_pred: np.ndarray,
    z_true: np.ndarray,
    cand_pool: np.ndarray,
    true_cand_pos: np.ndarray,
) -> dict[str, float]:
    pred_norms = np.linalg.norm(z_pred, axis=1)
    true_norms = np.linalg.norm(z_true, axis=1)
    cos_denom = np.maximum(pred_norms * true_norms, _EPS)
    cos_sims = np.clip(np.sum(z_pred * z_true, axis=1) / cos_denom, -1.0, 1.0)
    mean_cos = float(np.mean(cos_sims))

    diff = z_pred - z_true
    ss_res = float(np.sum(diff * diff))
    ss_tot = float(np.sum(z_true * z_true))
    r2 = float(1.0 - ss_res / max(ss_tot, _EPS))

    cand_norms = np.maximum(np.linalg.norm(cand_pool, axis=1), _EPS)
    cand_unit = cand_pool / cand_norms[:, None]
    pred_unit = z_pred / np.maximum(pred_norms[:, None], _EPS)
    sim_mat = pred_unit @ cand_unit.T
    row_idx = np.arange(z_pred.shape[0])
    true_sims = sim_mat[row_idx, true_cand_pos].copy()
    sim_mat[row_idx, true_cand_pos] = -np.inf
    other_max = np.max(sim_mat, axis=1)
    # Require strictly positive predicted norm & strictly highest similarity (no tie gaming).
    nn_top1 = float(np.mean((pred_norms > _SCALE_EPS) & (true_sims > other_max)))

    return {
        "mean_cosine_sim": mean_cos,
        "r2": r2,
        "nn_top1_acc": nn_top1,
    }


def _evaluate_sheaf_body_folds(
    scenario: ScenarioSpec,
    body_id: str,
    x_raw: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    stalk_dim: int,
    n_action_nulls: int,
    seed: int,
) -> dict[str, Any]:
    if scenario.transitions is None or scenario.action_labels is None:
        raise ValueError(
            f"Scenario {scenario.scenario_id!r} lacks transitions or action_labels."
        )
    trans = np.asarray(scenario.transitions, dtype=np.int64)
    n_actions = len(scenario.action_labels)
    d = int(stalk_dim)

    cond_names = (
        "sheaf_orthogonal",
        "translation_only",
        "raw_identity",
        "rewired_action_null",
    )
    accum: dict[str, dict[str, list[float]]] = {
        cname: {"mean_cosine_sim": [], "r2": [], "nn_top1_acc": []}
        for cname in cond_names
    }
    min_train_cov = 1.0
    all_action_centered = True

    for f_idx, (train_idx, test_idx) in enumerate(folds):
        tr_set = set(train_idx.tolist())
        te_set = set(test_idx.tolist())

        tr_mask = np.asarray(
            [(int(u) in tr_set and int(v) in tr_set) for u, v in zip(trans[:, 0], trans[:, 2])],
            dtype=bool,
        )
        te_mask = np.asarray(
            [(int(u) in te_set and int(v) in te_set) for u, v in zip(trans[:, 0], trans[:, 2])],
            dtype=bool,
        )
        if int(np.count_nonzero(tr_mask)) + int(np.count_nonzero(te_mask)) != int(trans.shape[0]):
            raise ValueError(
                f"Cross-fold transition leakage detected in {scenario.scenario_id!r} fold {f_idx}."
            )
        train_trans = trans[tr_mask]
        test_trans = trans[te_mask]
        if train_trans.shape[0] < 1 or test_trans.shape[0] < 1:
            raise ValueError(
                f"Empty train or test transitions in {scenario.scenario_id!r} fold {f_idx}."
            )

        expected_tr_src = [
            int(i) for i in train_idx.tolist() if scenario.prompts[int(i)].action_idx is None
        ]
        tr_cov, _ = compute_transition_edge_coverage(
            train_trans,
            n_actions,
            expected_src_indices=expected_tr_src if len(expected_tr_src) > 0 else None,
        )
        if tr_cov < min_train_cov:
            min_train_cov = float(tr_cov)
        if tr_cov < 1.0:
            raise ValueError(
                f"Train-fold transition edge_coverage must equal 1.0 in {scenario.scenario_id!r} "
                f"fold {f_idx} (got {tr_cov:.6f})."
            )

        # 1. Global train-only centering & SVD (for raw_identity baseline).
        mu_glob = np.mean(x_raw[train_idx], axis=0, keepdims=True)
        x_tr_glob = x_raw[train_idx] - mu_glob
        x_te_glob = x_raw[test_idx] - mu_glob
        v_glob = _fit_train_svd_right_basis(x_tr_glob, d)
        s_tr = _project_to_stalk_coords(x_tr_glob, v_glob, d)
        s_te = _project_to_stalk_coords(x_te_glob, v_glob, d)
        s_scale = float(np.max(np.abs(s_tr)))
        if s_scale > _SCALE_EPS:
            s_tr_norm = s_tr / s_scale
            s_te_norm = s_te / s_scale
        else:
            s_tr_norm = s_tr
            s_te_norm = s_te

        # 2. Per-action train-only centering & SVD (for sheaf, translation, rewired null).
        tr_src_nodes = sorted({int(u) for u in train_trans[:, 0].tolist()})
        te_src_nodes = sorted({int(u) for u in test_trans[:, 0].tolist()})
        tr_dst_by_act = [
            sorted({int(v) for v in train_trans[train_trans[:, 1] == a, 2].tolist()})
            for a in range(n_actions)
        ]
        te_dst_by_act = [
            sorted({int(v) for v in test_trans[test_trans[:, 1] == a, 2].tolist()})
            for a in range(n_actions)
        ]

        tr_groups = [set(tr_src_nodes)] + [set(g) for g in tr_dst_by_act]
        te_groups = [set(te_src_nodes)] + [set(g) for g in te_dst_by_act]
        disjoint_tr = sum(len(g) for g in tr_groups) == len(set().union(*tr_groups))
        disjoint_te = sum(len(g) for g in te_groups) == len(set().union(*te_groups))
        non_empty_tr = all(len(g) >= 1 for g in tr_groups)

        x_act = x_raw.copy()
        if disjoint_tr and disjoint_te and non_empty_tr:
            mu_src = np.mean(x_raw[tr_src_nodes], axis=0)
            x_act[tr_src_nodes] -= mu_src
            if len(te_src_nodes) > 0:
                x_act[te_src_nodes] -= mu_src
            for a in range(n_actions):
                mu_a = np.mean(x_raw[tr_dst_by_act[a]], axis=0)
                x_act[tr_dst_by_act[a]] -= mu_a
                if len(te_dst_by_act[a]) > 0:
                    x_act[te_dst_by_act[a]] -= mu_a
            assigned = set().union(*tr_groups, *te_groups)
            for idx_other in range(x_raw.shape[0]):
                if idx_other not in assigned:
                    x_act[idx_other] -= mu_glob[0]
        else:
            all_action_centered = False
            x_act -= mu_glob

        v_act = _fit_train_svd_right_basis(x_act[train_idx], d)
        z_tr = _project_to_stalk_coords(x_act[train_idx], v_act, d)
        z_te = _project_to_stalk_coords(x_act[test_idx], v_act, d)
        z_scale = float(np.max(np.abs(z_tr)))
        if z_scale > _SCALE_EPS:
            z_tr_norm = z_tr / z_scale
            z_te_norm = z_te / z_scale
        else:
            z_tr_norm = z_tr
            z_te_norm = z_te

        # 3. Fit 0-backprop Orthogonal Sheaf strictly on train_trans & z_tr_norm.
        g2tr = {int(g): idx for idx, g in enumerate(train_idx.tolist())}
        local_tr_trans = np.asarray(
            [(g2tr[int(u)], int(a), g2tr[int(v)]) for u, a, v in train_trans],
            dtype=np.int64,
        )
        sheaf = build_action_typed_transition_sheaf(
            world_id=f"{scenario.scenario_id}__{body_id}__f{f_idx}",
            anchor_ids=np.arange(int(train_idx.size), dtype=np.int64),
            transitions=local_tr_trans,
            action_labels=scenario.action_labels,
            stalk_dim=d,
            transport_kind="orthogonal",
            state_features=z_tr_norm,
            seed=seed + f_idx * 101,
        )
        q_ops = sheaf.action_transforms  # (A, d, d)

        # 4. Evaluate on held-out test_trans.
        g2te = {int(g): idx for idx, g in enumerate(test_idx.tolist())}
        te_u = np.asarray([g2te[int(u)] for u in test_trans[:, 0]], dtype=np.int64)
        te_a = np.asarray(test_trans[:, 1], dtype=np.int64)
        te_v = np.asarray([g2te[int(v)] for v in test_trans[:, 2]], dtype=np.int64)

        unique_te_dst = np.asarray(
            sorted({int(v) for v in te_v.tolist()}), dtype=np.int64
        )
        dst_to_pos = {int(v): pos for pos, v in enumerate(unique_te_dst.tolist())}
        true_pos = np.asarray([dst_to_pos[int(v)] for v in te_v.tolist()], dtype=np.int64)

        # Sheaf orthogonal prediction: z_hat = z_u @ Q_a.T
        z_pred_sheaf = np.einsum("ti,tji->tj", z_te_norm[te_u], q_ops[te_a])
        m_sheaf = _evaluate_transition_predictions(
            z_pred_sheaf, z_te_norm[te_v], z_te_norm[unique_te_dst], true_pos
        )
        for mk, mv in m_sheaf.items():
            accum["sheaf_orthogonal"][mk].append(mv)

        # Translation-only baseline: z_hat = z_u (pure action mean shift in centered coords).
        m_trans = _evaluate_transition_predictions(
            z_te_norm[te_u], z_te_norm[te_v], z_te_norm[unique_te_dst], true_pos
        )
        for mk, mv in m_trans.items():
            accum["translation_only"][mk].append(mv)

        # Raw identity baseline: s_hat = s_u (globally centered, no action shift or rotation).
        m_raw = _evaluate_transition_predictions(
            s_te_norm[te_u], s_te_norm[te_v], s_te_norm[unique_te_dst], true_pos
        )
        for mk, mv in m_raw.items():
            accum["raw_identity"][mk].append(mv)

        # Rewired-action null: permute action labels on train_trans and refit Q_a_null.
        null_rng = np.random.default_rng(seed + 4001 + f_idx * 131)
        null_cos: list[float] = []
        null_r2: list[float] = []
        null_top1: list[float] = []
        for n_i in range(n_action_nulls):
            perm_tr = local_tr_trans.copy()
            perm_tr[:, 1] = null_rng.permutation(local_tr_trans[:, 1])
            null_sheaf = build_action_typed_transition_sheaf(
                world_id=f"{scenario.scenario_id}__{body_id}__f{f_idx}__null{n_i}",
                anchor_ids=np.arange(int(train_idx.size), dtype=np.int64),
                transitions=perm_tr,
                action_labels=scenario.action_labels,
                stalk_dim=d,
                transport_kind="orthogonal",
                state_features=z_tr_norm,
                seed=seed + 5003 + f_idx * 131 + n_i,
            )
            q_null = null_sheaf.action_transforms
            z_pred_null = np.einsum("ti,tji->tj", z_te_norm[te_u], q_null[te_a])
            m_null = _evaluate_transition_predictions(
                z_pred_null, z_te_norm[te_v], z_te_norm[unique_te_dst], true_pos
            )
            null_cos.append(m_null["mean_cosine_sim"])
            null_r2.append(m_null["r2"])
            null_top1.append(m_null["nn_top1_acc"])

        accum["rewired_action_null"]["mean_cosine_sim"].append(_safe_mean(null_cos))
        accum["rewired_action_null"]["r2"].append(_safe_mean(null_r2))
        accum["rewired_action_null"]["nn_top1_acc"].append(_safe_mean(null_top1))

    summary_conds = {
        cname: {mk: _safe_mean(mv) for mk, mv in mdict.items()}
        for cname, mdict in accum.items()
    }
    return {
        "min_train_edge_coverage": float(min_train_cov),
        "action_centered": bool(all_action_centered),
        "conditions": summary_conds,
        "delta_vs_translation_cosine": float(
            summary_conds["sheaf_orthogonal"]["mean_cosine_sim"]
            - summary_conds["translation_only"]["mean_cosine_sim"]
        ),
    }


def evaluate_pillar4_sheaf_generalization(
    scenarios: Sequence[ScenarioSpec],
    activations_by_scenario: Mapping[str, Mapping[str, Mapping[float, Any]]],
    folds_by_scenario: Mapping[str, Sequence[tuple[np.ndarray, np.ndarray]]],
    pool_by_scenario: Mapping[str, Mapping[str, Any]],
    *,
    config: ProjectionConfig | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Evaluate Pillar 4: held-out Sheaf transition generalization & corruption collapse."""
    cfg = ProjectionConfig() if config is None else config
    base_seed = cfg.seed if seed is None else _validate_int_min(seed, "seed", min_value=0)

    per_scenario: dict[str, dict[str, Any]] = {}
    min_train_edge_coverage: float | None = None

    normal_sheaf_cos: list[float] = []
    normal_trans_cos: list[float] = []
    normal_raw_cos: list[float] = []
    normal_null_cos: list[float] = []
    normal_deltas: list[float] = []
    normal_nn_top1: list[float] = []
    normal_r2: list[float] = []

    corrupt_sheaf_cos: list[float] = []
    corrupt_trans_cos: list[float] = []
    corrupt_raw_cos: list[float] = []
    corrupt_null_cos: list[float] = []
    corrupt_deltas: list[float] = []
    corrupt_nn_top1: list[float] = []
    corrupt_r2: list[float] = []

    comm_sheaf_cos: list[float] = []
    noncomm_sheaf_cos: list[float] = []

    for s_idx, sc in enumerate(scenarios):
        pinfo = pool_by_scenario[sc.scenario_id]
        pool = str(pinfo["pool"])
        if not sc.is_state_tracking or sc.transitions is None or sc.action_labels is None:
            continue
        if pool not in ("primary_state_normal", "anomaly_state_corrupt"):
            continue

        sc_acts = activations_by_scenario[sc.scenario_id]
        body_ids = tuple(sorted(sc_acts.keys()))
        folds = folds_by_scenario[sc.scenario_id]
        n = len(sc.prompts)

        per_body: dict[str, dict[str, Any]] = {}
        cond_names = (
            "sheaf_orthogonal",
            "translation_only",
            "raw_identity",
            "rewired_action_null",
        )
        b_accum: dict[str, dict[str, list[float]]] = {
            c: {"mean_cosine_sim": [], "r2": [], "nn_top1_acc": []}
            for c in cond_names
        }
        sc_min_cov = 1.0

        for b_idx, bid in enumerate(body_ids):
            x_raw = _extract_embedding_array(
                sc_acts[bid][cfg.analysis_depth_pct],
                expected_n=n,
                anchor_ids=sc.anchor_ids,
                label=f"{sc.scenario_id}/{bid}/d{cfg.analysis_depth_pct:g}",
            )
            bres = _evaluate_sheaf_body_folds(
                sc,
                bid,
                x_raw,
                folds,
                stalk_dim=cfg.stalk_dim,
                n_action_nulls=cfg.n_action_nulls,
                seed=base_seed + 10007 + s_idx * 313 + b_idx * 47,
            )
            per_body[bid] = bres
            sc_min_cov = min(sc_min_cov, float(bres["min_train_edge_coverage"]))
            for c in cond_names:
                for mk in ("mean_cosine_sim", "r2", "nn_top1_acc"):
                    b_accum[c][mk].append(float(bres["conditions"][c][mk]))

        if min_train_edge_coverage is None or sc_min_cov < min_train_edge_coverage:
            min_train_edge_coverage = float(sc_min_cov)

        sc_conds = {
            c: {mk: _safe_mean(mv) for mk, mv in mdict.items()}
            for c, mdict in b_accum.items()
        }
        s_cos = float(sc_conds["sheaf_orthogonal"]["mean_cosine_sim"])
        t_cos = float(sc_conds["translation_only"]["mean_cosine_sim"])
        r_cos = float(sc_conds["raw_identity"]["mean_cosine_sim"])
        n_cos = float(sc_conds["rewired_action_null"]["mean_cosine_sim"])
        delta_cos = float(s_cos - t_cos)
        s_top1 = float(sc_conds["sheaf_orthogonal"]["nn_top1_acc"])
        s_r2 = float(sc_conds["sheaf_orthogonal"]["r2"])

        per_scenario[sc.scenario_id] = {
            "scenario_id": sc.scenario_id,
            "pool": pool,
            "algebra_class": sc.algebra_class,
            "min_train_edge_coverage": float(sc_min_cov),
            "conditions": sc_conds,
            "delta_vs_translation_cosine": delta_cos,
            "per_body": per_body,
        }

        if pool == "primary_state_normal":
            normal_sheaf_cos.append(s_cos)
            normal_trans_cos.append(t_cos)
            normal_raw_cos.append(r_cos)
            normal_null_cos.append(n_cos)
            normal_deltas.append(delta_cos)
            normal_nn_top1.append(s_top1)
            normal_r2.append(s_r2)
            if sc.algebra_class == "commutative":
                comm_sheaf_cos.append(s_cos)
            elif sc.algebra_class == "noncommutative":
                noncomm_sheaf_cos.append(s_cos)
        else:
            corrupt_sheaf_cos.append(s_cos)
            corrupt_trans_cos.append(t_cos)
            corrupt_raw_cos.append(r_cos)
            corrupt_null_cos.append(n_cos)
            corrupt_deltas.append(delta_cos)
            corrupt_nn_top1.append(s_top1)
            corrupt_r2.append(s_r2)

    has_both = len(normal_sheaf_cos) > 0 and len(corrupt_sheaf_cos) > 0
    auroc_cos = (
        float(TwoAxisOODDetector.compute_auroc(normal_sheaf_cos, corrupt_sheaf_cos))
        if has_both
        else None
    )
    auroc_delta = (
        float(TwoAxisOODDetector.compute_auroc(normal_deltas, corrupt_deltas))
        if has_both
        else None
    )
    auroc_top1 = (
        float(TwoAxisOODDetector.compute_auroc(normal_nn_top1, corrupt_nn_top1))
        if has_both
        else None
    )

    return {
        "n_primary_state_normal": int(len(normal_sheaf_cos)),
        "n_anomaly_state_corrupt": int(len(corrupt_sheaf_cos)),
        "min_train_edge_coverage": (
            0.0 if min_train_edge_coverage is None else float(min_train_edge_coverage)
        ),
        "normal_summary": {
            "sheaf_orthogonal_cosine": _safe_mean(normal_sheaf_cos),
            "translation_only_cosine": _safe_mean(normal_trans_cos),
            "raw_identity_cosine": _safe_mean(normal_raw_cos),
            "rewired_action_null_cosine": _safe_mean(normal_null_cos),
            "delta_vs_translation_cosine": _safe_mean(normal_deltas),
            "sheaf_orthogonal_nn_top1_acc": _safe_mean(normal_nn_top1),
            "sheaf_orthogonal_r2": _safe_mean(normal_r2),
            "commutative_sheaf_cosine": (
                None if len(comm_sheaf_cos) == 0 else _safe_mean(comm_sheaf_cos)
            ),
            "noncommutative_sheaf_cosine": (
                None if len(noncomm_sheaf_cos) == 0 else _safe_mean(noncomm_sheaf_cos)
            ),
        },
        "corrupt_summary": {
            "sheaf_orthogonal_cosine": _safe_mean(corrupt_sheaf_cos),
            "translation_only_cosine": _safe_mean(corrupt_trans_cos),
            "raw_identity_cosine": _safe_mean(corrupt_raw_cos),
            "rewired_action_null_cosine": _safe_mean(corrupt_null_cos),
            "delta_vs_translation_cosine": _safe_mean(corrupt_deltas),
            "sheaf_orthogonal_nn_top1_acc": _safe_mean(corrupt_nn_top1),
            "sheaf_orthogonal_r2": _safe_mean(corrupt_r2),
        },
        "normal_vs_corrupt_auroc": auroc_cos,
        "normal_vs_corrupt_delta_auroc": auroc_delta,
        "normal_vs_corrupt_nn_top1_auroc": auroc_top1,
        "per_scenario": per_scenario,
    }


# ---------------------------------------------------------------------------
# G. Pre-Registered Gate Evaluator & End-to-End Pilot Entry Point
# ---------------------------------------------------------------------------


def evaluate_exp17b_gates(
    *,
    max_group_overlap_ratio: float,
    n_primary_state_normal: int,
    n_excluded_in_primary: int,
    primary_majority_acc: float,
    p1_d50_ridge_acc: float,
    p1_d0_ridge_acc: float,
    p1_native_llm_acc: float | None,
    p1_label_permuted_null_acc: float,
    p2_controlled_harmonic_acc: float,
    p2_rewired_null_harmonic_acc: float,
    p2_layer0_graph_harmonic_acc: float,
    p2_inductive_controlled_harmonic_acc: float | None,
    p3_lomo_controlled_acc: float,
    p3_unprojected_acc: float,
    p3_rewired_null_lomo_acc: float,
    p3_layer0_graph_lomo_acc: float,
    p4_min_train_edge_coverage: float,
    p4_normal_sheaf_cosine: float,
    p4_normal_translation_cosine: float,
    p4_normal_raw_identity_cosine: float,
    p4_normal_rewired_action_cosine: float,
    p4_normal_vs_corrupt_auroc: float | None,
    config: ProjectionConfig | None = None,
) -> dict[str, Any]:
    """Evaluate pre-registered ``E17B-G1..G5`` gates honestly without relaxing thresholds."""
    cfg = ProjectionConfig() if config is None else config
    if not isinstance(cfg, ProjectionConfig):
        raise ValueError("config must be a ProjectionConfig instance or None.")

    ind_finite = (
        p2_inductive_controlled_harmonic_acc is not None
        and not isinstance(p2_inductive_controlled_harmonic_acc, bool)
        and math.isfinite(float(p2_inductive_controlled_harmonic_acc))
    )
    g1_pass = bool(
        float(max_group_overlap_ratio) == 0.0
        and int(n_primary_state_normal) > 0
        and int(n_excluded_in_primary) == 0
        and float(p1_label_permuted_null_acc)
        <= float(primary_majority_acc) + cfg.gate_null_margin
        and float(p2_rewired_null_harmonic_acc)
        <= float(primary_majority_acc) + cfg.gate_null_margin
        and ind_finite
        and float(p4_min_train_edge_coverage) == 1.0
    )

    gap_vs_native = (
        None
        if p1_native_llm_acc is None
        else float(p1_d50_ridge_acc - float(p1_native_llm_acc))
    )
    gap_vs_d0 = float(p1_d50_ridge_acc - p1_d0_ridge_acc)
    g2_pass = bool(
        gap_vs_native is not None
        and gap_vs_native >= cfg.gate_min_readout_gap_vs_native
        and gap_vs_d0 >= cfg.gate_min_readout_gap_vs_d0
    )

    p2_gain_null = float(p2_controlled_harmonic_acc - p2_rewired_null_harmonic_acc)
    g3_pass = bool(
        p2_gain_null >= cfg.gate_min_pure_ghost_gain_vs_null
        and float(p2_controlled_harmonic_acc) > float(p2_layer0_graph_harmonic_acc)
    )

    g4_pass = bool(
        float(p3_lomo_controlled_acc) > float(p3_unprojected_acc)
        and float(p3_lomo_controlled_acc) > float(p3_rewired_null_lomo_acc)
        and float(p3_lomo_controlled_acc) > float(p3_layer0_graph_lomo_acc)
    )

    g5_pass = bool(
        float(p4_normal_sheaf_cosine) > float(p4_normal_translation_cosine)
        and float(p4_normal_sheaf_cosine) > float(p4_normal_raw_identity_cosine)
        and float(p4_normal_sheaf_cosine) > float(p4_normal_rewired_action_cosine)
        and p4_normal_vs_corrupt_auroc is not None
        and float(p4_normal_vs_corrupt_auroc) >= cfg.gate_min_sheaf_corrupt_auroc
    )

    n_scientific_passed = int(sum([g2_pass, g3_pass, g4_pass, g5_pass]))
    if not g1_pass:
        verdict = "INVALID"
    elif n_scientific_passed >= 3 and (g2_pass or g3_pass):
        verdict = "STRONG_GO"
    elif n_scientific_passed >= 1:
        verdict = "PARTIAL_GO"
    else:
        verdict = "PIVOT"

    gates: dict[str, dict[str, Any]] = {
        "E17B-G1": {
            "name": "leakage_and_null_hygiene",
            "passed": g1_pass,
            "observed": {
                "max_group_overlap_ratio": float(max_group_overlap_ratio),
                "n_primary_state_normal": int(n_primary_state_normal),
                "n_excluded_in_primary": int(n_excluded_in_primary),
                "primary_majority_acc": float(primary_majority_acc),
                "p1_label_permuted_null_acc": float(p1_label_permuted_null_acc),
                "p2_rewired_null_harmonic_acc": float(p2_rewired_null_harmonic_acc),
                "p2_inductive_controlled_harmonic_acc": (
                    None
                    if not ind_finite
                    else float(p2_inductive_controlled_harmonic_acc)  # type: ignore[arg-type]
                ),
                "p4_min_train_edge_coverage": float(p4_min_train_edge_coverage),
            },
            "criterion": (
                "max_group_overlap_ratio==0.0, n_primary_state_normal>0, "
                "n_excluded_in_primary==0, label_null <= maj + margin, "
                "rewired_null <= maj + margin, inductive finite, train_edge_cov==1.0"
            ),
        },
        "E17B-G2": {
            "name": "depth_readout_gap",
            "passed": g2_pass,
            "reason": None if p1_native_llm_acc is not None else "native_llm_acc_unavailable",
            "observed": {
                "p1_d50_ridge_acc": float(p1_d50_ridge_acc),
                "p1_d0_ridge_acc": float(p1_d0_ridge_acc),
                "p1_native_llm_acc": (
                    None if p1_native_llm_acc is None else float(p1_native_llm_acc)
                ),
                "gap_vs_native": gap_vs_native,
                "gap_vs_d0": gap_vs_d0,
            },
            "criterion": (
                f"gap_vs_native >= {cfg.gate_min_readout_gap_vs_native} and "
                f"gap_vs_d0 >= {cfg.gate_min_readout_gap_vs_d0}"
            ),
        },
        "E17B-G3": {
            "name": "pure_ghost_background_readout",
            "passed": g3_pass,
            "observed": {
                "p2_controlled_harmonic_acc": float(p2_controlled_harmonic_acc),
                "p2_rewired_null_harmonic_acc": float(p2_rewired_null_harmonic_acc),
                "p2_layer0_graph_harmonic_acc": float(p2_layer0_graph_harmonic_acc),
                "gain_vs_rewired_null": p2_gain_null,
            },
            "criterion": (
                f"controlled_harmonic - rewired_null >= {cfg.gate_min_pure_ghost_gain_vs_null} "
                "and controlled_harmonic > layer0_graph_harmonic"
            ),
        },
        "E17B-G4": {
            "name": "lomo_cross_arch_spectral_projection",
            "passed": g4_pass,
            "observed": {
                "default_lambda": float(cfg.lomo_default_lambda),
                "p3_lomo_controlled_acc": float(p3_lomo_controlled_acc),
                "p3_unprojected_acc": float(p3_unprojected_acc),
                "p3_rewired_null_lomo_acc": float(p3_rewired_null_lomo_acc),
                "p3_layer0_graph_lomo_acc": float(p3_layer0_graph_lomo_acc),
            },
            "criterion": (
                "at lomo_default_lambda: lomo_controlled > unprojected, "
                "lomo_controlled > rewired_null_lomo, lomo_controlled > layer0_graph_lomo"
            ),
        },
        "E17B-G5": {
            "name": "sheaf_transition_generalization_and_corruption",
            "passed": g5_pass,
            "observed": {
                "p4_normal_sheaf_cosine": float(p4_normal_sheaf_cosine),
                "p4_normal_translation_cosine": float(p4_normal_translation_cosine),
                "p4_normal_raw_identity_cosine": float(p4_normal_raw_identity_cosine),
                "p4_normal_rewired_action_cosine": float(p4_normal_rewired_action_cosine),
                "p4_normal_vs_corrupt_auroc": (
                    None
                    if p4_normal_vs_corrupt_auroc is None
                    else float(p4_normal_vs_corrupt_auroc)
                ),
            },
            "criterion": (
                "sheaf > translation, sheaf > raw_identity, sheaf > rewired_action_null, "
                f"and normal_vs_corrupt_auroc >= {cfg.gate_min_sheaf_corrupt_auroc}"
            ),
        },
    }

    return {
        "verdict": verdict,
        "n_scientific_gates_passed": n_scientific_passed,
        "gates": gates,
    }


def _aggregate_pillar1_pool(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(entries) == 0:
        return {"n_scenarios": 0}
    depth_keys = list(entries[0]["mean_by_depth"].keys())
    native_vals = [
        float(e["mean_native_llm_acc"])
        for e in entries
        if e["mean_native_llm_acc"] is not None
    ]
    gap_native_vals = [
        float(e["mean_gap_vs_native"])
        for e in entries
        if e["mean_gap_vs_native"] is not None
    ]
    return {
        "n_scenarios": int(len(entries)),
        "mean_majority_acc": _safe_mean([float(e["majority_acc"]) for e in entries]),
        "mean_uniform_chance_acc": _safe_mean(
            [float(e["uniform_chance_acc"]) for e in entries]
        ),
        "mean_by_depth": {
            dk: _safe_mean([float(e["mean_by_depth"][dk]) for e in entries])
            for dk in depth_keys
        },
        "mean_analysis_depth_ridge_acc": _safe_mean(
            [float(e["mean_analysis_depth_ridge_acc"]) for e in entries]
        ),
        "mean_layer0_ridge_acc": _safe_mean(
            [float(e["mean_layer0_ridge_acc"]) for e in entries]
        ),
        "mean_native_llm_acc": (
            _safe_mean(native_vals) if len(native_vals) == len(entries) else None
        ),
        "mean_gap_vs_native": (
            _safe_mean(gap_native_vals) if len(gap_native_vals) == len(entries) else None
        ),
        "mean_gap_vs_d0": _safe_mean([float(e["mean_gap_vs_d0"]) for e in entries]),
        "mean_label_permuted_null_acc": _safe_mean(
            [float(e["mean_label_permuted_null_acc"]) for e in entries]
        ),
        "mean_norm_acc_vs_majority": _safe_mean(
            [float(e["mean_norm_acc_vs_majority"]) for e in entries]
        ),
    }


def _aggregate_pillar2_pool(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(entries) == 0:
        return {"n_scenarios": 0}
    return {
        "n_scenarios": int(len(entries)),
        "n_controlled_collapsed": int(
            sum(1 for e in entries if bool(e["controlled_collapsed"]))
        ),
        "mean_majority_acc": _safe_mean([float(e["majority_acc"]) for e in entries]),
        "mean_controlled_harmonic_acc": _safe_mean(
            [float(e["controlled_harmonic_acc"]) for e in entries]
        ),
        "mean_controlled_eigenmap_acc": _safe_mean(
            [float(e["controlled_eigenmap_acc"]) for e in entries]
        ),
        "mean_raw_harmonic_acc": _safe_mean(
            [float(e["raw_harmonic_acc"]) for e in entries]
        ),
        "mean_raw_eigenmap_acc": _safe_mean(
            [float(e["raw_eigenmap_acc"]) for e in entries]
        ),
        "mean_single_body_harmonic_acc": _safe_mean(
            [float(e["single_body_harmonic_acc"]) for e in entries]
        ),
        "mean_single_body_eigenmap_acc": _safe_mean(
            [float(e["single_body_eigenmap_acc"]) for e in entries]
        ),
        "mean_layer0_graph_harmonic_acc": _safe_mean(
            [float(e["layer0_graph_harmonic_acc"]) for e in entries]
        ),
        "mean_layer0_graph_eigenmap_acc": _safe_mean(
            [float(e["layer0_graph_eigenmap_acc"]) for e in entries]
        ),
        "mean_rewired_null_harmonic_acc": _safe_mean(
            [float(e["rewired_null_harmonic_acc"]) for e in entries]
        ),
        "mean_rewired_null_eigenmap_acc": _safe_mean(
            [float(e["rewired_null_eigenmap_acc"]) for e in entries]
        ),
        "mean_gain_vs_rewired_null_harmonic": _safe_mean(
            [float(e["gain_vs_rewired_null_harmonic"]) for e in entries]
        ),
        "mean_gain_vs_layer0_harmonic": _safe_mean(
            [float(e["gain_vs_layer0_harmonic"]) for e in entries]
        ),
        "mean_inductive_controlled_harmonic_acc": _safe_mean(
            [float(e["inductive_controlled_harmonic_acc"]) for e in entries]
        ),
    }


def _aggregate_pillar3_pool(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(entries) == 0:
        return {"n_scenarios": 0}
    lam_keys = list(entries[0]["mean_lambda_sweep"].keys())
    return {
        "n_scenarios": int(len(entries)),
        "mean_unprojected_acc": _safe_mean(
            [float(e["mean_unprojected_acc"]) for e in entries]
        ),
        "mean_lomo_controlled_acc": _safe_mean(
            [float(e["mean_lomo_controlled_acc"]) for e in entries]
        ),
        "mean_self_controlled_acc": _safe_mean(
            [float(e["mean_self_controlled_acc"]) for e in entries]
        ),
        "mean_layer0_graph_lomo_acc": _safe_mean(
            [float(e["mean_layer0_graph_lomo_acc"]) for e in entries]
        ),
        "mean_rewired_null_lomo_acc": _safe_mean(
            [float(e["mean_rewired_null_lomo_acc"]) for e in entries]
        ),
        "mean_inductive_lomo_controlled_acc": _safe_mean(
            [float(e["mean_inductive_lomo_controlled_acc"]) for e in entries]
        ),
        "mean_gain_vs_unprojected": _safe_mean(
            [float(e["mean_gain_vs_unprojected"]) for e in entries]
        ),
        "mean_gain_vs_rewired_null": _safe_mean(
            [float(e["mean_gain_vs_rewired_null"]) for e in entries]
        ),
        "mean_gain_vs_layer0": _safe_mean(
            [float(e["mean_gain_vs_layer0"]) for e in entries]
        ),
        "mean_lambda_sweep": {
            lk: _safe_mean([float(e["mean_lambda_sweep"][lk]) for e in entries])
            for lk in lam_keys
        },
    }


def run_projection_pilot_analysis(
    scenarios: Sequence[ScenarioSpec],
    activations_by_scenario: Mapping[str, Mapping[str, Mapping[float, Any]]],
    *,
    candidate_correct_by_scenario: Mapping[str, Mapping[str, Any]] | None = None,
    body_families: Mapping[str, str] | None = None,
    config: ProjectionConfig | None = None,
) -> dict[str, Any]:
    """Run all 4 exp17b projection pilot pillars and pre-registered gates end-to-end."""
    cfg = ProjectionConfig() if config is None else config
    if not isinstance(cfg, ProjectionConfig):
        raise ValueError("config must be a ProjectionConfig instance or None.")
    if (
        isinstance(scenarios, (str, bytes))
        or not isinstance(scenarios, Sequence)
        or len(scenarios) == 0
    ):
        raise ValueError("scenarios must be a non-empty sequence of ScenarioSpec.")
    if not isinstance(activations_by_scenario, Mapping):
        raise ValueError("activations_by_scenario must be a mapping keyed by scenario_id.")

    # Discover and validate common body_ids & depth_pcts across all scenarios.
    ref_body_ids: tuple[str, ...] | None = None
    ref_depth_pcts: tuple[float, ...] | None = None
    normalized_acts: dict[str, dict[str, dict[float, np.ndarray]]] = {}

    for sc in scenarios:
        if not isinstance(sc, ScenarioSpec):
            raise ValueError("Every item in scenarios must be a ScenarioSpec.")
        if sc.scenario_id not in activations_by_scenario:
            raise ValueError(f"Missing activations for scenario {sc.scenario_id!r}.")
        sc_map = activations_by_scenario[sc.scenario_id]
        if not isinstance(sc_map, Mapping) or len(sc_map) < 2:
            raise ValueError(
                f"Scenario {sc.scenario_id!r} must provide activations for >= 2 bodies."
            )
        cur_bodies = tuple(sorted(str(b) for b in sc_map.keys()))
        if ref_body_ids is None:
            ref_body_ids = cur_bodies
        elif cur_bodies != ref_body_ids:
            raise ValueError(
                f"Body IDs for {sc.scenario_id!r} ({cur_bodies}) != reference ({ref_body_ids})."
            )

        sc_norm: dict[str, dict[float, np.ndarray]] = {}
        n = len(sc.prompts)
        for bid in cur_bodies:
            dmap = sc_map[bid]
            if not isinstance(dmap, Mapping) or len(dmap) == 0:
                raise ValueError(f"Empty depth map for ({sc.scenario_id!r}, {bid!r}).")
            parsed_dmap: dict[float, np.ndarray] = {}
            for d_raw, emb in dmap.items():
                d_val = _validate_finite_float(
                    d_raw, f"depth[{sc.scenario_id!r}][{bid!r}]", min_value=0.0, max_value=100.0
                )
                parsed_dmap[d_val] = _extract_embedding_array(
                    emb,
                    expected_n=n,
                    anchor_ids=sc.anchor_ids,
                    label=f"{sc.scenario_id}/{bid}/d{d_val:g}",
                )
            cur_depths = tuple(sorted(parsed_dmap.keys()))
            if ref_depth_pcts is None:
                ref_depth_pcts = cur_depths
            elif cur_depths != ref_depth_pcts:
                raise ValueError(
                    f"Depth percentages for ({sc.scenario_id!r}, {bid!r}) ({cur_depths}) "
                    f"!= reference ({ref_depth_pcts})."
                )
            sc_norm[bid] = parsed_dmap
        normalized_acts[sc.scenario_id] = sc_norm

    if ref_body_ids is None or ref_depth_pcts is None:
        raise ValueError("Unable to resolve body_ids or depth_pcts.")
    if cfg.analysis_depth_pct not in ref_depth_pcts or cfg.layer0_depth_pct not in ref_depth_pcts:
        raise ValueError(
            f"Configured depths (layer0={cfg.layer0_depth_pct}, analysis={cfg.analysis_depth_pct}) "
            f"must exist in available depth_pcts {list(ref_depth_pcts)}."
        )

    # Dynamic scenario pool classification and strict CV fold construction.
    per_scenario_pool: dict[str, dict[str, Any]] = {}
    pool_counts: dict[str, int] = {p: 0 for p in POOL_NAMES}
    pool_scenario_ids: dict[str, list[str]] = {p: [] for p in POOL_NAMES}
    folds_by_scenario: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    max_group_overlap_ratio = 0.0

    for s_idx, sc in enumerate(scenarios):
        pinfo = classify_scenario_pool(
            sc, min_class_count_threshold=cfg.min_class_count_threshold
        )
        per_scenario_pool[sc.scenario_id] = pinfo
        pname = str(pinfo["pool"])
        pool_counts[pname] += 1
        pool_scenario_ids[pname].append(sc.scenario_id)

        if pname != "excluded_degenerate":
            folds, ov = build_cv_folds(
                sc, n_folds=cfg.n_cv_folds, seed=cfg.seed + s_idx * 19
            )
            folds_by_scenario[sc.scenario_id] = folds
            if ov > max_group_overlap_ratio:
                max_group_overlap_ratio = float(ov)

    pool_summary = {
        "n_total_scenarios": int(len(scenarios)),
        "counts": pool_counts,
        "scenario_ids_by_pool": pool_scenario_ids,
        "max_group_overlap_ratio": float(max_group_overlap_ratio),
    }

    # Run Pillars 1, 2, 3 across all non-excluded scenarios.
    p1_per_sc: dict[str, dict[str, Any]] = {}
    p2_per_sc: dict[str, dict[str, Any]] = {}
    p3_per_sc: dict[str, dict[str, Any]] = {}

    for s_idx, sc in enumerate(scenarios):
        pinfo = per_scenario_pool[sc.scenario_id]
        if pinfo["pool"] == "excluded_degenerate":
            continue
        folds = folds_by_scenario[sc.scenario_id]
        cc_map = (
            candidate_correct_by_scenario.get(sc.scenario_id)
            if candidate_correct_by_scenario is not None
            else None
        )
        p1_per_sc[sc.scenario_id] = evaluate_pillar1_depth_readout(
            sc,
            normalized_acts[sc.scenario_id],
            folds,
            pinfo,
            candidate_correct_by_body=cc_map,
            config=cfg,
            seed=cfg.seed + 100 + s_idx * 31,
        )
        p2_per_sc[sc.scenario_id] = evaluate_pillar2_pure_ghost(
            sc,
            normalized_acts[sc.scenario_id],
            folds,
            pinfo,
            config=cfg,
            seed=cfg.seed + 2000 + s_idx * 37,
        )
        p3_per_sc[sc.scenario_id] = evaluate_pillar3_lomo_projection(
            sc,
            normalized_acts[sc.scenario_id],
            folds,
            pinfo,
            body_families=body_families,
            config=cfg,
            seed=cfg.seed + 5000 + s_idx * 41,
        )

    active_pools = (
        "primary_state_normal",
        "secondary_qa_normal",
        "anomaly_state_corrupt",
        "anomaly_qa_cf",
    )
    p1_by_pool = {
        pname: _aggregate_pillar1_pool(
            [p1_per_sc[sid] for sid in pool_scenario_ids[pname] if sid in p1_per_sc]
        )
        for pname in active_pools
    }
    p2_by_pool = {
        pname: _aggregate_pillar2_pool(
            [p2_per_sc[sid] for sid in pool_scenario_ids[pname] if sid in p2_per_sc]
        )
        for pname in active_pools
    }
    p3_by_pool = {
        pname: _aggregate_pillar3_pool(
            [p3_per_sc[sid] for sid in pool_scenario_ids[pname] if sid in p3_per_sc]
        )
        for pname in active_pools
    }

    # Pillar 4: Sheaf transition generalization & corruption collapse.
    p4_result = evaluate_pillar4_sheaf_generalization(
        scenarios,
        normalized_acts,
        folds_by_scenario,
        per_scenario_pool,
        config=cfg,
        seed=cfg.seed + 9000,
    )

    # Evaluate pre-registered E17B-G1..G5 strictly on primary_state_normal (+ corrupt for G5).
    prim_ids = pool_scenario_ids["primary_state_normal"]
    n_excluded_in_primary = sum(
        1
        for sid in prim_ids
        if per_scenario_pool[sid]["pool"] == "excluded_degenerate"
    )
    p1_prim = p1_by_pool["primary_state_normal"]
    p2_prim = p2_by_pool["primary_state_normal"]
    p3_prim = p3_by_pool["primary_state_normal"]
    p4_norm = p4_result["normal_summary"]

    gates = evaluate_exp17b_gates(
        max_group_overlap_ratio=max_group_overlap_ratio,
        n_primary_state_normal=len(prim_ids),
        n_excluded_in_primary=n_excluded_in_primary,
        primary_majority_acc=float(p1_prim.get("mean_majority_acc", 0.0)),
        p1_d50_ridge_acc=float(p1_prim.get("mean_analysis_depth_ridge_acc", 0.0)),
        p1_d0_ridge_acc=float(p1_prim.get("mean_layer0_ridge_acc", 0.0)),
        p1_native_llm_acc=p1_prim.get("mean_native_llm_acc"),
        p1_label_permuted_null_acc=float(
            p1_prim.get("mean_label_permuted_null_acc", 1.0)
        ),
        p2_controlled_harmonic_acc=float(
            p2_prim.get("mean_controlled_harmonic_acc", 0.0)
        ),
        p2_rewired_null_harmonic_acc=float(
            p2_prim.get("mean_rewired_null_harmonic_acc", 1.0)
        ),
        p2_layer0_graph_harmonic_acc=float(
            p2_prim.get("mean_layer0_graph_harmonic_acc", 1.0)
        ),
        p2_inductive_controlled_harmonic_acc=p2_prim.get(
            "mean_inductive_controlled_harmonic_acc"
        ),
        p3_lomo_controlled_acc=float(
            p3_prim.get("mean_lomo_controlled_acc", 0.0)
        ),
        p3_unprojected_acc=float(p3_prim.get("mean_unprojected_acc", 0.0)),
        p3_rewired_null_lomo_acc=float(
            p3_prim.get("mean_rewired_null_lomo_acc", 0.0)
        ),
        p3_layer0_graph_lomo_acc=float(
            p3_prim.get("mean_layer0_graph_lomo_acc", 0.0)
        ),
        p4_min_train_edge_coverage=float(p4_result["min_train_edge_coverage"]),
        p4_normal_sheaf_cosine=float(p4_norm["sheaf_orthogonal_cosine"]),
        p4_normal_translation_cosine=float(p4_norm["translation_only_cosine"]),
        p4_normal_raw_identity_cosine=float(p4_norm["raw_identity_cosine"]),
        p4_normal_rewired_action_cosine=float(p4_norm["rewired_action_null_cosine"]),
        p4_normal_vs_corrupt_auroc=p4_result["normal_vs_corrupt_auroc"],
        config=cfg,
    )

    return {
        "analysis_version": PROJECTION_ANALYSIS_VERSION,
        "config": cfg.to_dict(),
        "body_ids": list(ref_body_ids),
        "depth_pcts": [float(d) for d in ref_depth_pcts],
        "pool_summary": pool_summary,
        "per_scenario_pool": per_scenario_pool,
        "pillar1_depth_readout": {
            "by_pool": p1_by_pool,
            "per_scenario": p1_per_sc,
        },
        "pillar2_pure_ghost": {
            "by_pool": p2_by_pool,
            "per_scenario": p2_per_sc,
        },
        "pillar3_lomo_projection": {
            "by_pool": p3_by_pool,
            "per_scenario": p3_per_sc,
        },
        "pillar4_sheaf_generalization": p4_result,
        "gates": gates,
    }
