"""Permutation-null calibration for local neighborhood alignment in Project Ghost.

Removes both width (dimensionality) bias and depth (multi-layer max) bias via
exact anchor-permutation null distributions using pure NumPy.

This module MUST remain strictly independent of ``ghost.worlds``, ``ghost.bodies``,
``ghost.eval``, ``ghost.viz``, ``ghost.genesis``, and third-party ML/SciPy frameworks.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ghost.core.knn import chart_to_adjacency_mask
from ghost.core.types import LocalChart, assert_anchor_alignment

_SUPPORTED_MODES = frozenset({"jaccard", "recall"})
_EPS = 1e-12
_DEGENERATE_Z_CAP = 1e6


def _validate_mode(mode: str) -> str:
    if not isinstance(mode, str) or mode not in _SUPPORTED_MODES:
        raise ValueError(
            f"Unsupported overlap mode {mode!r}. Supported modes are: {sorted(_SUPPORTED_MODES)}."
        )
    return mode


def _validate_n_permutations(n_permutations: int) -> int:
    if isinstance(n_permutations, bool) or not isinstance(
        n_permutations, (int, np.integer)
    ):
        raise ValueError("n_permutations must be a positive integer.")
    val = int(n_permutations)
    if val < 1:
        raise ValueError(f"n_permutations must be >= 1 (got {val}).")
    return val


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer.")
    return int(seed)


def _validate_finite_float(
    value: float, field_name: str, *, min_value: float | None = None
) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{field_name} must be a finite float.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be finite (got {value!r}).")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{field_name} must be >= {min_value} (got {fval}).")
    return fval


@dataclass(frozen=True)
class CalibrationResult:
    """Frozen result of permutation-null calibration for a pair of LocalCharts.

    Degenerate boundary specifications:
    - If ``1.0 - null_mean <= 1e-12``, ``calibrated_score`` is ``0.0``.
    - If ``null_std <= 1e-12``, ``z_score`` is ``0.0`` when
      ``abs(raw_score - null_mean) <= 1e-12``, otherwise a finite signed cap
      ``copysign(1e6, raw_score - null_mean)`` (never NaN or Inf).
    """

    raw_score: float
    null_mean: float
    null_std: float
    calibrated_score: float
    z_score: float
    p_value: float
    n_permutations: int
    seed: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "raw_score", _validate_finite_float(self.raw_score, "raw_score")
        )
        object.__setattr__(
            self, "null_mean", _validate_finite_float(self.null_mean, "null_mean")
        )
        object.__setattr__(
            self,
            "null_std",
            _validate_finite_float(self.null_std, "null_std", min_value=0.0),
        )
        object.__setattr__(
            self,
            "calibrated_score",
            _validate_finite_float(self.calibrated_score, "calibrated_score"),
        )
        object.__setattr__(
            self, "z_score", _validate_finite_float(self.z_score, "z_score")
        )
        pval = _validate_finite_float(self.p_value, "p_value", min_value=0.0)
        if pval <= 0.0 or pval > 1.0:
            raise ValueError(f"p_value must be in (0, 1] (got {pval}).")
        object.__setattr__(self, "p_value", pval)
        object.__setattr__(
            self, "n_permutations", _validate_n_permutations(self.n_permutations)
        )
        object.__setattr__(self, "seed", _validate_seed(self.seed))


@dataclass(frozen=True)
class LayerMaxCalibrationResult:
    """Frozen result of depth-calibrated multi-layer maximum alignment.

    Evaluates all ``(LA, LB)`` layer pairs under the same anchor permutation
    ``pi`` per Monte Carlo draw to remove multiple-comparison (depth) bias.
    """

    raw_matrix: np.ndarray
    best_pair: tuple[int, int]
    raw_max: float
    null_mean: float
    null_std: float
    calibrated_score: float
    z_score: float
    p_value: float
    n_permutations: int
    seed: int

    def __post_init__(self) -> None:
        if not isinstance(self.raw_matrix, np.ndarray) or self.raw_matrix.ndim != 2:
            raise ValueError("raw_matrix must be a 2-dimensional numpy.ndarray.")
        if self.raw_matrix.shape[0] < 1 or self.raw_matrix.shape[1] < 1:
            raise ValueError("raw_matrix must be non-empty.")
        if not bool(np.all(np.isfinite(self.raw_matrix))):
            raise ValueError("raw_matrix must contain only finite values.")
        frozen_mat = np.array(self.raw_matrix, dtype=np.float64, copy=True)
        frozen_mat.setflags(write=False)
        object.__setattr__(self, "raw_matrix", frozen_mat)

        if not isinstance(self.best_pair, tuple) or len(self.best_pair) != 2:
            raise ValueError("best_pair must be a 2-tuple of (la, lb) integers.")
        la, lb = self.best_pair
        if (
            isinstance(la, bool)
            or isinstance(lb, bool)
            or not isinstance(la, (int, np.integer))
            or not isinstance(lb, (int, np.integer))
        ):
            raise ValueError("best_pair elements must be integers.")
        la_i, lb_i = int(la), int(lb)
        if not (0 <= la_i < frozen_mat.shape[0] and 0 <= lb_i < frozen_mat.shape[1]):
            raise ValueError(
                f"best_pair {(la_i, lb_i)} is out of bounds for raw_matrix shape {frozen_mat.shape}."
            )
        object.__setattr__(self, "best_pair", (la_i, lb_i))

        object.__setattr__(
            self, "raw_max", _validate_finite_float(self.raw_max, "raw_max")
        )
        object.__setattr__(
            self, "null_mean", _validate_finite_float(self.null_mean, "null_mean")
        )
        object.__setattr__(
            self,
            "null_std",
            _validate_finite_float(self.null_std, "null_std", min_value=0.0),
        )
        object.__setattr__(
            self,
            "calibrated_score",
            _validate_finite_float(self.calibrated_score, "calibrated_score"),
        )
        object.__setattr__(
            self, "z_score", _validate_finite_float(self.z_score, "z_score")
        )
        pval = _validate_finite_float(self.p_value, "p_value", min_value=0.0)
        if pval <= 0.0 or pval > 1.0:
            raise ValueError(f"p_value must be in (0, 1] (got {pval}).")
        object.__setattr__(self, "p_value", pval)
        object.__setattr__(
            self, "n_permutations", _validate_n_permutations(self.n_permutations)
        )
        object.__setattr__(self, "seed", _validate_seed(self.seed))


class _PreparedChart:
    """Precomputed compact representation for O(N*k) permuted overlap scoring."""

    __slots__ = ("neighbors", "active", "degrees", "adj_mask")

    def __init__(self, chart: LocalChart) -> None:
        self.neighbors: np.ndarray = chart.neighbors
        self.active: np.ndarray = chart.weights > 0.0
        self.degrees: np.ndarray = np.count_nonzero(self.active, axis=1)
        self.adj_mask: np.ndarray = chart_to_adjacency_mask(chart, min_weight=0.0)


def _overlap_prepared(
    prep_a: _PreparedChart,
    prep_b: _PreparedChart,
    mode: str,
    perm: np.ndarray | None = None,
) -> float:
    """Compute mean local overlap between prep_a and (optionally permuted) prep_b.

    Under permutation ``perm``, anchor ``i`` of ``A`` is matched with anchor
    ``perm[i]`` of ``B``, and edge ``(i, j)`` in ``A`` matches ``B`` iff
    ``(perm[i], perm[j])`` is an active edge in ``B``.
    """
    if perm is None:
        row_idx = np.arange(prep_a.neighbors.shape[0])[:, None]
        hits = prep_b.adj_mask[row_idx, prep_a.neighbors] & prep_a.active
        deg_b = prep_b.degrees
    else:
        hits = prep_b.adj_mask[perm[:, None], perm[prep_a.neighbors]] & prep_a.active
        deg_b = prep_b.degrees[perm]

    inter = np.count_nonzero(hits, axis=1)

    if mode == "jaccard":
        union = prep_a.degrees + deg_b - inter
        scores = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    else:  # mode == "recall"
        scores = np.where(prep_a.degrees > 0, inter / np.maximum(prep_a.degrees, 1), 0.0)

    return float(np.mean(scores))


def _summarize_calibration(
    raw_score: float,
    null_scores: np.ndarray,
    n_permutations: int,
) -> tuple[float, float, float, float, float]:
    """Compute (null_mean, null_std, calibrated_score, z_score, p_value)."""
    null_mean = float(np.mean(null_scores))
    null_std = float(np.std(null_scores, ddof=0))

    denom = 1.0 - null_mean
    if denom <= _EPS:
        calibrated_score = 0.0
    else:
        calibrated_score = (raw_score - null_mean) / denom

    diff = raw_score - null_mean
    if null_std > _EPS:
        z_score = diff / null_std
    elif abs(diff) <= _EPS:
        z_score = 0.0
    else:
        z_score = math.copysign(_DEGENERATE_Z_CAP, diff)

    exceed_count = int(np.count_nonzero(null_scores >= raw_score))
    p_value = (1.0 + exceed_count) / (n_permutations + 1.0)
    return null_mean, null_std, calibrated_score, z_score, p_value


def compute_local_overlap(
    chart_a: LocalChart,
    chart_b: LocalChart,
    mode: str = "jaccard",
) -> float:
    """Compute mean per-anchor local neighborhood overlap between two LocalCharts.

    Active neighbors are entries with ``weights > 0.0``.
    - ``mode="jaccard"``: mean over ``i`` of ``|A_i ∩ B_i| / |A_i ∪ B_i|``
      (``0.0`` when both sets are empty).
    - ``mode="recall"``: mean over ``i`` of ``|A_i ∩ B_i| / |A_i|``
      (``0.0`` when ``A_i`` is empty).
    """
    if not isinstance(chart_a, LocalChart) or not isinstance(chart_b, LocalChart):
        raise ValueError("chart_a and chart_b must be LocalChart instances.")
    validated_mode = _validate_mode(mode)
    assert_anchor_alignment(chart_a, chart_b)

    prep_a = _PreparedChart(chart_a)
    prep_b = _PreparedChart(chart_b)
    return _overlap_prepared(prep_a, prep_b, mode=validated_mode, perm=None)


def calibrate_pair(
    chart_a: LocalChart,
    chart_b: LocalChart,
    n_permutations: int = 200,
    seed: int = 0,
    mode: str = "jaccard",
) -> CalibrationResult:
    """Calibrate pairwise neighborhood overlap against an anchor-permutation null."""
    if not isinstance(chart_a, LocalChart) or not isinstance(chart_b, LocalChart):
        raise ValueError("chart_a and chart_b must be LocalChart instances.")
    validated_mode = _validate_mode(mode)
    n_perm = _validate_n_permutations(n_permutations)
    seed_val = _validate_seed(seed)
    assert_anchor_alignment(chart_a, chart_b)

    prep_a = _PreparedChart(chart_a)
    prep_b = _PreparedChart(chart_b)
    n_anchors = chart_a.n_anchors

    raw_score = _overlap_prepared(prep_a, prep_b, mode=validated_mode, perm=None)

    rng = np.random.default_rng(seed_val)
    null_scores = np.empty(n_perm, dtype=np.float64)
    for idx in range(n_perm):
        perm = rng.permutation(n_anchors)
        null_scores[idx] = _overlap_prepared(
            prep_a, prep_b, mode=validated_mode, perm=perm
        )

    null_mean, null_std, calibrated_score, z_score, p_value = _summarize_calibration(
        raw_score=raw_score,
        null_scores=null_scores,
        n_permutations=n_perm,
    )
    return CalibrationResult(
        raw_score=raw_score,
        null_mean=null_mean,
        null_std=null_std,
        calibrated_score=calibrated_score,
        z_score=z_score,
        p_value=p_value,
        n_permutations=n_perm,
        seed=seed_val,
    )


def calibrate_layer_matrix_max(
    charts_a: Sequence[LocalChart],
    charts_b: Sequence[LocalChart],
    n_permutations: int = 100,
    seed: int = 0,
    mode: str = "jaccard",
) -> LayerMaxCalibrationResult:
    """Calibrate the maximum alignment across all (LA, LB) layer pairs.

    For each Monte Carlo permutation ``pi``, the SAME permutation ``pi`` is applied
    to evaluate all ``LA * LB`` layer pairs and the maximum is recorded, directly
    controlling for depth (multiple-comparison) inflation.
    """
    if not isinstance(charts_a, Sequence) or isinstance(charts_a, (str, bytes)):
        raise ValueError("charts_a must be a non-empty sequence of LocalChart.")
    if not isinstance(charts_b, Sequence) or isinstance(charts_b, (str, bytes)):
        raise ValueError("charts_b must be a non-empty sequence of LocalChart.")
    if len(charts_a) == 0 or len(charts_b) == 0:
        raise ValueError("charts_a and charts_b must both be non-empty.")
    for idx, ch in enumerate(charts_a):
        if not isinstance(ch, LocalChart):
            raise ValueError(f"charts_a[{idx}] must be a LocalChart instance.")
    for idx, ch in enumerate(charts_b):
        if not isinstance(ch, LocalChart):
            raise ValueError(f"charts_b[{idx}] must be a LocalChart instance.")

    validated_mode = _validate_mode(mode)
    n_perm = _validate_n_permutations(n_permutations)
    seed_val = _validate_seed(seed)
    anchor_ids = assert_anchor_alignment(*charts_a, *charts_b)
    n_anchors = int(anchor_ids.shape[0])

    la_count = len(charts_a)
    lb_count = len(charts_b)
    preps_a = [_PreparedChart(ch) for ch in charts_a]
    preps_b = [_PreparedChart(ch) for ch in charts_b]

    raw_matrix = np.empty((la_count, lb_count), dtype=np.float64)
    for la in range(la_count):
        for lb in range(lb_count):
            raw_matrix[la, lb] = _overlap_prepared(
                preps_a[la], preps_b[lb], mode=validated_mode, perm=None
            )

    best_flat = int(np.argmax(raw_matrix))
    best_pair = (best_flat // lb_count, best_flat % lb_count)
    raw_max = float(raw_matrix[best_pair])

    rng = np.random.default_rng(seed_val)
    null_max_scores = np.empty(n_perm, dtype=np.float64)
    for p_idx in range(n_perm):
        perm = rng.permutation(n_anchors)
        max_val = -math.inf
        for la in range(la_count):
            prep_a = preps_a[la]
            for lb in range(lb_count):
                val = _overlap_prepared(
                    prep_a, preps_b[lb], mode=validated_mode, perm=perm
                )
                if val > max_val:
                    max_val = val
        null_max_scores[p_idx] = max_val

    null_mean, null_std, calibrated_score, z_score, p_value = _summarize_calibration(
        raw_score=raw_max,
        null_scores=null_max_scores,
        n_permutations=n_perm,
    )
    return LayerMaxCalibrationResult(
        raw_matrix=raw_matrix,
        best_pair=best_pair,
        raw_max=raw_max,
        null_mean=null_mean,
        null_std=null_std,
        calibrated_score=calibrated_score,
        z_score=z_score,
        p_value=p_value,
        n_permutations=n_perm,
        seed=seed_val,
    )
