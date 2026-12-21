"""Soft-weighted consensus Pareto curves and local density diagnostics (M4.5, R4.5-1 & R4.5-2).

This module MUST remain strictly domain-agnostic (no imports from ``ghost.worlds``).
Only the Python standard library, ``numpy``, ``ghost.core``, and ``ghost.eval.metrics``
are permitted here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from ghost.core.knn import chart_to_adjacency_mask
from ghost.core.types import LocalChart, assert_anchor_alignment
from ghost.eval.metrics import (
    _precision_recall_f1_from_masks,
    evaluate_chart_against_ground_truth,
)

_SUPPORTED_MODES = frozenset({"mean_weight", "agreement_ratio"})
_SUPPORTED_SYMMETRIZE = frozenset({"mutual_min", "union_mean"})
_SUPPORTED_DENSITY_METRICS = frozenset({"euclidean", "cosine"})


@dataclass(frozen=True)
class ParetoPoint:
    """Single threshold operating point on a soft-consensus Precision-Recall curve."""

    threshold: float
    precision: float
    recall: float
    f1: float
    n_edges: int

    def __post_init__(self) -> None:
        for name in ("threshold", "precision", "recall", "f1"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(
                val, (int, float, np.integer, np.floating)
            ):
                raise ValueError(f"{name} must be a finite float (got {val!r}).")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"{name} must be finite (got {val!r}).")
            object.__setattr__(self, name, fval)
        if (
            isinstance(self.n_edges, bool)
            or not isinstance(self.n_edges, (int, np.integer))
            or int(self.n_edges) < 0
        ):
            raise ValueError(
                f"n_edges must be a non-negative integer (got {self.n_edges!r})."
            )
        object.__setattr__(self, "n_edges", int(self.n_edges))

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "n_edges": self.n_edges,
        }


@dataclass(frozen=True)
class ParetoSweepResult:
    """Result of sweeping thresholds over a soft-consensus score matrix."""

    mode: str
    symmetrize: str
    points: tuple[ParetoPoint, ...]
    best_f1_point: ParetoPoint
    body_metrics: Mapping[str, Mapping[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "symmetrize": self.symmetrize,
            "points": [pt.to_dict() for pt in self.points],
            "best_f1_point": self.best_f1_point.to_dict(),
            "body_metrics": {
                bid: dict(metrics) for bid, metrics in self.body_metrics.items()
            },
        }


def _chart_to_weight_matrix(chart: LocalChart) -> np.ndarray:
    """Convert a ``LocalChart`` into a dense ``(N, N)`` directed weight matrix."""
    n_anchors = chart.n_anchors
    mat = np.zeros((n_anchors, n_anchors), dtype=np.float64)
    active = chart.weights > 0.0
    rows, cols = np.nonzero(active)
    if rows.size > 0:
        mat[rows, chart.neighbors[rows, cols]] = chart.weights[rows, cols]
    np.fill_diagonal(mat, 0.0)
    return mat


def _validate_and_normalize_body_weights(
    body_weights: Sequence[float] | np.ndarray,
    n_charts: int,
) -> np.ndarray:
    """Validate non-negative finite body weights and normalize them to sum to 1.0."""
    if isinstance(body_weights, (str, bytes)):
        raise ValueError("body_weights must be a sequence of non-negative finite floats.")
    if not isinstance(body_weights, (Sequence, np.ndarray)):
        raise ValueError("body_weights must be a sequence of non-negative finite floats.")
    if len(body_weights) != n_charts:
        raise ValueError(
            f"len(body_weights) ({len(body_weights)}) must match len(charts) ({n_charts})."
        )
    vals: list[float] = []
    for idx, w in enumerate(body_weights):
        if isinstance(w, bool) or not isinstance(w, (int, float, np.integer, np.floating)):
            raise ValueError(f"body_weights[{idx}] must be a finite real number (got {w!r}).")
        fw = float(w)
        if not math.isfinite(fw) or fw < 0.0:
            raise ValueError(
                f"body_weights[{idx}] must be finite and >= 0.0 (got {w!r})."
            )
        vals.append(fw)
    w_arr = np.asarray(vals, dtype=np.float64)
    total = float(np.sum(w_arr))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("body_weights must have a strictly positive sum.")
    return w_arr / total


def compute_soft_consensus_matrix(
    charts: Sequence[LocalChart],
    mode: str = "mean_weight",
    symmetrize: str = "mutual_min",
    body_weights: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a symmetric ``(N, N)`` soft consensus score matrix across ``M >= 2`` LocalCharts.

    Parameters
    ----------
    charts:
        Sequence of at least two ``LocalChart`` instances with identical ``anchor_ids``.
    mode:
        - ``"mean_weight"``: per-body neighbor weight averaged across all bodies (non-neighbors = 0.0).
        - ``"agreement_ratio"``: fraction of bodies treating ``(i, j)`` as a neighbor.
    symmetrize:
        - ``"mutual_min"``: per-body mutual strength ``min(w_ij, w_ji)`` before averaging across bodies.
        - ``"union_mean"``: per-body union average ``0.5 * (w_ij + w_ji)`` before averaging across bodies.
    body_weights:
        Optional sequence of ``M`` non-negative reliability weights (normalized internally to sum to 1.0).
        When ``None``, all bodies receive equal weight ``1 / M`` (exact legacy behavior).

    Returns
    -------
    score_matrix, anchor_ids : tuple[np.ndarray, np.ndarray]
        Read-only symmetric ``(N, N)`` float64 score matrix (zero diagonal, values in ``[0.0, 1.0]``)
        and read-only ``(N,)`` shared ``anchor_ids`` array.
    """
    if not isinstance(charts, Sequence) or isinstance(charts, (str, bytes)):
        raise ValueError("charts must be a sequence of LocalChart instances.")
    if len(charts) < 2:
        raise ValueError(
            f"compute_soft_consensus_matrix requires at least 2 charts (got {len(charts)})."
        )
    for idx, ch in enumerate(charts):
        if not isinstance(ch, LocalChart):
            raise ValueError(f"charts[{idx}] must be a LocalChart instance.")

    if not isinstance(mode, str) or mode not in _SUPPORTED_MODES:
        raise ValueError(
            f"Unsupported mode {mode!r}. Supported modes: {sorted(_SUPPORTED_MODES)}."
        )
    if not isinstance(symmetrize, str) or symmetrize not in _SUPPORTED_SYMMETRIZE:
        raise ValueError(
            f"Unsupported symmetrize {symmetrize!r}. Supported options: {sorted(_SUPPORTED_SYMMETRIZE)}."
        )

    anchor_ids = assert_anchor_alignment(*charts)
    n_anchors = int(anchor_ids.shape[0])
    n_charts = len(charts)

    norm_weights: np.ndarray | None = None
    if body_weights is not None:
        norm_weights = _validate_and_normalize_body_weights(body_weights, n_charts)

    accum = np.zeros((n_anchors, n_anchors), dtype=np.float64)
    for idx, ch in enumerate(charts):
        if mode == "mean_weight":
            directed = _chart_to_weight_matrix(ch)
        else:
            directed = chart_to_adjacency_mask(ch, min_weight=0.0).astype(np.float64)

        if symmetrize == "mutual_min":
            sym = np.minimum(directed, directed.T)
        else:
            sym = 0.5 * (directed + directed.T)

        if norm_weights is None:
            accum += sym
        else:
            accum += float(norm_weights[idx]) * sym

    score_matrix = accum / float(n_charts) if norm_weights is None else accum
    # Enforce exact symmetry, zero diagonal, and numerical bounds [0.0, 1.0].
    score_matrix = 0.5 * (score_matrix + score_matrix.T)
    np.fill_diagonal(score_matrix, 0.0)
    np.clip(score_matrix, 0.0, 1.0, out=score_matrix)
    score_matrix.setflags(write=False)

    return score_matrix, anchor_ids


def sweep_consensus_pareto(
    charts: Sequence[LocalChart],
    gt_chart: LocalChart,
    thresholds: Sequence[float] | np.ndarray | None = None,
    mode: str = "mean_weight",
    symmetrize: str = "mutual_min",
    body_weights: Sequence[float] | None = None,
) -> ParetoSweepResult:
    """Sweep threshold ``tau`` over a soft-consensus matrix and evaluate PR/F1 against ground truth."""
    if not isinstance(gt_chart, LocalChart):
        raise ValueError("gt_chart must be a LocalChart instance.")

    score_matrix, _ = compute_soft_consensus_matrix(
        charts=charts,
        mode=mode,
        symmetrize=symmetrize,
        body_weights=body_weights,
    )
    assert_anchor_alignment(gt_chart, *charts)

    if thresholds is None:
        thresh_arr = np.linspace(0.02, 1.0, 50, dtype=np.float64)
    else:
        thresh_arr = np.asarray(thresholds, dtype=np.float64)
        if thresh_arr.ndim != 1 or thresh_arr.shape[0] == 0:
            raise ValueError("thresholds must be a non-empty 1D sequence of finite floats.")
        if not bool(np.all(np.isfinite(thresh_arr))):
            raise ValueError("thresholds must contain only finite values.")
        if bool(np.any(thresh_arr < 0.0)) or bool(np.any(thresh_arr > 1.0)):
            raise ValueError("thresholds must lie within [0.0, 1.0].")

    gt_mask = chart_to_adjacency_mask(gt_chart, min_weight=0.0)
    positive_mask = score_matrix > 0.0

    points: list[ParetoPoint] = []
    for tau_raw in thresh_arr:
        tau = float(tau_raw)
        if tau <= 0.0:
            pred_mask = positive_mask.copy()
        else:
            pred_mask = (score_matrix >= tau) & positive_mask
        np.fill_diagonal(pred_mask, False)
        metrics = _precision_recall_f1_from_masks(pred_mask, gt_mask)
        points.append(
            ParetoPoint(
                threshold=tau,
                precision=metrics["precision"],
                recall=metrics["recall"],
                f1=metrics["f1"],
                n_edges=int(metrics["n_edges"]),
            )
        )

    best_point = max(points, key=lambda pt: (pt.f1, pt.precision, -pt.threshold))

    body_metrics: dict[str, Mapping[str, float]] = {}
    for ch in charts:
        body_metrics[ch.source_id] = MappingProxyType(
            evaluate_chart_against_ground_truth(ch, gt_chart)
        )

    return ParetoSweepResult(
        mode=mode,
        symmetrize=symmetrize,
        points=tuple(points),
        best_f1_point=best_point,
        body_metrics=MappingProxyType(body_metrics),
    )


def _pairwise_distance_matrix(
    embeddings_or_distances: np.ndarray,
    *,
    is_distance_matrix: bool = False,
    metric: str = "euclidean",
) -> np.ndarray:
    arr = np.asarray(embeddings_or_distances, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"embeddings_or_distances must be 2D, got shape {arr.shape}."
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("embeddings_or_distances must contain only finite values.")

    if is_distance_matrix:
        if arr.shape[0] != arr.shape[1]:
            raise ValueError(
                f"Distance matrix must be square (N, N), got shape {arr.shape}."
            )
        if bool(np.any(arr < 0.0)):
            raise ValueError("Distance matrix must be non-negative.")
        dist = np.array(arr, dtype=np.float64, copy=True)
        np.fill_diagonal(dist, np.inf)
        return dist

    if metric not in _SUPPORTED_DENSITY_METRICS:
        raise ValueError(
            f"Unsupported metric {metric!r}. Supported metrics: {sorted(_SUPPORTED_DENSITY_METRICS)}."
        )
    if arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(
            f"Embeddings must have shape (N >= 2, D >= 1), got {arr.shape}."
        )

    if metric == "euclidean":
        sq_norms = np.einsum("ij,ij->i", arr, arr)
        dist_sq = sq_norms[:, None] + sq_norms[None, :] - 2.0 * (arr @ arr.T)
        np.maximum(dist_sq, 0.0, out=dist_sq)
        dist = np.sqrt(dist_sq)
    else:
        norms = np.linalg.norm(arr, axis=1)
        if bool(np.any(norms <= np.finfo(np.float64).tiny)):
            raise ValueError(
                "Cosine metric requires all embedding rows to have strictly positive norm."
            )
        unit = arr / norms[:, None]
        sim = np.clip(unit @ unit.T, -1.0, 1.0)
        dist = np.clip(1.0 - sim, 0.0, 2.0)

    np.fill_diagonal(dist, np.inf)
    return dist


def compute_per_node_knn_distance(
    embeddings_or_distances: np.ndarray,
    k: int,
    *,
    is_distance_matrix: bool = False,
    metric: str = "euclidean",
) -> np.ndarray:
    """Compute per-anchor mean k-NN distance ``r_bar_k(i)`` (inverse local point density)."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be a positive integer.")
    k_val = int(k)
    dist = _pairwise_distance_matrix(
        embeddings_or_distances,
        is_distance_matrix=is_distance_matrix,
        metric=metric,
    )
    n_nodes = dist.shape[0]
    if k_val <= 0 or k_val >= n_nodes:
        raise ValueError(f"k ({k_val}) must satisfy 1 <= k < N ({n_nodes}).")

    # Partition along each row to extract the k smallest distances without full sort.
    k_nearest = np.partition(dist, kth=k_val - 1, axis=1)[:, :k_val]
    mean_dists = np.mean(k_nearest, axis=1).astype(np.float64, copy=False)
    mean_dists.setflags(write=False)
    return mean_dists


def compute_regime_density_stats(
    embeddings_or_distances: np.ndarray,
    regimes: Sequence[str],
    k: int,
    *,
    is_distance_matrix: bool = False,
    metric: str = "euclidean",
) -> dict[str, dict[str, float]]:
    """Aggregate per-regime mean, median, and std of k-NN mean distance ``r_bar_k(i)``."""
    if isinstance(regimes, (str, bytes)):
        raise ValueError("regimes must be a sequence of string labels, not a single string.")
    regime_list = [str(r) for r in regimes]

    mean_knn_dists = compute_per_node_knn_distance(
        embeddings_or_distances,
        k=k,
        is_distance_matrix=is_distance_matrix,
        metric=metric,
    )
    n_nodes = mean_knn_dists.shape[0]
    if len(regime_list) != n_nodes:
        raise ValueError(
            f"len(regimes) ({len(regime_list)}) must match N ({n_nodes})."
        )

    global_mean = float(np.mean(mean_knn_dists))
    unique_labels = sorted(set(regime_list))
    stats: dict[str, dict[str, float]] = {}
    for label in unique_labels:
        indices = [i for i, r in enumerate(regime_list) if r == label]
        vals = mean_knn_dists[indices]
        mean_val = float(np.mean(vals))
        median_val = float(np.median(vals))
        std_val = float(np.std(vals, ddof=0))
        rel_ratio = float(mean_val / global_mean) if global_mean > 0.0 else 0.0
        stats[label] = {
            "n_nodes": len(indices),
            "mean_knn_distance": mean_val,
            "median_knn_distance": median_val,
            "std_knn_distance": std_val,
            "relative_to_global_mean": rel_ratio,
        }
    return stats
