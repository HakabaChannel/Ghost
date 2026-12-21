"""Pure-NumPy local k-nearest-neighbor chart construction for Project Ghost.

This module MUST remain strictly independent of ``ghost.worlds``, ``ghost.bodies``,
``ghost.eval``, ``ghost.viz``, ``ghost.genesis``, and third-party ML/SciPy frameworks.
Only the Python standard library and ``numpy`` are permitted here.
"""

from __future__ import annotations

import math

import numpy as np

from ghost.core.types import EmbeddingBundle, LocalChart

_SUPPORTED_METRICS = frozenset({"cosine", "euclidean"})


def _pairwise_distances(embeddings: np.ndarray, metric: str) -> np.ndarray:
    """Compute finite pairwise distance matrix with +inf on the diagonal."""
    x = np.asarray(embeddings, dtype=np.float64)
    n_anchors = x.shape[0]

    if metric == "euclidean":
        sq_norms = np.einsum("ij,ij->i", x, x)
        dist_sq = sq_norms[:, None] + sq_norms[None, :] - 2.0 * (x @ x.T)
        np.maximum(dist_sq, 0.0, out=dist_sq)
        dist = np.sqrt(dist_sq)
    elif metric == "cosine":
        norms = np.linalg.norm(x, axis=1)
        if not bool(np.all(np.isfinite(norms))) or bool(
            np.any(norms <= np.finfo(np.float64).tiny)
        ):
            raise ValueError(
                "Cosine metric requires all embedding vectors to have strictly positive finite norm."
            )
        x_unit = x / norms[:, None]
        sim = x_unit @ x_unit.T
        np.clip(sim, -1.0, 1.0, out=sim)
        dist = 1.0 - sim
        np.clip(dist, 0.0, 2.0, out=dist)
    else:
        raise ValueError(
            f"Unsupported metric {metric!r}. Supported metrics are: {sorted(_SUPPORTED_METRICS)}."
        )

    if not bool(np.all(np.isfinite(dist))):
        raise ValueError("Pairwise distance computation produced non-finite values.")

    np.fill_diagonal(dist, np.inf)
    return dist


def build_local_chart(
    bundle: EmbeddingBundle,
    k: int,
    metric: str = "cosine",
    mutual_only: bool = False,
) -> LocalChart:
    """Build a deterministic ``LocalChart`` from an ``EmbeddingBundle``.

    Specifications
    --------------
    - Supported metrics: ``"cosine"`` and ``"euclidean"``.
    - Zero-norm rows are explicitly rejected with ``ValueError`` when
      ``metric="cosine"`` so division-by-zero NaNs can never leak.
    - Self-loops are completely excluded by setting diagonal distances to ``+inf``.
    - Ties in distance are broken deterministically in ascending anchor-index order
      via stable sorting (``kind="stable"``).
    - Edge weights are computed as ``1.0 / (1.0 + d)``, which is strictly positive
      ``(0, 1]``, finite, and monotonically decreasing with distance ``d >= 0``.
    - When ``mutual_only=True``, the ``(N, k)`` shape contract of ``LocalChart`` is
      preserved: ``neighbors`` still holds the top-``k`` directed indices, while
      non-mutual edges (where ``i`` is not among ``j``'s top-``k`` neighbors) are
      assigned weight ``0.0``. Downstream consumers (such as
      ``chart_to_neighbor_sets`` and ``compute_local_overlap``) treat entries with
      ``weight > 0.0`` as active edges.
    """
    if not isinstance(bundle, EmbeddingBundle):
        raise ValueError("bundle must be an EmbeddingBundle instance.")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be a positive integer.")
    k_val = int(k)
    n_anchors = bundle.n_anchors
    if k_val <= 0 or k_val >= n_anchors:
        raise ValueError(
            f"k ({k_val}) must satisfy 1 <= k < n_anchors ({n_anchors})."
        )
    if not isinstance(metric, str) or metric not in _SUPPORTED_METRICS:
        raise ValueError(
            f"Unsupported metric {metric!r}. Supported metrics are: {sorted(_SUPPORTED_METRICS)}."
        )
    if not isinstance(mutual_only, bool):
        raise ValueError("mutual_only must be a boolean.")

    dist = _pairwise_distances(bundle.embeddings, metric=metric)

    # Stable argsort breaks equal distances deterministically by ascending column index.
    order = np.argsort(dist, axis=1, kind="stable")
    neighbors = order[:, :k_val].astype(np.int64, copy=True)
    knn_dists = np.take_along_axis(dist, neighbors, axis=1)

    weights = 1.0 / (1.0 + knn_dists)

    if mutual_only:
        directed_mask = np.zeros((n_anchors, n_anchors), dtype=bool)
        row_idx = np.arange(n_anchors)[:, None]
        directed_mask[row_idx, neighbors] = True
        is_mutual = directed_mask[neighbors, row_idx]
        weights = np.where(is_mutual, weights, 0.0)

    return LocalChart(
        source_id=bundle.body_id,
        layer_name=bundle.layer_name,
        anchor_ids=bundle.anchor_ids,
        k=k_val,
        neighbors=neighbors,
        weights=weights.astype(np.float64, copy=False),
    )


def chart_to_neighbor_sets(
    chart: LocalChart,
    min_weight: float = 0.0,
) -> list[set[int]]:
    """Convert a ``LocalChart`` into per-anchor sets of active neighbor indices.

    An entry ``neighbors[i, r]`` is included iff ``weights[i, r] > min_weight``.
    With the default ``min_weight=0.0``, zero-weighted (e.g. non-mutual masked)
    entries are excluded.
    """
    if not isinstance(chart, LocalChart):
        raise ValueError("chart must be a LocalChart instance.")
    if isinstance(min_weight, bool) or not isinstance(
        min_weight, (int, float, np.integer, np.floating)
    ):
        raise ValueError("min_weight must be a finite real number.")
    threshold = float(min_weight)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(f"min_weight must be finite and >= 0.0 (got {min_weight!r}).")

    neighbor_sets: list[set[int]] = []
    for i in range(chart.n_anchors):
        active_mask = chart.weights[i] > threshold
        active_neighbors = chart.neighbors[i, active_mask]
        neighbor_sets.append({int(j) for j in active_neighbors})
    return neighbor_sets


def chart_to_adjacency_mask(
    chart: LocalChart,
    min_weight: float = 0.0,
) -> np.ndarray:
    """Convert a ``LocalChart`` into a boolean ``(N, N)`` active-edge mask.

    Entry ``mask[i, j]`` is ``True`` iff ``j`` is in row ``i`` with
    ``weight > min_weight``. Diagonal entries are always ``False``.
    """
    if not isinstance(chart, LocalChart):
        raise ValueError("chart must be a LocalChart instance.")
    if isinstance(min_weight, bool) or not isinstance(
        min_weight, (int, float, np.integer, np.floating)
    ):
        raise ValueError("min_weight must be a finite real number.")
    threshold = float(min_weight)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(f"min_weight must be finite and >= 0.0 (got {min_weight!r}).")

    n_anchors = chart.n_anchors
    mask = np.zeros((n_anchors, n_anchors), dtype=bool)
    active = chart.weights > threshold
    rows, cols = np.nonzero(active)
    if rows.size > 0:
        mask[rows, chart.neighbors[rows, cols]] = True
    np.fill_diagonal(mask, False)
    return mask
