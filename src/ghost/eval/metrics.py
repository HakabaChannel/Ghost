"""Domain-agnostic comparison metrics, ground-truth purity, and Ghost fingerprints (M4, R4-2).

This module MUST remain strictly domain-agnostic (no imports from ``ghost.worlds``).
Only the Python standard library, ``numpy``, and ``ghost.core`` are permitted here.
"""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ghost.core.knn import chart_to_adjacency_mask
from ghost.core.types import GhostGraph, LocalChart, assert_anchor_alignment

_EPS = 1e-12
HEAT_KERNEL_TIMES: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 5.0)
_COMPONENT_QUANTILES: tuple[float, ...] = (25.0, 50.0, 75.0, 90.0)
_NONZERO_EIG_TOL: float = 1e-9


def _validate_2d_finite_array(arr: Any, name: str) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        arr = np.asarray(arr, dtype=np.float64)
    if np.issubdtype(arr.dtype, np.bool_) or not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise ValueError(f"{name} must have real numeric dtype (got {arr.dtype}).")
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 2:
        raise ValueError(f"{name} must be 2-dimensional (N, D), got shape {out.shape}.")
    if out.shape[0] < 2 or out.shape[1] < 1:
        raise ValueError(
            f"{name} must have shape (N >= 2, D >= 1), got {out.shape}."
        )
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} must contain only finite values.")
    return out


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Compute column-centered Linear CKA between two 2D representation matrices.

    Invariants
    ----------
    - Strictly column-centered (per-feature mean subtracted across rows).
    - Invariant to orthogonal rotations and isotropic scaling.
    - Bounded in ``[0.0, 1.0]``.
    - Returns ``0.0`` safely (never NaN/Inf) when either matrix has zero variance.
    """
    x_arr = _validate_2d_finite_array(x, "x")
    y_arr = _validate_2d_finite_array(y, "y")
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"x and y must have the same number of rows (got {x_arr.shape[0]} vs {y_arr.shape[0]})."
        )

    xc = x_arr - np.mean(x_arr, axis=0, keepdims=True)
    yc = y_arr - np.mean(y_arr, axis=0, keepdims=True)

    # Use feature-space Gram when D <= N, or sample-space Gram when N < D.
    n_samples = xc.shape[0]
    if xc.shape[1] <= n_samples:
        norm_xx = float(np.linalg.norm(xc.T @ xc, ord="fro"))
    else:
        norm_xx = float(np.linalg.norm(xc @ xc.T, ord="fro"))

    if yc.shape[1] <= n_samples:
        norm_yy = float(np.linalg.norm(yc.T @ yc, ord="fro"))
    else:
        norm_yy = float(np.linalg.norm(yc @ yc.T, ord="fro"))

    denom = norm_xx * norm_yy
    if not math.isfinite(denom) or denom <= _EPS:
        return 0.0

    cross = yc.T @ xc
    hsic_xy = float(np.sum(cross * cross))
    score = hsic_xy / denom
    if not math.isfinite(score):
        return 0.0
    return float(np.clip(score, 0.0, 1.0))


def _precision_recall_f1_from_masks(
    pred_mask: np.ndarray, gt_mask: np.ndarray
) -> dict[str, float]:
    n_edges = int(np.count_nonzero(pred_mask))
    n_gt = int(np.count_nonzero(gt_mask))
    tp = int(np.count_nonzero(pred_mask & gt_mask))

    precision = float(tp / n_edges) if n_edges > 0 else 0.0
    recall = float(tp / n_gt) if n_gt > 0 else 0.0
    denom = precision + recall
    f1 = float(2.0 * precision * recall / denom) if denom > 0.0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_edges": n_edges,
    }


def evaluate_chart_against_ground_truth(
    chart: LocalChart, gt_chart: LocalChart
) -> dict[str, float]:
    """Evaluate a single ``LocalChart``'s active directed edges against a ground-truth chart."""
    if not isinstance(chart, LocalChart) or not isinstance(gt_chart, LocalChart):
        raise ValueError("chart and gt_chart must be LocalChart instances.")
    assert_anchor_alignment(chart, gt_chart)

    pred_mask = chart_to_adjacency_mask(chart, min_weight=0.0)
    gt_mask = chart_to_adjacency_mask(gt_chart, min_weight=0.0)
    return _precision_recall_f1_from_masks(pred_mask, gt_mask)


def evaluate_ghost_against_ground_truth(
    ghost: GhostGraph | None, gt_chart: LocalChart
) -> dict[str, float]:
    """Evaluate a consensus ``GhostGraph`` against a ground-truth ``LocalChart``.

    Safely returns zeros when ``ghost is None``.
    """
    if not isinstance(gt_chart, LocalChart):
        raise ValueError("gt_chart must be a LocalChart instance.")
    if ghost is None:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "n_edges": 0,
        }
    if not isinstance(ghost, GhostGraph):
        raise ValueError("ghost must be a GhostGraph instance or None.")
    assert_anchor_alignment(ghost, gt_chart)

    n_anchors = gt_chart.n_anchors
    pred_mask = np.zeros((n_anchors, n_anchors), dtype=bool)
    adj = ghost.adjacency_indices
    pred_mask[adj[:, 0], adj[:, 1]] = True
    np.fill_diagonal(pred_mask, False)

    gt_mask = chart_to_adjacency_mask(gt_chart, min_weight=0.0)
    return _precision_recall_f1_from_masks(pred_mask, gt_mask)


@dataclass(frozen=True)
class GhostFingerprint:
    """Domain-agnostic topological & spectral structural fingerprint of a ``GhostGraph``."""

    n_nodes: int
    n_edges: int
    density: float
    mean_degree: float
    std_degree: float
    mean_clustering_coeff: float
    n_connected_components: int
    largest_component_ratio: float
    laplacian_spectrum: tuple[float, ...]
    mean_edge_weight: float
    std_edge_weight: float
    lcc_n_nodes: int = 0
    lcc_n_edges: int = 0
    lcc_nonzero_laplacian_spectrum: tuple[float, ...] = ()
    lcc_fiedler_value: float = 0.0
    all_nonzero_laplacian_spectrum: tuple[float, ...] = ()
    heat_kernel_trace: tuple[float, ...] = ()
    component_size_entropy: float = 0.0
    component_size_quantiles: tuple[float, ...] = ()
    isolated_node_ratio: float = 0.0
    transitivity: float = 0.0
    degree_assortativity: float = 0.0
    betti_1: int = 0
    cycle_rank_ratio: float = 0.0
    triangle_edge_ratio: float = 0.0

    def __post_init__(self) -> None:
        for int_name in (
            "n_nodes",
            "n_edges",
            "n_connected_components",
            "lcc_n_nodes",
            "lcc_n_edges",
            "betti_1",
        ):
            val = getattr(self, int_name)
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 0:
                raise ValueError(f"{int_name} must be a non-negative integer (got {val!r}).")
            object.__setattr__(self, int_name, int(val))

        for flt_name in (
            "density",
            "mean_degree",
            "std_degree",
            "mean_clustering_coeff",
            "largest_component_ratio",
            "mean_edge_weight",
            "std_edge_weight",
            "lcc_fiedler_value",
            "component_size_entropy",
            "isolated_node_ratio",
            "transitivity",
            "degree_assortativity",
            "cycle_rank_ratio",
            "triangle_edge_ratio",
        ):
            val = getattr(self, flt_name)
            if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
                raise ValueError(f"{flt_name} must be a finite float (got {val!r}).")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"{flt_name} must be finite (got {val!r}).")
            object.__setattr__(self, flt_name, fval)

        for unit_name in (
            "component_size_entropy",
            "isolated_node_ratio",
            "transitivity",
            "cycle_rank_ratio",
            "triangle_edge_ratio",
        ):
            uval = getattr(self, unit_name)
            if uval < 0.0 or uval > 1.0:
                raise ValueError(f"{unit_name} must be in [0.0, 1.0] (got {uval!r}).")

        if self.degree_assortativity < -1.0 or self.degree_assortativity > 1.0:
            raise ValueError(
                f"degree_assortativity must be in [-1.0, 1.0] (got {self.degree_assortativity!r})."
            )

        for spec_name in (
            "laplacian_spectrum",
            "lcc_nonzero_laplacian_spectrum",
            "all_nonzero_laplacian_spectrum",
            "heat_kernel_trace",
            "component_size_quantiles",
        ):
            spec_raw = getattr(self, spec_name)
            if not isinstance(spec_raw, (tuple, list)):
                raise ValueError(f"{spec_name} must be a tuple of finite floats.")
            validated_spec: list[float] = []
            for idx, ev in enumerate(spec_raw):
                if isinstance(ev, bool) or not isinstance(ev, (int, float, np.integer, np.floating)):
                    raise ValueError(f"{spec_name}[{idx}] must be a finite float.")
                fev = float(ev)
                if not math.isfinite(fev):
                    raise ValueError(f"{spec_name}[{idx}] must be finite (got {ev!r}).")
                if spec_name == "heat_kernel_trace" and not (0.0 < fev <= 1.0):
                    raise ValueError(
                        f"heat_kernel_trace[{idx}] must be in (0.0, 1.0] (got {ev!r})."
                    )
                if spec_name == "component_size_quantiles" and not (0.0 <= fev <= 1.0):
                    raise ValueError(
                        f"component_size_quantiles[{idx}] must be in [0.0, 1.0] (got {ev!r})."
                    )
                validated_spec.append(fev)
            object.__setattr__(self, spec_name, tuple(validated_spec))

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
            "density": self.density,
            "mean_degree": self.mean_degree,
            "std_degree": self.std_degree,
            "mean_clustering_coeff": self.mean_clustering_coeff,
            "n_connected_components": self.n_connected_components,
            "largest_component_ratio": self.largest_component_ratio,
            "laplacian_spectrum": list(self.laplacian_spectrum),
            "mean_edge_weight": self.mean_edge_weight,
            "std_edge_weight": self.std_edge_weight,
            "lcc_n_nodes": self.lcc_n_nodes,
            "lcc_n_edges": self.lcc_n_edges,
            "lcc_nonzero_laplacian_spectrum": list(self.lcc_nonzero_laplacian_spectrum),
            "lcc_fiedler_value": self.lcc_fiedler_value,
            "all_nonzero_laplacian_spectrum": list(self.all_nonzero_laplacian_spectrum),
            "heat_kernel_trace": list(self.heat_kernel_trace),
            "component_size_entropy": self.component_size_entropy,
            "component_size_quantiles": list(self.component_size_quantiles),
            "isolated_node_ratio": self.isolated_node_ratio,
            "transitivity": self.transitivity,
            "degree_assortativity": self.degree_assortativity,
            "betti_1": self.betti_1,
            "cycle_rank_ratio": self.cycle_rank_ratio,
            "triangle_edge_ratio": self.triangle_edge_ratio,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> GhostFingerprint:
        if not isinstance(payload, Mapping):
            raise ValueError("GhostFingerprint payload must be a mapping.")
        required = (
            "n_nodes",
            "n_edges",
            "density",
            "mean_degree",
            "std_degree",
            "mean_clustering_coeff",
            "n_connected_components",
            "largest_component_ratio",
            "laplacian_spectrum",
            "mean_edge_weight",
            "std_edge_weight",
        )
        for key in required:
            if key not in payload:
                raise ValueError(f"Missing required GhostFingerprint field: {key!r}.")
        return cls(
            n_nodes=int(payload["n_nodes"]),
            n_edges=int(payload["n_edges"]),
            density=float(payload["density"]),
            mean_degree=float(payload["mean_degree"]),
            std_degree=float(payload["std_degree"]),
            mean_clustering_coeff=float(payload["mean_clustering_coeff"]),
            n_connected_components=int(payload["n_connected_components"]),
            largest_component_ratio=float(payload["largest_component_ratio"]),
            laplacian_spectrum=tuple(float(v) for v in payload["laplacian_spectrum"]),
            mean_edge_weight=float(payload["mean_edge_weight"]),
            std_edge_weight=float(payload["std_edge_weight"]),
            lcc_n_nodes=int(payload.get("lcc_n_nodes", 0)),
            lcc_n_edges=int(payload.get("lcc_n_edges", 0)),
            lcc_nonzero_laplacian_spectrum=tuple(
                float(v) for v in payload.get("lcc_nonzero_laplacian_spectrum", ())
            ),
            lcc_fiedler_value=float(payload.get("lcc_fiedler_value", 0.0)),
            all_nonzero_laplacian_spectrum=payload.get("all_nonzero_laplacian_spectrum", ()),
            heat_kernel_trace=payload.get("heat_kernel_trace", ()),
            component_size_entropy=payload.get("component_size_entropy", 0.0),
            component_size_quantiles=payload.get("component_size_quantiles", ()),
            isolated_node_ratio=payload.get("isolated_node_ratio", 0.0),
            transitivity=payload.get("transitivity", 0.0),
            degree_assortativity=payload.get("degree_assortativity", 0.0),
            betti_1=payload.get("betti_1", 0),
            cycle_rank_ratio=payload.get("cycle_rank_ratio", 0.0),
            triangle_edge_ratio=payload.get("triangle_edge_ratio", 0.0),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw_json: str) -> GhostFingerprint:
        return cls.from_dict(json.loads(raw_json))


def _undirected_from_ghost(
    ghost: GhostGraph,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a ``GhostGraph`` into symmetric binary adjacency, weighted adjacency, and unique undirected weights."""
    n_nodes = ghost.n_anchors
    edge_weight_lists: dict[tuple[int, int], list[float]] = {}
    for (u_raw, v_raw), w_raw in zip(ghost.adjacency_indices, ghost.edge_weights):
        u, v = int(u_raw), int(v_raw)
        if u == v:
            continue
        key = (u, v) if u < v else (v, u)
        edge_weight_lists.setdefault(key, []).append(float(w_raw))

    adj_bin = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    adj_w = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    undirected_weights = np.empty(len(edge_weight_lists), dtype=np.float64)

    for idx, ((u, v), ws) in enumerate(edge_weight_lists.items()):
        w = float(np.mean(ws))
        adj_bin[u, v] = 1.0
        adj_bin[v, u] = 1.0
        adj_w[u, v] = w
        adj_w[v, u] = w
        undirected_weights[idx] = w

    return adj_bin, adj_w, undirected_weights


def _connected_components_full(
    adj_bin: np.ndarray,
) -> tuple[int, float, np.ndarray, np.ndarray]:
    """Return ``(n_components, largest_component_ratio, sorted_lcc_node_indices, component_sizes)``."""
    n_nodes = adj_bin.shape[0]
    if n_nodes == 0:
        empty = np.empty((0,), dtype=np.int64)
        return 0, 0.0, empty, empty
    visited = np.zeros(n_nodes, dtype=bool)
    n_components = 0
    largest_nodes: list[int] = []
    component_sizes: list[int] = []
    neighbors_list = [np.flatnonzero(adj_bin[i]) for i in range(n_nodes)]

    for start in range(n_nodes):
        if visited[start]:
            continue
        n_components += 1
        comp_nodes: list[int] = []
        queue: deque[int] = deque([start])
        visited[start] = True
        while queue:
            node = queue.popleft()
            comp_nodes.append(node)
            for nb in neighbors_list[node]:
                nb_i = int(nb)
                if not visited[nb_i]:
                    visited[nb_i] = True
                    queue.append(nb_i)
        component_sizes.append(len(comp_nodes))
        if len(comp_nodes) > len(largest_nodes):
            largest_nodes = comp_nodes

    largest_nodes.sort()
    lcc_arr = np.asarray(largest_nodes, dtype=np.int64)
    sizes_arr = np.asarray(component_sizes, dtype=np.int64)
    return n_components, float(len(largest_nodes) / n_nodes), lcc_arr, sizes_arr


def _connected_components_with_lcc(adj_bin: np.ndarray) -> tuple[int, float, np.ndarray]:
    """Return ``(n_components, largest_component_ratio, sorted_lcc_node_indices)``."""
    n_components, largest_ratio, lcc_arr, _ = _connected_components_full(adj_bin)
    return n_components, largest_ratio, lcc_arr


def _connected_components_stats(adj_bin: np.ndarray) -> tuple[int, float]:
    n_components, largest_ratio, _ = _connected_components_with_lcc(adj_bin)
    return n_components, largest_ratio


def _normalized_laplacian_eigenvalues(adj_bin: np.ndarray) -> np.ndarray:
    """Compute sorted eigenvalues in ``[0, 2]`` of the symmetric normalized Laplacian ``L_sym``."""
    n_nodes = adj_bin.shape[0]
    if n_nodes == 0:
        return np.empty((0,), dtype=np.float64)
    degrees = np.sum(adj_bin, axis=1)
    # Isolated nodes (deg == 0) have diagonal 0 so zero multiplicity equals n_components.
    inv_sqrt_deg = np.where(degrees > 0.0, 1.0 / np.sqrt(np.maximum(degrees, _EPS)), 0.0)
    diag_active = np.where(degrees > 0.0, 1.0, 0.0)
    norm_adj = (inv_sqrt_deg[:, None] * adj_bin) * inv_sqrt_deg[None, :]
    laplacian = np.diag(diag_active) - norm_adj
    laplacian = 0.5 * (laplacian + laplacian.T)
    eigvals = np.linalg.eigvalsh(laplacian)
    return np.clip(np.sort(eigvals), 0.0, 2.0)


def compute_ghost_fingerprint(
    ghost: GhostGraph | None,
    n_eigenvalues: int = 8,
) -> GhostFingerprint:
    """Compute a domain-agnostic topological and spectral fingerprint for a ``GhostGraph``.

    Safely returns an empty, all-finite ``GhostFingerprint`` when ``ghost is None``.
    """
    if isinstance(n_eigenvalues, bool) or not isinstance(n_eigenvalues, (int, np.integer)):
        raise ValueError("n_eigenvalues must be a positive integer.")
    n_eig = int(n_eigenvalues)
    if n_eig <= 0:
        raise ValueError(f"n_eigenvalues must be > 0 (got {n_eig}).")

    if ghost is None:
        return GhostFingerprint(
            n_nodes=0,
            n_edges=0,
            density=0.0,
            mean_degree=0.0,
            std_degree=0.0,
            mean_clustering_coeff=0.0,
            n_connected_components=0,
            largest_component_ratio=0.0,
            laplacian_spectrum=(),
            mean_edge_weight=0.0,
            std_edge_weight=0.0,
            lcc_n_nodes=0,
            lcc_n_edges=0,
            lcc_nonzero_laplacian_spectrum=(),
            lcc_fiedler_value=0.0,
        )

    if not isinstance(ghost, GhostGraph):
        raise ValueError("ghost must be a GhostGraph instance or None.")

    n_nodes = ghost.n_anchors
    adj_bin, _, undirected_weights = _undirected_from_ghost(ghost)
    n_edges = int(undirected_weights.shape[0])

    max_edges = n_nodes * (n_nodes - 1) / 2.0
    density = float(n_edges / max_edges) if max_edges > 0.0 else 0.0

    degrees = np.sum(adj_bin, axis=1)
    mean_degree = float(np.mean(degrees)) if n_nodes > 0 else 0.0
    std_degree = float(np.std(degrees, ddof=0)) if n_nodes > 0 else 0.0

    # Local clustering coefficient per node: c_i = (A^3)_{ii} / (d_i * (d_i - 1)) for d_i >= 2.
    a2 = adj_bin @ adj_bin
    twice_triangles = np.einsum("ij,ji->i", a2, adj_bin)
    denom_c = degrees * (degrees - 1.0)
    clustering = np.where(denom_c > 0.0, twice_triangles / np.maximum(denom_c, 1.0), 0.0)
    clustering = np.clip(clustering, 0.0, 1.0)
    mean_clustering = float(np.mean(clustering)) if n_nodes > 0 else 0.0

    # Higher-order topology metrics (pure NumPy, O(N^3), node-permutation invariant).
    denom_trans = float(np.sum(denom_c))
    transitivity = (
        float(np.clip(float(np.sum(twice_triangles)) / denom_trans, 0.0, 1.0))
        if denom_trans > 0.0
        else 0.0
    )

    if n_edges > 0:
        row_idx, col_idx = np.nonzero(adj_bin)
        deg_u = degrees[row_idx]
        deg_v = degrees[col_idx]
        du = deg_u - float(np.mean(deg_u))
        dv = deg_v - float(np.mean(deg_v))
        var_u = float(np.sum(du * du))
        var_v = float(np.sum(dv * dv))
        denom_assort = math.sqrt(var_u * var_v)
        if denom_assort > _EPS:
            raw_assort = float(np.sum(du * dv) / denom_assort)
            degree_assortativity = (
                float(np.clip(raw_assort, -1.0, 1.0)) if math.isfinite(raw_assort) else 0.0
            )
        else:
            degree_assortativity = 0.0

        tri_edge_mask = np.triu((a2 > 0.5) & (adj_bin > 0.5), k=1)
        n_tri_edges = int(np.count_nonzero(tri_edge_mask))
        triangle_edge_ratio = float(np.clip(n_tri_edges / float(n_edges), 0.0, 1.0))
    else:
        degree_assortativity = 0.0
        triangle_edge_ratio = 0.0

    n_components, largest_ratio, lcc_nodes, comp_sizes = _connected_components_full(adj_bin)
    betti_1 = max(0, n_edges - n_nodes + n_components)
    cycle_rank_ratio = (
        float(np.clip(float(betti_1) / float(n_edges), 0.0, 1.0)) if n_edges > 0 else 0.0
    )
    isolated_node_ratio = (
        float(np.clip(float(np.count_nonzero(degrees == 0.0)) / float(n_nodes), 0.0, 1.0))
        if n_nodes > 0
        else 0.0
    )
    if n_nodes > 0 and comp_sizes.size > 0:
        comp_probs = comp_sizes.astype(np.float64) / float(n_nodes)
        comp_size_quantiles = tuple(
            float(np.clip(v, 0.0, 1.0)) for v in np.percentile(comp_probs, _COMPONENT_QUANTILES)
        )
        if n_nodes > 1:
            pos_p = comp_probs[comp_probs > 0.0]
            raw_entropy = -float(np.sum(pos_p * np.log(pos_p))) / math.log(float(n_nodes))
            comp_size_entropy = float(np.clip(raw_entropy, 0.0, 1.0))
            if comp_size_entropy == 0.0:
                comp_size_entropy = 0.0
        else:
            comp_size_entropy = 0.0
    else:
        comp_size_quantiles = ()
        comp_size_entropy = 0.0

    eigvals = _normalized_laplacian_eigenvalues(adj_bin)
    k_eig = min(n_eig, n_nodes)
    spectrum = tuple(float(v) for v in eigvals[:k_eig])

    all_nz_eigs = eigvals[eigvals > _NONZERO_EIG_TOL]
    k_all_nz = min(n_eig, int(all_nz_eigs.shape[0]))
    all_nonzero_spectrum = tuple(float(v) for v in all_nz_eigs[:k_all_nz])

    if n_nodes > 0:
        times = np.asarray(HEAT_KERNEL_TIMES, dtype=np.float64)
        hk_raw = np.mean(np.exp(-times[:, None] * eigvals[None, :]), axis=1)
        heat_kernel_trace = tuple(float(np.clip(v, _EPS, 1.0)) for v in hk_raw)
    else:
        heat_kernel_trace = ()

    # M6.5: Largest Connected Component (LCC) non-zero Laplacian spectrum (starting at Fiedler lambda_2).
    lcc_n_nodes = int(lcc_nodes.shape[0])
    if lcc_n_nodes <= 1:
        lcc_n_edges = 0
        lcc_nonzero_spectrum: tuple[float, ...] = ()
        lcc_fiedler_value = 0.0
    else:
        lcc_adj = adj_bin[np.ix_(lcc_nodes, lcc_nodes)]
        lcc_n_edges = int(round(float(np.sum(lcc_adj)) / 2.0))
        lcc_eigs = _normalized_laplacian_eigenvalues(lcc_adj)
        # LCC is connected, so lcc_eigs[0] ~= 0.0; drop it to obtain the non-zero spectrum [lambda_2, ...].
        nonzero_eigs = lcc_eigs[1:]
        k_lcc = min(n_eig, int(nonzero_eigs.shape[0]))
        lcc_nonzero_spectrum = tuple(float(v) for v in nonzero_eigs[:k_lcc])
        lcc_fiedler_value = float(lcc_nonzero_spectrum[0]) if lcc_nonzero_spectrum else 0.0

    mean_ew = float(np.mean(undirected_weights)) if n_edges > 0 else 0.0
    std_ew = float(np.std(undirected_weights, ddof=0)) if n_edges > 0 else 0.0

    return GhostFingerprint(
        n_nodes=n_nodes,
        n_edges=n_edges,
        density=density,
        mean_degree=mean_degree,
        std_degree=std_degree,
        mean_clustering_coeff=mean_clustering,
        n_connected_components=n_components,
        largest_component_ratio=largest_ratio,
        laplacian_spectrum=spectrum,
        mean_edge_weight=mean_ew,
        std_edge_weight=std_ew,
        lcc_n_nodes=lcc_n_nodes,
        lcc_n_edges=lcc_n_edges,
        lcc_nonzero_laplacian_spectrum=lcc_nonzero_spectrum,
        lcc_fiedler_value=lcc_fiedler_value,
        all_nonzero_laplacian_spectrum=all_nonzero_spectrum,
        heat_kernel_trace=heat_kernel_trace,
        component_size_entropy=comp_size_entropy,
        component_size_quantiles=comp_size_quantiles,
        isolated_node_ratio=isolated_node_ratio,
        transitivity=transitivity,
        degree_assortativity=degree_assortativity,
        betti_1=betti_1,
        cycle_rank_ratio=cycle_rank_ratio,
        triangle_edge_ratio=triangle_edge_ratio,
    )
