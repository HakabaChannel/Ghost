"""Phase U-2.5 Batch U2.5-A Audit Script: Axis Split Latency, Cluster-Independent Scaling,
exp10 3W->4W Re-Verification, (alpha, beta) Sensitivity Table, and Isolated Shortcut-Resistant Pilot.

Strict invariants:
- Read-only access to ``artifacts/exp10_maze_ood/`` and ``artifacts/exp09_unified_3world_wd/``.
- Writes ONLY under ``--output-dir`` (default: ``artifacts/phase_u25_ood_audit/``).
- Candidate shortcut-resistant features (Effective Resistance & Edge Jaccard / 2-Hop Support)
  are strictly isolated inside this script (pure NumPy, zero scipy, zero edits to conditioning.py).

Usage:
    python experiments/exp10b_u25_ood_audit.py --quick
    python experiments/exp10b_u25_ood_audit.py
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ghost.core.types import GhostGraph
from ghost.genesis import (
    Axis1OODResult,
    Axis2StructResult,
    TwoAxisOODConfig,
    TwoAxisOODDetector,
    extract_ghost_geodesic_vector,
    extract_ghost_topology_vector,
    make_rewired_null_ghost,
)
from ghost.genesis.ood_detector import _compute_robust_threshold
from ghost.worlds.maze import MazeParams, MazeWorld

EXP10_ARTIFACT_DIR = _REPO_ROOT / "artifacts" / "exp10_maze_ood"
DEFAULT_OUTPUT_DIR = _REPO_ROOT / "artifacts" / "phase_u25_ood_audit"

R1_WORLDS: tuple[str, ...] = ("pendulum", "lorenz", "modular")
SENSITIVITY_SPECS: tuple[dict[str, Any], ...] = (
    {"name": "ci_0.05_0.01", "scaling_mode": "cluster_independent", "alpha": 0.05, "beta": 0.01},
    {"name": "ci_0.10_0.05", "scaling_mode": "cluster_independent", "alpha": 0.10, "beta": 0.05},
    {"name": "ci_0.15_0.05", "scaling_mode": "cluster_independent", "alpha": 0.15, "beta": 0.05},
    {"name": "ci_0.20_0.05", "scaling_mode": "cluster_independent", "alpha": 0.20, "beta": 0.05},
    {"name": "global", "scaling_mode": "global", "alpha": 0.15, "beta": 0.05},
)
SHORTCUT_RATES: tuple[float, ...] = (0.00, 0.01, 0.02, 0.03)


def _load_exp10_module() -> Any:
    """Import exp10_maze_ood_and_4world.py read-only to reuse exact 3-body Consensus Ghost helpers."""
    exp10_path = _REPO_ROOT / "experiments" / "exp10_maze_ood_and_4world.py"
    spec = importlib.util.spec_from_file_location("exp10_maze_ood_and_4world", exp10_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from {exp10_path}.")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp10_maze_ood_and_4world"] = mod
    spec.loader.exec_module(mod)
    return mod


def _exp10_maze_worker_proxy(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker proxy delegating to exp10._train_maze_world_worker."""
    mod = _load_exp10_module()
    return mod._train_maze_world_worker(job)


def _snapshot_exp10_hashes() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not EXP10_ARTIFACT_DIR.exists():
        return out
    for path in sorted(EXP10_ARTIFACT_DIR.iterdir()):
        if not path.is_file():
            continue
        h = hashlib.sha256(path.read_bytes()).hexdigest().upper()[:16]
        out[path.name] = {"bytes": int(path.stat().st_size), "sha256_16": h}
    return out


def _max_axis1_dict_diff(
    d1: Mapping[str, Any],
    d2: Mapping[str, Any],
    *,
    shared_clusters: Sequence[str] | None = None,
) -> float:
    """Compute max absolute numerical/decision difference across Axis 1 fields."""
    max_diff = 0.0
    scalar_keys = (
        "atlas_nearest_k_rms_dist",
        "atlas_global_rms_norm",
        "atlas_threshold",
        "atlas_ood_ratio",
        "local_block_ood_ratio",
    )
    for k in scalar_keys:
        max_diff = max(max_diff, abs(float(d1[k]) - float(d2[k])))
    g1, g2 = d1.get("geodesic_block_ood_ratio"), d2.get("geodesic_block_ood_ratio")
    if (g1 is None) != (g2 is None):
        return float("inf")
    if g1 is not None and g2 is not None:
        max_diff = max(max_diff, abs(float(g1) - float(g2)))
    for k in ("is_ood_atlas", "closest_cluster", "dominant_atlas_block"):
        if d1.get(k) != d2.get(k):
            return float("inf")
    for map_key in ("per_cluster_min_dist", "per_cluster_nearest_k_dist", "per_cluster_ood_ratio"):
        m1, m2 = d1[map_key], d2[map_key]
        keys = shared_clusters if shared_clusters is not None else sorted(set(m1.keys()) | set(m2.keys()))
        for ck in keys:
            if ck not in m1 or ck not in m2:
                return float("inf")
            max_diff = max(max_diff, abs(float(m1[ck]) - float(m2[ck])))
    drv1, drv2 = d1["top_atlas_drivers"], d2["top_atlas_drivers"]
    if len(drv1) != len(drv2):
        return float("inf")
    for (n1, v1), (n2, v2) in zip(drv1, drv2):
        if n1 != n2:
            return float("inf")
        max_diff = max(max_diff, abs(float(v1) - float(v2)))
    return float(max_diff)


def _max_full_vs_split_diff(
    full_d: Mapping[str, Any],
    a1_d: Mapping[str, Any],
    a2_d: Mapping[str, Any],
) -> float:
    max_diff = _max_axis1_dict_diff(full_d, a1_d)
    for k in (
        "struct_null_rms_dist",
        "struct_null_loo_mean",
        "struct_null_loo_std",
        "struct_z_score",
        "struct_empirical_p",
        "struct_threshold",
    ):
        max_diff = max(max_diff, abs(float(full_d[k]) - float(a2_d[k])))
    for k in ("n_active_topo_dims", "is_structured"):
        if full_d[k] != a2_d[k]:
            return float("inf")
    drv1, drv2 = full_d["top_struct_drivers"], a2_d["top_struct_drivers"]
    if len(drv1) != len(drv2):
        return float("inf")
    for (n1, v1), (n2, v2) in zip(drv1, drv2):
        if n1 != n2:
            return float("inf")
        max_diff = max(max_diff, abs(float(v1) - float(v2)))
    return float(max_diff)


def _axis1_compact(res: Axis1OODResult) -> dict[str, Any]:
    return {
        "atlas_ood_ratio": float(res.atlas_ood_ratio),
        "local_block_ood_ratio": float(res.local_block_ood_ratio),
        "geodesic_block_ood_ratio": None
        if res.geodesic_block_ood_ratio is None
        else float(res.geodesic_block_ood_ratio),
        "dominant_atlas_block": str(res.dominant_atlas_block),
        "closest_cluster": res.closest_cluster,
        "is_ood_atlas": bool(res.is_ood_atlas),
        "per_cluster_ood_ratio": {k: float(v) for k, v in res.per_cluster_ood_ratio.items()},
        "top_atlas_drivers": [[n, float(v)] for n, v in res.top_atlas_drivers],
    }


def _full_compact(res: Any) -> dict[str, Any]:
    return {
        "atlas_ood_ratio": float(res.atlas_ood_ratio),
        "local_block_ood_ratio": float(res.local_block_ood_ratio),
        "geodesic_block_ood_ratio": None
        if res.geodesic_block_ood_ratio is None
        else float(res.geodesic_block_ood_ratio),
        "dominant_atlas_block": str(res.dominant_atlas_block),
        "closest_cluster": res.closest_cluster,
        "is_ood_atlas": bool(res.is_ood_atlas),
        "per_cluster_ood_ratio": {k: float(v) for k, v in res.per_cluster_ood_ratio.items()},
        "struct_z_score": float(res.struct_z_score),
        "is_structured": bool(res.is_structured),
        "quadrant": str(res.quadrant),
        "top_atlas_drivers": [[n, float(v)] for n, v in res.top_atlas_drivers],
    }


# ---------------------------------------------------------------------------
# Isolated Candidate Shortcut-Resistant Feature Extractors (U25A-G3 ONLY)
# Pure NumPy + stdlib, ZERO scipy, ZERO edits to src/ghost/genesis/conditioning.py
# ---------------------------------------------------------------------------

_REFF_FEATURE_NAMES: tuple[str, ...] = (
    "cand_reff_mean",
    "cand_reff_std",
    "cand_reff_q25",
    "cand_reff_median",
    "cand_reff_q75",
    "cand_reff_iqr",
    "cand_reff_q90",
    "cand_reff_bridge_ratio",
    "cand_reff_high_ratio",
)

_EDGE_JACC_FEATURE_NAMES: tuple[str, ...] = (
    "cand_edge_jacc_mean",
    "cand_edge_jacc_std",
    "cand_edge_jacc_median",
    "cand_edge_jacc_q90",
    "cand_edge_no_tri_ratio",
    "cand_edge_hop2_support_ratio",
    "cand_edge_c4_norm_mean",
    "cand_edge_jacc2_mean",
)


def _undirected_binary_graph(ghost_graph: GhostGraph) -> tuple[np.ndarray, list[tuple[int, int]], list[list[int]]]:
    n = ghost_graph.n_anchors
    adj = np.zeros((n, n), dtype=np.bool_)
    for u_raw, v_raw in ghost_graph.adjacency_indices:
        u, v = int(u_raw), int(v_raw)
        if u != v:
            adj[u, v] = True
            adj[v, u] = True
    iu, iv = np.nonzero(np.triu(adj, k=1))
    edges = [(int(u), int(v)) for u, v in zip(iu.tolist(), iv.tolist())]
    adj_lists: list[list[int]] = [np.flatnonzero(adj[i]).tolist() for i in range(n)]
    return adj, edges, adj_lists


def extract_effective_resistance_features(ghost_graph: GhostGraph) -> np.ndarray:
    """Isolated pure-NumPy Effective Resistance distribution summary (9D) via component-wise pinv."""
    adj, edges, adj_lists = _undirected_binary_graph(ghost_graph)
    n = adj.shape[0]
    if n <= 1 or len(edges) == 0:
        return np.zeros(len(_REFF_FEATURE_NAMES), dtype=np.float64)

    visited = [False] * n
    all_reff: list[float] = []
    for start in range(n):
        if visited[start]:
            continue
        visited[start] = True
        comp: list[int] = []
        q: deque[int] = deque([start])
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj_lists[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        m_c = len(comp)
        if m_c < 2:
            continue
        idx_arr = np.asarray(comp, dtype=np.int64)
        a_c = adj[np.ix_(idx_arr, idx_arr)].astype(np.float64)
        deg_c = np.sum(a_c, axis=1)
        lap_c = np.diag(deg_c) - a_c
        l_pinv = np.linalg.pinv(lap_c, rcond=1e-10, hermitian=True)
        diag_pinv = np.diag(l_pinv)
        eu, ev = np.nonzero(np.triu(a_c > 0.0, k=1))
        reff_c = diag_pinv[eu] + diag_pinv[ev] - 2.0 * l_pinv[eu, ev]
        reff_c = np.clip(reff_c, 0.0, 1.0)
        all_reff.extend(reff_c.tolist())

    if len(all_reff) == 0:
        return np.zeros(len(_REFF_FEATURE_NAMES), dtype=np.float64)

    arr = np.asarray(all_reff, dtype=np.float64)
    q25, med, q75, q90 = np.percentile(arr, [25.0, 50.0, 75.0, 90.0])
    vec = np.array(
        [
            float(np.mean(arr)),
            float(np.std(arr, ddof=0)),
            float(q25),
            float(med),
            float(q75),
            float(q75 - q25),
            float(q90),
            float(np.mean(arr >= 0.99)),
            float(np.mean(arr >= 0.50)),
        ],
        dtype=np.float64,
    )
    if not bool(np.all(np.isfinite(vec))):
        raise ValueError("Effective resistance vector contains non-finite values.")
    return vec


def extract_edge_jaccard_support_features(ghost_graph: GhostGraph) -> np.ndarray:
    """Isolated pure-NumPy Local Edge Jaccard & 2-Hop Support summary (8D)."""
    adj, edges, _ = _undirected_binary_graph(ghost_graph)
    if adj.shape[0] <= 1 or len(edges) == 0:
        return np.zeros(len(_EDGE_JACC_FEATURE_NAMES), dtype=np.float64)

    a_f = adj.astype(np.float64)
    deg = np.sum(a_f, axis=1)
    a2 = a_f @ a_f
    a3 = a2 @ a_f

    # 2-hop binary reachability (excluding self)
    reach2 = ((a_f + a2) > 0.0).astype(np.float64)
    np.fill_diagonal(reach2, 0.0)
    r2_deg = np.sum(reach2, axis=1)
    r2_inter = reach2 @ reach2

    eu = np.asarray([e[0] for e in edges], dtype=np.int64)
    ev = np.asarray([e[1] for e in edges], dtype=np.int64)

    # 1-hop common neighbors c1(u, v) = |N(u) cap N(v)|
    c1 = a2[eu, ev]
    # Union excluding endpoints: (deg[u] - 1) + (deg[v] - 1) - c1
    u1 = (deg[eu] - 1.0) + (deg[ev] - 1.0) - c1
    jacc1 = np.where(u1 > 0.0, c1 / np.maximum(u1, 1.0), 0.0)

    # Exact length-3 alternative paths (4-cycles containing edge (u, v)):
    # A^3[u, v] - (deg[u] + deg[v] - 1)
    c4 = np.maximum(0.0, a3[eu, ev] - (deg[eu] + deg[ev] - 1.0))
    c4_denom = np.maximum((deg[eu] - 1.0) * (deg[ev] - 1.0), 1.0)
    c4_norm = np.clip(c4 / c4_denom, 0.0, 1.0)

    # 2-hop neighborhood Jaccard (excluding u and v themselves, since both reach each other)
    c2 = np.maximum(0.0, r2_inter[eu, ev])
    u2 = np.maximum(0.0, (r2_deg[eu] - 1.0) + (r2_deg[ev] - 1.0) - c2)
    jacc2 = np.where(u2 > 0.0, c2 / np.maximum(u2, 1.0), 0.0)

    no_tri_ratio = float(np.mean(c1 <= 0.5))
    hop2_support_ratio = float(np.mean((c1 >= 0.5) | (c4 >= 0.5)))
    med_j1, q90_j1 = np.percentile(jacc1, [50.0, 90.0])

    vec = np.array(
        [
            float(np.mean(jacc1)),
            float(np.std(jacc1, ddof=0)),
            float(med_j1),
            float(q90_j1),
            no_tri_ratio,
            hop2_support_ratio,
            float(np.mean(c4_norm)),
            float(np.mean(jacc2)),
        ],
        dtype=np.float64,
    )
    if not bool(np.all(np.isfinite(vec))):
        raise ValueError("Edge Jaccard support vector contains non-finite values.")
    return vec


def extract_combined_shortcut_resistant_features(ghost_graph: GhostGraph) -> np.ndarray:
    return np.concatenate(
        [
            extract_effective_resistance_features(ghost_graph),
            extract_edge_jaccard_support_features(ghost_graph),
        ],
        axis=0,
    )


def _inject_random_shortcuts(
    ghost_graph: GhostGraph,
    rate: float,
    seed: int,
) -> GhostGraph:
    """Inject ``round(rate * |E_undir|)`` random non-existing undirected shortcut edges."""
    if rate <= 0.0:
        return ghost_graph
    adj, edges, _ = _undirected_binary_graph(ghost_graph)
    n = adj.shape[0]
    n_add = int(round(rate * len(edges)))
    if n_add <= 0:
        return ghost_graph

    non_edges = np.argwhere(np.triu(~adj, k=1))
    if non_edges.shape[0] == 0:
        return ghost_graph
    n_add = min(n_add, int(non_edges.shape[0]))
    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(int(non_edges.shape[0]), size=n_add, replace=False)
    added_pairs = non_edges[chosen_idx]

    new_edges: list[tuple[int, int]] = [(int(u), int(v)) for u, v in ghost_graph.adjacency_indices]
    edge_set = set(new_edges)
    for u, v in added_pairs:
        ui, vi = int(u), int(v)
        if (ui, vi) not in edge_set:
            new_edges.append((ui, vi))
            edge_set.add((ui, vi))
        if (vi, ui) not in edge_set:
            new_edges.append((vi, ui))
            edge_set.add((vi, ui))
    new_adj = np.asarray(new_edges, dtype=np.int64)
    new_weights = np.ones(new_adj.shape[0], dtype=np.float64)
    return GhostGraph(
        world_id=ghost_graph.world_id,
        anchor_ids=ghost_graph.anchor_ids,
        source_ids=ghost_graph.source_ids,
        adjacency_indices=new_adj,
        edge_weights=new_weights,
        null_baseline_mean=ghost_graph.null_baseline_mean,
        null_baseline_std=ghost_graph.null_baseline_std,
        calibrated_alignment_score=ghost_graph.calibrated_alignment_score,
    )


class _IsolatedClusterBlockScorer:
    """Minimal cluster-independent multi-block Axis 1 scorer for U25A-G3 pilot evaluation."""

    def __init__(
        self,
        block_extractors: Mapping[str, Callable[[GhostGraph], np.ndarray]],
        *,
        feature_cache: dict[tuple[str, int], tuple[GhostGraph, np.ndarray]] | None = None,
        k_neighbors: int = 2,
        sigma: float = 3.0,
        max_ratio: float = 1.05,
        rel_scale_floor: float = 0.15,
        scale_floor: float = 1e-3,
        alpha: float = 0.15,
        beta: float = 0.05,
    ) -> None:
        self._extractors = dict(block_extractors)
        self._cache: dict[tuple[str, int], tuple[GhostGraph, np.ndarray]] = (
            {} if feature_cache is None else feature_cache
        )
        self._k = k_neighbors
        self._sigma = sigma
        self._max_ratio = max_ratio
        self._rel_scale_floor = rel_scale_floor
        self._scale_floor = scale_floor
        self._alpha = alpha
        self._beta = beta
        self._scalers: dict[str, dict[str, dict[str, Any]]] = {}

    def _get_feat(self, bname: str, g: GhostGraph, *, use_cache: bool = True) -> np.ndarray:
        if not use_cache:
            return self._extractors[bname](g).astype(np.float64)
        key = (bname, id(g))
        cached = self._cache.get(key)
        if cached is not None and cached[0] is g:
            return cached[1]
        val = self._extractors[bname](g).astype(np.float64)
        self._cache[key] = (g, val)
        return val

    def fit(self, graphs: Sequence[GhostGraph], labels: Sequence[str]) -> _IsolatedClusterBlockScorer:
        self._scalers = {}
        unique_clusters = sorted(set(labels))
        for bname in self._extractors:
            raw = np.stack([self._get_feat(bname, g) for g in graphs], axis=0)
            b_scalers: dict[str, dict[str, Any]] = {}
            for cname in unique_clusters:
                idxs = [i for i, lbl in enumerate(labels) if lbl == cname]
                raw_c = raw[idxs]
                mu_c = np.mean(raw_c, axis=0)
                sd_raw_c = np.std(raw_c, axis=0, ddof=0)
                sd_c = np.maximum(sd_raw_c, np.maximum(self._alpha * np.abs(mu_c), self._beta))
                z_c = (raw_c - mu_c[None, :]) / sd_c[None, :]
                m_c = int(z_c.shape[0])
                k_c = min(self._k, m_c - 1)
                d_loo = np.empty(m_c, dtype=np.float64)
                for j in range(m_c):
                    diffs = z_c - z_c[j : j + 1, :]
                    rms = np.sqrt(np.mean(diffs * diffs, axis=1))
                    rms[j] = np.inf
                    d_loo[j] = float(np.mean(np.partition(rms, k_c - 1)[:k_c]))
                tau_c = _compute_robust_threshold(
                    d_loo,
                    sigma=self._sigma,
                    max_ratio=self._max_ratio,
                    rel_scale_floor=self._rel_scale_floor,
                    scale_floor=self._scale_floor,
                )
                b_scalers[cname] = {"mean": mu_c, "std": sd_c, "z_atlas": z_c, "threshold": tau_c}
            self._scalers[bname] = b_scalers
        return self

    def score(self, g: GhostGraph, *, use_cache: bool = True) -> dict[str, Any]:
        feats = {bname: self._get_feat(bname, g, use_cache=use_cache) for bname in self._extractors}
        clusters = sorted(next(iter(self._scalers.values())).keys())
        per_cluster_ratio: dict[str, float] = {}
        per_cluster_blocks: dict[str, dict[str, float]] = {}
        best_c: str | None = None
        best_r = math.inf
        for cname in clusters:
            b_ratios: dict[str, float] = {}
            for bname, phi in feats.items():
                st = self._scalers[bname][cname]
                z_q = (phi - st["mean"]) / st["std"]
                diffs = st["z_atlas"] - z_q[None, :]
                dists = np.sqrt(np.mean(diffs * diffs, axis=1))
                m_c = int(st["z_atlas"].shape[0])
                k_c = min(self._k, m_c - 1) if m_c >= 2 else 1
                d_c = float(np.mean(np.partition(dists, k_c - 1)[:k_c]))
                b_ratios[bname] = float(d_c / max(float(st["threshold"]), 1e-12))
            r_c = max(b_ratios.values())
            per_cluster_ratio[cname] = r_c
            per_cluster_blocks[cname] = b_ratios
            if r_c < best_r:
                best_r = r_c
                best_c = cname
        assert_c = best_c if best_c is not None else clusters[0]
        dom_block = max(per_cluster_blocks[assert_c].items(), key=lambda kv: kv[1])[0]
        return {
            "atlas_ood_ratio": float(best_r),
            "is_ood_atlas": bool(best_r > 1.0),
            "closest_cluster": assert_c,
            "dominant_block": dom_block,
            "block_ratios": per_cluster_blocks[assert_c],
            "per_cluster_ood_ratio": per_cluster_ratio,
            "per_cluster_block_ratios": per_cluster_blocks,
        }


# ---------------------------------------------------------------------------
# Section Runners
# ---------------------------------------------------------------------------


def _run_r1_lowo_axis1(
    *,
    cfg: TwoAxisOODConfig,
    atlas_graphs: Sequence[GhostGraph],
    atlas_labels: Sequence[str],
    holdout_graphs: Sequence[GhostGraph],
    holdout_labels: Sequence[str],
) -> dict[str, Any]:
    """Run R-1 LOWO (k=2) evaluating both held-out Atlas (6/world = 18 total) and held-out HO (2/world = 6 total)."""
    per_world: dict[str, Any] = {}
    total_ood_atlas_18 = 0
    total_ood_ho_6 = 0
    total_known_ok_12 = 0
    min_auroc_atlas18 = 1.0
    min_auroc_ho6 = 1.0

    for held_out in R1_WORLDS:
        sub_atlas = [g for g, lbl in zip(atlas_graphs, atlas_labels) if lbl != held_out]
        sub_labels = [lbl for lbl in atlas_labels if lbl != held_out]
        unk_atlas = [g for g, lbl in zip(atlas_graphs, atlas_labels) if lbl == held_out]
        known_ho = [g for g, lbl in zip(holdout_graphs, holdout_labels) if lbl != held_out]
        unk_ho = [g for g, lbl in zip(holdout_graphs, holdout_labels) if lbl == held_out]

        det = TwoAxisOODDetector(cfg).fit(sub_atlas, cluster_labels=sub_labels)
        known_res = det.score_axis1_batch(known_ho)
        unk_atlas_res = det.score_axis1_batch(unk_atlas)
        unk_ho_res = det.score_axis1_batch(unk_ho)

        auroc_atlas18 = TwoAxisOODDetector.compute_auroc(
            [r.atlas_ood_ratio for r in unk_atlas_res],
            [r.atlas_ood_ratio for r in known_res],
        )
        auroc_ho6 = TwoAxisOODDetector.compute_auroc(
            [r.atlas_ood_ratio for r in unk_ho_res],
            [r.atlas_ood_ratio for r in known_res],
        )
        n_known_ok = sum(1 for r in known_res if not r.is_ood_atlas)
        n_unk_atlas_ood = sum(1 for r in unk_atlas_res if r.is_ood_atlas)
        n_unk_ho_ood = sum(1 for r in unk_ho_res if r.is_ood_atlas)

        total_known_ok_12 += n_known_ok
        total_ood_atlas_18 += n_unk_atlas_ood
        total_ood_ho_6 += n_unk_ho_ood
        min_auroc_atlas18 = min(min_auroc_atlas18, auroc_atlas18)
        min_auroc_ho6 = min(min_auroc_ho6, auroc_ho6)

        per_world[held_out] = {
            "held_out_world": held_out,
            "auroc_heldout_atlas6_vs_known4": float(auroc_atlas18),
            "auroc_heldout_ho2_vs_known4": float(auroc_ho6),
            "known_ho_in_atlas": int(n_known_ok),
            "known_ho_total": int(len(known_res)),
            "heldout_atlas_ood_count": int(n_unk_atlas_ood),
            "heldout_atlas_total": int(len(unk_atlas_res)),
            "heldout_ho_ood_count": int(n_unk_ho_ood),
            "heldout_ho_total": int(len(unk_ho_res)),
            "heldout_atlas_ratios": [float(r.atlas_ood_ratio) for r in unk_atlas_res],
            "heldout_ho_ratios": [float(r.atlas_ood_ratio) for r in unk_ho_res],
            "known_ho_ratios": [float(r.atlas_ood_ratio) for r in known_res],
        }

    return {
        "min_auroc_heldout_atlas18": float(min_auroc_atlas18),
        "min_auroc_heldout_ho6": float(min_auroc_ho6),
        "total_heldout_atlas_ood_of_18": int(total_ood_atlas_18),
        "total_heldout_ho_ood_of_6": int(total_ood_ho_6),
        "total_known_ho_ok_of_12": int(total_known_ok_12),
        "per_world": per_world,
    }


def _check_ast_invariants() -> dict[str, Any]:
    path = _REPO_ROOT / "src" / "ghost" / "genesis" / "ood_detector.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))

    forbidden_prefixes = ("ghost.worlds", "scipy", "torch", "pickle")
    forbidden_imports: list[str] = []
    for node in ast.walk(tree):
        mods: list[str] = []
        if isinstance(node, ast.Import):
            mods = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            mods = [node.module]
        for m in mods:
            for pref in forbidden_prefixes:
                if m == pref or m.startswith(pref + "."):
                    forbidden_imports.append(m)

    bare_asserts = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))

    forbidden_domains = ("pendulum", "lorenz", "modular", "maze")
    domain_hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val_low = node.value.lower()
            for d in forbidden_domains:
                if d in val_low:
                    domain_hits.append(f"str:{d}")
        elif isinstance(node, ast.Name):
            name_low = node.id.lower()
            for d in forbidden_domains:
                if d in name_low:
                    domain_hits.append(f"id:{d}")

    return {
        "forbidden_imports": sorted(set(forbidden_imports)),
        "bare_assert_count": int(bare_asserts),
        "hardcoded_domain_hits": sorted(set(domain_hits)),
        "pass": bool(len(forbidden_imports) == 0 and bare_asserts == 0 and len(domain_hits) == 0),
    }


def run_audit(*, quick: bool, output_dir: Path) -> dict[str, Any]:
    t_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    exp10 = _load_exp10_module()
    exp10_hashes_before = _snapshot_exp10_hashes()
    ast_check = _check_ast_invariants()

    print(
        f"=== exp10b_u25_ood_audit ({'quick' if quick else 'full'}) | output={output_dir} ===",
        flush=True,
    )

    # ------------------------------------------------------------------
    # [0/4] Load 3W Atlas (18) + 3W Known Holdout (6) + GT Maze (6) + Re-extract Maze Ghosts
    # ------------------------------------------------------------------
    print("[0/4] Building 3W Atlas/Holdout, GT Maze 6 regimes, and Maze 3-body Consensus Ghosts...", flush=True)
    # Binary topology is invariant to n_perm (calibration only); quick=False in full mode matches exp10 exactly.
    atlas_3w_graphs, atlas_3w_labels, holdout_3w_graphs, holdout_3w_labels = (
        exp10._build_3world_atlas_and_holdout_ghosts(quick=quick)
    )

    # Build GT Maze 6 regimes (braid=0.00..0.80, seed=42, N=160, k=10) matching exp10 exactly.
    gt_maze_6: dict[float, GhostGraph] = {}
    for r_idx, braid in enumerate(exp10.MAZE_BRAID_RATIOS_FULL):
        params = MazeParams(
            grid_size=exp10.MAZE_GRID_SIZE,
            braid_ratio=float(braid),
            maze_seed=int(exp10.MAZE_SEEDS[0]),
            n_landmarks=exp10.MAZE_N_LANDMARKS,
            walk_length=exp10.MAZE_WALK_LENGTH,
            n_fourier_freqs=exp10.MAZE_N_FOURIER,
        )
        world = MazeWorld(params)
        splits = world.sample_disjoint_splits(exp10.MAZE_SPLIT_SIZES, seed=100 + r_idx * 10)
        gt_chart = world.ground_truth_chart(splits["ghost"], k=exp10.MAZE_K)
        gt_maze_6[float(braid)] = exp10._chart_to_ghost_graph(gt_chart, world.world_id)

    # Re-extract Maze 3-body Consensus Ghosts with exact exp10 procedure.
    braid_ratios = exp10.MAZE_BRAID_RATIOS_QUICK if quick else exp10.MAZE_BRAID_RATIOS_FULL
    ep_canonical = 25 if quick else 180
    ep_vision = 12 if quick else 80
    ep_seq = 20 if quick else 140
    n_perm_sel = 10 if quick else 50
    n_perm_cal = 20 if quick else 80
    n_null_rewires = 6 if quick else 30

    max_workers = min(4, max(1, (os.cpu_count() or 2) // 2))
    n_threads_worker = max(1, min(2, (os.cpu_count() or 2) // max(max_workers, 1)))

    maze_jobs: list[dict[str, Any]] = []
    for r_idx, braid in enumerate(braid_ratios):
        for s_idx, m_seed in enumerate(exp10.MAZE_SEEDS):
            if quick and s_idx > 0:
                continue
            key = f"maze_b{braid:.2f}_s{m_seed}".replace(".", "p")
            # Match exp10's exact split_seed & body_seed_base indexing against full braid list.
            full_r_idx = list(exp10.MAZE_BRAID_RATIOS_FULL).index(float(braid))
            maze_jobs.append(
                {
                    "role": "corpus",
                    "key": key,
                    "braid_ratio": float(braid),
                    "maze_seed": int(m_seed),
                    "split_seed": 100 + full_r_idx * 10 + s_idx,
                    "body_seed_base": 10000 + full_r_idx * 1000 + s_idx * 300,
                    "ep_canonical": ep_canonical,
                    "ep_vision": ep_vision,
                    "ep_seq": ep_seq,
                    "n_perm_sel": n_perm_sel,
                    "n_perm_cal": n_perm_cal,
                    "extract_eval_ref_ghost": False,
                    "num_threads": n_threads_worker,
                }
            )
    for h_idx, hspec in enumerate(exp10.MAZE_HOLDOUT_SPECS):
        maze_jobs.append(
            {
                "role": "holdout",
                "key": str(hspec["key"]),
                "braid_ratio": float(hspec["braid_ratio"]),
                "maze_seed": int(hspec["maze_seed"]),
                "split_seed": 900 + h_idx,
                "body_seed_base": 90000 + h_idx * 1000,
                "ep_canonical": ep_canonical,
                "ep_vision": ep_vision,
                "ep_seq": ep_seq,
                "n_perm_sel": n_perm_sel,
                "n_perm_cal": n_perm_cal,
                "extract_eval_ref_ghost": False,
                "num_threads": n_threads_worker,
            }
        )

    maze_corpus_items: list[dict[str, Any]] = []
    maze_holdout_items: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_exp10_maze_worker_proxy, maze_jobs))
    for job, res in zip(maze_jobs, results):
        tel = res["telemetry"]
        print(
            f"  [{job['role']:7s}] {res['key']:20s}: braid={res['braid_ratio']:.2f}, "
            f"seed={res['maze_seed']}, gt_cal={tel['consensus_ghost']['gt_maze_cal']:.3f}, "
            f"n_cc={tel['consensus_ghost']['n_cc']}, t={tel['elapsed_sec']:.1f}s",
            flush=True,
        )
        if job["role"] == "corpus":
            maze_corpus_items.append(res)
        else:
            maze_holdout_items.append(res)

    maze_corpus_graphs = [it["consensus_ghost"] for it in maze_corpus_items]
    maze_holdout_graphs = [it["consensus_ghost"] for it in maze_holdout_items]

    # Build Broken Noise 18 (3W) and 22 (4W) identically to exp10.
    rep_braids_for_null = (0.00, 0.15, 0.80) if quick else (0.00, 0.15, 0.50)
    rep_maze_items = [
        next(
            it
            for it in maze_corpus_items
            if abs(float(it["braid_ratio"]) - b) < 1e-9 and int(it["maze_seed"]) == exp10.MAZE_SEEDS[0]
        )
        for b in rep_braids_for_null
    ]
    noise_18_graphs: list[GhostGraph] = []
    noise_18_tags: list[str] = []
    for idx, it in enumerate(rep_maze_items):
        noise_18_graphs.append(
            make_rewired_null_ghost(it["consensus_ghost"], seed=8000 + idx, mode="degree_preserving")
        )
        noise_18_tags.append(f"{it['key']}_rewired_deg")
        noise_18_graphs.append(
            make_rewired_null_ghost(it["consensus_ghost"], seed=8100 + idx, mode="erdos_renyi")
        )
        noise_18_tags.append(f"{it['key']}_rewired_er")
    for idx, (g, lbl) in enumerate(zip(holdout_3w_graphs, holdout_3w_labels)):
        noise_18_graphs.append(
            make_rewired_null_ghost(g, seed=8200 + idx, mode="degree_preserving")
        )
        noise_18_tags.append(f"{lbl}_ho{idx}_rewired_deg")
        noise_18_graphs.append(
            make_rewired_null_ghost(g, seed=8300 + idx, mode="erdos_renyi")
        )
        noise_18_tags.append(f"{lbl}_ho{idx}_rewired_er")

    noise_22_graphs = list(noise_18_graphs)
    noise_22_tags = list(noise_18_tags)
    for h_idx, it in enumerate(maze_holdout_items):
        noise_22_graphs.append(
            make_rewired_null_ghost(it["consensus_ghost"], seed=8400 + h_idx, mode="degree_preserving")
        )
        noise_22_tags.append(f"{it['key']}_rewired_deg")
        noise_22_graphs.append(
            make_rewired_null_ghost(it["consensus_ghost"], seed=8500 + h_idx, mode="erdos_renyi")
        )
        noise_22_tags.append(f"{it['key']}_rewired_er")

    # ------------------------------------------------------------------
    # [1/4] Section 1: Axis 1 / Axis 2 Separation & Latency Benchmark (U25A-G1)
    # ------------------------------------------------------------------
    print("[1/4] Section 1: Benchmarking Axis 1 vs Axis 2 separation & latency (N=160, B=25)...", flush=True)
    bench_cfg = TwoAxisOODConfig(
        k_neighbors=2,
        n_null_rewires=25,
        threshold_mode="cluster_robust",
        scaling_mode="cluster_independent",
        cluster_scale_rel_floor=0.15,
        cluster_scale_abs_floor=0.05,
        include_edge_weights=False,
        include_geodesic_block=True,
        block_aggregation="max_block",
        seed=42,
    )
    det_bench = TwoAxisOODDetector(bench_cfg).fit(atlas_3w_graphs, cluster_labels=atlas_3w_labels)
    unfitted_bench = TwoAxisOODDetector(bench_cfg)

    n160_probes = [
        ("pendulum_ho0_n160", holdout_3w_graphs[0]),
        ("lorenz_ho0_n160", holdout_3w_graphs[2]),
        ("maze_holdout_tree_n160", maze_holdout_graphs[0]),
    ]
    # Warm up once before timing.
    _ = det_bench.score_axis1(n160_probes[0][1])

    bench_items: list[dict[str, Any]] = []
    max_split_diff_all = 0.0
    max_unfitted_a2_diff = 0.0
    determinism_ok = True
    timing_fields_ok = True

    for idx, (tag, g) in enumerate(n160_probes):
        s_val = 4200 + idx * 31
        a1 = det_bench.score_axis1(g)
        a2 = det_bench.score_axis2(g, seed=s_val)
        a2_unf = unfitted_bench.score_axis2(g, seed=s_val)
        full = det_bench.score(g, seed=s_val)
        full_rep = det_bench.score(g, seed=s_val)

        if full.to_dict() != full_rep.to_dict():
            determinism_ok = False
        if "axis1_latency_ms" in full.to_dict() or "axis2_latency_ms" in full.to_dict():
            determinism_ok = False
        ft = full.to_dict(include_timing=True)
        for tk in ("axis1_latency_ms", "axis2_latency_ms", "total_latency_ms"):
            if tk not in ft or not math.isfinite(float(ft[tk])) or float(ft[tk]) < 0.0:
                timing_fields_ok = False

        split_diff = _max_full_vs_split_diff(full.to_dict(), a1.to_dict(), a2.to_dict())
        max_split_diff_all = max(max_split_diff_all, split_diff)

        # Compare unfitted vs fitted Axis 2 across all fields.
        unf_d, fit_d = a2_unf.to_dict(), a2.to_dict()
        if unf_d != fit_d:
            max_unfitted_a2_diff = float("inf")

        speedup = float(full.total_latency_ms / max(a1.axis1_latency_ms, 1e-9))
        bench_items.append(
            {
                "tag": tag,
                "n_anchors": int(g.n_anchors),
                "n_edges": int(g.n_edges),
                "axis1_latency_ms": float(a1.axis1_latency_ms),
                "axis2_latency_ms": float(a2.axis2_latency_ms),
                "full_score_total_latency_ms": float(full.total_latency_ms),
                "speedup_ratio": speedup,
                "split_vs_full_max_abs_diff": float(split_diff),
                "unfitted_vs_fitted_axis2_exact_match": bool(unf_d == fit_d),
            }
        )

    mean_a1_ms = float(np.mean([it["axis1_latency_ms"] for it in bench_items]))
    mean_a2_ms = float(np.mean([it["axis2_latency_ms"] for it in bench_items]))
    mean_total_ms = float(np.mean([it["full_score_total_latency_ms"] for it in bench_items]))
    mean_speedup = float(mean_total_ms / max(mean_a1_ms, 1e-9))
    min_speedup = float(min(it["speedup_ratio"] for it in bench_items))

    section1_latency = {
        "n_null_rewires": 25,
        "items": bench_items,
        "mean_axis1_latency_ms": mean_a1_ms,
        "mean_axis2_latency_ms": mean_a2_ms,
        "mean_total_latency_ms": mean_total_ms,
        "mean_speedup_ratio": mean_speedup,
        "min_speedup_ratio": min_speedup,
        "max_split_vs_full_abs_diff": float(max_split_diff_all),
        "max_unfitted_vs_fitted_axis2_diff": float(max_unfitted_a2_diff),
        "default_to_dict_deterministic": bool(determinism_ok),
        "include_timing_valid": bool(timing_fields_ok),
    }
    print(
        f"  Axis 1 mean={mean_a1_ms:.2f}ms vs full mean={mean_total_ms:.2f}ms "
        f"(speedup={mean_speedup:.1f}x, min={min_speedup:.1f}x, max_diff={max_split_diff_all:.1e})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # [2/4] Section 2: exp10 3W->4W Re-Verification (cluster_independent, 0.15, 0.05) (U25A-G2)
    # ------------------------------------------------------------------
    print("[2/4] Section 2: Re-verifying exp10 3W->4W absorption, zero drift, and legacy JSON compat...", flush=True)
    # 2a. Legacy JSON compatibility check against saved artifacts/exp10_maze_ood/ood_detector_{3,4}world.json
    legacy_3w_path = EXP10_ARTIFACT_DIR / "ood_detector_3world.json"
    legacy_4w_path = EXP10_ARTIFACT_DIR / "ood_detector_4world.json"
    exp10_summary = json.loads((EXP10_ARTIFACT_DIR / "summary.json").read_text(encoding="utf-8"))

    legacy_det_3w = TwoAxisOODDetector.from_json(legacy_3w_path.read_text(encoding="utf-8"))
    legacy_det_4w = TwoAxisOODDetector.from_json(legacy_4w_path.read_text(encoding="utf-8"))
    legacy_3w_ho_res = legacy_det_3w.score_axis1_batch(holdout_3w_graphs)
    legacy_4w_ho_res = legacy_det_4w.score_axis1_batch(holdout_3w_graphs)

    exp10_3w_ho_saved = exp10_summary["three_world_ood"]["known_holdout_summary"]
    exp10_4w_ho_saved = exp10_summary["four_world_fault_closure"]["known_3world_holdout_after"]["items"]

    legacy_3w_max_diff = 0.0
    for r, saved in zip(legacy_3w_ho_res, exp10_3w_ho_saved):
        legacy_3w_max_diff = max(
            legacy_3w_max_diff,
            abs(float(r.atlas_ood_ratio) - float(saved["atlas_ood_ratio"])),
            abs(float(r.local_block_ood_ratio) - float(saved["local_block_ood_ratio"])),
            abs(float(r.geodesic_block_ood_ratio or 0.0) - float(saved["geodesic_block_ood_ratio"])),
        )
    legacy_4w_max_diff = 0.0
    for r, saved in zip(legacy_4w_ho_res, exp10_4w_ho_saved):
        legacy_4w_max_diff = max(
            legacy_4w_max_diff,
            abs(float(r.atlas_ood_ratio) - float(saved["atlas_ood_ratio"])),
            abs(float(r.local_block_ood_ratio) - float(saved["local_block_ood_ratio"])),
            abs(float(r.geodesic_block_ood_ratio or 0.0) - float(saved["geodesic_block_ood_ratio"])),
        )

    legacy_compat = {
        "legacy_3w_scaling_mode": legacy_det_3w.config.scaling_mode,
        "legacy_4w_scaling_mode": legacy_det_4w.config.scaling_mode,
        "legacy_3w_known_ho_max_abs_diff_vs_exp10_summary": float(legacy_3w_max_diff),
        "legacy_4w_known_ho_max_abs_diff_vs_exp10_summary": float(legacy_4w_max_diff),
        "legacy_4w_pendulum_ho1_drifted_ratio": float(legacy_4w_ho_res[1].atlas_ood_ratio),
        "exact_match": bool(
            legacy_det_3w.config.scaling_mode == "global"
            and legacy_det_4w.config.scaling_mode == "global"
            and legacy_3w_max_diff <= 1e-12
            and legacy_4w_max_diff <= 1e-12
        ),
    }

    # 2b. Primary U2.5-A cluster_independent (0.15, 0.05) 3W -> 4W absorption audit
    ci_cfg = TwoAxisOODConfig(
        k_neighbors=2,
        n_null_rewires=n_null_rewires,
        threshold_mode="cluster_robust",
        scaling_mode="cluster_independent",
        cluster_scale_rel_floor=0.15,
        cluster_scale_abs_floor=0.05,
        include_edge_weights=False,
        include_geodesic_block=True,
        block_aggregation="max_block",
        seed=42,
    )
    det_3w_ci = TwoAxisOODDetector(ci_cfg).fit(atlas_3w_graphs, cluster_labels=atlas_3w_labels)

    # Score 3W before absorption (use Axis 1 / Axis 2 split to avoid recomputing Axis 2 twice on identical graphs)
    def _combine_a1_a2(a1_list: Sequence[Axis1OODResult], a2_list: Sequence[Axis2StructResult]) -> list[dict[str, Any]]:
        out_list: list[dict[str, Any]] = []
        for a1, a2 in zip(a1_list, a2_list):
            if not a1.is_ood_atlas and a2.is_structured:
                q = "known_in_atlas"
            elif a1.is_ood_atlas and a2.is_structured:
                q = "unknown_frontier"
            elif a1.is_ood_atlas and not a2.is_structured:
                q = "broken_noise"
            else:
                q = "degenerate_in_range"
            out_list.append(
                {
                    **a1.to_dict(),
                    **a2.to_dict(),
                    "quadrant": q,
                }
            )
        return out_list

    stride = ci_cfg.n_null_rewires + 1
    known_a2 = [
        det_3w_ci.score_axis2(g, seed=ci_cfg.seed + 100 + i * stride)
        for i, g in enumerate(holdout_3w_graphs)
    ]
    maze_ho_a2 = [
        det_3w_ci.score_axis2(g, seed=ci_cfg.seed + 4200 + i * stride)
        for i, g in enumerate(maze_holdout_graphs)
    ]
    noise_22_a2 = [
        det_3w_ci.score_axis2(g, seed=ci_cfg.seed + 5000 + i * stride)
        for i, g in enumerate(noise_22_graphs)
    ]
    noise_18_a2 = noise_22_a2[: len(noise_18_graphs)]

    known_3w_a1 = det_3w_ci.score_axis1_batch(holdout_3w_graphs)
    maze_corpus_3w_a1 = det_3w_ci.score_axis1_batch(maze_corpus_graphs)
    maze_ho_3w_a1 = det_3w_ci.score_axis1_batch(maze_holdout_graphs)
    noise_18_3w_a1 = det_3w_ci.score_axis1_batch(noise_18_graphs)

    known_3w_before = _combine_a1_a2(known_3w_a1, known_a2)
    maze_ho_3w = _combine_a1_a2(maze_ho_3w_a1, maze_ho_a2)
    noise_18_3w = _combine_a1_a2(noise_18_3w_a1, noise_18_a2)

    thresh_local_before = dict(det_3w_ci.per_cluster_thresholds)
    thresh_geo_before = dict(det_3w_ci.geo_per_cluster_thresholds or {})

    # Incremental add_cluster("maze", ...) vs fresh fit(4W)
    det_4w_added = TwoAxisOODDetector.from_json(det_3w_ci.to_json()).add_cluster(
        "maze", maze_corpus_graphs
    )
    det_4w_fit = TwoAxisOODDetector(ci_cfg).fit(
        [*atlas_3w_graphs, *maze_corpus_graphs],
        cluster_labels=[*atlas_3w_labels, *(["maze"] * len(maze_corpus_graphs))],
    )
    det_4w_rt = TwoAxisOODDetector.from_json(det_4w_added.to_json())

    # Score 4W after absorption (reusing Atlas-independent Axis 2 results)
    known_4w_a1 = det_4w_added.score_axis1_batch(holdout_3w_graphs)
    maze_ho_4w_a1 = det_4w_added.score_axis1_batch(maze_holdout_graphs)
    noise_22_4w_a1 = det_4w_added.score_axis1_batch(noise_22_graphs)

    known_4w_after = _combine_a1_a2(known_4w_a1, known_a2)
    maze_ho_4w = _combine_a1_a2(maze_ho_4w_a1, maze_ho_a2)
    noise_22_4w = _combine_a1_a2(noise_22_4w_a1, noise_22_a2)

    # Check fit(4W) vs fit(3W).add_cluster("maze") max_abs_diff across ALL probes
    all_check_graphs = [*holdout_3w_graphs, *maze_holdout_graphs, *maze_corpus_graphs[:3]]
    fit_vs_add_max_diff = 0.0
    json_rt_max_diff = 0.0
    for g in all_check_graphs:
        r_fit = det_4w_fit.score_axis1(g).to_dict()
        r_add = det_4w_added.score_axis1(g).to_dict()
        r_rt = det_4w_rt.score_axis1(g).to_dict()
        fit_vs_add_max_diff = max(fit_vs_add_max_diff, _max_axis1_dict_diff(r_fit, r_add))
        json_rt_max_diff = max(json_rt_max_diff, _max_axis1_dict_diff(r_add, r_rt))

    # Check 3W -> 4W drift on ALL existing 3W Known HO & existing cluster thresholds
    max_existing_ho_drift = 0.0
    for r_before, r_after in zip(known_3w_before, known_4w_after):
        drift = _max_axis1_dict_diff(r_before, r_after, shared_clusters=R1_WORLDS)
        max_existing_ho_drift = max(max_existing_ho_drift, drift)

    max_existing_thresh_drift = 0.0
    for cname in R1_WORLDS:
        max_existing_thresh_drift = max(
            max_existing_thresh_drift,
            abs(det_4w_added.per_cluster_thresholds[cname] - thresh_local_before[cname]),
            abs(
                (det_4w_added.geo_per_cluster_thresholds or {})[cname]
                - thresh_geo_before[cname]
            ),
        )

    # R-1 LOWO (k=2) under cluster_independent (0.15, 0.05)
    r1_lowo_ci = _run_r1_lowo_axis1(
        cfg=ci_cfg,
        atlas_graphs=atlas_3w_graphs,
        atlas_labels=atlas_3w_labels,
        holdout_graphs=holdout_3w_graphs,
        holdout_labels=holdout_3w_labels,
    )

    n_known_3w_ok = sum(1 for r in known_3w_before if r["quadrant"] == "known_in_atlas")
    n_known_4w_ok = sum(1 for r in known_4w_after if r["quadrant"] == "known_in_atlas")
    n_bn_18_ok = sum(1 for r in noise_18_3w if r["quadrant"] == "broken_noise")
    n_bn_22_ok = sum(1 for r in noise_22_4w if r["quadrant"] == "broken_noise")

    def _compact_combined(d: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "atlas_ood_ratio": float(d["atlas_ood_ratio"]),
            "local_block_ood_ratio": float(d["local_block_ood_ratio"]),
            "geodesic_block_ood_ratio": None
            if d["geodesic_block_ood_ratio"] is None
            else float(d["geodesic_block_ood_ratio"]),
            "dominant_atlas_block": str(d["dominant_atlas_block"]),
            "closest_cluster": d["closest_cluster"],
            "is_ood_atlas": bool(d["is_ood_atlas"]),
            "per_cluster_ood_ratio": {k: float(v) for k, v in d["per_cluster_ood_ratio"].items()},
            "struct_z_score": float(d["struct_z_score"]),
            "is_structured": bool(d["is_structured"]),
            "quadrant": str(d["quadrant"]),
            "top_atlas_drivers": [[n, float(v)] for n, v in d["top_atlas_drivers"]],
        }

    unseen_maze_transitions: dict[str, Any] = {}
    for it, r_b, r_a in zip(maze_holdout_items, maze_ho_3w, maze_ho_4w):
        unseen_maze_transitions[str(it["key"])] = {
            "braid_ratio": float(it["braid_ratio"]),
            "maze_seed": int(it["maze_seed"]),
            "before_3w": _compact_combined(r_b),
            "after_4w": _compact_combined(r_a),
        }

    section2_reverify = {
        "config": ci_cfg.to_dict(),
        "legacy_json_compat": legacy_compat,
        "n_maze_corpus_absorbed": len(maze_corpus_graphs),
        "fit_4w_vs_add_cluster_max_abs_diff": float(fit_vs_add_max_diff),
        "json_roundtrip_4w_max_abs_diff": float(json_rt_max_diff),
        "existing_3w_known_ho_max_drift": float(max_existing_ho_drift),
        "existing_3w_cluster_threshold_max_drift": float(max_existing_thresh_drift),
        "thresholds_3w_local": thresh_local_before,
        "thresholds_3w_geo": thresh_geo_before,
        "thresholds_4w_local": {k: float(v) for k, v in det_4w_added.per_cluster_thresholds.items()},
        "thresholds_4w_geo": {
            k: float(v) for k, v in (det_4w_added.geo_per_cluster_thresholds or {}).items()
        },
        "known_holdout_3w": {
            "n_known_in_atlas": int(n_known_3w_ok),
            "n_total": len(known_3w_before),
            "items": [
                {"label": lbl, **_compact_combined(r)}
                for lbl, r in zip(holdout_3w_labels, known_3w_before)
            ],
        },
        "known_holdout_4w": {
            "n_known_in_atlas": int(n_known_4w_ok),
            "n_total": len(known_4w_after),
            "items": [
                {"label": lbl, **_compact_combined(r)}
                for lbl, r in zip(holdout_3w_labels, known_4w_after)
            ],
        },
        "r1_lowo_k2": r1_lowo_ci,
        "broken_noise_3w_18": {
            "n_broken_noise": int(n_bn_18_ok),
            "n_total": len(noise_18_3w),
            "rejection_rate": float(n_bn_18_ok / max(len(noise_18_3w), 1)),
            "max_struct_z": float(max(r["struct_z_score"] for r in noise_18_3w)),
        },
        "broken_noise_4w_22": {
            "n_broken_noise": int(n_bn_22_ok),
            "n_total": len(noise_22_4w),
            "rejection_rate": float(n_bn_22_ok / max(len(noise_22_4w), 1)),
            "max_struct_z": float(max(r["struct_z_score"] for r in noise_22_4w)),
        },
        "maze_corpus_3w_ood_count": int(sum(1 for r in maze_corpus_3w_a1 if r.is_ood_atlas)),
        "maze_corpus_3w_total": len(maze_corpus_3w_a1),
        "unseen_maze_transitions": unseen_maze_transitions,
    }
    print(
        f"  3W->4W CI(0.15,0.05): drift_HO={max_existing_ho_drift:.1e}, "
        f"fit_vs_add={fit_vs_add_max_diff:.1e}, KnownHO={n_known_3w_ok}/6->{n_known_4w_ok}/6, "
        f"LOWO_min_AUROC={r1_lowo_ci['min_auroc_heldout_atlas18']:.3f} "
        f"({r1_lowo_ci['total_heldout_atlas_ood_of_18']}/18), "
        f"BN={n_bn_18_ok}/18 & {n_bn_22_ok}/22",
        flush=True,
    )

    # ------------------------------------------------------------------
    # [3/4] Section 3: (alpha, beta) 5-Setting Sensitivity Table
    # ------------------------------------------------------------------
    print("[3/4] Section 3: Running 5-setting (alpha, beta) sensitivity table...", flush=True)
    gt_braids_sorted = sorted(gt_maze_6.keys())
    gt_graphs_sorted = [gt_maze_6[b] for b in gt_braids_sorted]
    sensitivity_rows: list[dict[str, Any]] = []

    for spec in SENSITIVITY_SPECS:
        scfg = TwoAxisOODConfig(
            k_neighbors=2,
            n_null_rewires=n_null_rewires,
            threshold_mode="cluster_robust",
            scaling_mode=str(spec["scaling_mode"]),
            cluster_scale_rel_floor=float(spec["alpha"]),
            cluster_scale_abs_floor=float(spec["beta"]),
            include_edge_weights=False,
            include_geodesic_block=True,
            block_aggregation="max_block",
            seed=42,
        )
        d3 = TwoAxisOODDetector(scfg).fit(atlas_3w_graphs, cluster_labels=atlas_3w_labels)
        d4 = TwoAxisOODDetector(scfg).fit(
            [*atlas_3w_graphs, *maze_corpus_graphs],
            cluster_labels=[*atlas_3w_labels, *(["maze"] * len(maze_corpus_graphs))],
        )
        k3 = d3.score_axis1_batch(holdout_3w_graphs)
        k4 = d4.score_axis1_batch(holdout_3w_graphs)
        mc3 = d3.score_axis1_batch(maze_corpus_graphs)
        mh3 = d3.score_axis1_batch(maze_holdout_graphs)
        mh4 = d4.score_axis1_batch(maze_holdout_graphs)
        gt3 = d3.score_axis1_batch(gt_graphs_sorted)
        lowo_s = _run_r1_lowo_axis1(
            cfg=scfg,
            atlas_graphs=atlas_3w_graphs,
            atlas_labels=atlas_3w_labels,
            holdout_graphs=holdout_3w_graphs,
            holdout_labels=holdout_3w_labels,
        )
        gt_spearman = exp10.compute_spearman_rho(
            gt_braids_sorted, [r.atlas_ood_ratio for r in gt3]
        )
        ho_ratio_drift_s = float(
            max(abs(float(r3.atlas_ood_ratio) - float(r4.atlas_ood_ratio)) for r3, r4 in zip(k3, k4))
        )
        ho_exact_zero_drift_s = bool(
            all(
                _max_axis1_dict_diff(r3.to_dict(), r4.to_dict(), shared_clusters=R1_WORLDS) <= 1e-12
                for r3, r4 in zip(k3, k4)
            )
        )
        sensitivity_rows.append(
            {
                "setting": str(spec["name"]),
                "scaling_mode": str(spec["scaling_mode"]),
                "alpha": float(spec["alpha"]),
                "beta": float(spec["beta"]),
                "known_ho_3w_ok": int(sum(1 for r in k3 if not r.is_ood_atlas)),
                "known_ho_4w_ok": int(sum(1 for r in k4 if not r.is_ood_atlas)),
                "known_ho_total": len(k3),
                "known_ho_3w_to_4w_max_ratio_drift": ho_ratio_drift_s,
                "known_ho_3w_to_4w_exact_zero_drift": ho_exact_zero_drift_s,
                "r1_lowo_min_auroc_atlas18": float(lowo_s["min_auroc_heldout_atlas18"]),
                "r1_lowo_ood_of_18": int(lowo_s["total_heldout_atlas_ood_of_18"]),
                "r1_lowo_min_auroc_ho6": float(lowo_s["min_auroc_heldout_ho6"]),
                "r1_lowo_ood_of_6": int(lowo_s["total_heldout_ho_ood_of_6"]),
                "maze_corpus_3w_ood_count": int(sum(1 for r in mc3 if r.is_ood_atlas)),
                "maze_corpus_total": len(mc3),
                "unseen_holdout_tree_3w_ratio": float(mh3[0].atlas_ood_ratio),
                "unseen_holdout_tree_4w_ratio": float(mh4[0].atlas_ood_ratio),
                "unseen_holdout_tree_4w_cluster": mh4[0].closest_cluster,
                "unseen_holdout_mid_loop_3w_ratio": float(mh3[1].atlas_ood_ratio),
                "unseen_holdout_mid_loop_4w_ratio": float(mh4[1].atlas_ood_ratio),
                "unseen_holdout_mid_loop_4w_cluster": mh4[1].closest_cluster,
                "gt_maze_6_spearman_rho": float(gt_spearman),
                "gt_maze_6_ratios": [float(r.atlas_ood_ratio) for r in gt3],
            }
        )
        print(
            f"  [{spec['name']:12s}] KnownHO={sensitivity_rows[-1]['known_ho_3w_ok']}/6->"
            f"{sensitivity_rows[-1]['known_ho_4w_ok']}/6, "
            f"LOWO={lowo_s['min_auroc_heldout_atlas18']:.3f} ({lowo_s['total_heldout_atlas_ood_of_18']}/18), "
            f"Maze3W_OOD={sensitivity_rows[-1]['maze_corpus_3w_ood_count']}/{len(mc3)}, "
            f"HT={mh3[0].atlas_ood_ratio:.3f}->{mh4[0].atlas_ood_ratio:.3f}, "
            f"GT_rho={gt_spearman:.3f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # [4/4] Section 4: Isolated Shortcut-Resistant Pilot (U25A-G3, non-blocking diagnostic)
    # ------------------------------------------------------------------
    print("[4/4] Section 4: Running isolated shortcut-resistant pilot (U25A-G3)...", flush=True)

    # Verify node-permutation invariance of the isolated candidate extractors.
    g_perm_test = gt_maze_6[0.00]
    rng_p = np.random.default_rng(777)
    perm_nodes = rng_p.permutation(g_perm_test.n_anchors)
    adj_orig = np.asarray(g_perm_test.adjacency_indices, dtype=np.int64)
    perm_adj = np.stack([perm_nodes[adj_orig[:, 0]], perm_nodes[adj_orig[:, 1]]], axis=1)
    g_permuted = GhostGraph(
        world_id=g_perm_test.world_id,
        anchor_ids=g_perm_test.anchor_ids,
        source_ids=g_perm_test.source_ids,
        adjacency_indices=perm_adj,
        edge_weights=g_perm_test.edge_weights,
        null_baseline_mean=g_perm_test.null_baseline_mean,
        null_baseline_std=g_perm_test.null_baseline_std,
        calibrated_alignment_score=g_perm_test.calibrated_alignment_score,
    )
    reff_perm_diff = float(
        np.max(
            np.abs(
                extract_effective_resistance_features(g_perm_test)
                - extract_effective_resistance_features(g_permuted)
            )
        )
    )
    jacc_perm_diff = float(
        np.max(
            np.abs(
                extract_edge_jaccard_support_features(g_perm_test)
                - extract_edge_jaccard_support_features(g_permuted)
            )
        )
    )

    # 4a. Controlled Causal Ablation: GT Maze 6 regimes + 0% / 1% / 2% / 3% random shortcuts
    def _local_ext(g: GhostGraph) -> np.ndarray:
        return extract_ghost_topology_vector(g, include_edge_weights=False).astype(np.float64)

    def _geo_ext(g: GhostGraph) -> np.ndarray:
        return extract_ghost_geodesic_vector(g).astype(np.float64)

    feat_cache: dict[tuple[str, int], tuple[GhostGraph, np.ndarray]] = {}
    block_scorers_single: dict[str, _IsolatedClusterBlockScorer] = {
        "bfs_geodesic": _IsolatedClusterBlockScorer({"geo": _geo_ext}, feature_cache=feat_cache).fit(
            atlas_3w_graphs, atlas_3w_labels
        ),
        "cand_reff": _IsolatedClusterBlockScorer(
            {"reff": extract_effective_resistance_features}, feature_cache=feat_cache
        ).fit(atlas_3w_graphs, atlas_3w_labels),
        "cand_edge_jacc": _IsolatedClusterBlockScorer(
            {"edge_jacc": extract_edge_jaccard_support_features}, feature_cache=feat_cache
        ).fit(atlas_3w_graphs, atlas_3w_labels),
        "cand_reff_plus_jacc": _IsolatedClusterBlockScorer(
            {"reff_jacc": extract_combined_shortcut_resistant_features}, feature_cache=feat_cache
        ).fit(atlas_3w_graphs, atlas_3w_labels),
    }

    n_inj_seeds = 2 if quick else 5
    shortcut_ablation: dict[str, Any] = {}
    for rate in SHORTCUT_RATES:
        rkey = f"shortcut_{int(round(rate * 100))}pct"
        seeds = (0,) if rate == 0.0 else tuple(range(n_inj_seeds))
        per_block_rhos: dict[str, list[float]] = {k: [] for k in block_scorers_single}
        per_block_b0_ratios: dict[str, list[float]] = {k: [] for k in block_scorers_single}
        per_block_b80_ratios: dict[str, list[float]] = {k: [] for k in block_scorers_single}

        for s_idx, s_val in enumerate(seeds):
            pert_graphs = [
                _inject_random_shortcuts(gt_maze_6[b], rate, seed=31000 + s_val * 100 + b_idx)
                for b_idx, b in enumerate(gt_braids_sorted)
            ]
            for bname, scorer in block_scorers_single.items():
                ratios = [scorer.score(pg, use_cache=False)["atlas_ood_ratio"] for pg in pert_graphs]
                rho = exp10.compute_spearman_rho(gt_braids_sorted, ratios)
                per_block_rhos[bname].append(float(rho))
                per_block_b0_ratios[bname].append(float(ratios[0]))
                per_block_b80_ratios[bname].append(float(ratios[-1]))

        shortcut_ablation[rkey] = {
            "shortcut_rate": float(rate),
            "n_seeds": len(seeds),
            "blocks": {
                bname: {
                    "spearman_rho_mean": float(np.mean(per_block_rhos[bname])),
                    "spearman_rho_std": float(np.std(per_block_rhos[bname], ddof=0)),
                    "braid_0p00_ratio_mean": float(np.mean(per_block_b0_ratios[bname])),
                    "braid_0p80_ratio_mean": float(np.mean(per_block_b80_ratios[bname])),
                }
                for bname in block_scorers_single
            },
        }

    # 4b. Minimal 3-Regime Real 3-Body Consensus Ghost Verification (braid=0.00, 0.15, 0.80, seed=42)
    target_3_braids = (0.00, 0.15, 0.80)
    real_3_maze_items = [
        next(
            it
            for it in maze_corpus_items
            if abs(float(it["braid_ratio"]) - b) < 1e-9 and int(it["maze_seed"]) == exp10.MAZE_SEEDS[0]
        )
        for b in target_3_braids
    ]

    variant_defs: dict[str, dict[str, Callable[[GhostGraph], np.ndarray]]] = {
        "baseline_local_geo": {"local": _local_ext, "geo": _geo_ext},
        "plus_reff": {
            "local": _local_ext,
            "geo": _geo_ext,
            "reff": extract_effective_resistance_features,
        },
        "plus_edge_jacc": {
            "local": _local_ext,
            "geo": _geo_ext,
            "edge_jacc": extract_edge_jaccard_support_features,
        },
        "plus_reff_and_jacc": {
            "local": _local_ext,
            "geo": _geo_ext,
            "reff": extract_effective_resistance_features,
            "edge_jacc": extract_edge_jaccard_support_features,
        },
    }

    consensus_3regime_eval: dict[str, Any] = {}
    for vname, extractors in variant_defs.items():
        scorer_3w = _IsolatedClusterBlockScorer(extractors, feature_cache=feat_cache).fit(
            atlas_3w_graphs, atlas_3w_labels
        )
        ho_res = [scorer_3w.score(g) for g in holdout_3w_graphs]
        known_ho_ok = int(sum(1 for r in ho_res if not r["is_ood_atlas"]))

        # R-1 LOWO (k=2) non-degradation check across 3 worlds (18 held-out Atlas graphs)
        lowo_min_auroc = 1.0
        lowo_ood_18 = 0
        for held_out in R1_WORLDS:
            sub_a = [g for g, lbl in zip(atlas_3w_graphs, atlas_3w_labels) if lbl != held_out]
            sub_l = [lbl for lbl in atlas_3w_labels if lbl != held_out]
            unk_a = [g for g, lbl in zip(atlas_3w_graphs, atlas_3w_labels) if lbl == held_out]
            k_ho = [g for g, lbl in zip(holdout_3w_graphs, holdout_3w_labels) if lbl != held_out]
            sc_sub = _IsolatedClusterBlockScorer(extractors, feature_cache=feat_cache).fit(sub_a, sub_l)
            u_r = [sc_sub.score(g) for g in unk_a]
            k_r = [sc_sub.score(g) for g in k_ho]
            au = TwoAxisOODDetector.compute_auroc(
                [r["atlas_ood_ratio"] for r in u_r],
                [r["atlas_ood_ratio"] for r in k_r],
            )
            lowo_min_auroc = min(lowo_min_auroc, au)
            lowo_ood_18 += sum(1 for r in u_r if r["is_ood_atlas"])

        per_maze: dict[str, Any] = {}
        for it in real_3_maze_items:
            sc = scorer_3w.score(it["consensus_ghost"])
            per_maze[str(it["key"])] = {
                "braid_ratio": float(it["braid_ratio"]),
                "atlas_ood_ratio": float(sc["atlas_ood_ratio"]),
                "lorenz_ood_ratio": float(sc["per_cluster_ood_ratio"]["lorenz"]),
                "closest_cluster": sc["closest_cluster"],
                "dominant_block": sc["dominant_block"],
                "is_ood_atlas": bool(sc["is_ood_atlas"]),
                "block_ratios": {k: float(v) for k, v in sc["block_ratios"].items()},
            }

        consensus_3regime_eval[vname] = {
            "known_ho_3w_ok": int(known_ho_ok),
            "known_ho_total": len(ho_res),
            "r1_lowo_min_auroc_atlas18": float(lowo_min_auroc),
            "r1_lowo_ood_of_18": int(lowo_ood_18),
            "n_maze_3regime_ood": int(sum(1 for d in per_maze.values() if d["is_ood_atlas"])),
            "per_maze_regime": per_maze,
        }

    section4_g3_pilot = {
        "isolated_in_exp10b_only": True,
        "permutation_invariance_max_abs_diff": {
            "effective_resistance_9d": reff_perm_diff,
            "edge_jaccard_support_8d": jacc_perm_diff,
        },
        "feature_names": {
            "effective_resistance": list(_REFF_FEATURE_NAMES),
            "edge_jaccard_support": list(_EDGE_JACC_FEATURE_NAMES),
        },
        "controlled_shortcut_ablation_gt_maze_6": shortcut_ablation,
        "real_3regime_consensus_ghost_eval": consensus_3regime_eval,
    }

    # ------------------------------------------------------------------
    # Gate Evaluation (Strictly Honest, Pre-Registered Thresholds)
    # ------------------------------------------------------------------
    exp10_hashes_after = _snapshot_exp10_hashes()
    protected_unchanged = bool(exp10_hashes_before == exp10_hashes_after)

    g1_pass = bool(
        max_split_diff_all == 0.0
        and max_unfitted_a2_diff == 0.0
        and mean_speedup >= 10.0
        and min_speedup >= 10.0
        and determinism_ok
        and timing_fields_ok
    )
    g2_pass = bool(
        fit_vs_add_max_diff <= 1e-12
        and json_rt_max_diff <= 1e-12
        and max_existing_ho_drift <= 1e-12
        and max_existing_thresh_drift <= 1e-12
        and n_known_3w_ok == 6
        and n_known_4w_ok == 6
        and r1_lowo_ci["min_auroc_heldout_atlas18"] == 1.0
        and r1_lowo_ci["total_heldout_atlas_ood_of_18"] == 18
        and n_bn_18_ok == 18
        and n_bn_22_ok == 22
        and legacy_compat["exact_match"]
        and len(sensitivity_rows) == 5
    )
    gates = {
        "U25A-G1": {
            "status": "PASS" if g1_pass else "FAIL",
            "max_split_vs_full_abs_diff": float(max_split_diff_all),
            "mean_speedup_ratio": float(mean_speedup),
            "min_speedup_ratio": float(min_speedup),
            "unfitted_axis2_exact_match": bool(max_unfitted_a2_diff == 0.0),
            "deterministic_default_to_dict": bool(determinism_ok),
        },
        "U25A-G2": {
            "status": "PASS" if g2_pass else "FAIL",
            "fit_vs_add_max_abs_diff": float(fit_vs_add_max_diff),
            "existing_3w_ho_max_drift": float(max_existing_ho_drift),
            "known_ho_3w": f"{n_known_3w_ok}/6",
            "known_ho_4w": f"{n_known_4w_ok}/6",
            "r1_lowo_min_auroc_atlas18": float(r1_lowo_ci["min_auroc_heldout_atlas18"]),
            "r1_lowo_ood_of_18": int(r1_lowo_ci["total_heldout_atlas_ood_of_18"]),
            "broken_noise_3w": f"{n_bn_18_ok}/18",
            "broken_noise_4w": f"{n_bn_22_ok}/22",
            "legacy_json_exact_match": bool(legacy_compat["exact_match"]),
        },
        "U25A-G3": {
            "status": "DIAGNOSTIC",
            "non_blocking": True,
            "gt_0pct_to_3pct_bfs_rho": [
                shortcut_ablation["shortcut_0pct"]["blocks"]["bfs_geodesic"]["spearman_rho_mean"],
                shortcut_ablation["shortcut_3pct"]["blocks"]["bfs_geodesic"]["spearman_rho_mean"],
            ],
            "gt_0pct_to_3pct_reff_rho": [
                shortcut_ablation["shortcut_0pct"]["blocks"]["cand_reff"]["spearman_rho_mean"],
                shortcut_ablation["shortcut_3pct"]["blocks"]["cand_reff"]["spearman_rho_mean"],
            ],
            "gt_0pct_to_3pct_jacc_rho": [
                shortcut_ablation["shortcut_0pct"]["blocks"]["cand_edge_jacc"]["spearman_rho_mean"],
                shortcut_ablation["shortcut_3pct"]["blocks"]["cand_edge_jacc"]["spearman_rho_mean"],
            ],
        },
        "U25A-G4": {
            "status": "PASS" if (ast_check["pass"] and protected_unchanged) else "FAIL",
            "ast_invariants_pass": bool(ast_check["pass"]),
            "exp10_protected_files_unchanged": bool(protected_unchanged),
        },
    }

    summary: dict[str, Any] = {
        "schema_version": "phase_u25_ood_audit_v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quick_mode": bool(quick),
        "total_elapsed_sec": float(time.perf_counter() - t_start),
        "gates": gates,
        "ast_invariants": ast_check,
        "section1_axis_split_and_latency": section1_latency,
        "section2_exp10_3w_to_4w_reverification": section2_reverify,
        "section3_alpha_beta_sensitivity_table": sensitivity_rows,
        "section4_g3_shortcut_resistant_pilot": section4_g3_pilot,
        "exp10_protected_hashes_verified_unchanged": bool(protected_unchanged),
    }

    out_path = output_dir / "summary.json"
    out_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"=== Saved {out_path} in {summary['total_elapsed_sec']:.1f}s | "
        f"G1={gates['U25A-G1']['status']} G2={gates['U25A-G2']['status']} "
        f"G3={gates['U25A-G3']['status']} G4={gates['U25A-G4']['status']} ===",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase U-2.5 Batch U2.5-A OOD Audit & Pilot.")
    parser.add_argument("--quick", action="store_true", help="Run lightweight smoke audit.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for summary.json (default: artifacts/phase_u25_ood_audit).",
    )
    args = parser.parse_args()
    run_audit(quick=bool(args.quick), output_dir=args.output_dir)


if __name__ == "__main__":
    main()
