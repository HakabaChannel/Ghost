"""Domain-agnostic observatory probes for Project Ghost (M4, R4-3).

This module MUST remain strictly domain-agnostic (no imports from ``ghost.worlds``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from ghost.core.consensus import ConsensusResult, extract_consensus_ghost
from ghost.core.knn import build_local_chart
from ghost.core.null_calibration import (
    CalibrationResult,
    LayerMaxCalibrationResult,
    calibrate_layer_matrix_max,
    calibrate_pair,
)
from ghost.core.types import EmbeddingBundle, GhostGraph, LocalChart, assert_anchor_alignment
from ghost.eval.metrics import (
    GhostFingerprint,
    compute_ghost_fingerprint,
    evaluate_chart_against_ground_truth,
    evaluate_ghost_against_ground_truth,
    linear_cka,
)


def _pair_key_str(pair: tuple[str, str]) -> str:
    return f"{pair[0]}__vs__{pair[1]}"


def _calibration_to_dict(calib: CalibrationResult) -> dict[str, Any]:
    return {
        "raw_score": calib.raw_score,
        "null_mean": calib.null_mean,
        "null_std": calib.null_std,
        "calibrated_score": calib.calibrated_score,
        "z_score": calib.z_score,
        "p_value": calib.p_value,
        "n_permutations": calib.n_permutations,
        "seed": calib.seed,
    }


@dataclass(frozen=True)
class AlignmentProbeReport:
    """Structured report from ``run_alignment_probe``."""

    world_id: str
    body_ids: tuple[str, ...]
    k: int
    metric: str
    min_agreement: float
    pairwise_linear_cka: Mapping[tuple[str, str], float]
    pairwise_calibrations: Mapping[tuple[str, str], CalibrationResult]
    mean_linear_cka: float
    mean_raw_alignment: float
    mean_calibrated_alignment: float
    body_gt_metrics: Mapping[str, Mapping[str, float]]
    ghost_gt_metrics: Mapping[str, float]
    consensus: ConsensusResult
    charts: Mapping[str, LocalChart]
    fingerprint: GhostFingerprint
    mutual: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "body_ids": list(self.body_ids),
            "k": self.k,
            "metric": self.metric,
            "min_agreement": self.min_agreement,
            "mutual": self.mutual,
            "pairwise_linear_cka": {
                _pair_key_str(pair): float(score)
                for pair, score in self.pairwise_linear_cka.items()
            },
            "pairwise_calibrations": {
                _pair_key_str(pair): _calibration_to_dict(calib)
                for pair, calib in self.pairwise_calibrations.items()
            },
            "mean_linear_cka": float(self.mean_linear_cka),
            "mean_raw_alignment": float(self.mean_raw_alignment),
            "mean_calibrated_alignment": float(self.mean_calibrated_alignment),
            "body_gt_metrics": {
                bid: dict(metrics) for bid, metrics in self.body_gt_metrics.items()
            },
            "ghost_gt_metrics": dict(self.ghost_gt_metrics),
            "ghost_present": self.consensus.ghost is not None,
            "ghost_directed_edges": (
                self.consensus.ghost.n_edges if self.consensus.ghost is not None else 0
            ),
            "fingerprint": self.fingerprint.to_dict(),
        }


@dataclass(frozen=True)
class LayerConvergencePairReport:
    """Layer-by-layer alignment matrix and depth-calibrated T_max for one Body pair."""

    body_a: str
    body_b: str
    layers_a: tuple[str, ...]
    layers_b: tuple[str, ...]
    raw_matrix: np.ndarray
    calibrated_matrix: np.ndarray
    best_layer_pair: tuple[str, str]
    layer_max_result: LayerMaxCalibrationResult

    def to_dict(self) -> dict[str, Any]:
        lm = self.layer_max_result
        return {
            "body_a": self.body_a,
            "body_b": self.body_b,
            "layers_a": list(self.layers_a),
            "layers_b": list(self.layers_b),
            "raw_matrix": self.raw_matrix.tolist(),
            "calibrated_matrix": self.calibrated_matrix.tolist(),
            "best_pair_indices": list(lm.best_pair),
            "best_layer_pair": list(self.best_layer_pair),
            "raw_max": float(lm.raw_max),
            "null_mean": float(lm.null_mean),
            "null_std": float(lm.null_std),
            "calibrated_t_max": float(lm.calibrated_score),
            "z_score": float(lm.z_score),
            "p_value": float(lm.p_value),
            "n_permutations": int(lm.n_permutations),
            "seed": int(lm.seed),
        }


@dataclass(frozen=True)
class LayerConvergenceReport:
    """All-pair layer convergence matrices and depth-calibrated T_max scores."""

    k: int
    metric: str
    pairs: Mapping[tuple[str, str], LayerConvergencePairReport]

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "metric": self.metric,
            "pairs": {
                _pair_key_str(pair): rep.to_dict() for pair, rep in self.pairs.items()
            },
        }


def _normalize_body_embeddings(
    bodies_embeddings: Mapping[str, EmbeddingBundle] | Sequence[EmbeddingBundle],
) -> list[tuple[str, EmbeddingBundle]]:
    if isinstance(bodies_embeddings, Mapping):
        items = list(bodies_embeddings.items())
    elif isinstance(bodies_embeddings, Sequence) and not isinstance(
        bodies_embeddings, (str, bytes)
    ):
        items = [(bundle.body_id, bundle) for bundle in bodies_embeddings]
    else:
        raise ValueError(
            "bodies_embeddings must be a mapping {body_id: EmbeddingBundle} or a sequence of EmbeddingBundle."
        )
    if len(items) < 2:
        raise ValueError(f"At least 2 bodies are required (got {len(items)}).")
    seen: set[str] = set()
    validated: list[tuple[str, EmbeddingBundle]] = []
    for key, bundle in items:
        if not isinstance(bundle, EmbeddingBundle):
            raise ValueError(f"Entry for {key!r} must be an EmbeddingBundle.")
        if key in seen:
            raise ValueError(f"Duplicate body_id {key!r} in bodies_embeddings.")
        seen.add(key)
        validated.append((key, bundle))
    return validated


def run_alignment_probe(
    world_id: str,
    bodies_embeddings: Mapping[str, EmbeddingBundle] | Sequence[EmbeddingBundle],
    gt_chart: LocalChart,
    k: int,
    metric: str = "cosine",
    min_agreement: float = 0.67,
    n_permutations: int = 200,
    seed: int = 0,
    mutual: bool = True,
    body_reliability_weights: Mapping[str, float] | Sequence[float] | None = None,
) -> AlignmentProbeReport:
    """Run Platonic (Linear CKA) vs Aristotelian (permutation-null) alignment and GT purity probe."""
    if not isinstance(gt_chart, LocalChart):
        raise ValueError("gt_chart must be a LocalChart instance.")
    if not isinstance(mutual, bool):
        raise ValueError("mutual must be a boolean.")

    body_items = _normalize_body_embeddings(bodies_embeddings)
    bundles = [b for _, b in body_items]
    assert_anchor_alignment(gt_chart, *bundles)

    charts: dict[str, LocalChart] = {}
    chart_list: list[LocalChart] = []
    for body_id, bundle in body_items:
        chart = build_local_chart(bundle, k=k, metric=metric, mutual_only=False)
        charts[body_id] = chart
        chart_list.append(chart)

    pairwise_cka: dict[tuple[str, str], float] = {}
    for i in range(len(body_items)):
        for j in range(i + 1, len(body_items)):
            id_a, bundle_a = body_items[i]
            id_b, bundle_b = body_items[j]
            pairwise_cka[(id_a, id_b)] = linear_cka(
                bundle_a.embeddings, bundle_b.embeddings
            )

    resolved_weights: Mapping[str, float] | Sequence[float] | None = (
        body_reliability_weights
    )
    if isinstance(body_reliability_weights, Mapping):
        body_ids = tuple(bid for bid, _ in body_items)
        if set(body_reliability_weights.keys()) == set(body_ids):
            resolved_weights = {
                ch.source_id: body_reliability_weights[bid]
                for (bid, _), ch in zip(body_items, chart_list)
            }

    consensus = extract_consensus_ghost(
        world_id=world_id,
        charts=chart_list,
        min_agreement=min_agreement,
        mutual=mutual,
        n_permutations=n_permutations,
        seed=seed,
        mode="jaccard",
        body_reliability_weights=resolved_weights,
    )

    body_gt_metrics: dict[str, Mapping[str, float]] = {}
    for body_id, chart in charts.items():
        body_gt_metrics[body_id] = MappingProxyType(
            evaluate_chart_against_ground_truth(chart, gt_chart)
        )

    ghost_gt_metrics = evaluate_ghost_against_ground_truth(consensus.ghost, gt_chart)
    fingerprint = compute_ghost_fingerprint(consensus.ghost)

    calibs = list(consensus.pairwise_calibrations.values())
    mean_cka = float(np.mean(list(pairwise_cka.values())))
    mean_raw = float(np.mean([c.raw_score for c in calibs]))

    return AlignmentProbeReport(
        world_id=world_id,
        body_ids=tuple(bid for bid, _ in body_items),
        k=int(k),
        metric=metric,
        min_agreement=float(min_agreement),
        pairwise_linear_cka=MappingProxyType(pairwise_cka),
        pairwise_calibrations=consensus.pairwise_calibrations,
        mean_linear_cka=mean_cka,
        mean_raw_alignment=mean_raw,
        mean_calibrated_alignment=consensus.mean_calibrated_alignment,
        body_gt_metrics=MappingProxyType(body_gt_metrics),
        ghost_gt_metrics=MappingProxyType(ghost_gt_metrics),
        consensus=consensus,
        charts=MappingProxyType(charts),
        fingerprint=fingerprint,
        mutual=mutual,
    )


def run_layer_convergence_probe(
    bodies_layer_embeddings: Mapping[str, Mapping[str, EmbeddingBundle]],
    k: int,
    metric: str = "cosine",
    n_permutations: int = 100,
    seed: int = 0,
) -> LayerConvergenceReport:
    """Compute all-layer alignment matrices and depth-calibrated ``T_max`` for every Body pair."""
    if not isinstance(bodies_layer_embeddings, Mapping) or len(bodies_layer_embeddings) < 2:
        raise ValueError(
            "bodies_layer_embeddings must be a mapping with at least 2 bodies."
        )

    body_ids = list(bodies_layer_embeddings.keys())
    body_layer_names: dict[str, tuple[str, ...]] = {}
    body_charts: dict[str, list[LocalChart]] = {}
    all_charts: list[LocalChart] = []

    for body_id in body_ids:
        layer_map = bodies_layer_embeddings[body_id]
        if not isinstance(layer_map, Mapping) or len(layer_map) == 0:
            raise ValueError(f"Layer mapping for body {body_id!r} must be non-empty.")
        names: list[str] = []
        charts: list[LocalChart] = []
        for layer_name, bundle in layer_map.items():
            if not isinstance(bundle, EmbeddingBundle):
                raise ValueError(
                    f"bodies_layer_embeddings[{body_id!r}][{layer_name!r}] must be an EmbeddingBundle."
                )
            names.append(str(layer_name))
            ch = build_local_chart(bundle, k=k, metric=metric, mutual_only=False)
            charts.append(ch)
            all_charts.append(ch)
        body_layer_names[body_id] = tuple(names)
        body_charts[body_id] = charts

    assert_anchor_alignment(*all_charts)

    rng = np.random.default_rng(int(seed))
    pair_reports: dict[tuple[str, str], LayerConvergencePairReport] = {}

    for i in range(len(body_ids)):
        for j in range(i + 1, len(body_ids)):
            id_a, id_b = body_ids[i], body_ids[j]
            charts_a = body_charts[id_a]
            charts_b = body_charts[id_b]
            layers_a = body_layer_names[id_a]
            layers_b = body_layer_names[id_b]

            tmax_seed = int(rng.integers(0, 2**31 - 1))
            lm_res = calibrate_layer_matrix_max(
                charts_a,
                charts_b,
                n_permutations=n_permutations,
                seed=tmax_seed,
                mode="jaccard",
            )

            cal_mat = np.empty((len(charts_a), len(charts_b)), dtype=np.float64)
            for la, ch_a in enumerate(charts_a):
                for lb, ch_b in enumerate(charts_b):
                    cell_seed = int(rng.integers(0, 2**31 - 1))
                    cell_calib = calibrate_pair(
                        ch_a,
                        ch_b,
                        n_permutations=n_permutations,
                        seed=cell_seed,
                        mode="jaccard",
                    )
                    cal_mat[la, lb] = cell_calib.calibrated_score

            cal_mat.setflags(write=False)
            best_la, best_lb = lm_res.best_pair
            pair_reports[(id_a, id_b)] = LayerConvergencePairReport(
                body_a=id_a,
                body_b=id_b,
                layers_a=layers_a,
                layers_b=layers_b,
                raw_matrix=lm_res.raw_matrix,
                calibrated_matrix=cal_mat,
                best_layer_pair=(layers_a[best_la], layers_b[best_lb]),
                layer_max_result=lm_res,
            )

    return LayerConvergenceReport(
        k=int(k),
        metric=metric,
        pairs=MappingProxyType(pair_reports),
    )


def compute_regime_breakdown(
    ghost: GhostGraph | None,
    regimes: Sequence[str],
    n_nodes: int,
) -> dict[str, dict[str, float]]:
    """Aggregate incident edge counts, mean agreement weights, and isolated-node ratios per regime label."""
    if isinstance(n_nodes, bool) or not isinstance(n_nodes, (int, np.integer)) or int(n_nodes) <= 0:
        raise ValueError(f"n_nodes must be a positive integer (got {n_nodes!r}).")
    n_val = int(n_nodes)
    if isinstance(regimes, (str, bytes)):
        raise ValueError("regimes must be a sequence of string labels, not a single string.")
    regime_list = [str(r) for r in regimes]
    if len(regime_list) != n_val:
        raise ValueError(
            f"len(regimes) ({len(regime_list)}) must match n_nodes ({n_val})."
        )

    if ghost is not None:
        if not isinstance(ghost, GhostGraph):
            raise ValueError("ghost must be a GhostGraph instance or None.")
        if ghost.n_anchors != n_val:
            raise ValueError(
                f"ghost.n_anchors ({ghost.n_anchors}) must match n_nodes ({n_val})."
            )

    # Deduplicate undirected edges and average weights when both (u, v) and (v, u) exist.
    undirected_edges: dict[tuple[int, int], list[float]] = {}
    if ghost is not None:
        for (u_raw, v_raw), w_raw in zip(ghost.adjacency_indices, ghost.edge_weights):
            u, v = int(u_raw), int(v_raw)
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            undirected_edges.setdefault(key, []).append(float(w_raw))

    node_degrees = np.zeros(n_val, dtype=np.int64)
    node_weight_sums = np.zeros(n_val, dtype=np.float64)
    for (u, v), ws in undirected_edges.items():
        w = float(np.mean(ws))
        node_degrees[u] += 1
        node_degrees[v] += 1
        node_weight_sums[u] += w
        node_weight_sums[v] += w

    # Preserve deterministic sorted label order.
    unique_labels = sorted(set(regime_list))
    breakdown: dict[str, dict[str, float]] = {}
    for label in unique_labels:
        indices = [i for i, r in enumerate(regime_list) if r == label]
        count = len(indices)
        degs = node_degrees[indices]
        w_sums = node_weight_sums[indices]
        total_incident = int(np.sum(degs))
        mean_deg = float(np.mean(degs)) if count > 0 else 0.0
        mean_weight = (
            float(np.sum(w_sums) / total_incident) if total_incident > 0 else 0.0
        )
        isolated_ratio = (
            float(np.count_nonzero(degs == 0) / count) if count > 0 else 0.0
        )
        breakdown[label] = {
            "n_nodes": count,
            "total_incident_edges": total_incident,
            "mean_degree": mean_deg,
            "mean_agreement_weight": mean_weight,
            "isolated_node_ratio": isolated_ratio,
        }

    return breakdown
