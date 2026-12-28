"""Batch W6-B Main Experiment: World #6 (Non-Abelian Finite Groups) 19-World Corpus,
5W -> 6W Incremental OOD Fault Closure, Dual-Track Integration (Track G Mode 1 &
Track A Anchored Harmonic), and Atomic Resume.

Implements the full World #6 milestone under Project Ghost protocol governance:
  1. 19 unique worlds (12 coprime mid-diameter D_n corpus + 3 unseen holdouts +
     2 diameter/shortcut ladder worlds + 2 solvability/Barrington contrast worlds;
     d80_j3_s42 is shared as the anchor across corpus, diameter ladder, and
     solvability contrast with zero duplicate training).
  2. Unified 3-body configuration (P-4) across all worlds:
     GroupTransformerBody(num_layers=4, d_model=80, nhead=4, dim_feedforward=240,
     latent_dim=64, dropout=0.05), GroupGRUBody(hidden_size=96, latent_dim=64,
     dropout=0.10), and GroupPairCNNBody(channels=48, readout_channels=16,
     readout_hidden_dim=128, latent_dim=64, dropout=0.15).
  3. Unsupervised layer selection via ``select_best_ghost_layers()`` with Consensus
     Ghost extraction at ``min_agreement=0.60`` (primary, used exclusively for gates),
     ``0.66`` (sensitivity audit), and ``diagnostic_latent_only_060`` (audit only).
  4. Per-world atomic ``safetensors`` + ``allow_nan=False`` JSON checkpoints with
     ``config_signature`` verification and exact ``--resume`` reuse (automatic
     re-training on signature mismatch or incomplete checkpoint).
  5. Frozen 5W Atlas read-only load (``axis2_cauchy_scale=1.5`` copy, Axis 1 drift
     == 0.0), incremental 5W -> 6W expansion via ``add_cluster("group", ...)`` with
     zero existing 5-cluster threshold drift (== 0.0), exact JSON/score roundtrip
     (== 0.0), unseen holdout Fault Closure, and 100% Broken Noise rejection.
  6. Dual-Track verification: Track G Mode 1 teacher-free 0-backprop execution &
     14-digit abelian/non-abelian commutator separation across 6 group families with
     undirected Cayley isomorphism control and CPU latency telemetry, plus Track A
     Phase U-3.5 ``anchored_harmonic`` standalone compatibility and ``ghost-atlas-v1``
     transition record schema verification.

Zero bare ``assert`` statements, zero ``pickle`` imports, zero ``torch.save``/``torch.load``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ghost.bodies.group import GroupGRUBody, GroupPairCNNBody, GroupTransformerBody
from ghost.bodies.group.common import compute_classification_metrics
from ghost.core import (
    EmbeddingBundle,
    GhostGraph,
    LocalChart,
    assert_disjoint_anchor_sets,
    build_action_typed_transition_sheaf,
    build_local_chart,
    calibrate_pair,
    extract_consensus_ghost,
    make_rewired_null_sheaf,
)
from ghost.eval.layer_selector import select_best_ghost_layers
from ghost.eval.metrics import (
    compute_ghost_fingerprint,
    evaluate_chart_against_ground_truth,
    evaluate_ghost_against_ground_truth,
)
from ghost.genesis import (
    TwoAxisOODDetector,
    build_frozen_anchored_output_head,
    check_representation_health,
    evaluate_frozen_classification_probe,
    make_rewired_null_ghost,
)
from ghost.genesis.lora_trunk import (
    CanonicalBackboneConfig,
    FixedBasisLoRAConfig,
    FixedBasisLoRATrunk,
    SequenceInputAdapter,
)
from ghost.runtime import RuntimePrecisionConfig, resolve_runtime, seed_runtime
from ghost.substrate import (
    ActionTransportConfig,
    ActionTypedSheafExecutor,
    load_executor_safetensors,
    save_executor_safetensors,
)
from ghost.worlds.group import FiniteGroupParams, FiniteGroupWorld
from ghost.worlds.group.algebra import GHOST_STATE_SAMPLING_VERSION

SCHEMA_VERSION = "exp15_group_ood_and_exec_v1"
WORLD_CKPT_SCHEMA_VERSION = "exp15_group_world_ckpt_v1"

DEFAULT_OUTPUT_DIR = _REPO_ROOT / "artifacts" / "exp15_group_ood"
DEFAULT_ATLAS_5W_JSON = (
    _REPO_ROOT / "artifacts" / "exp11_dyck_ood" / "ood_detector_5world.json"
)
DEFAULT_EXP11_SUMMARY_JSON = _REPO_ROOT / "artifacts" / "exp11_dyck_ood" / "summary.json"
SUMMARY_FILENAME = "summary.json"
OOD_6W_FILENAME = "ood_detector_6world.json"

CORPUS_SEEDS: tuple[int, ...] = (42, 142, 242)
HOLDOUT_SEED = 342
EXISTING_5W_CLUSTERS: tuple[str, ...] = (
    "pendulum",
    "lorenz",
    "modular",
    "maze",
    "dyck",
)

KNN_K = 10
METRIC = "cosine"
MIN_AGREEMENT_PRIMARY = 0.60
MIN_AGREEMENT_SENSITIVITY = 0.66
MUTUAL_CONSENSUS = True
AXIS2_CAUCHY_SCALE = 1.5

FULL_POOL_SIZE = 9000
QUICK_POOL_SIZE = 2400
FULL_SPLIT_SIZES: dict[str, int] = {
    "ghost": 160,
    "train": 6400,
    "probe_train": 400,
    "eval": 400,
}
QUICK_SPLIT_SIZES: dict[str, int] = {
    "ghost": 80,
    "train": 640,
    "probe_train": 160,
    "eval": 160,
}

FULL_BODY_EPOCHS = 55
QUICK_BODY_EPOCHS = 6
FULL_N_PERM_CAL = 60
QUICK_N_PERM_CAL = 20
FULL_N_NULL_REWIRES = 25
QUICK_N_NULL_REWIRES = 10

BODY_BATCH_SIZE = 64
BODY_WEIGHT_DECAY = 1e-2
BODY_GRAD_CLIP = 5.0
BODY_WARMUP_EPOCHS = 3
BODY_BETAS: tuple[float, float] = (0.9, 0.999)
BODY_EPS = 1e-8
BODY_LRS: dict[str, float] = {
    "transformer": 3e-3,
    "gru": 4e-3,
    "pair_cnn": 3e-3,
}
BODY_DROPOUTS: dict[str, float] = {
    "transformer": 0.05,
    "gru": 0.10,
    "pair_cnn": 0.15,
}
TRANSFORMER_NUM_LAYERS = 4
TRANSFORMER_D_MODEL = 80
TRANSFORMER_NHEAD = 4
TRANSFORMER_DIM_FEEDFORWARD = 240
GRU_HIDDEN_SIZE = 96
PAIR_CNN_CHANNELS = 48
PAIR_CNN_READOUT_CHANNELS = 16
PAIR_CNN_READOUT_HIDDEN_DIM = 128
SHARED_LATENT_DIM = 64

TRACK_A_ANCHORED_HEAD_SEED = 500
TRACK_A_FULL_EPOCHS = 30
TRACK_A_QUICK_EPOCHS = 6

_EPS = 1e-12


@dataclass(frozen=True)
class WorldSpec:
    """Immutable specification of one unique World #6 FiniteGroupWorld instance."""

    key: str
    params: FiniteGroupParams
    role: str  # "corpus" | "holdout" | "ladder" | "contrast"
    is_diameter_ladder: bool
    is_solvability_contrast: bool
    spec_index: int  # Deterministic seed slot index across full 19-world schedule


def build_world_specs(*, quick: bool = False) -> list[WorldSpec]:
    """Return the full 19 unique World #6 specs (or the 7-world ``--quick`` subset).

    ``d80_j3_s42`` is shared as the common anchor across the 12-world corpus,
    the 3-point diameter ladder, and the 3-point solvability contrast with zero
    duplicate training.
    """
    pool_size = QUICK_POOL_SIZE if quick else FULL_POOL_SIZE
    full_specs: list[WorldSpec] = []
    idx = 0

    # 1. Corpus (12 worlds: 4 coprime mid-diameter D_n regimes x 3 seeds, j=3 unified)
    corpus_regimes: tuple[tuple[str, int, int, int], ...] = (
        ("d80_j3", 80, 3, 16),
        ("d83_j3", 83, 3, 16),
        ("d85_j3", 85, 3, 16),
        ("d86_j3", 86, 3, 17),
    )
    for base_name, order_n, step, seq_len in corpus_regimes:
        for seed in CORPUS_SEEDS:
            is_anchor = base_name == "d80_j3" and seed == 42
            full_specs.append(
                WorldSpec(
                    key=f"{base_name}_s{seed}",
                    params=FiniteGroupParams(
                        group_family="dihedral",
                        order_n=order_n,
                        extra_rot_step=step,
                        seq_len=seq_len,
                        world_seed=seed,
                        pool_size=pool_size,
                    ),
                    role="corpus",
                    is_diameter_ladder=is_anchor,
                    is_solvability_contrast=is_anchor,
                    spec_index=idx,
                )
            )
            idx += 1

    # 2. Unseen Holdouts (3 worlds: unseen order n, new seed 342, j=3 unified, gcd(n, 3) == 1)
    holdout_defs: tuple[tuple[str, int, int, int], ...] = (
        ("holdout_d82_j3_s342", 82, 3, 16),
        ("holdout_d88_j3_s342", 88, 3, 18),
        ("holdout_d91_j3_s342", 91, 3, 18),
    )
    for key, order_n, step, seq_len in holdout_defs:
        full_specs.append(
            WorldSpec(
                key=key,
                params=FiniteGroupParams(
                    group_family="dihedral",
                    order_n=order_n,
                    extra_rot_step=step,
                    seq_len=seq_len,
                    world_seed=HOLDOUT_SEED,
                    pool_size=pool_size,
                ),
                role="holdout",
                is_diameter_ladder=False,
                is_solvability_contrast=False,
                spec_index=idx,
            )
        )
        idx += 1

    # 3. Diameter / Shortcut Phase-Transition Ladder additions (2 worlds, seed=42)
    ladder_defs: tuple[tuple[str, int, int, int], ...] = (
        ("ladder_d80_j11_s42", 80, 11, 12),
        ("ladder_d80_j4_s42", 80, 4, 14),
    )
    for key, order_n, step, seq_len in ladder_defs:
        full_specs.append(
            WorldSpec(
                key=key,
                params=FiniteGroupParams(
                    group_family="dihedral",
                    order_n=order_n,
                    extra_rot_step=step,
                    seq_len=seq_len,
                    world_seed=42,
                    pool_size=pool_size,
                ),
                role="ladder",
                is_diameter_ladder=True,
                is_solvability_contrast=False,
                spec_index=idx,
            )
        )
        idx += 1

    # 4. Solvability / Barrington Contrast additions (2 worlds, seed=42)
    full_specs.append(
        WorldSpec(
            key="contrast_s4_x_z7_s42",
            params=FiniteGroupParams(
                group_family="symmetric_s4_cyclic",
                cyclic_order=7,
                seq_len=12,
                world_seed=42,
                pool_size=pool_size,
            ),
            role="contrast",
            is_diameter_ladder=False,
            is_solvability_contrast=True,
            spec_index=idx,
        )
    )
    idx += 1
    full_specs.append(
        WorldSpec(
            key="contrast_symmetric_s5_s42",
            params=FiniteGroupParams(
                group_family="symmetric_s5",
                seq_len=12,
                world_seed=42,
                pool_size=pool_size,
            ),
            role="contrast",
            is_diameter_ladder=False,
            is_solvability_contrast=True,
            spec_index=idx,
        )
    )

    if not quick:
        return full_specs

    quick_keys = frozenset(
        {
            "d80_j3_s42",
            "d83_j3_s42",
            "d85_j3_s42",
            "d86_j3_s42",
            "holdout_d82_j3_s342",
            "ladder_d80_j11_s42",
            "contrast_s4_x_z7_s42",
        }
    )
    return [sp for sp in full_specs if sp.key in quick_keys]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed.")


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        with tmp_path.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return path


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return _atomic_write_text(path, text)


def _atomic_save_body_safetensors(body: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = (
        path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}.safetensors"
    )
    try:
        body.export_weights(tmp_path)
        with tmp_path.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _rankdata_average(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.shape[0])
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def compute_spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Pure-NumPy Spearman rank correlation coefficient."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape or xa.ndim != 1 or xa.shape[0] < 2:
        raise ValueError(
            f"Spearman requires 1D equal-length arrays of len >= 2, got {xa.shape}, {ya.shape}."
        )
    rx = _rankdata_average(xa)
    ry = _rankdata_average(ya)
    rx_c = rx - np.mean(rx)
    ry_c = ry - np.mean(ry)
    denom = float(np.linalg.norm(rx_c) * np.linalg.norm(ry_c))
    if denom <= _EPS:
        return 0.0
    return float(np.clip(np.dot(rx_c, ry_c) / denom, -1.0, 1.0))


def _serialize_ghost_graph(ghost: GhostGraph) -> dict[str, Any]:
    return {
        "world_id": str(ghost.world_id),
        "anchor_ids": [int(x) for x in ghost.anchor_ids.tolist()],
        "source_ids": [str(s) for s in ghost.source_ids],
        "adjacency_indices": [
            [int(u), int(v)] for u, v in ghost.adjacency_indices.tolist()
        ],
        "edge_weights": [float(w) for w in ghost.edge_weights.tolist()],
        "null_baseline_mean": float(ghost.null_baseline_mean),
        "null_baseline_std": float(ghost.null_baseline_std),
        "calibrated_alignment_score": float(ghost.calibrated_alignment_score),
    }


def _deserialize_ghost_graph(payload: Mapping[str, Any]) -> GhostGraph:
    adj_raw = payload["adjacency_indices"]
    adj_arr = (
        np.asarray(adj_raw, dtype=np.int64).reshape(-1, 2)
        if len(adj_raw) > 0
        else np.empty((0, 2), dtype=np.int64)
    )
    return GhostGraph(
        world_id=str(payload["world_id"]),
        anchor_ids=np.asarray(payload["anchor_ids"], dtype=np.int64),
        source_ids=tuple(str(s) for s in payload["source_ids"]),
        adjacency_indices=adj_arr,
        edge_weights=np.asarray(payload["edge_weights"], dtype=np.float64),
        null_baseline_mean=float(payload["null_baseline_mean"]),
        null_baseline_std=float(payload["null_baseline_std"]),
        calibrated_alignment_score=float(payload["calibrated_alignment_score"]),
    )


def _chart_to_ghost_graph(world_id: str, chart: LocalChart) -> GhostGraph:
    edges = [
        (i, int(chart.neighbors[i, j]))
        for i in range(chart.n_anchors)
        for j in range(chart.k)
    ]
    weights = [
        float(chart.weights[i, j])
        for i in range(chart.n_anchors)
        for j in range(chart.k)
    ]
    return GhostGraph(
        world_id=world_id,
        anchor_ids=chart.anchor_ids,
        source_ids=(chart.source_id,),
        adjacency_indices=np.asarray(edges, dtype=np.int64),
        edge_weights=np.asarray(weights, dtype=np.float64),
        null_baseline_mean=0.0,
        null_baseline_std=0.0,
        calibrated_alignment_score=0.0,
    )


def _ghost_to_local_chart(ghost: GhostGraph, source_id: str) -> LocalChart:
    n = ghost.n_anchors
    adj_lists: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    seen: set[tuple[int, int]] = set()
    for (u_raw, v_raw), w_raw in zip(ghost.adjacency_indices, ghost.edge_weights):
        u, v = int(u_raw), int(v_raw)
        if u == v or (u, v) in seen:
            continue
        seen.add((u, v))
        adj_lists[u].append((v, float(w_raw)))

    max_deg = max(1, max((len(lst) for lst in adj_lists), default=1))
    k_val = min(max_deg, n - 1)
    neighbors = np.empty((n, k_val), dtype=np.int64)
    weights = np.zeros((n, k_val), dtype=np.float64)
    for i in range(n):
        used = {i}
        col = 0
        for dst, w in adj_lists[i][:k_val]:
            neighbors[i, col] = dst
            weights[i, col] = w
            used.add(dst)
            col += 1
        cand = 0
        while col < k_val:
            if cand not in used:
                neighbors[i, col] = cand
                weights[i, col] = 0.0
                used.add(cand)
                col += 1
            cand += 1
    return LocalChart(
        source_id=source_id,
        layer_name="consensus_ghost",
        anchor_ids=ghost.anchor_ids,
        k=k_val,
        neighbors=neighbors,
        weights=weights,
    )


def _compute_undirected_graph_stats(
    ghost: GhostGraph,
    state_dist_matrix: np.ndarray,
) -> dict[str, Any]:
    fp = compute_ghost_fingerprint(ghost)
    n = ghost.n_anchors
    undirected_edges: set[tuple[int, int]] = set()
    deg = np.zeros(n, dtype=np.int64)
    for u_raw, v_raw in ghost.adjacency_indices:
        u, v = int(u_raw), int(v_raw)
        if u == v:
            continue
        ek = (u, v) if u < v else (v, u)
        if ek not in undirected_edges:
            undirected_edges.add(ek)
            deg[u] += 1
            deg[v] += 1

    n_edges = len(undirected_edges)
    d0 = 0
    d1 = 0
    d2p = 0
    for u, v in undirected_edges:
        d = int(state_dist_matrix[u, v])
        if d == 0:
            d0 += 1
        elif d == 1:
            d1 += 1
        else:
            d2p += 1
    denom = float(max(n_edges, 1))
    return {
        "n_nodes": int(n),
        "n_undirected_edges": int(n_edges),
        "mean_degree": float(np.mean(deg)),
        "n_cc": int(fp.n_connected_components),
        "lcc_ratio": float(fp.largest_component_ratio),
        "isolated_ratio": float(np.mean(deg == 0)),
        "d0_share": float(d0 / denom),
        "d1_share": float(d1 / denom),
        "d2p_share": float(d2p / denom),
    }


def _nested_max_abs_diff(a: Any, b: Any) -> float:
    """Recursively compute max absolute difference between two JSON-like structures."""
    if type(a) is not type(b):
        if (
            isinstance(a, (int, float))
            and isinstance(b, (int, float))
            and not isinstance(a, bool)
            and not isinstance(b, bool)
        ):
            return abs(float(a) - float(b))
        raise ValueError(
            f"Structure type mismatch during roundtrip check: {type(a)} vs {type(b)}"
        )
    if isinstance(a, bool) or a is None or isinstance(a, str):
        if a != b:
            raise ValueError(
                f"Non-numeric value mismatch during roundtrip check: {a!r} vs {b!r}"
            )
        return 0.0
    if isinstance(a, (int, float)):
        return abs(float(a) - float(b))
    if isinstance(a, list):
        if len(a) != len(b):
            raise ValueError(f"List length mismatch: {len(a)} vs {len(b)}")
        return max((_nested_max_abs_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, Mapping):
        if set(a.keys()) != set(b.keys()):
            raise ValueError(f"Dict keys mismatch: {set(a.keys())} vs {set(b.keys())}")
        return max((_nested_max_abs_diff(a[k], b[k]) for k in a.keys()), default=0.0)
    raise ValueError(f"Unsupported type in roundtrip comparison: {type(a)}")


def _classify_quadrant(*, is_ood_atlas: bool, is_structured: bool) -> str:
    if not is_ood_atlas and is_structured:
        return "known_in_atlas"
    if is_ood_atlas and is_structured:
        return "unknown_frontier"
    if is_ood_atlas and not is_structured:
        return "broken_noise"
    return "degenerate_in_range"


def _score_graph_two_axis(
    detector: TwoAxisOODDetector,
    graph: GhostGraph,
    *,
    seed: int,
) -> dict[str, Any]:
    full = detector.score(graph, seed=seed)
    speedup = float(full.total_latency_ms / max(full.axis1_latency_ms, 1e-9))
    return {
        "atlas_ood_ratio": float(full.atlas_ood_ratio),
        "local_block_ood_ratio": float(full.local_block_ood_ratio),
        "geodesic_block_ood_ratio": (
            None
            if full.geodesic_block_ood_ratio is None
            else float(full.geodesic_block_ood_ratio)
        ),
        "dominant_atlas_block": str(full.dominant_atlas_block),
        "closest_cluster": full.closest_cluster,
        "per_cluster_ood_ratio": {
            str(k): float(v) for k, v in sorted(full.per_cluster_ood_ratio.items())
        },
        "is_ood_atlas": bool(full.is_ood_atlas),
        "struct_z_score": float(full.struct_z_score),
        "struct_empirical_p": float(full.struct_empirical_p),
        "is_structured": bool(full.is_structured),
        "quadrant": str(full.quadrant),
        "top_atlas_drivers": [[str(k), float(v)] for k, v in full.top_atlas_drivers],
        "axis1_latency_ms": float(full.axis1_latency_ms),
        "axis2_latency_ms": float(full.axis2_latency_ms),
        "total_latency_ms": float(full.total_latency_ms),
        "speedup_ratio": speedup,
    }


def _score_graph_5w_and_6w(
    detector_5w: TwoAxisOODDetector,
    detector_6w: TwoAxisOODDetector,
    graph: GhostGraph,
    *,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Score graph on 5W and 6W Atlases without redundant Axis 2 rewirings."""
    res_5w = _score_graph_two_axis(detector_5w, graph, seed=seed)
    a1_6w = detector_6w.score_axis1(graph)
    total_6w_ms = float(a1_6w.axis1_latency_ms + res_5w["axis2_latency_ms"])
    speedup_6w = float(total_6w_ms / max(a1_6w.axis1_latency_ms, 1e-9))
    res_6w = {
        "atlas_ood_ratio": float(a1_6w.atlas_ood_ratio),
        "local_block_ood_ratio": float(a1_6w.local_block_ood_ratio),
        "geodesic_block_ood_ratio": (
            None
            if a1_6w.geodesic_block_ood_ratio is None
            else float(a1_6w.geodesic_block_ood_ratio)
        ),
        "dominant_atlas_block": str(a1_6w.dominant_atlas_block),
        "closest_cluster": a1_6w.closest_cluster,
        "per_cluster_ood_ratio": {
            str(k): float(v) for k, v in sorted(a1_6w.per_cluster_ood_ratio.items())
        },
        "is_ood_atlas": bool(a1_6w.is_ood_atlas),
        "struct_z_score": float(res_5w["struct_z_score"]),
        "struct_empirical_p": float(res_5w["struct_empirical_p"]),
        "is_structured": bool(res_5w["is_structured"]),
        "quadrant": _classify_quadrant(
            is_ood_atlas=bool(a1_6w.is_ood_atlas),
            is_structured=bool(res_5w["is_structured"]),
        ),
        "top_atlas_drivers": [[str(k), float(v)] for k, v in a1_6w.top_atlas_drivers],
        "axis1_latency_ms": float(a1_6w.axis1_latency_ms),
        "axis2_latency_ms": float(res_5w["axis2_latency_ms"]),
        "total_latency_ms": total_6w_ms,
        "speedup_ratio": speedup_6w,
    }
    return res_5w, res_6w


def _load_5w_detector_copy(
    atlas_5w_json: Path,
    *,
    n_null_rewires: int,
) -> tuple[TwoAxisOODDetector, dict[str, Any]]:
    """Load frozen 5W Atlas read-only and return copy with ``axis2_cauchy_scale=1.5``."""
    if not atlas_5w_json.exists():
        raise FileNotFoundError(
            f"Frozen 5W Atlas detector JSON not found: {atlas_5w_json}"
        )
    raw = json.loads(
        atlas_5w_json.read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    orig_detector = TwoAxisOODDetector.from_dict(raw)

    patched = copy.deepcopy(raw)
    patched["config"]["axis2_cauchy_scale"] = float(AXIS2_CAUCHY_SCALE)
    patched["config"]["n_null_rewires"] = int(n_null_rewires)
    detector = TwoAxisOODDetector.from_dict(patched)

    local_drifts = {
        cname: abs(
            float(detector.per_cluster_thresholds[cname])
            - float(orig_detector.per_cluster_thresholds[cname])
        )
        for cname in sorted(orig_detector.per_cluster_thresholds.keys())
    }
    geo_drifts = {
        cname: abs(
            float(detector.geo_per_cluster_thresholds[cname])
            - float(orig_detector.geo_per_cluster_thresholds[cname])
        )
        for cname in sorted(orig_detector.geo_per_cluster_thresholds.keys())
    }
    max_drift = max(max(local_drifts.values()), max(geo_drifts.values()))
    if max_drift != 0.0:
        raise RuntimeError(
            f"Axis 1 threshold drift detected on 5W copy (max_drift={max_drift:.3e} != 0.0)."
        )

    audit = {
        "source_json": str(atlas_5w_json),
        "atlas_size": int(detector.atlas_size),
        "existing_clusters": sorted(orig_detector.per_cluster_thresholds.keys()),
        "axis2_cauchy_scale": float(AXIS2_CAUCHY_SCALE),
        "n_null_rewires": int(n_null_rewires),
        "axis1_local_thresholds": {
            k: float(v) for k, v in sorted(detector.per_cluster_thresholds.items())
        },
        "axis1_geo_thresholds": {
            k: float(v) for k, v in sorted(detector.geo_per_cluster_thresholds.items())
        },
        "axis1_local_threshold_drifts": local_drifts,
        "axis1_geo_threshold_drifts": geo_drifts,
        "max_axis1_threshold_drift": float(max_drift),
    }
    return detector, audit


def _audit_transition_records_atlas_v1(
    world: FiniteGroupWorld,
    ghost_anchors: Any,
) -> dict[str, Any]:
    """Verify ``ghost-atlas-v1`` transition records on ``splits['ghost']``."""
    exporter = getattr(world, "export_transition_records", None)
    if callable(exporter):
        trans = exporter(ghost_anchors)
        method_used = "export_transition_records"
    else:
        trans = world.render_transitions(ghost_anchors)
        method_used = "render_transitions"

    required_cols = ("state_t", "action", "state_next", "anchor_id", "step")
    missing_cols = [c for c in required_cols if c not in trans]
    if missing_cols:
        return {
            "world_id": world.world_id,
            "method_used": method_used,
            "required_columns_present": False,
            "missing_columns": missing_cols,
            "n_records": 0,
            "n_unique_transitions": 0,
            "zero_missing_values": False,
            "exact_group_mul_match_rate": 0.0,
            "exact_group_mul_ok": False,
        }

    st = np.asarray(trans["state_t"], dtype=np.int64)
    act = np.asarray(trans["action"], dtype=np.int64)
    sn = np.asarray(trans["state_next"], dtype=np.int64)
    aid = np.asarray(trans["anchor_id"], dtype=np.int64)
    step = np.asarray(trans["step"], dtype=np.int64)

    n_records = int(st.shape[0])
    equal_lens = (
        act.shape[0] == n_records
        and sn.shape[0] == n_records
        and aid.shape[0] == n_records
        and step.shape[0] == n_records
    )
    valid_ranges = (
        n_records > 0
        and equal_lens
        and int(st.min()) >= 0
        and int(st.max()) < world.n_total_states
        and int(sn.min()) >= 0
        and int(sn.max()) < world.n_total_states
        and int(act.min()) >= 0
        and int(act.max()) < world.n_generators
        and int(step.min()) >= 0
    )
    if n_records > 0 and valid_ranges:
        expected = world.mul_table[st, act]
        match_rate = float(np.mean(expected == sn))
        exact_ok = bool(np.array_equal(expected, sn))
    else:
        match_rate = 0.0
        exact_ok = False

    uniq = trans.get("unique_transitions")
    n_uniq = int(uniq.shape[0]) if uniq is not None else 0
    return {
        "world_id": world.world_id,
        "method_used": method_used,
        "required_columns_present": True,
        "missing_columns": [],
        "columns": sorted(str(k) for k in trans.keys()),
        "n_ghost_anchors": int(ghost_anchors.n_anchors),
        "n_records": n_records,
        "n_unique_transitions": n_uniq,
        "n_states": int(world.n_total_states),
        "n_generators": int(world.n_generators),
        "zero_missing_values": bool(valid_ranges),
        "exact_group_mul_match_rate": match_rate,
        "exact_group_mul_ok": exact_ok,
    }


def compute_world_config_signature(
    spec: WorldSpec,
    *,
    quick: bool,
    use_bf16: bool,
    split_sizes: Mapping[str, int],
    body_epochs: int,
    n_perm_cal: int,
    ghost_state_sampling_version: str = GHOST_STATE_SAMPLING_VERSION,
) -> str:
    """Deterministic SHA-256 signature of a world's full training/extraction config."""
    payload = {
        "ckpt_schema_version": WORLD_CKPT_SCHEMA_VERSION,
        "ghost_state_sampling_version": str(ghost_state_sampling_version),
        "world_key": spec.key,
        "role": spec.role,
        "is_diameter_ladder": bool(spec.is_diameter_ladder),
        "is_solvability_contrast": bool(spec.is_solvability_contrast),
        "spec_index": int(spec.spec_index),
        "params": spec.params.to_dict(),
        "quick": bool(quick),
        "use_bf16": bool(use_bf16),
        "split_sizes": {str(k): int(v) for k, v in sorted(split_sizes.items())},
        "body_epochs": int(body_epochs),
        "n_perm_cal": int(n_perm_cal),
        "k": KNN_K,
        "metric": METRIC,
        "min_agreement_primary": MIN_AGREEMENT_PRIMARY,
        "min_agreement_sensitivity": MIN_AGREEMENT_SENSITIVITY,
        "mutual": MUTUAL_CONSENSUS,
        "body_arch": {
            "transformer": {
                "num_layers": TRANSFORMER_NUM_LAYERS,
                "d_model": TRANSFORMER_D_MODEL,
                "nhead": TRANSFORMER_NHEAD,
                "dim_feedforward": TRANSFORMER_DIM_FEEDFORWARD,
                "latent_dim": SHARED_LATENT_DIM,
                "dropout": BODY_DROPOUTS["transformer"],
            },
            "gru": {
                "hidden_size": GRU_HIDDEN_SIZE,
                "latent_dim": SHARED_LATENT_DIM,
                "dropout": BODY_DROPOUTS["gru"],
            },
            "pair_cnn": {
                "channels": PAIR_CNN_CHANNELS,
                "readout_channels": PAIR_CNN_READOUT_CHANNELS,
                "readout_hidden_dim": PAIR_CNN_READOUT_HIDDEN_DIM,
                "latent_dim": SHARED_LATENT_DIM,
                "dropout": BODY_DROPOUTS["pair_cnn"],
            },
        },
        "body_fit": {
            "batch_size": BODY_BATCH_SIZE,
            "weight_decay": BODY_WEIGHT_DECAY,
            "grad_clip": BODY_GRAD_CLIP,
            "warmup_epochs": BODY_WARMUP_EPOCHS,
            "betas": list(BODY_BETAS),
            "eps": BODY_EPS,
            "lrs": dict(BODY_LRS),
        },
    }
    raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _try_load_world_checkpoint(
    ckpt_world_dir: Path,
    expected_signature: str,
    world_key: str,
) -> dict[str, Any] | None:
    """Load world checkpoint if all 3 safetensors + JSON exist and config_signature matches.

    Returns ``None`` (triggering fresh training) if missing, incomplete, or signature
    mismatches.
    """
    result_path = ckpt_world_dir / "world_result.json"
    weight_paths = [
        ckpt_world_dir / "transformer.safetensors",
        ckpt_world_dir / "gru.safetensors",
        ckpt_world_dir / "pair_cnn.safetensors",
    ]
    if not result_path.exists() or any(not p.exists() for p in weight_paths):
        return None
    try:
        raw_text = result_path.read_text(encoding="utf-8")
        saved = json.loads(raw_text, parse_constant=_reject_json_constant)
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict):
        return None
    if saved.get("ckpt_schema_version") != WORLD_CKPT_SCHEMA_VERSION:
        print(
            f"[exp15] [RESUME-RETRAIN] {world_key}: schema mismatch -> retraining.",
            flush=True,
        )
        return None
    if saved.get("config_signature") != expected_signature:
        print(
            f"[exp15] [RESUME-RETRAIN] {world_key}: config_signature mismatch -> retraining.",
            flush=True,
        )
        return None
    return saved


def _extract_consensus_bundle_no_ood(
    *,
    world_id: str,
    label: str,
    tag: str,
    charts: list[LocalChart],
    body_reliability_weights: dict[str, float] | None,
    min_agreement: float,
    gt_chart: LocalChart,
    state_dist: np.ndarray,
    max_raw_cal: float,
    max_raw_f1: float,
    n_perm_cal: int,
    base_seed: int,
) -> tuple[dict[str, Any], GhostGraph | None, GhostGraph | None, GhostGraph | None]:
    cg_res = extract_consensus_ghost(
        world_id=world_id,
        charts=charts,
        min_agreement=min_agreement,
        mutual=MUTUAL_CONSENSUS,
        n_permutations=n_perm_cal,
        seed=base_seed,
        body_reliability_weights=body_reliability_weights,
    )
    if cg_res.ghost is None:
        return (
            {
                "available": False,
                "min_agreement": float(min_agreement),
                "reason": "consensus_ghost_returned_none",
            },
            None,
            None,
            None,
        )
    cg = cg_res.ghost
    cg_stats = _compute_undirected_graph_stats(cg, state_dist)
    cg_prf = evaluate_ghost_against_ground_truth(cg, gt_chart)
    cg_chart = _ghost_to_local_chart(cg, f"{label}_{tag}")
    cg_cal = calibrate_pair(
        cg_chart, gt_chart, n_permutations=n_perm_cal, seed=base_seed + 10
    )

    null_dp = make_rewired_null_ghost(
        cg, seed=base_seed + 100, mode="degree_preserving", n_swaps_factor=10
    )
    null_er = make_rewired_null_ghost(
        cg, seed=base_seed + 101, mode="erdos_renyi", n_swaps_factor=10
    )
    null_dp_cal = calibrate_pair(
        _ghost_to_local_chart(null_dp, "null_dp"),
        gt_chart,
        n_permutations=n_perm_cal,
        seed=base_seed + 20,
    )
    null_er_cal = calibrate_pair(
        _ghost_to_local_chart(null_er, "null_er"),
        gt_chart,
        n_permutations=n_perm_cal,
        seed=base_seed + 30,
    )
    null_dp_f1 = float(evaluate_ghost_against_ground_truth(null_dp, gt_chart)["f1"])
    null_er_f1 = float(evaluate_ghost_against_ground_truth(null_er, gt_chart)["f1"])
    max_null_cal = max(
        float(null_dp_cal.calibrated_score), float(null_er_cal.calibrated_score)
    )
    max_null_f1 = max(null_dp_f1, null_er_f1)

    bundle = {
        "available": True,
        "min_agreement": float(min_agreement),
        "gt_cal": float(cg_cal.calibrated_score),
        "gt_f1": float(cg_prf["f1"]),
        "precision": float(cg_prf["precision"]),
        "recall": float(cg_prf["recall"]),
        "stats": cg_stats,
        "rewired_nulls": {
            "degree_preserving": {
                "gt_cal": float(null_dp_cal.calibrated_score),
                "gt_f1": null_dp_f1,
            },
            "erdos_renyi": {
                "gt_cal": float(null_er_cal.calibrated_score),
                "gt_f1": null_er_f1,
            },
            "max_null_cal": float(max_null_cal),
            "max_null_f1": float(max_null_f1),
        },
        "beats_max_raw_cal": bool(float(cg_cal.calibrated_score) > max_raw_cal),
        "beats_max_null_cal": bool(float(cg_cal.calibrated_score) > max_null_cal),
        "beats_max_raw_f1": bool(float(cg_prf["f1"]) > max_raw_f1),
        "beats_max_null_f1": bool(float(cg_prf["f1"]) > max_null_f1),
    }
    return bundle, cg, null_dp, null_er


def _train_or_resume_world(
    spec: WorldSpec,
    *,
    quick: bool,
    split_sizes: Mapping[str, int],
    body_epochs: int,
    n_perm_cal: int,
    runtime_cfg: RuntimePrecisionConfig,
    checkpoint_dir: Path,
    resume: bool,
) -> tuple[dict[str, Any], bool]:
    """Train 3 heterogeneous Group bodies + extract Consensus Ghosts, or restore checkpoint."""
    ckpt_world_dir = checkpoint_dir / spec.key
    expected_sig = compute_world_config_signature(
        spec,
        quick=quick,
        use_bf16=runtime_cfg.use_bf16,
        split_sizes=split_sizes,
        body_epochs=body_epochs,
        n_perm_cal=n_perm_cal,
    )

    if resume:
        loaded = _try_load_world_checkpoint(ckpt_world_dir, expected_sig, spec.key)
        if loaded is not None:
            print(
                f"[exp15] [RESUME] Restored {spec.key} from {ckpt_world_dir}",
                flush=True,
            )
            return loaded, True

    t0_w = time.perf_counter()
    w_idx = spec.spec_index
    label = spec.key
    params = spec.params

    print(
        f"[exp15] Training world {label} (role={spec.role}, family={params.group_family}, "
        f"n={params.order_n}, step={params.extra_rot_step}, seq={params.seq_len}, "
        f"seed={params.world_seed})...",
        flush=True,
    )
    world = FiniteGroupWorld(params)
    n_classes = int(world.n_total_states)
    actual_split_sizes = dict(split_sizes)
    actual_split_sizes["ghost"] = min(int(split_sizes["ghost"]), n_classes)

    splits = world.sample_disjoint_splits(
        actual_split_sizes, seed=42 + 500 + w_idx * 100
    )
    assert_disjoint_anchor_sets(splits)
    overlap = world.compute_string_overlap_rate(splits)

    ghost_anchors = splits["ghost"]
    atlas_v1_audit = _audit_transition_records_atlas_v1(world, ghost_anchors)

    state_dist = world.get_state_distance_matrix(ghost_anchors)
    gt_chart = world.ground_truth_chart(ghost_anchors, k=KNN_K)
    gt_ghost = _chart_to_ghost_graph(world.world_id, gt_chart)
    gt_stats = _compute_undirected_graph_stats(gt_ghost, state_dist)

    ham_chart = world.surface_hamming_baseline_chart(ghost_anchors, k=KNN_K)
    ham_cal = calibrate_pair(
        ham_chart, gt_chart, n_permutations=n_perm_cal, seed=600 + w_idx
    )
    ham_prf = evaluate_chart_against_ground_truth(ham_chart, gt_chart)

    train_views = world.render_views(splits["train"])
    probe_views = world.render_views(splits["probe_train"])
    eval_views = world.render_views(splits["eval"])
    ghost_views = world.render_views(ghost_anchors)

    train_y = world.render_targets(splits["train"])["group_element"]
    probe_y = world.render_targets(splits["probe_train"])["group_element"]
    eval_y = world.render_targets(splits["eval"])["group_element"]

    raw_scores: dict[str, Any] = {
        "tokens_hamming": {
            "calibrated_alignment": float(ham_cal.calibrated_score),
            "f1": float(ham_prf["f1"]),
        }
    }
    for rv_offset, (rv_name, rv_mat) in enumerate(
        (
            (
                "onehot_seq",
                ghost_views["onehot_seq"].data.reshape(ghost_anchors.n_anchors, -1),
            ),
            (
                "pair_grid",
                ghost_views["pair_grid"].data.reshape(ghost_anchors.n_anchors, -1),
            ),
        )
    ):
        rv_bundle = EmbeddingBundle(
            body_id=f"raw_{rv_name}",
            layer_name="raw",
            anchor_ids=ghost_anchors.anchor_ids,
            embeddings=np.asarray(rv_mat, dtype=np.float32),
        )
        rv_chart = build_local_chart(rv_bundle, k=KNN_K, metric=METRIC)
        rv_cal = calibrate_pair(
            rv_chart,
            gt_chart,
            n_permutations=n_perm_cal,
            seed=620 + w_idx * 10 + rv_offset,
        )
        rv_prf = evaluate_chart_against_ground_truth(rv_chart, gt_chart)
        raw_scores[rv_name] = {
            "calibrated_alignment": float(rv_cal.calibrated_score),
            "f1": float(rv_prf["f1"]),
        }
    max_raw_cal = max(float(v["calibrated_alignment"]) for v in raw_scores.values())
    max_raw_f1 = max(float(v["f1"]) for v in raw_scores.values())

    body_defs = [
        (
            "transformer",
            "tokens",
            GroupTransformerBody(
                body_id=f"{label}_transformer",
                vocab_size=params.vocab_size,
                seq_len=params.seq_len,
                num_layers=TRANSFORMER_NUM_LAYERS,
                d_model=TRANSFORMER_D_MODEL,
                nhead=TRANSFORMER_NHEAD,
                dim_feedforward=TRANSFORMER_DIM_FEEDFORWARD,
                latent_dim=SHARED_LATENT_DIM,
                n_classes=n_classes,
                dropout=BODY_DROPOUTS["transformer"],
                init_seed=1000 + w_idx,
            ),
            GroupTransformerBody(
                body_id=f"{label}_transformer_rand",
                vocab_size=params.vocab_size,
                seq_len=params.seq_len,
                num_layers=TRANSFORMER_NUM_LAYERS,
                d_model=TRANSFORMER_D_MODEL,
                nhead=TRANSFORMER_NHEAD,
                dim_feedforward=TRANSFORMER_DIM_FEEDFORWARD,
                latent_dim=SHARED_LATENT_DIM,
                n_classes=n_classes,
                dropout=BODY_DROPOUTS["transformer"],
                init_seed=1000 + w_idx,
            ),
            BODY_LRS["transformer"],
        ),
        (
            "gru",
            "onehot_seq",
            GroupGRUBody(
                body_id=f"{label}_gru",
                input_dim=params.vocab_size,
                seq_len=params.seq_len,
                hidden_size=GRU_HIDDEN_SIZE,
                latent_dim=SHARED_LATENT_DIM,
                n_classes=n_classes,
                dropout=BODY_DROPOUTS["gru"],
                init_seed=2000 + w_idx,
            ),
            GroupGRUBody(
                body_id=f"{label}_gru_rand",
                input_dim=params.vocab_size,
                seq_len=params.seq_len,
                hidden_size=GRU_HIDDEN_SIZE,
                latent_dim=SHARED_LATENT_DIM,
                n_classes=n_classes,
                dropout=BODY_DROPOUTS["gru"],
                init_seed=2000 + w_idx,
            ),
            BODY_LRS["gru"],
        ),
        (
            "pair_cnn",
            "pair_grid",
            GroupPairCNNBody(
                body_id=f"{label}_pair_cnn",
                in_channels=params.vocab_size + 3,
                seq_len=params.seq_len,
                channels=PAIR_CNN_CHANNELS,
                readout_channels=PAIR_CNN_READOUT_CHANNELS,
                readout_hidden_dim=PAIR_CNN_READOUT_HIDDEN_DIM,
                latent_dim=SHARED_LATENT_DIM,
                n_classes=n_classes,
                dropout=BODY_DROPOUTS["pair_cnn"],
                init_seed=3000 + w_idx,
            ),
            GroupPairCNNBody(
                body_id=f"{label}_pair_cnn_rand",
                in_channels=params.vocab_size + 3,
                seq_len=params.seq_len,
                channels=PAIR_CNN_CHANNELS,
                readout_channels=PAIR_CNN_READOUT_CHANNELS,
                readout_hidden_dim=PAIR_CNN_READOUT_HIDDEN_DIM,
                latent_dim=SHARED_LATENT_DIM,
                n_classes=n_classes,
                dropout=BODY_DROPOUTS["pair_cnn"],
                init_seed=3000 + w_idx,
            ),
            BODY_LRS["pair_cnn"],
        ),
    ]

    trained_bodies: dict[str, Any] = {}
    body_reports: dict[str, Any] = {}
    body_layer_charts: dict[str, dict[str, LocalChart]] = {}
    latent_charts: list[LocalChart] = []

    for b_idx, (b_name, v_name, body, rand_body, lr_val) in enumerate(body_defs):
        t0_b = time.perf_counter()
        train_rep = body.fit(
            train_views[v_name],
            train_y,
            seed=1100 + w_idx * 10 + b_idx,
            epochs=body_epochs,
            batch_size=BODY_BATCH_SIZE,
            lr=lr_val,
            betas=BODY_BETAS,
            eps=BODY_EPS,
            weight_decay=BODY_WEIGHT_DECAY,
            grad_clip=BODY_GRAD_CLIP,
            warmup_epochs=BODY_WARMUP_EPOCHS,
            runtime_config=runtime_cfg,
        )
        elapsed_b = float(time.perf_counter() - t0_b)
        trained_bodies[b_name] = body

        eval_preds = body.predict(eval_views[v_name], runtime_config=runtime_cfg)
        eval_acc = float(compute_classification_metrics(eval_y, eval_preds)["accuracy"])
        rand_preds = rand_body.predict(eval_views[v_name], runtime_config=runtime_cfg)
        rand_acc = float(compute_classification_metrics(eval_y, rand_preds)["accuracy"])

        z_pr_tr = body.extract_embeddings(
            probe_views[v_name], ["latent"], runtime_config=runtime_cfg
        )["latent"].embeddings
        z_ev_tr = body.extract_embeddings(
            eval_views[v_name], ["latent"], runtime_config=runtime_cfg
        )["latent"].embeddings
        z_pr_rd = rand_body.extract_embeddings(
            probe_views[v_name], ["latent"], runtime_config=runtime_cfg
        )["latent"].embeddings
        z_ev_rd = rand_body.extract_embeddings(
            eval_views[v_name], ["latent"], runtime_config=runtime_cfg
        )["latent"].embeddings

        probe_tr = evaluate_frozen_classification_probe(
            z_pr_tr, probe_y, z_ev_tr, eval_y, num_classes=n_classes, ridge_alpha=1e-2
        )
        probe_rd = evaluate_frozen_classification_probe(
            z_pr_rd, probe_y, z_ev_rd, eval_y, num_classes=n_classes, ridge_alpha=1e-2
        )

        ghost_bundles = body.extract_embeddings(
            ghost_views[v_name], body.available_layers, runtime_config=runtime_cfg
        )
        health = check_representation_health(ghost_bundles["latent"])
        l_charts: dict[str, LocalChart] = {}
        l_scan: dict[str, Any] = {}
        for l_idx, lname in enumerate(body.available_layers):
            ch = build_local_chart(ghost_bundles[lname], k=KNN_K, metric=METRIC)
            l_charts[lname] = ch
            cal_l = calibrate_pair(
                ch,
                gt_chart,
                n_permutations=n_perm_cal,
                seed=800 + w_idx * 100 + b_idx * 10 + l_idx,
            )
            prf_l = evaluate_chart_against_ground_truth(ch, gt_chart)
            l_scan[lname] = {
                "calibrated_alignment": float(cal_l.calibrated_score),
                "f1": float(prf_l["f1"]),
            }
        body_layer_charts[body.body_id] = l_charts
        latent_charts.append(l_charts["latent"])

        body_spec_hp = dict(body.spec().hyperparams)
        body_reports[b_name] = {
            "body_id": body.body_id,
            "view_name": v_name,
            "parameter_count": int(body_spec_hp["parameter_count"]),
            "body_hyperparams": body_spec_hp,
            "epochs": int(body_epochs),
            "elapsed_sec": elapsed_b,
            "hyperparams": train_rep["hyperparams"],
            "init_weight_l2_norm": float(train_rep["init_weight_l2_norm"]),
            "final_weight_l2_norm": float(train_rep["final_weight_l2_norm"]),
            "final_train_epoch_loss": float(train_rep["final_train_epoch_loss"]),
            "train_acc": float(train_rep["train_metrics"]["accuracy"]),
            "eval_acc": eval_acc,
            "random_eval_acc": rand_acc,
            "oracle_gt_random_direct": bool(eval_acc > rand_acc),
            "probe_acc": float(probe_tr.accuracy),
            "random_probe_acc": float(probe_rd.accuracy),
            "oracle_gt_random_probe": bool(
                float(probe_tr.accuracy) > float(probe_rd.accuracy)
            ),
            "latent_health": {
                "effective_rank": float(health.effective_rank),
                "is_collapsed": bool(health.is_collapsed),
            },
            "layer_gt_scan": l_scan,
        }
        print(
            f"  [{label}/{b_name:11s}] train={train_rep['train_metrics']['accuracy']:.3f} "
            f"eval={eval_acc:.3f} (rand={rand_acc:.3f}) probe={probe_tr.accuracy:.3f} "
            f"(rand={probe_rd.accuracy:.3f}) erank={health.effective_rank:.1f} "
            f"collapsed={health.is_collapsed} ({elapsed_b:.1f}s)",
            flush=True,
        )

    # Unsupervised layer selection
    selection = select_best_ghost_layers(
        body_layer_charts, n_permutations=n_perm_cal, seed=900 + w_idx
    )
    selected_charts = [
        body_layer_charts[bid][lname]
        for bid, lname in selection.selected_layers.items()
    ]

    cg_060, cg_060_graph, null_dp_060, null_er_060 = _extract_consensus_bundle_no_ood(
        world_id=world.world_id,
        label=label,
        tag="consensus_060",
        charts=selected_charts,
        body_reliability_weights=selection.body_reliability_weights,
        min_agreement=MIN_AGREEMENT_PRIMARY,
        gt_chart=gt_chart,
        state_dist=state_dist,
        max_raw_cal=max_raw_cal,
        max_raw_f1=max_raw_f1,
        n_perm_cal=n_perm_cal,
        base_seed=10000 + w_idx * 1000,
    )
    if cg_060_graph is None or null_dp_060 is None or null_er_060 is None:
        raise RuntimeError(
            f"Primary Consensus Ghost (@0.60) returned None for world {label}."
        )

    cg_066, _, _, _ = _extract_consensus_bundle_no_ood(
        world_id=world.world_id,
        label=label,
        tag="consensus_066",
        charts=selected_charts,
        body_reliability_weights=selection.body_reliability_weights,
        min_agreement=MIN_AGREEMENT_SENSITIVITY,
        gt_chart=gt_chart,
        state_dist=state_dist,
        max_raw_cal=max_raw_cal,
        max_raw_f1=max_raw_f1,
        n_perm_cal=n_perm_cal,
        base_seed=20000 + w_idx * 1000,
    )

    cg_latent_ref, _, _, _ = _extract_consensus_bundle_no_ood(
        world_id=world.world_id,
        label=label,
        tag="diag_latent_060",
        charts=latent_charts,
        body_reliability_weights=None,
        min_agreement=MIN_AGREEMENT_PRIMARY,
        gt_chart=gt_chart,
        state_dist=state_dist,
        max_raw_cal=max_raw_cal,
        max_raw_f1=max_raw_f1,
        n_perm_cal=n_perm_cal,
        base_seed=30000 + w_idx * 1000,
    )

    elapsed_w = float(time.perf_counter() - t0_w)
    st60 = cg_060["stats"]
    print(
        f"  [{label}/SEL@0.60] layers={dict(selection.selected_layers)} "
        f"cal={cg_060['gt_cal']:.3f} f1={cg_060['gt_f1']:.3f} "
        f"LCC={st60['lcc_ratio']:.3f} iso={st60['isolated_ratio']:.3f} "
        f"d0={st60['d0_share']:.3f} ({elapsed_w:.1f}s)",
        flush=True,
    )

    world_ckpt_payload: dict[str, Any] = {
        "ckpt_schema_version": WORLD_CKPT_SCHEMA_VERSION,
        "config_signature": expected_sig,
        "world_key": label,
        "world_id": world.world_id,
        "role": spec.role,
        "is_diameter_ladder": bool(spec.is_diameter_ladder),
        "is_solvability_contrast": bool(spec.is_solvability_contrast),
        "spec_index": int(w_idx),
        "params": params.to_dict(),
        "split_sizes": actual_split_sizes,
        "n_total_states": int(n_classes),
        "diameter": int(world.diameter),
        "string_overlap_rate": float(overlap),
        "world_elapsed_sec": elapsed_w,
        "atlas_v1_transition_audit": atlas_v1_audit,
        "gt_reference_k10": {"stats": gt_stats},
        "bodies": body_reports,
        "raw_3_views": raw_scores,
        "max_raw_cal": float(max_raw_cal),
        "max_raw_f1": float(max_raw_f1),
        "layer_selection": selection.to_dict(),
        "selected_layers": dict(selection.selected_layers),
        "consensus_060": cg_060,
        "consensus_066": cg_066,
        "diagnostic_latent_only_060": cg_latent_ref,
        "consensus_060_graph": _serialize_ghost_graph(cg_060_graph),
        "gt_ghost_graph": _serialize_ghost_graph(gt_ghost),
        "null_dp_graph": _serialize_ghost_graph(null_dp_060),
        "null_er_graph": _serialize_ghost_graph(null_er_060),
    }

    # Atomic save: 3 safetensors first, then world_result.json commit marker
    ckpt_world_dir.mkdir(parents=True, exist_ok=True)
    for b_name in ("transformer", "gru", "pair_cnn"):
        _atomic_save_body_safetensors(
            trained_bodies[b_name], ckpt_world_dir / f"{b_name}.safetensors"
        )
    _atomic_write_json(ckpt_world_dir / "world_result.json", world_ckpt_payload)

    return world_ckpt_payload, False


def _verify_transitions_exact(world: FiniteGroupWorld, trans: dict[str, Any]) -> bool:
    st = trans["state_t"]
    act = trans["action"]
    sn = trans["state_next"]
    if st.shape[0] == 0:
        return False
    expected = world.mul_table[st, act]
    return bool(np.array_equal(expected, sn))


def _verify_executor_safetensors_roundtrip(
    executor: ActionTypedSheafExecutor,
    init_states: np.ndarray,
    actions: np.ndarray,
) -> float:
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "executor.safetensors"
        save_executor_safetensors(executor, path)
        reloaded = load_executor_safetensors(path)
        n_sub = min(16, int(actions.shape[0]))
        r1 = executor.predict_mode1_from_actions(init_states[:n_sub], actions[:n_sub])
        r2 = reloaded.predict_mode1_from_actions(init_states[:n_sub], actions[:n_sub])
        diff = float(torch.max(torch.abs(r1.final_states - r2.final_states)).item())
        if not math.isfinite(diff):
            raise RuntimeError("Non-finite executor safetensors roundtrip difference.")
        return diff


def _run_section4_track_g(
    detector_5w: TwoAxisOODDetector,
) -> dict[str, Any]:
    """Run Track G Mode 1 & commutator separation across 6 group families + isomorphism & CPU latency."""
    print(
        "[exp15] Section 4: Track G Mode 1, commutator separation & undirected isomorphism...",
        flush=True,
    )
    specs: list[tuple[str, FiniteGroupParams, int, int, bool]] = [
        (
            "dihedral_n80_std",
            FiniteGroupParams(
                group_family="dihedral",
                order_n=80,
                seq_len=44,
                world_seed=42,
                pool_size=1200,
                ensure_transition_cover=True,
            ),
            700,
            250,
            True,
        ),
        (
            "dihedral_n80_jump3",
            FiniteGroupParams(
                group_family="dihedral",
                order_n=80,
                extra_rot_step=3,
                seq_len=16,
                world_seed=42,
                pool_size=1200,
                ensure_transition_cover=True,
            ),
            700,
            250,
            True,
        ),
        (
            "abelian_prism_n80_std",
            FiniteGroupParams(
                group_family="dihedral_abelian_prism",
                order_n=80,
                seq_len=44,
                world_seed=42,
                pool_size=1200,
                ensure_transition_cover=True,
            ),
            700,
            250,
            False,
        ),
        (
            "symmetric_s4",
            FiniteGroupParams(
                group_family="symmetric_s4",
                seq_len=16,
                world_seed=42,
                pool_size=600,
                ensure_transition_cover=True,
            ),
            200,
            200,
            True,
        ),
        (
            "symmetric_s5",
            FiniteGroupParams(
                group_family="symmetric_s5",
                seq_len=16,
                world_seed=42,
                pool_size=1000,
                ensure_transition_cover=True,
            ),
            500,
            250,
            True,
        ),
        (
            "s4_x_z7",
            FiniteGroupParams(
                group_family="symmetric_s4_cyclic",
                cyclic_order=7,
                seq_len=16,
                world_seed=42,
                pool_size=1400,
                ensure_transition_cover=True,
            ),
            900,
            250,
            True,
        ),
    ]

    families: dict[str, Any] = {}
    cpu_rt_cfg = RuntimePrecisionConfig(
        device="cpu", use_bf16=False, deterministic=False, seed=42
    )
    iso_worlds: dict[str, FiniteGroupWorld] = {}

    for idx, (label, params, ghost_sz, eval_sz, is_non_abelian) in enumerate(specs):
        t0 = time.perf_counter()
        world = FiniteGroupWorld(params)
        if label in ("dihedral_n80_std", "abelian_prism_n80_std"):
            iso_worlds[label] = world

        splits = world.sample_disjoint_splits(
            {
                "ghost_pool": ghost_sz,
                "train": 100,
                "probe_train": 100,
                "eval": eval_sz,
            },
            seed=42 + 200 * idx,
        )
        assert_disjoint_anchor_sets(splits)
        overlap = world.compute_string_overlap_rate(splits)

        trans_dict = world.render_transitions(splits["ghost_pool"])
        if not _verify_transitions_exact(world, trans_dict):
            raise RuntimeError(f"Transition verification failed for Track G {label}.")
        unique_trans = trans_dict["unique_transitions"]
        total_possible_edges = int(world.n_total_states * world.n_generators)
        edge_cov = float(unique_trans.shape[0] / max(total_possible_edges, 1))

        d = int(world.n_total_states)
        sheaf = build_action_typed_transition_sheaf(
            world.world_id,
            np.arange(d, dtype=np.int64),
            unique_trans,
            trans_dict["action_labels"],
            stalk_dim=d,
            transport_kind="householder",
            n_householder=d,
            seed=42,
        )
        sh_deg = make_rewired_null_sheaf(sheaf, mode="degree_preserving", seed=43)
        sh_er = make_rewired_null_sheaf(sheaf, mode="erdos_renyi", seed=44)

        cfg_hh = ActionTransportConfig(stalk_dim=d, transport_mode="householder")
        cfg_sc = ActionTransportConfig(stalk_dim=d, transport_mode="scalar_diffusion")
        executors = {
            "matched": ActionTypedSheafExecutor(sheaf, config=cfg_hh, seed=42),
            "scalar_diffusion": ActionTypedSheafExecutor(sheaf, config=cfg_sc, seed=42),
            "rewired_deg": ActionTypedSheafExecutor(sh_deg, config=cfg_hh, seed=42),
            "rewired_er": ActionTypedSheafExecutor(sh_er, config=cfg_hh, seed=42),
        }

        eval_toks = world.get_tokens(splits["eval"])
        eval_actions = np.where(eval_toks == 0, -1, eval_toks - 1).astype(np.int64)
        eval_init = np.zeros(eval_toks.shape[0], dtype=np.int64)
        y_eval = world.render_targets(splits["eval"])["group_element"]
        n_total_steps = int(np.sum(eval_actions >= 0))

        accs: dict[str, float] = {}
        comm_norms: dict[str, float] = {}
        matched_cpu_ms = 0.0
        for cname, ex in executors.items():
            t_inf0 = time.perf_counter()
            res = ex.predict_mode1_from_actions(eval_init, eval_actions)
            t_inf_ms = float((time.perf_counter() - t_inf0) * 1000.0)
            if cname == "matched":
                matched_cpu_ms = t_inf_ms
            preds = res.predicted_anchor_indices.detach().cpu().numpy().astype(np.int64)
            accs[cname] = float(np.mean(preds == y_eval))
            comm_norms[cname] = float(ex.commutator_norm)

        # Neural CPU inference latency baseline (GroupTransformerBody on identical eval split)
        eval_views = world.render_views(splits["eval"])
        ref_tf = GroupTransformerBody(
            body_id=f"latency_ref_{label}",
            vocab_size=params.vocab_size,
            seq_len=params.seq_len,
            num_layers=TRANSFORMER_NUM_LAYERS,
            d_model=TRANSFORMER_D_MODEL,
            nhead=TRANSFORMER_NHEAD,
            dim_feedforward=TRANSFORMER_DIM_FEEDFORWARD,
            latent_dim=SHARED_LATENT_DIM,
            n_classes=d,
            dropout=BODY_DROPOUTS["transformer"],
            init_seed=7000 + idx,
        )
        t_nn0 = time.perf_counter()
        _ = ref_tf.predict(eval_views["tokens"], runtime_config=cpu_rt_cfg)
        neural_cpu_ms = float((time.perf_counter() - t_nn0) * 1000.0)

        mode1_ms_per_step = float(matched_cpu_ms / max(n_total_steps, 1))
        neural_ms_per_step = float(neural_cpu_ms / max(n_total_steps, 1))
        latency_ratio_vs_neural = float(
            mode1_ms_per_step / max(neural_ms_per_step, 1e-12)
        )

        rt_diff = _verify_executor_safetensors_roundtrip(
            executors["matched"], eval_init, eval_actions
        )
        elapsed = float(time.perf_counter() - t0)
        sheaf_comm = float(sheaf.commutator_norm())

        families[label] = {
            "world_id": world.world_id,
            "n_total_states": int(world.n_total_states),
            "n_generators": int(world.n_generators),
            "stalk_dim": int(d),
            "is_non_abelian": bool(is_non_abelian),
            "min_transition_cover_size": int(world.min_transition_cover_size),
            "ghost_pool_size": int(ghost_sz),
            "eval_size": int(eval_sz),
            "string_overlap_rate": float(overlap),
            "n_unique_transitions": int(unique_trans.shape[0]),
            "total_possible_transitions": int(total_possible_edges),
            "transition_edge_coverage": float(edge_cov),
            "mode1_matched": float(accs["matched"]),
            "mode1_scalar": float(accs["scalar_diffusion"]),
            "mode1_rewired_deg": float(accs["rewired_deg"]),
            "mode1_rewired_er": float(accs["rewired_er"]),
            "delta_vs_scalar": float(accs["matched"] - accs["scalar_diffusion"]),
            "commutator_norm": float(sheaf_comm),
            "executor_commutator_norms": comm_norms,
            "safetensors_roundtrip_max_abs_diff": float(rt_diff),
            "cpu_latency": {
                "n_eval_sequences": int(eval_toks.shape[0]),
                "n_total_action_steps": int(n_total_steps),
                "mode1_total_ms": matched_cpu_ms,
                "mode1_ms_per_step": mode1_ms_per_step,
                "neural_transformer_total_ms": neural_cpu_ms,
                "neural_transformer_ms_per_step": neural_ms_per_step,
                "mode1_vs_neural_latency_ratio": latency_ratio_vs_neural,
            },
            "elapsed_sec": elapsed,
        }
        print(
            f"  [TrackG/{label:22s}] cov={edge_cov:.3f} ovl={overlap:.3f} "
            f"matched={accs['matched']:.3f} scalar={accs['scalar_diffusion']:.3f} "
            f"deg={accs['rewired_deg']:.3f} er={accs['rewired_er']:.3f} "
            f"comm={sheaf_comm:.3e} rt={rt_diff:.1e} "
            f"lat={mode1_ms_per_step:.4f}ms/step (vs_nn={latency_ratio_vs_neural:.2f}x)",
            flush=True,
        )

    # Undirected Cayley Isomorphism Control: dihedral_n80_std vs abelian_prism_n80_std
    w_dih = iso_worlds["dihedral_n80_std"]
    w_ab = iso_worlds["abelian_prism_n80_std"]
    dist_mat_identical = bool(
        np.array_equal(w_dih._pool.dist_matrix, w_ab._pool.dist_matrix)
    )
    sp_dih = w_dih.sample_disjoint_splits({"ghost": 160}, seed=4242)
    sp_ab = w_ab.sample_disjoint_splits({"ghost": 160}, seed=4242)
    gt_dih = _chart_to_ghost_graph(
        w_dih.world_id, w_dih.ground_truth_chart(sp_dih["ghost"], k=KNN_K)
    )
    gt_ab = _chart_to_ghost_graph(
        w_ab.world_id, w_ab.ground_truth_chart(sp_ab["ghost"], k=KNN_K)
    )
    a1_dih = detector_5w.score_axis1(gt_dih)
    a1_ab = detector_5w.score_axis1(gt_ab)
    gt_axis1_ood_diff = float(
        max(
            abs(float(a1_dih.atlas_ood_ratio) - float(a1_ab.atlas_ood_ratio)),
            abs(
                float(a1_dih.local_block_ood_ratio)
                - float(a1_ab.local_block_ood_ratio)
            ),
            abs(
                float(a1_dih.geodesic_block_ood_ratio or 0.0)
                - float(a1_ab.geodesic_block_ood_ratio or 0.0)
            ),
        )
    )
    comm_dih = float(families["dihedral_n80_std"]["commutator_norm"])
    comm_ab = float(families["abelian_prism_n80_std"]["commutator_norm"])
    comm_ratio = float(comm_dih / max(comm_ab, 1e-18))

    undirected_iso_control = {
        "dihedral_label": "dihedral_n80_std",
        "abelian_label": "abelian_prism_n80_std",
        "cayley_dist_matrix_identical": dist_mat_identical,
        "dihedral_gt_axis1_ood_ratio": float(a1_dih.atlas_ood_ratio),
        "abelian_gt_axis1_ood_ratio": float(a1_ab.atlas_ood_ratio),
        "gt_axis1_ood_diff": gt_axis1_ood_diff,
        "dihedral_commutator_norm": comm_dih,
        "abelian_commutator_norm": comm_ab,
        "commutator_norm_ratio": comm_ratio,
    }
    print(
        f"  [TrackG/Isomorphism] dist_identical={dist_mat_identical} "
        f"gt_axis1_diff={gt_axis1_ood_diff:.3e} "
        f"comm_dih={comm_dih:.4f} vs comm_ab={comm_ab:.3e} (ratio={comm_ratio:.2e})",
        flush=True,
    )

    return {
        "families": families,
        "undirected_isomorphism_control": undirected_iso_control,
    }


def _run_section5_track_a(
    *,
    quick: bool,
    runtime_cfg: RuntimePrecisionConfig,
) -> dict[str, Any]:
    """Track A Phase U-3.5 official spec (anchored_harmonic) on d80_j3_s42."""
    print(
        "[exp15] Section 5: Track A anchored_harmonic compatibility on d80_j3_s42...",
        flush=True,
    )
    t0 = time.perf_counter()
    pool_size = QUICK_POOL_SIZE if quick else 3600
    params = FiniteGroupParams(
        group_family="dihedral",
        order_n=80,
        extra_rot_step=3,
        seq_len=16,
        world_seed=42,
        pool_size=pool_size,
    )
    world = FiniteGroupWorld(params)
    split_cfg = (
        {"ghost": 80, "train": 640, "probe_train": 160, "eval": 160}
        if quick
        else {"ghost": 160, "train": 2400, "probe_train": 320, "eval": 400}
    )
    splits = world.sample_disjoint_splits(split_cfg, seed=42 + 900)
    assert_disjoint_anchor_sets(splits)

    tok_tr = world.get_tokens(splits["train"])
    tok_pr = world.get_tokens(splits["probe_train"])
    tok_ev = world.get_tokens(splits["eval"])
    y_tr = world.render_targets(splits["train"])["group_element"]
    y_pr = world.render_targets(splits["probe_train"])["group_element"]
    y_ev = world.render_targets(splits["eval"])["group_element"]
    n_classes = int(world.n_total_states)

    seed_runtime(42 + 1234)
    rt = resolve_runtime(runtime_cfg)

    adapter = SequenceInputAdapter(
        vocab_size=params.vocab_size,
        d_model=64,
        max_seq_len=params.seq_len,
        seed=42,
    ).to(rt.device)
    backbone_cfg = CanonicalBackboneConfig(
        d_model=64,
        nhead=4,
        dim_feedforward=192,
        n_blocks=3,
        latent_dim=32,
        n_loops=1,
        activation="gelu",
        base_init_scale=0.1,
    )
    lora_cfg = FixedBasisLoRAConfig(
        backbone_config=backbone_cfg,
        rank=32,
        alpha=32.0,
        backbone_seed=0,
        basis_seed=100,
        use_lora_bias=False,
    )
    trunk = FixedBasisLoRATrunk(lora_cfg).to(rt.device)
    head = build_frozen_anchored_output_head(
        latent_dim=32,
        output_dim=n_classes,
        seed=TRACK_A_ANCHORED_HEAD_SEED,
        task_type="classification",
        use_target_norm=False,
        scale=2.0,
        basis="harmonic",
    ).to(rt.device)

    x_tr_t = torch.from_numpy(tok_tr.astype(np.int64)).to(rt.device)
    x_pr_t = torch.from_numpy(tok_pr.astype(np.int64)).to(rt.device)
    x_ev_t = torch.from_numpy(tok_ev.astype(np.int64)).to(rt.device)
    y_tr_t = torch.from_numpy(y_tr.astype(np.int64)).to(rt.device)

    def _eval_track_a() -> tuple[float, float, dict[str, Any]]:
        trunk.eval()
        with torch.no_grad():
            z_pr = trunk(adapter(x_pr_t))
            z_ev = trunk(adapter(x_ev_t))
            logits_ev = head(z_ev)
            preds_ev = (
                torch.argmax(logits_ev.float(), dim=-1).cpu().numpy().astype(np.int64)
            )
            direct_acc = float(np.mean(preds_ev == y_ev))
            z_pr_np = z_pr.detach().cpu().numpy().astype(np.float32)
            z_ev_np = z_ev.detach().cpu().numpy().astype(np.float32)
        probe_res = evaluate_frozen_classification_probe(
            z_pr_np, y_pr, z_ev_np, y_ev, num_classes=n_classes, ridge_alpha=1e-2
        )
        health = check_representation_health(
            EmbeddingBundle(
                body_id="track_a_harmonic",
                layer_name="latent",
                anchor_ids=splits["eval"].anchor_ids,
                embeddings=z_ev_np,
            )
        )
        return direct_acc, float(probe_res.accuracy), health.to_dict()

    rand_direct, rand_probe, rand_health = _eval_track_a()

    trainable_params = [p for p in trunk.parameters() if p.requires_grad]
    init_lora_l2 = float(
        math.sqrt(
            sum(
                float(torch.sum(p.detach().double() ** 2).item())
                for p in trainable_params
            )
        )
    )
    opt = torch.optim.AdamW(
        trainable_params, lr=5e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4
    )
    epochs = TRACK_A_QUICK_EPOCHS if quick else TRACK_A_FULL_EPOCHS
    batch_size = 64
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=2.5e-4
    )
    np_rng = np.random.default_rng(42 + 1234)
    n_train = int(x_tr_t.shape[0])

    trunk.train()
    final_loss = 0.0
    for _ in range(epochs):
        perm = np_rng.permutation(n_train)
        ep_loss = 0.0
        for start in range(0, n_train, batch_size):
            idx_t = torch.from_numpy(perm[start : start + batch_size].astype(np.int64)).to(
                rt.device
            )
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                h_in = adapter(x_tr_t[idx_t])
            z = trunk(h_in)
            logits = head(z)
            loss = F.cross_entropy(logits.float(), y_tr_t[idx_t])
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError("Non-finite loss in Track A anchored_harmonic fit.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
            opt.step()
            ep_loss += float(loss.item()) * int(idx_t.shape[0])
        sched.step()
        final_loss = ep_loss / float(n_train)

    final_lora_l2 = float(
        math.sqrt(
            sum(
                float(torch.sum(p.detach().double() ** 2).item())
                for p in trainable_params
            )
        )
    )
    direct_acc, probe_acc, health_dict = _eval_track_a()
    elapsed = float(time.perf_counter() - t0)

    all_finite = bool(
        math.isfinite(final_loss)
        and math.isfinite(init_lora_l2)
        and math.isfinite(final_lora_l2)
        and math.isfinite(direct_acc)
        and math.isfinite(probe_acc)
        and math.isfinite(float(health_dict["effective_rank"]))
    )

    print(
        f"  [TrackA/d80_j3_s42] direct={direct_acc:.3f} (rand={rand_direct:.3f}) "
        f"probe={probe_acc:.3f} (rand={rand_probe:.3f}) lora_l2={final_lora_l2:.2f} "
        f"erank={health_dict['effective_rank']:.1f} collapsed={health_dict['is_collapsed']} "
        f"({elapsed:.1f}s)",
        flush=True,
    )

    return {
        "world_key": "d80_j3_s42",
        "world_id": world.world_id,
        "output_dim": int(n_classes),
        "latent_dim": 32,
        "basis": "harmonic",
        "scale": 2.0,
        "base_init_scale": 0.1,
        "rank": 32,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "hyperparams": {
            "optimizer": "AdamW",
            "lr": 5e-3,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 1e-4,
            "grad_clip": 5.0,
        },
        "final_train_loss": float(final_loss),
        "init_lora_l2_norm": float(init_lora_l2),
        "final_lora_l2_norm": float(final_lora_l2),
        "random_init": {
            "direct_acc": float(rand_direct),
            "probe_acc": float(rand_probe),
            "health": rand_health,
        },
        "trained": {
            "direct_acc": float(direct_acc),
            "probe_acc": float(probe_acc),
            "health": health_dict,
        },
        "direct_gt_random": bool(direct_acc > rand_direct),
        "probe_gt_random": bool(probe_acc > rand_probe),
        "all_values_finite": all_finite,
        "elapsed_sec": elapsed,
    }


def _strip_graphs_for_summary(ckpt_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Keep summary.json lean by stripping serialized GhostGraphs stored in checkpoints."""
    skip_keys = {
        "consensus_060_graph",
        "gt_ghost_graph",
        "null_dp_graph",
        "null_er_graph",
    }
    return {k: v for k, v in ckpt_payload.items() if k not in skip_keys}


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    quick = bool(args.quick)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = (
        Path(args.checkpoint_dir)
        if args.checkpoint_dir is not None
        else out_dir / "checkpoints"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    atlas_5w_json = Path(args.atlas_5w_json)
    exp11_summary_json = (
        Path(args.exp11_summary_json) if args.exp11_summary_json is not None else None
    )

    runtime_cfg = RuntimePrecisionConfig(
        device=args.device,
        use_bf16=bool(args.bf16),
        require_bf16_support=False,
        deterministic=False,
        seed=42,
    )
    resolved_rt = resolve_runtime(runtime_cfg)

    split_sizes = dict(QUICK_SPLIT_SIZES if quick else FULL_SPLIT_SIZES)
    body_epochs = QUICK_BODY_EPOCHS if quick else FULL_BODY_EPOCHS
    n_perm_cal = QUICK_N_PERM_CAL if quick else FULL_N_PERM_CAL
    n_null_rewires = QUICK_N_NULL_REWIRES if quick else FULL_N_NULL_REWIRES

    specs = build_world_specs(quick=quick)
    print(
        f"[exp15] Starting World #6 FiniteGroupWorld experiment: quick={quick} "
        f"n_worlds={len(specs)} device={resolved_rt.device} amp={resolved_rt.amp_enabled} "
        f"fallback={resolved_rt.fallback_reason} resume={bool(args.resume)}",
        flush=True,
    )

    # Optional read-only exp11 summary metadata (never errors if absent)
    exp11_ref_info: dict[str, Any] = {"present": False, "path": str(exp11_summary_json)}
    if exp11_summary_json is not None and exp11_summary_json.exists():
        try:
            e11_raw = json.loads(
                exp11_summary_json.read_text(encoding="utf-8"),
                parse_constant=_reject_json_constant,
            )
            exp11_ref_info = {
                "present": True,
                "path": str(exp11_summary_json),
                "schema_version": e11_raw.get("schema_version"),
                "quick_mode": e11_raw.get("quick_mode"),
            }
        except (OSError, ValueError):
            exp11_ref_info["present"] = False

    # ------------------------------------------------------------------
    # Phase 1: Load frozen 5W Atlas (read-only) with axis2_cauchy_scale=1.5
    # ------------------------------------------------------------------
    detector_5w, atlas_5w_audit = _load_5w_detector_copy(
        atlas_5w_json, n_null_rewires=n_null_rewires
    )
    print(
        f"[exp15] Loaded frozen 5W Atlas copy (atlas_size={detector_5w.atlas_size}, "
        f"axis1_drift={atlas_5w_audit['max_axis1_threshold_drift']:.3e})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Phase 2: Train or Resume all unique worlds (19 full / 7 quick)
    # ------------------------------------------------------------------
    world_records: dict[str, dict[str, Any]] = {}
    consensus_ghosts: dict[str, GhostGraph] = {}
    gt_ghosts: dict[str, GhostGraph] = {}
    null_dp_ghosts: dict[str, GhostGraph] = {}
    null_er_ghosts: dict[str, GhostGraph] = {}
    resumed_keys: list[str] = []
    trained_keys: list[str] = []

    for spec in specs:
        rec, was_resumed = _train_or_resume_world(
            spec,
            quick=quick,
            split_sizes=split_sizes,
            body_epochs=body_epochs,
            n_perm_cal=n_perm_cal,
            runtime_cfg=runtime_cfg,
            checkpoint_dir=checkpoint_dir,
            resume=bool(args.resume),
        )
        world_records[spec.key] = rec
        consensus_ghosts[spec.key] = _deserialize_ghost_graph(
            rec["consensus_060_graph"]
        )
        gt_ghosts[spec.key] = _deserialize_ghost_graph(rec["gt_ghost_graph"])
        null_dp_ghosts[spec.key] = _deserialize_ghost_graph(rec["null_dp_graph"])
        null_er_ghosts[spec.key] = _deserialize_ghost_graph(rec["null_er_graph"])
        if was_resumed:
            resumed_keys.append(spec.key)
        else:
            trained_keys.append(spec.key)

    # ------------------------------------------------------------------
    # Phase 3: Incremental 5W -> 6W Closure & Zero-Drift Verification
    # ------------------------------------------------------------------
    corpus_specs = [sp for sp in specs if sp.role == "corpus"]
    holdout_specs = [sp for sp in specs if sp.role == "holdout"]
    group_corpus_ghosts = [consensus_ghosts[sp.key] for sp in corpus_specs]

    detector_6w = TwoAxisOODDetector.from_dict(detector_5w.to_dict())
    detector_6w.add_cluster("group", group_corpus_ghosts)

    existing_5_drift_local: dict[str, float] = {}
    existing_5_drift_geo: dict[str, float] = {}
    for cname in EXISTING_5W_CLUSTERS:
        existing_5_drift_local[cname] = abs(
            float(detector_6w.per_cluster_thresholds[cname])
            - float(detector_5w.per_cluster_thresholds[cname])
        )
        existing_5_drift_geo[cname] = abs(
            float(detector_6w.geo_per_cluster_thresholds[cname])
            - float(detector_5w.geo_per_cluster_thresholds[cname])
        )
    max_existing_5_drift = max(
        max(existing_5_drift_local.values()),
        max(existing_5_drift_geo.values()),
    )
    if max_existing_5_drift != 0.0:
        raise RuntimeError(
            f"Non-zero threshold drift on existing 5 clusters after add_cluster('group'): "
            f"{max_existing_5_drift:.3e}"
        )

    ood_6w_path = out_dir / OOD_6W_FILENAME
    _atomic_write_text(ood_6w_path, detector_6w.to_json())
    reloaded_6w = TwoAxisOODDetector.from_json(ood_6w_path.read_text(encoding="utf-8"))
    roundtrip_dict_diff = _nested_max_abs_diff(
        detector_6w.to_dict(), reloaded_6w.to_dict()
    )
    probe_rt = group_corpus_ghosts[0]
    a1_orig = detector_6w.score_axis1(probe_rt)
    a1_rel = reloaded_6w.score_axis1(probe_rt)
    roundtrip_score_diff = max(
        abs(float(a1_orig.atlas_ood_ratio) - float(a1_rel.atlas_ood_ratio)),
        abs(float(a1_orig.local_block_ood_ratio) - float(a1_rel.local_block_ood_ratio)),
        abs(
            float(a1_orig.geodesic_block_ood_ratio or 0.0)
            - float(a1_rel.geodesic_block_ood_ratio or 0.0)
        ),
    )
    roundtrip_max_abs_diff = max(roundtrip_dict_diff, roundtrip_score_diff)
    if roundtrip_max_abs_diff != 0.0:
        raise RuntimeError(
            f"ood_detector_6world.json roundtrip mismatch: {roundtrip_max_abs_diff:.3e}"
        )

    # Score all worlds (GT, Consensus@0.60, Rewired Nulls x2) on 5W & 6W
    ood_gt_5w: dict[str, dict[str, Any]] = {}
    ood_gt_6w: dict[str, dict[str, Any]] = {}
    ood_cons_5w: dict[str, dict[str, Any]] = {}
    ood_cons_6w: dict[str, dict[str, Any]] = {}
    all_speedups: list[float] = []
    all_axis1_ms: list[float] = []
    all_total_ms: list[float] = []

    broken_noise_items: list[dict[str, Any]] = []
    bn_n_not_structured = 0
    bn_n_quadrant_broken = 0

    for sp in specs:
        w_idx = sp.spec_index
        g5, g6 = _score_graph_5w_and_6w(
            detector_5w, detector_6w, gt_ghosts[sp.key], seed=40000 + w_idx * 100
        )
        c5, c6 = _score_graph_5w_and_6w(
            detector_5w, detector_6w, consensus_ghosts[sp.key], seed=50000 + w_idx * 100
        )
        ood_gt_5w[sp.key] = g5
        ood_gt_6w[sp.key] = g6
        ood_cons_5w[sp.key] = c5
        ood_cons_6w[sp.key] = c6
        for sc in (g5, g6, c5, c6):
            all_speedups.append(float(sc["speedup_ratio"]))
            all_axis1_ms.append(float(sc["axis1_latency_ms"]))
            all_total_ms.append(float(sc["total_latency_ms"]))

        for null_kind, ng, n_seed in (
            ("degree_preserving", null_dp_ghosts[sp.key], 60000 + w_idx * 100),
            ("erdos_renyi", null_er_ghosts[sp.key], 70000 + w_idx * 100),
        ):
            n6 = _score_graph_two_axis(detector_6w, ng, seed=n_seed)
            all_speedups.append(float(n6["speedup_ratio"]))
            all_axis1_ms.append(float(n6["axis1_latency_ms"]))
            all_total_ms.append(float(n6["total_latency_ms"]))
            if not n6["is_structured"]:
                bn_n_not_structured += 1
            if n6["quadrant"] == "broken_noise":
                bn_n_quadrant_broken += 1
            broken_noise_items.append(
                {
                    "world_key": sp.key,
                    "null_kind": null_kind,
                    "quadrant_6w": n6["quadrant"],
                    "is_ood_atlas_6w": n6["is_ood_atlas"],
                    "is_structured_6w": n6["is_structured"],
                    "atlas_ood_ratio_6w": n6["atlas_ood_ratio"],
                    "struct_z_score_6w": n6["struct_z_score"],
                }
            )

    bn_total = len(broken_noise_items)
    bn_unstructured_rate = float(bn_n_not_structured / max(bn_total, 1))
    bn_quadrant_rate = float(bn_n_quadrant_broken / max(bn_total, 1))

    corpus_5w_frontier_count = sum(
        1 for sp in corpus_specs if ood_cons_5w[sp.key]["quadrant"] == "unknown_frontier"
    )
    corpus_ood_summary = {
        sp.key: {
            "ood_5w": ood_cons_5w[sp.key],
            "ood_6w": ood_cons_6w[sp.key],
            "detected_unknown_frontier_5w": bool(
                ood_cons_5w[sp.key]["quadrant"] == "unknown_frontier"
            ),
        }
        for sp in corpus_specs
    }

    holdout_closure: dict[str, Any] = {}
    for sp in holdout_specs:
        c5 = ood_cons_5w[sp.key]
        c6 = ood_cons_6w[sp.key]
        holdout_closure[sp.key] = {
            "ood_5w": c5,
            "ood_6w": c6,
            "detected_unknown_frontier_5w": bool(c5["quadrant"] == "unknown_frontier"),
            "closed_to_group_6w": bool(
                c6["quadrant"] == "known_in_atlas" and c6["closest_cluster"] == "group"
            ),
        }

    # ------------------------------------------------------------------
    # Phase 4: Section 4 (Track G Mode 1 & Commutator)
    # ------------------------------------------------------------------
    section4 = _run_section4_track_g(detector_5w)

    # ------------------------------------------------------------------
    # Phase 5: Section 2 (Diameter Ladder & Solvability Contrast)
    # ------------------------------------------------------------------
    # Reference GT-only dihedral_n80_std (diam=41)
    w_std_ref = FiniteGroupWorld(
        FiniteGroupParams(
            group_family="dihedral",
            order_n=80,
            extra_rot_step=None,
            seq_len=44,
            world_seed=42,
            pool_size=640,
        )
    )
    sp_std_ref = w_std_ref.sample_disjoint_splits(
        {"ghost": min(int(split_sizes["ghost"]), w_std_ref.n_total_states)}, seed=4299
    )
    gt_std_ghost = _chart_to_ghost_graph(
        w_std_ref.world_id, w_std_ref.ground_truth_chart(sp_std_ref["ghost"], k=KNN_K)
    )
    gt_std_ood_5w = _score_graph_two_axis(detector_5w, gt_std_ghost, seed=49999)

    ladder_order = ["ladder_d80_j11_s42", "ladder_d80_j4_s42", "d80_j3_s42"]
    ladder_rows: list[dict[str, Any]] = []
    for lk in ladder_order:
        if lk in world_records:
            rec = world_records[lk]
            ladder_rows.append(
                {
                    "world_key": lk,
                    "diameter": int(rec["diameter"]),
                    "extra_rot_step": rec["params"]["extra_rot_step"],
                    "gt_ood_5w": ood_gt_5w[lk],
                    "consensus_ood_5w": ood_cons_5w[lk],
                    "consensus_ood_6w": ood_cons_6w[lk],
                }
            )
    if len(ladder_rows) >= 2:
        diam_vals = [float(r["diameter"]) for r in ladder_rows]
        spearman_gt_atlas = compute_spearman_rho(
            diam_vals, [float(r["gt_ood_5w"]["atlas_ood_ratio"]) for r in ladder_rows]
        )
        spearman_cons_atlas = compute_spearman_rho(
            diam_vals,
            [float(r["consensus_ood_5w"]["atlas_ood_ratio"]) for r in ladder_rows],
        )
    else:
        spearman_gt_atlas = 0.0
        spearman_cons_atlas = 0.0

    solvability_meta = [
        ("d80_j3_s42", True, 2, "dihedral_n80_jump3"),
        ("contrast_s4_x_z7_s42", True, 3, "s4_x_z7"),
        ("contrast_symmetric_s5_s42", False, None, "symmetric_s5"),
    ]
    solvability_rows: list[dict[str, Any]] = []
    for sk, is_solv, dlen, track_g_key in solvability_meta:
        if sk in world_records:
            rec = world_records[sk]
            tg_fam = section4["families"].get(track_g_key, {})
            solvability_rows.append(
                {
                    "world_key": sk,
                    "solvable": is_solv,
                    "derived_length": dlen,
                    "n_total_states": int(rec["n_total_states"]),
                    "diameter": int(rec["diameter"]),
                    "body_eval_acc": {
                        bn: float(rec["bodies"][bn]["eval_acc"])
                        for bn in ("transformer", "gru", "pair_cnn")
                    },
                    "selected_layers": dict(rec["selected_layers"]),
                    "consensus_ood_5w": ood_cons_5w[sk],
                    "consensus_ood_6w": ood_cons_6w[sk],
                    "track_g_family_key": track_g_key,
                    "track_g_mode1_matched": tg_fam.get("mode1_matched"),
                    "track_g_commutator_norm": tg_fam.get("commutator_norm"),
                }
            )

    section2 = {
        "diameter_ladder": {
            "world_keys": [r["world_key"] for r in ladder_rows],
            "rows": ladder_rows,
            "gt_only_reference_dihedral_n80_std": {
                "world_id": w_std_ref.world_id,
                "diameter": int(w_std_ref.diameter),
                "ood_5w": gt_std_ood_5w,
            },
            "spearman_rho_gt_atlas_5w": float(spearman_gt_atlas),
            "spearman_rho_consensus_atlas_5w": float(spearman_cons_atlas),
        },
        "solvability_contrast": {
            "world_keys": [r["world_key"] for r in solvability_rows],
            "rows": solvability_rows,
        },
    }

    # ------------------------------------------------------------------
    # Phase 6: Section 5 (Track A anchored_harmonic & Atlas v1 Schema)
    # ------------------------------------------------------------------
    track_a_res = _run_section5_track_a(quick=quick, runtime_cfg=runtime_cfg)
    atlas_v1_per_world = {
        sp.key: world_records[sp.key]["atlas_v1_transition_audit"] for sp in specs
    }
    atlas_v1_all_exact = all(
        bool(v["exact_group_mul_ok"]) for v in atlas_v1_per_world.values()
    )
    atlas_v1_all_zero_missing = all(
        bool(v["zero_missing_values"] and v["required_columns_present"])
        for v in atlas_v1_per_world.values()
    )
    atlas_v1_total_records = sum(int(v["n_records"]) for v in atlas_v1_per_world.values())
    section5 = {
        "track_a_anchored_harmonic": track_a_res,
        "atlas_v1_transition_schema": {
            "n_worlds_verified": len(atlas_v1_per_world),
            "total_transition_records": int(atlas_v1_total_records),
            "all_required_columns_present": all(
                bool(v["required_columns_present"]) for v in atlas_v1_per_world.values()
            ),
            "all_zero_missing_values": atlas_v1_all_zero_missing,
            "all_exact_group_mul_ok": atlas_v1_all_exact,
            "per_world": atlas_v1_per_world,
        },
    }

    # ------------------------------------------------------------------
    # Phase 7: Pre-Registered Gates W6B-G1..G5 (NO relaxation / NO hiding)
    # ------------------------------------------------------------------
    all_overlap_zero = all(
        float(world_records[sp.key]["string_overlap_rate"]) == 0.0 for sp in specs
    )
    dn_target_specs = [sp for sp in specs if sp.role in ("corpus", "holdout")]
    g1_per_world: dict[str, bool] = {}
    for sp in dn_target_specs:
        rec = world_records[sp.key]
        bodies_ok = all(
            float(rec["bodies"][bn]["eval_acc"]) >= 0.40
            and bool(rec["bodies"][bn]["oracle_gt_random_direct"])
            and bool(rec["bodies"][bn]["oracle_gt_random_probe"])
            and rec["bodies"][bn]["latent_health"]["is_collapsed"] is False
            for bn in ("transformer", "gru", "pair_cnn")
        )
        cg = rec["consensus_060"]
        cg_ok = bool(
            cg["available"]
            and float(cg["stats"]["lcc_ratio"]) >= 0.95
            and float(cg["stats"]["isolated_ratio"]) <= 0.05
            and float(cg["stats"]["d0_share"]) == 0.0
            and bool(cg["beats_max_raw_cal"])
            and bool(cg["beats_max_null_cal"])
        )
        g1_per_world[sp.key] = bool(bodies_ok and cg_ok)
    g1_pass = bool(all_overlap_zero and all(g1_per_world.values()) and len(g1_per_world) > 0)

    # W6B-G2
    min_corpus_5w_required = int(math.ceil(len(corpus_specs) * (11.0 / 12.0)))
    n_holdout_5w_q2 = sum(
        1 for v in holdout_closure.values() if v["detected_unknown_frontier_5w"]
    )
    n_holdout_6w_closed = sum(
        1 for v in holdout_closure.values() if v["closed_to_group_6w"]
    )
    g2_pass = bool(
        max_existing_5_drift == 0.0
        and roundtrip_max_abs_diff == 0.0
        and corpus_5w_frontier_count >= min_corpus_5w_required
        and n_holdout_5w_q2 == len(holdout_specs)
        and n_holdout_6w_closed == len(holdout_specs)
        and bn_n_quadrant_broken == bn_total
    )

    # W6B-G3
    g3_family_checks: dict[str, bool] = {}
    for flbl, fentry in section4["families"].items():
        base_ok = bool(
            float(fentry["transition_edge_coverage"]) == 1.0
            and float(fentry["string_overlap_rate"]) == 0.0
            and float(fentry["safetensors_roundtrip_max_abs_diff"]) == 0.0
            and float(fentry["mode1_matched"]) >= 0.95
            and float(fentry["delta_vs_scalar"]) >= 0.85
            and float(fentry["mode1_matched"]) > float(fentry["mode1_rewired_deg"])
            and float(fentry["mode1_matched"]) > float(fentry["mode1_rewired_er"])
        )
        if fentry["is_non_abelian"]:
            comm_ok = float(fentry["commutator_norm"]) > 1.0
        else:
            comm_ok = float(fentry["commutator_norm"]) < 1e-6
        g3_family_checks[flbl] = bool(base_ok and comm_ok)
    iso_ok = bool(
        section4["undirected_isomorphism_control"]["gt_axis1_ood_diff"] == 0.0
        and section4["undirected_isomorphism_control"]["cayley_dist_matrix_identical"]
    )
    g3_pass = bool(all(g3_family_checks.values()) and iso_ok and len(g3_family_checks) == 6)

    # W6B-G4
    g4_track_a_ok = bool(
        track_a_res["direct_gt_random"]
        and track_a_res["probe_gt_random"]
        and track_a_res["trained"]["health"]["is_collapsed"] is False
        and float(track_a_res["final_lora_l2_norm"]) > 0.0
        and track_a_res["all_values_finite"]
    )
    g4_atlas_v1_ok = bool(atlas_v1_all_exact and atlas_v1_all_zero_missing and atlas_v1_total_records > 0)
    g4_pass = bool(g4_track_a_ok and g4_atlas_v1_ok)

    # W6B-G5
    g5_pass = bool(
        all_overlap_zero
        and atlas_5w_audit["max_axis1_threshold_drift"] == 0.0
        and max_existing_5_drift == 0.0
        and roundtrip_max_abs_diff == 0.0
    )

    gates: dict[str, Any] = {
        "W6B-G1": {
            "status": "PASS" if g1_pass else "FAIL",
            "quick_mode": quick,
            "all_worlds_zero_string_overlap": all_overlap_zero,
            "n_dn_target_worlds": len(dn_target_specs),
            "n_dn_target_worlds_pass": sum(1 for ok in g1_per_world.values() if ok),
            "per_world": g1_per_world,
        },
        "W6B-G2": {
            "status": "PASS" if g2_pass else "FAIL",
            "quick_mode": quick,
            "existing_5_cluster_max_threshold_drift": float(max_existing_5_drift),
            "detector_6w_roundtrip_max_abs_diff": float(roundtrip_max_abs_diff),
            "corpus_5w_unknown_frontier": f"{corpus_5w_frontier_count}/{len(corpus_specs)}",
            "corpus_5w_required": int(min_corpus_5w_required),
            "holdout_5w_unknown_frontier": f"{n_holdout_5w_q2}/{len(holdout_specs)}",
            "holdout_6w_closed_to_group": f"{n_holdout_6w_closed}/{len(holdout_specs)}",
            "broken_noise_6w_quadrant": f"{bn_n_quadrant_broken}/{bn_total}",
        },
        "W6B-G3": {
            "status": "PASS" if g3_pass else "FAIL",
            "quick_mode": quick,
            "per_family": g3_family_checks,
            "undirected_isomorphism_gt_axis1_diff": float(
                section4["undirected_isomorphism_control"]["gt_axis1_ood_diff"]
            ),
            "undirected_isomorphism_ok": iso_ok,
        },
        "W6B-G4": {
            "status": "PASS" if g4_pass else "FAIL",
            "quick_mode": quick,
            "track_a_anchored_harmonic_ok": g4_track_a_ok,
            "atlas_v1_transition_schema_ok": g4_atlas_v1_ok,
        },
        "W6B-G5": {
            "status": "PASS" if g5_pass else "FAIL",
            "quick_mode": quick,
            "weights_format": "safetensors",
            "data_format": "json_allow_nan_false",
            "n_worlds_resumed": len(resumed_keys),
            "n_worlds_trained": len(trained_keys),
            "runtime_contract_checks_pass": g5_pass,
        },
    }

    # Assemble Section 1 (enriching with 5W/6W OOD scores)
    section1: dict[str, Any] = {}
    for sp in specs:
        entry = _strip_graphs_for_summary(world_records[sp.key])
        entry["gt_reference_k10"] = {
            **entry["gt_reference_k10"],
            "ood_5w": ood_gt_5w[sp.key],
            "ood_6w": ood_gt_6w[sp.key],
        }
        entry["consensus_060"] = {
            **entry["consensus_060"],
            "ood_5w": ood_cons_5w[sp.key],
            "ood_6w": ood_cons_6w[sp.key],
        }
        section1[sp.key] = entry

    section3 = {
        "atlas_5w_audit": atlas_5w_audit,
        "exp11_summary_reference": exp11_ref_info,
        "atlas_6w_expansion_audit": {
            "method": "TwoAxisOODDetector.from_dict(detector_5w.to_dict()).add_cluster('group', corpus_ghosts)",
            "corpus_world_keys": [sp.key for sp in corpus_specs],
            "atlas_5w_size": int(detector_5w.atlas_size),
            "atlas_6w_size": int(detector_6w.atlas_size),
            "existing_5_cluster_threshold_drift_local": existing_5_drift_local,
            "existing_5_cluster_threshold_drift_geo": existing_5_drift_geo,
            "max_existing_5_cluster_threshold_drift": float(max_existing_5_drift),
            "thresholds_6w_local": {
                k: float(v)
                for k, v in sorted(detector_6w.per_cluster_thresholds.items())
            },
            "thresholds_6w_geo": {
                k: float(v)
                for k, v in sorted(detector_6w.geo_per_cluster_thresholds.items())
            },
            "ood_detector_6world_path": str(ood_6w_path),
            "roundtrip_dict_max_abs_diff": float(roundtrip_dict_diff),
            "roundtrip_score_max_abs_diff": float(roundtrip_score_diff),
            "roundtrip_max_abs_diff": float(roundtrip_max_abs_diff),
        },
        "corpus_5w_detection": {
            "n_total": len(corpus_specs),
            "n_unknown_frontier_5w": int(corpus_5w_frontier_count),
            "detection_rate_5w": float(
                corpus_5w_frontier_count / max(len(corpus_specs), 1)
            ),
            "worlds": corpus_ood_summary,
        },
        "unseen_holdouts_5w_to_6w_closure": holdout_closure,
        "broken_noise_6w": {
            "n_total": int(bn_total),
            "n_unstructured": int(bn_n_not_structured),
            "n_quadrant_broken_noise": int(bn_n_quadrant_broken),
            "unstructured_rejection_rate": float(bn_unstructured_rate),
            "quadrant_rejection_rate": float(bn_quadrant_rate),
            "items": broken_noise_items,
        },
        "latency_summary": {
            "n_evaluations": len(all_speedups),
            "mean_axis1_latency_ms": float(statistics.mean(all_axis1_ms))
            if all_axis1_ms
            else 0.0,
            "mean_total_latency_ms": float(statistics.mean(all_total_ms))
            if all_total_ms
            else 0.0,
            "mean_axis1_speedup_ratio": float(statistics.mean(all_speedups))
            if all_speedups
            else 0.0,
            "min_axis1_speedup_ratio": float(min(all_speedups))
            if all_speedups
            else 0.0,
        },
    }

    total_elapsed = float(time.perf_counter() - t_start)
    summary_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at": _utc_now_iso(),
        "quick_mode": quick,
        "total_elapsed_sec": total_elapsed,
        "runtime": resolved_rt.to_dict(),
        "config": {
            "ghost_state_sampling_version": GHOST_STATE_SAMPLING_VERSION,
            "device_arg": str(args.device),
            "use_bf16_arg": bool(args.bf16),
            "resume_arg": bool(args.resume),
            "n_unique_worlds": len(specs),
            "pool_size": QUICK_POOL_SIZE if quick else FULL_POOL_SIZE,
            "split_sizes": split_sizes,
            "body_epochs": int(body_epochs),
            "n_perm_cal": int(n_perm_cal),
            "n_null_rewires": int(n_null_rewires),
            "k": KNN_K,
            "metric": METRIC,
            "min_agreement_primary": MIN_AGREEMENT_PRIMARY,
            "min_agreement_sensitivity": MIN_AGREEMENT_SENSITIVITY,
            "mutual": MUTUAL_CONSENSUS,
            "axis2_cauchy_scale": AXIS2_CAUCHY_SCALE,
            "body_arch": {
                "transformer": {
                    "num_layers": TRANSFORMER_NUM_LAYERS,
                    "d_model": TRANSFORMER_D_MODEL,
                    "nhead": TRANSFORMER_NHEAD,
                    "dim_feedforward": TRANSFORMER_DIM_FEEDFORWARD,
                    "latent_dim": SHARED_LATENT_DIM,
                    "dropout": BODY_DROPOUTS["transformer"],
                },
                "gru": {
                    "hidden_size": GRU_HIDDEN_SIZE,
                    "latent_dim": SHARED_LATENT_DIM,
                    "dropout": BODY_DROPOUTS["gru"],
                },
                "pair_cnn": {
                    "channels": PAIR_CNN_CHANNELS,
                    "readout_channels": PAIR_CNN_READOUT_CHANNELS,
                    "readout_hidden_dim": PAIR_CNN_READOUT_HIDDEN_DIM,
                    "latent_dim": SHARED_LATENT_DIM,
                    "dropout": BODY_DROPOUTS["pair_cnn"],
                },
            },
            "body_fit": {
                "optimizer": "AdamW",
                "batch_size": BODY_BATCH_SIZE,
                "weight_decay": BODY_WEIGHT_DECAY,
                "grad_clip": BODY_GRAD_CLIP,
                "warmup_epochs": BODY_WARMUP_EPOCHS,
                "betas": list(BODY_BETAS),
                "eps": BODY_EPS,
                "lrs": dict(BODY_LRS),
            },
            "atlas_5w_json": str(atlas_5w_json),
            "exp11_summary_json": str(exp11_summary_json)
            if exp11_summary_json is not None
            else None,
            "output_dir": str(out_dir),
            "checkpoint_dir": str(checkpoint_dir),
        },
        "resume_audit": {
            "resume_enabled": bool(args.resume),
            "n_resumed": len(resumed_keys),
            "n_trained": len(trained_keys),
            "resumed_worlds": resumed_keys,
            "trained_worlds": trained_keys,
        },
        "gates": gates,
        "section1_worlds_and_bodies": section1,
        "section2_contrasts_and_ladders": section2,
        "section3_5w_to_6w_closure": section3,
        "section4_track_g_mode1_and_commutator": section4,
        "section5_track_a_and_atlas_v1_schema": section5,
    }

    summary_path = out_dir / SUMMARY_FILENAME
    _atomic_write_json(summary_path, summary_payload)
    print(
        f"[exp15] Completed in {total_elapsed:.1f}s -> {summary_path} & {ood_6w_path}",
        flush=True,
    )
    print(
        "[exp15] Gate summary: "
        + " | ".join(f"{gk}={gv['status']}" for gk, gv in gates.items()),
        flush=True,
    )
    return summary_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Project Ghost W6-B: World #6 FiniteGroupWorld 19-World Main Experiment, "
            "5W->6W OOD Fault Closure, Dual-Track Integration, and Atomic Resume"
        )
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Target device for neural body training (auto/cpu/cuda).",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Enable bf16 autocast during training when supported (auto-fallback to fp32 on CPU/T4).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run lightweight 7-world CPU smoke mode (~45-90s).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for summary.json and ood_detector_6world.json.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Directory for per-world atomic safetensors/JSON checkpoints (default: <output-dir>/checkpoints).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed per-world checkpoints matching config_signature (retrains on mismatch).",
    )
    parser.add_argument(
        "--atlas-5w-json",
        type=str,
        default=str(DEFAULT_ATLAS_5W_JSON),
        help="Read-only path to frozen 5W Atlas detector JSON.",
    )
    parser.add_argument(
        "--exp11-summary-json",
        type=str,
        default=str(DEFAULT_EXP11_SUMMARY_JSON),
        help="Optional read-only path to exp11 summary.json (ignored if missing).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    run_experiment(parse_args(argv))


if __name__ == "__main__":
    main()
