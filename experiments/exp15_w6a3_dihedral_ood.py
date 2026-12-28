"""Batch W6-A.3 Diagnostics: Mid-diameter D_n 5W OOD separation & 4-layer Transformer depth.

Evaluates 3 FiniteGroupWorld targets under a single unified 3-body configuration (P-4):
- ``dihedral_n80_jump4`` (seq_len=14, pool_size=9000)
- ``dihedral_n80_jump3`` (seq_len=16, pool_size=9000)
- ``s4_x_z7`` (seq_len=12, pool_size=9000)

Uses GroupTransformerBody(num_layers=4, d_model=80, nhead=4, dim_feedforward=240,
latent_dim=64, dropout=0.05), GroupGRUBody(hidden_size=96, latent_dim=64, dropout=0.10),
and GroupPairCNNBody(channels=48, readout_channels=16, readout_hidden_dim=128,
latent_dim=64, dropout=0.15).

Gate W6A3-G4 is judged strictly on unsupervised ``select_best_ghost_layers()`` at
``min_agreement=0.60`` (with ``@0.66`` sensitivity, ``diagnostic_latent_only_060``,
and GT k=10 5W OOD recorded for audit only).

Zero bare ``assert`` statements and zero ``pickle`` imports.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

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
    build_local_chart,
    calibrate_pair,
    extract_consensus_ghost,
)
from ghost.eval.layer_selector import select_best_ghost_layers
from ghost.eval.metrics import (
    compute_ghost_fingerprint,
    evaluate_chart_against_ground_truth,
    evaluate_ghost_against_ground_truth,
)
from ghost.genesis import (
    TwoAxisOODDetector,
    check_representation_health,
    evaluate_frozen_classification_probe,
    make_rewired_null_ghost,
)
from ghost.runtime import RuntimePrecisionConfig, resolve_runtime
from ghost.worlds.group import FiniteGroupParams, FiniteGroupWorld

SCHEMA_VERSION = "exp15_w6a3_dihedral_ood_diagnostics.v1"
OOD_5W_PATH = _REPO_ROOT / "artifacts" / "exp11_dyck_ood" / "ood_detector_5world.json"
DEFAULT_OUTPUT_DIR = _REPO_ROOT / "artifacts" / "exp15_group_ood"
DIAG_FILENAME = "w6a3_dihedral_ood_diagnostics.json"

WORLD_SEED = 42
POOL_SIZE = 9000
SPLIT_SIZES: dict[str, int] = {
    "ghost": 160,
    "train": 6400,
    "probe_train": 400,
    "eval": 400,
}

KNN_K = 10
METRIC = "cosine"
PRIMARY_MIN_AGREEMENT = 0.60
SENSITIVITY_MIN_AGREEMENT = 0.66
N_PERM_CAL = 60
N_NULL_REWIRES = 25
AXIS2_CAUCHY_SCALE = 1.5

BODY_EPOCHS = 55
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


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp_path = path.parent / f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        tmp_path.write_text(text, encoding="utf-8")
        fd = os.open(str(tmp_path), os.O_RDWR)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(str(tmp_path), str(path))
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return path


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


def _load_5w_detector_copy() -> tuple[TwoAxisOODDetector, dict[str, Any]]:
    """Load frozen 5W Atlas read-only and return copy with ``axis2_cauchy_scale=1.5``."""
    raw = json.loads(OOD_5W_PATH.read_text(encoding="utf-8"))
    orig_detector = TwoAxisOODDetector.from_dict(raw)

    patched = copy.deepcopy(raw)
    patched["config"]["axis2_cauchy_scale"] = float(AXIS2_CAUCHY_SCALE)
    patched["config"]["n_null_rewires"] = int(N_NULL_REWIRES)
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
        "source_json": str(OOD_5W_PATH.relative_to(_REPO_ROOT)),
        "atlas_size": int(detector.atlas_size),
        "axis2_cauchy_scale": float(AXIS2_CAUCHY_SCALE),
        "n_null_rewires": int(N_NULL_REWIRES),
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


def _score_two_axis(
    detector: TwoAxisOODDetector,
    graph: GhostGraph,
    *,
    seed: int,
) -> dict[str, Any]:
    res = detector.score(graph, seed=seed)
    return {
        "atlas_ood_ratio": float(res.atlas_ood_ratio),
        "local_block_ood_ratio": float(res.local_block_ood_ratio),
        "geodesic_block_ood_ratio": (
            None
            if res.geodesic_block_ood_ratio is None
            else float(res.geodesic_block_ood_ratio)
        ),
        "dominant_atlas_block": str(res.dominant_atlas_block),
        "closest_cluster": res.closest_cluster,
        "per_cluster_ood_ratio": {
            k: float(v) for k, v in sorted(res.per_cluster_ood_ratio.items())
        },
        "is_ood_atlas": bool(res.is_ood_atlas),
        "struct_z_score": float(res.struct_z_score),
        "struct_empirical_p": float(res.struct_empirical_p),
        "is_structured": bool(res.is_structured),
        "quadrant": str(res.quadrant),
        "top_atlas_drivers": [[str(k), float(v)] for k, v in res.top_atlas_drivers],
    }


def _evaluate_consensus_bundle(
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
    detector: TwoAxisOODDetector,
    base_seed: int,
) -> dict[str, Any]:
    cg_res = extract_consensus_ghost(
        world_id=world_id,
        charts=charts,
        min_agreement=min_agreement,
        mutual=True,
        n_permutations=N_PERM_CAL,
        seed=base_seed,
        body_reliability_weights=body_reliability_weights,
    )
    if cg_res.ghost is None:
        return {
            "available": False,
            "min_agreement": float(min_agreement),
            "reason": "consensus_ghost_returned_none",
        }
    cg = cg_res.ghost
    cg_stats = _compute_undirected_graph_stats(cg, state_dist)
    cg_prf = evaluate_ghost_against_ground_truth(cg, gt_chart)
    cg_chart = _ghost_to_local_chart(cg, f"{label}_{tag}")
    cg_cal = calibrate_pair(cg_chart, gt_chart, n_permutations=N_PERM_CAL, seed=base_seed + 10)

    null_dp = make_rewired_null_ghost(
        cg, seed=base_seed + 100, mode="degree_preserving", n_swaps_factor=10
    )
    null_er = make_rewired_null_ghost(
        cg, seed=base_seed + 101, mode="erdos_renyi", n_swaps_factor=10
    )
    null_dp_cal = calibrate_pair(
        _ghost_to_local_chart(null_dp, "null_dp"),
        gt_chart,
        n_permutations=N_PERM_CAL,
        seed=base_seed + 20,
    )
    null_er_cal = calibrate_pair(
        _ghost_to_local_chart(null_er, "null_er"),
        gt_chart,
        n_permutations=N_PERM_CAL,
        seed=base_seed + 30,
    )
    null_dp_f1 = float(evaluate_ghost_against_ground_truth(null_dp, gt_chart)["f1"])
    null_er_f1 = float(evaluate_ghost_against_ground_truth(null_er, gt_chart)["f1"])
    max_null_cal = max(float(null_dp_cal.calibrated_score), float(null_er_cal.calibrated_score))
    max_null_f1 = max(null_dp_f1, null_er_f1)

    cg_ood = _score_two_axis(detector, cg, seed=base_seed + 200)
    ndp_ood = _score_two_axis(detector, null_dp, seed=base_seed + 300)
    ner_ood = _score_two_axis(detector, null_er, seed=base_seed + 400)

    return {
        "available": True,
        "min_agreement": float(min_agreement),
        "gt_cal": float(cg_cal.calibrated_score),
        "gt_f1": float(cg_prf["f1"]),
        "precision": float(cg_prf["precision"]),
        "recall": float(cg_prf["recall"]),
        "stats": cg_stats,
        "ood_5w": cg_ood,
        "rewired_nulls": {
            "degree_preserving": {
                "gt_cal": float(null_dp_cal.calibrated_score),
                "gt_f1": null_dp_f1,
                "ood_5w": ndp_ood,
            },
            "erdos_renyi": {
                "gt_cal": float(null_er_cal.calibrated_score),
                "gt_f1": null_er_f1,
                "ood_5w": ner_ood,
            },
            "max_null_cal": float(max_null_cal),
            "max_null_f1": float(max_null_f1),
        },
        "beats_max_raw_cal": bool(float(cg_cal.calibrated_score) > max_raw_cal),
        "beats_max_null_cal": bool(float(cg_cal.calibrated_score) > max_null_cal),
        "beats_max_raw_f1": bool(float(cg_prf["f1"]) > max_raw_f1),
        "beats_max_null_f1": bool(float(cg_prf["f1"]) > max_null_f1),
    }


def _build_world_specs() -> list[tuple[str, FiniteGroupParams]]:
    return [
        (
            "dihedral_n80_jump4",
            FiniteGroupParams(
                group_family="dihedral",
                order_n=80,
                extra_rot_step=4,
                seq_len=14,
                world_seed=WORLD_SEED,
                pool_size=POOL_SIZE,
            ),
        ),
        (
            "dihedral_n80_jump3",
            FiniteGroupParams(
                group_family="dihedral",
                order_n=80,
                extra_rot_step=3,
                seq_len=16,
                world_seed=WORLD_SEED,
                pool_size=POOL_SIZE,
            ),
        ),
        (
            "s4_x_z7",
            FiniteGroupParams(
                group_family="symmetric_s4_cyclic",
                cyclic_order=7,
                seq_len=12,
                world_seed=WORLD_SEED,
                pool_size=POOL_SIZE,
            ),
        ),
    ]


def _run_worlds(
    detector: TwoAxisOODDetector,
    *,
    device: str,
    use_bf16: bool,
) -> dict[str, Any]:
    rt_cfg = RuntimePrecisionConfig(
        device=device,
        use_bf16=use_bf16,
        deterministic=False,
        seed=WORLD_SEED,
    )
    resolved_rt = resolve_runtime(rt_cfg)
    print(
        f"[W6-A.3] Running 3-world 5W OOD & 4-layer Transformer depth diagnostics "
        f"(device={resolved_rt.device}, amp={resolved_rt.amp_enabled}, epochs={BODY_EPOCHS})...",
        flush=True,
    )

    rep_specs = _build_world_specs()
    out_worlds: dict[str, Any] = {}
    total_body_sec = 0.0
    total_world_sec = 0.0

    for w_idx, (label, params) in enumerate(rep_specs):
        t0_w = time.perf_counter()
        world = FiniteGroupWorld(params)
        n_classes = int(world.n_total_states)
        split_sizes = dict(SPLIT_SIZES)
        splits = world.sample_disjoint_splits(split_sizes, seed=WORLD_SEED + 500 + w_idx * 100)
        assert_disjoint_anchor_sets(splits)
        overlap = world.compute_string_overlap_rate(splits)

        ghost_anchors = splits["ghost"]
        state_dist = world.get_state_distance_matrix(ghost_anchors)
        gt_chart = world.ground_truth_chart(ghost_anchors, k=KNN_K)
        gt_ghost = _chart_to_ghost_graph(world.world_id, gt_chart)
        gt_stats = _compute_undirected_graph_stats(gt_ghost, state_dist)
        gt_ood_5w = _score_two_axis(detector, gt_ghost, seed=40000 + w_idx * 1000)

        ham_chart = world.surface_hamming_baseline_chart(ghost_anchors, k=KNN_K)
        ham_cal = calibrate_pair(ham_chart, gt_chart, n_permutations=N_PERM_CAL, seed=600 + w_idx)
        ham_prf = evaluate_chart_against_ground_truth(ham_chart, gt_chart)

        train_views = world.render_views(splits["train"])
        probe_views = world.render_views(splits["probe_train"])
        eval_views = world.render_views(splits["eval"])
        ghost_views = world.render_views(ghost_anchors)

        train_y = world.render_targets(splits["train"])["group_element"]
        probe_y = world.render_targets(splits["probe_train"])["group_element"]
        eval_y = world.render_targets(splits["eval"])["group_element"]

        # Raw 3 views baseline
        raw_scores: dict[str, Any] = {
            "tokens_hamming": {
                "calibrated_alignment": float(ham_cal.calibrated_score),
                "f1": float(ham_prf["f1"]),
            }
        }
        for rv_name, rv_mat in (
            ("onehot_seq", ghost_views["onehot_seq"].data.reshape(ghost_anchors.n_anchors, -1)),
            ("pair_grid", ghost_views["pair_grid"].data.reshape(ghost_anchors.n_anchors, -1)),
        ):
            rv_bundle = EmbeddingBundle(
                body_id=f"raw_{rv_name}",
                layer_name="raw",
                anchor_ids=ghost_anchors.anchor_ids,
                embeddings=np.asarray(rv_mat, dtype=np.float32),
            )
            rv_chart = build_local_chart(rv_bundle, k=KNN_K, metric=METRIC)
            rv_cal = calibrate_pair(rv_chart, gt_chart, n_permutations=N_PERM_CAL, seed=620 + w_idx)
            rv_prf = evaluate_chart_against_ground_truth(rv_chart, gt_chart)
            raw_scores[rv_name] = {
                "calibrated_alignment": float(rv_cal.calibrated_score),
                "f1": float(rv_prf["f1"]),
            }
        max_raw_cal = max(v["calibrated_alignment"] for v in raw_scores.values())
        max_raw_f1 = max(v["f1"] for v in raw_scores.values())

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

        body_reports: dict[str, Any] = {}
        body_layer_charts: dict[str, dict[str, LocalChart]] = {}
        latent_charts: list[LocalChart] = []
        for b_idx, (b_name, v_name, body, rand_body, lr_val) in enumerate(body_defs):
            t0_b = time.perf_counter()
            train_rep = body.fit(
                train_views[v_name],
                train_y,
                seed=1100 + w_idx * 10 + b_idx,
                epochs=BODY_EPOCHS,
                batch_size=BODY_BATCH_SIZE,
                lr=lr_val,
                betas=BODY_BETAS,
                eps=BODY_EPS,
                weight_decay=BODY_WEIGHT_DECAY,
                grad_clip=BODY_GRAD_CLIP,
                warmup_epochs=BODY_WARMUP_EPOCHS,
                runtime_config=rt_cfg,
            )
            elapsed_b = float(time.perf_counter() - t0_b)
            total_body_sec += elapsed_b

            eval_preds = body.predict(eval_views[v_name], runtime_config=rt_cfg)
            eval_acc = float(compute_classification_metrics(eval_y, eval_preds)["accuracy"])
            rand_preds = rand_body.predict(eval_views[v_name], runtime_config=rt_cfg)
            rand_acc = float(compute_classification_metrics(eval_y, rand_preds)["accuracy"])

            z_pr_tr = body.extract_embeddings(
                probe_views[v_name], ["latent"], runtime_config=rt_cfg
            )["latent"].embeddings
            z_ev_tr = body.extract_embeddings(
                eval_views[v_name], ["latent"], runtime_config=rt_cfg
            )["latent"].embeddings
            z_pr_rd = rand_body.extract_embeddings(
                probe_views[v_name], ["latent"], runtime_config=rt_cfg
            )["latent"].embeddings
            z_ev_rd = rand_body.extract_embeddings(
                eval_views[v_name], ["latent"], runtime_config=rt_cfg
            )["latent"].embeddings

            probe_tr = evaluate_frozen_classification_probe(
                z_pr_tr, probe_y, z_ev_tr, eval_y, num_classes=n_classes, ridge_alpha=1e-2
            )
            probe_rd = evaluate_frozen_classification_probe(
                z_pr_rd, probe_y, z_ev_rd, eval_y, num_classes=n_classes, ridge_alpha=1e-2
            )

            ghost_bundles = body.extract_embeddings(
                ghost_views[v_name], body.available_layers, runtime_config=rt_cfg
            )
            health = check_representation_health(ghost_bundles["latent"])
            l_charts: dict[str, LocalChart] = {}
            l_scan: dict[str, Any] = {}
            for lname in body.available_layers:
                ch = build_local_chart(ghost_bundles[lname], k=KNN_K, metric=METRIC)
                l_charts[lname] = ch
                cal_l = calibrate_pair(
                    ch, gt_chart, n_permutations=N_PERM_CAL, seed=800 + w_idx * 10 + b_idx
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
                "epochs": int(BODY_EPOCHS),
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
                "oracle_gt_random_probe": bool(float(probe_tr.accuracy) > float(probe_rd.accuracy)),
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

        # Unsupervised layer selection (shared across @0.60 primary & @0.66 sensitivity)
        selection = select_best_ghost_layers(
            body_layer_charts, n_permutations=N_PERM_CAL, seed=900 + w_idx
        )
        selected_charts = [
            body_layer_charts[bid][lname] for bid, lname in selection.selected_layers.items()
        ]

        cg_060 = _evaluate_consensus_bundle(
            world_id=world.world_id,
            label=label,
            tag="consensus_060",
            charts=selected_charts,
            body_reliability_weights=selection.body_reliability_weights,
            min_agreement=PRIMARY_MIN_AGREEMENT,
            gt_chart=gt_chart,
            state_dist=state_dist,
            max_raw_cal=max_raw_cal,
            max_raw_f1=max_raw_f1,
            detector=detector,
            base_seed=10000 + w_idx * 1000,
        )
        cg_066 = _evaluate_consensus_bundle(
            world_id=world.world_id,
            label=label,
            tag="consensus_066",
            charts=selected_charts,
            body_reliability_weights=selection.body_reliability_weights,
            min_agreement=SENSITIVITY_MIN_AGREEMENT,
            gt_chart=gt_chart,
            state_dist=state_dist,
            max_raw_cal=max_raw_cal,
            max_raw_f1=max_raw_f1,
            detector=detector,
            base_seed=20000 + w_idx * 1000,
        )

        # Diagnostic-only reference: direct latent layers (NOT used for gates)
        cg_latent_ref = _evaluate_consensus_bundle(
            world_id=world.world_id,
            label=label,
            tag="diag_latent_060",
            charts=latent_charts,
            body_reliability_weights=None,
            min_agreement=PRIMARY_MIN_AGREEMENT,
            gt_chart=gt_chart,
            state_dist=state_dist,
            max_raw_cal=max_raw_cal,
            max_raw_f1=max_raw_f1,
            detector=detector,
            base_seed=30000 + w_idx * 1000,
        )

        elapsed_w = float(time.perf_counter() - t0_w)
        total_world_sec += elapsed_w

        out_worlds[label] = {
            "world_id": world.world_id,
            "params": params.to_dict(),
            "split_sizes": split_sizes,
            "n_total_states": int(n_classes),
            "diameter": int(world.diameter),
            "string_overlap_rate": float(overlap),
            "world_elapsed_sec": elapsed_w,
            "gt_reference_k10": {
                "stats": gt_stats,
                "ood_5w": gt_ood_5w,
            },
            "bodies": body_reports,
            "raw_3_views": raw_scores,
            "max_raw_cal": float(max_raw_cal),
            "max_raw_f1": float(max_raw_f1),
            "layer_selection": selection.to_dict(),
            "selected_layers": dict(selection.selected_layers),
            "consensus_060": cg_060,
            "consensus_066": cg_066,
            "diagnostic_latent_only_060": cg_latent_ref,
        }

        print(
            f"  [{label}/GT_k10] diam={world.diameter} ood={gt_ood_5w['quadrant']} "
            f"(atlas={gt_ood_5w['atlas_ood_ratio']:.2f}, loc={gt_ood_5w['local_block_ood_ratio']:.2f}, "
            f"z={gt_ood_5w['struct_z_score']:.2f}, closest={gt_ood_5w['closest_cluster']})",
            flush=True,
        )
        if cg_060["available"]:
            st = cg_060["stats"]
            od = cg_060["ood_5w"]
            print(
                f"  [{label}/SEL@0.60] layers={dict(selection.selected_layers)} "
                f"gt_cal={cg_060['gt_cal']:.3f} gt_f1={cg_060['gt_f1']:.3f} "
                f"LCC={st['lcc_ratio']:.3f} iso={st['isolated_ratio']:.3f} "
                f"deg={st['mean_degree']:.2f} d0={st['d0_share']:.3f} "
                f"raw={cg_060['beats_max_raw_cal']} null={cg_060['beats_max_null_cal']} "
                f"ood={od['quadrant']} (atlas={od['atlas_ood_ratio']:.2f}, "
                f"loc={od['local_block_ood_ratio']:.2f}, z={od['struct_z_score']:.2f}, "
                f"closest={od['closest_cluster']})",
                flush=True,
            )
        else:
            print(f"  [{label}/SEL@0.60] UNAVAILABLE ({cg_060.get('reason')})", flush=True)
        if cg_066["available"]:
            st66 = cg_066["stats"]
            od66 = cg_066["ood_5w"]
            print(
                f"  [{label}/SEL@0.66] gt_cal={cg_066['gt_cal']:.3f} gt_f1={cg_066['gt_f1']:.3f} "
                f"LCC={st66['lcc_ratio']:.3f} iso={st66['isolated_ratio']:.3f} "
                f"ood={od66['quadrant']} (atlas={od66['atlas_ood_ratio']:.2f})",
                flush=True,
            )
        if cg_latent_ref["available"]:
            stl = cg_latent_ref["stats"]
            odl = cg_latent_ref["ood_5w"]
            print(
                f"  [{label}/DIAG_LAT@0.60] gt_cal={cg_latent_ref['gt_cal']:.3f} "
                f"gt_f1={cg_latent_ref['gt_f1']:.3f} LCC={stl['lcc_ratio']:.3f} "
                f"iso={stl['isolated_ratio']:.3f} ood={odl['quadrant']} "
                f"(atlas={odl['atlas_ood_ratio']:.2f})",
                flush=True,
            )

    avg_body_world_sec = float(total_body_sec / max(len(rep_specs), 1))
    avg_total_world_sec = float(total_world_sec / max(len(rep_specs), 1))
    est_w6b_18runs_min = float((avg_total_world_sec * 18.0) / 60.0)
    est_w6b_fit_only_18runs_min = float((avg_body_world_sec * 18.0) / 60.0)

    return {
        "runtime": resolved_rt.to_dict(),
        "training_config": {
            "epochs": int(BODY_EPOCHS),
            "batch_size": int(BODY_BATCH_SIZE),
            "weight_decay": float(BODY_WEIGHT_DECAY),
            "grad_clip": float(BODY_GRAD_CLIP),
            "warmup_epochs": int(BODY_WARMUP_EPOCHS),
            "betas": list(BODY_BETAS),
            "eps": float(BODY_EPS),
            "lrs": dict(BODY_LRS),
            "dropouts": dict(BODY_DROPOUTS),
            "transformer_arch": {
                "num_layers": int(TRANSFORMER_NUM_LAYERS),
                "d_model": int(TRANSFORMER_D_MODEL),
                "nhead": int(TRANSFORMER_NHEAD),
                "dim_feedforward": int(TRANSFORMER_DIM_FEEDFORWARD),
                "latent_dim": int(SHARED_LATENT_DIM),
            },
            "gru_arch": {
                "hidden_size": int(GRU_HIDDEN_SIZE),
                "latent_dim": int(SHARED_LATENT_DIM),
            },
            "pair_cnn_arch": {
                "channels": int(PAIR_CNN_CHANNELS),
                "readout_channels": int(PAIR_CNN_READOUT_CHANNELS),
                "readout_hidden_dim": int(PAIR_CNN_READOUT_HIDDEN_DIM),
                "latent_dim": int(SHARED_LATENT_DIM),
            },
            "primary_min_agreement": float(PRIMARY_MIN_AGREEMENT),
            "sensitivity_min_agreement": float(SENSITIVITY_MIN_AGREEMENT),
            "pool_size": int(POOL_SIZE),
            "split_sizes": dict(SPLIT_SIZES),
        },
        "worlds": out_worlds,
        "timing_summary": {
            "total_3body_fit_sec": float(total_body_sec),
            "avg_per_world_3body_fit_sec": avg_body_world_sec,
            "total_worlds_sec": float(total_world_sec),
            "avg_per_world_total_sec": avg_total_world_sec,
            "estimated_w6b_18runs_total_minutes": est_w6b_18runs_min,
            "estimated_w6b_18runs_fit_only_minutes": est_w6b_fit_only_18runs_min,
            "recommended_w6b_env": ("cpu" if est_w6b_18runs_min <= 25.0 else "colab_gpu"),
        },
    }


def _evaluate_gate_w6a3_g4(
    atlas_audit: dict[str, Any],
    run_out: dict[str, Any],
) -> dict[str, Any]:
    """Strict W6A3-G4 evaluation using ONLY unsupervised select_best_ghost_layers @0.60."""
    drift_ok = bool(atlas_audit["max_axis1_threshold_drift"] == 0.0)
    per_world: dict[str, dict[str, Any]] = {}
    passing_worlds: list[str] = []

    for label, entry in run_out["worlds"].items():
        # Condition 1: all 3 bodies eval_acc >= 0.40, > random_eval_acc, probe > random_probe, !collapsed
        bodies_ok = all(
            b["eval_acc"] >= 0.40
            and b["oracle_gt_random_direct"] is True
            and b["oracle_gt_random_probe"] is True
            and b["latent_health"]["is_collapsed"] is False
            for b in entry["bodies"].values()
        )
        # Condition 2 & 3: unsupervised Consensus Ghost @0.60
        cg = entry["consensus_060"]
        if cg["available"]:
            st = cg["stats"]
            cons_ok = bool(
                st["lcc_ratio"] >= 0.95
                and st["isolated_ratio"] <= 0.05
                and cg["beats_max_raw_cal"] is True
                and cg["beats_max_null_cal"] is True
            )
            od = cg["ood_5w"]
            ndp_q = cg["rewired_nulls"]["degree_preserving"]["ood_5w"]["quadrant"]
            ner_q = cg["rewired_nulls"]["erdos_renyi"]["ood_5w"]["quadrant"]
            ood_ok = bool(
                drift_ok
                and od["quadrant"] == "unknown_frontier"
                and od["atlas_ood_ratio"] > 1.0
                and od["is_structured"] is True
                and ndp_q == "broken_noise"
                and ner_q == "broken_noise"
            )
        else:
            cons_ok = False
            ood_ok = False

        # Condition 4: zero string overlap across all splits
        overlap_ok = bool(entry["string_overlap_rate"] == 0.0)

        w_pass = bool(bodies_ok and cons_ok and ood_ok and overlap_ok)
        if w_pass:
            passing_worlds.append(label)
        per_world[label] = {
            "pass": w_pass,
            "bodies_ok": bool(bodies_ok),
            "consensus_060_ok": bool(cons_ok),
            "ood_060_ok": bool(ood_ok),
            "overlap_ok": bool(overlap_ok),
            "body_eval_accs": {
                bn: float(bv["eval_acc"]) for bn, bv in entry["bodies"].items()
            },
        }

    required_worlds = ["dihedral_n80_jump4", "dihedral_n80_jump3"]
    g4_pass = bool(all(per_world.get(w, {}).get("pass", False) for w in required_worlds))

    return {
        "W6A3-G4": {
            "pass": g4_pass,
            "required_worlds": required_worlds,
            "passing_worlds": passing_worlds,
            "max_axis1_threshold_drift_zero": drift_ok,
            "per_world": per_world,
        }
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Project Ghost Batch W6-A.3 mid-diameter D_n 5W OOD & Transformer depth diagnostics."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to write w6a3_dihedral_ood_diagnostics.json",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Execution device for 3-body training/eval.",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Enable bf16 autocast where supported.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = Path(args.output_dir)
    detector, atlas_audit = _load_5w_detector_copy()
    print(
        f"[W6-A.3] Loaded 5W Atlas copy (axis2_cauchy_scale={AXIS2_CAUCHY_SCALE}, "
        f"max_axis1_drift={atlas_audit['max_axis1_threshold_drift']:.3e})",
        flush=True,
    )

    run_out = _run_worlds(detector, device=args.device, use_bf16=bool(args.bf16))
    gates = _evaluate_gate_w6a3_g4(atlas_audit, run_out)

    elapsed_total = float(time.perf_counter() - t_start)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": _utc_now_iso(),
        "total_elapsed_sec": elapsed_total,
        "atlas_5w_audit": atlas_audit,
        "diagnostics": run_out,
        "gates": gates,
    }
    out_path = _atomic_write_json(out_dir / DIAG_FILENAME, payload)

    print("\n=== W6-A.3 GATE SUMMARY ===", flush=True)
    for gname, ginfo in gates.items():
        status = "PASS" if ginfo["pass"] else "FAIL"
        print(f"  {gname}: {status} (passing={ginfo['passing_worlds']})", flush=True)
    print(f"Saved diagnostics to: {out_path} ({elapsed_total:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
