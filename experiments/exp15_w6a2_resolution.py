"""Batch W6-A.2 Resolution Script: World #6 (Finite Groups) blocker resolution.

Targets ONLY the two W6-A blockers (leaving W6-A artifacts immutable as ``before``):
- Part A (``W6A2-G3``): Track G Mode 1 & commutator separation on all 6 W6-A Part 2
  candidates with ``ensure_transition_cover=True`` (``transition_edge_coverage == 1.0``,
  ``string_overlap_rate == 0.0``).
- Part B (``W6A2-G4``): 3-body generalization & Consensus Ghost on 3 worlds
  (``dihedral_n80_jump11``, ``s4_x_z7``, ``symmetric_s5``) with ``seq_len=12``,
  ``pool_size=9000``, upgraded 3-block dilated ``GroupPairCNNBody``, dropout
  regularization on all 3 bodies, unsupervised ``select_best_ghost_layers()`` evaluated
  at ``min_agreement=0.60`` (primary) and ``0.66`` (sensitivity), plus a diagnostic-only
  ``latent``-fixed Consensus Ghost reference table (never used for gates).

Zero bare ``assert`` statements and zero ``pickle`` imports.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile
import time
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
    check_representation_health,
    evaluate_frozen_classification_probe,
    make_rewired_null_ghost,
)
from ghost.runtime import RuntimePrecisionConfig, resolve_runtime
from ghost.substrate import (
    ActionTransportConfig,
    ActionTypedSheafExecutor,
    load_executor_safetensors,
    save_executor_safetensors,
)
from ghost.worlds.group import FiniteGroupParams, FiniteGroupWorld

SCHEMA_VERSION = "exp15_w6a2_resolution_diagnostics.v1"
OOD_5W_PATH = _REPO_ROOT / "artifacts" / "exp11_dyck_ood" / "ood_detector_5world.json"
DEFAULT_OUTPUT_DIR = _REPO_ROOT / "artifacts" / "exp15_group_ood"
DIAG_FILENAME = "w6a2_resolution_diagnostics.json"

WORLD_SEED = 42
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
    "transformer": 0.10,
    "gru": 0.10,
    "pair_cnn": 0.15,
}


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


def _verify_transitions_exact(world: FiniteGroupWorld, trans: dict[str, Any]) -> bool:
    mul_table = world.mul_table
    st = trans["state_t"]
    act = trans["action"]
    sn = trans["state_next"]
    if st.shape[0] == 0:
        return False
    expected = mul_table[st, act]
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


def _build_part_a_specs() -> list[tuple[str, FiniteGroupParams, int, int, bool]]:
    """Same 6 W6-A Part 2 candidates with ``ensure_transition_cover=True``."""
    return [
        (
            "dihedral_n80_std",
            FiniteGroupParams(
                group_family="dihedral",
                order_n=80,
                seq_len=44,
                world_seed=WORLD_SEED,
                pool_size=1200,
                ensure_transition_cover=True,
            ),
            700,
            250,
            True,
        ),
        (
            "dihedral_n80_jump11",
            FiniteGroupParams(
                group_family="dihedral",
                order_n=80,
                extra_rot_step=11,
                seq_len=16,
                world_seed=WORLD_SEED,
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
                world_seed=WORLD_SEED,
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
                world_seed=WORLD_SEED,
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
                world_seed=WORLD_SEED,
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
                world_seed=WORLD_SEED,
                pool_size=1400,
                ensure_transition_cover=True,
            ),
            900,
            250,
            True,
        ),
    ]


def _run_part_a() -> dict[str, Any]:
    print("[W6-A.2] Part A: Track G Mode 1 & commutator separation (ensure_transition_cover=True)...", flush=True)
    specs = _build_part_a_specs()
    results: dict[str, Any] = {}

    for idx, (label, params, ghost_sz, eval_sz, is_non_abelian) in enumerate(specs):
        t0 = time.perf_counter()
        world = FiniteGroupWorld(params)
        splits = world.sample_disjoint_splits(
            {
                "ghost_pool": ghost_sz,
                "train": 100,
                "probe_train": 100,
                "eval": eval_sz,
            },
            seed=WORLD_SEED + 200 * idx,
        )
        assert_disjoint_anchor_sets(splits)
        overlap = world.compute_string_overlap_rate(splits)

        trans_dict = world.render_transitions(splits["ghost_pool"])
        if not _verify_transitions_exact(world, trans_dict):
            raise RuntimeError(f"Transition verification failed for {label}.")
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
            seed=WORLD_SEED,
        )
        sh_deg = make_rewired_null_sheaf(
            sheaf, mode="degree_preserving", seed=WORLD_SEED + 1
        )
        sh_er = make_rewired_null_sheaf(sheaf, mode="erdos_renyi", seed=WORLD_SEED + 2)

        cfg_hh = ActionTransportConfig(stalk_dim=d, transport_mode="householder")
        cfg_sc = ActionTransportConfig(stalk_dim=d, transport_mode="scalar_diffusion")

        executors = {
            "matched": ActionTypedSheafExecutor(sheaf, config=cfg_hh, seed=WORLD_SEED),
            "scalar_diffusion": ActionTypedSheafExecutor(sheaf, config=cfg_sc, seed=WORLD_SEED),
            "rewired_deg": ActionTypedSheafExecutor(sh_deg, config=cfg_hh, seed=WORLD_SEED),
            "rewired_er": ActionTypedSheafExecutor(sh_er, config=cfg_hh, seed=WORLD_SEED),
        }

        eval_toks = world.get_tokens(splits["eval"])
        eval_actions = np.where(eval_toks == 0, -1, eval_toks - 1).astype(np.int64)
        eval_init = np.zeros(eval_toks.shape[0], dtype=np.int64)
        y_eval = world.render_targets(splits["eval"])["group_element"]

        accs: dict[str, float] = {}
        comm_norms: dict[str, float] = {}
        for cname, ex in executors.items():
            res = ex.predict_mode1_from_actions(eval_init, eval_actions)
            preds = res.predicted_anchor_indices.detach().cpu().numpy().astype(np.int64)
            accs[cname] = float(np.mean(preds == y_eval))
            comm_norms[cname] = float(ex.commutator_norm)

        rt_diff = _verify_executor_safetensors_roundtrip(
            executors["matched"], eval_init, eval_actions
        )
        elapsed = float(time.perf_counter() - t0)
        sheaf_comm = float(sheaf.commutator_norm())

        results[label] = {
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
            "mode1_accuracy": accs,
            "delta_vs_scalar": float(accs["matched"] - accs["scalar_diffusion"]),
            "sheaf_commutator_norm": float(sheaf_comm),
            "executor_commutator_norms": comm_norms,
            "safetensors_roundtrip_max_abs_diff": float(rt_diff),
            "elapsed_sec": elapsed,
        }
        print(
            f"  [{label:22s}] min_cov={world.min_transition_cover_size:3d} cov={edge_cov:.3f} "
            f"ovl={overlap:.3f} matched={accs['matched']:.3f} scalar={accs['scalar_diffusion']:.3f} "
            f"deg={accs['rewired_deg']:.3f} er={accs['rewired_er']:.3f} "
            f"comm={sheaf_comm:.4e} rt={rt_diff:.1e} ({elapsed:.2f}s)",
            flush=True,
        )

    return results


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


def _run_part_b(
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
        f"[W6-A.2] Part B: 3-body generalization & Consensus Ghost "
        f"(device={resolved_rt.device}, amp={resolved_rt.amp_enabled}, epochs={BODY_EPOCHS})...",
        flush=True,
    )

    rep_specs = [
        (
            "dihedral_n80_jump11",
            FiniteGroupParams(
                group_family="dihedral",
                order_n=80,
                extra_rot_step=11,
                seq_len=12,
                world_seed=WORLD_SEED,
                pool_size=9000,
            ),
        ),
        (
            "s4_x_z7",
            FiniteGroupParams(
                group_family="symmetric_s4_cyclic",
                cyclic_order=7,
                seq_len=12,
                world_seed=WORLD_SEED,
                pool_size=9000,
            ),
        ),
        (
            "symmetric_s5",
            FiniteGroupParams(
                group_family="symmetric_s5",
                seq_len=12,
                world_seed=WORLD_SEED,
                pool_size=9000,
            ),
        ),
    ]

    out_worlds: dict[str, Any] = {}
    total_body_sec = 0.0
    total_world_sec = 0.0

    for w_idx, (label, params) in enumerate(rep_specs):
        t0_w = time.perf_counter()
        world = FiniteGroupWorld(params)
        n_classes = int(world.n_total_states)
        n_ghost = min(160, n_classes)
        split_sizes = {"ghost": n_ghost, "train": 6400, "probe_train": 400, "eval": 400}
        splits = world.sample_disjoint_splits(split_sizes, seed=WORLD_SEED + 500 + w_idx * 100)
        assert_disjoint_anchor_sets(splits)
        overlap = world.compute_string_overlap_rate(splits)

        ghost_anchors = splits["ghost"]
        state_dist = world.get_state_distance_matrix(ghost_anchors)
        gt_chart = world.ground_truth_chart(ghost_anchors, k=KNN_K)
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
                    n_classes=n_classes,
                    dropout=BODY_DROPOUTS["transformer"],
                    init_seed=1000 + w_idx,
                ),
                GroupTransformerBody(
                    body_id=f"{label}_transformer_rand",
                    vocab_size=params.vocab_size,
                    seq_len=params.seq_len,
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
                    n_classes=n_classes,
                    dropout=BODY_DROPOUTS["gru"],
                    init_seed=2000 + w_idx,
                ),
                GroupGRUBody(
                    body_id=f"{label}_gru_rand",
                    input_dim=params.vocab_size,
                    seq_len=params.seq_len,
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
                    n_classes=n_classes,
                    dropout=BODY_DROPOUTS["pair_cnn"],
                    init_seed=3000 + w_idx,
                ),
                GroupPairCNNBody(
                    body_id=f"{label}_pair_cnn_rand",
                    in_channels=params.vocab_size + 3,
                    seq_len=params.seq_len,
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

        if cg_060["available"]:
            st = cg_060["stats"]
            od = cg_060["ood_5w"]
            print(
                f"  [{label}/SEL@0.60] layers={dict(selection.selected_layers)} "
                f"gt_cal={cg_060['gt_cal']:.3f} gt_f1={cg_060['gt_f1']:.3f} "
                f"LCC={st['lcc_ratio']:.3f} iso={st['isolated_ratio']:.3f} "
                f"deg={st['mean_degree']:.2f} d0={st['d0_share']:.3f} "
                f"raw={cg_060['beats_max_raw_cal']} null={cg_060['beats_max_null_cal']} "
                f"ood={od['quadrant']} (atlas={od['atlas_ood_ratio']:.2f}, z={od['struct_z_score']:.2f})",
                flush=True,
            )
        else:
            print(f"  [{label}/SEL@0.60] UNAVAILABLE ({cg_060.get('reason')})", flush=True)
        if cg_066["available"]:
            st66 = cg_066["stats"]
            print(
                f"  [{label}/SEL@0.66] gt_cal={cg_066['gt_cal']:.3f} gt_f1={cg_066['gt_f1']:.3f} "
                f"LCC={st66['lcc_ratio']:.3f} iso={st66['isolated_ratio']:.3f}",
                flush=True,
            )
        if cg_latent_ref["available"]:
            stl = cg_latent_ref["stats"]
            print(
                f"  [{label}/DIAG_LAT@0.60] gt_cal={cg_latent_ref['gt_cal']:.3f} "
                f"gt_f1={cg_latent_ref['gt_f1']:.3f} LCC={stl['lcc_ratio']:.3f} "
                f"iso={stl['isolated_ratio']:.3f}",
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
            "primary_min_agreement": float(PRIMARY_MIN_AGREEMENT),
            "sensitivity_min_agreement": float(SENSITIVITY_MIN_AGREEMENT),
            "seq_len": 12,
            "pool_size": 9000,
        },
        "worlds": out_worlds,
        "timing_summary": {
            "total_3body_fit_sec": float(total_body_sec),
            "avg_per_world_3body_fit_sec": avg_body_world_sec,
            "total_part_b_sec": float(total_world_sec),
            "avg_per_world_total_sec": avg_total_world_sec,
            "estimated_w6b_18runs_total_minutes": est_w6b_18runs_min,
            "estimated_w6b_18runs_fit_only_minutes": est_w6b_fit_only_18runs_min,
            "recommended_w6b_env": ("cpu" if est_w6b_18runs_min <= 25.0 else "colab_gpu"),
        },
    }


def _evaluate_gates(
    part_a: dict[str, Any],
    part_b: dict[str, Any],
) -> dict[str, Any]:
    # W6A2-G3: all 6 candidates cov=1.0, overlap=0.0, rt=0.0;
    # non-abelian 5: matched >= 0.95, delta_vs_scalar >= 0.50, beats both rewired nulls, comm > 1.0;
    # abelian control: matched >= 0.95, comm < 1e-6.
    g3_basic_checks: dict[str, bool] = {}
    g3_mode1_checks: dict[str, bool] = {}
    g3_comm_checks: dict[str, bool] = {}
    for label, entry in part_a.items():
        accs = entry["mode1_accuracy"]
        g3_basic_checks[label] = bool(
            entry["string_overlap_rate"] == 0.0
            and entry["transition_edge_coverage"] == 1.0
            and entry["safetensors_roundtrip_max_abs_diff"] == 0.0
        )
        if entry["is_non_abelian"]:
            g3_mode1_checks[label] = bool(
                accs["matched"] >= 0.95
                and (accs["matched"] - accs["scalar_diffusion"]) >= 0.50
                and accs["matched"] > accs["rewired_deg"]
                and accs["matched"] > accs["rewired_er"]
            )
            g3_comm_checks[label] = bool(entry["sheaf_commutator_norm"] > 1.0)
        else:
            g3_mode1_checks[label] = bool(accs["matched"] >= 0.95)
            g3_comm_checks[label] = bool(entry["sheaf_commutator_norm"] < 1e-6)

    g3_pass = bool(
        len(part_a) == 6
        and all(g3_basic_checks.values())
        and all(g3_mode1_checks.values())
        and all(g3_comm_checks.values())
    )

    # W6A2-G4 (strictly evaluated @0.60 using unsupervised select_best_ghost_layers()):
    # >= 2 of 3 worlds (including dihedral_n80_jump11) must satisfy all 3 conditions.
    g4_per_world: dict[str, dict[str, Any]] = {}
    passing_worlds: list[str] = []
    for label, entry in part_b["worlds"].items():
        body_ok = all(
            b["oracle_gt_random_direct"]
            and b["oracle_gt_random_probe"]
            and (b["latent_health"]["is_collapsed"] is False)
            and b["eval_acc"] >= 0.30
            for b in entry["bodies"].values()
        )
        cg = entry["consensus_060"]
        if cg["available"]:
            st = cg["stats"]
            cons_ok = bool(
                st["lcc_ratio"] >= 0.95
                and st["isolated_ratio"] <= 0.05
                and cg["beats_max_null_cal"] is True
                and cg["beats_max_raw_cal"] is True
            )
            ood_ok = bool(
                cg["ood_5w"]["quadrant"] == "unknown_frontier"
                and cg["rewired_nulls"]["degree_preserving"]["ood_5w"]["quadrant"] == "broken_noise"
                and cg["rewired_nulls"]["erdos_renyi"]["ood_5w"]["quadrant"] == "broken_noise"
            )
        else:
            cons_ok = False
            ood_ok = False

        w_pass = bool(body_ok and cons_ok and ood_ok)
        if w_pass:
            passing_worlds.append(label)
        g4_per_world[label] = {
            "pass": w_pass,
            "bodies_ok": bool(body_ok),
            "consensus_060_ok": bool(cons_ok),
            "ood_060_ok": bool(ood_ok),
            "body_eval_accs": {
                bn: float(bv["eval_acc"]) for bn, bv in entry["bodies"].items()
            },
        }

    g4_pass = bool(len(passing_worlds) >= 2 and "dihedral_n80_jump11" in passing_worlds)

    return {
        "W6A2-G3": {
            "pass": g3_pass,
            "basic_checks": g3_basic_checks,
            "mode1_checks": g3_mode1_checks,
            "commutator_checks": g3_comm_checks,
        },
        "W6A2-G4": {
            "pass": g4_pass,
            "passing_worlds": passing_worlds,
            "requires_dihedral_n80_jump11": True,
            "per_world": g4_per_world,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Project Ghost Batch W6-A.2 blocker resolution diagnostics."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to write w6a2_resolution_diagnostics.json",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Execution device for Part B body training/eval.",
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
        f"[W6-A.2] Loaded 5W Atlas copy (axis2_cauchy_scale={AXIS2_CAUCHY_SCALE}, "
        f"max_axis1_drift={atlas_audit['max_axis1_threshold_drift']:.3e})",
        flush=True,
    )

    part_a = _run_part_a()
    part_b = _run_part_b(detector, device=args.device, use_bf16=bool(args.bf16))
    gates = _evaluate_gates(part_a, part_b)

    elapsed_total = float(time.perf_counter() - t_start)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": _utc_now_iso(),
        "total_elapsed_sec": elapsed_total,
        "atlas_5w_audit": atlas_audit,
        "part_a_track_g_mode1": part_a,
        "part_b_bodies_consensus": part_b,
        "gates": gates,
    }
    out_path = _atomic_write_json(out_dir / DIAG_FILENAME, payload)

    print("\n=== W6-A.2 GATE SUMMARY ===", flush=True)
    for gname, ginfo in gates.items():
        status = "PASS" if ginfo["pass"] else "FAIL"
        print(f"  {gname}: {status}", flush=True)
    print(f"Saved diagnostics to: {out_path} ({elapsed_total:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
