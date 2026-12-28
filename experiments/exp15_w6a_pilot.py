"""Batch W6-A Pilot: World #6 Finite Groups (non-abelian & abelian controls).

Runs 4 fast CPU diagnostic parts before W6-B:
1. GT graph connectivity & frozen 5W Atlas 2-Axis OOD (axis2_cauchy_scale=1.5 copy,
   Axis 1 threshold drift Δ == 0.0) across all 9 group candidates + undirected
   isomorphism check between ``dihedral_n80_std`` and ``abelian_prism_n80_std``.
2. Track G Mode 1 teacher-free 0-backprop execution & non-abelian commutator
   separation (Matched vs Scalar Diffusion vs Rewired-Deg vs Rewired-ER) + exact
   ``safetensors`` roundtrip verification (``max_abs_diff == 0.0``).
3. Heterogeneous 3-Body CPU benchmark (``GroupTransformerBody``, ``GroupGRUBody``,
   ``GroupPairCNNBody``) & Consensus Ghost pilot on ``dihedral_n80_jump11`` and
   ``s4_x_z7``, including wall-clock CPU seconds and W6-B compute recommendation.
4. Track A standalone ``anchored_harmonic`` head compatibility check on
   ``dihedral_n80_jump11`` (``FixedBasisLoRATrunk`` + frozen ``OutputHead``).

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
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ghost.bodies.group import GroupGRUBody, GroupPairCNNBody, GroupTransformerBody
from ghost.bodies.group.common import compute_classification_metrics
from ghost.core import (
    ActionTypedGhostSheaf,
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

SCHEMA_VERSION = "exp15_w6a_pilot_diagnostics.v1"
OOD_5W_PATH = _REPO_ROOT / "artifacts" / "exp11_dyck_ood" / "ood_detector_5world.json"
DEFAULT_OUTPUT_DIR = _REPO_ROOT / "artifacts" / "exp15_group_ood"
DIAG_FILENAME = "w6a_pilot_diagnostics.json"

WORLD_SEED = 42
KNN_K = 10
METRIC = "cosine"
MIN_AGREEMENT = 0.66
N_PERM_CAL = 60
N_NULL_REWIRES = 25
AXIS2_CAUCHY_SCALE = 1.5
ANCHORED_HEAD_SEED = 500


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


def _chart_to_ghost_graph(chart: LocalChart, world_id: str) -> GhostGraph:
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for i in range(chart.n_anchors):
        for j_idx in range(chart.k):
            w = float(chart.weights[i, j_idx])
            if w > 0.0:
                edges.append((i, int(chart.neighbors[i, j_idx])))
                weights.append(w)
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


def _build_part1_specs() -> list[tuple[str, FiniteGroupParams, int]]:
    """Return ``(label, params, eval_n_anchors)`` for all 9 Part 1 candidates."""
    return [
        (
            "dihedral_n80_std",
            FiniteGroupParams(
                group_family="dihedral",
                order_n=80,
                extra_rot_step=None,
                seq_len=44,
                world_seed=WORLD_SEED,
                pool_size=640,
            ),
            160,
        ),
        (
            "dihedral_n80_jump7",
            FiniteGroupParams(
                group_family="dihedral",
                order_n=80,
                extra_rot_step=7,
                seq_len=16,
                world_seed=WORLD_SEED,
                pool_size=640,
            ),
            160,
        ),
        (
            "dihedral_n80_jump11",
            FiniteGroupParams(
                group_family="dihedral",
                order_n=80,
                extra_rot_step=11,
                seq_len=16,
                world_seed=WORLD_SEED,
                pool_size=640,
            ),
            160,
        ),
        (
            "dihedral_n100_jump13",
            FiniteGroupParams(
                group_family="dihedral",
                order_n=100,
                extra_rot_step=13,
                seq_len=16,
                world_seed=WORLD_SEED,
                pool_size=640,
            ),
            160,
        ),
        (
            "dihedral_n120_jump17",
            FiniteGroupParams(
                group_family="dihedral",
                order_n=120,
                extra_rot_step=17,
                seq_len=16,
                world_seed=WORLD_SEED,
                pool_size=640,
            ),
            160,
        ),
        (
            "abelian_prism_n80_std",
            FiniteGroupParams(
                group_family="dihedral_abelian_prism",
                order_n=80,
                extra_rot_step=None,
                seq_len=44,
                world_seed=WORLD_SEED,
                pool_size=640,
            ),
            160,
        ),
        (
            "cyclic_m160_std",
            FiniteGroupParams(
                group_family="cyclic",
                order_n=160,
                extra_rot_step=None,
                seq_len=84,
                world_seed=WORLD_SEED,
                pool_size=640,
            ),
            160,
        ),
        (
            "s4_x_z7",
            FiniteGroupParams(
                group_family="symmetric_s4_cyclic",
                cyclic_order=7,
                seq_len=16,
                world_seed=WORLD_SEED,
                pool_size=640,
            ),
            160,
        ),
        (
            "symmetric_s5",
            FiniteGroupParams(
                group_family="symmetric_s5",
                seq_len=16,
                world_seed=WORLD_SEED,
                pool_size=640,
            ),
            120,
        ),
    ]


def _run_part1(detector: TwoAxisOODDetector) -> dict[str, Any]:
    print("[W6-A] Part 1: 9-candidate GT connectivity & 5W Atlas 2-Axis OOD...", flush=True)
    specs = _build_part1_specs()
    results: dict[str, Any] = {}
    gt_graphs_for_iso: dict[str, GhostGraph] = {}

    for idx, (label, params, n_ghost) in enumerate(specs):
        world = FiniteGroupWorld(params)
        splits = world.sample_disjoint_splits(
            {"ghost": n_ghost, "train": 160, "probe_train": 80, "eval": 80},
            seed=WORLD_SEED + 100 * idx,
        )
        assert_disjoint_anchor_sets(splits)
        overlap = world.compute_string_overlap_rate(splits)
        trans_ok = _verify_transitions_exact(world, world.render_transitions(splits["ghost"]))

        ghost_anchors = splits["ghost"]
        state_dist = world.get_state_distance_matrix(ghost_anchors)
        gt_chart = world.ground_truth_chart(ghost_anchors, k=KNN_K)
        gt_ghost = _chart_to_ghost_graph(gt_chart, world.world_id)
        stats = _compute_undirected_graph_stats(gt_ghost, state_dist)
        ood = _score_two_axis(detector, gt_ghost, seed=7000 + idx * 100)

        gt_graphs_for_iso[label] = gt_ghost
        results[label] = {
            "world_id": world.world_id,
            "params": params.to_dict(),
            "n_total_states": int(world.n_total_states),
            "n_generators": int(world.n_generators),
            "diameter": int(world.diameter),
            "n_ghost_anchors": int(n_ghost),
            "string_overlap_rate": float(overlap),
            "transitions_exact": bool(trans_ok),
            "gt_graph_stats": stats,
            "ood_5w": ood,
        }
        print(
            f"  [{label:22s}] |G|={world.n_total_states:3d} N={n_ghost:3d} diam={world.diameter:2d} "
            f"LCC={stats['lcc_ratio']:.3f} deg={stats['mean_degree']:.2f} d0={stats['d0_share']:.3f} "
            f"atlas={ood['atlas_ood_ratio']:.3f} (loc={ood['local_block_ood_ratio']:.3f} "
            f"geo={ood['geodesic_block_ood_ratio']:.3f}) z={ood['struct_z_score']:.2f} "
            f"quad={ood['quadrant']}",
            flush=True,
        )

    # Check undirected GT graph isomorphism & Axis 1 numerical identity between D_80 std and Z_80 x Z_2 std
    d80 = results["dihedral_n80_std"]["ood_5w"]
    prism = results["abelian_prism_n80_std"]["ood_5w"]
    adj_d80 = np.asarray(gt_graphs_for_iso["dihedral_n80_std"].adjacency_indices, dtype=np.int64)
    adj_prism = np.asarray(
        gt_graphs_for_iso["abelian_prism_n80_std"].adjacency_indices, dtype=np.int64
    )
    iso_check = {
        "axis1_atlas_ood_ratio_abs_diff": float(
            abs(d80["atlas_ood_ratio"] - prism["atlas_ood_ratio"])
        ),
        "axis1_local_block_abs_diff": float(
            abs(d80["local_block_ood_ratio"] - prism["local_block_ood_ratio"])
        ),
        "axis1_geodesic_block_abs_diff": float(
            abs(
                float(d80["geodesic_block_ood_ratio"])
                - float(prism["geodesic_block_ood_ratio"])
            )
        ),
        "dihedral_n80_edges": int(adj_d80.shape[0]),
        "prism_n80_edges": int(adj_prism.shape[0]),
        "numerically_identical_axis1": bool(
            abs(d80["atlas_ood_ratio"] - prism["atlas_ood_ratio"]) <= 1e-12
            and abs(d80["local_block_ood_ratio"] - prism["local_block_ood_ratio"]) <= 1e-12
            and abs(
                float(d80["geodesic_block_ood_ratio"])
                - float(prism["geodesic_block_ood_ratio"])
            )
            <= 1e-12
        ),
    }

    return {
        "candidates": results,
        "dihedral_vs_abelian_prism_isomorphism": iso_check,
    }


def _build_part2_specs() -> list[tuple[str, FiniteGroupParams, int, int, bool]]:
    """Return ``(label, params, ghost_pool_size, eval_size, is_non_abelian)``."""
    return [
        (
            "dihedral_n80_std",
            FiniteGroupParams(
                group_family="dihedral",
                order_n=80,
                seq_len=44,
                world_seed=WORLD_SEED,
                pool_size=1200,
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
            ),
            900,
            250,
            True,
        ),
    ]


def _run_part2() -> dict[str, Any]:
    print("[W6-A] Part 2: Track G Mode 1 (0-backprop) & commutator separation...", flush=True)
    specs = _build_part2_specs()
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
            f"  [{label:22s}] cov={edge_cov:.3f} matched={accs['matched']:.3f} "
            f"scalar={accs['scalar_diffusion']:.3f} deg={accs['rewired_deg']:.3f} "
            f"er={accs['rewired_er']:.3f} comm={sheaf_comm:.4e} rt={rt_diff:.1e} ({elapsed:.2f}s)",
            flush=True,
        )

    return results


def _run_part3(detector: TwoAxisOODDetector) -> dict[str, Any]:
    print("[W6-A] Part 3: Heterogeneous 3-Body CPU benchmark & Consensus Ghost...", flush=True)
    rep_specs = [
        (
            "dihedral_n80_jump11",
            FiniteGroupParams(
                group_family="dihedral",
                order_n=80,
                extra_rot_step=11,
                seq_len=16,
                world_seed=WORLD_SEED,
                pool_size=3600,
            ),
        ),
        (
            "s4_x_z7",
            FiniteGroupParams(
                group_family="symmetric_s4_cyclic",
                cyclic_order=7,
                seq_len=16,
                world_seed=WORLD_SEED,
                pool_size=3600,
            ),
        ),
    ]
    split_sizes = {"ghost": 160, "train": 2400, "probe_train": 320, "eval": 400}
    body_epochs = 28
    rt_cfg = RuntimePrecisionConfig(device="cpu", use_bf16=False, deterministic=False, seed=WORLD_SEED)

    out_worlds: dict[str, Any] = {}
    total_body_sec = 0.0
    for w_idx, (label, params) in enumerate(rep_specs):
        world = FiniteGroupWorld(params)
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
        n_classes = int(world.n_total_states)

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
                    init_seed=1000 + w_idx,
                ),
                GroupTransformerBody(
                    body_id=f"{label}_transformer_rand",
                    vocab_size=params.vocab_size,
                    seq_len=params.seq_len,
                    n_classes=n_classes,
                    init_seed=1000 + w_idx,
                ),
                3e-3,
            ),
            (
                "gru",
                "onehot_seq",
                GroupGRUBody(
                    body_id=f"{label}_gru",
                    input_dim=params.vocab_size,
                    seq_len=params.seq_len,
                    n_classes=n_classes,
                    init_seed=2000 + w_idx,
                ),
                GroupGRUBody(
                    body_id=f"{label}_gru_rand",
                    input_dim=params.vocab_size,
                    seq_len=params.seq_len,
                    n_classes=n_classes,
                    init_seed=2000 + w_idx,
                ),
                4e-3,
            ),
            (
                "pair_cnn",
                "pair_grid",
                GroupPairCNNBody(
                    body_id=f"{label}_pair_cnn",
                    in_channels=params.vocab_size + 3,
                    seq_len=params.seq_len,
                    n_classes=n_classes,
                    init_seed=3000 + w_idx,
                ),
                GroupPairCNNBody(
                    body_id=f"{label}_pair_cnn_rand",
                    in_channels=params.vocab_size + 3,
                    seq_len=params.seq_len,
                    n_classes=n_classes,
                    init_seed=3000 + w_idx,
                ),
                3e-3,
            ),
        ]

        body_reports: dict[str, Any] = {}
        body_layer_charts: dict[str, dict[str, LocalChart]] = {}
        for b_idx, (b_name, v_name, body, rand_body, lr_val) in enumerate(body_defs):
            t0_b = time.perf_counter()
            train_rep = body.fit(
                train_views[v_name],
                train_y,
                seed=1100 + w_idx * 10 + b_idx,
                epochs=body_epochs,
                batch_size=64,
                lr=lr_val,
                betas=(0.9, 0.999),
                eps=1e-8,
                weight_decay=1e-4,
                grad_clip=5.0,
                warmup_epochs=2,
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

            body_reports[b_name] = {
                "body_id": body.body_id,
                "view_name": v_name,
                "parameter_count": int(body.spec().hyperparams["parameter_count"]),
                "epochs": int(body_epochs),
                "cpu_elapsed_sec": elapsed_b,
                "hyperparams": train_rep["hyperparams"],
                "init_weight_l2_norm": float(train_rep["init_weight_l2_norm"]),
                "final_weight_l2_norm": float(train_rep["final_weight_l2_norm"]),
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
                f"erank={health.effective_rank:.1f} ({elapsed_b:.1f}s)",
                flush=True,
            )

        selection = select_best_ghost_layers(
            body_layer_charts, n_permutations=N_PERM_CAL, seed=900 + w_idx
        )
        selected_charts = [
            body_layer_charts[bid][lname] for bid, lname in selection.selected_layers.items()
        ]
        cg_res = extract_consensus_ghost(
            world_id=world.world_id,
            charts=selected_charts,
            min_agreement=MIN_AGREEMENT,
            mutual=True,
            n_permutations=N_PERM_CAL,
            seed=920 + w_idx,
            body_reliability_weights=selection.body_reliability_weights,
        )
        if cg_res.ghost is None:
            raise RuntimeError(f"Consensus ghost extraction returned None for {label}.")
        cg = cg_res.ghost
        cg_stats = _compute_undirected_graph_stats(cg, state_dist)
        cg_prf = evaluate_ghost_against_ground_truth(cg, gt_chart)
        cg_chart = _ghost_to_local_chart(cg, f"{label}_consensus")
        cg_cal = calibrate_pair(cg_chart, gt_chart, n_permutations=N_PERM_CAL, seed=950 + w_idx)

        null_dp = make_rewired_null_ghost(
            cg, seed=5000 + w_idx * 10, mode="degree_preserving", n_swaps_factor=10
        )
        null_er = make_rewired_null_ghost(
            cg, seed=5001 + w_idx * 10, mode="erdos_renyi", n_swaps_factor=10
        )
        null_dp_cal = calibrate_pair(
            _ghost_to_local_chart(null_dp, "null_dp"),
            gt_chart,
            n_permutations=N_PERM_CAL,
            seed=960 + w_idx,
        )
        null_er_cal = calibrate_pair(
            _ghost_to_local_chart(null_er, "null_er"),
            gt_chart,
            n_permutations=N_PERM_CAL,
            seed=970 + w_idx,
        )
        null_dp_f1 = float(evaluate_ghost_against_ground_truth(null_dp, gt_chart)["f1"])
        null_er_f1 = float(evaluate_ghost_against_ground_truth(null_er, gt_chart)["f1"])
        max_null_cal = max(float(null_dp_cal.calibrated_score), float(null_er_cal.calibrated_score))
        max_null_f1 = max(null_dp_f1, null_er_f1)

        cg_ood = _score_two_axis(detector, cg, seed=8000 + w_idx * 100)
        ndp_ood = _score_two_axis(detector, null_dp, seed=8500 + w_idx * 100)
        ner_ood = _score_two_axis(detector, null_er, seed=8700 + w_idx * 100)

        out_worlds[label] = {
            "world_id": world.world_id,
            "n_total_states": int(n_classes),
            "string_overlap_rate": float(overlap),
            "bodies": body_reports,
            "selected_layers": dict(selection.selected_layers),
            "consensus_ghost": {
                "gt_cal": float(cg_cal.calibrated_score),
                "gt_f1": float(cg_prf["f1"]),
                "precision": float(cg_prf["precision"]),
                "recall": float(cg_prf["recall"]),
                "stats": cg_stats,
                "ood_5w": cg_ood,
            },
            "raw_3_views": raw_scores,
            "max_raw_cal": float(max_raw_cal),
            "max_raw_f1": float(max_raw_f1),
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
        print(
            f"  [{label}/CONSENSUS] gt_cal={cg_cal.calibrated_score:.3f} gt_f1={cg_prf['f1']:.3f} "
            f"LCC={cg_stats['lcc_ratio']:.3f} iso={cg_stats['isolated_ratio']:.3f} "
            f"beats_raw={cg_cal.calibrated_score > max_raw_cal} "
            f"beats_null={cg_cal.calibrated_score > max_null_cal} "
            f"ood={cg_ood['quadrant']} (atlas={cg_ood['atlas_ood_ratio']:.2f}, z={cg_ood['struct_z_score']:.2f})",
            flush=True,
        )

    avg_world_sec = float(total_body_sec / max(len(rep_specs), 1))
    # Extrapolate full W6-B (assume 6 worlds/controls x 3 seeds = 18 runs at ~1.5x epochs)
    est_w6b_cpu_min = float((avg_world_sec * 1.5 * 18.0) / 60.0)
    recommendation = "cpu" if est_w6b_cpu_min <= 20.0 else "colab_gpu"

    return {
        "worlds": out_worlds,
        "cpu_benchmark_summary": {
            "total_3body_fit_sec": float(total_body_sec),
            "avg_per_world_3body_fit_sec": avg_world_sec,
            "body_epochs_pilot": int(body_epochs),
            "estimated_w6b_18runs_cpu_minutes": est_w6b_cpu_min,
            "recommended_w6b_env": recommendation,
        },
    }


def _run_part4() -> dict[str, Any]:
    print("[W6-A] Part 4: Track A anchored_harmonic standalone compatibility...", flush=True)
    t0 = time.perf_counter()
    params = FiniteGroupParams(
        group_family="dihedral",
        order_n=80,
        extra_rot_step=11,
        seq_len=16,
        world_seed=WORLD_SEED,
        pool_size=3600,
    )
    world = FiniteGroupWorld(params)
    splits = world.sample_disjoint_splits(
        {"ghost": 160, "train": 2400, "probe_train": 320, "eval": 400},
        seed=WORLD_SEED + 900,
    )
    assert_disjoint_anchor_sets(splits)

    tok_tr = world.get_tokens(splits["train"])
    tok_pr = world.get_tokens(splits["probe_train"])
    tok_ev = world.get_tokens(splits["eval"])
    y_tr = world.render_targets(splits["train"])["group_element"]
    y_pr = world.render_targets(splits["probe_train"])["group_element"]
    y_ev = world.render_targets(splits["eval"])["group_element"]
    n_classes = int(world.n_total_states)

    seed_runtime(WORLD_SEED + 1234)
    rt = resolve_runtime(RuntimePrecisionConfig(device="cpu", use_bf16=False, seed=WORLD_SEED + 1234))

    adapter = SequenceInputAdapter(
        vocab_size=params.vocab_size,
        d_model=64,
        max_seq_len=params.seq_len,
        seed=WORLD_SEED,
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
        seed=ANCHORED_HEAD_SEED,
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
            preds_ev = torch.argmax(logits_ev.float(), dim=-1).cpu().numpy().astype(np.int64)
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
        math.sqrt(sum(float(torch.sum(p.detach().double() ** 2).item()) for p in trainable_params))
    )
    opt = torch.optim.AdamW(
        trainable_params, lr=5e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4
    )
    epochs = 30
    batch_size = 64
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2.5e-4)
    np_rng = np.random.default_rng(WORLD_SEED + 1234)
    n_train = int(x_tr_t.shape[0])

    trunk.train()
    final_loss = 0.0
    for _ in range(epochs):
        perm = np_rng.permutation(n_train)
        ep_loss = 0.0
        for start in range(0, n_train, batch_size):
            idx = torch.from_numpy(perm[start : start + batch_size].astype(np.int64)).to(rt.device)
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                h_in = adapter(x_tr_t[idx])
            z = trunk(h_in)
            logits = head(z)
            loss = F.cross_entropy(logits.float(), y_tr_t[idx])
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError("Non-finite loss in Track A anchored_harmonic fit.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
            opt.step()
            ep_loss += float(loss.item()) * int(idx.shape[0])
        sched.step()
        final_loss = ep_loss / float(n_train)

    final_lora_l2 = float(
        math.sqrt(sum(float(torch.sum(p.detach().double() ** 2).item()) for p in trainable_params))
    )
    direct_acc, probe_acc, health_dict = _eval_track_a()
    elapsed = float(time.perf_counter() - t0)

    print(
        f"  [track_a/anchored_harmonic] direct={direct_acc:.3f} (rand={rand_direct:.3f}) "
        f"probe={probe_acc:.3f} (rand={rand_probe:.3f}) lora_l2={final_lora_l2:.2f} "
        f"erank={health_dict['effective_rank']:.1f} collapsed={health_dict['is_collapsed']} ({elapsed:.1f}s)",
        flush=True,
    )

    return {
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
        "elapsed_sec": elapsed,
    }


def _evaluate_gates(
    atlas_audit: dict[str, Any],
    part1: dict[str, Any],
    part2: dict[str, Any],
    part3: dict[str, Any],
    part4: dict[str, Any],
) -> dict[str, Any]:
    # W6A-G1: connectivity, d0=0, overlap=0, exact transitions across |G| >= 160 candidates
    cands = part1["candidates"]
    g1_checks: dict[str, bool] = {}
    for label, entry in cands.items():
        if int(entry["n_total_states"]) >= 160:
            st = entry["gt_graph_stats"]
            g1_checks[label] = bool(
                st["lcc_ratio"] == 1.0
                and st["isolated_ratio"] == 0.0
                and st["d0_share"] == 0.0
                and entry["string_overlap_rate"] == 0.0
                and entry["transitions_exact"] is True
                and int(entry["n_ghost_anchors"]) == 160
            )
    g1_pass = bool(all(g1_checks.values()) and len(g1_checks) > 0)

    # W6A-G2: >= 2 non-abelian candidates in Quadrant II (unknown_frontier) + zero Axis 1 drift
    non_abelian_q2 = [
        label
        for label, entry in cands.items()
        if entry["params"]["group_family"] in ("dihedral", "symmetric_s4", "symmetric_s4_cyclic", "symmetric_s5")
        and entry["ood_5w"]["quadrant"] == "unknown_frontier"
        and entry["ood_5w"]["atlas_ood_ratio"] > 1.0
        and entry["ood_5w"]["struct_z_score"] >= 3.0
    ]
    g2_pass = bool(
        len(non_abelian_q2) >= 2 and atlas_audit["max_axis1_threshold_drift"] == 0.0
    )

    # W6A-G3: Mode 1 matched >= 0.90 & beats all controls (delta vs scalar >= 0.50),
    # commutator separation (abelian < 1e-6, non-abelian > 1.0), safetensors roundtrip == 0.0
    g3_mode1_checks: dict[str, bool] = {}
    g3_comm_checks: dict[str, bool] = {}
    g3_rt_checks: dict[str, bool] = {}
    for label, entry in part2.items():
        accs = entry["mode1_accuracy"]
        g3_rt_checks[label] = bool(entry["safetensors_roundtrip_max_abs_diff"] == 0.0)
        if entry["is_non_abelian"]:
            g3_mode1_checks[label] = bool(
                accs["matched"] >= 0.90
                and accs["matched"] > accs["rewired_deg"]
                and accs["matched"] > accs["rewired_er"]
                and (accs["matched"] - accs["scalar_diffusion"]) >= 0.50
            )
            g3_comm_checks[label] = bool(entry["sheaf_commutator_norm"] > 1.0)
        else:
            g3_comm_checks[label] = bool(entry["sheaf_commutator_norm"] < 1e-6)
    g3_pass = bool(
        all(g3_mode1_checks.values())
        and all(g3_comm_checks.values())
        and all(g3_rt_checks.values())
    )

    # W6A-G4: 3 bodies all oracle > random, consensus LCC >= 0.95, iso <= 0.05, beats_max_null
    g4_checks: dict[str, bool] = {}
    for label, entry in part3["worlds"].items():
        all_bodies_ok = all(
            b["oracle_gt_random_direct"] and b["oracle_gt_random_probe"]
            for b in entry["bodies"].values()
        )
        cg_st = entry["consensus_ghost"]["stats"]
        g4_checks[label] = bool(
            all_bodies_ok
            and cg_st["lcc_ratio"] >= 0.95
            and cg_st["isolated_ratio"] <= 0.05
            and entry["beats_max_null_cal"] is True
        )
    g4_pass = bool(all(g4_checks.values()) and len(g4_checks) > 0)

    # W6A-G5: Track A anchored_harmonic direct > rand, probe > rand, not collapsed, finite
    g5_pass = bool(
        part4["direct_gt_random"]
        and part4["probe_gt_random"]
        and part4["trained"]["health"]["is_collapsed"] is False
        and math.isfinite(part4["final_lora_l2_norm"])
        and math.isfinite(part4["final_train_loss"])
    )

    return {
        "W6A-G1": {"pass": g1_pass, "per_candidate": g1_checks},
        "W6A-G2": {
            "pass": g2_pass,
            "non_abelian_unknown_frontier": non_abelian_q2,
            "max_axis1_threshold_drift": float(atlas_audit["max_axis1_threshold_drift"]),
        },
        "W6A-G3": {
            "pass": g3_pass,
            "mode1_checks": g3_mode1_checks,
            "commutator_checks": g3_comm_checks,
            "roundtrip_checks": g3_rt_checks,
        },
        "W6A-G4": {"pass": g4_pass, "per_world": g4_checks},
        "W6A-G5": {"pass": g5_pass},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Project Ghost Batch W6-A diagnostic pilot.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to write w6a_pilot_diagnostics.json",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = Path(args.output_dir)
    detector, atlas_audit = _load_5w_detector_copy()
    print(
        f"[W6-A] Loaded 5W Atlas copy (axis2_cauchy_scale={AXIS2_CAUCHY_SCALE}, "
        f"max_axis1_drift={atlas_audit['max_axis1_threshold_drift']:.3e})",
        flush=True,
    )

    part1 = _run_part1(detector)
    part2 = _run_part2()
    part3 = _run_part3(detector)
    part4 = _run_part4()
    gates = _evaluate_gates(atlas_audit, part1, part2, part3, part4)

    elapsed_total = float(time.perf_counter() - t_start)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": _utc_now_iso(),
        "total_elapsed_sec": elapsed_total,
        "atlas_5w_audit": atlas_audit,
        "part1_gt_ood": part1,
        "part2_track_g_mode1": part2,
        "part3_bodies_consensus": part3,
        "part4_track_a_harmonic": part4,
        "gates": gates,
    }
    out_path = _atomic_write_json(out_dir / DIAG_FILENAME, payload)

    print("\n=== W6-A GATE SUMMARY ===", flush=True)
    for gname, ginfo in gates.items():
        status = "PASS" if ginfo["pass"] else "FAIL"
        print(f"  {gname}: {status}", flush=True)
    print(f"Saved diagnostics to: {out_path} ({elapsed_total:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
