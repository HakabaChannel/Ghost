"""Project Ghost Phase 4 (M8B): Modular Arithmetic Grokking 3-View Consensus Ghost Dynamics.

Tracks three heterogeneous Bodies (ModTransformerBody, ModOneHotMLPBody, ModBinaryMLPBody)
over a common 0 -> 6000 step trajectory on Z_p modular addition under two conditions:
  1. Grokking condition (weight decay > 0)
  2. Non-Grokking memorization control (weight decay = 0.0)

Plus two-tier null controls (wd=0 + ER / degree-preserving rewired nulls),
layer-wise T^2 -> S^1 geometry transition diagnostics, third-world Atlas & BodyRegistry
persistence, and 3-world (Pendulum vs Lorenz vs Modular) fingerprint comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ghost.bodies.modular import (
    ModBinaryMLPBody,
    ModOneHotMLPBody,
    ModTransformerBody,
)
from ghost.bodies.registry import load_body_registry_entry, save_body_registry_entry
from ghost.core.knn import build_local_chart
from ghost.core.null_calibration import calibrate_pair
from ghost.core.types import BodyRegistryEntry, EmbeddingBundle, GhostGraph, LocalChart
from ghost.eval import (
    compute_ghost_fingerprint,
    evaluate_chart_against_ground_truth,
    evaluate_ghost_against_ground_truth,
    linear_cka,
    run_alignment_probe,
    run_layer_convergence_probe,
)
from ghost.genesis.null_graphs import make_rewired_null_ghost
from ghost.viz.grokking_viewer import (
    plot_grokking_phase_transition_dynamics,
    plot_layer_s1_vs_t2_and_convergence,
    plot_s1_circle_ghost_topology,
    plot_three_world_atlas_comparison,
    plot_wd_vs_null_and_rewired_control,
    render_grokking_html_report,
)
from ghost.worlds.modular import ModularArithWorld

_EPS = 1e-12

DEFAULT_FULL_CHECKPOINT_STEPS: tuple[int, ...] = (
    0,
    100,
    200,
    400,
    700,
    1000,
    1500,
    2000,
    2500,
    3000,
    3500,
    4000,
    4500,
    5000,
    5500,
    6000,
)
DEFAULT_QUICK_CHECKPOINT_STEPS: tuple[int, ...] = (0, 200, 400, 600, 800)


def compute_fourier_circle_metrics(
    embeddings: np.ndarray,
    targets: np.ndarray,
    p: int,
) -> dict[str, float]:
    """Compute pure-NumPy 1D Fourier circle concentration metrics over residue class means.

    For each residue class ``c in {0, ..., p - 1}``, computes the mean embedding vector
    ``h_bar(c) in R^D``, applies a real 1D FFT (``np.fft.rfft``) along the class axis,
    drops the DC component (``freq=0``), aggregates power across all embedding dimensions
    ``P_k = sum_d |h_hat(k, d)|^2``, and normalizes ``q_k = P_k / sum_j P_j``.

    Returns safely zeroed metrics if total non-DC power is zero or non-finite.
    """
    if isinstance(p, bool) or not isinstance(p, (int, np.integer)) or int(p) < 3:
        raise ValueError(f"p must be an integer >= 3 (got {p!r}).")
    p_val = int(p)

    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] < 1 or emb.shape[1] < 1:
        raise ValueError(f"embeddings must be 2D (N >= 1, D >= 1), got shape {emb.shape}.")
    if not bool(np.all(np.isfinite(emb))):
        raise ValueError("embeddings must contain only finite values.")

    tgt = np.asarray(targets)
    if np.issubdtype(tgt.dtype, np.bool_) or not np.issubdtype(tgt.dtype, np.integer):
        raise ValueError(f"targets must have integer dtype (got {tgt.dtype}).")
    tgt_i = tgt.astype(np.int64, copy=False)
    if tgt_i.ndim != 1 or tgt_i.shape[0] != emb.shape[0]:
        raise ValueError(
            f"targets must be 1D of length N={emb.shape[0]} (got shape {tgt_i.shape})."
        )
    if bool(np.any(tgt_i < 0)) or bool(np.any(tgt_i >= p_val)):
        raise ValueError(f"targets must be in [0, {p_val}).")

    dim = emb.shape[1]
    global_mean = np.mean(emb, axis=0)
    class_means = np.empty((p_val, dim), dtype=np.float64)
    for c in range(p_val):
        mask = tgt_i == c
        if bool(np.any(mask)):
            class_means[c] = np.mean(emb[mask], axis=0)
        else:
            class_means[c] = global_mean

    # Real 1D FFT along residue class axis; drop DC component (freq=0).
    fft_vals = np.fft.rfft(class_means, axis=0)[1:]
    if fft_vals.shape[0] == 0:
        return {
            "top5_energy_ratio": 0.0,
            "top1_energy_ratio": 0.0,
            "ipr": 0.0,
            "effective_frequencies": 0.0,
        }

    power = np.sum(np.abs(fft_vals) ** 2, axis=1)
    total_power = float(np.sum(power))
    if not math.isfinite(total_power) or total_power <= _EPS:
        return {
            "top5_energy_ratio": 0.0,
            "top1_energy_ratio": 0.0,
            "ipr": 0.0,
            "effective_frequencies": 0.0,
        }

    q = power / total_power
    q_sorted = np.sort(q)[::-1]
    top1 = float(q_sorted[0])
    top5 = float(np.sum(q_sorted[: min(5, int(q_sorted.shape[0]))]))
    ipr = float(np.sum(q * q))
    eff_freq = float(1.0 / ipr) if ipr > _EPS else 0.0

    return {
        "top5_energy_ratio": float(np.clip(top5, 0.0, 1.0)),
        "top1_energy_ratio": float(np.clip(top1, 0.0, 1.0)),
        "ipr": float(np.clip(ipr, 0.0, 1.0)),
        "effective_frequencies": eff_freq,
    }


def ghost_to_local_chart(
    ghost: GhostGraph,
    *,
    source_id: str | None = None,
    layer_name: str = "consensus_ghost",
) -> LocalChart:
    """Convert a ``GhostGraph`` into a valid ``LocalChart`` for ``calibrate_pair``."""
    n = ghost.n_anchors
    adj_lists: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    seen_edges: set[tuple[int, int]] = set()
    for (u_raw, v_raw), w_raw in zip(ghost.adjacency_indices, ghost.edge_weights):
        u, v = int(u_raw), int(v_raw)
        if u == v or (u, v) in seen_edges:
            continue
        seen_edges.add((u, v))
        adj_lists[u].append((v, float(w_raw)))

    max_deg = max(1, max((len(lst) for lst in adj_lists), default=1))
    k_val = min(max_deg, n - 1)

    neighbors = np.empty((n, k_val), dtype=np.int64)
    weights = np.zeros((n, k_val), dtype=np.float64)

    for i in range(n):
        entries = adj_lists[i][:k_val]
        used: set[int] = {i}
        col = 0
        for dst, w in entries:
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
        source_id=ghost.world_id if source_id is None else source_id,
        layer_name=layer_name,
        anchor_ids=ghost.anchor_ids,
        k=k_val,
        neighbors=neighbors,
        weights=weights,
    )


def _calibrate_ghost_against_chart(
    ghost: GhostGraph | None,
    target_chart: LocalChart,
    *,
    n_permutations: int,
    seed: int,
    source_id: str = "ghost",
) -> dict[str, float]:
    if ghost is None:
        return {
            "raw_score": 0.0,
            "calibrated_score": 0.0,
            "z_score": 0.0,
            "p_value": 1.0,
        }
    g_chart = ghost_to_local_chart(ghost, source_id=source_id)
    res = calibrate_pair(
        g_chart,
        target_chart,
        n_permutations=n_permutations,
        seed=seed,
        mode="jaccard",
    )
    return {
        "raw_score": float(res.raw_score),
        "calibrated_score": float(res.calibrated_score),
        "z_score": float(res.z_score),
        "p_value": float(res.p_value),
    }


def _edge_weight_distribution(ghost: GhostGraph | None) -> dict[str, Any]:
    if ghost is None or ghost.n_edges == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "unique_ratios": {},
        }
    w = np.asarray(ghost.edge_weights, dtype=np.float64)
    rounded = np.round(w, 4)
    uniq, counts = np.unique(rounded, return_counts=True)
    total = float(w.shape[0])
    unique_ratios = {
        f"{float(u):.4f}": {
            "count": int(c),
            "fraction": float(c / total),
        }
        for u, c in zip(uniq, counts)
    }
    return {
        "mean": float(np.mean(w)),
        "std": float(np.std(w, ddof=0)),
        "min": float(np.min(w)),
        "max": float(np.max(w)),
        "unique_ratios": unique_ratios,
    }


def _serialize_atlas(
    atlas_id: str,
    world_id: str,
    ghost: GhostGraph | None,
    fingerprint_dict: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    if ghost is None:
        ghost_payload: dict[str, Any] | None = None
    else:
        ghost_payload = {
            "world_id": ghost.world_id,
            "anchor_ids": ghost.anchor_ids.tolist(),
            "source_ids": list(ghost.source_ids),
            "adjacency_indices": ghost.adjacency_indices.tolist(),
            "edge_weights": ghost.edge_weights.tolist(),
            "null_baseline_mean": float(ghost.null_baseline_mean),
            "null_baseline_std": float(ghost.null_baseline_std),
            "calibrated_alignment_score": float(ghost.calibrated_alignment_score),
        }
    return {
        "atlas_id": atlas_id,
        "world_id": world_id,
        "ghost_present": ghost is not None,
        "ghost": ghost_payload,
        "fingerprint": fingerprint_dict,
        "metadata": metadata,
    }


def _load_optional_summary(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _build_condition_bodies(
    *,
    p: int,
    world_id: str,
    condition_tag: str,
    steps: int,
    seed: int,
    weight_decay_override: float | None,
    quick: bool = False,
) -> list[tuple[str, str, Any, float, float]]:
    """Return list of ``(role, modality, body_instance, lr, weight_decay)``."""
    if quick:
        lr_trans, lr_onehot, lr_binary = 3e-3, 5e-3, 3e-3
        base_wd_trans, base_wd_onehot, base_wd_binary = 1.5, 2.0, 1.5
    else:
        lr_trans, lr_onehot, lr_binary = 1e-3, 3e-3, 1e-3
        base_wd_trans, base_wd_onehot, base_wd_binary = 1.0, 2.0, 1.0

    wd_trans = base_wd_trans if weight_decay_override is None else float(weight_decay_override)
    wd_onehot = base_wd_onehot if weight_decay_override is None else float(weight_decay_override)
    wd_binary = base_wd_binary if weight_decay_override is None else float(weight_decay_override)

    bodies: list[tuple[str, str, Any, float, float]] = [
        (
            "transformer",
            "tokens",
            ModTransformerBody(
                p=p,
                body_id=f"modular_p{p}_{condition_tag}_transformer",
                world_id=world_id,
                init_seed=seed,
                default_steps=steps,
                default_lr=lr_trans,
                default_weight_decay=wd_trans,
            ),
            lr_trans,
            wd_trans,
        ),
        (
            "onehot",
            "onehot",
            ModOneHotMLPBody(
                p=p,
                body_id=f"modular_p{p}_{condition_tag}_onehot",
                world_id=world_id,
                init_seed=seed,
                default_steps=steps,
                default_lr=lr_onehot,
                default_weight_decay=wd_onehot,
            ),
            lr_onehot,
            wd_onehot,
        ),
        (
            "binary",
            "binary",
            ModBinaryMLPBody(
                p=p,
                body_id=f"modular_p{p}_{condition_tag}_binary",
                world_id=world_id,
                init_seed=seed,
                default_steps=steps,
                default_lr=lr_binary,
                default_weight_decay=wd_binary,
            ),
            lr_binary,
            wd_binary,
        ),
    ]
    return bodies


def run_experiment(
    *,
    output_dir: str | Path = Path("artifacts/exp07_grokking"),
    artifacts_root: str | Path | None = None,
    pendulum_summary_path: str | Path | None = Path("artifacts/exp01_pendulum/summary.json"),
    lorenz_summary_path: str | Path | None = Path("artifacts/exp02_lorenz/summary.json"),
    quick: bool = False,
    p: int | None = None,
    n_eval: int | None = None,
    k: int | None = None,
    steps: int | None = None,
    checkpoint_steps: Sequence[int] | None = None,
    seed: int = 42,
    train_fraction: float | None = None,
    min_agreement: float = 0.66,  # >= 2/3 majority across 3 views (preserves both 2/3 and 3/3 weights)
    metric: str = "cosine",
) -> dict[str, Any]:
    """Run the full Phase 4 M8B Grokking 3-view Consensus Ghost experiment."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Keep --quick artifacts isolated inside output_dir so production artifacts/ stays clean.
    if artifacts_root is not None:
        art_root = Path(artifacts_root)
    elif quick:
        art_root = out_dir
    else:
        art_root = out_dir.parent

    atlases_dir = art_root / "atlases"
    registry_dir = art_root / "body_registry"
    atlases_dir.mkdir(parents=True, exist_ok=True)
    registry_dir.mkdir(parents=True, exist_ok=True)

    if quick:
        p_val = 23 if p is None else int(p)
        n_eval_val = 120 if n_eval is None else int(n_eval)
        k_val = 10 if k is None else int(k)
        steps_val = 800 if steps is None else int(steps)
        train_frac_val = 0.5 if train_fraction is None else float(train_fraction)
        ckpt_steps = (
            DEFAULT_QUICK_CHECKPOINT_STEPS
            if checkpoint_steps is None
            else tuple(int(s) for s in checkpoint_steps)
        )
        n_perm_ckpt = 20
        n_perm_final = 40
        n_perm_layer = 25
    else:
        p_val = 59 if p is None else int(p)
        n_eval_val = 240 if n_eval is None else int(n_eval)
        k_val = 15 if k is None else int(k)
        steps_val = 6000 if steps is None else int(steps)
        train_frac_val = 0.4 if train_fraction is None else float(train_fraction)
        ckpt_steps = (
            DEFAULT_FULL_CHECKPOINT_STEPS
            if checkpoint_steps is None
            else tuple(int(s) for s in checkpoint_steps)
        )
        n_perm_ckpt = 100
        n_perm_final = 200
        n_perm_layer = 100

    # Ensure final step is always included in checkpoints.
    if steps_val not in ckpt_steps:
        ckpt_steps = tuple(sorted(set(ckpt_steps) | {steps_val}))

    # Step 1: Non-leaking World split & eval_anchors subsample (subset of val_anchors ONLY).
    world = ModularArithWorld(p=p_val, operation="add")
    train_anchors, val_anchors = world.sample_split_anchors(train_frac_val, seed=seed)
    n_eval_eff = min(n_eval_val, val_anchors.n_anchors)
    eval_anchors = world.subsample_anchors(val_anchors, n_eval_eff, seed=seed)

    train_views = world.render_views(train_anchors)
    train_targets = world.targets_for_anchors(train_anchors)

    val_views = world.render_views(val_anchors)
    val_targets = world.targets_for_anchors(val_anchors)

    eval_views = world.render_views(eval_anchors)
    eval_targets = world.targets_for_anchors(eval_anchors)

    eval_gt_s1 = world.ground_truth_chart(eval_anchors, k=k_val)
    eval_gt_t2 = world.torus_ground_truth_chart(eval_anchors, k=k_val)

    # Step 2: Train both conditions (grokking wd>0 and memorization wd=0.0) & collect latent bundles.
    condition_specs = (
        ("grokking", "grok", None),
        ("memorization", "mem", 0.0),
    )

    trained_bodies: dict[str, list[tuple[str, str, Any, float, float]]] = {}
    histories_by_cond: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}
    latent_ckpts_by_cond: dict[str, dict[int, dict[str, EmbeddingBundle]]] = {}
    train_times_by_cond: dict[str, dict[str, float]] = {}

    for cond_name, cond_tag, wd_override in condition_specs:
        bodies = _build_condition_bodies(
            p=p_val,
            world_id=world.world_id,
            condition_tag=cond_tag,
            steps=steps_val,
            seed=seed,
            weight_decay_override=wd_override,
            quick=quick,
        )
        trained_bodies[cond_name] = bodies
        histories_by_cond[cond_name] = {}
        latent_ckpts_by_cond[cond_name] = {s: {} for s in ckpt_steps}
        train_times_by_cond[cond_name] = {}

        for role, modality, body, lr, wd in bodies:
            eval_view_mod = eval_views[modality]

            def _make_cb(b_obj: Any, r_name: str, c_name: str, ev_view: Any) -> Any:
                def _cb(step_idx: int, _record: dict[str, Any], _model: Any) -> None:
                    # Non-leaking read-only embedding snapshot inside RNG-isolated callback.
                    bundle = b_obj.extract_embeddings(ev_view, ["latent"])["latent"]
                    latent_ckpts_by_cond[c_name][int(step_idx)][r_name] = bundle

                return _cb

            t0 = time.perf_counter()
            hist = body.fit_with_checkpoints(
                train_views[modality],
                train_targets,
                seed=seed,
                steps=steps_val,
                lr=lr,
                weight_decay=wd,
                checkpoint_steps=ckpt_steps,
                eval_view=val_views[modality],
                eval_targets=val_targets,
                checkpoint_callback=_make_cb(body, role, cond_name, eval_view_mod),
            )
            train_times_by_cond[cond_name][role] = float(time.perf_counter() - t0)
            histories_by_cond[cond_name][role] = {int(rec["step"]): rec for rec in hist}

    # Step 3: Evaluate 3-view Consensus Ghost & Fourier concentration at every checkpoint.
    trajectories: dict[str, list[dict[str, Any]]] = {}
    final_probes: dict[str, Any] = {}

    for cond_idx, (cond_name, _, _) in enumerate(condition_specs):
        cond_traj: list[dict[str, Any]] = []
        bodies = trained_bodies[cond_name]
        role_to_body_id = {role: body.body_id for role, _, body, _, _ in bodies}

        for step_pos, step_idx in enumerate(ckpt_steps):
            is_final = (step_idx == steps_val)
            n_perm_use = n_perm_final if is_final else n_perm_ckpt
            bundles_by_role = latent_ckpts_by_cond[cond_name][step_idx]
            bundles_by_id = {
                role_to_body_id[role]: bundles_by_role[role]
                for role in ("transformer", "onehot", "binary")
            }

            probe_seed = 7000 + cond_idx * 1000 + step_pos * 17
            probe = run_alignment_probe(
                world_id=world.world_id,
                bodies_embeddings=bundles_by_id,
                gt_chart=eval_gt_s1,
                k=k_val,
                metric=metric,
                min_agreement=min_agreement,
                n_permutations=n_perm_use,
                seed=probe_seed,
            )
            if is_final:
                final_probes[cond_name] = probe

            # Pairwise calibrated alignment keyed by canonical role pairs (e.g. transformer__vs__onehot)
            id_to_role = {bid: r for r, bid in role_to_body_id.items()}
            pairwise_cal_by_role: dict[str, float] = {}
            pairwise_cka_by_role: dict[str, float] = {}
            for (id_a, id_b), calib in probe.pairwise_calibrations.items():
                r_key = f"{id_to_role[id_a]}__vs__{id_to_role[id_b]}"
                pairwise_cal_by_role[r_key] = float(calib.calibrated_score)
                pairwise_cka_by_role[r_key] = float(probe.pairwise_linear_cka[(id_a, id_b)])

            body_records: dict[str, dict[str, Any]] = {}
            for r_idx, role in enumerate(("transformer", "onehot", "binary")):
                bid = role_to_body_id[role]
                ch = probe.charts[bid]
                s1_cal = calibrate_pair(
                    ch,
                    eval_gt_s1,
                    n_permutations=n_perm_use,
                    seed=probe_seed + 100 + r_idx,
                    mode="jaccard",
                )
                t2_cal = calibrate_pair(
                    ch,
                    eval_gt_t2,
                    n_permutations=n_perm_use,
                    seed=probe_seed + 200 + r_idx,
                    mode="jaccard",
                )
                fourier = compute_fourier_circle_metrics(
                    bundles_by_role[role].embeddings,
                    eval_targets,
                    p_val,
                )
                hist_rec = histories_by_cond[cond_name][role][step_idx]
                body_records[role] = {
                    "body_id": bid,
                    "train_acc": float(hist_rec["train_acc"]),
                    "train_loss": float(hist_rec["train_loss"]),
                    "val_acc": float(hist_rec["val_acc"]),
                    "val_loss": float(hist_rec["val_loss"]),
                    "weight_l2_norm": float(hist_rec["weight_l2_norm"]),
                    "gt_s1_cal": float(s1_cal.calibrated_score),
                    "gt_s1_z": float(s1_cal.z_score),
                    "gt_s1_f1": float(probe.body_gt_metrics[bid]["f1"]),
                    "gt_t2_cal": float(t2_cal.calibrated_score),
                    "fourier": fourier,
                }

            ghost_s1_cal = _calibrate_ghost_against_chart(
                probe.consensus.ghost,
                eval_gt_s1,
                n_permutations=n_perm_use,
                seed=probe_seed + 300,
                source_id=f"{cond_name}_step_{step_idx}_ghost",
            )

            cond_traj.append(
                {
                    "step": int(step_idx),
                    "mean_calibrated_alignment": float(probe.mean_calibrated_alignment),
                    "mean_raw_alignment": float(probe.mean_raw_alignment),
                    "mean_linear_cka": float(probe.mean_linear_cka),
                    "pairwise_calibrated_alignment": pairwise_cal_by_role,
                    "pairwise_linear_cka": pairwise_cka_by_role,
                    "ghost_present": probe.consensus.ghost is not None,
                    "ghost_directed_edges": (
                        int(probe.consensus.ghost.n_edges)
                        if probe.consensus.ghost is not None
                        else 0
                    ),
                    "ghost_undirected_edges": int(probe.fingerprint.n_edges),
                    "ghost_clustering_coeff": float(probe.fingerprint.mean_clustering_coeff),
                    "ghost_gt_s1_cal": float(ghost_s1_cal["calibrated_score"]),
                    "ghost_gt_s1_f1": float(probe.ghost_gt_metrics["f1"]),
                    "bodies": body_records,
                }
            )

        trajectories[cond_name] = cond_traj

    # Step 4: Final-step layer-wise T^2 -> S^1 diagnostics & all-layer convergence probes.
    layer_convergence_dict: dict[str, dict[str, Any]] = {}
    layer_gt_metrics: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}

    for cond_idx, (cond_name, _, _) in enumerate(condition_specs):
        bodies = trained_bodies[cond_name]
        all_layer_bundles: dict[str, dict[str, EmbeddingBundle]] = {}
        cond_layer_gt: dict[str, dict[str, dict[str, Any]]] = {}

        for r_idx, (role, modality, body, _, _) in enumerate(bodies):
            l_bundles = body.extract_embeddings(eval_views[modality], body.available_layers)
            all_layer_bundles[body.body_id] = l_bundles
            cond_layer_gt[role] = {}
            for l_idx, lname in enumerate(body.available_layers):
                bundle = l_bundles[lname]
                ch = build_local_chart(bundle, k=k_val, metric=metric, mutual_only=False)
                s1_cal = calibrate_pair(
                    ch,
                    eval_gt_s1,
                    n_permutations=n_perm_final,
                    seed=8100 + cond_idx * 500 + r_idx * 50 + l_idx * 3,
                    mode="jaccard",
                )
                t2_cal = calibrate_pair(
                    ch,
                    eval_gt_t2,
                    n_permutations=n_perm_final,
                    seed=8200 + cond_idx * 500 + r_idx * 50 + l_idx * 3,
                    mode="jaccard",
                )
                s1_prf = evaluate_chart_against_ground_truth(ch, eval_gt_s1)
                t2_prf = evaluate_chart_against_ground_truth(ch, eval_gt_t2)
                fourier = compute_fourier_circle_metrics(bundle.embeddings, eval_targets, p_val)
                cond_layer_gt[role][lname] = {
                    "gt_s1_cal": float(s1_cal.calibrated_score),
                    "gt_s1_f1": float(s1_prf["f1"]),
                    "gt_t2_cal": float(t2_cal.calibrated_score),
                    "gt_t2_f1": float(t2_prf["f1"]),
                    "fourier": fourier,
                }

        lc_report = run_layer_convergence_probe(
            bodies_layer_embeddings=all_layer_bundles,
            k=k_val,
            metric=metric,
            n_permutations=n_perm_layer,
            seed=8500 + cond_idx * 100,
        )
        layer_convergence_dict[cond_name] = lc_report.to_dict()
        layer_gt_metrics[cond_name] = cond_layer_gt

    # Step 5: Two-tier null & rewired topology control against final Grokking 3-view Consensus Ghost.
    grok_final_probe = final_probes["grokking"]
    mem_final_probe = final_probes["memorization"]
    ref_ghost: GhostGraph | None = grok_final_probe.consensus.ghost
    mem_ghost: GhostGraph | None = mem_final_probe.consensus.ghost

    if ref_ghost is not None:
        rewired_er_ghost: GhostGraph | None = make_rewired_null_ghost(
            ref_ghost, seed=9001, mode="erdos_renyi"
        )
        rewired_deg_ghost: GhostGraph | None = make_rewired_null_ghost(
            ref_ghost, seed=9002, mode="degree_preserving"
        )
        ref_ghost_chart: LocalChart | None = ghost_to_local_chart(
            ref_ghost, source_id="grokking_ref_ghost"
        )
    else:
        rewired_er_ghost = None
        rewired_deg_ghost = None
        ref_ghost_chart = None

    four_condition_control: dict[str, dict[str, Any]] = {}
    for c_idx, (c_key, c_ghost) in enumerate(
        (
            ("grokking", ref_ghost),
            ("memorization", mem_ghost),
            ("rewired_er", rewired_er_ghost),
            ("rewired_deg", rewired_deg_ghost),
        )
    ):
        fp = compute_ghost_fingerprint(c_ghost)
        gt_s1_prf = evaluate_ghost_against_ground_truth(c_ghost, eval_gt_s1)
        gt_s1_cal = _calibrate_ghost_against_chart(
            c_ghost,
            eval_gt_s1,
            n_permutations=n_perm_final,
            seed=9100 + c_idx * 17,
            source_id=f"{c_key}_ghost",
        )
        if ref_ghost_chart is not None:
            ref_cal = _calibrate_ghost_against_chart(
                c_ghost,
                ref_ghost_chart,
                n_permutations=n_perm_final,
                seed=9200 + c_idx * 17,
                source_id=f"{c_key}_ghost",
            )
            ref_cal_score = float(ref_cal["calibrated_score"])
        else:
            ref_cal_score = 0.0

        four_condition_control[c_key] = {
            "ghost_present": c_ghost is not None,
            "n_sources": len(c_ghost.source_ids) if c_ghost is not None else 0,
            "n_directed_edges": int(c_ghost.n_edges) if c_ghost is not None else 0,
            "ref_ghost_calibrated_alignment": ref_cal_score,
            "gt_s1_calibrated_alignment": float(gt_s1_cal["calibrated_score"]),
            "gt_s1_z_score": float(gt_s1_cal["z_score"]),
            "gt_s1_p_value": float(gt_s1_cal["p_value"]),
            "gt_s1_metrics": dict(gt_s1_prf),
            "fingerprint": fp.to_dict(),
            "edge_weight_distribution": _edge_weight_distribution(c_ghost),
        }

    # Final per-Body comparison (wd>0 vs wd=0) including ref_ghost_calibrated_alignment.
    final_body_comparison: dict[str, dict[str, dict[str, Any]]] = {}
    for cond_idx, (cond_name, _, _) in enumerate(condition_specs):
        final_traj_rec = trajectories[cond_name][-1]
        probe_obj = final_probes[cond_name]
        cond_out: dict[str, dict[str, Any]] = {}
        for r_idx, (role, _, body, lr, wd) in enumerate(trained_bodies[cond_name]):
            b_rec = dict(final_traj_rec["bodies"][role])
            if ref_ghost_chart is not None:
                ref_c = calibrate_pair(
                    probe_obj.charts[body.body_id],
                    ref_ghost_chart,
                    n_permutations=n_perm_final,
                    seed=9400 + cond_idx * 50 + r_idx,
                    mode="jaccard",
                )
                ref_score = float(ref_c.calibrated_score)
            else:
                ref_score = 0.0
            b_rec["ref_ghost_calibrated_alignment"] = ref_score
            b_rec["lr"] = float(lr)
            b_rec["weight_decay"] = float(wd)
            b_rec["parameter_count"] = int(body.parameter_count)
            b_rec["train_time_sec"] = float(train_times_by_cond[cond_name][role])
            cond_out[role] = b_rec
        final_body_comparison[cond_name] = cond_out

    # Step 6: Persist 3rd-World Atlas & BodyRegistry (6 Bodies) and verify JSON round-trip.
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    atlas_id = f"{world.world_id}_atlas"
    atlas_path = atlases_dir / f"{atlas_id}.json"
    atlas_payload = _serialize_atlas(
        atlas_id=atlas_id,
        world_id=world.world_id,
        ghost=ref_ghost,
        fingerprint_dict=grok_final_probe.fingerprint.to_dict(),
        metadata={
            "created_at": created_at,
            "quick": quick,
            "p": p_val,
            "operation": "add",
            "n_train": int(train_anchors.n_anchors),
            "n_val": int(val_anchors.n_anchors),
            "n_eval": int(eval_anchors.n_anchors),
            "k": k_val,
            "steps": steps_val,
            "seed": seed,
            "metric": metric,
            "min_agreement": min_agreement,
        },
    )
    atlas_path.write_text(
        json.dumps(atlas_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    reloaded_atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    if reloaded_atlas["atlas_id"] != atlas_id or reloaded_atlas["world_id"] != world.world_id:
        raise RuntimeError("Modular Atlas JSON round-trip verification failed.")

    registry_entries_dicts: list[dict[str, Any]] = []
    for cond_name, _, _ in condition_specs:
        probe_obj = final_probes[cond_name]
        for role, _, body, lr, wd in trained_bodies[cond_name]:
            weights_file = registry_dir / f"{body.body_id}.pt"
            body.export_weights(weights_file)
            b_info = final_body_comparison[cond_name][role]
            entry = BodyRegistryEntry(
                entry_id=f"reg_{world.world_id}_{body.body_id}",
                body_spec=body.spec(),
                atlas_id=atlas_id,
                world_id=world.world_id,
                weights_path=weights_file.as_posix(),
                metrics={
                    "train_acc": float(b_info["train_acc"]),
                    "val_acc": float(b_info["val_acc"]),
                    "gt_s1_cal": float(b_info["gt_s1_cal"]),
                    "gt_t2_cal": float(b_info["gt_t2_cal"]),
                    "gt_s1_f1": float(b_info["gt_s1_f1"]),
                    "ref_ghost_calibrated_alignment": float(b_info["ref_ghost_calibrated_alignment"]),
                    "fourier_top5_energy_ratio": float(b_info["fourier"]["top5_energy_ratio"]),
                    "fourier_ipr": float(b_info["fourier"]["ipr"]),
                    "mean_calibrated_alignment": float(probe_obj.mean_calibrated_alignment),
                },
                created_at=created_at,
                metadata={
                    "condition": cond_name,
                    "role": role,
                    "p": p_val,
                    "steps": steps_val,
                    "lr": float(lr),
                    "weight_decay": float(wd),
                    "seed": seed,
                    "n_train": int(train_anchors.n_anchors),
                    "n_val": int(val_anchors.n_anchors),
                    "n_eval": int(eval_anchors.n_anchors),
                },
            )
            entry_path = registry_dir / f"{body.body_id}.json"
            save_body_registry_entry(entry, entry_path)
            restored_entry = load_body_registry_entry(entry_path)
            if restored_entry != entry:
                raise RuntimeError(f"BodyRegistryEntry round-trip mismatch for {body.body_id}.")
            registry_entries_dicts.append(entry.to_dict())

    # Step 7: Load optional prior-world summaries (safe fallback if missing).
    pendulum_summary = _load_optional_summary(pendulum_summary_path)
    lorenz_summary = _load_optional_summary(lorenz_summary_path)

    three_world_comparison: dict[str, Any] = {
        "pendulum_loaded": pendulum_summary is not None,
        "lorenz_loaded": lorenz_summary is not None,
        "worlds": {},
    }
    if pendulum_summary is not None and pendulum_summary.get("trained_probe"):
        pt = pendulum_summary["trained_probe"]
        three_world_comparison["worlds"]["pendulum"] = {
            "world_id": pendulum_summary.get("world_id", "pendulum_nonlinear_v1"),
            "mean_calibrated_alignment": float(pt.get("mean_calibrated_alignment", 0.0)),
            "ghost_gt_f1": float(pt.get("ghost_gt_metrics", {}).get("f1", 0.0)),
            "fingerprint": dict(pt.get("fingerprint", {})),
        }
    if lorenz_summary is not None and lorenz_summary.get("trained_probe"):
        lt = lorenz_summary["trained_probe"]
        three_world_comparison["worlds"]["lorenz"] = {
            "world_id": lorenz_summary.get("world_id", "lorenz_attractor_v1"),
            "mean_calibrated_alignment": float(lt.get("mean_calibrated_alignment", 0.0)),
            "ghost_gt_f1": float(lt.get("ghost_gt_metrics", {}).get("f1", 0.0)),
            "fingerprint": dict(lt.get("fingerprint", {})),
        }
    three_world_comparison["worlds"]["modular"] = {
        "world_id": world.world_id,
        "mean_calibrated_alignment": float(grok_final_probe.mean_calibrated_alignment),
        "ghost_gt_f1": float(grok_final_probe.ghost_gt_metrics["f1"]),
        "fingerprint": grok_final_probe.fingerprint.to_dict(),
    }

    summary: dict[str, Any] = {
        "world_id": world.world_id,
        "atlas_id": atlas_id,
        "created_at": created_at,
        "config": {
            "quick": quick,
            "p": p_val,
            "operation": "add",
            "train_fraction": train_frac_val,
            "n_train": int(train_anchors.n_anchors),
            "n_val": int(val_anchors.n_anchors),
            "n_eval": int(eval_anchors.n_anchors),
            "k": k_val,
            "steps": steps_val,
            "checkpoint_steps": list(ckpt_steps),
            "seed": seed,
            "min_agreement": min_agreement,
            "metric": metric,
            "n_perm_ckpt": n_perm_ckpt,
            "n_perm_final": n_perm_final,
            "n_perm_layer": n_perm_layer,
            "pendulum_summary_loaded": pendulum_summary is not None,
            "lorenz_summary_loaded": lorenz_summary is not None,
        },
        "trained_probe": grok_final_probe.to_dict(),
        "memorization_probe": mem_final_probe.to_dict(),
        "trajectories": trajectories,
        "four_condition_control": four_condition_control,
        "final_body_comparison": final_body_comparison,
        "layer_gt_metrics": layer_gt_metrics,
        "layer_convergence": layer_convergence_dict,
        "three_world_comparison": three_world_comparison,
        "body_registry_entries": registry_entries_dicts,
        "artifacts": {
            "output_dir": out_dir.as_posix(),
            "atlas_path": atlas_path.as_posix(),
            "registry_dir": registry_dir.as_posix(),
        },
    }

    # Step 8: Render 5 PNGs, Base64-embedded report.html, and summary.json.
    fig_paths = {
        "01_grokking_phase_transition_dynamics": plot_grokking_phase_transition_dynamics(
            summary=summary,
            output_path=out_dir / "01_grokking_phase_transition_dynamics.png",
        ),
        "02_layer_s1_vs_t2_and_convergence": plot_layer_s1_vs_t2_and_convergence(
            layer_gt_metrics=layer_gt_metrics["grokking"],
            layer_convergence=layer_convergence_dict["grokking"],
            output_path=out_dir / "02_layer_s1_vs_t2_and_convergence.png",
        ),
        "03_s1_circle_ghost_topology": plot_s1_circle_ghost_topology(
            eval_targets=eval_targets,
            p=p_val,
            mem_ghost=mem_ghost,
            grok_ghost=ref_ghost,
            output_path=out_dir / "03_s1_circle_ghost_topology.png",
        ),
        "04_wd_vs_null_and_rewired_control": plot_wd_vs_null_and_rewired_control(
            four_condition_control=four_condition_control,
            final_body_comparison=final_body_comparison,
            output_path=out_dir / "04_wd_vs_null_and_rewired_control.png",
        ),
        "05_three_world_atlas_comparison": plot_three_world_atlas_comparison(
            modular_summary=summary,
            output_path=out_dir / "05_three_world_atlas_comparison.png",
            pendulum_summary=pendulum_summary,
            lorenz_summary=lorenz_summary,
        ),
    }

    summary["artifacts"]["figures"] = {k_name: p_obj.as_posix() for k_name, p_obj in fig_paths.items()}

    report_path = render_grokking_html_report(
        summary=summary,
        figure_paths=fig_paths,
        output_path=out_dir / "report.html",
        pendulum_summary=pendulum_summary,
        lorenz_summary=lorenz_summary,
    )
    summary_path = out_dir / "summary.json"
    summary["artifacts"]["report_path"] = report_path.as_posix()
    summary["artifacts"]["summary_path"] = summary_path.as_posix()

    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def _print_summary(summary: dict[str, Any]) -> None:
    cfg = summary["config"]
    print("=" * 92)
    print(f"Project Ghost Phase 4 (M8B) — {summary['world_id']}")
    print(
        f"Config: p={cfg['p']}, n_train={cfg['n_train']}, n_val={cfg['n_val']}, "
        f"n_eval={cfg['n_eval']}, k={cfg['k']}, steps={cfg['steps']}, seed={cfg['seed']}, "
        f"quick={cfg['quick']}"
    )

    print("-" * 92)
    print("[1. Grokking (wd>0) vs Non-Grokking (wd=0) Phase Transition Trajectory]")
    mem_by_step = {int(c["step"]): c for c in summary["trajectories"]["memorization"]}
    for gc in summary["trajectories"]["grokking"]:
        st = int(gc["step"])
        mc = mem_by_step[st]
        gb, mb = gc["bodies"], mc["bodies"]
        print(
            f"  step={st:4d} | "
            f"wd>0 val(T/O/B)=({gb['transformer']['val_acc']:.3f}/{gb['onehot']['val_acc']:.3f}/{gb['binary']['val_acc']:.3f}) "
            f"ghost_cal={gc['mean_calibrated_alignment']:.4f} | "
            f"wd=0 val(T/O/B)=({mb['transformer']['val_acc']:.3f}/{mb['onehot']['val_acc']:.3f}/{mb['binary']['val_acc']:.3f}) "
            f"ghost_cal={mc['mean_calibrated_alignment']:.4f}"
        )

    print("-" * 92)
    print("[2. Final Step 4-Condition Null & Rewired Topology Control]")
    for key in ("grokking", "memorization", "rewired_er", "rewired_deg"):
        cd = summary["four_condition_control"][key]
        fp = cd["fingerprint"]
        gt = cd["gt_s1_metrics"]
        print(
            f"  {key:13s} | ref_cal={cd['ref_ghost_calibrated_alignment']:.4f} | "
            f"S1_cal={cd['gt_s1_calibrated_alignment']:.4f} | S1_F1={gt['f1']:.4f} | "
            f"CC={fp['mean_clustering_coeff']:.4f} | edges={fp['n_edges']:4d} (dir={cd['n_directed_edges']:4d})"
        )

    print("-" * 92)
    print("[3. Final Step Per-Body Diagnosis (wd>0 vs wd=0)]")
    for role in ("transformer", "onehot", "binary"):
        for cond in ("grokking", "memorization"):
            b = summary["final_body_comparison"][cond][role]
            f = b["fourier"]
            print(
                f"  {role:11s} ({cond:12s}) | val={b['val_acc']:.4f} | "
                f"S1_cal={b['gt_s1_cal']:.4f} | T2_cal={b['gt_t2_cal']:.4f} | "
                f"ref_cal={b['ref_ghost_calibrated_alignment']:.4f} | "
                f"F_top5={f['top5_energy_ratio']:.4f} | IPR={f['ipr']:.4f}"
            )

    print("-" * 92)
    print("[4. Final Step Layer-wise T^2 -> S^1 & Depth-Calibrated T_max (wd>0)]")
    for role in ("transformer", "onehot", "binary"):
        for lname, ls in summary["layer_gt_metrics"]["grokking"][role].items():
            print(
                f"  {role:11s}.{lname:12s} | T2_cal={ls['gt_t2_cal']:.4f} | "
                f"S1_cal={ls['gt_s1_cal']:.4f} | F_top5={ls['fourier']['top5_energy_ratio']:.4f}"
            )
    for pkey, pinfo in summary["layer_convergence"]["grokking"]["pairs"].items():
        bp = pinfo["best_layer_pair"]
        print(
            f"  PAIR {pkey:48s} | best=({bp[0]}, {bp[1]}) | "
            f"T_max={pinfo['calibrated_t_max']:.4f} (p={pinfo['p_value']:.4f})"
        )

    print("-" * 92)
    print("[5. Three-World Atlas Comparison]")
    for wkey, winfo in summary["three_world_comparison"]["worlds"].items():
        fp = winfo["fingerprint"]
        spec_str = ", ".join(f"{float(v):.4f}" for v in fp.get("laplacian_spectrum", [])[:8])
        print(
            f"  {wkey:10s} ({winfo['world_id']:22s}) | cal={winfo['mean_calibrated_alignment']:.4f} | "
            f"CC={fp.get('mean_clustering_coeff', 0.0):.4f} | "
            f"LCC={fp.get('largest_component_ratio', 0.0):.4f} | "
            f"spec=[{spec_str}]"
        )
    print("=" * 92)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Project Ghost Phase 4 (M8B): Grokking 3-View Consensus Ghost Dynamics"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/exp07_grokking"),
        help="Directory for exp07 figures, report.html, and summary.json.",
    )
    parser.add_argument(
        "--pendulum-summary",
        type=Path,
        default=Path("artifacts/exp01_pendulum/summary.json"),
        help="Optional path to exp01 pendulum summary.json for 3-world comparison.",
    )
    parser.add_argument(
        "--lorenz-summary",
        type=Path,
        default=Path("artifacts/exp02_lorenz/summary.json"),
        help="Optional path to exp02 lorenz summary.json for 3-world comparison.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run lightweight quick mode (p=23, n_eval=120, k=10, steps=800).",
    )
    args = parser.parse_args(argv)

    summary = run_experiment(
        output_dir=args.output_dir,
        pendulum_summary_path=args.pendulum_summary,
        lorenz_summary_path=args.lorenz_summary,
        quick=args.quick,
    )
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
