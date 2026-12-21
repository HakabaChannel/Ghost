"""Project Ghost Phase 4 (M8C-3): Instant Grokking via Labelless 3-View Consensus Ghost Sculpting.

Demonstrates causal acceleration of Grokking phase transition from memorization stagnation
(wd = 0.0) by injecting a Leave-One-Modality-Out 3-view Consensus Ghost strictly without
labels into a stuck student's latent representation using unified Soft-Normalized Cosine
sculpting (soft_norm_c=0.5, wd=2.0, lr=3e-3, betas=(0.9, 0.98), constant LR), followed by
weight-preserving continuation fine-tuning via ``train_modular_classifier`` (avoiding
``fit_with_checkpoints`` weight re-initialization).

Experiments:
  - Exp A: Target Student = ModOneHotMLPBody (seed=101), Teachers = 2x ModTransformerBody + ModBinaryMLPBody
  - Exp B: Target Student = ModTransformerBody (seed=101), Teachers = 2x ModOneHotMLPBody + ModBinaryMLPBody
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ghost.bodies.modular import (
    ModBinaryMLPBody,
    ModOneHotMLPBody,
    ModTransformerBody,
)
from ghost.bodies.modular.common import (
    compute_weight_l2_norm,
    evaluate_classifier,
    to_float32_tensor,
    to_int64_tensor,
    train_modular_classifier,
    validate_class_targets,
)
from ghost.core.knn import build_local_chart
from ghost.core.null_calibration import calibrate_pair
from ghost.core.types import AnchorSet, EmbeddingBundle, GhostGraph, LocalChart, ObservationView
from ghost.eval import (
    compute_ghost_fingerprint,
    evaluate_chart_against_ground_truth,
    run_alignment_probe,
)
from ghost.genesis import (
    GenesisConfig,
    check_representation_health,
    evaluate_frozen_classification_probe,
    make_rewired_null_ghost,
    sculpt_body_from_ghost,
)
from ghost.viz.instant_grokking_viewer import (
    plot_frozen_probe_and_speedup_bars,
    plot_geometry_and_fourier_shift,
    plot_instant_grokking_curves,
    plot_teacher_ghost_and_controls,
    render_instant_grokking_html_report,
)
from ghost.worlds.modular import ModularArithWorld

_EPS = 1e-12

DEFAULT_FULL_FINETUNE_CHECKPOINTS: tuple[int, ...] = (
    0,
    10,
    25,
    50,
    100,
    200,
    300,
    400,
    500,
    700,
    1000,
    1500,
    2000,
    2500,
    3000,
    3250,
    3500,
    3750,
    4000,
    4250,
    4500,
    4750,
    5000,
)
DEFAULT_QUICK_FINETUNE_CHECKPOINTS: tuple[int, ...] = (0, 20, 50, 100, 200, 400)


def compute_fourier_circle_metrics(
    embeddings: np.ndarray,
    targets: np.ndarray,
    p: int,
) -> dict[str, float]:
    """Compute pure-NumPy 1D Fourier circle concentration metrics over residue class means."""
    p_val = int(p)
    emb = np.asarray(embeddings, dtype=np.float64)
    tgt_i = np.asarray(targets, dtype=np.int64)

    dim = emb.shape[1]
    global_mean = np.mean(emb, axis=0)
    class_means = np.empty((p_val, dim), dtype=np.float64)
    for c in range(p_val):
        mask = tgt_i == c
        if bool(np.any(mask)):
            class_means[c] = np.mean(emb[mask], axis=0)
        else:
            class_means[c] = global_mean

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


def _view_to_model_tensor(body: Any, view: ObservationView) -> torch.Tensor:
    """Convert an ``ObservationView`` to the exact input tensor expected by ``body.model``."""
    arr = body._validate_view(view)
    if body.MODALITY == "tokens":
        return to_int64_tensor(arr)
    return to_float32_tensor(arr)


def continue_modular_finetuning(
    body: Any,
    initial_state_dict: dict[str, torch.Tensor],
    train_view: ObservationView,
    train_targets: np.ndarray,
    eval_view: ObservationView,
    eval_targets: np.ndarray,
    *,
    seed: int,
    steps: int,
    lr: float,
    weight_decay: float,
    checkpoint_steps: Sequence[int],
    betas: tuple[float, float] = (0.9, 0.98),
) -> list[dict[str, Any]]:
    """Continue training directly from ``initial_state_dict`` WITHOUT resetting model weights.

    Strictly calls ``train_modular_classifier(body.model, ...)`` instead of
    ``body.fit_with_checkpoints(...)`` (which re-initializes weights via ``_build_model``).
    """
    body.model.load_state_dict(copy.deepcopy(initial_state_dict), strict=True)
    body.model.eval()

    train_x = _view_to_model_tensor(body, train_view)
    train_y = to_int64_tensor(validate_class_targets(train_targets, train_view.n_anchors, body.p))
    eval_x = _view_to_model_tensor(body, eval_view)
    eval_y = to_int64_tensor(validate_class_targets(eval_targets, eval_view.n_anchors, body.p))

    return train_modular_classifier(
        body.model,
        train_x,
        train_y,
        seed=seed,
        steps=steps,
        lr=lr,
        betas=betas,
        weight_decay=weight_decay,
        checkpoint_steps=checkpoint_steps,
        eval_x=eval_x,
        eval_y=eval_y,
    )


def _first_step_at_threshold(history: Sequence[dict[str, Any]], threshold: float) -> int | None:
    for rec in history:
        val_acc = rec.get("val_acc")
        if val_acc is not None and float(val_acc) >= threshold:
            return int(rec["step"])
    return None


def _peak_val_acc(history: Sequence[dict[str, Any]]) -> float:
    vals = [float(rec["val_acc"]) for rec in history if rec.get("val_acc") is not None]
    return float(max(vals)) if vals else 0.0


def _min_post_t90_val_acc(
    history: Sequence[dict[str, Any]],
    t90: int | None,
) -> float | None:
    if t90 is None:
        return None
    post_vals = [
        float(rec["val_acc"])
        for rec in history
        if rec.get("val_acc") is not None and int(rec["step"]) >= int(t90)
    ]
    return float(min(post_vals)) if post_vals else None


def _compute_quotient_equivalence_stats(
    ghost: GhostGraph,
    targets: np.ndarray,
    p: int,
    fingerprint: Any,
) -> dict[str, Any]:
    """Compute S^1 cyclic edge-distance breakdown (d0/d1/d2+) and connectivity stats."""
    adj = np.asarray(ghost.adjacency_indices, dtype=np.int64)
    tgt = np.asarray(targets, dtype=np.int64)
    total = int(adj.shape[0])
    if total == 0:
        return {
            "n_edges": 0,
            "d0_count": 0,
            "d1_count": 0,
            "d2_plus_count": 0,
            "d0_fraction": 0.0,
            "d1_fraction": 0.0,
            "d2_plus_fraction": 0.0,
            "mean_s1_distance": 0.0,
            "n_connected_components": int(fingerprint.n_connected_components),
            "largest_component_ratio": float(fingerprint.largest_component_ratio),
        }
    c_u = tgt[adj[:, 0]]
    c_v = tgt[adj[:, 1]]
    diff = np.abs(c_u - c_v)
    d_s1 = np.minimum(diff, int(p) - diff)
    d0 = int(np.count_nonzero(d_s1 == 0))
    d1 = int(np.count_nonzero(d_s1 == 1))
    d2p = int(np.count_nonzero(d_s1 >= 2))
    return {
        "n_edges": total,
        "d0_count": d0,
        "d1_count": d1,
        "d2_plus_count": d2p,
        "d0_fraction": float(d0 / total),
        "d1_fraction": float(d1 / total),
        "d2_plus_fraction": float(d2p / total),
        "mean_s1_distance": float(np.mean(d_s1)),
        "n_connected_components": int(fingerprint.n_connected_components),
        "largest_component_ratio": float(fingerprint.largest_component_ratio),
    }


def _compute_speedup(baseline_step: int | None, cond_step: int | None) -> float | None:
    if baseline_step is None or cond_step is None:
        return None
    if cond_step <= 0:
        return float(baseline_step) if baseline_step > 0 else 1.0
    return float(baseline_step) / float(cond_step)


def _evaluate_body_geometry(
    body: Any,
    geo_view: ObservationView,
    geo_targets: np.ndarray,
    geo_gt_s1: LocalChart,
    geo_gt_t2: LocalChart,
    *,
    p: int,
    k: int,
    metric: str,
    n_permutations: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate S^1/T^2 calibrated alignment, Fourier concentration, and representation health."""
    bundle: EmbeddingBundle = body.extract_embeddings(geo_view, ["latent"])["latent"]
    chart = build_local_chart(bundle, k=k, metric=metric)
    cal_s1 = calibrate_pair(chart, geo_gt_s1, n_permutations=n_permutations, seed=seed, mode="jaccard")
    cal_t2 = calibrate_pair(
        chart, geo_gt_t2, n_permutations=n_permutations, seed=seed + 1, mode="jaccard"
    )
    gt_s1_metrics = evaluate_chart_against_ground_truth(chart, geo_gt_s1)
    fourier = compute_fourier_circle_metrics(bundle.embeddings, geo_targets, p)
    health = check_representation_health(bundle)
    return {
        "gt_s1_cal": float(cal_s1.calibrated_score),
        "gt_s1_p_value": float(cal_s1.p_value),
        "gt_s1_f1": float(gt_s1_metrics["f1"]),
        "gt_t2_cal": float(cal_t2.calibrated_score),
        "fourier": fourier,
        "representation_health": health.to_dict(),
    }


def _evaluate_frozen_probe_for_body(
    body: Any,
    train_view: ObservationView,
    train_targets: np.ndarray,
    holdout_val_view: ObservationView,
    holdout_val_targets: np.ndarray,
    *,
    p: int,
    ridge_alpha: float = 1e-2,
) -> dict[str, Any]:
    train_emb = body.extract_embeddings(train_view, ["latent"])["latent"]
    val_emb = body.extract_embeddings(holdout_val_view, ["latent"])["latent"]
    res = evaluate_frozen_classification_probe(
        train_emb,
        train_targets,
        val_emb,
        holdout_val_targets,
        num_classes=p,
        ridge_alpha=ridge_alpha,
    )
    return res.to_dict()


def _load_or_train_teacher(
    body_cls: type[Any],
    *,
    body_id: str,
    p: int,
    world_id: str,
    modality: str,
    teacher_seed: int,
    lr: float,
    weight_decay: float,
    steps: int,
    train_view: ObservationView,
    train_targets: np.ndarray,
    holdout_val_view: ObservationView,
    holdout_val_targets: np.ndarray,
    reuse_weights_path: Path | None,
) -> tuple[Any, dict[str, Any]]:
    """Instantiate a teacher Body, reusing pre-trained weights if eligible or training on train_anchors."""
    body = body_cls(
        p=p,
        body_id=body_id,
        world_id=world_id,
        init_seed=teacher_seed,
        default_steps=steps,
        default_lr=lr,
        default_weight_decay=weight_decay,
    )
    t0 = time.perf_counter()
    reused = False
    if reuse_weights_path is not None and reuse_weights_path.is_file():
        body.load_weights(reuse_weights_path)
        reused = True
    else:
        body.fit(
            train_view,
            train_targets,
            seed=teacher_seed,
            steps=steps,
            lr=lr,
            weight_decay=weight_decay,
        )
    elapsed = float(time.perf_counter() - t0)
    train_acc, _ = body.evaluate_accuracy(train_view, train_targets)
    val_acc, _ = body.evaluate_accuracy(holdout_val_view, holdout_val_targets)

    meta = {
        "body_id": body.body_id,
        "architecture": body.ARCHITECTURE,
        "modality": modality,
        "seed": int(teacher_seed),
        "reused_from_registry": reused,
        "weights_path": reuse_weights_path.as_posix() if reused and reuse_weights_path else None,
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "steps": int(steps),
        "train_acc": float(train_acc),
        "holdout_val_acc": float(val_acc),
        "elapsed_sec": elapsed,
    }
    return body, meta


def _build_teacher_consensus_ghost(
    *,
    world_id: str,
    teachers: Sequence[tuple[Any, str]],
    genesis_views: dict[str, ObservationView],
    genesis_targets: np.ndarray,
    genesis_gt_s1: LocalChart,
    p: int,
    k: int,
    metric: str,
    min_agreement: float,
    n_permutations: int,
    seed: int,
) -> tuple[GhostGraph, dict[str, Any], GhostGraph, dict[str, Any]]:
    """Extract 3-view teacher Consensus Ghost on genesis_anchors and its degree-preserving null."""
    bundles_by_id: dict[str, EmbeddingBundle] = {}
    for body, modality in teachers:
        bundles_by_id[body.body_id] = body.extract_embeddings(genesis_views[modality], ["latent"])[
            "latent"
        ]

    probe = run_alignment_probe(
        world_id=world_id,
        bodies_embeddings=bundles_by_id,
        gt_chart=genesis_gt_s1,
        k=k,
        metric=metric,
        min_agreement=min_agreement,
        n_permutations=n_permutations,
        seed=seed,
    )
    if probe.consensus.ghost is None:
        raise RuntimeError(
            f"3-view teacher Consensus Ghost was None (world_id={world_id}, min_agreement={min_agreement})."
        )
    teacher_ghost = probe.consensus.ghost
    if len(teacher_ghost.source_ids) != 3:
        raise RuntimeError(
            f"Expected 3 teacher views in Consensus Ghost, got {len(teacher_ghost.source_ids)}."
        )

    teacher_s1_cal = _calibrate_ghost_against_chart(
        teacher_ghost,
        genesis_gt_s1,
        n_permutations=n_permutations,
        seed=seed + 101,
        source_id="teacher_ghost",
    )
    teacher_qe = _compute_quotient_equivalence_stats(
        teacher_ghost, genesis_targets, p, probe.fingerprint
    )
    teacher_info = {
        "n_sources": len(teacher_ghost.source_ids),
        "source_ids": list(teacher_ghost.source_ids),
        "n_anchors": int(teacher_ghost.n_anchors),
        "k": int(k),
        "n_edges": int(teacher_ghost.n_edges),
        "edge_weight_distribution": _edge_weight_distribution(teacher_ghost),
        "mean_calibrated_alignment": float(probe.mean_calibrated_alignment),
        "gt_s1_cal": float(teacher_s1_cal["calibrated_score"]),
        "gt_s1_p_value": float(teacher_s1_cal["p_value"]),
        "gt_s1_f1": float(probe.ghost_gt_metrics["f1"]),
        "fingerprint": probe.fingerprint.to_dict(),
        "quotient_equivalence_stats": teacher_qe,
    }

    rewired_null = make_rewired_null_ghost(
        teacher_ghost,
        seed=seed + 9002,
        mode="degree_preserving",
    )
    null_fp = compute_ghost_fingerprint(rewired_null)
    null_s1_cal = _calibrate_ghost_against_chart(
        rewired_null,
        genesis_gt_s1,
        n_permutations=n_permutations,
        seed=seed + 102,
        source_id="rewired_deg_null",
    )
    null_qe = _compute_quotient_equivalence_stats(
        rewired_null, genesis_targets, p, null_fp
    )
    null_info = {
        "n_sources": len(rewired_null.source_ids),
        "n_anchors": int(rewired_null.n_anchors),
        "k": int(k),
        "n_edges": int(rewired_null.n_edges),
        "gt_s1_cal": float(null_s1_cal["calibrated_score"]),
        "gt_s1_p_value": float(null_s1_cal["p_value"]),
        "fingerprint": null_fp.to_dict(),
        "quotient_equivalence_stats": null_qe,
    }
    return teacher_ghost, teacher_info, rewired_null, null_info


def _run_student_conditions(
    *,
    exp_label: str,
    student_cls: type[Any],
    student_modality: str,
    student_body_id: str,
    student_seed: int,
    base_lr: float,
    base_wd: float,
    p: int,
    world_id: str,
    mem_steps: int,
    finetune_steps: int,
    finetune_checkpoints: Sequence[int],
    genesis_cfg: GenesisConfig,
    teacher_ghost: GhostGraph,
    rewired_null_ghost: GhostGraph,
    train_view: ObservationView,
    train_targets: np.ndarray,
    genesis_view: ObservationView,
    holdout_val_view: ObservationView,
    holdout_val_targets: np.ndarray,
    holdout_geo_view: ObservationView,
    holdout_geo_targets: np.ndarray,
    holdout_geo_gt_s1: LocalChart,
    holdout_geo_gt_t2: LocalChart,
    k_geo: int,
    metric: str,
    n_perm_geo: int,
    seed: int,
) -> dict[str, Any]:
    """Run memorization snapshot + 7-condition causal comparison for one target student Body."""
    # 1. Create Memorization Stagnation Snapshot (wd = 0.0)
    student = student_cls(
        p=p,
        body_id=student_body_id,
        world_id=world_id,
        init_seed=student_seed,
        default_steps=mem_steps,
        default_lr=base_lr,
        default_weight_decay=0.0,
    )
    train_x = _view_to_model_tensor(student, train_view)
    train_y = to_int64_tensor(validate_class_targets(train_targets, train_view.n_anchors, p))
    val_x = _view_to_model_tensor(student, holdout_val_view)
    val_y = to_int64_tensor(
        validate_class_targets(holdout_val_targets, holdout_val_view.n_anchors, p)
    )

    t0_mem = time.perf_counter()
    mem_hist = train_modular_classifier(
        student.model,
        train_x,
        train_y,
        seed=student_seed,
        steps=mem_steps,
        lr=base_lr,
        weight_decay=0.0,
        checkpoint_steps=(0, mem_steps),
        eval_x=val_x,
        eval_y=val_y,
    )
    mem_elapsed = float(time.perf_counter() - t0_mem)
    mem_state_dict = copy.deepcopy(student.model.state_dict())

    mem_train_acc, _ = evaluate_classifier(student.model, train_x, train_y)
    mem_val_acc, _ = evaluate_classifier(student.model, val_x, val_y)
    mem_l2 = compute_weight_l2_norm(student.model)
    mem_probe = _evaluate_frozen_probe_for_body(
        student, train_view, train_targets, holdout_val_view, holdout_val_targets, p=p
    )
    mem_geo = _evaluate_body_geometry(
        student,
        holdout_geo_view,
        holdout_geo_targets,
        holdout_geo_gt_s1,
        holdout_geo_gt_t2,
        p=p,
        k=k_geo,
        metric=metric,
        n_permutations=n_perm_geo,
        seed=seed + 300,
    )

    # 2. Labelless Sculpting with Real 3-View Teacher Ghost (ZERO labels passed!)
    student.model.load_state_dict(copy.deepcopy(mem_state_dict), strict=True)
    t0_sc = time.perf_counter()
    real_sculpt_res = sculpt_body_from_ghost(
        student,
        genesis_view,
        teacher_ghost,
        "latent",
        genesis_cfg,
    )
    real_sculpt_elapsed = float(time.perf_counter() - t0_sc)
    sculpted_real_state_dict = copy.deepcopy(student.model.state_dict())

    real_sc_train_acc, _ = evaluate_classifier(student.model, train_x, train_y)
    real_sc_val_acc, _ = evaluate_classifier(student.model, val_x, val_y)
    real_sc_l2 = compute_weight_l2_norm(student.model)
    real_sc_probe = _evaluate_frozen_probe_for_body(
        student, train_view, train_targets, holdout_val_view, holdout_val_targets, p=p
    )
    real_sc_geo = _evaluate_body_geometry(
        student,
        holdout_geo_view,
        holdout_geo_targets,
        holdout_geo_gt_s1,
        holdout_geo_gt_t2,
        p=p,
        k=k_geo,
        metric=metric,
        n_permutations=n_perm_geo,
        seed=seed + 310,
    )

    # 3. Labelless Sculpting with Rewired Degree-Preserving Null Ghost (same GenesisConfig)
    student.model.load_state_dict(copy.deepcopy(mem_state_dict), strict=True)
    t0_null = time.perf_counter()
    null_sculpt_res = sculpt_body_from_ghost(
        student,
        genesis_view,
        rewired_null_ghost,
        "latent",
        genesis_cfg,
    )
    null_sculpt_elapsed = float(time.perf_counter() - t0_null)
    sculpted_null_state_dict = copy.deepcopy(student.model.state_dict())

    null_sc_train_acc, _ = evaluate_classifier(student.model, train_x, train_y)
    null_sc_val_acc, _ = evaluate_classifier(student.model, val_x, val_y)
    null_sc_l2 = compute_weight_l2_norm(student.model)
    null_sc_probe = _evaluate_frozen_probe_for_body(
        student, train_view, train_targets, holdout_val_view, holdout_val_targets, p=p
    )
    null_sc_geo = _evaluate_body_geometry(
        student,
        holdout_geo_view,
        holdout_geo_targets,
        holdout_geo_gt_s1,
        holdout_geo_gt_t2,
        p=p,
        k=k_geo,
        metric=metric,
        n_permutations=n_perm_geo,
        seed=seed + 320,
    )

    # 4. Six Continuation Fine-Tuning Runs from exact state_dicts (NO fit_with_checkpoints!)
    continuation_plan: tuple[tuple[str, dict[str, torch.Tensor], float, int], ...] = (
        ("vanilla_wd_pos", mem_state_dict, base_wd, seed + 501),
        ("vanilla_wd_zero", mem_state_dict, 0.0, seed + 502),
        ("ghost_sculpt_finetune_wdpos", sculpted_real_state_dict, base_wd, seed + 503),
        ("ghost_sculpt_finetune_wd0", sculpted_real_state_dict, 0.0, seed + 504),
        ("rewired_deg_null_sculpt_finetune", sculpted_null_state_dict, base_wd, seed + 505),
        ("rewired_deg_null_sculpt_finetune_wd0", sculpted_null_state_dict, 0.0, seed + 506),
    )

    conditions: dict[str, Any] = {}
    for idx_c, (cond_name, init_sd, wd_val, ft_seed) in enumerate(continuation_plan):
        t0_ft = time.perf_counter()
        hist = continue_modular_finetuning(
            student,
            init_sd,
            train_view,
            train_targets,
            holdout_val_view,
            holdout_val_targets,
            seed=ft_seed,
            steps=finetune_steps,
            lr=base_lr,
            weight_decay=wd_val,
            checkpoint_steps=finetune_checkpoints,
        )
        ft_elapsed = float(time.perf_counter() - t0_ft)
        final_rec = hist[-1]
        t90 = _first_step_at_threshold(hist, 0.90)
        geo = _evaluate_body_geometry(
            student,
            holdout_geo_view,
            holdout_geo_targets,
            holdout_geo_gt_s1,
            holdout_geo_gt_t2,
            p=p,
            k=k_geo,
            metric=metric,
            n_permutations=n_perm_geo,
            seed=seed + 400 + idx_c * 10,
        )
        conditions[cond_name] = {
            "weight_decay": float(wd_val),
            "lr": float(base_lr),
            "steps": int(finetune_steps),
            "elapsed_sec": ft_elapsed,
            "history": hist,
            "step0_train_acc": float(hist[0]["train_acc"]),
            "step0_val_acc": float(hist[0]["val_acc"]),
            "final_train_acc": float(final_rec["train_acc"]),
            "final_val_acc": float(final_rec["val_acc"]),
            "peak_val_acc": _peak_val_acc(hist),
            "min_post_t90_val_acc": _min_post_t90_val_acc(hist, t90),
            "final_weight_l2_norm": float(final_rec["weight_l2_norm"]),
            "time_to_grokking_90": t90,
            "time_to_grokking_50": _first_step_at_threshold(hist, 0.50),
            "speedup_factor": None,  # filled once vanilla_wd_pos is known
            "speedup_vs_null": None,  # filled once rewired_deg_null_sculpt_finetune is known
            "geometry": geo,
        }

    # Condition 3: Ghost Sculpt + 0-Step Frozen Classification Probe
    real_probe_acc = float(real_sc_probe["accuracy"])
    conditions["ghost_sculpt_frozen_probe"] = {
        "weight_decay": None,
        "lr": float(genesis_cfg.lr),
        "steps": 0,
        "sculpt_epochs": int(genesis_cfg.epochs),
        "elapsed_sec": real_sculpt_elapsed,
        "sculpt_initial_loss": float(real_sculpt_res.initial_loss),
        "sculpt_final_loss": float(real_sculpt_res.final_loss),
        "sculpt_final_contrastive_loss": float(real_sculpt_res.final_contrastive_loss),
        "sculpt_final_variance_loss": float(real_sculpt_res.final_variance_loss),
        "sculpt_final_covariance_loss": float(real_sculpt_res.final_covariance_loss),
        "effective_rank": float(real_sc_geo["representation_health"]["effective_rank"]),
        "is_collapsed": bool(real_sc_geo["representation_health"]["is_collapsed"]),
        "frozen_probe": real_sc_probe,
        "step0_train_acc": float(real_sc_train_acc),
        "step0_val_acc": float(real_sc_val_acc),
        "final_train_acc": float(real_sc_probe["train_accuracy"]),
        "final_val_acc": real_probe_acc,
        "peak_val_acc": real_probe_acc,
        "min_post_t90_val_acc": real_probe_acc if real_probe_acc >= 0.90 else None,
        "final_weight_l2_norm": float(real_sc_l2),
        "time_to_grokking_90": 0 if real_probe_acc >= 0.90 else None,
        "time_to_grokking_50": 0 if real_probe_acc >= 0.50 else None,
        "speedup_factor": None,
        "speedup_vs_null": None,
        "geometry": real_sc_geo,
    }

    # Compute speedup_factor (vs vanilla_wd_pos) and speedup_vs_null (vs rewired_deg_null_sculpt_finetune)
    baseline_t90 = conditions["vanilla_wd_pos"]["time_to_grokking_90"]
    null_t90 = conditions["rewired_deg_null_sculpt_finetune"]["time_to_grokking_90"]
    for cond_name in (
        "vanilla_wd_pos",
        "vanilla_wd_zero",
        "ghost_sculpt_finetune_wdpos",
        "ghost_sculpt_finetune_wd0",
        "rewired_deg_null_sculpt_finetune",
        "rewired_deg_null_sculpt_finetune_wd0",
    ):
        cond_t90 = conditions[cond_name]["time_to_grokking_90"]
        conditions[cond_name]["speedup_factor"] = _compute_speedup(baseline_t90, cond_t90)
        conditions[cond_name]["speedup_vs_null"] = _compute_speedup(null_t90, cond_t90)

    return {
        "label": exp_label,
        "student_architecture": student_cls.ARCHITECTURE,
        "student_modality": student_modality,
        "student_seed": int(student_seed),
        "base_lr": float(base_lr),
        "base_wd": float(base_wd),
        "mem_snapshot": {
            "mem_steps": int(mem_steps),
            "elapsed_sec": mem_elapsed,
            "train_acc": float(mem_train_acc),
            "val_acc": float(mem_val_acc),
            "weight_l2_norm": float(mem_l2),
            "effective_rank": float(mem_geo["representation_health"]["effective_rank"]),
            "is_collapsed": bool(mem_geo["representation_health"]["is_collapsed"]),
            "history": mem_hist,
            "frozen_probe": mem_probe,
            "geometry": mem_geo,
        },
        "rewired_deg_null_post_sculpt": {
            "elapsed_sec": null_sculpt_elapsed,
            "sculpt_initial_loss": float(null_sculpt_res.initial_loss),
            "sculpt_final_loss": float(null_sculpt_res.final_loss),
            "sculpt_final_contrastive_loss": float(null_sculpt_res.final_contrastive_loss),
            "sculpt_final_variance_loss": float(null_sculpt_res.final_variance_loss),
            "sculpt_final_covariance_loss": float(null_sculpt_res.final_covariance_loss),
            "effective_rank": float(null_sc_geo["representation_health"]["effective_rank"]),
            "is_collapsed": bool(null_sc_geo["representation_health"]["is_collapsed"]),
            "train_acc": float(null_sc_train_acc),
            "val_acc": float(null_sc_val_acc),
            "weight_l2_norm": float(null_sc_l2),
            "frozen_probe": null_sc_probe,
            "geometry": null_sc_geo,
        },
        "frozen_probes": {
            "mem_snapshot": mem_probe,
            "rewired_deg_null": null_sc_probe,
            "real_ghost_sculpt": real_sc_probe,
        },
        "conditions": conditions,
    }


def _chart_connectivity_stats(chart: LocalChart) -> dict[str, Any]:
    """Compute undirected connected-component count and LCC ratio for a LocalChart."""
    n = chart.n_anchors
    if n == 0:
        return {"n_connected_components": 0, "largest_component_ratio": 0.0}
    adj: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        active = chart.weights[i] > 0.0
        for nb in chart.neighbors[i, active]:
            j = int(nb)
            if i != j:
                adj[i].add(j)
                adj[j].add(i)
    visited = [False] * n
    n_cc = 0
    max_cc = 0
    for start in range(n):
        if visited[start]:
            continue
        n_cc += 1
        stack = [start]
        visited[start] = True
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            for nb in adj[node]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        if size > max_cc:
            max_cc = size
    return {
        "n_connected_components": int(n_cc),
        "largest_component_ratio": float(max_cc / n),
    }


def run_experiment(
    *,
    output_dir: str | Path = Path("artifacts/exp08_instant_grokking"),
    registry_dir: str | Path | None = Path("artifacts/body_registry"),
    quick: bool = False,
    p: int | None = None,
    train_fraction: float | None = None,
    n_genesis: int | None = None,
    n_geo: int | None = None,
    k: int | None = None,
    k_genesis: int | None = None,
    k_geo: int | None = None,
    mem_steps: int | None = None,
    sculpt_epochs: int | None = None,
    finetune_steps: int | None = None,
    teacher_steps: int | None = None,
    seed: int = 42,
    student_seed: int = 101,
    min_agreement: float = 0.66,
    metric: str = "cosine",
) -> dict[str, Any]:
    """Run the full Phase 4 M8C-3 Instant Grokking causal experiment."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if quick:
        p_val = 23 if p is None else int(p)
        train_frac_val = 0.5 if train_fraction is None else float(train_fraction)
        n_genesis_val = 100 if n_genesis is None else int(n_genesis)
        n_geo_val = 100 if n_geo is None else int(n_geo)
        k_genesis_val = (
            int(k_genesis)
            if k_genesis is not None
            else (int(k) if k is not None else 10)
        )
        k_geo_val = (
            int(k_geo)
            if k_geo is not None
            else (int(k) if k is not None else 10)
        )
        mem_steps_val = 200 if mem_steps is None else int(mem_steps)
        sculpt_epochs_val = 40 if sculpt_epochs is None else int(sculpt_epochs)
        ft_steps_val = 400 if finetune_steps is None else int(finetune_steps)
        teacher_steps_val = 600 if teacher_steps is None else int(teacher_steps)
        base_ckpts = DEFAULT_QUICK_FINETUNE_CHECKPOINTS
        n_perm_teacher = 25
        n_perm_geo = 25
        lr_trans, wd_trans = 3e-3, 1.5
        lr_onehot, wd_onehot = 5e-3, 2.0
        lr_binary, wd_binary = 3e-3, 1.5
    else:
        p_val = 59 if p is None else int(p)
        train_frac_val = 0.4 if train_fraction is None else float(train_fraction)
        n_genesis_val = 1600 if n_genesis is None else int(n_genesis)
        n_geo_val = 240 if n_geo is None else int(n_geo)
        k_genesis_val = (
            int(k_genesis)
            if k_genesis is not None
            else (int(k) if k is not None else 25)
        )
        k_geo_val = (
            int(k_geo)
            if k_geo is not None
            else (int(k) if k is not None else 15)
        )
        mem_steps_val = 1000 if mem_steps is None else int(mem_steps)
        sculpt_epochs_val = 3000 if sculpt_epochs is None else int(sculpt_epochs)
        ft_steps_val = 5000 if finetune_steps is None else int(finetune_steps)
        teacher_steps_val = 6000 if teacher_steps is None else int(teacher_steps)
        base_ckpts = DEFAULT_FULL_FINETUNE_CHECKPOINTS
        n_perm_teacher = 120
        n_perm_geo = 100
        lr_trans, wd_trans = 1e-3, 1.0
        lr_onehot, wd_onehot = 3e-3, 2.0
        lr_binary, wd_binary = 1e-3, 1.0

    ft_ckpts = tuple(sorted({s for s in base_ckpts if 0 <= s <= ft_steps_val} | {0, ft_steps_val}))

    # ------------------------------------------------------------------
    # R8C2-1 (1): Strict 3-way non-leaking split (train / genesis / holdout_val)
    # ------------------------------------------------------------------
    world = ModularArithWorld(p=p_val, operation="add")
    train_anchors, val_anchors = world.sample_split_anchors(train_frac_val, seed=seed)

    rng_split = np.random.default_rng(seed + 4201)
    perm_val = rng_split.permutation(val_anchors.anchor_ids).astype(np.int64, copy=False)
    if n_genesis_val >= val_anchors.n_anchors:
        raise ValueError(
            f"n_genesis ({n_genesis_val}) must be < val_anchors.n_anchors ({val_anchors.n_anchors})."
        )
    genesis_ids = np.sort(perm_val[:n_genesis_val]).astype(np.int64, copy=False)
    holdout_val_ids = np.sort(perm_val[n_genesis_val:]).astype(np.int64, copy=False)

    rng_geo = np.random.default_rng(seed + 4202)
    n_geo_eff = min(n_geo_val, int(holdout_val_ids.shape[0]))
    holdout_geo_ids = np.sort(
        rng_geo.choice(holdout_val_ids, size=n_geo_eff, replace=False)
    ).astype(np.int64, copy=False)

    genesis_anchors = AnchorSet(
        world_id=world.world_id,
        anchor_ids=genesis_ids,
        metadata={"split": "genesis", "seed": seed + 4201},
    )
    holdout_val_anchors = AnchorSet(
        world_id=world.world_id,
        anchor_ids=holdout_val_ids,
        metadata={"split": "holdout_val", "seed": seed + 4201},
    )
    holdout_geo_anchors = AnchorSet(
        world_id=world.world_id,
        anchor_ids=holdout_geo_ids,
        metadata={"split": "holdout_geo", "seed": seed + 4202},
    )

    # Mandatory runtime disjointness assertions
    train_id_set = set(train_anchors.anchor_ids.tolist())
    genesis_id_set = set(genesis_anchors.anchor_ids.tolist())
    holdout_val_id_set = set(holdout_val_anchors.anchor_ids.tolist())
    holdout_geo_id_set = set(holdout_geo_anchors.anchor_ids.tolist())

    assert train_id_set.isdisjoint(genesis_id_set), "Data leak: train and genesis overlap!"
    assert train_id_set.isdisjoint(holdout_val_id_set), "Data leak: train and holdout_val overlap!"
    assert genesis_id_set.isdisjoint(holdout_val_id_set), "Data leak: genesis and holdout_val overlap!"
    assert holdout_geo_id_set.issubset(holdout_val_id_set), "holdout_geo must be subset of holdout_val!"
    assert train_id_set.isdisjoint(holdout_geo_id_set), "Data leak: train and holdout_geo overlap!"
    assert genesis_id_set.isdisjoint(holdout_geo_id_set), "Data leak: genesis and holdout_geo overlap!"

    train_views = world.render_views(train_anchors)
    train_targets = world.targets_for_anchors(train_anchors)
    genesis_views = world.render_views(genesis_anchors)
    genesis_targets = world.targets_for_anchors(genesis_anchors)
    holdout_val_views = world.render_views(holdout_val_anchors)
    holdout_val_targets = world.targets_for_anchors(holdout_val_anchors)
    holdout_geo_views = world.render_views(holdout_geo_anchors)
    holdout_geo_targets = world.targets_for_anchors(holdout_geo_anchors)

    genesis_gt_s1 = world.ground_truth_chart(genesis_anchors, k=k_genesis_val)
    holdout_geo_gt_s1 = world.ground_truth_chart(holdout_geo_anchors, k=k_geo_val)
    holdout_geo_gt_t2 = world.torus_ground_truth_chart(holdout_geo_anchors, k=k_geo_val)
    holdout_geo_gt_s1_conn = _chart_connectivity_stats(holdout_geo_gt_s1)

    # ------------------------------------------------------------------
    # R8C2-1 (2): Leave-One-Modality-Out 3-View Teachers
    # ------------------------------------------------------------------
    can_reuse_registry = (
        (not quick)
        and (registry_dir is not None)
        and (p_val == 59)
        and (seed == 42)
        and (abs(train_frac_val - 0.4) < 1e-9)
    )
    reg_path = Path(registry_dir) if registry_dir is not None else None

    # Shared Binary Teacher (seed=42)
    binary_reuse = (reg_path / "modular_p59_grok_binary.pt") if (can_reuse_registry and reg_path) else None
    t_binary_42, meta_binary_42 = _load_or_train_teacher(
        ModBinaryMLPBody,
        body_id=f"exp08_teacher_binary_s{seed}",
        p=p_val,
        world_id=world.world_id,
        modality="binary",
        teacher_seed=seed,
        lr=lr_binary,
        weight_decay=wd_binary,
        steps=teacher_steps_val,
        train_view=train_views["binary"],
        train_targets=train_targets,
        holdout_val_view=holdout_val_views["binary"],
        holdout_val_targets=holdout_val_targets,
        reuse_weights_path=binary_reuse,
    )

    # Exp A Teachers (No One-Hot): Transformer(seed=42) + Transformer(seed=43) + Binary(seed=42)
    trans_reuse = (
        (reg_path / "modular_p59_grok_transformer.pt") if (can_reuse_registry and reg_path) else None
    )
    t_trans_42, meta_trans_42 = _load_or_train_teacher(
        ModTransformerBody,
        body_id=f"exp08_teacher_trans_s{seed}",
        p=p_val,
        world_id=world.world_id,
        modality="tokens",
        teacher_seed=seed,
        lr=lr_trans,
        weight_decay=wd_trans,
        steps=teacher_steps_val,
        train_view=train_views["tokens"],
        train_targets=train_targets,
        holdout_val_view=holdout_val_views["tokens"],
        holdout_val_targets=holdout_val_targets,
        reuse_weights_path=trans_reuse,
    )
    t_trans_43, meta_trans_43 = _load_or_train_teacher(
        ModTransformerBody,
        body_id=f"exp08_teacher_trans_s{seed + 1}",
        p=p_val,
        world_id=world.world_id,
        modality="tokens",
        teacher_seed=seed + 1,
        lr=lr_trans,
        weight_decay=wd_trans,
        steps=teacher_steps_val,
        train_view=train_views["tokens"],
        train_targets=train_targets,
        holdout_val_view=holdout_val_views["tokens"],
        holdout_val_targets=holdout_val_targets,
        reuse_weights_path=None,
    )

    # Exp B Teachers (No Transformer): OneHot(seed=42) + OneHot(seed=43) + Binary(seed=42)
    onehot_reuse = (reg_path / "modular_p59_grok_onehot.pt") if (can_reuse_registry and reg_path) else None
    t_onehot_42, meta_onehot_42 = _load_or_train_teacher(
        ModOneHotMLPBody,
        body_id=f"exp08_teacher_onehot_s{seed}",
        p=p_val,
        world_id=world.world_id,
        modality="onehot",
        teacher_seed=seed,
        lr=lr_onehot,
        weight_decay=wd_onehot,
        steps=teacher_steps_val,
        train_view=train_views["onehot"],
        train_targets=train_targets,
        holdout_val_view=holdout_val_views["onehot"],
        holdout_val_targets=holdout_val_targets,
        reuse_weights_path=onehot_reuse,
    )
    t_onehot_43, meta_onehot_43 = _load_or_train_teacher(
        ModOneHotMLPBody,
        body_id=f"exp08_teacher_onehot_s{seed + 1}",
        p=p_val,
        world_id=world.world_id,
        modality="onehot",
        teacher_seed=seed + 1,
        lr=lr_onehot,
        weight_decay=wd_onehot,
        steps=teacher_steps_val,
        train_view=train_views["onehot"],
        train_targets=train_targets,
        holdout_val_view=holdout_val_views["onehot"],
        holdout_val_targets=holdout_val_targets,
        reuse_weights_path=None,
    )

    # Sculpting Teacher Consensus Ghosts on genesis_anchors (k_genesis=25 in full mode)
    teachers_a = [(t_trans_42, "tokens"), (t_trans_43, "tokens"), (t_binary_42, "binary")]
    teachers_b = [(t_onehot_42, "onehot"), (t_onehot_43, "onehot"), (t_binary_42, "binary")]

    ghost_a, ghost_a_info, null_a, null_a_info = _build_teacher_consensus_ghost(
        world_id=world.world_id,
        teachers=teachers_a,
        genesis_views=genesis_views,
        genesis_targets=genesis_targets,
        genesis_gt_s1=genesis_gt_s1,
        p=p_val,
        k=k_genesis_val,
        metric=metric,
        min_agreement=min_agreement,
        n_permutations=n_perm_teacher,
        seed=seed + 7100,
    )
    ghost_b, ghost_b_info, null_b, null_b_info = _build_teacher_consensus_ghost(
        world_id=world.world_id,
        teachers=teachers_b,
        genesis_views=genesis_views,
        genesis_targets=genesis_targets,
        genesis_gt_s1=genesis_gt_s1,
        p=p_val,
        k=k_genesis_val,
        metric=metric,
        min_agreement=min_agreement,
        n_permutations=n_perm_teacher,
        seed=seed + 7200,
    )

    # Non-degenerate 240-anchor (k_geo=15) Teacher Ghost diagnostics aligned with Article 5 §1.1
    _, ghost_a_geo_info, _, null_a_geo_info = _build_teacher_consensus_ghost(
        world_id=world.world_id,
        teachers=teachers_a,
        genesis_views=holdout_geo_views,
        genesis_targets=holdout_geo_targets,
        genesis_gt_s1=holdout_geo_gt_s1,
        p=p_val,
        k=k_geo_val,
        metric=metric,
        min_agreement=min_agreement,
        n_permutations=n_perm_geo,
        seed=seed + 7300,
    )
    ghost_a_geo_info["gt_s1_connectivity"] = holdout_geo_gt_s1_conn

    _, ghost_b_geo_info, _, null_b_geo_info = _build_teacher_consensus_ghost(
        world_id=world.world_id,
        teachers=teachers_b,
        genesis_views=holdout_geo_views,
        genesis_targets=holdout_geo_targets,
        genesis_gt_s1=holdout_geo_gt_s1,
        p=p_val,
        k=k_geo_val,
        metric=metric,
        min_agreement=min_agreement,
        n_permutations=n_perm_geo,
        seed=seed + 7400,
    )
    ghost_b_geo_info["gt_s1_connectivity"] = holdout_geo_gt_s1_conn

    # ------------------------------------------------------------------
    # M8C-3: Unified Soft-Normalized Cosine Sculpting & 7-Condition Comparison
    # ------------------------------------------------------------------
    genesis_cfg = GenesisConfig(
        epochs=sculpt_epochs_val,
        lr=3e-3,
        weight_decay=2.0,
        temperature=0.15,
        var_weight=0.0,
        var_target=0.5,
        cov_weight=0.0,
        soft_norm_c=0.5,
        lr_schedule="constant",
        betas=(0.9, 0.98),
        seed=seed,
    )

    exp_a_result = _run_student_conditions(
        exp_label="Exp A: Student = One-Hot MLP (Teachers: 2x Trans + Binary)",
        student_cls=ModOneHotMLPBody,
        student_modality="onehot",
        student_body_id=f"exp08_student_onehot_s{student_seed}",
        student_seed=student_seed,
        base_lr=lr_onehot,
        base_wd=wd_onehot,
        p=p_val,
        world_id=world.world_id,
        mem_steps=mem_steps_val,
        finetune_steps=ft_steps_val,
        finetune_checkpoints=ft_ckpts,
        genesis_cfg=genesis_cfg,
        teacher_ghost=ghost_a,
        rewired_null_ghost=null_a,
        train_view=train_views["onehot"],
        train_targets=train_targets,
        genesis_view=genesis_views["onehot"],
        holdout_val_view=holdout_val_views["onehot"],
        holdout_val_targets=holdout_val_targets,
        holdout_geo_view=holdout_geo_views["onehot"],
        holdout_geo_targets=holdout_geo_targets,
        holdout_geo_gt_s1=holdout_geo_gt_s1,
        holdout_geo_gt_t2=holdout_geo_gt_t2,
        k_geo=k_geo_val,
        metric=metric,
        n_perm_geo=n_perm_geo,
        seed=seed + 8100,
    )
    exp_a_result["teachers"] = [meta_trans_42, meta_trans_43, meta_binary_42]
    exp_a_result["teacher_ghost"] = ghost_a_info
    exp_a_result["rewired_deg_null_ghost"] = null_a_info
    exp_a_result["teacher_ghost_geo_diagnostic"] = ghost_a_geo_info
    exp_a_result["rewired_deg_null_geo_diagnostic"] = null_a_geo_info

    exp_b_result = _run_student_conditions(
        exp_label="Exp B: Student = Transformer (Teachers: 2x OneHot + Binary)",
        student_cls=ModTransformerBody,
        student_modality="tokens",
        student_body_id=f"exp08_student_trans_s{student_seed}",
        student_seed=student_seed,
        base_lr=lr_trans,
        base_wd=wd_trans,
        p=p_val,
        world_id=world.world_id,
        mem_steps=mem_steps_val,
        finetune_steps=ft_steps_val,
        finetune_checkpoints=ft_ckpts,
        genesis_cfg=genesis_cfg,
        teacher_ghost=ghost_b,
        rewired_null_ghost=null_b,
        train_view=train_views["tokens"],
        train_targets=train_targets,
        genesis_view=genesis_views["tokens"],
        holdout_val_view=holdout_val_views["tokens"],
        holdout_val_targets=holdout_val_targets,
        holdout_geo_view=holdout_geo_views["tokens"],
        holdout_geo_targets=holdout_geo_targets,
        holdout_geo_gt_s1=holdout_geo_gt_s1,
        holdout_geo_gt_t2=holdout_geo_gt_t2,
        k_geo=k_geo_val,
        metric=metric,
        n_perm_geo=n_perm_geo,
        seed=seed + 8200,
    )
    exp_b_result["teachers"] = [meta_onehot_42, meta_onehot_43, meta_binary_42]
    exp_b_result["teacher_ghost"] = ghost_b_info
    exp_b_result["rewired_deg_null_ghost"] = null_b_info
    exp_b_result["teacher_ghost_geo_diagnostic"] = ghost_b_geo_info
    exp_b_result["rewired_deg_null_geo_diagnostic"] = null_b_geo_info

    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary: dict[str, Any] = {
        "experiment_id": "exp08_instant_grokking",
        "world_id": world.world_id,
        "created_at": created_at,
        "config": {
            "quick": quick,
            "p": p_val,
            "operation": "add",
            "train_fraction": train_frac_val,
            "n_genesis": int(genesis_anchors.n_anchors),
            "n_geo": int(holdout_geo_anchors.n_anchors),
            "k": k_geo_val,
            "k_genesis": k_genesis_val,
            "k_geo": k_geo_val,
            "min_agreement": min_agreement,
            "metric": metric,
            "seed": int(seed),
            "student_seed": int(student_seed),
            "mem_steps": int(mem_steps_val),
            "sculpt_epochs": int(sculpt_epochs_val),
            "finetune_steps": int(ft_steps_val),
            "finetune_checkpoints": list(ft_ckpts),
            "teacher_steps": int(teacher_steps_val),
            "genesis_config": genesis_cfg.to_dict(),
        },
        "splits": {
            "n_train": int(train_anchors.n_anchors),
            "n_val_total": int(val_anchors.n_anchors),
            "n_genesis": int(genesis_anchors.n_anchors),
            "n_holdout_val": int(holdout_val_anchors.n_anchors),
            "n_holdout_geo": int(holdout_geo_anchors.n_anchors),
            "all_disjoint": True,
            "train_anchor_ids": train_anchors.anchor_ids.tolist(),
            "genesis_anchor_ids": genesis_anchors.anchor_ids.tolist(),
            "holdout_val_anchor_ids": holdout_val_anchors.anchor_ids.tolist(),
            "holdout_geo_anchor_ids": holdout_geo_anchors.anchor_ids.tolist(),
        },
        "experiments": {
            "exp_a_onehot": exp_a_result,
            "exp_b_transformer": exp_b_result,
        },
        "artifacts": {
            "output_dir": out_dir.as_posix(),
        },
    }

    # ------------------------------------------------------------------
    # R8C2-3: Render 4 PNGs, Base64 report.html, and summary.json
    # ------------------------------------------------------------------
    fig_paths = {
        "01_instant_grokking_curves": plot_instant_grokking_curves(
            summary=summary,
            output_path=out_dir / "01_instant_grokking_curves.png",
        ),
        "02_frozen_probe_and_speedup_bars": plot_frozen_probe_and_speedup_bars(
            summary=summary,
            output_path=out_dir / "02_frozen_probe_and_speedup_bars.png",
        ),
        "03_geometry_and_fourier_shift": plot_geometry_and_fourier_shift(
            summary=summary,
            output_path=out_dir / "03_geometry_and_fourier_shift.png",
        ),
        "04_teacher_ghost_and_controls": plot_teacher_ghost_and_controls(
            summary=summary,
            output_path=out_dir / "04_teacher_ghost_and_controls.png",
        ),
    }
    summary["artifacts"]["figures"] = {k_n: p_o.as_posix() for k_n, p_o in fig_paths.items()}

    report_path = render_instant_grokking_html_report(
        summary=summary,
        figure_paths=fig_paths,
        output_path=out_dir / "report.html",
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
    sp = summary["splits"]
    k_gen = cfg.get("k_genesis", cfg.get("k"))
    k_geo = cfg.get("k_geo", cfg.get("k"))
    gcfg = cfg.get("genesis_config", {})
    print("=" * 116)
    print(f"Project Ghost Phase 4 (M8C-3) Instant Grokking — {summary['world_id']}")
    print(
        f"Config: p={cfg['p']}, quick={cfg['quick']}, "
        f"splits(train/gen/holdout/geo)=({sp['n_train']}/{sp['n_genesis']}/{sp['n_holdout_val']}/{sp['n_holdout_geo']}), "
        f"k_gen={k_gen}, k_geo={k_geo}, mem={cfg['mem_steps']}, sculpt={cfg['sculpt_epochs']}ep, ft={cfg['finetune_steps']}"
    )
    print(
        f"Sculpt: soft_norm_c={gcfg.get('soft_norm_c')}, wd={gcfg.get('weight_decay')}, "
        f"lr={gcfg.get('lr')} ({gcfg.get('lr_schedule')}), betas={gcfg.get('betas')}, "
        f"var_w={gcfg.get('var_weight')}, cov_w={gcfg.get('cov_weight')}"
    )
    for exp_key in ("exp_a_onehot", "exp_b_transformer"):
        exp = summary["experiments"][exp_key]
        tg = exp["teacher_ghost"]
        tg_qe = tg.get("quotient_equivalence_stats", {})
        tg_geo = exp.get("teacher_ghost_geo_diagnostic", {})
        fp_map = exp["frozen_probes"]
        sc_real = exp["conditions"]["ghost_sculpt_frozen_probe"]
        sc_null = exp["rewired_deg_null_post_sculpt"]
        print("-" * 116)
        print(f"[{exp['label']}]")
        print(
            f"  Teacher Ghost [genesis n={tg['n_anchors']}, k={tg.get('k', k_gen)}, edges={tg['n_edges']}]: "
            f"S1_cal={tg['gt_s1_cal']:.4f}, CC={tg['fingerprint']['mean_clustering_coeff']:.4f}, "
            f"d0/d1/d2+={tg_qe.get('d0_fraction', 0.0):.3f}/{tg_qe.get('d1_fraction', 0.0):.3f}/{tg_qe.get('d2_plus_fraction', 0.0):.3f}, "
            f"n_cc={tg_qe.get('n_connected_components')}, LCC={tg_qe.get('largest_component_ratio', 0.0):.4f}"
        )
        if tg_geo:
            geo_qe = tg_geo.get("quotient_equivalence_stats", {})
            print(
                f"  Teacher Ghost [geo diag n={tg_geo['n_anchors']}, k={tg_geo.get('k', k_geo)}, edges={tg_geo['n_edges']}]: "
                f"S1_cal={tg_geo['gt_s1_cal']:.4f}, CC={tg_geo['fingerprint']['mean_clustering_coeff']:.4f}, "
                f"d0/d1/d2+={geo_qe.get('d0_fraction', 0.0):.3f}/{geo_qe.get('d1_fraction', 0.0):.3f}/{geo_qe.get('d2_plus_fraction', 0.0):.3f}, "
                f"n_cc={geo_qe.get('n_connected_components')}, LCC={geo_qe.get('largest_component_ratio', 0.0):.4f}"
            )
        print(
            f"  0-Step Frozen Probe: mem={fp_map['mem_snapshot']['accuracy']:.4f} | "
            f"rewired_null={fp_map['rewired_deg_null']['accuracy']:.4f} (eff_rank={sc_null.get('effective_rank', 0.0):.2f}) | "
            f"real_ghost={fp_map['real_ghost_sculpt']['accuracy']:.4f} (eff_rank={sc_real.get('effective_rank', 0.0):.2f})"
        )
        for c_name in (
            "vanilla_wd_pos",
            "vanilla_wd_zero",
            "ghost_sculpt_frozen_probe",
            "ghost_sculpt_finetune_wdpos",
            "ghost_sculpt_finetune_wd0",
            "rewired_deg_null_sculpt_finetune",
            "rewired_deg_null_sculpt_finetune_wd0",
        ):
            if c_name not in exp["conditions"]:
                continue
            c = exp["conditions"][c_name]
            geo = c["geometry"]
            t90 = c["time_to_grokking_90"]
            sp_val = c.get("speedup_factor")
            sp_null = c.get("speedup_vs_null")
            t90_s = str(t90) if t90 is not None else "None"
            sp_s = f"{sp_val:.2f}x" if sp_val is not None else "—"
            spn_s = f"{sp_null:.2f}x" if sp_null is not None else "—"
            pk_val = c.get("peak_val_acc", c["final_val_acc"])
            min_p90 = c.get("min_post_t90_val_acc")
            min_p90_s = f"{min_p90:.4f}" if min_p90 is not None else "—"
            print(
                f"  {c_name:38s} | T90={t90_s:5s} | sp={sp_s:7s} | sp_null={spn_s:7s} | "
                f"final={c['final_val_acc']:.4f} | peak={pk_val:.4f} | min_p90={min_p90_s:6s} | "
                f"S1={geo['gt_s1_cal']:.4f} | F5={geo['fourier']['top5_energy_ratio']:.4f}"
            )
    print("=" * 116)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Project Ghost Phase 4 (M8C-3): Instant Grokking via Labelless 3-View Consensus Ghost Sculpting."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/exp08_instant_grokking"),
        help="Output directory for PNGs, report.html, and summary.json.",
    )
    parser.add_argument(
        "--registry-dir",
        type=Path,
        default=Path("artifacts/body_registry"),
        help="Directory containing optional pre-trained p=59 grokking teacher weights.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast lightweight mode (p=23, mem=200, sculpt=40ep, ft=400).",
    )
    parser.add_argument("--p", type=int, default=None, help="Prime modulus p (default: 59 full / 23 quick).")
    parser.add_argument("--steps", type=int, default=None, help="Continuation fine-tuning steps (default: 5000 / 400).")
    parser.add_argument("--mem-steps", type=int, default=None, help="Memorization snapshot steps (default: 1000 / 200).")
    parser.add_argument("--sculpt-epochs", type=int, default=None, help="Ghost sculpting epochs (default: 3000 / 40).")
    parser.add_argument("--teacher-steps", type=int, default=None, help="Teacher training steps when not reused.")
    parser.add_argument("--k", type=int, default=None, help="Fallback kNN size for both genesis and geo if specific flags omitted.")
    parser.add_argument("--k-genesis", type=int, default=None, help="kNN neighborhood size for genesis Ghost (default: 25 / 10).")
    parser.add_argument("--k-geo", type=int, default=None, help="kNN neighborhood size for holdout geo diagnostics (default: 15 / 10).")
    parser.add_argument("--n-genesis", type=int, default=None, help="Number of unlabeled genesis anchors (default: 1600 / 100).")
    parser.add_argument("--n-geo", type=int, default=None, help="Number of holdout geometry evaluation anchors (default: 240 / 100).")
    parser.add_argument("--train-fraction", type=float, default=None, help="Train split fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Global deterministic seed.")
    parser.add_argument("--student-seed", type=int, default=101, help="Student initialization seed.")
    args = parser.parse_args(argv)

    summary = run_experiment(
        output_dir=args.output_dir,
        registry_dir=args.registry_dir,
        quick=args.quick,
        p=args.p,
        train_fraction=args.train_fraction,
        n_genesis=args.n_genesis,
        n_geo=args.n_geo,
        k=args.k,
        k_genesis=args.k_genesis,
        k_geo=args.k_geo,
        mem_steps=args.mem_steps,
        sculpt_epochs=args.sculpt_epochs,
        finetune_steps=args.steps,
        teacher_steps=args.teacher_steps,
        seed=args.seed,
        student_seed=args.student_seed,
    )
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
