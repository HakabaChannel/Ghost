"""M7C-3 Topology-Destroying Rewired Null & Continuous Physical Parameter 0-Grad Interpolation (R7C3-2).

Addresses the two open limitations observed in M7C-2:
1. **Topology-destroying edge-rewired null control** (``make_rewired_null_ghost``):
   Destroys local neighborhood clustering and normalized Laplacian spectra while
   preserving node count, directed edge count, and the edge-weight multiset, yielding
   strong separation even under the node-permutation-invariant ``GhostConditioner``.
2. **Continuous physical-parameter corpus & unseen interior 0-grad interpolation**:
   Trains a multi-parameter ``NumericMLPBody`` (6,595 params) corpus across multiple
   Pendulum lengths ``L`` and Lorenz ``rho`` values (all above the Hopf bifurcation
   ``rho_H ~ 24.74``), strictly holding out ``L = 1.5`` and ``rho = 32.0`` (the exact
   OOD parameter values that inverted in M7C-2). Evaluates **0-gradient-step**
   Conditional Weight Diffusion on the unseen ``L = 1.5`` and ``rho = 32.0`` GhostGraphs
   against ``random_init``, ``swapped_ghost_cond``, ``rewired_null_ghost_cond``, and
   post-hoc supervised ``corpus_oracle_interp`` baselines, plus non-gating reference
   extrapolation boundary checks at ``L = 2.4`` and ``rho = 41.0``.

Usage:
    python experiments/exp06_continuous_weight_diffusion.py
    python experiments/exp06_continuous_weight_diffusion.py --quick
    python experiments/exp06_continuous_weight_diffusion.py --output-dir artifacts/exp06_continuous_weight_diffusion --registry-dir artifacts/body_registry/m7c3_continuous_corpus
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Ensure local src/ is importable when running directly as a script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ghost.bodies import (
    BaseBody,
    HistorySeqBody,
    NumericMLPBody,
    VisionCNNBody,
    compute_regression_metrics,
)
from ghost.bodies.registry import compute_standardization_stats, save_body_registry_entry
from ghost.core.consensus import extract_consensus_ghost
from ghost.core.knn import build_local_chart
from ghost.core.null_calibration import calibrate_pair
from ghost.core.types import AnchorSet, BodyRegistryEntry, GhostGraph, LocalChart, ObservationView
from ghost.eval.layer_selector import select_best_ghost_layers
from ghost.eval.metrics import compute_ghost_fingerprint, evaluate_chart_against_ground_truth
from ghost.genesis import (
    ConditionalWeightDiffusion,
    GhostConditioner,
    WeightDiffusionConfig,
    WeightManifest,
    align_mlp_to_reference,
    build_weight_manifest,
    check_representation_health,
    evaluate_frozen_linear_probe,
    make_rewired_null_ghost,
    make_shuffled_null_ghost,
    pack_model_weights,
    unpack_model_weights,
)
from ghost.viz import (
    plot_condition_space_and_rewired_separation,
    plot_continuous_manifold_pc12,
    plot_interp_four_condition_and_rewired_null,
    render_continuous_diffusion_html_report,
)
from ghost.worlds.lorenz import LorenzWorld
from ghost.worlds.lorenz.physics import LorenzParams
from ghost.worlds.pendulum import PendulumWorld
from ghost.worlds.pendulum.physics import PendulumParams

_MLP_LINEAR_CHAIN: tuple[str, ...] = ("layer_1", "layer_2", "latent", "head")
_EVAL_LAYERS: tuple[str, ...] = ("layer_2", "latent")

_PENDULUM_L_INTERP: float = 1.5
_LORENZ_RHO_INTERP: float = 32.0
_PENDULUM_L_EXTRAP: float = 2.4
_LORENZ_RHO_EXTRAP: float = 41.0


def _load_optional_json(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _param_tag(val: float) -> str:
    return f"{val:.2f}".replace(".", "p")


def _sample_world_anchors(
    world: PendulumWorld | LorenzWorld,
    *,
    n: int,
    seed: int,
) -> AnchorSet:
    if isinstance(world, PendulumWorld):
        return world.sample_uniform_anchors(n=n, seed=seed)
    return world.sample_anchors(n=n, seed=seed)


def _pairwise_l2_stats(vectors: np.ndarray) -> dict[str, float]:
    arr = np.asarray(vectors, dtype=np.float64)
    n = arr.shape[0]
    if n < 2:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    dists: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(float(np.linalg.norm(arr[i] - arr[j])))
    d_arr = np.asarray(dists, dtype=np.float64)
    return {
        "mean": float(np.mean(d_arr)),
        "std": float(np.std(d_arr, ddof=0)),
        "min": float(np.min(d_arr)),
        "max": float(np.max(d_arr)),
    }


def _cross_group_l2_stats(group_a: np.ndarray, group_b: np.ndarray) -> dict[str, float]:
    a = np.asarray(group_a, dtype=np.float64)
    b = np.asarray(group_b, dtype=np.float64)
    dists = [
        float(np.linalg.norm(a[i] - b[j]))
        for i in range(a.shape[0])
        for j in range(b.shape[0])
    ]
    d_arr = np.asarray(dists, dtype=np.float64)
    return {
        "mean": float(np.mean(d_arr)),
        "std": float(np.std(d_arr, ddof=0)),
        "min": float(np.min(d_arr)),
        "max": float(np.max(d_arr)),
    }


def _svd_cumulative_variance(
    matrix: np.ndarray,
) -> tuple[list[float], np.ndarray, np.ndarray, np.ndarray]:
    w = np.asarray(matrix, dtype=np.float64)
    w_mean = np.mean(w, axis=0)
    w_std_raw = np.std(w, axis=0, ddof=0)
    w_std = np.where(w_std_raw < 1e-6, 1.0, w_std_raw)
    w_norm = (w - w_mean[None, :]) / w_std[None, :]
    _, svals, vt = np.linalg.svd(w_norm, full_matrices=False)
    energy = svals ** 2
    total = float(np.sum(energy))
    if total <= 1e-12:
        cum = [1.0 for _ in range(len(svals))]
    else:
        cum = [float(v) for v in np.cumsum(energy) / total]
    return cum, w_mean, w_std, vt


def _train_lobo_teachers(
    *,
    world: PendulumWorld | LorenzWorld,
    world_prefix: str,
    horizon_steps: int,
    n_train: int,
    teacher_epochs: Mapping[str, int],
    seed_base: int,
    k: int,
    metric: str,
    n_layer_sel: int,
    n_perm_select: int,
) -> tuple[list[tuple[str, BaseBody]], dict[str, str], dict[str, dict[str, float]]]:
    """Train strict LOBO cross-modal teachers (VisionCNN + HistorySeq; NumericMLP excluded)."""
    train_anchors = _sample_world_anchors(world, n=n_train, seed=seed_base + 1)
    train_views = world.render_views(train_anchors)
    train_targets = world.render_targets(train_anchors, horizon_steps=horizon_steps)["next_state"]

    seq_input_dim = int(train_views["sequence"].data.shape[-1])
    t_vis = VisionCNNBody(
        body_id=f"{world_prefix}_teacher_vision",
        in_channels=2,
        image_size=world.image_size,
        output_dim=3,
        init_seed=seed_base + 202,
    )
    t_seq = HistorySeqBody(
        body_id=f"{world_prefix}_teacher_seq",
        sequence_length=world.sequence_length,
        input_dim=seq_input_dim,
        output_dim=3,
        init_seed=seed_base + 303,
    )
    teachers: list[tuple[str, BaseBody, int]] = [
        ("image", t_vis, seed_base + 222),
        ("sequence", t_seq, seed_base + 333),
    ]

    sel_anchors = _sample_world_anchors(world, n=n_layer_sel, seed=seed_base + 500)
    sel_views = world.render_views(sel_anchors)
    sel_targets = world.render_targets(sel_anchors, horizon_steps=horizon_steps)["next_state"]

    teacher_metrics: dict[str, dict[str, float]] = {}
    layer_charts: dict[str, dict[str, LocalChart]] = {}
    for view_key, body, fit_seed in teachers:
        body.fit(
            train_views[view_key],
            train_targets,
            seed=fit_seed,
            epochs=int(teacher_epochs[view_key]),
        )
        preds = body.predict(sel_views[view_key])  # type: ignore[attr-defined]
        reg = compute_regression_metrics(sel_targets, preds)
        teacher_metrics[body.body_id] = {
            "r2": float(reg["r2"]),
            "mse": float(reg["mse"]),
        }
        layers = list(body.spec().layer_dims.keys())
        embs = body.extract_embeddings(sel_views[view_key], layers)
        layer_charts[body.body_id] = {
            lname: build_local_chart(bundle, k=k, metric=metric)
            for lname, bundle in embs.items()
        }

    sel_res = select_best_ghost_layers(
        layer_charts,
        n_permutations=n_perm_select,
        seed=seed_base + 550,
    )
    selected_layers = dict(sel_res.selected_layers)
    return [(vk, b) for vk, b, _ in teachers], selected_layers, teacher_metrics


def _extract_teacher_ghost_on_anchors(
    *,
    world: PendulumWorld | LorenzWorld,
    teachers: Sequence[tuple[str, BaseBody]],
    selected_layers: Mapping[str, str],
    anchors: AnchorSet,
    k: int,
    metric: str,
    n_perm_consensus: int,
    seed: int,
) -> tuple[GhostGraph, list[LocalChart]]:
    views = world.render_views(anchors)
    charts: list[LocalChart] = []
    for view_key, body in teachers:
        lname = selected_layers[body.body_id]
        emb = body.extract_embeddings(views[view_key], [lname])[lname]
        charts.append(build_local_chart(emb, k=k, metric=metric))

    consensus = extract_consensus_ghost(
        world_id=world.world_id,
        charts=charts,
        min_agreement=0.67,
        mutual=False,
        n_permutations=n_perm_consensus,
        seed=seed,
    )
    if consensus.ghost is None:
        raise RuntimeError(
            f"Consensus Ghost extraction yielded zero edges for world {world.world_id!r} (seed={seed})."
        )
    return consensus.ghost, charts


def _evaluate_numeric_body_layers(
    *,
    body: NumericMLPBody,
    probe_train_view: ObservationView,
    probe_train_targets: np.ndarray,
    eval_view: ObservationView,
    eval_targets: np.ndarray,
    eval_gt_chart: LocalChart,
    ref_teacher_eval_charts: Sequence[LocalChart],
    k: int,
    metric: str,
    n_perm_eval: int,
    seed: int,
    ridge_alpha: float = 1e-2,
) -> dict[str, dict[str, Any]]:
    probe_embs = body.extract_embeddings(probe_train_view, _EVAL_LAYERS)
    eval_embs = body.extract_embeddings(eval_view, _EVAL_LAYERS)

    out: dict[str, dict[str, Any]] = {}
    for idx, lname in enumerate(_EVAL_LAYERS):
        p_emb = probe_embs[lname]
        e_emb = eval_embs[lname]

        health = check_representation_health(e_emb)
        probe = evaluate_frozen_linear_probe(
            p_emb,
            probe_train_targets,
            e_emb,
            eval_targets,
            ridge_alpha=ridge_alpha,
        )
        try:
            e_chart = build_local_chart(e_emb, k=k, metric=metric)
            gt_cal = calibrate_pair(
                e_chart,
                eval_gt_chart,
                n_permutations=n_perm_eval,
                seed=seed + idx * 19,
            )
            gt_prf = evaluate_chart_against_ground_truth(e_chart, eval_gt_chart)
            ref_scores = [
                calibrate_pair(
                    e_chart,
                    t_chart,
                    n_permutations=n_perm_eval,
                    seed=seed + idx * 19 + 100 + t_idx,
                ).calibrated_score
                for t_idx, t_chart in enumerate(ref_teacher_eval_charts)
            ]
            gt_cal_score = float(gt_cal.calibrated_score)
            gt_f1 = float(gt_prf["f1"])
            ref_cal_score = float(np.mean(ref_scores))
        except ValueError:
            gt_cal_score = 0.0
            gt_f1 = 0.0
            ref_cal_score = 0.0

        out[lname] = {
            "ref_ghost_calibrated_alignment": ref_cal_score,
            "gt_calibrated_alignment": gt_cal_score,
            "gt_f1": gt_f1,
            "linear_probe_r2": float(probe.r2),
            "linear_probe_mse": float(probe.mse),
            "effective_rank": float(health.effective_rank),
            "participation_ratio": float(health.participation_ratio),
            "median_dim_std": float(health.median_dim_std),
            "min_dim_std": float(health.min_dim_std),
            "is_collapsed": bool(health.is_collapsed),
        }
    return out


def _aggregate_seed_evaluations(
    per_seed_layers: Sequence[Mapping[str, Mapping[str, Any]]],
    *,
    generated_weights: Sequence[np.ndarray] | None = None,
    corpus_weights: np.ndarray | None = None,
    gen_times_ms: Sequence[float] | None = None,
) -> dict[str, Any]:
    scalar_keys = (
        "ref_ghost_calibrated_alignment",
        "gt_calibrated_alignment",
        "gt_f1",
        "linear_probe_r2",
        "linear_probe_mse",
        "effective_rank",
        "participation_ratio",
        "median_dim_std",
        "min_dim_std",
    )
    layers_summary: dict[str, Any] = {}
    for lname in _EVAL_LAYERS:
        layer_agg: dict[str, Any] = {}
        for skey in scalar_keys:
            vals = np.asarray([float(run[lname][skey]) for run in per_seed_layers], dtype=np.float64)
            layer_agg[skey] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "values": [float(v) for v in vals],
            }
        collapsed_flags = [bool(run[lname]["is_collapsed"]) for run in per_seed_layers]
        layer_agg["any_collapsed"] = any(collapsed_flags)
        layer_agg["collapsed_count"] = int(sum(collapsed_flags))
        layers_summary[lname] = layer_agg

    result: dict[str, Any] = {
        "n_seeds": len(per_seed_layers),
        "layers": layers_summary,
    }

    if generated_weights is not None and len(generated_weights) > 0:
        w_mat = np.stack(generated_weights, axis=0).astype(np.float64)
        if corpus_weights is not None and corpus_weights.shape[0] > 0:
            c_mat = np.asarray(corpus_weights, dtype=np.float64)
            min_dists = [
                float(np.min(np.linalg.norm(c_mat - w_mat[i][None, :], axis=1)))
                for i in range(w_mat.shape[0])
            ]
            md_arr = np.asarray(min_dists, dtype=np.float64)
            result["min_corpus_l2"] = {
                "mean": float(np.mean(md_arr)),
                "std": float(np.std(md_arr, ddof=0)),
                "min": float(np.min(md_arr)),
                "max": float(np.max(md_arr)),
            }
        result["pairwise_seed_l2"] = _pairwise_l2_stats(w_mat)

    if gen_times_ms is not None and len(gen_times_ms) > 0:
        t_arr = np.asarray(gen_times_ms, dtype=np.float64)
        result["generation_time_ms"] = {
            "mean": float(np.mean(t_arr)),
            "std": float(np.std(t_arr, ddof=0)),
            "min": float(np.min(t_arr)),
            "max": float(np.max(t_arr)),
        }

    return result


def _evaluate_zero_grad_condition(
    *,
    diffusion: ConditionalWeightDiffusion | None,
    cond_ghost: GhostGraph | None,
    manifest: WeightManifest,
    sample_seeds: Sequence[int],
    unlabeled_input_mean: np.ndarray,
    unlabeled_input_std: np.ndarray,
    probe_train_view: ObservationView,
    probe_train_targets: np.ndarray,
    eval_view: ObservationView,
    eval_targets: np.ndarray,
    eval_gt_chart: LocalChart,
    ref_teacher_eval_charts: Sequence[LocalChart],
    corpus_weights: np.ndarray,
    k: int,
    metric: str,
    n_perm_eval: int,
    eval_seed_base: int,
    label_prefix: str,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Evaluate either random_init or 0-grad ConditionalWeightDiffusion across ``sample_seeds``."""
    per_seed_evals: list[dict[str, dict[str, Any]]] = []
    sampled_weights: list[np.ndarray] = []
    gen_times_ms: list[float] = []

    for s_idx, s_val in enumerate(sample_seeds):
        body = NumericMLPBody(
            body_id=f"{label_prefix}_seed{s_idx:02d}",
            input_dim=3,
            hidden_dims=(64, 64),
            latent_dim=32,
            output_dim=3,
            init_seed=int(s_val),
        )
        if diffusion is not None and cond_ghost is not None:
            # Strictly unlabeled input standardization ONLY (target_mean/std untouched).
            body.model.set_input_stats(unlabeled_input_mean, unlabeled_input_std)  # type: ignore[operator]
            t0 = time.perf_counter()
            w_gen = diffusion.sample_weights(cond_ghost, seed=int(s_val))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            unpack_model_weights(body.model, w_gen, manifest)
            sampled_weights.append(np.asarray(w_gen, dtype=np.float32))
            gen_times_ms.append(float(elapsed_ms))

        layer_metrics = _evaluate_numeric_body_layers(
            body=body,
            probe_train_view=probe_train_view,
            probe_train_targets=probe_train_targets,
            eval_view=eval_view,
            eval_targets=eval_targets,
            eval_gt_chart=eval_gt_chart,
            ref_teacher_eval_charts=ref_teacher_eval_charts,
            k=k,
            metric=metric,
            n_perm_eval=n_perm_eval,
            seed=eval_seed_base + s_idx * 97,
        )
        per_seed_evals.append(layer_metrics)

    agg = _aggregate_seed_evaluations(
        per_seed_evals,
        generated_weights=sampled_weights if sampled_weights else None,
        corpus_weights=corpus_weights if sampled_weights else None,
        gen_times_ms=gen_times_ms if gen_times_ms else None,
    )
    return agg, sampled_weights


def _prepare_target_world_bundle(
    *,
    world: PendulumWorld | LorenzWorld,
    world_prefix: str,
    horizon_steps: int,
    n_teacher_train: int,
    teacher_epochs: Mapping[str, int],
    n_layer_sel: int,
    n_ghost_anchors: int,
    n_probe_train: int,
    n_eval: int,
    k: int,
    metric: str,
    n_perm_select: int,
    n_perm_consensus: int,
    seed_base: int,
) -> dict[str, Any]:
    """Train LOBO teachers and prepare unseen GhostGraph + probe/eval splits for a target world."""
    teachers, sel_layers, teacher_metrics = _train_lobo_teachers(
        world=world,
        world_prefix=world_prefix,
        horizon_steps=horizon_steps,
        n_train=n_teacher_train,
        teacher_epochs=teacher_epochs,
        seed_base=seed_base,
        k=k,
        metric=metric,
        n_layer_sel=n_layer_sel,
        n_perm_select=n_perm_select,
    )
    ghost_anchors = _sample_world_anchors(world, n=n_ghost_anchors, seed=seed_base + 601)
    ghost_graph, _ = _extract_teacher_ghost_on_anchors(
        world=world,
        teachers=teachers,
        selected_layers=sel_layers,
        anchors=ghost_anchors,
        k=k,
        metric=metric,
        n_perm_consensus=n_perm_consensus,
        seed=seed_base + 611,
    )
    probe_anchors = _sample_world_anchors(world, n=n_probe_train, seed=seed_base + 701)
    probe_views = world.render_views(probe_anchors)
    probe_targets = world.render_targets(probe_anchors, horizon_steps=horizon_steps)["next_state"]
    unlabeled_mean, unlabeled_std = compute_standardization_stats(probe_views["numeric"].data)

    eval_anchors = _sample_world_anchors(world, n=n_eval, seed=seed_base + 801)
    eval_views = world.render_views(eval_anchors)
    eval_targets = world.render_targets(eval_anchors, horizon_steps=horizon_steps)["next_state"]
    eval_gt_chart = world.ground_truth_chart(eval_anchors, k=k)
    _, ref_eval_charts = _extract_teacher_ghost_on_anchors(
        world=world,
        teachers=teachers,
        selected_layers=sel_layers,
        anchors=eval_anchors,
        k=k,
        metric=metric,
        n_perm_consensus=n_perm_consensus,
        seed=seed_base + 811,
    )
    return {
        "world": world,
        "teachers": teachers,
        "selected_layers": sel_layers,
        "teacher_metrics": teacher_metrics,
        "ghost": ghost_graph,
        "probe_view": probe_views["numeric"],
        "probe_targets": probe_targets,
        "unlabeled_mean": unlabeled_mean,
        "unlabeled_std": unlabeled_std,
        "eval_view": eval_views["numeric"],
        "eval_targets": eval_targets,
        "eval_gt_chart": eval_gt_chart,
        "ref_eval_charts": ref_eval_charts,
    }


def _train_posthoc_oracle(
    *,
    world: PendulumWorld | LorenzWorld,
    bundle: Mapping[str, Any],
    horizon_steps: int,
    n_corpus_train: int,
    corpus_epochs: int,
    n_oracle_seeds: int,
    k: int,
    metric: str,
    n_perm_eval: int,
    seed_base: int,
    label_prefix: str,
) -> dict[str, Any]:
    """Train post-hoc supervised reference NumericMLPBodies strictly for upper-bound comparison."""
    train_anchors = _sample_world_anchors(world, n=n_corpus_train, seed=seed_base + 1)
    train_views = world.render_views(train_anchors)
    train_targets = world.render_targets(train_anchors, horizon_steps=horizon_steps)["next_state"]

    per_seed_evals: list[dict[str, dict[str, Any]]] = []
    for s_idx in range(n_oracle_seeds):
        body = NumericMLPBody(
            body_id=f"{label_prefix}_oracle_seed{s_idx:02d}",
            input_dim=3,
            hidden_dims=(64, 64),
            latent_dim=32,
            output_dim=3,
            init_seed=seed_base + 100 + s_idx,
        )
        body.fit(
            train_views["numeric"],
            train_targets,
            seed=seed_base + 200 + s_idx,
            epochs=corpus_epochs,
        )
        per_seed_evals.append(
            _evaluate_numeric_body_layers(
                body=body,
                probe_train_view=bundle["probe_view"],
                probe_train_targets=bundle["probe_targets"],
                eval_view=bundle["eval_view"],
                eval_targets=bundle["eval_targets"],
                eval_gt_chart=bundle["eval_gt_chart"],
                ref_teacher_eval_charts=bundle["ref_eval_charts"],
                k=k,
                metric=metric,
                n_perm_eval=n_perm_eval,
                seed=seed_base + 300 + s_idx * 97,
            )
        )
    return _aggregate_seed_evaluations(per_seed_evals)


def _compute_null_separation_metrics(
    *,
    conditioner: GhostConditioner,
    orig_ghost: GhostGraph,
    shuffled_ghost: GhostGraph,
    rewired_er_ghost: GhostGraph,
    rewired_deg_ghost: GhostGraph,
) -> dict[str, float]:
    """Measure standardized GhostConditioner separation and clustering destruction."""
    c_orig = conditioner.transform(orig_ghost).astype(np.float64)
    c_shuf = conditioner.transform(shuffled_ghost).astype(np.float64)
    c_er = conditioner.transform(rewired_er_ghost).astype(np.float64)
    c_deg = conditioner.transform(rewired_deg_ghost).astype(np.float64)

    # Last 3 features of extract_ghost_condition_vector are null-calibration scalars;
    # prefix [:-3] captures pure topological/spectral/degree/edge-weight structure.
    fp_orig = compute_ghost_fingerprint(orig_ghost, n_eigenvalues=conditioner.config.n_eigs)
    fp_shuf = compute_ghost_fingerprint(shuffled_ghost, n_eigenvalues=conditioner.config.n_eigs)
    fp_er = compute_ghost_fingerprint(rewired_er_ghost, n_eigenvalues=conditioner.config.n_eigs)
    fp_deg = compute_ghost_fingerprint(rewired_deg_ghost, n_eigenvalues=conditioner.config.n_eigs)

    return {
        "orig_vs_shuffled_cond_l2": float(np.linalg.norm(c_orig - c_shuf)),
        "orig_vs_rewired_er_cond_l2": float(np.linalg.norm(c_orig - c_er)),
        "orig_vs_rewired_deg_cond_l2": float(np.linalg.norm(c_orig - c_deg)),
        "topo_orig_vs_shuffled_l2": float(np.linalg.norm(c_orig[:-3] - c_shuf[:-3])),
        "topo_orig_vs_rewired_er_l2": float(np.linalg.norm(c_orig[:-3] - c_er[:-3])),
        "topo_orig_vs_rewired_deg_l2": float(np.linalg.norm(c_orig[:-3] - c_deg[:-3])),
        "clustering_orig": float(fp_orig.mean_clustering_coeff),
        "clustering_shuffled": float(fp_shuf.mean_clustering_coeff),
        "clustering_rewired_er": float(fp_er.mean_clustering_coeff),
        "clustering_rewired_deg": float(fp_deg.mean_clustering_coeff),
    }


def _build_prior_m7c2_ood_comparison(
    *,
    exp05_summary: Mapping[str, Any] | None,
    exp05_path: Path,
    p_interp_conds: Mapping[str, Any],
    l_interp_conds: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(exp05_summary, Mapping) or "ood_variants" not in exp05_summary:
        return {"available": False, "source_path": None}

    ood = exp05_summary["ood_variants"]
    p_ood = ood.get("pendulum_ood", {}).get("conditions", {})
    l_ood = ood.get("lorenz_ood", {}).get("conditions", {})
    if not p_ood or not l_ood:
        return {"available": False, "source_path": None}

    def _ref(conds: Mapping[str, Any], key: str) -> float:
        return float(conds[key]["layers"]["latent"]["ref_ghost_calibrated_alignment"]["mean"])

    return {
        "available": True,
        "source_path": str(exp05_path),
        "pendulum_L1p5": {
            "m7c2_matched": _ref(p_ood, "matched_ghost_zero_grad"),
            "m7c2_swapped": _ref(p_ood, "swapped_ghost_cond"),
            "m7c2_random": _ref(p_ood, "random_init"),
            "m7c3_matched": _ref(p_interp_conds, "matched_interp_zero_grad"),
            "m7c3_swapped": _ref(p_interp_conds, "swapped_ghost_cond"),
            "m7c3_rewired_null": _ref(p_interp_conds, "rewired_null_ghost_cond"),
            "m7c3_random": _ref(p_interp_conds, "random_init"),
        },
        "lorenz_rho32": {
            "m7c2_matched": _ref(l_ood, "matched_ghost_zero_grad"),
            "m7c2_swapped": _ref(l_ood, "swapped_ghost_cond"),
            "m7c2_random": _ref(l_ood, "random_init"),
            "m7c3_matched": _ref(l_interp_conds, "matched_interp_zero_grad"),
            "m7c3_swapped": _ref(l_interp_conds, "swapped_ghost_cond"),
            "m7c3_rewired_null": _ref(l_interp_conds, "rewired_null_ghost_cond"),
            "m7c3_random": _ref(l_interp_conds, "random_init"),
        },
    }


def run_experiment(
    *,
    output_dir: Path | str | None = None,
    registry_dir: Path | str | None = None,
    quick: bool = False,
    exp05_summary_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run the M7C-3 continuous physical-parameter corpus & 0-grad interpolation experiment."""
    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path("artifacts/exp06_continuous_weight_diffusion")
    )
    reg_dir = (
        Path(registry_dir)
        if registry_dir is not None
        else Path("artifacts/body_registry/m7c3_continuous_corpus")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    reg_dir.mkdir(parents=True, exist_ok=True)

    exp05_path = (
        Path(exp05_summary_path)
        if exp05_summary_path is not None
        else Path("artifacts/exp05_weight_diffusion/summary.json")
    )

    k = 10
    metric = "cosine"
    pendulum_horizon = 1
    lorenz_horizon = 5

    if quick:
        L_train: tuple[float, ...] = (0.6, 1.0, 2.0)
        rho_train: tuple[float, ...] = (27.0, 30.0, 35.0)
        seeds_per_param = 3
        n_teacher_train = 450
        n_extrap_teacher_train = 220
        n_layer_sel = 100
        n_corpus_train = 450
        n_ghost_anchors = 110
        n_probe_train = 100
        n_eval = 110
        teacher_epochs = {"image": 35, "sequence": 42}
        extrap_teacher_epochs = {"image": 16, "sequence": 22}
        corpus_epochs = 80
        n_perm_select = 20
        n_perm_consensus = 25
        n_perm_eval = 25
        n_sample_seeds = 3
        n_oracle_seeds = 2
        diff_cfg = WeightDiffusionConfig(
            latent_dim=17,
            hidden_dim=128,
            n_blocks=3,
            diffusion_steps=35,
            epochs=1000,
            batch_size=18,
            lr=2.5e-3,
            weight_decay=1e-4,
            cfg_dropout=0.15,
            guidance_scale=1.2,
            seed=60001,
        )
    else:
        L_train = (0.6, 0.8, 1.0, 1.2, 1.8, 2.0)
        rho_train = (26.0, 28.0, 30.0, 34.0, 36.0, 38.0)
        seeds_per_param = 3
        n_teacher_train = 800
        n_extrap_teacher_train = 700
        n_layer_sel = 160
        n_corpus_train = 900
        n_ghost_anchors = 160
        n_probe_train = 180
        n_eval = 180
        teacher_epochs = {"image": 45, "sequence": 60}
        extrap_teacher_epochs = {"image": 40, "sequence": 55}
        corpus_epochs = 85
        n_perm_select = 40
        n_perm_consensus = 60
        n_perm_eval = 80
        n_sample_seeds = 4
        n_oracle_seeds = 3
        diff_cfg = WeightDiffusionConfig(
            latent_dim=35,
            hidden_dim=128,
            n_blocks=3,
            diffusion_steps=40,
            epochs=1000,
            batch_size=18,
            lr=2.5e-3,
            weight_decay=1e-4,
            cfg_dropout=0.15,
            guidance_scale=1.2,
            seed=60001,
        )

    # Strict non-leakage assertions: unseen interpolation & extrapolation targets MUST NOT appear in training grids.
    assert _PENDULUM_L_INTERP not in L_train, "Leakage detected: L_interp in L_train"
    assert _LORENZ_RHO_INTERP not in rho_train, "Leakage detected: rho_interp in rho_train"
    assert _PENDULUM_L_EXTRAP not in L_train, "Leakage detected: L_extrap in L_train"
    assert _LORENZ_RHO_EXTRAP not in rho_train, "Leakage detected: rho_extrap in rho_train"

    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # =========================================================================
    # 1. Continuous Parameter Corpus Construction (Strict Non-Leakage)
    # =========================================================================
    corpus_bodies: list[NumericMLPBody] = []
    corpus_ghosts: list[GhostGraph] = []
    corpus_world_tags: list[str] = []
    corpus_param_values: list[float] = []
    registry_entries_meta: list[dict[str, Any]] = []

    # 1a. Pendulum continuous L_train corpus
    for p_idx, length_val in enumerate(L_train):
        p_tag = _param_tag(length_val)
        p_world = PendulumWorld(
            params=PendulumParams(length=float(length_val)),
            world_id=f"pendulum_L{p_tag}",
        )
        p_seed_base = 100000 + p_idx * 1000
        p_teachers, p_sel_layers, _ = _train_lobo_teachers(
            world=p_world,
            world_prefix=f"pendulum_L{p_tag}",
            horizon_steps=pendulum_horizon,
            n_train=n_teacher_train,
            teacher_epochs=teacher_epochs,
            seed_base=p_seed_base,
            k=k,
            metric=metric,
            n_layer_sel=n_layer_sel,
            n_perm_select=n_perm_select,
        )

        c_train_anchors = _sample_world_anchors(p_world, n=n_corpus_train, seed=p_seed_base + 700)
        c_train_views = p_world.render_views(c_train_anchors)
        c_train_targets = p_world.render_targets(c_train_anchors, horizon_steps=pendulum_horizon)[
            "next_state"
        ]
        c_eval_anchors = _sample_world_anchors(p_world, n=n_eval, seed=p_seed_base + 750)
        c_eval_views = p_world.render_views(c_eval_anchors)
        c_eval_targets = p_world.render_targets(c_eval_anchors, horizon_steps=pendulum_horizon)[
            "next_state"
        ]

        for s_idx in range(seeds_per_param):
            entry_id = f"m7c3_pendulum_L{p_tag}_seed{s_idx:02d}"
            body = NumericMLPBody(
                body_id=entry_id,
                input_dim=3,
                hidden_dims=(64, 64),
                latent_dim=32,
                output_dim=3,
                init_seed=p_seed_base + 800 + s_idx,
            )
            body.fit(
                c_train_views["numeric"],
                c_train_targets,
                seed=p_seed_base + 850 + s_idx,
                epochs=corpus_epochs,
            )
            preds = body.predict(c_eval_views["numeric"])
            reg = compute_regression_metrics(c_eval_targets, preds)

            # Strictly independent anchor_seed per body for GhostGraph extraction.
            g_anchor_seed = p_seed_base + 900 + s_idx
            g_anchors = _sample_world_anchors(p_world, n=n_ghost_anchors, seed=g_anchor_seed)
            ghost_graph, _ = _extract_teacher_ghost_on_anchors(
                world=p_world,
                teachers=p_teachers,
                selected_layers=p_sel_layers,
                anchors=g_anchors,
                k=k,
                metric=metric,
                n_perm_consensus=n_perm_consensus,
                seed=p_seed_base + 950 + s_idx,
            )

            weights_path = reg_dir / f"{entry_id}.pt"
            json_path = reg_dir / f"{entry_id}.json"
            body.export_weights(weights_path)
            reg_entry = BodyRegistryEntry(
                entry_id=entry_id,
                body_spec=body.spec(),
                atlas_id=f"m7c3_ghost_pendulum_L{p_tag}_seed{s_idx:02d}",
                world_id=p_world.world_id,
                weights_path=str(weights_path),
                metrics={
                    "holdout_r2": float(reg["r2"]),
                    "holdout_mse": float(reg["mse"]),
                    "ghost_calibrated_alignment": float(ghost_graph.calibrated_alignment_score),
                },
                created_at=created_at,
                metadata={
                    "world_key": "pendulum",
                    "param_name": "length",
                    "param_value": float(length_val),
                    "length": float(length_val),
                    "gravity": 9.81,
                    "seed_index": s_idx,
                    "ghost_anchor_seed": g_anchor_seed,
                    "parameter_count": int(body.parameter_count),
                },
            )
            save_body_registry_entry(reg_entry, json_path)

            corpus_bodies.append(body)
            corpus_ghosts.append(ghost_graph)
            corpus_world_tags.append("pendulum")
            corpus_param_values.append(float(length_val))
            registry_entries_meta.append(
                {
                    "entry_id": entry_id,
                    "world_key": "pendulum",
                    "world_id": p_world.world_id,
                    "param_name": "length",
                    "param_value": float(length_val),
                    "json_path": str(json_path),
                    "weights_path": str(weights_path),
                    "parameter_count": int(body.parameter_count),
                    "ghost_anchor_seed": g_anchor_seed,
                    "holdout_r2": float(reg["r2"]),
                    "ghost_calibrated_alignment": float(ghost_graph.calibrated_alignment_score),
                }
            )

    n_p = len(corpus_bodies)

    # 1b. Lorenz continuous rho_train corpus (all > Hopf bifurcation rho_H ~ 24.74)
    for l_idx, rho_val in enumerate(rho_train):
        l_tag = _param_tag(rho_val)
        l_world = LorenzWorld(
            params=LorenzParams(rho=float(rho_val)),
            world_id=f"lorenz_rho{l_tag}",
        )
        l_seed_base = 200000 + l_idx * 1000
        l_teachers, l_sel_layers, _ = _train_lobo_teachers(
            world=l_world,
            world_prefix=f"lorenz_rho{l_tag}",
            horizon_steps=lorenz_horizon,
            n_train=n_teacher_train,
            teacher_epochs=teacher_epochs,
            seed_base=l_seed_base,
            k=k,
            metric=metric,
            n_layer_sel=n_layer_sel,
            n_perm_select=n_perm_select,
        )

        c_train_anchors = _sample_world_anchors(l_world, n=n_corpus_train, seed=l_seed_base + 700)
        c_train_views = l_world.render_views(c_train_anchors)
        c_train_targets = l_world.render_targets(c_train_anchors, horizon_steps=lorenz_horizon)[
            "next_state"
        ]
        c_eval_anchors = _sample_world_anchors(l_world, n=n_eval, seed=l_seed_base + 750)
        c_eval_views = l_world.render_views(c_eval_anchors)
        c_eval_targets = l_world.render_targets(c_eval_anchors, horizon_steps=lorenz_horizon)[
            "next_state"
        ]

        for s_idx in range(seeds_per_param):
            entry_id = f"m7c3_lorenz_rho{l_tag}_seed{s_idx:02d}"
            body = NumericMLPBody(
                body_id=entry_id,
                input_dim=3,
                hidden_dims=(64, 64),
                latent_dim=32,
                output_dim=3,
                init_seed=l_seed_base + 800 + s_idx,
            )
            body.fit(
                c_train_views["numeric"],
                c_train_targets,
                seed=l_seed_base + 850 + s_idx,
                epochs=corpus_epochs,
            )
            preds = body.predict(c_eval_views["numeric"])
            reg = compute_regression_metrics(c_eval_targets, preds)

            g_anchor_seed = l_seed_base + 900 + s_idx
            g_anchors = _sample_world_anchors(l_world, n=n_ghost_anchors, seed=g_anchor_seed)
            ghost_graph, _ = _extract_teacher_ghost_on_anchors(
                world=l_world,
                teachers=l_teachers,
                selected_layers=l_sel_layers,
                anchors=g_anchors,
                k=k,
                metric=metric,
                n_perm_consensus=n_perm_consensus,
                seed=l_seed_base + 950 + s_idx,
            )

            weights_path = reg_dir / f"{entry_id}.pt"
            json_path = reg_dir / f"{entry_id}.json"
            body.export_weights(weights_path)
            reg_entry = BodyRegistryEntry(
                entry_id=entry_id,
                body_spec=body.spec(),
                atlas_id=f"m7c3_ghost_lorenz_rho{l_tag}_seed{s_idx:02d}",
                world_id=l_world.world_id,
                weights_path=str(weights_path),
                metrics={
                    "holdout_r2": float(reg["r2"]),
                    "holdout_mse": float(reg["mse"]),
                    "ghost_calibrated_alignment": float(ghost_graph.calibrated_alignment_score),
                },
                created_at=created_at,
                metadata={
                    "world_key": "lorenz",
                    "param_name": "rho",
                    "param_value": float(rho_val),
                    "rho": float(rho_val),
                    "sigma": 10.0,
                    "beta": 8.0 / 3.0,
                    "seed_index": s_idx,
                    "ghost_anchor_seed": g_anchor_seed,
                    "parameter_count": int(body.parameter_count),
                },
            )
            save_body_registry_entry(reg_entry, json_path)

            corpus_bodies.append(body)
            corpus_ghosts.append(ghost_graph)
            corpus_world_tags.append("lorenz")
            corpus_param_values.append(float(rho_val))
            registry_entries_meta.append(
                {
                    "entry_id": entry_id,
                    "world_key": "lorenz",
                    "world_id": l_world.world_id,
                    "param_name": "rho",
                    "param_value": float(rho_val),
                    "json_path": str(json_path),
                    "weights_path": str(weights_path),
                    "parameter_count": int(body.parameter_count),
                    "ghost_anchor_seed": g_anchor_seed,
                    "holdout_r2": float(reg["r2"]),
                    "ghost_calibrated_alignment": float(ghost_graph.calibrated_alignment_score),
                }
            )

    # =========================================================================
    # 2. Two-Stage Canonical Neuron Alignment & SVD Diagnostics
    # =========================================================================
    ref_model = corpus_bodies[0].model
    lorenz_ref_model = corpus_bodies[n_p].model
    manifest = build_weight_manifest(ref_model)
    assert manifest.total_params == 6595, f"Expected 6595 params, got {manifest.total_params}"

    raw_weights = np.stack(
        [pack_model_weights(b.model, manifest) for b in corpus_bodies],
        axis=0,
    ).astype(np.float32)

    raw_p = raw_weights[:n_p]
    raw_l = raw_weights[n_p:]
    before_p_within = _pairwise_l2_stats(raw_p)
    before_l_within = _pairwise_l2_stats(raw_l)
    before_between = _cross_group_l2_stats(raw_p, raw_l)
    before_combined_within = {
        "mean": 0.5 * (before_p_within["mean"] + before_l_within["mean"]),
        "std": 0.5 * (before_p_within["std"] + before_l_within["std"]),
    }
    svd_cum_before, _, _, _ = _svd_cumulative_variance(raw_weights)

    # Stage 1: Align pendulum[1:] and lorenz[0] to pendulum[0].
    # Stage 2: Align lorenz[1:] to the already-aligned lorenz[0].
    fwd_probe_gen = torch.Generator(device="cpu").manual_seed(65555)
    fwd_probe_x = torch.randn((16, 3), dtype=torch.float32, generator=fwd_probe_gen)
    max_fwd_diff = 0.0
    for idx, body in enumerate(corpus_bodies[1:], start=1):
        body.model.eval()
        with torch.no_grad():
            out_before = body.model(fwd_probe_x).detach().clone()
        target_ref = ref_model if idx <= n_p else lorenz_ref_model
        align_mlp_to_reference(
            body.model,
            target_ref,
            _MLP_LINEAR_CHAIN,
            probe_inputs=None,
            max_iters=15,
        )
        with torch.no_grad():
            out_after = body.model(fwd_probe_x).detach().clone()
        diff = float(torch.max(torch.abs(out_before - out_after)).item())
        if diff > max_fwd_diff:
            max_fwd_diff = diff

    aligned_weights = np.stack(
        [pack_model_weights(b.model, manifest) for b in corpus_bodies],
        axis=0,
    ).astype(np.float32)

    aligned_p = aligned_weights[:n_p]
    aligned_l = aligned_weights[n_p:]
    after_p_within = _pairwise_l2_stats(aligned_p)
    after_l_within = _pairwise_l2_stats(aligned_l)
    after_between = _cross_group_l2_stats(aligned_p, aligned_l)
    after_combined_within = {
        "mean": 0.5 * (after_p_within["mean"] + after_l_within["mean"]),
        "std": 0.5 * (after_p_within["std"] + after_l_within["std"]),
    }
    svd_cum_after, w_mean_proj, w_std_proj, vt_proj = _svd_cumulative_variance(aligned_weights)

    def _project_weight_pc2(w_batch: np.ndarray) -> list[list[float]]:
        arr = np.asarray(w_batch, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        w_norm = (arr - w_mean_proj[None, :]) / w_std_proj[None, :]
        coords = w_norm @ vt_proj[:2, :].T
        return [[float(pt[0]), float(pt[1])] for pt in coords]

    # =========================================================================
    # 3. Train Unmodified ConditionalWeightDiffusion (Rectified Flow)
    # =========================================================================
    diffusion = ConditionalWeightDiffusion(config=diff_cfg)
    train_res = diffusion.fit(aligned_weights, corpus_ghosts)

    model_path = out_dir / "weight_diffusion_model.pt"
    diffusion.save(model_path)
    reloaded = ConditionalWeightDiffusion.load(model_path)

    # Fit an identical public GhostConditioner on the training corpus for condition-space diagnostics.
    cond_model = GhostConditioner(config=diff_cfg.condition_config)
    corpus_cond_mat = cond_model.fit_transform(corpus_ghosts).astype(np.float64)
    cond_cum, c_mean_proj, c_std_proj, c_vt_proj = _svd_cumulative_variance(corpus_cond_mat)

    def _project_cond_pc2(g: GhostGraph) -> list[float]:
        vec = cond_model.transform(g).astype(np.float64)[None, :]
        v_norm = (vec - c_mean_proj[None, :]) / c_std_proj[None, :]
        pt = (v_norm @ c_vt_proj[:2, :].T)[0]
        return [float(pt[0]), float(pt[1])]

    # =========================================================================
    # 4. Unseen Interior Interpolation Targets (L=1.5, rho=32.0) & Nulls
    # =========================================================================
    p_interp_world = PendulumWorld(
        params=PendulumParams(length=_PENDULUM_L_INTERP),
        world_id="pendulum_interp_L1p50",
    )
    l_interp_world = LorenzWorld(
        params=LorenzParams(rho=_LORENZ_RHO_INTERP),
        world_id="lorenz_interp_rho32p00",
    )

    p_interp_bundle = _prepare_target_world_bundle(
        world=p_interp_world,
        world_prefix="pendulum_interp_L1p5",
        horizon_steps=pendulum_horizon,
        n_teacher_train=n_teacher_train,
        teacher_epochs=teacher_epochs,
        n_layer_sel=n_layer_sel,
        n_ghost_anchors=n_ghost_anchors,
        n_probe_train=n_probe_train,
        n_eval=n_eval,
        k=k,
        metric=metric,
        n_perm_select=n_perm_select,
        n_perm_consensus=n_perm_consensus,
        seed_base=300000,
    )
    l_interp_bundle = _prepare_target_world_bundle(
        world=l_interp_world,
        world_prefix="lorenz_interp_rho32",
        horizon_steps=lorenz_horizon,
        n_teacher_train=n_teacher_train,
        teacher_epochs=teacher_epochs,
        n_layer_sel=n_layer_sel,
        n_ghost_anchors=n_ghost_anchors,
        n_probe_train=n_probe_train,
        n_eval=n_eval,
        k=k,
        metric=metric,
        n_perm_select=n_perm_select,
        n_perm_consensus=n_perm_consensus,
        seed_base=400000,
    )

    p_interp_ghost: GhostGraph = p_interp_bundle["ghost"]
    l_interp_ghost: GhostGraph = l_interp_bundle["ghost"]

    # Verify save/load determinism on unseen interpolation GhostGraph.
    w_check_orig = diffusion.sample_weights(p_interp_ghost, seed=88888)
    w_check_reload = reloaded.sample_weights(p_interp_ghost, seed=88888)
    reload_max_abs_diff = float(np.max(np.abs(w_check_orig - w_check_reload)))

    # Build shuffled (isomorphic) and rewired (topology-destroying) null GhostGraphs.
    p_interp_shuffled = make_shuffled_null_ghost(p_interp_ghost, seed=309001)
    l_interp_shuffled = make_shuffled_null_ghost(l_interp_ghost, seed=409001)
    p_interp_rewired_er = make_rewired_null_ghost(p_interp_ghost, seed=309101, mode="erdos_renyi")
    l_interp_rewired_er = make_rewired_null_ghost(l_interp_ghost, seed=409101, mode="erdos_renyi")
    p_interp_rewired_deg = make_rewired_null_ghost(
        p_interp_ghost, seed=309201, mode="degree_preserving"
    )
    l_interp_rewired_deg = make_rewired_null_ghost(
        l_interp_ghost, seed=409201, mode="degree_preserving"
    )

    p_null_sep = _compute_null_separation_metrics(
        conditioner=cond_model,
        orig_ghost=p_interp_ghost,
        shuffled_ghost=p_interp_shuffled,
        rewired_er_ghost=p_interp_rewired_er,
        rewired_deg_ghost=p_interp_rewired_deg,
    )
    l_null_sep = _compute_null_separation_metrics(
        conditioner=cond_model,
        orig_ghost=l_interp_ghost,
        shuffled_ghost=l_interp_shuffled,
        rewired_er_ghost=l_interp_rewired_er,
        rewired_deg_ghost=l_interp_rewired_deg,
    )

    # 4-condition 0-grad causal evaluation on Pendulum L=1.5 and Lorenz rho=32.0.
    p_sample_seeds = [61001 + i * 17 for i in range(n_sample_seeds)]
    l_sample_seeds = [62001 + i * 17 for i in range(n_sample_seeds)]

    p_interp_conds: dict[str, Any] = {}
    p_interp_matched_weights: list[np.ndarray] = []
    for c_idx, (c_name, (diff_obj, c_ghost)) in enumerate(
        (
            ("random_init", (None, None)),
            ("swapped_ghost_cond", (diffusion, l_interp_ghost)),
            ("rewired_null_ghost_cond", (diffusion, p_interp_rewired_er)),
            ("matched_interp_zero_grad", (diffusion, p_interp_ghost)),
        )
    ):
        c_agg, c_w = _evaluate_zero_grad_condition(
            diffusion=diff_obj,
            cond_ghost=c_ghost,
            manifest=manifest,
            sample_seeds=p_sample_seeds,
            unlabeled_input_mean=p_interp_bundle["unlabeled_mean"],
            unlabeled_input_std=p_interp_bundle["unlabeled_std"],
            probe_train_view=p_interp_bundle["probe_view"],
            probe_train_targets=p_interp_bundle["probe_targets"],
            eval_view=p_interp_bundle["eval_view"],
            eval_targets=p_interp_bundle["eval_targets"],
            eval_gt_chart=p_interp_bundle["eval_gt_chart"],
            ref_teacher_eval_charts=p_interp_bundle["ref_eval_charts"],
            corpus_weights=aligned_weights,
            k=k,
            metric=metric,
            n_perm_eval=n_perm_eval,
            eval_seed_base=710000 + c_idx * 500,
            label_prefix=f"p_interp_{c_name}",
        )
        p_interp_conds[c_name] = c_agg
        if c_name == "matched_interp_zero_grad":
            p_interp_matched_weights = c_w

    l_interp_conds: dict[str, Any] = {}
    l_interp_matched_weights: list[np.ndarray] = []
    for c_idx, (c_name, (diff_obj, c_ghost)) in enumerate(
        (
            ("random_init", (None, None)),
            ("swapped_ghost_cond", (diffusion, p_interp_ghost)),
            ("rewired_null_ghost_cond", (diffusion, l_interp_rewired_er)),
            ("matched_interp_zero_grad", (diffusion, l_interp_ghost)),
        )
    ):
        c_agg, c_w = _evaluate_zero_grad_condition(
            diffusion=diff_obj,
            cond_ghost=c_ghost,
            manifest=manifest,
            sample_seeds=l_sample_seeds,
            unlabeled_input_mean=l_interp_bundle["unlabeled_mean"],
            unlabeled_input_std=l_interp_bundle["unlabeled_std"],
            probe_train_view=l_interp_bundle["probe_view"],
            probe_train_targets=l_interp_bundle["probe_targets"],
            eval_view=l_interp_bundle["eval_view"],
            eval_targets=l_interp_bundle["eval_targets"],
            eval_gt_chart=l_interp_bundle["eval_gt_chart"],
            ref_teacher_eval_charts=l_interp_bundle["ref_eval_charts"],
            corpus_weights=aligned_weights,
            k=k,
            metric=metric,
            n_perm_eval=n_perm_eval,
            eval_seed_base=720000 + c_idx * 500,
            label_prefix=f"l_interp_{c_name}",
        )
        l_interp_conds[c_name] = c_agg
        if c_name == "matched_interp_zero_grad":
            l_interp_matched_weights = c_w

    # Post-hoc supervised oracles strictly AFTER diffusion training (never fed into diffusion).
    p_oracle_interp = _train_posthoc_oracle(
        world=p_interp_world,
        bundle=p_interp_bundle,
        horizon_steps=pendulum_horizon,
        n_corpus_train=n_corpus_train,
        corpus_epochs=corpus_epochs,
        n_oracle_seeds=n_oracle_seeds,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed_base=750000,
        label_prefix="p_interp",
    )
    l_oracle_interp = _train_posthoc_oracle(
        world=l_interp_world,
        bundle=l_interp_bundle,
        horizon_steps=lorenz_horizon,
        n_corpus_train=n_corpus_train,
        corpus_epochs=corpus_epochs,
        n_oracle_seeds=n_oracle_seeds,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed_base=760000,
        label_prefix="l_interp",
    )

    p_interp_matched_ref = float(
        p_interp_conds["matched_interp_zero_grad"]["layers"]["latent"][
            "ref_ghost_calibrated_alignment"
        ]["mean"]
    )
    p_oracle_ref = float(
        p_oracle_interp["layers"]["latent"]["ref_ghost_calibrated_alignment"]["mean"]
    )
    p_recovery = p_interp_matched_ref / max(p_oracle_ref, 1e-6)

    l_interp_matched_ref = float(
        l_interp_conds["matched_interp_zero_grad"]["layers"]["latent"][
            "ref_ghost_calibrated_alignment"
        ]["mean"]
    )
    l_oracle_ref = float(
        l_oracle_interp["layers"]["latent"]["ref_ghost_calibrated_alignment"]["mean"]
    )
    l_recovery = l_interp_matched_ref / max(l_oracle_ref, 1e-6)

    # =========================================================================
    # 5. Reference Unseen Extrapolation Boundary Check (L=2.4, rho=41.0)
    # =========================================================================
    p_extrap_world = PendulumWorld(
        params=PendulumParams(length=_PENDULUM_L_EXTRAP),
        world_id="pendulum_extrap_L2p40",
    )
    l_extrap_world = LorenzWorld(
        params=LorenzParams(rho=_LORENZ_RHO_EXTRAP),
        world_id="lorenz_extrap_rho41p00",
    )

    p_extrap_bundle = _prepare_target_world_bundle(
        world=p_extrap_world,
        world_prefix="pendulum_extrap_L2p4",
        horizon_steps=pendulum_horizon,
        n_teacher_train=n_extrap_teacher_train,
        teacher_epochs=extrap_teacher_epochs,
        n_layer_sel=n_layer_sel,
        n_ghost_anchors=n_ghost_anchors,
        n_probe_train=n_probe_train,
        n_eval=n_eval,
        k=k,
        metric=metric,
        n_perm_select=n_perm_select,
        n_perm_consensus=n_perm_consensus,
        seed_base=500000,
    )
    l_extrap_bundle = _prepare_target_world_bundle(
        world=l_extrap_world,
        world_prefix="lorenz_extrap_rho41",
        horizon_steps=lorenz_horizon,
        n_teacher_train=n_extrap_teacher_train,
        teacher_epochs=extrap_teacher_epochs,
        n_layer_sel=n_layer_sel,
        n_ghost_anchors=n_ghost_anchors,
        n_probe_train=n_probe_train,
        n_eval=n_eval,
        k=k,
        metric=metric,
        n_perm_select=n_perm_select,
        n_perm_consensus=n_perm_consensus,
        seed_base=600000,
    )

    p_extrap_ghost: GhostGraph = p_extrap_bundle["ghost"]
    l_extrap_ghost: GhostGraph = l_extrap_bundle["ghost"]
    p_extrap_rewired = make_rewired_null_ghost(p_extrap_ghost, seed=509101, mode="erdos_renyi")
    l_extrap_rewired = make_rewired_null_ghost(l_extrap_ghost, seed=609101, mode="erdos_renyi")

    p_extrap_seeds = [63001 + i * 17 for i in range(n_sample_seeds)]
    l_extrap_seeds = [64001 + i * 17 for i in range(n_sample_seeds)]

    p_extrap_conds: dict[str, Any] = {}
    p_extrap_matched_weights: list[np.ndarray] = []
    for c_idx, (c_name, (diff_obj, c_ghost)) in enumerate(
        (
            ("random_init", (None, None)),
            ("swapped_ghost_cond", (diffusion, l_extrap_ghost)),
            ("rewired_null_ghost_cond", (diffusion, p_extrap_rewired)),
            ("matched_extrap_zero_grad", (diffusion, p_extrap_ghost)),
        )
    ):
        c_agg, c_w = _evaluate_zero_grad_condition(
            diffusion=diff_obj,
            cond_ghost=c_ghost,
            manifest=manifest,
            sample_seeds=p_extrap_seeds,
            unlabeled_input_mean=p_extrap_bundle["unlabeled_mean"],
            unlabeled_input_std=p_extrap_bundle["unlabeled_std"],
            probe_train_view=p_extrap_bundle["probe_view"],
            probe_train_targets=p_extrap_bundle["probe_targets"],
            eval_view=p_extrap_bundle["eval_view"],
            eval_targets=p_extrap_bundle["eval_targets"],
            eval_gt_chart=p_extrap_bundle["eval_gt_chart"],
            ref_teacher_eval_charts=p_extrap_bundle["ref_eval_charts"],
            corpus_weights=aligned_weights,
            k=k,
            metric=metric,
            n_perm_eval=n_perm_eval,
            eval_seed_base=730000 + c_idx * 500,
            label_prefix=f"p_extrap_{c_name}",
        )
        p_extrap_conds[c_name] = c_agg
        if c_name == "matched_extrap_zero_grad":
            p_extrap_matched_weights = c_w

    l_extrap_conds: dict[str, Any] = {}
    l_extrap_matched_weights: list[np.ndarray] = []
    for c_idx, (c_name, (diff_obj, c_ghost)) in enumerate(
        (
            ("random_init", (None, None)),
            ("swapped_ghost_cond", (diffusion, p_extrap_ghost)),
            ("rewired_null_ghost_cond", (diffusion, l_extrap_rewired)),
            ("matched_extrap_zero_grad", (diffusion, l_extrap_ghost)),
        )
    ):
        c_agg, c_w = _evaluate_zero_grad_condition(
            diffusion=diff_obj,
            cond_ghost=c_ghost,
            manifest=manifest,
            sample_seeds=l_extrap_seeds,
            unlabeled_input_mean=l_extrap_bundle["unlabeled_mean"],
            unlabeled_input_std=l_extrap_bundle["unlabeled_std"],
            probe_train_view=l_extrap_bundle["probe_view"],
            probe_train_targets=l_extrap_bundle["probe_targets"],
            eval_view=l_extrap_bundle["eval_view"],
            eval_targets=l_extrap_bundle["eval_targets"],
            eval_gt_chart=l_extrap_bundle["eval_gt_chart"],
            ref_teacher_eval_charts=l_extrap_bundle["ref_eval_charts"],
            corpus_weights=aligned_weights,
            k=k,
            metric=metric,
            n_perm_eval=n_perm_eval,
            eval_seed_base=740000 + c_idx * 500,
            label_prefix=f"l_extrap_{c_name}",
        )
        l_extrap_conds[c_name] = c_agg
        if c_name == "matched_extrap_zero_grad":
            l_extrap_matched_weights = c_w

    p_oracle_extrap = _train_posthoc_oracle(
        world=p_extrap_world,
        bundle=p_extrap_bundle,
        horizon_steps=pendulum_horizon,
        n_corpus_train=n_corpus_train,
        corpus_epochs=corpus_epochs,
        n_oracle_seeds=n_oracle_seeds,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed_base=770000,
        label_prefix="p_extrap",
    )
    l_oracle_extrap = _train_posthoc_oracle(
        world=l_extrap_world,
        bundle=l_extrap_bundle,
        horizon_steps=lorenz_horizon,
        n_corpus_train=n_corpus_train,
        corpus_epochs=corpus_epochs,
        n_oracle_seeds=n_oracle_seeds,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed_base=780000,
        label_prefix="l_extrap",
    )

    p_extrap_matched_ref = float(
        p_extrap_conds["matched_extrap_zero_grad"]["layers"]["latent"][
            "ref_ghost_calibrated_alignment"
        ]["mean"]
    )
    p_extrap_oracle_ref = float(
        p_oracle_extrap["layers"]["latent"]["ref_ghost_calibrated_alignment"]["mean"]
    )
    l_extrap_matched_ref = float(
        l_extrap_conds["matched_extrap_zero_grad"]["layers"]["latent"][
            "ref_ghost_calibrated_alignment"
        ]["mean"]
    )
    l_extrap_oracle_ref = float(
        l_oracle_extrap["layers"]["latent"]["ref_ghost_calibrated_alignment"]["mean"]
    )

    # =========================================================================
    # 6. Assemble Summary, Render 3 PNGs + Standalone HTML Report
    # =========================================================================
    exp05_json = _load_optional_json(exp05_path)
    prior_m7c2 = _build_prior_m7c2_ood_comparison(
        exp05_summary=exp05_json,
        exp05_path=exp05_path,
        p_interp_conds=p_interp_conds,
        l_interp_conds=l_interp_conds,
    )

    pc1_var = float(svd_cum_after[0]) if len(svd_cum_after) >= 1 else 0.0
    pc2_var = float(svd_cum_after[1] - svd_cum_after[0]) if len(svd_cum_after) >= 2 else 0.0
    c_pc1_var = float(cond_cum[0]) if len(cond_cum) >= 1 else 0.0
    c_pc2_var = float(cond_cum[1] - cond_cum[0]) if len(cond_cum) >= 2 else 0.0

    p_corpus_pc2 = _project_weight_pc2(aligned_p)
    l_corpus_pc2 = _project_weight_pc2(aligned_l)
    p_corpus_w_pts = [
        {"param": float(corpus_param_values[i]), "pc1": pt[0], "pc2": pt[1]}
        for i, pt in enumerate(p_corpus_pc2)
    ]
    l_corpus_w_pts = [
        {"param": float(corpus_param_values[n_p + i]), "pc1": pt[0], "pc2": pt[1]}
        for i, pt in enumerate(l_corpus_pc2)
    ]

    p_cond_pts = []
    l_cond_pts = []
    for i, g in enumerate(corpus_ghosts):
        pt = _project_cond_pc2(g)
        rec = {"param": float(corpus_param_values[i]), "pc1": pt[0], "pc2": pt[1]}
        if corpus_world_tags[i] == "pendulum":
            p_cond_pts.append(rec)
        else:
            l_cond_pts.append(rec)

    summary: dict[str, Any] = {
        "experiment": "exp06_continuous_weight_diffusion",
        "created_at": created_at,
        "quick": bool(quick),
        "config": {
            "pendulum_L_train": [float(v) for v in L_train],
            "lorenz_rho_train": [float(v) for v in rho_train],
            "seeds_per_param": seeds_per_param,
            "pendulum_L_interp": _PENDULUM_L_INTERP,
            "lorenz_rho_interp": _LORENZ_RHO_INTERP,
            "pendulum_L_extrap": _PENDULUM_L_EXTRAP,
            "lorenz_rho_extrap": _LORENZ_RHO_EXTRAP,
            "total_corpus_bodies": len(corpus_bodies),
            "parameter_count": manifest.total_params,
            "n_sample_seeds": n_sample_seeds,
            "n_oracle_seeds": n_oracle_seeds,
            "k": k,
            "metric": metric,
            "diffusion_config": diff_cfg.to_dict(),
        },
        "corpus_registry": {
            "registry_dir": str(reg_dir),
            "entries": registry_entries_meta,
        },
        "alignment_diagnostics": {
            "reference_entry_id": corpus_bodies[0].body_id,
            "lorenz_reference_entry_id": corpus_bodies[n_p].body_id,
            "linear_chain": list(_MLP_LINEAR_CHAIN),
            "max_forward_discrepancy": max_fwd_diff,
            "before": {
                "pendulum_within_l2": before_p_within,
                "lorenz_within_l2": before_l_within,
                "combined_within_l2": before_combined_within,
                "between_world_l2": before_between,
            },
            "after": {
                "pendulum_within_l2": after_p_within,
                "lorenz_within_l2": after_l_within,
                "combined_within_l2": after_combined_within,
                "between_world_l2": after_between,
            },
            "svd_cumulative_variance_before": svd_cum_before,
            "svd_cumulative_variance_after": svd_cum_after,
        },
        "diffusion_training": {
            **train_res.to_dict(),
            "model_path": str(model_path),
            "model_reload_max_abs_diff": reload_max_abs_diff,
        },
        "interpolation_evaluation": {
            "pendulum_L1p5": {
                "world_id": p_interp_world.world_id,
                "param_name": "length",
                "param_value": _PENDULUM_L_INTERP,
                "test_ghost_calibrated_alignment": float(
                    p_interp_ghost.calibrated_alignment_score
                ),
                "corpus_oracle_interp": p_oracle_interp,
                "oracle_recovery_ratio_latent": float(p_recovery),
                "conditions": p_interp_conds,
            },
            "lorenz_rho32": {
                "world_id": l_interp_world.world_id,
                "param_name": "rho",
                "param_value": _LORENZ_RHO_INTERP,
                "test_ghost_calibrated_alignment": float(
                    l_interp_ghost.calibrated_alignment_score
                ),
                "corpus_oracle_interp": l_oracle_interp,
                "oracle_recovery_ratio_latent": float(l_recovery),
                "conditions": l_interp_conds,
            },
        },
        "extrapolation_check": {
            "pendulum_L2p4": {
                "world_id": p_extrap_world.world_id,
                "param_name": "length",
                "param_value": _PENDULUM_L_EXTRAP,
                "test_ghost_calibrated_alignment": float(
                    p_extrap_ghost.calibrated_alignment_score
                ),
                "corpus_oracle_extrap": p_oracle_extrap,
                "oracle_recovery_ratio_latent": float(
                    p_extrap_matched_ref / max(p_extrap_oracle_ref, 1e-6)
                ),
                "conditions": p_extrap_conds,
            },
            "lorenz_rho41": {
                "world_id": l_extrap_world.world_id,
                "param_name": "rho",
                "param_value": _LORENZ_RHO_EXTRAP,
                "test_ghost_calibrated_alignment": float(
                    l_extrap_ghost.calibrated_alignment_score
                ),
                "corpus_oracle_extrap": l_oracle_extrap,
                "oracle_recovery_ratio_latent": float(
                    l_extrap_matched_ref / max(l_extrap_oracle_ref, 1e-6)
                ),
                "conditions": l_extrap_conds,
            },
        },
        "condition_space_diagnostics": {
            "pc1_variance_ratio": c_pc1_var,
            "pc2_variance_ratio": c_pc2_var,
            "pendulum_corpus_points": p_cond_pts,
            "lorenz_corpus_points": l_cond_pts,
            "special_points": {
                "pendulum_interp_orig": _project_cond_pc2(p_interp_ghost),
                "pendulum_interp_shuffled": _project_cond_pc2(p_interp_shuffled),
                "pendulum_interp_rewired_er": _project_cond_pc2(p_interp_rewired_er),
                "pendulum_interp_rewired_deg": _project_cond_pc2(p_interp_rewired_deg),
                "pendulum_extrap_orig": _project_cond_pc2(p_extrap_ghost),
                "lorenz_interp_orig": _project_cond_pc2(l_interp_ghost),
                "lorenz_interp_shuffled": _project_cond_pc2(l_interp_shuffled),
                "lorenz_interp_rewired_er": _project_cond_pc2(l_interp_rewired_er),
                "lorenz_interp_rewired_deg": _project_cond_pc2(l_interp_rewired_deg),
                "lorenz_extrap_orig": _project_cond_pc2(l_extrap_ghost),
            },
            "null_separation": {
                "pendulum_L1p5": p_null_sep,
                "lorenz_rho32": l_null_sep,
            },
        },
        "svd_pc2_projection": {
            "pc1_variance_ratio": pc1_var,
            "pc2_variance_ratio": pc2_var,
            "corpus_pendulum": p_corpus_w_pts,
            "corpus_lorenz": l_corpus_w_pts,
            "gen_pendulum_interp": _project_weight_pc2(np.stack(p_interp_matched_weights, axis=0)),
            "gen_lorenz_interp": _project_weight_pc2(np.stack(l_interp_matched_weights, axis=0)),
            "gen_pendulum_extrap": _project_weight_pc2(np.stack(p_extrap_matched_weights, axis=0)),
            "gen_lorenz_extrap": _project_weight_pc2(np.stack(l_extrap_matched_weights, axis=0)),
        },
        "prior_m7c2_ood_comparison": prior_m7c2,
    }

    fig1 = plot_continuous_manifold_pc12(
        summary, out_dir / "01_continuous_manifold_pc12.png"
    )
    fig2 = plot_interp_four_condition_and_rewired_null(
        summary, out_dir / "02_interp_four_condition_and_rewired_null.png"
    )
    fig3 = plot_condition_space_and_rewired_separation(
        summary, out_dir / "03_condition_space_and_rewired_separation.png"
    )

    image_paths = {
        "01_continuous_manifold_pc12": fig1,
        "02_interp_four_condition_and_rewired_null": fig2,
        "03_condition_space_and_rewired_separation": fig3,
    }
    report_path = render_continuous_diffusion_html_report(
        summary,
        image_paths,
        out_dir / "report.html",
    )

    summary_path = out_dir / "summary.json"
    summary["artifacts"] = {
        "output_dir": str(out_dir),
        "registry_dir": str(reg_dir),
        "model_path": str(model_path),
        "report_path": str(report_path),
        "summary_path": str(summary_path),
        "figures": {k_name: str(p_val) for k_name, p_val in image_paths.items()},
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Project Ghost M7C-3 Continuous Parameter 0-Grad Weight Diffusion & Rewired Null experiment."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run lightweight fast configuration suitable for CI/smoke verification.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/exp06_continuous_weight_diffusion"),
        help="Directory for generated plots, report.html, summary.json, and model checkpoint.",
    )
    parser.add_argument(
        "--registry-dir",
        type=Path,
        default=Path("artifacts/body_registry/m7c3_continuous_corpus"),
        help="Directory for continuous-parameter BodyRegistryEntry (.json + .pt) corpus storage.",
    )
    args = parser.parse_args(argv)

    summary = run_experiment(
        output_dir=args.output_dir,
        registry_dir=args.registry_dir,
        quick=bool(args.quick),
    )

    align = summary["alignment_diagnostics"]
    p_ic = summary["interpolation_evaluation"]["pendulum_L1p5"]["conditions"]
    l_ic = summary["interpolation_evaluation"]["lorenz_rho32"]["conditions"]
    sep = summary["condition_space_diagnostics"]["null_separation"]
    print("=== Project Ghost M7C-3 Continuous Weight Diffusion Complete ===")
    print(
        f"Alignment within-world L2: {align['before']['combined_within_l2']['mean']:.3f} -> "
        f"{align['after']['combined_within_l2']['mean']:.3f} "
        f"(max fwd diff = {align['max_forward_discrepancy']:.2e})"
    )
    print(
        f"Pendulum L=1.5 (unseen interp) latent ref_cal: "
        f"matched={p_ic['matched_interp_zero_grad']['layers']['latent']['ref_ghost_calibrated_alignment']['mean']:.3f}, "
        f"rewired={p_ic['rewired_null_ghost_cond']['layers']['latent']['ref_ghost_calibrated_alignment']['mean']:.3f}, "
        f"swapped={p_ic['swapped_ghost_cond']['layers']['latent']['ref_ghost_calibrated_alignment']['mean']:.3f}, "
        f"random={p_ic['random_init']['layers']['latent']['ref_ghost_calibrated_alignment']['mean']:.3f}"
    )
    print(
        f"Lorenz rho=32.0 (unseen interp) latent ref_cal: "
        f"matched={l_ic['matched_interp_zero_grad']['layers']['latent']['ref_ghost_calibrated_alignment']['mean']:.3f}, "
        f"rewired={l_ic['rewired_null_ghost_cond']['layers']['latent']['ref_ghost_calibrated_alignment']['mean']:.3f}, "
        f"swapped={l_ic['swapped_ghost_cond']['layers']['latent']['ref_ghost_calibrated_alignment']['mean']:.3f}, "
        f"random={l_ic['random_init']['layers']['latent']['ref_ghost_calibrated_alignment']['mean']:.3f}"
    )
    print(
        f"Condition L2 separation (orig vs shuffled -> rewired ER): "
        f"Pendulum {sep['pendulum_L1p5']['orig_vs_shuffled_cond_l2']:.2f} -> {sep['pendulum_L1p5']['orig_vs_rewired_er_cond_l2']:.2f} | "
        f"Lorenz {sep['lorenz_rho32']['orig_vs_shuffled_cond_l2']:.2f} -> {sep['lorenz_rho32']['orig_vs_rewired_er_cond_l2']:.2f}"
    )
    print(f"Summary saved to: {summary['artifacts']['summary_path']}")
    print(f"Report  saved to: {summary['artifacts']['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
