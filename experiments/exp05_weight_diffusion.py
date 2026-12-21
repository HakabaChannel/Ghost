"""M7C-2 Two-World Multi-Seed Registry Corpus & Zero-Grad Weight Diffusion Experiment (R7C2-2).

Builds a multi-seed ``NumericMLPBody`` (6,595 params) corpus across ``PendulumWorld`` and
``LorenzWorld`` with strictly independent per-body ``GhostGraph`` anchor seeds, aligns all
weights to a single canonical neuron coordinate frame via exact Hungarian Weight Matching
(``align_mlp_to_reference(..., probe_inputs=None)``), trains ``ConditionalWeightDiffusion``
(Rectified Flow with ``guidance_scale=1.2``), and evaluates **0-gradient-step** weight
synthesis on unseen GhostGraphs and unseen holdout anchors:

  - 4-condition causal control on both worlds:
      1. ``random_init`` (untrained random initialization)
      2. ``swapped_ghost_cond`` (wrong-world GhostGraph -> causal conditioning smoking gun)
      3. ``shuffled_null_ghost_cond`` (node-permuted null GhostGraph via ``make_shuffled_null_ghost``)
      4. ``matched_ghost_zero_grad`` (unseen matched-world GhostGraph, 0 gradient steps)
  - Out-of-Distribution physical parameter variants (Pendulum ``L=1.5``, Lorenz ``rho=32.0``)
  - Novelty (min L2 to training corpus > 0), diversity (pairwise seed L2 > 0), latency (ms)
  - Optional comparison against prior M7A/M7B gradient sculpting summaries (safe fallback)

Usage:
    python experiments/exp05_weight_diffusion.py
    python experiments/exp05_weight_diffusion.py --quick
    python experiments/exp05_weight_diffusion.py --output-dir artifacts/exp05_weight_diffusion --registry-dir artifacts/body_registry/m7c_corpus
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
from ghost.eval.metrics import evaluate_chart_against_ground_truth
from ghost.genesis import (
    ConditionalWeightDiffusion,
    WeightDiffusionConfig,
    WeightManifest,
    align_mlp_to_reference,
    build_weight_manifest,
    check_representation_health,
    evaluate_frozen_linear_probe,
    make_shuffled_null_ghost,
    pack_model_weights,
    unpack_model_weights,
)
from ghost.viz import (
    plot_alignment_and_subspace_diagnostics,
    plot_novelty_and_diversity_analysis,
    plot_sculpting_vs_diffusion_and_ood,
    plot_zero_grad_four_condition_control,
    render_weight_diffusion_html_report,
)
from ghost.worlds.lorenz import LorenzWorld
from ghost.worlds.lorenz.physics import LorenzParams
from ghost.worlds.pendulum import PendulumWorld
from ghost.worlds.pendulum.physics import PendulumParams

_MLP_LINEAR_CHAIN: tuple[str, ...] = ("layer_1", "layer_2", "latent", "head")
_EVAL_LAYERS: tuple[str, ...] = ("layer_2", "latent")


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
    """Compute mean, std, min, max of pairwise Euclidean distances for ``(N, D)``."""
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
    """Compute cross-group pairwise Euclidean distance statistics."""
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


def _svd_cumulative_variance(weight_matrix: np.ndarray) -> tuple[list[float], np.ndarray, np.ndarray, np.ndarray]:
    """Standardize weight matrix and return cumulative SVD explained variance + basis."""
    w = np.asarray(weight_matrix, dtype=np.float64)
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


def _train_three_teachers(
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
    """Train Leave-One-Body-Out cross-modal teachers (VisionCNN + HistorySeq) and select optimal Ghost layers."""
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

    # Strict LOBO cross-modal teachers (VisionCNN + HistorySeq; NumericMLP strictly excluded).
    teachers: list[tuple[str, BaseBody, int]] = [
        ("image", t_vis, seed_base + 222),
        ("sequence", t_seq, seed_base + 333),
    ]

    # Select layers on an independent layer-selection anchor set.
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
    """Extract a 3-teacher consensus GhostGraph on ``anchors`` using ``selected_layers``."""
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
    """Evaluate ``layer_2`` and ``latent`` of a frozen ``NumericMLPBody`` on unseen eval_anchors."""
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
    """Aggregate per-seed layer metrics into mean +/- std plus novelty/diversity stats."""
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


def _build_prior_sculpting_comparison(
    *,
    exp03_summary: Mapping[str, Any] | None,
    exp04_summary: Mapping[str, Any] | None,
    pendulum_matched: Mapping[str, Any],
    lorenz_matched: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare M7A/M7B gradient sculpting (200+ steps) vs M7C-2 0-grad diffusion when available."""
    entries: list[dict[str, Any]] = []
    loaded_sources: list[str] = []

    if isinstance(exp03_summary, Mapping):
        exp_a = exp03_summary.get("experiment_a_vision_seq_to_numeric_mlp")
        if isinstance(exp_a, Mapping) and "conditions" in exp_a:
            real_lat = exp_a["conditions"].get("real_ghost_latent", {})
            pm = real_lat.get("primary_metrics", real_lat.get("all_layers", {}).get("latent", {}))
            gr = real_lat.get("genesis_result", {})
            if pm:
                entries.append(
                    {
                        "label": "M7A Pendulum\nMLP (Sculpt)",
                        "ref_cal": float(pm.get("ref_ghost_calibrated_alignment", 0.0)),
                        "probe_r2": float(pm.get("linear_probe_r2", 0.0)),
                        "grad_steps": int(gr.get("epochs", 260)),
                    }
                )
                loaded_sources.append("exp03_mini_genesis")

    if isinstance(exp04_summary, Mapping):
        exp_a4 = exp04_summary.get("experiment_a_numeric_seq_to_vision_cnn")
        if isinstance(exp_a4, Mapping) and "conditions" in exp_a4:
            real_conv = exp_a4["conditions"].get("real_ghost_conv_3", {})
            pm4 = real_conv.get("primary_metrics", real_conv.get("all_layers", {}).get("conv_3", {}))
            gr4 = real_conv.get("genesis_result", {})
            if pm4:
                entries.append(
                    {
                        "label": "M7B Lorenz\nCNN (Sculpt)",
                        "ref_cal": float(pm4.get("ref_ghost_calibrated_alignment", 0.0)),
                        "probe_r2": float(pm4.get("linear_probe_r2", 0.0)),
                        "grad_steps": int(gr4.get("epochs", 220)),
                    }
                )
                loaded_sources.append("exp04_lorenz_genesis")

    if not loaded_sources:
        return {"available": False, "sources": [], "entries": []}

    p_lat = pendulum_matched["layers"]["latent"]
    l_lat = lorenz_matched["layers"]["latent"]
    entries.append(
        {
            "label": "M7C-2 Pendulum\nMLP (0-Grad)",
            "ref_cal": float(p_lat["ref_ghost_calibrated_alignment"]["mean"]),
            "probe_r2": float(p_lat["linear_probe_r2"]["mean"]),
            "grad_steps": 0,
        }
    )
    entries.append(
        {
            "label": "M7C-2 Lorenz\nMLP (0-Grad)",
            "ref_cal": float(l_lat["ref_ghost_calibrated_alignment"]["mean"]),
            "probe_r2": float(l_lat["linear_probe_r2"]["mean"]),
            "grad_steps": 0,
        }
    )
    return {"available": True, "sources": loaded_sources, "entries": entries}


def run_experiment(
    *,
    output_dir: Path | str | None = None,
    registry_dir: Path | str | None = None,
    quick: bool = False,
    exp03_summary_path: Path | str | None = None,
    exp04_summary_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run the full M7C-2 two-world corpus, canonical alignment, and 0-grad Weight Diffusion experiment."""
    out_dir = Path(output_dir) if output_dir is not None else Path("artifacts/exp05_weight_diffusion")
    reg_dir = Path(registry_dir) if registry_dir is not None else Path("artifacts/body_registry/m7c_corpus")
    out_dir.mkdir(parents=True, exist_ok=True)
    reg_dir.mkdir(parents=True, exist_ok=True)

    exp03_path = (
        Path(exp03_summary_path)
        if exp03_summary_path is not None
        else Path("artifacts/exp03_mini_genesis/summary.json")
    )
    exp04_path = (
        Path(exp04_summary_path)
        if exp04_summary_path is not None
        else Path("artifacts/exp04_lorenz_genesis/summary.json")
    )

    k = 10
    metric = "cosine"
    pendulum_horizon = 1
    lorenz_horizon = 5

    if quick:
        n_corpus_per_world = 5
        n_teacher_train = 450
        n_layer_sel = 100
        n_corpus_train = 450
        n_ghost_anchors = 100
        n_probe_train = 100
        n_eval = 90
        teacher_epochs = {"image": 30, "sequence": 35}
        corpus_epochs = 70
        n_perm_select = 20
        n_perm_consensus = 25
        n_perm_eval = 25
        n_sample_seeds = 3
        diff_cfg = WeightDiffusionConfig(
            latent_dim=9,
            hidden_dim=128,
            n_blocks=3,
            diffusion_steps=35,
            epochs=600,
            batch_size=10,
            lr=2.5e-3,
            weight_decay=1e-4,
            cfg_dropout=0.15,
            guidance_scale=1.2,
            seed=50001,
        )
        n_ood_teacher_train = 280
        ood_teacher_epochs = {"image": 20, "sequence": 30}
    else:
        n_corpus_per_world = 12
        n_teacher_train = 1000
        n_layer_sel = 180
        n_corpus_train = 1000
        n_ghost_anchors = 180
        n_probe_train = 200
        n_eval = 200
        teacher_epochs = {"image": 50, "sequence": 70}
        corpus_epochs = 85
        n_perm_select = 60
        n_perm_consensus = 80
        n_perm_eval = 100
        n_sample_seeds = 4
        diff_cfg = WeightDiffusionConfig(
            latent_dim=20,
            hidden_dim=128,
            n_blocks=3,
            diffusion_steps=40,
            epochs=700,
            batch_size=16,
            lr=2.5e-3,
            weight_decay=1e-4,
            cfg_dropout=0.15,
            guidance_scale=1.2,
            seed=50001,
        )
        n_ood_teacher_train = 800
        ood_teacher_epochs = {"image": 45, "sequence": 60}

    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # =========================================================================
    # 1. Worlds & Independent 3-Teacher Ensembles (Pendulum & Lorenz)
    # =========================================================================
    pendulum_world = PendulumWorld()
    lorenz_world = LorenzWorld()

    p_teachers, p_sel_layers, p_teacher_metrics = _train_three_teachers(
        world=pendulum_world,
        world_prefix="pendulum",
        horizon_steps=pendulum_horizon,
        n_train=n_teacher_train,
        teacher_epochs=teacher_epochs,
        seed_base=10000,
        k=k,
        metric=metric,
        n_layer_sel=n_layer_sel,
        n_perm_select=n_perm_select,
    )
    l_teachers, l_sel_layers, l_teacher_metrics = _train_three_teachers(
        world=lorenz_world,
        world_prefix="lorenz",
        horizon_steps=lorenz_horizon,
        n_train=n_teacher_train,
        teacher_epochs=teacher_epochs,
        seed_base=20000,
        k=k,
        metric=metric,
        n_layer_sel=n_layer_sel,
        n_perm_select=n_perm_select,
    )

    # =========================================================================
    # 2. Multi-Seed Corpus Training + Per-Body Independent GhostGraph Extraction
    # =========================================================================
    p_corpus_train_anchors = _sample_world_anchors(pendulum_world, n=n_corpus_train, seed=11001)
    p_corpus_train_views = pendulum_world.render_views(p_corpus_train_anchors)
    p_corpus_train_targets = pendulum_world.render_targets(
        p_corpus_train_anchors, horizon_steps=pendulum_horizon
    )["next_state"]

    l_corpus_train_anchors = _sample_world_anchors(lorenz_world, n=n_corpus_train, seed=21001)
    l_corpus_train_views = lorenz_world.render_views(l_corpus_train_anchors)
    l_corpus_train_targets = lorenz_world.render_targets(
        l_corpus_train_anchors, horizon_steps=lorenz_horizon
    )["next_state"]

    # Independent unseen evaluation splits (never touched during corpus or diffusion training).
    p_probe_anchors = _sample_world_anchors(pendulum_world, n=n_probe_train, seed=12101)
    p_probe_views = pendulum_world.render_views(p_probe_anchors)
    p_probe_targets = pendulum_world.render_targets(p_probe_anchors, horizon_steps=pendulum_horizon)["next_state"]
    p_unlabeled_mean, p_unlabeled_std = compute_standardization_stats(p_probe_views["numeric"].data)

    p_eval_anchors = _sample_world_anchors(pendulum_world, n=n_eval, seed=12201)
    p_eval_views = pendulum_world.render_views(p_eval_anchors)
    p_eval_targets = pendulum_world.render_targets(p_eval_anchors, horizon_steps=pendulum_horizon)["next_state"]
    p_eval_gt_chart = pendulum_world.ground_truth_chart(p_eval_anchors, k=k)
    _, p_ref_eval_charts = _extract_teacher_ghost_on_anchors(
        world=pendulum_world,
        teachers=p_teachers,
        selected_layers=p_sel_layers,
        anchors=p_eval_anchors,
        k=k,
        metric=metric,
        n_perm_consensus=n_perm_consensus,
        seed=12211,
    )

    l_probe_anchors = _sample_world_anchors(lorenz_world, n=n_probe_train, seed=22101)
    l_probe_views = lorenz_world.render_views(l_probe_anchors)
    l_probe_targets = lorenz_world.render_targets(l_probe_anchors, horizon_steps=lorenz_horizon)["next_state"]
    l_unlabeled_mean, l_unlabeled_std = compute_standardization_stats(l_probe_views["numeric"].data)

    l_eval_anchors = _sample_world_anchors(lorenz_world, n=n_eval, seed=22201)
    l_eval_views = lorenz_world.render_views(l_eval_anchors)
    l_eval_targets = lorenz_world.render_targets(l_eval_anchors, horizon_steps=lorenz_horizon)["next_state"]
    l_eval_gt_chart = lorenz_world.ground_truth_chart(l_eval_anchors, k=k)
    _, l_ref_eval_charts = _extract_teacher_ghost_on_anchors(
        world=lorenz_world,
        teachers=l_teachers,
        selected_layers=l_sel_layers,
        anchors=l_eval_anchors,
        k=k,
        metric=metric,
        n_perm_consensus=n_perm_consensus,
        seed=22211,
    )

    corpus_bodies: list[NumericMLPBody] = []
    corpus_ghosts: list[GhostGraph] = []
    corpus_world_tags: list[str] = []
    registry_entries_meta: list[dict[str, Any]] = []

    world_corpus_specs = [
        (
            "pendulum",
            pendulum_world,
            p_teachers,
            p_sel_layers,
            p_corpus_train_views["numeric"],
            p_corpus_train_targets,
            p_eval_views["numeric"],
            p_eval_targets,
            11100,
            11200,
            11500,
            11600,
        ),
        (
            "lorenz",
            lorenz_world,
            l_teachers,
            l_sel_layers,
            l_corpus_train_views["numeric"],
            l_corpus_train_targets,
            l_eval_views["numeric"],
            l_eval_targets,
            21100,
            21200,
            21500,
            21600,
        ),
    ]

    for (
        w_key,
        world_obj,
        teachers_list,
        sel_layers_map,
        c_train_view,
        c_train_targets,
        c_eval_view,
        c_eval_targets,
        init_base,
        fit_base,
        ghost_anchor_base,
        consensus_base,
    ) in world_corpus_specs:
        for idx in range(n_corpus_per_world):
            entry_id = f"m7c_corpus_{w_key}_seed{idx:02d}"
            body = NumericMLPBody(
                body_id=entry_id,
                input_dim=3,
                hidden_dims=(64, 64),
                latent_dim=32,
                output_dim=3,
                init_seed=init_base + idx,
            )
            body.fit(
                c_train_view,
                c_train_targets,
                seed=fit_base + idx,
                epochs=corpus_epochs,
            )
            preds = body.predict(c_eval_view)
            reg = compute_regression_metrics(c_eval_targets, preds)

            # Independent AnchorSet per corpus body to prevent Ghost-condition overfitting.
            g_anchor_seed = ghost_anchor_base + idx
            g_anchors = _sample_world_anchors(world_obj, n=n_ghost_anchors, seed=g_anchor_seed)
            ghost_graph, _ = _extract_teacher_ghost_on_anchors(
                world=world_obj,
                teachers=teachers_list,
                selected_layers=sel_layers_map,
                anchors=g_anchors,
                k=k,
                metric=metric,
                n_perm_consensus=n_perm_consensus,
                seed=consensus_base + idx,
            )

            # Save BodyRegistryEntry (.pt + .json) to registry_dir.
            weights_path = reg_dir / f"{entry_id}.pt"
            json_path = reg_dir / f"{entry_id}.json"
            body.export_weights(weights_path)
            reg_entry = BodyRegistryEntry(
                entry_id=entry_id,
                body_spec=body.spec(),
                atlas_id=f"m7c_ghost_{w_key}_seed{idx:02d}",
                world_id=world_obj.world_id,
                weights_path=str(weights_path),
                metrics={
                    "holdout_r2": float(reg["r2"]),
                    "holdout_mse": float(reg["mse"]),
                    "ghost_calibrated_alignment": float(ghost_graph.calibrated_alignment_score),
                },
                created_at=created_at,
                metadata={
                    "world_key": w_key,
                    "corpus_index": idx,
                    "init_seed": init_base + idx,
                    "fit_seed": fit_base + idx,
                    "ghost_anchor_seed": g_anchor_seed,
                    "parameter_count": body.parameter_count,
                },
            )
            save_body_registry_entry(reg_entry, json_path)

            corpus_bodies.append(body)
            corpus_ghosts.append(ghost_graph)
            corpus_world_tags.append(w_key)
            registry_entries_meta.append(
                {
                    "entry_id": entry_id,
                    "world_key": w_key,
                    "world_id": world_obj.world_id,
                    "json_path": str(json_path),
                    "weights_path": str(weights_path),
                    "parameter_count": int(body.parameter_count),
                    "ghost_anchor_seed": g_anchor_seed,
                    "holdout_r2": float(reg["r2"]),
                    "ghost_calibrated_alignment": float(ghost_graph.calibrated_alignment_score),
                }
            )

    # =========================================================================
    # 3. Canonical Neuron Alignment (Weight Matching) & Subspace Diagnostics
    # =========================================================================
    ref_model = corpus_bodies[0].model
    manifest = build_weight_manifest(ref_model)
    assert manifest.total_params == 6595, f"Expected 6595 params, got {manifest.total_params}"

    raw_weights = np.stack(
        [pack_model_weights(b.model, manifest) for b in corpus_bodies],
        axis=0,
    ).astype(np.float32)

    n_p = n_corpus_per_world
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

    # Two-stage canonical neuron alignment (Weight Matching, probe_inputs=None):
    # Stage 1: Align pendulum[1:] and lorenz[0] to the common reference (pendulum[0]).
    # Stage 2: Align lorenz[1:] to the already-anchored lorenz[0] so within-world Lorenz
    # neurons share a single basin and avoid cross-world matching fragmentation.
    fwd_probe_gen = torch.Generator(device="cpu").manual_seed(55555)
    fwd_probe_x = torch.randn((16, 3), dtype=torch.float32, generator=fwd_probe_gen)
    max_fwd_diff = 0.0
    lorenz_ref_model = corpus_bodies[n_p].model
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

    def _project_pc2(w_batch: np.ndarray) -> list[list[float]]:
        arr = np.asarray(w_batch, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        w_norm = (arr - w_mean_proj[None, :]) / w_std_proj[None, :]
        coords = w_norm @ vt_proj[:2, :].T
        return [[float(pt[0]), float(pt[1])] for pt in coords]

    # =========================================================================
    # 4. Train ConditionalWeightDiffusion (Rectified Flow) & Verify Save/Load
    # =========================================================================
    diffusion = ConditionalWeightDiffusion(config=diff_cfg)
    train_res = diffusion.fit(aligned_weights, corpus_ghosts)

    model_path = out_dir / "weight_diffusion_model.pt"
    diffusion.save(model_path)
    reloaded = ConditionalWeightDiffusion.load(model_path)

    # Extract completely unseen test GhostGraphs for Pendulum & Lorenz.
    p_test_ghost_anchors = _sample_world_anchors(pendulum_world, n=n_ghost_anchors, seed=12001)
    p_test_ghost, _ = _extract_teacher_ghost_on_anchors(
        world=pendulum_world,
        teachers=p_teachers,
        selected_layers=p_sel_layers,
        anchors=p_test_ghost_anchors,
        k=k,
        metric=metric,
        n_perm_consensus=n_perm_consensus,
        seed=12011,
    )
    l_test_ghost_anchors = _sample_world_anchors(lorenz_world, n=n_ghost_anchors, seed=22001)
    l_test_ghost, _ = _extract_teacher_ghost_on_anchors(
        world=lorenz_world,
        teachers=l_teachers,
        selected_layers=l_sel_layers,
        anchors=l_test_ghost_anchors,
        k=k,
        metric=metric,
        n_perm_consensus=n_perm_consensus,
        seed=22011,
    )

    p_null_ghost = make_shuffled_null_ghost(p_test_ghost, seed=12901)
    l_null_ghost = make_shuffled_null_ghost(l_test_ghost, seed=22901)

    # Verify save/load determinism on unseen test GhostGraph.
    w_check_orig = diffusion.sample_weights(p_test_ghost, seed=77777)
    w_check_reload = reloaded.sample_weights(p_test_ghost, seed=77777)
    reload_max_abs_diff = float(np.max(np.abs(w_check_orig - w_check_reload)))

    # =========================================================================
    # 5. Zero-Grad 4-Condition Causal Control Evaluation (Pendulum & Lorenz)
    # =========================================================================
    p_sample_seeds = [61001 + i * 13 for i in range(n_sample_seeds)]
    l_sample_seeds = [62001 + i * 13 for i in range(n_sample_seeds)]

    p_cond_map = {
        "random_init": (None, None),
        "swapped_ghost_cond": (diffusion, l_test_ghost),
        "shuffled_null_ghost_cond": (diffusion, p_null_ghost),
        "matched_ghost_zero_grad": (diffusion, p_test_ghost),
    }
    p_results: dict[str, Any] = {}
    p_matched_weights: list[np.ndarray] = []
    for c_idx, (c_name, (diff_obj, c_ghost)) in enumerate(p_cond_map.items()):
        c_agg, c_weights = _evaluate_zero_grad_condition(
            diffusion=diff_obj,
            cond_ghost=c_ghost,
            manifest=manifest,
            sample_seeds=p_sample_seeds,
            unlabeled_input_mean=p_unlabeled_mean,
            unlabeled_input_std=p_unlabeled_std,
            probe_train_view=p_probe_views["numeric"],
            probe_train_targets=p_probe_targets,
            eval_view=p_eval_views["numeric"],
            eval_targets=p_eval_targets,
            eval_gt_chart=p_eval_gt_chart,
            ref_teacher_eval_charts=p_ref_eval_charts,
            corpus_weights=aligned_weights,
            k=k,
            metric=metric,
            n_perm_eval=n_perm_eval,
            eval_seed_base=71000 + c_idx * 500,
            label_prefix=f"p_{c_name}",
        )
        p_results[c_name] = c_agg
        if c_name == "matched_ghost_zero_grad":
            p_matched_weights = c_weights

    l_cond_map = {
        "random_init": (None, None),
        "swapped_ghost_cond": (diffusion, p_test_ghost),
        "shuffled_null_ghost_cond": (diffusion, l_null_ghost),
        "matched_ghost_zero_grad": (diffusion, l_test_ghost),
    }
    l_results: dict[str, Any] = {}
    l_matched_weights: list[np.ndarray] = []
    for c_idx, (c_name, (diff_obj, c_ghost)) in enumerate(l_cond_map.items()):
        c_agg, c_weights = _evaluate_zero_grad_condition(
            diffusion=diff_obj,
            cond_ghost=c_ghost,
            manifest=manifest,
            sample_seeds=l_sample_seeds,
            unlabeled_input_mean=l_unlabeled_mean,
            unlabeled_input_std=l_unlabeled_std,
            probe_train_view=l_probe_views["numeric"],
            probe_train_targets=l_probe_targets,
            eval_view=l_eval_views["numeric"],
            eval_targets=l_eval_targets,
            eval_gt_chart=l_eval_gt_chart,
            ref_teacher_eval_charts=l_ref_eval_charts,
            corpus_weights=aligned_weights,
            k=k,
            metric=metric,
            n_perm_eval=n_perm_eval,
            eval_seed_base=72000 + c_idx * 500,
            label_prefix=f"l_{c_name}",
        )
        l_results[c_name] = c_agg
        if c_name == "matched_ghost_zero_grad":
            l_matched_weights = c_weights

    # Evaluate trained corpus bodies themselves on the unseen eval_anchors as oracle upper bounds.
    p_corpus_oracle = _aggregate_seed_evaluations(
        [
            _evaluate_numeric_body_layers(
                body=body,
                probe_train_view=p_probe_views["numeric"],
                probe_train_targets=p_probe_targets,
                eval_view=p_eval_views["numeric"],
                eval_targets=p_eval_targets,
                eval_gt_chart=p_eval_gt_chart,
                ref_teacher_eval_charts=p_ref_eval_charts,
                k=k,
                metric=metric,
                n_perm_eval=n_perm_eval,
                seed=75000 + b_idx * 97,
            )
            for b_idx, body in enumerate(corpus_bodies[:n_p])
        ]
    )
    l_corpus_oracle = _aggregate_seed_evaluations(
        [
            _evaluate_numeric_body_layers(
                body=body,
                probe_train_view=l_probe_views["numeric"],
                probe_train_targets=l_probe_targets,
                eval_view=l_eval_views["numeric"],
                eval_targets=l_eval_targets,
                eval_gt_chart=l_eval_gt_chart,
                ref_teacher_eval_charts=l_ref_eval_charts,
                k=k,
                metric=metric,
                n_perm_eval=n_perm_eval,
                seed=76000 + b_idx * 97,
            )
            for b_idx, body in enumerate(corpus_bodies[n_p:])
        ]
    )

    # =========================================================================
    # 6. Out-of-Distribution Physical Parameter Variants (L=1.5, rho=32.0)
    # =========================================================================
    p_ood_world = PendulumWorld(
        params=PendulumParams(length=1.5),
        world_id="pendulum_ood_L1p5",
    )
    l_ood_world = LorenzWorld(
        params=LorenzParams(rho=32.0),
        world_id="lorenz_ood_rho32",
    )

    p_ood_teachers, p_ood_sel, _ = _train_three_teachers(
        world=p_ood_world,
        world_prefix="pendulum_ood",
        horizon_steps=pendulum_horizon,
        n_train=n_ood_teacher_train,
        teacher_epochs=ood_teacher_epochs,
        seed_base=30000,
        k=k,
        metric=metric,
        n_layer_sel=n_layer_sel,
        n_perm_select=n_perm_select,
    )
    l_ood_teachers, l_ood_sel, _ = _train_three_teachers(
        world=l_ood_world,
        world_prefix="lorenz_ood",
        horizon_steps=lorenz_horizon,
        n_train=n_ood_teacher_train,
        teacher_epochs=ood_teacher_epochs,
        seed_base=40000,
        k=k,
        metric=metric,
        n_layer_sel=n_layer_sel,
        n_perm_select=n_perm_select,
    )

    p_ood_ghost_anchors = _sample_world_anchors(p_ood_world, n=n_ghost_anchors, seed=30501)
    p_ood_ghost, _ = _extract_teacher_ghost_on_anchors(
        world=p_ood_world,
        teachers=p_ood_teachers,
        selected_layers=p_ood_sel,
        anchors=p_ood_ghost_anchors,
        k=k,
        metric=metric,
        n_perm_consensus=n_perm_consensus,
        seed=30511,
    )
    p_ood_probe_anchors = _sample_world_anchors(p_ood_world, n=n_probe_train, seed=30601)
    p_ood_probe_views = p_ood_world.render_views(p_ood_probe_anchors)
    p_ood_probe_targets = p_ood_world.render_targets(
        p_ood_probe_anchors, horizon_steps=pendulum_horizon
    )["next_state"]
    p_ood_mean, p_ood_std = compute_standardization_stats(p_ood_probe_views["numeric"].data)

    p_ood_eval_anchors = _sample_world_anchors(p_ood_world, n=n_eval, seed=30701)
    p_ood_eval_views = p_ood_world.render_views(p_ood_eval_anchors)
    p_ood_eval_targets = p_ood_world.render_targets(
        p_ood_eval_anchors, horizon_steps=pendulum_horizon
    )["next_state"]
    p_ood_eval_gt = p_ood_world.ground_truth_chart(p_ood_eval_anchors, k=k)
    _, p_ood_ref_charts = _extract_teacher_ghost_on_anchors(
        world=p_ood_world,
        teachers=p_ood_teachers,
        selected_layers=p_ood_sel,
        anchors=p_ood_eval_anchors,
        k=k,
        metric=metric,
        n_perm_consensus=n_perm_consensus,
        seed=30711,
    )

    l_ood_ghost_anchors = _sample_world_anchors(l_ood_world, n=n_ghost_anchors, seed=40501)
    l_ood_ghost, _ = _extract_teacher_ghost_on_anchors(
        world=l_ood_world,
        teachers=l_ood_teachers,
        selected_layers=l_ood_sel,
        anchors=l_ood_ghost_anchors,
        k=k,
        metric=metric,
        n_perm_consensus=n_perm_consensus,
        seed=40511,
    )
    l_ood_probe_anchors = _sample_world_anchors(l_ood_world, n=n_probe_train, seed=40601)
    l_ood_probe_views = l_ood_world.render_views(l_ood_probe_anchors)
    l_ood_probe_targets = l_ood_world.render_targets(
        l_ood_probe_anchors, horizon_steps=lorenz_horizon
    )["next_state"]
    l_ood_mean, l_ood_std = compute_standardization_stats(l_ood_probe_views["numeric"].data)

    l_ood_eval_anchors = _sample_world_anchors(l_ood_world, n=n_eval, seed=40701)
    l_ood_eval_views = l_ood_world.render_views(l_ood_eval_anchors)
    l_ood_eval_targets = l_ood_world.render_targets(
        l_ood_eval_anchors, horizon_steps=lorenz_horizon
    )["next_state"]
    l_ood_eval_gt = l_ood_world.ground_truth_chart(l_ood_eval_anchors, k=k)
    _, l_ood_ref_charts = _extract_teacher_ghost_on_anchors(
        world=l_ood_world,
        teachers=l_ood_teachers,
        selected_layers=l_ood_sel,
        anchors=l_ood_eval_anchors,
        k=k,
        metric=metric,
        n_perm_consensus=n_perm_consensus,
        seed=40711,
    )

    p_ood_seeds = [63001 + i * 13 for i in range(n_sample_seeds)]
    l_ood_seeds = [64001 + i * 13 for i in range(n_sample_seeds)]

    p_ood_results: dict[str, Any] = {}
    p_ood_weights: list[np.ndarray] = []
    for c_idx, (c_name, (diff_obj, c_ghost)) in enumerate(
        (
            ("random_init", (None, None)),
            ("swapped_ghost_cond", (diffusion, l_ood_ghost)),
            ("matched_ghost_zero_grad", (diffusion, p_ood_ghost)),
        )
    ):
        c_agg, c_w = _evaluate_zero_grad_condition(
            diffusion=diff_obj,
            cond_ghost=c_ghost,
            manifest=manifest,
            sample_seeds=p_ood_seeds,
            unlabeled_input_mean=p_ood_mean,
            unlabeled_input_std=p_ood_std,
            probe_train_view=p_ood_probe_views["numeric"],
            probe_train_targets=p_ood_probe_targets,
            eval_view=p_ood_eval_views["numeric"],
            eval_targets=p_ood_eval_targets,
            eval_gt_chart=p_ood_eval_gt,
            ref_teacher_eval_charts=p_ood_ref_charts,
            corpus_weights=aligned_weights,
            k=k,
            metric=metric,
            n_perm_eval=n_perm_eval,
            eval_seed_base=73000 + c_idx * 500,
            label_prefix=f"p_ood_{c_name}",
        )
        p_ood_results[c_name] = c_agg
        if c_name == "matched_ghost_zero_grad":
            p_ood_weights = c_w

    l_ood_results: dict[str, Any] = {}
    l_ood_weights: list[np.ndarray] = []
    for c_idx, (c_name, (diff_obj, c_ghost)) in enumerate(
        (
            ("random_init", (None, None)),
            ("swapped_ghost_cond", (diffusion, p_ood_ghost)),
            ("matched_ghost_zero_grad", (diffusion, l_ood_ghost)),
        )
    ):
        c_agg, c_w = _evaluate_zero_grad_condition(
            diffusion=diff_obj,
            cond_ghost=c_ghost,
            manifest=manifest,
            sample_seeds=l_ood_seeds,
            unlabeled_input_mean=l_ood_mean,
            unlabeled_input_std=l_ood_std,
            probe_train_view=l_ood_probe_views["numeric"],
            probe_train_targets=l_ood_probe_targets,
            eval_view=l_ood_eval_views["numeric"],
            eval_targets=l_ood_eval_targets,
            eval_gt_chart=l_ood_eval_gt,
            ref_teacher_eval_charts=l_ood_ref_charts,
            corpus_weights=aligned_weights,
            k=k,
            metric=metric,
            n_perm_eval=n_perm_eval,
            eval_seed_base=74000 + c_idx * 500,
            label_prefix=f"l_ood_{c_name}",
        )
        l_ood_results[c_name] = c_agg
        if c_name == "matched_ghost_zero_grad":
            l_ood_weights = c_w

    # =========================================================================
    # 7. Assemble Summary, Render 4 PNGs + Standalone HTML Report
    # =========================================================================
    exp03_json = _load_optional_json(exp03_path)
    exp04_json = _load_optional_json(exp04_path)
    prior_cmp = _build_prior_sculpting_comparison(
        exp03_summary=exp03_json,
        exp04_summary=exp04_json,
        pendulum_matched=p_results["matched_ghost_zero_grad"],
        lorenz_matched=l_results["matched_ghost_zero_grad"],
    )

    pc1_var = float(svd_cum_after[0]) if len(svd_cum_after) >= 1 else 0.0
    pc2_var = float(svd_cum_after[1] - svd_cum_after[0]) if len(svd_cum_after) >= 2 else 0.0

    summary: dict[str, Any] = {
        "experiment": "exp05_weight_diffusion",
        "created_at": created_at,
        "quick": bool(quick),
        "config": {
            "n_corpus_per_world": n_corpus_per_world,
            "total_corpus_bodies": len(corpus_bodies),
            "parameter_count": manifest.total_params,
            "n_sample_seeds": n_sample_seeds,
            "k": k,
            "metric": metric,
            "diffusion_config": diff_cfg.to_dict(),
        },
        "teachers": {
            "pendulum": {"selected_layers": p_sel_layers, "metrics": p_teacher_metrics},
            "lorenz": {"selected_layers": l_sel_layers, "metrics": l_teacher_metrics},
        },
        "corpus_registry": {
            "registry_dir": str(reg_dir),
            "entries": registry_entries_meta,
        },
        "alignment_diagnostics": {
            "reference_entry_id": corpus_bodies[0].body_id,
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
        "zero_grad_evaluation": {
            "pendulum": {
                "world_id": pendulum_world.world_id,
                "test_ghost_calibrated_alignment": float(p_test_ghost.calibrated_alignment_score),
                "corpus_oracle": p_corpus_oracle,
                "conditions": p_results,
            },
            "lorenz": {
                "world_id": lorenz_world.world_id,
                "test_ghost_calibrated_alignment": float(l_test_ghost.calibrated_alignment_score),
                "corpus_oracle": l_corpus_oracle,
                "conditions": l_results,
            },
        },
        "ood_variants": {
            "pendulum_ood": {
                "world_id": p_ood_world.world_id,
                "params": {"length": 1.5, "gravity": 9.81},
                "test_ghost_calibrated_alignment": float(p_ood_ghost.calibrated_alignment_score),
                "conditions": p_ood_results,
            },
            "lorenz_ood": {
                "world_id": l_ood_world.world_id,
                "params": {"rho": 32.0, "sigma": 10.0, "beta": 8.0 / 3.0},
                "test_ghost_calibrated_alignment": float(l_ood_ghost.calibrated_alignment_score),
                "conditions": l_ood_results,
            },
        },
        "novelty_and_diversity": {
            "pendulum_matched": {
                "min_corpus_l2": p_results["matched_ghost_zero_grad"]["min_corpus_l2"],
                "pairwise_seed_l2": p_results["matched_ghost_zero_grad"]["pairwise_seed_l2"],
                "generation_time_ms": p_results["matched_ghost_zero_grad"]["generation_time_ms"],
            },
            "lorenz_matched": {
                "min_corpus_l2": l_results["matched_ghost_zero_grad"]["min_corpus_l2"],
                "pairwise_seed_l2": l_results["matched_ghost_zero_grad"]["pairwise_seed_l2"],
                "generation_time_ms": l_results["matched_ghost_zero_grad"]["generation_time_ms"],
            },
            "pendulum_ood": {
                "min_corpus_l2": p_ood_results["matched_ghost_zero_grad"]["min_corpus_l2"],
                "pairwise_seed_l2": p_ood_results["matched_ghost_zero_grad"]["pairwise_seed_l2"],
                "generation_time_ms": p_ood_results["matched_ghost_zero_grad"]["generation_time_ms"],
            },
            "lorenz_ood": {
                "min_corpus_l2": l_ood_results["matched_ghost_zero_grad"]["min_corpus_l2"],
                "pairwise_seed_l2": l_ood_results["matched_ghost_zero_grad"]["pairwise_seed_l2"],
                "generation_time_ms": l_ood_results["matched_ghost_zero_grad"]["generation_time_ms"],
            },
        },
        "svd_pc2_projection": {
            "pc1_variance_ratio": pc1_var,
            "pc2_variance_ratio": pc2_var,
            "corpus_pendulum": _project_pc2(aligned_p),
            "corpus_lorenz": _project_pc2(aligned_l),
            "gen_pendulum_matched": _project_pc2(np.stack(p_matched_weights, axis=0)),
            "gen_lorenz_matched": _project_pc2(np.stack(l_matched_weights, axis=0)),
            "gen_pendulum_ood": _project_pc2(np.stack(p_ood_weights, axis=0)),
            "gen_lorenz_ood": _project_pc2(np.stack(l_ood_weights, axis=0)),
        },
        "prior_sculpting_comparison": prior_cmp,
    }

    fig1 = plot_alignment_and_subspace_diagnostics(
        summary, out_dir / "01_alignment_and_subspace.png"
    )
    fig2 = plot_zero_grad_four_condition_control(
        summary, out_dir / "02_zero_grad_four_condition_control.png"
    )
    fig3 = plot_novelty_and_diversity_analysis(
        summary, out_dir / "03_novelty_and_diversity.png"
    )
    fig4 = plot_sculpting_vs_diffusion_and_ood(
        summary, out_dir / "04_sculpting_vs_diffusion_and_ood.png"
    )

    image_paths = {
        "01_alignment_and_subspace": fig1,
        "02_zero_grad_four_condition_control": fig2,
        "03_novelty_and_diversity": fig3,
        "04_sculpting_vs_diffusion_and_ood": fig4,
    }
    report_path = render_weight_diffusion_html_report(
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
        description="Run Project Ghost M7C-2 Two-World Zero-Grad Weight Diffusion experiment."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run lightweight fast configuration suitable for CI/smoke verification.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/exp05_weight_diffusion"),
        help="Directory for generated plots, report.html, summary.json, and model checkpoint.",
    )
    parser.add_argument(
        "--registry-dir",
        type=Path,
        default=Path("artifacts/body_registry/m7c_corpus"),
        help="Directory for multi-seed BodyRegistryEntry (.json + .pt) corpus storage.",
    )
    args = parser.parse_args(argv)

    summary = run_experiment(
        output_dir=args.output_dir,
        registry_dir=args.registry_dir,
        quick=bool(args.quick),
    )

    align = summary["alignment_diagnostics"]
    p_eval = summary["zero_grad_evaluation"]["pendulum"]["conditions"]
    l_eval = summary["zero_grad_evaluation"]["lorenz"]["conditions"]
    print("=== Project Ghost M7C-2 Zero-Grad Weight Diffusion Complete ===")
    print(
        f"Alignment within-world L2: {align['before']['combined_within_l2']['mean']:.3f} -> "
        f"{align['after']['combined_within_l2']['mean']:.3f} "
        f"(max fwd diff = {align['max_forward_discrepancy']:.2e})"
    )
    print(
        f"Pendulum latent ref_cal: matched={p_eval['matched_ghost_zero_grad']['layers']['latent']['ref_ghost_calibrated_alignment']['mean']:.3f}, "
        f"swapped={p_eval['swapped_ghost_cond']['layers']['latent']['ref_ghost_calibrated_alignment']['mean']:.3f}, "
        f"random={p_eval['random_init']['layers']['latent']['ref_ghost_calibrated_alignment']['mean']:.3f}"
    )
    print(
        f"Lorenz   latent ref_cal: matched={l_eval['matched_ghost_zero_grad']['layers']['latent']['ref_ghost_calibrated_alignment']['mean']:.3f}, "
        f"swapped={l_eval['swapped_ghost_cond']['layers']['latent']['ref_ghost_calibrated_alignment']['mean']:.3f}, "
        f"random={l_eval['random_init']['layers']['latent']['ref_ghost_calibrated_alignment']['mean']:.3f}"
    )
    print(f"Summary saved to: {summary['artifacts']['summary_path']}")
    print(f"Report  saved to: {summary['artifacts']['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
