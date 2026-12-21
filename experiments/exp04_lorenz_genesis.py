"""M7B Lorenz 3D Chaos Genesis experiment: labelless LOBO inverse projection & 2-world dashboard (R7B-2).

Applies the UNMODIFIED M7A ``ghost.genesis`` engine directly to the 3D dissipative chaotic
Lorenz attractor with a strictly non-leaking 3-way anchor split on the natural SRB invariant
measure (``LorenzWorld.sample_anchors``):
  - teacher_train_anchors (seed=7001): supervised training of teachers ONLY
  - genesis_anchors       (seed=7002): Leave-One-Body-Out Ghost extraction + labelless sculpting
                                       + frozen ridge probe fit
  - eval_anchors          (seed=7003): completely isolated unseen holdout evaluation

Experiments:
  - Experiment A: NumericMLP + HistorySeq(seq_2) -> VisionCNN (2D x-z image, y-axis missing)
    3-condition control (untrained / shuffled_null_ghost / real_ghost) + conv_3 vs latent ablation.
  - Experiment B: NumericMLP + VisionCNN -> HistorySeq (1D x(t) Takens sequence)
    3-condition control (untrained / shuffled_null_ghost / real_ghost) + seq_2 vs latent ablation.

Usage:
    python experiments/exp04_lorenz_genesis.py --output-dir artifacts/exp04_lorenz_genesis
    python experiments/exp04_lorenz_genesis.py --output-dir artifacts/exp04_lorenz_genesis --quick
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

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
    load_body_registry_entry,
)
from ghost.core.consensus import extract_consensus_ghost
from ghost.core.knn import build_local_chart
from ghost.core.null_calibration import calibrate_pair
from ghost.core.types import GhostGraph, LocalChart, ObservationView
from ghost.eval.layer_selector import select_best_ghost_layers
from ghost.eval.metrics import evaluate_chart_against_ground_truth
from ghost.genesis import (
    GenesisConfig,
    check_representation_health,
    evaluate_frozen_linear_probe,
    export_genesis_entry,
    make_shuffled_null_ghost,
    sculpt_body_from_ghost,
)
from ghost.viz import (
    plot_cross_world_genesis_comparison,
    plot_layer_injection_ablation,
    plot_loss_and_rank_health,
    plot_three_condition_control,
    render_genesis_html_report,
)
from ghost.worlds.lorenz import LorenzWorld


def _load_optional_json(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _evaluate_body_all_layers(
    *,
    body: BaseBody,
    genesis_view: ObservationView,
    genesis_targets: np.ndarray,
    eval_view: ObservationView,
    eval_targets: np.ndarray,
    eval_gt_chart: LocalChart,
    ref_teacher_eval_charts: list[LocalChart],
    k: int,
    metric: str,
    n_perm_eval: int,
    seed: int,
    ridge_alpha: float = 1e-2,
) -> dict[str, dict[str, Any]]:
    """Evaluate every exposed layer of ``body`` strictly on unseen ``eval_anchors``."""
    layers = list(body.spec().layer_dims.keys())
    genesis_embs = body.extract_embeddings(genesis_view, layers)
    eval_embs = body.extract_embeddings(eval_view, layers)

    per_layer: dict[str, dict[str, Any]] = {}
    for idx, layer_name in enumerate(layers):
        g_emb = genesis_embs[layer_name]
        e_emb = eval_embs[layer_name]

        health = check_representation_health(e_emb)
        probe = evaluate_frozen_linear_probe(
            g_emb,
            genesis_targets,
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
                seed=seed + idx * 17,
            )
            gt_prf = evaluate_chart_against_ground_truth(e_chart, eval_gt_chart)
            ref_scores = [
                calibrate_pair(
                    e_chart,
                    t_chart,
                    n_permutations=n_perm_eval,
                    seed=seed + idx * 17 + 100 + t_idx,
                ).calibrated_score
                for t_idx, t_chart in enumerate(ref_teacher_eval_charts)
            ]
            gt_cal_score = float(gt_cal.calibrated_score)
            gt_z_score = float(gt_cal.z_score)
            gt_f1 = float(gt_prf["f1"])
            gt_precision = float(gt_prf["precision"])
            gt_recall = float(gt_prf["recall"])
            ref_cal_score = float(np.mean(ref_scores))
        except ValueError:
            gt_cal_score = 0.0
            gt_z_score = 0.0
            gt_f1 = 0.0
            gt_precision = 0.0
            gt_recall = 0.0
            ref_cal_score = 0.0

        per_layer[layer_name] = {
            "gt_calibrated_alignment": gt_cal_score,
            "gt_z_score": gt_z_score,
            "gt_f1": gt_f1,
            "gt_precision": gt_precision,
            "gt_recall": gt_recall,
            "ref_ghost_calibrated_alignment": ref_cal_score,
            "linear_probe_r2": float(probe.r2),
            "linear_probe_mse": float(probe.mse),
            "linear_probe_train_r2": float(probe.train_r2),
            "effective_rank": float(health.effective_rank),
            "participation_ratio": float(health.participation_ratio),
            "median_dim_std": float(health.median_dim_std),
            "min_dim_std": float(health.min_dim_std),
            "is_collapsed": bool(health.is_collapsed),
        }

    return per_layer


def _extract_lobo_teacher_ghost(
    *,
    world_id: str,
    teachers: list[tuple[str, BaseBody]],
    genesis_views: Mapping[str, ObservationView],
    eval_views: Mapping[str, ObservationView],
    k: int,
    metric: str,
    n_perm_select: int,
    n_perm_consensus: int,
    seed: int,
    forced_layers: Mapping[str, str] | None = None,
) -> tuple[GhostGraph, dict[str, str], list[LocalChart], float]:
    """Extract a Leave-One-Body-Out 2-teacher consensus GhostGraph on ``genesis_anchors``."""
    genesis_layer_charts: dict[str, dict[str, LocalChart]] = {}
    for view_key, body in teachers:
        if forced_layers is not None and body.body_id in forced_layers:
            candidate_layers = [forced_layers[body.body_id]]
        else:
            candidate_layers = list(body.spec().layer_dims.keys())
        embs = body.extract_embeddings(genesis_views[view_key], candidate_layers)
        genesis_layer_charts[body.body_id] = {
            lname: build_local_chart(bundle, k=k, metric=metric)
            for lname, bundle in embs.items()
        }

    layer_sel = select_best_ghost_layers(
        genesis_layer_charts,
        n_permutations=n_perm_select,
        seed=seed,
    )
    selected_layers = dict(layer_sel.selected_layers)
    selected_genesis_charts = [
        genesis_layer_charts[body.body_id][selected_layers[body.body_id]]
        for _, body in teachers
    ]

    consensus = extract_consensus_ghost(
        world_id=world_id,
        charts=selected_genesis_charts,
        min_agreement=0.67,
        mutual=False,
        n_permutations=n_perm_consensus,
        seed=seed + 11,
    )
    if consensus.ghost is None:
        raise RuntimeError(
            f"Leave-One-Body-Out consensus Ghost extraction yielded zero edges for {selected_layers}."
        )

    # Build teacher reference charts on unseen eval_anchors at the same selected layers (evaluation only).
    ref_eval_charts: list[LocalChart] = []
    for view_key, body in teachers:
        lname = selected_layers[body.body_id]
        emb = body.extract_embeddings(eval_views[view_key], [lname])[lname]
        ref_eval_charts.append(build_local_chart(emb, k=k, metric=metric))

    return (
        consensus.ghost,
        selected_layers,
        ref_eval_charts,
        float(consensus.mean_calibrated_alignment),
    )


def run_experiment(
    *,
    output_dir: str | Path = Path("artifacts/exp04_lorenz_genesis"),
    artifacts_root: str | Path | None = None,
    pendulum_genesis_summary_path: str | Path | None = Path("artifacts/exp03_mini_genesis/summary.json"),
    quick: bool = False,
    k: int = 10,
    metric: str = "cosine",
    horizon_steps: int = 5,
) -> dict[str, Any]:
    """Run the full M7B Lorenz 3D Chaos LOBO 3-condition & layer-injection experiment."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art_root = Path(artifacts_root) if artifacts_root is not None else out_dir.parent
    registry_dir = art_root / "body_registry"
    registry_dir.mkdir(parents=True, exist_ok=True)

    if quick:
        n_teacher_train = 500
        n_genesis = 150
        n_eval = 100
        teacher_epochs = {"numeric": 35, "image": 30, "sequence": 35}
        genesis_epochs_cnn = 140
        genesis_epochs_seq = 140
        n_perm_select = 30
        n_perm_consensus = 40
        n_perm_eval = 40
    else:
        n_teacher_train = 1600
        n_genesis = 300
        n_eval = 240
        teacher_epochs = {"numeric": 80, "image": 60, "sequence": 80}
        genesis_epochs_cnn = 220
        genesis_epochs_seq = 220
        n_perm_select = 80
        n_perm_consensus = 150
        n_perm_eval = 150

    world = LorenzWorld()

    # Strict non-leaking 3-way split on the natural SRB invariant measure.
    teacher_train_anchors = world.sample_anchors(n=n_teacher_train, seed=7001)
    genesis_anchors = world.sample_anchors(n=n_genesis, seed=7002)
    eval_anchors = world.sample_anchors(n=n_eval, seed=7003)

    teacher_train_views = world.render_views(teacher_train_anchors)
    teacher_train_targets = world.render_targets(
        teacher_train_anchors, horizon_steps=horizon_steps
    )["next_state"]

    genesis_views = world.render_views(genesis_anchors)
    genesis_targets = world.render_targets(
        genesis_anchors, horizon_steps=horizon_steps
    )["next_state"]

    eval_views = world.render_views(eval_anchors)
    eval_targets = world.render_targets(
        eval_anchors, horizon_steps=horizon_steps
    )["next_state"]
    eval_gt_chart = world.ground_truth_chart(eval_anchors, k=k)

    # Step 1: Train 3 fresh heterogeneous teacher bodies strictly on teacher_train_anchors ONLY.
    teacher_numeric = NumericMLPBody(
        body_id="lorenz_teacher_numeric_mlp",
        input_dim=3,
        output_dim=3,
        init_seed=7101,
    )
    teacher_vision = VisionCNNBody(
        body_id="lorenz_teacher_vision_cnn",
        in_channels=2,
        image_size=world.image_size,
        output_dim=3,
        init_seed=7202,
    )
    teacher_seq = HistorySeqBody(
        body_id="lorenz_teacher_history_seq",
        sequence_length=world.sequence_length,
        input_dim=1,
        output_dim=3,
        init_seed=7303,
    )

    teachers_all: list[tuple[str, BaseBody, int]] = [
        ("numeric", teacher_numeric, 7111),
        ("image", teacher_vision, 7222),
        ("sequence", teacher_seq, 7333),
    ]
    teacher_specs: dict[str, dict[str, Any]] = {}
    for view_key, t_body, t_seed in teachers_all:
        t_body.fit(
            teacher_train_views[view_key],
            teacher_train_targets,
            seed=t_seed,
            epochs=teacher_epochs[view_key],
        )
        t_preds = t_body.predict(eval_views[view_key])  # type: ignore[attr-defined]
        reg = compute_regression_metrics(eval_targets, t_preds)
        teacher_specs[t_body.body_id] = {
            "modality": view_key,
            "holdout_r2": float(reg["r2"]),
            "holdout_mse": float(reg["mse"]),
        }

    # =========================================================================
    # Experiment A: numeric + seq(seq_2) -> vision_cnn (3-condition + conv_3 vs latent)
    # =========================================================================
    ghost_a, sel_layers_a, ref_eval_charts_a, ghost_a_cal = _extract_lobo_teacher_ghost(
        world_id=world.world_id,
        teachers=[("numeric", teacher_numeric), ("sequence", teacher_seq)],
        genesis_views=genesis_views,
        eval_views=eval_views,
        k=k,
        metric=metric,
        n_perm_select=n_perm_select,
        n_perm_consensus=n_perm_consensus,
        seed=8001,
        forced_layers={teacher_seq.body_id: "seq_2"},
    )
    null_ghost_a = make_shuffled_null_ghost(ghost_a, seed=8901)

    cfg_cnn = GenesisConfig(
        epochs=genesis_epochs_cnn,
        lr=3e-3,
        weight_decay=1e-3,
        temperature=0.10,
        var_weight=1.0,
        var_target=0.5,
        cov_weight=0.04,
        grad_clip_norm=5.0,
        seed=8501,
    )

    # Fresh untrained VisionCNNBody instances with identical initial weights (init_seed=7401).
    body_a_untrained = VisionCNNBody(
        body_id="genesis_lorenz_vision_untrained",
        in_channels=2,
        image_size=world.image_size,
        output_dim=3,
        init_seed=7401,
    )
    body_a_null = VisionCNNBody(
        body_id="genesis_lorenz_vision_shuffled_null",
        in_channels=2,
        image_size=world.image_size,
        output_dim=3,
        init_seed=7401,
    )
    body_a_real_conv3 = VisionCNNBody(
        body_id="genesis_lorenz_vision_real_conv3",
        in_channels=2,
        image_size=world.image_size,
        output_dim=3,
        init_seed=7401,
    )
    body_a_real_lat = VisionCNNBody(
        body_id="genesis_lorenz_vision_cnn",
        in_channels=2,
        image_size=world.image_size,
        output_dim=3,
        init_seed=7401,
    )

    res_a_null = sculpt_body_from_ghost(
        body_a_null, genesis_views["image"], null_ghost_a, "latent", cfg_cnn
    )
    res_a_real_conv3 = sculpt_body_from_ghost(
        body_a_real_conv3, genesis_views["image"], ghost_a, "conv_3", cfg_cnn
    )
    res_a_real_lat = sculpt_body_from_ghost(
        body_a_real_lat, genesis_views["image"], ghost_a, "latent", cfg_cnn
    )

    eval_a_untrained = _evaluate_body_all_layers(
        body=body_a_untrained,
        genesis_view=genesis_views["image"],
        genesis_targets=genesis_targets,
        eval_view=eval_views["image"],
        eval_targets=eval_targets,
        eval_gt_chart=eval_gt_chart,
        ref_teacher_eval_charts=ref_eval_charts_a,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed=9101,
    )
    eval_a_null = _evaluate_body_all_layers(
        body=body_a_null,
        genesis_view=genesis_views["image"],
        genesis_targets=genesis_targets,
        eval_view=eval_views["image"],
        eval_targets=eval_targets,
        eval_gt_chart=eval_gt_chart,
        ref_teacher_eval_charts=ref_eval_charts_a,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed=9102,
    )
    eval_a_real_conv3 = _evaluate_body_all_layers(
        body=body_a_real_conv3,
        genesis_view=genesis_views["image"],
        genesis_targets=genesis_targets,
        eval_view=eval_views["image"],
        eval_targets=eval_targets,
        eval_gt_chart=eval_gt_chart,
        ref_teacher_eval_charts=ref_eval_charts_a,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed=9103,
    )
    eval_a_real_lat = _evaluate_body_all_layers(
        body=body_a_real_lat,
        genesis_view=genesis_views["image"],
        genesis_targets=genesis_targets,
        eval_view=eval_views["image"],
        eval_targets=eval_targets,
        eval_gt_chart=eval_gt_chart,
        ref_teacher_eval_charts=ref_eval_charts_a,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed=9104,
    )

    # =========================================================================
    # Experiment B: numeric + vision -> history_seq (3-condition + seq_2 vs latent)
    # =========================================================================
    ghost_b, sel_layers_b, ref_eval_charts_b, ghost_b_cal = _extract_lobo_teacher_ghost(
        world_id=world.world_id,
        teachers=[("numeric", teacher_numeric), ("image", teacher_vision)],
        genesis_views=genesis_views,
        eval_views=eval_views,
        k=k,
        metric=metric,
        n_perm_select=n_perm_select,
        n_perm_consensus=n_perm_consensus,
        seed=8002,
    )
    null_ghost_b = make_shuffled_null_ghost(ghost_b, seed=8902)

    cfg_seq = GenesisConfig(
        epochs=genesis_epochs_seq,
        lr=3e-3,
        weight_decay=1e-3,
        temperature=0.10,
        var_weight=1.0,
        var_target=0.5,
        cov_weight=0.04,
        grad_clip_norm=5.0,
        seed=8502,
    )

    # Fresh untrained HistorySeqBody instances with identical initial weights (init_seed=7402).
    body_b_untrained = HistorySeqBody(
        body_id="genesis_lorenz_seq_untrained",
        sequence_length=world.sequence_length,
        input_dim=1,
        output_dim=3,
        init_seed=7402,
    )
    body_b_null = HistorySeqBody(
        body_id="genesis_lorenz_seq_shuffled_null",
        sequence_length=world.sequence_length,
        input_dim=1,
        output_dim=3,
        init_seed=7402,
    )
    body_b_real_seq2 = HistorySeqBody(
        body_id="genesis_lorenz_history_seq",
        sequence_length=world.sequence_length,
        input_dim=1,
        output_dim=3,
        init_seed=7402,
    )
    body_b_real_lat = HistorySeqBody(
        body_id="genesis_lorenz_seq_real_latent",
        sequence_length=world.sequence_length,
        input_dim=1,
        output_dim=3,
        init_seed=7402,
    )

    res_b_null = sculpt_body_from_ghost(
        body_b_null, genesis_views["sequence"], null_ghost_b, "latent", cfg_seq
    )
    res_b_real_seq2 = sculpt_body_from_ghost(
        body_b_real_seq2, genesis_views["sequence"], ghost_b, "seq_2", cfg_seq
    )
    res_b_real_lat = sculpt_body_from_ghost(
        body_b_real_lat, genesis_views["sequence"], ghost_b, "latent", cfg_seq
    )

    eval_b_untrained = _evaluate_body_all_layers(
        body=body_b_untrained,
        genesis_view=genesis_views["sequence"],
        genesis_targets=genesis_targets,
        eval_view=eval_views["sequence"],
        eval_targets=eval_targets,
        eval_gt_chart=eval_gt_chart,
        ref_teacher_eval_charts=ref_eval_charts_b,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed=9201,
    )
    eval_b_null = _evaluate_body_all_layers(
        body=body_b_null,
        genesis_view=genesis_views["sequence"],
        genesis_targets=genesis_targets,
        eval_view=eval_views["sequence"],
        eval_targets=eval_targets,
        eval_gt_chart=eval_gt_chart,
        ref_teacher_eval_charts=ref_eval_charts_b,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed=9202,
    )
    eval_b_real_seq2 = _evaluate_body_all_layers(
        body=body_b_real_seq2,
        genesis_view=genesis_views["sequence"],
        genesis_targets=genesis_targets,
        eval_view=eval_views["sequence"],
        eval_targets=eval_targets,
        eval_gt_chart=eval_gt_chart,
        ref_teacher_eval_charts=ref_eval_charts_b,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed=9203,
    )
    eval_b_real_lat = _evaluate_body_all_layers(
        body=body_b_real_lat,
        genesis_view=genesis_views["sequence"],
        genesis_targets=genesis_targets,
        eval_view=eval_views["sequence"],
        eval_targets=eval_targets,
        eval_gt_chart=eval_gt_chart,
        ref_teacher_eval_charts=ref_eval_charts_b,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed=9204,
    )

    # =========================================================================
    # Export 2 real_ghost sculpted Lorenz bodies to artifacts/body_registry/
    # =========================================================================
    reg_a_weights, reg_a_json, reg_a_entry = export_genesis_entry(
        body=body_a_real_lat,
        result=res_a_real_lat,
        atlas_id="lorenz_lobo_numeric_seq_atlas",
        weights_path=registry_dir / "genesis_lorenz_vision_cnn.pt",
        entry_json_path=registry_dir / "genesis_lorenz_vision_cnn.json",
        metrics={
            "eval_gt_calibrated_alignment": eval_a_real_lat["latent"]["gt_calibrated_alignment"],
            "eval_gt_f1": eval_a_real_lat["latent"]["gt_f1"],
            "eval_ref_ghost_calibrated_alignment": eval_a_real_lat["latent"]["ref_ghost_calibrated_alignment"],
            "eval_linear_probe_r2": eval_a_real_lat["latent"]["linear_probe_r2"],
            "eval_linear_probe_mse": eval_a_real_lat["latent"]["linear_probe_mse"],
            "eval_effective_rank": eval_a_real_lat["latent"]["effective_rank"],
        },
        genesis_mode="real_ghost_lobo",
        extra_metadata={"teacher_selected_layers": sel_layers_a},
    )
    reloaded_a = load_body_registry_entry(reg_a_json)
    if reloaded_a != reg_a_entry:
        raise RuntimeError("Reloaded genesis_lorenz_vision_cnn.json failed round-trip check.")

    reg_b_weights, reg_b_json, reg_b_entry = export_genesis_entry(
        body=body_b_real_seq2,
        result=res_b_real_seq2,
        atlas_id="lorenz_lobo_numeric_vision_atlas",
        weights_path=registry_dir / "genesis_lorenz_history_seq.pt",
        entry_json_path=registry_dir / "genesis_lorenz_history_seq.json",
        metrics={
            "eval_gt_calibrated_alignment": eval_b_real_seq2["seq_2"]["gt_calibrated_alignment"],
            "eval_gt_f1": eval_b_real_seq2["seq_2"]["gt_f1"],
            "eval_ref_ghost_calibrated_alignment": eval_b_real_seq2["seq_2"]["ref_ghost_calibrated_alignment"],
            "eval_linear_probe_r2": eval_b_real_seq2["seq_2"]["linear_probe_r2"],
            "eval_linear_probe_mse": eval_b_real_seq2["seq_2"]["linear_probe_mse"],
            "eval_effective_rank": eval_b_real_seq2["seq_2"]["effective_rank"],
        },
        genesis_mode="real_ghost_lobo",
        extra_metadata={"teacher_selected_layers": sel_layers_b},
    )
    reloaded_b = load_body_registry_entry(reg_b_json)
    if reloaded_b != reg_b_entry:
        raise RuntimeError("Reloaded genesis_lorenz_history_seq.json failed round-trip check.")

    pendulum_summary = _load_optional_json(pendulum_genesis_summary_path)

    summary: dict[str, Any] = {
        "experiment": "exp04_lorenz_genesis",
        "world_id": world.world_id,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quick": bool(quick),
        "horizon_steps": int(horizon_steps),
        "split": {
            "sampling": "sample_anchors",
            "teacher_train": {"n": n_teacher_train, "seed": 7001},
            "genesis": {"n": n_genesis, "seed": 7002},
            "eval": {"n": n_eval, "seed": 7003},
        },
        "k": int(k),
        "metric": metric,
        "pendulum_summary_loaded": pendulum_summary is not None,
        "teachers": teacher_specs,
        "experiment_a_numeric_seq_to_vision_cnn": {
            "teacher_ghost": {
                "source_ids": list(ghost_a.source_ids),
                "selected_layers": sel_layers_a,
                "n_anchors": ghost_a.n_anchors,
                "n_edges": ghost_a.n_edges,
                "calibrated_alignment_score": ghost_a_cal,
            },
            "config": cfg_cnn.to_dict(),
            "conditions": {
                "untrained": {
                    "target_layer": "latent",
                    "primary_metrics": eval_a_untrained["latent"],
                    "intermediate_metrics": eval_a_untrained["conv_3"],
                    "all_layers": eval_a_untrained,
                },
                "shuffled_null_ghost": {
                    "target_layer": "latent",
                    "genesis_result": res_a_null.to_dict(),
                    "primary_metrics": eval_a_null["latent"],
                    "intermediate_metrics": eval_a_null["conv_3"],
                    "all_layers": eval_a_null,
                },
                "real_ghost_conv_3": {
                    "target_layer": "conv_3",
                    "genesis_result": res_a_real_conv3.to_dict(),
                    "primary_metrics": eval_a_real_conv3["conv_3"],
                    "all_layers": eval_a_real_conv3,
                },
                "real_ghost_latent": {
                    "target_layer": "latent",
                    "genesis_result": res_a_real_lat.to_dict(),
                    "primary_metrics": eval_a_real_lat["latent"],
                    "all_layers": eval_a_real_lat,
                },
            },
        },
        "experiment_b_numeric_vision_to_history_seq": {
            "teacher_ghost": {
                "source_ids": list(ghost_b.source_ids),
                "selected_layers": sel_layers_b,
                "n_anchors": ghost_b.n_anchors,
                "n_edges": ghost_b.n_edges,
                "calibrated_alignment_score": ghost_b_cal,
            },
            "config": cfg_seq.to_dict(),
            "conditions": {
                "untrained": {
                    "target_layer": "latent",
                    "primary_metrics": eval_b_untrained["latent"],
                    "intermediate_metrics": eval_b_untrained["seq_2"],
                    "all_layers": eval_b_untrained,
                },
                "shuffled_null_ghost": {
                    "target_layer": "latent",
                    "genesis_result": res_b_null.to_dict(),
                    "primary_metrics": eval_b_null["latent"],
                    "intermediate_metrics": eval_b_null["seq_2"],
                    "all_layers": eval_b_null,
                },
                "real_ghost_seq_2": {
                    "target_layer": "seq_2",
                    "genesis_result": res_b_real_seq2.to_dict(),
                    "primary_metrics": eval_b_real_seq2["seq_2"],
                    "all_layers": eval_b_real_seq2,
                },
                "real_ghost_latent": {
                    "target_layer": "latent",
                    "genesis_result": res_b_real_lat.to_dict(),
                    "primary_metrics": eval_b_real_lat["latent"],
                    "all_layers": eval_b_real_lat,
                },
            },
        },
        "registry_exports": [
            {
                "entry_id": reg_a_entry.entry_id,
                "weights_path": reg_a_weights.as_posix(),
                "json_path": reg_a_json.as_posix(),
                "roundtrip_ok": bool(reloaded_a == reg_a_entry),
            },
            {
                "entry_id": reg_b_entry.entry_id,
                "weights_path": reg_b_weights.as_posix(),
                "json_path": reg_b_json.as_posix(),
                "roundtrip_ok": bool(reloaded_b == reg_b_entry),
            },
        ],
    }

    # =========================================================================
    # Render 4 PNGs + self-contained HTML report + summary.json
    # =========================================================================
    fig_paths = {
        "01_three_condition_control": plot_three_condition_control(
            summary=summary,
            output_path=out_dir / "01_three_condition_control.png",
        ),
        "02_layer_injection_ablation": plot_layer_injection_ablation(
            summary=summary,
            output_path=out_dir / "02_layer_injection_ablation.png",
        ),
        "03_loss_and_rank_health": plot_loss_and_rank_health(
            summary=summary,
            output_path=out_dir / "03_loss_and_rank_health.png",
        ),
        "04_cross_world_genesis_comparison": plot_cross_world_genesis_comparison(
            lorenz_summary=summary,
            output_path=out_dir / "04_cross_world_genesis_comparison.png",
            pendulum_summary=pendulum_summary,
        ),
    }

    report_path = render_genesis_html_report(
        lorenz_summary=summary,
        figure_paths=fig_paths,
        output_path=out_dir / "report.html",
        pendulum_summary=pendulum_summary,
    )

    summary_path = out_dir / "summary.json"
    summary["artifacts"] = {
        "output_dir": out_dir.as_posix(),
        "registry_dir": registry_dir.as_posix(),
        "figures": {k_name: p.as_posix() for k_name, p in fig_paths.items()},
        "report_path": report_path.as_posix(),
        "summary_path": summary_path.as_posix(),
    }

    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def _print_summary(summary: Mapping[str, Any]) -> None:
    print("=" * 92)
    print(f"Project Ghost M7B — Lorenz 3D Chaos Genesis ({summary['world_id']})")
    sp = summary["split"]
    print(
        f"Split ({sp['sampling']}): teacher_train={sp['teacher_train']['n']} (seed={sp['teacher_train']['seed']}), "
        f"genesis={sp['genesis']['n']} (seed={sp['genesis']['seed']}), "
        f"eval={sp['eval']['n']} (seed={sp['eval']['seed']}) | k={summary['k']}, quick={summary['quick']}"
    )
    print("-" * 92)
    print("[Supervised Teachers on unseen eval_anchors]")
    for bid, info in summary["teachers"].items():
        print(
            f"  {bid:30s} | modality={info['modality']:8s} | "
            f"R2={info['holdout_r2']:.4f} | MSE={info['holdout_mse']:.6f}"
        )

    for exp_title, exp_key, cond_order in (
        (
            "Experiment A: numeric + seq(seq_2) -> vision_cnn",
            "experiment_a_numeric_seq_to_vision_cnn",
            ("untrained", "shuffled_null_ghost", "real_ghost_conv_3", "real_ghost_latent"),
        ),
        (
            "Experiment B: numeric + vision -> history_seq",
            "experiment_b_numeric_vision_to_history_seq",
            ("untrained", "shuffled_null_ghost", "real_ghost_seq_2", "real_ghost_latent"),
        ),
    ):
        exp = summary[exp_key]
        tg = exp["teacher_ghost"]
        print("-" * 92)
        print(
            f"[{exp_title}] teacher_layers={tg['selected_layers']} | "
            f"edges={tg['n_edges']} | teacher_cal={tg['calibrated_alignment_score']:.4f}"
        )
        for c_key in cond_order:
            c = exp["conditions"][c_key]
            m = c["primary_metrics"]
            print(
                f"  {c_key:20s} ({c['target_layer']:6s}) | "
                f"ref_cal={m['ref_ghost_calibrated_alignment']:.4f} | "
                f"gt_cal={m['gt_calibrated_alignment']:.4f} | "
                f"gt_f1={m['gt_f1']:.4f} | "
                f"R2={m['linear_probe_r2']:.4f} | "
                f"MSE={m['linear_probe_mse']:.5f} | "
                f"erank={m['effective_rank']:.2f} | "
                f"collapsed={m['is_collapsed']}"
            )
    print("=" * 92)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run M7B Lorenz 3D Chaos labelless Genesis experiment & 2-world dashboard."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/exp04_lorenz_genesis"),
        help="Directory for 4 PNGs, report.html, and summary.json.",
    )
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=None,
        help="Root directory for body_registry/ (defaults to output-dir parent).",
    )
    parser.add_argument(
        "--pendulum-genesis-summary",
        type=Path,
        default=Path("artifacts/exp03_mini_genesis/summary.json"),
        help="Optional path to exp03 Pendulum Genesis summary.json for 2-world comparison.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a lightweight configuration for fast smoke verification.",
    )
    parser.add_argument("--k", type=int, default=10, help="k-NN neighborhood size.")
    parser.add_argument("--metric", type=str, default="cosine", help="LocalChart distance metric.")
    args = parser.parse_args(argv)

    summary = run_experiment(
        output_dir=args.output_dir,
        artifacts_root=args.artifacts_root,
        pendulum_genesis_summary_path=args.pendulum_genesis_summary,
        quick=args.quick,
        k=args.k,
        metric=args.metric,
    )
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
