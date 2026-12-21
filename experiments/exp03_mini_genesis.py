"""M7A Mini-Genesis experiment: labelless Leave-One-Body-Out inverse projection (R7A-3).

Strictly non-leaking 3-way uniform anchor split on PendulumWorld:
  - teacher_train_anchors: supervised training of teachers ONLY
  - genesis_anchors: Leave-One-Body-Out Ghost extraction + labelless sculpting + ridge probe fit
  - eval_anchors: completely isolated unseen holdout evaluation

Usage:
    python experiments/exp03_mini_genesis.py --output-dir artifacts/exp03_mini_genesis
    python experiments/exp03_mini_genesis.py --output-dir artifacts/exp03_mini_genesis --quick
"""

from __future__ import annotations

import argparse
import json
import sys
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
from ghost.core.types import BodyRegistryEntry, GhostGraph, LocalChart, ObservationView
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
from ghost.worlds.pendulum import PendulumWorld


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
    """Evaluate every exposed layer of ``body`` on unseen ``eval_anchors``."""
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

        # Build LocalChart on unseen eval_anchors. Guard against zero-norm collapse.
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
    genesis_views: dict[str, ObservationView],
    eval_views: dict[str, ObservationView],
    k: int,
    metric: str,
    n_perm_select: int,
    n_perm_consensus: int,
    seed: int,
) -> tuple[GhostGraph, dict[str, str], list[LocalChart], float]:
    """Extract a Leave-One-Body-Out 2-teacher consensus GhostGraph on ``genesis_anchors``."""
    genesis_layer_charts: dict[str, dict[str, LocalChart]] = {}
    for view_key, body in teachers:
        layers = list(body.spec().layer_dims.keys())
        embs = body.extract_embeddings(genesis_views[view_key], layers)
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

    # Also build teacher reference charts on eval_anchors at the same selected layers (evaluation only).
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
    output_dir: str | Path = Path("artifacts/exp03_mini_genesis"),
    artifacts_root: str | Path | None = None,
    quick: bool = False,
    k: int = 10,
    metric: str = "cosine",
) -> dict[str, Any]:
    """Run the full M7A Leave-One-Body-Out 3-condition & layer-injection experiment."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art_root = Path(artifacts_root) if artifacts_root is not None else out_dir.parent
    registry_dir = art_root / "body_registry"
    registry_dir.mkdir(parents=True, exist_ok=True)

    if quick:
        n_teacher_train = 500
        n_genesis = 150
        n_eval = 100
        teacher_epochs = {"numeric": 40, "image": 45, "sequence": 40}
        genesis_epochs_mlp = 160
        genesis_epochs_cnn = 150
        n_perm_select = 30
        n_perm_consensus = 40
        n_perm_eval = 40
    else:
        n_teacher_train = 1200
        n_genesis = 300
        n_eval = 240
        teacher_epochs = {"numeric": 80, "image": 60, "sequence": 80}
        genesis_epochs_mlp = 260
        genesis_epochs_cnn = 220
        n_perm_select = 80
        n_perm_consensus = 150
        n_perm_eval = 150

    world = PendulumWorld()

    # Strict non-leaking 3-way split using uniform anchors (M4.5 density-bias mitigation).
    teacher_train_anchors = world.sample_uniform_anchors(n=n_teacher_train, seed=6001)
    genesis_anchors = world.sample_uniform_anchors(n=n_genesis, seed=6002)
    eval_anchors = world.sample_uniform_anchors(n=n_eval, seed=6003)

    teacher_train_views = world.render_views(teacher_train_anchors)
    teacher_train_targets = world.render_targets(teacher_train_anchors, horizon_steps=1)["next_state"]

    genesis_views = world.render_views(genesis_anchors)
    genesis_targets = world.render_targets(genesis_anchors, horizon_steps=1)["next_state"]

    eval_views = world.render_views(eval_anchors)
    eval_targets = world.render_targets(eval_anchors, horizon_steps=1)["next_state"]
    eval_gt_chart = world.ground_truth_chart(eval_anchors, k=k)

    # Step 1: Train 3 heterogeneous teacher bodies independently on teacher_train_anchors ONLY.
    teacher_numeric = NumericMLPBody(body_id="teacher_numeric_mlp", init_seed=6101)
    teacher_vision = VisionCNNBody(body_id="teacher_vision_cnn", init_seed=6202)
    teacher_seq = HistorySeqBody(body_id="teacher_history_seq", init_seed=6303)

    teachers_all: list[tuple[str, BaseBody, int]] = [
        ("numeric", teacher_numeric, 6111),
        ("image", teacher_vision, 6222),
        ("sequence", teacher_seq, 6333),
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
    # Experiment A: vision + seq -> numeric_mlp (3-condition + layer_2 vs latent)
    # =========================================================================
    ghost_a, sel_layers_a, ref_eval_charts_a, ghost_a_cal = _extract_lobo_teacher_ghost(
        world_id=world.world_id,
        teachers=[("image", teacher_vision), ("sequence", teacher_seq)],
        genesis_views=genesis_views,
        eval_views=eval_views,
        k=k,
        metric=metric,
        n_perm_select=n_perm_select,
        n_perm_consensus=n_perm_consensus,
        seed=7001,
    )
    null_ghost_a = make_shuffled_null_ghost(ghost_a, seed=7901)

    cfg_mlp = GenesisConfig(
        epochs=genesis_epochs_mlp,
        lr=5e-3,
        weight_decay=1e-3,
        temperature=0.10,
        var_weight=1.0,
        var_target=0.5,
        cov_weight=0.04,
        grad_clip_norm=5.0,
        seed=7501,
    )

    # Identical initial weights (init_seed=7101) across all 4 conditions.
    body_a_untrained = NumericMLPBody(body_id="genesis_numeric_untrained", init_seed=7101)
    body_a_null = NumericMLPBody(body_id="genesis_numeric_shuffled_null", init_seed=7101)
    body_a_real_l2 = NumericMLPBody(body_id="genesis_pendulum_numeric_mlp", init_seed=7101)
    body_a_real_lat = NumericMLPBody(body_id="genesis_numeric_real_latent", init_seed=7101)

    res_a_null = sculpt_body_from_ghost(
        body_a_null, genesis_views["numeric"], null_ghost_a, "layer_2", cfg_mlp
    )
    res_a_real_l2 = sculpt_body_from_ghost(
        body_a_real_l2, genesis_views["numeric"], ghost_a, "layer_2", cfg_mlp
    )
    res_a_real_lat = sculpt_body_from_ghost(
        body_a_real_lat, genesis_views["numeric"], ghost_a, "latent", cfg_mlp
    )

    eval_a_untrained = _evaluate_body_all_layers(
        body=body_a_untrained,
        genesis_view=genesis_views["numeric"],
        genesis_targets=genesis_targets,
        eval_view=eval_views["numeric"],
        eval_targets=eval_targets,
        eval_gt_chart=eval_gt_chart,
        ref_teacher_eval_charts=ref_eval_charts_a,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed=8101,
    )
    eval_a_null = _evaluate_body_all_layers(
        body=body_a_null,
        genesis_view=genesis_views["numeric"],
        genesis_targets=genesis_targets,
        eval_view=eval_views["numeric"],
        eval_targets=eval_targets,
        eval_gt_chart=eval_gt_chart,
        ref_teacher_eval_charts=ref_eval_charts_a,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed=8102,
    )
    eval_a_real_l2 = _evaluate_body_all_layers(
        body=body_a_real_l2,
        genesis_view=genesis_views["numeric"],
        genesis_targets=genesis_targets,
        eval_view=eval_views["numeric"],
        eval_targets=eval_targets,
        eval_gt_chart=eval_gt_chart,
        ref_teacher_eval_charts=ref_eval_charts_a,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed=8103,
    )
    eval_a_real_lat = _evaluate_body_all_layers(
        body=body_a_real_lat,
        genesis_view=genesis_views["numeric"],
        genesis_targets=genesis_targets,
        eval_view=eval_views["numeric"],
        eval_targets=eval_targets,
        eval_gt_chart=eval_gt_chart,
        ref_teacher_eval_charts=ref_eval_charts_a,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed=8104,
    )

    # =========================================================================
    # Experiment B: numeric + seq -> vision_cnn (3-condition control)
    # =========================================================================
    ghost_b, sel_layers_b, ref_eval_charts_b, ghost_b_cal = _extract_lobo_teacher_ghost(
        world_id=world.world_id,
        teachers=[("numeric", teacher_numeric), ("sequence", teacher_seq)],
        genesis_views=genesis_views,
        eval_views=eval_views,
        k=k,
        metric=metric,
        n_perm_select=n_perm_select,
        n_perm_consensus=n_perm_consensus,
        seed=7002,
    )
    null_ghost_b = make_shuffled_null_ghost(ghost_b, seed=7902)

    cfg_cnn = GenesisConfig(
        epochs=genesis_epochs_cnn,
        lr=3e-3,
        weight_decay=1e-3,
        temperature=0.10,
        var_weight=1.0,
        var_target=0.5,
        cov_weight=0.04,
        grad_clip_norm=5.0,
        seed=7502,
    )

    body_b_untrained = VisionCNNBody(body_id="genesis_vision_untrained", init_seed=7202)
    body_b_null = VisionCNNBody(body_id="genesis_vision_shuffled_null", init_seed=7202)
    body_b_real = VisionCNNBody(body_id="genesis_pendulum_vision_cnn", init_seed=7202)

    res_b_null = sculpt_body_from_ghost(
        body_b_null, genesis_views["image"], null_ghost_b, "latent", cfg_cnn
    )
    res_b_real = sculpt_body_from_ghost(
        body_b_real, genesis_views["image"], ghost_b, "latent", cfg_cnn
    )

    eval_b_untrained = _evaluate_body_all_layers(
        body=body_b_untrained,
        genesis_view=genesis_views["image"],
        genesis_targets=genesis_targets,
        eval_view=eval_views["image"],
        eval_targets=eval_targets,
        eval_gt_chart=eval_gt_chart,
        ref_teacher_eval_charts=ref_eval_charts_b,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed=8201,
    )
    eval_b_null = _evaluate_body_all_layers(
        body=body_b_null,
        genesis_view=genesis_views["image"],
        genesis_targets=genesis_targets,
        eval_view=eval_views["image"],
        eval_targets=eval_targets,
        eval_gt_chart=eval_gt_chart,
        ref_teacher_eval_charts=ref_eval_charts_b,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed=8202,
    )
    eval_b_real = _evaluate_body_all_layers(
        body=body_b_real,
        genesis_view=genesis_views["image"],
        genesis_targets=genesis_targets,
        eval_view=eval_views["image"],
        eval_targets=eval_targets,
        eval_gt_chart=eval_gt_chart,
        ref_teacher_eval_charts=ref_eval_charts_b,
        k=k,
        metric=metric,
        n_perm_eval=n_perm_eval,
        seed=8203,
    )

    # =========================================================================
    # Export 2 real_ghost sculpted bodies to artifacts/body_registry/
    # =========================================================================
    reg_a_weights, reg_a_json, reg_a_entry = export_genesis_entry(
        body=body_a_real_l2,
        result=res_a_real_l2,
        atlas_id="pendulum_lobo_vision_seq_atlas",
        weights_path=registry_dir / "genesis_pendulum_numeric_mlp.pt",
        entry_json_path=registry_dir / "genesis_pendulum_numeric_mlp.json",
        metrics={
            "eval_gt_calibrated_alignment": eval_a_real_l2["layer_2"]["gt_calibrated_alignment"],
            "eval_gt_f1": eval_a_real_l2["layer_2"]["gt_f1"],
            "eval_ref_ghost_calibrated_alignment": eval_a_real_l2["layer_2"]["ref_ghost_calibrated_alignment"],
            "eval_linear_probe_r2": eval_a_real_l2["layer_2"]["linear_probe_r2"],
            "eval_linear_probe_mse": eval_a_real_l2["layer_2"]["linear_probe_mse"],
            "eval_effective_rank": eval_a_real_l2["layer_2"]["effective_rank"],
        },
        genesis_mode="real_ghost_lobo",
        extra_metadata={"teacher_selected_layers": sel_layers_a},
    )
    reloaded_a = load_body_registry_entry(reg_a_json)
    if reloaded_a != reg_a_entry:
        raise RuntimeError("Reloaded genesis_pendulum_numeric_mlp.json failed round-trip check.")

    reg_b_weights, reg_b_json, reg_b_entry = export_genesis_entry(
        body=body_b_real,
        result=res_b_real,
        atlas_id="pendulum_lobo_numeric_seq_atlas",
        weights_path=registry_dir / "genesis_pendulum_vision_cnn.pt",
        entry_json_path=registry_dir / "genesis_pendulum_vision_cnn.json",
        metrics={
            "eval_gt_calibrated_alignment": eval_b_real["latent"]["gt_calibrated_alignment"],
            "eval_gt_f1": eval_b_real["latent"]["gt_f1"],
            "eval_ref_ghost_calibrated_alignment": eval_b_real["latent"]["ref_ghost_calibrated_alignment"],
            "eval_linear_probe_r2": eval_b_real["latent"]["linear_probe_r2"],
            "eval_linear_probe_mse": eval_b_real["latent"]["linear_probe_mse"],
            "eval_effective_rank": eval_b_real["latent"]["effective_rank"],
        },
        genesis_mode="real_ghost_lobo",
        extra_metadata={"teacher_selected_layers": sel_layers_b},
    )
    reloaded_b = load_body_registry_entry(reg_b_json)
    if reloaded_b != reg_b_entry:
        raise RuntimeError("Reloaded genesis_pendulum_vision_cnn.json failed round-trip check.")

    summary: dict[str, Any] = {
        "experiment": "exp03_mini_genesis",
        "world_id": world.world_id,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quick": bool(quick),
        "split": {
            "sampling": "sample_uniform_anchors",
            "teacher_train": {"n": n_teacher_train, "seed": 6001},
            "genesis": {"n": n_genesis, "seed": 6002},
            "eval": {"n": n_eval, "seed": 6003},
        },
        "k": int(k),
        "metric": metric,
        "teachers": teacher_specs,
        "experiment_a_vision_seq_to_numeric_mlp": {
            "teacher_ghost": {
                "source_ids": list(ghost_a.source_ids),
                "selected_layers": sel_layers_a,
                "n_anchors": ghost_a.n_anchors,
                "n_edges": ghost_a.n_edges,
                "calibrated_alignment_score": ghost_a_cal,
            },
            "config": cfg_mlp.to_dict(),
            "conditions": {
                "untrained": {
                    "target_layer": "layer_2",
                    "primary_metrics": eval_a_untrained["layer_2"],
                    "latent_metrics": eval_a_untrained["latent"],
                    "all_layers": eval_a_untrained,
                },
                "shuffled_null_ghost": {
                    "target_layer": "layer_2",
                    "genesis_result": res_a_null.to_dict(),
                    "primary_metrics": eval_a_null["layer_2"],
                    "all_layers": eval_a_null,
                },
                "real_ghost_layer_2": {
                    "target_layer": "layer_2",
                    "genesis_result": res_a_real_l2.to_dict(),
                    "primary_metrics": eval_a_real_l2["layer_2"],
                    "all_layers": eval_a_real_l2,
                },
                "real_ghost_latent": {
                    "target_layer": "latent",
                    "genesis_result": res_a_real_lat.to_dict(),
                    "primary_metrics": eval_a_real_lat["latent"],
                    "all_layers": eval_a_real_lat,
                },
            },
        },
        "experiment_b_numeric_seq_to_vision_cnn": {
            "teacher_ghost": {
                "source_ids": list(ghost_b.source_ids),
                "selected_layers": sel_layers_b,
                "n_anchors": ghost_b.n_anchors,
                "n_edges": ghost_b.n_edges,
                "calibrated_alignment_score": ghost_b_cal,
            },
            "config": cfg_cnn.to_dict(),
            "conditions": {
                "untrained": {
                    "target_layer": "latent",
                    "primary_metrics": eval_b_untrained["latent"],
                    "all_layers": eval_b_untrained,
                },
                "shuffled_null_ghost": {
                    "target_layer": "latent",
                    "genesis_result": res_b_null.to_dict(),
                    "primary_metrics": eval_b_null["latent"],
                    "all_layers": eval_b_null,
                },
                "real_ghost": {
                    "target_layer": "latent",
                    "genesis_result": res_b_real.to_dict(),
                    "primary_metrics": eval_b_real["latent"],
                    "all_layers": eval_b_real,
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

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run M7A mini-genesis Leave-One-Body-Out 3-condition control experiment."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/exp03_mini_genesis"),
        help="Directory for summary.json output.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a lightweight configuration for fast smoke verification.",
    )
    args = parser.parse_args(argv)
    summary = run_experiment(output_dir=args.output_dir, quick=args.quick)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
