"""M6.5 Cross-World Instrument Upgrade Benchmark (R6.5-3).

Evaluates three domain-agnostic, zero-GT-leakage instrument upgrades across TWO worlds
on strictly independent holdout anchors:
  1. PendulumWorld (uniform phase-space holdout baseline)
  2. LorenzWorld (natural invariant measure holdout)

2x2 Ablation per world:
  - Condition 1: Final layer fixed ("latent") x Equal weights (M4/M6 baseline)
  - Condition 2: Unsupervised best-layer selection x Equal weights
  - Condition 3: Unsupervised best-layer selection x Calibration-weighted soft consensus

Also computes LCC non-zero normalized Laplacian spectra (lambda_2 .. lambda_9) and
Fiedler values (lambda_2) for both Hard Ghost and Max-F1 Soft Ghost in both worlds.

Usage:
    python experiments/exp02b_instrument_upgrade.py --output-dir artifacts/exp02b_instrument_upgrade
    python experiments/exp02b_instrument_upgrade.py --output-dir artifacts/exp02b_instrument_upgrade --quick
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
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
    HistorySeqBody,
    NumericMLPBody,
    VisionCNNBody,
    compute_regression_metrics,
)
from ghost.core.consensus import extract_consensus_ghost
from ghost.core.knn import build_local_chart
from ghost.core.types import GhostGraph, LocalChart
from ghost.eval import (
    ParetoSweepResult,
    compute_ghost_fingerprint,
    compute_soft_consensus_matrix,
    evaluate_ghost_against_ground_truth,
    select_best_ghost_layers,
    sweep_consensus_pareto,
)
from ghost.viz import (
    plot_layer_selection_ablation,
    plot_lcc_nonzero_spectrum_comparison,
    render_upgrade_html_report,
)
from ghost.worlds.lorenz import LorenzWorld
from ghost.worlds.pendulum import PendulumWorld


def _sweep_all_four_modes(
    charts: Sequence[LocalChart],
    gt_chart: LocalChart,
    thresholds: np.ndarray,
    body_weights: Sequence[float] | None = None,
) -> dict[str, ParetoSweepResult]:
    results: dict[str, ParetoSweepResult] = {}
    for mode in ("mean_weight", "agreement_ratio"):
        for symmetrize in ("mutual_min", "union_mean"):
            key = f"{mode}__{symmetrize}"
            results[key] = sweep_consensus_pareto(
                charts=charts,
                gt_chart=gt_chart,
                thresholds=thresholds,
                mode=mode,
                symmetrize=symmetrize,
                body_weights=body_weights,
            )
    return results


def _pick_best_soft_mode(
    pareto_results: dict[str, ParetoSweepResult],
) -> tuple[str, ParetoSweepResult]:
    return max(
        pareto_results.items(),
        key=lambda kv: (
            kv[1].best_f1_point.f1,
            kv[1].best_f1_point.precision,
            -kv[1].best_f1_point.threshold,
        ),
    )


def _score_matrix_to_ghost(
    *,
    world_id: str,
    anchor_ids: np.ndarray,
    source_ids: tuple[str, ...],
    score_matrix: np.ndarray,
    threshold: float,
    calibrated_alignment_score: float,
    null_baseline_mean: float = 0.0,
    null_baseline_std: float = 0.0,
) -> GhostGraph | None:
    """Materialize a thresholded soft-consensus matrix as a valid frozen ``GhostGraph``."""
    positive = score_matrix > 0.0
    if threshold <= 0.0:
        keep = positive.copy()
    else:
        keep = (score_matrix >= threshold) & positive
    np.fill_diagonal(keep, False)
    src_idx, dst_idx = np.nonzero(keep)
    if src_idx.size == 0:
        return None
    adjacency_indices = np.column_stack((src_idx, dst_idx)).astype(np.int64)
    edge_weights = score_matrix[src_idx, dst_idx].astype(np.float64)
    return GhostGraph(
        world_id=world_id,
        anchor_ids=anchor_ids,
        source_ids=source_ids,
        adjacency_indices=adjacency_indices,
        edge_weights=edge_weights,
        null_baseline_mean=float(null_baseline_mean),
        null_baseline_std=float(null_baseline_std),
        calibrated_alignment_score=float(calibrated_alignment_score),
    )


def _evaluate_world(
    *,
    label: str,
    sampling: str,
    world: Any,
    train_anchors: Any,
    eval_anchors: Any,
    horizon_steps: int,
    bodies: list[tuple[str, Any]],
    epoch_map: dict[str, int],
    train_seeds: dict[str, int],
    k: int,
    metric: str,
    min_agreement: float,
    n_perm_select: int,
    n_perm_align: int,
    seed_offset: int,
) -> dict[str, Any]:
    """Train 3 Bodies on train_anchors only, then run M6.5 ablation & LCC spectrum on holdout."""
    train_views = world.render_views(train_anchors)
    train_targets = world.render_targets(train_anchors, horizon_steps=horizon_steps)["next_state"]

    eval_views = world.render_views(eval_anchors)
    eval_targets = world.render_targets(eval_anchors, horizon_steps=horizon_steps)["next_state"]
    eval_gt_chart = world.ground_truth_chart(eval_anchors, k=k)

    # 1. Independent supervised training on train_anchors ONLY.
    holdout_metrics: dict[str, dict[str, float]] = {}
    for view_key, body in bodies:
        t0 = time.perf_counter()
        body.fit(
            train_views[view_key],
            train_targets,
            seed=train_seeds[view_key],
            epochs=epoch_map[view_key],
        )
        elapsed = float(time.perf_counter() - t0)
        preds = body.predict(eval_views[view_key])
        m = compute_regression_metrics(eval_targets, preds)
        holdout_metrics[body.body_id] = {
            "parameter_count": int(body.parameter_count),
            "train_time_sec": elapsed,
            "mse": float(m["mse"]),
            "r2": float(m["r2"]),
        }

    # 2. Extract all available layers on holdout eval_anchors and build per-layer LocalCharts.
    body_ids = [body.body_id for _, body in bodies]
    bodies_layer_charts: dict[str, dict[str, LocalChart]] = {}
    for view_key, body in bodies:
        layer_bundles = body.extract_embeddings(eval_views[view_key], body.available_layers)
        bodies_layer_charts[body.body_id] = {
            lname: build_local_chart(bundle, k=k, metric=metric, mutual_only=False)
            for lname, bundle in layer_bundles.items()
        }

    # 3. Unsupervised best-layer selection (strictly zero GT leakage).
    layer_selection = select_best_ghost_layers(
        bodies_layer_charts=bodies_layer_charts,
        n_permutations=n_perm_select,
        seed=seed_offset + 10,
        mode="jaccard",
    )

    final_layers = layer_selection.baseline_final_layers
    selected_layers = layer_selection.selected_layers
    final_charts = [bodies_layer_charts[bid][final_layers[bid]] for bid in body_ids]
    best_charts = [bodies_layer_charts[bid][selected_layers[bid]] for bid in body_ids]

    equal_weights = {bid: 1.0 / float(len(body_ids)) for bid in body_ids}
    reliability_weights = dict(layer_selection.body_reliability_weights)
    reliability_weight_seq = [reliability_weights[bid] for bid in body_ids]

    thresholds = np.unique(
        np.concatenate(
            [
                np.linspace(0.02, 1.0, 50, dtype=np.float64),
                np.array([1.0 / 6.0, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.67, 5.0 / 6.0, 1.0]),
            ]
        )
    )

    # --- Condition 1: Final layer fixed ("latent") x Equal weights ---
    consensus_final = extract_consensus_ghost(
        world_id=world.world_id,
        charts=final_charts,
        min_agreement=min_agreement,
        mutual=True,
        n_permutations=n_perm_align,
        seed=seed_offset + 20,
        mode="jaccard",
    )
    hard_gt_final = evaluate_ghost_against_ground_truth(consensus_final.ghost, eval_gt_chart)
    pareto_final = _sweep_all_four_modes(final_charts, eval_gt_chart, thresholds, body_weights=None)
    best_mode_final, best_sweep_final = _pick_best_soft_mode(pareto_final)

    # --- Condition 2: Unsupervised best layer x Equal weights ---
    consensus_best = extract_consensus_ghost(
        world_id=world.world_id,
        charts=best_charts,
        min_agreement=min_agreement,
        mutual=True,
        n_permutations=n_perm_align,
        seed=seed_offset + 30,
        mode="jaccard",
    )
    hard_gt_best = evaluate_ghost_against_ground_truth(consensus_best.ghost, eval_gt_chart)
    pareto_best_eq = _sweep_all_four_modes(best_charts, eval_gt_chart, thresholds, body_weights=None)
    best_mode_eq, best_sweep_eq = _pick_best_soft_mode(pareto_best_eq)

    # --- Condition 3: Unsupervised best layer x Calibration-weighted soft consensus ---
    pareto_best_wt = _sweep_all_four_modes(
        best_charts,
        eval_gt_chart,
        thresholds,
        body_weights=reliability_weight_seq,
    )
    best_mode_wt, best_sweep_wt = _pick_best_soft_mode(pareto_best_wt)

    # Weighted hard-threshold Ghost at min_agreement (agreement_ratio + mutual_min).
    wt_hard_mat, anchor_ids = compute_soft_consensus_matrix(
        charts=best_charts,
        mode="agreement_ratio",
        symmetrize="mutual_min",
        body_weights=reliability_weight_seq,
    )
    null_means = [c.null_mean for c in consensus_best.pairwise_calibrations.values()]
    null_stds = [c.null_std for c in consensus_best.pairwise_calibrations.values()]
    wt_hard_ghost = _score_matrix_to_ghost(
        world_id=world.world_id,
        anchor_ids=anchor_ids,
        source_ids=tuple(ch.source_id for ch in best_charts),
        score_matrix=wt_hard_mat,
        threshold=min_agreement,
        calibrated_alignment_score=consensus_best.mean_calibrated_alignment,
        null_baseline_mean=float(np.mean(null_means)),
        null_baseline_std=float(np.mean(null_stds)),
    )
    hard_gt_wt = evaluate_ghost_against_ground_truth(wt_hard_ghost, eval_gt_chart)

    # --- LCC Non-Zero Laplacian Spectra (Hard Ghost & Max-F1 Soft Ghost) ---
    soft_best_mat, _ = compute_soft_consensus_matrix(
        charts=best_charts,
        mode=best_sweep_wt.mode,
        symmetrize=best_sweep_wt.symmetrize,
        body_weights=reliability_weight_seq,
    )
    soft_best_ghost = _score_matrix_to_ghost(
        world_id=world.world_id,
        anchor_ids=anchor_ids,
        source_ids=tuple(ch.source_id for ch in best_charts),
        score_matrix=soft_best_mat,
        threshold=best_sweep_wt.best_f1_point.threshold,
        calibrated_alignment_score=consensus_best.mean_calibrated_alignment,
        null_baseline_mean=float(np.mean(null_means)),
        null_baseline_std=float(np.mean(null_stds)),
    )

    fp_hard_final = compute_ghost_fingerprint(consensus_final.ghost, n_eigenvalues=8)
    fp_hard_best = compute_ghost_fingerprint(consensus_best.ghost, n_eigenvalues=8)
    fp_soft_best = compute_ghost_fingerprint(soft_best_ghost, n_eigenvalues=8)

    return {
        "label": label,
        "world_id": world.world_id,
        "sampling": sampling,
        "holdout_metrics": holdout_metrics,
        "layer_selection": layer_selection.to_dict(),
        "ablation": {
            "final_equal": {
                "label": "Final Layer (latent) + Equal Weights",
                "layers": dict(final_layers),
                "body_weights": equal_weights,
                "calibrated_alignment": float(consensus_final.mean_calibrated_alignment),
                "hard_ghost": hard_gt_final,
                "soft_best_mode": best_mode_final,
                "soft_best": best_sweep_final.best_f1_point.to_dict(),
                "pareto": {key: val.to_dict() for key, val in pareto_final.items()},
            },
            "best_layer_equal": {
                "label": "Unsupervised Best Layer + Equal Weights",
                "layers": dict(selected_layers),
                "body_weights": equal_weights,
                "calibrated_alignment": float(consensus_best.mean_calibrated_alignment),
                "hard_ghost": hard_gt_best,
                "soft_best_mode": best_mode_eq,
                "soft_best": best_sweep_eq.best_f1_point.to_dict(),
                "pareto": {key: val.to_dict() for key, val in pareto_best_eq.items()},
            },
            "best_layer_weighted": {
                "label": "Unsupervised Best Layer + Calibration-Weighted",
                "layers": dict(selected_layers),
                "body_weights": reliability_weights,
                "calibrated_alignment": float(consensus_best.mean_calibrated_alignment),
                "hard_ghost": hard_gt_wt,
                "soft_best_mode": best_mode_wt,
                "soft_best": best_sweep_wt.best_f1_point.to_dict(),
                "pareto": {key: val.to_dict() for key, val in pareto_best_wt.items()},
            },
        },
        "lcc_spectra": {
            "hard_ghost": fp_hard_best.to_dict(),
            "hard_ghost_baseline": fp_hard_final.to_dict(),
            "soft_best_f1_ghost": fp_soft_best.to_dict(),
        },
    }


def run_instrument_upgrade(
    *,
    output_dir: str | Path = Path("artifacts/exp02b_instrument_upgrade"),
    quick: bool = False,
    k: int = 10,
    min_agreement: float = 0.67,
    metric: str = "cosine",
) -> dict[str, Any]:
    """Run the full M6.5 cross-world instrument upgrade benchmark end-to-end."""
    out_dir = Path(output_dir)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    if quick:
        pend_n_train, pend_n_eval = 240, 80
        lor_n_train, lor_n_eval = 240, 80
        epochs_mlp, epochs_cnn, epochs_seq = 20, 16, 20
        n_perm_select, n_perm_align = 20, 30
    else:
        pend_n_train, pend_n_eval = 1200, 300
        lor_n_train, lor_n_eval = 1600, 300
        epochs_mlp, epochs_cnn, epochs_seq = 80, 60, 80
        n_perm_select, n_perm_align = 100, 200

    epoch_map = {
        "numeric": epochs_mlp,
        "image": epochs_cnn,
        "sequence": epochs_seq,
    }

    # --- World 1: PendulumWorld (uniform sampling holdout baseline) ---
    pend_world = PendulumWorld()
    pend_train_seed, pend_eval_seed = 1001, 3003
    pend_train_anchors = pend_world.sample_anchors(n=pend_n_train, seed=pend_train_seed)
    pend_eval_anchors = pend_world.sample_uniform_anchors(n=pend_n_eval, seed=pend_eval_seed)
    pend_bodies = [
        ("numeric", NumericMLPBody(body_id="body_numeric_mlp", init_seed=101)),
        ("image", VisionCNNBody(body_id="body_vision_cnn", init_seed=202)),
        ("sequence", HistorySeqBody(body_id="body_history_seq", init_seed=303)),
    ]
    pend_summary = _evaluate_world(
        label="Pendulum (Uniform)",
        sampling="uniform",
        world=pend_world,
        train_anchors=pend_train_anchors,
        eval_anchors=pend_eval_anchors,
        horizon_steps=1,
        bodies=pend_bodies,
        epoch_map=epoch_map,
        train_seeds={"numeric": 1101, "image": 1202, "sequence": 1303},
        k=k,
        metric=metric,
        min_agreement=min_agreement,
        n_perm_select=n_perm_select,
        n_perm_align=n_perm_align,
        seed_offset=7000,
    )

    # --- World 2: LorenzWorld (natural invariant measure holdout) ---
    lor_world = LorenzWorld()
    lor_train_seed, lor_eval_seed = 4001, 5002
    lor_train_anchors = lor_world.sample_anchors(n=lor_n_train, seed=lor_train_seed)
    lor_eval_anchors = lor_world.sample_anchors(n=lor_n_eval, seed=lor_eval_seed)
    lor_bodies = [
        ("numeric", NumericMLPBody(body_id="lorenz_numeric_mlp", input_dim=3, output_dim=3, init_seed=101)),
        (
            "image",
            VisionCNNBody(
                body_id="lorenz_vision_cnn",
                in_channels=2,
                image_size=lor_world.image_size,
                output_dim=3,
                init_seed=202,
            ),
        ),
        (
            "sequence",
            HistorySeqBody(
                body_id="lorenz_history_seq",
                sequence_length=lor_world.sequence_length,
                input_dim=1,
                output_dim=3,
                init_seed=303,
            ),
        ),
    ]
    lor_summary = _evaluate_world(
        label="Lorenz (Chaos)",
        sampling="invariant_measure",
        world=lor_world,
        train_anchors=lor_train_anchors,
        eval_anchors=lor_eval_anchors,
        horizon_steps=5,
        bodies=lor_bodies,
        epoch_map=epoch_map,
        train_seeds={"numeric": 2101, "image": 2202, "sequence": 2303},
        k=k,
        metric=metric,
        min_agreement=min_agreement,
        n_perm_select=n_perm_select,
        n_perm_align=n_perm_align,
        seed_offset=8000,
    )

    worlds_summary = {
        "pendulum_uniform": pend_summary,
        "lorenz_chaos": lor_summary,
    }

    fig1_path = plot_layer_selection_ablation(
        worlds_summary=worlds_summary,
        output_path=figures_dir / "01_layer_selection_ablation.png",
    )
    fig2_path = plot_lcc_nonzero_spectrum_comparison(
        worlds_summary=worlds_summary,
        output_path=figures_dir / "02_lcc_nonzero_spectrum_comparison.png",
    )
    fig_paths = {
        "01_layer_selection_ablation": fig1_path,
        "02_lcc_nonzero_spectrum_comparison": fig2_path,
    }

    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary: dict[str, Any] = {
        "created_at": created_at,
        "config": {
            "quick": quick,
            "k": k,
            "metric": metric,
            "min_agreement": min_agreement,
            "pendulum": {
                "world_id": pend_world.world_id,
                "sampling": "uniform",
                "n_train": pend_n_train,
                "n_eval": pend_n_eval,
                "train_seed": pend_train_seed,
                "eval_seed": pend_eval_seed,
                "horizon_steps": 1,
                "epochs": epoch_map,
                "n_perm_select": n_perm_select,
                "n_perm_align": n_perm_align,
            },
            "lorenz": {
                "world_id": lor_world.world_id,
                "sampling": "invariant_measure",
                "n_train": lor_n_train,
                "n_eval": lor_n_eval,
                "train_seed": lor_train_seed,
                "eval_seed": lor_eval_seed,
                "horizon_steps": 5,
                "epochs": epoch_map,
                "n_perm_select": n_perm_select,
                "n_perm_align": n_perm_align,
            },
        },
        "worlds": worlds_summary,
        "artifacts": {
            "output_dir": out_dir.as_posix(),
            "figures": {name: p.as_posix() for name, p in fig_paths.items()},
        },
    }

    summary_path = out_dir / "summary_upgrade.json"
    report_path = render_upgrade_html_report(
        summary=summary,
        figure_paths=fig_paths,
        output_path=out_dir / "report_upgrade.html",
    )
    summary["artifacts"]["summary_path"] = summary_path.as_posix()
    summary["artifacts"]["report_path"] = report_path.as_posix()

    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def _print_summary(summary: dict[str, Any]) -> None:
    print("=" * 90)
    print("Project Ghost M6.5 Instrument Upgrade Benchmark (Pendulum Uniform vs Lorenz Chaos)")
    cfg = summary["config"]
    print(
        f"Config: quick={cfg['quick']}, k={cfg['k']}, metric={cfg['metric']}, "
        f"min_agreement={cfg['min_agreement']}"
    )
    for w_key, w_data in summary["worlds"].items():
        print("-" * 90)
        print(f"[{w_data['label']} | world_id={w_data['world_id']} | sampling={w_data['sampling']}]")
        ls = w_data["layer_selection"]
        print(f"  Unsupervised Selected Layers: {ls['selected_layers']}")
        print(f"  Body Reliability Weights:     {ls['body_reliability_weights']}")
        print(
            f"  Selection Calibrated Align:   "
            f"{ls['baseline_mean_calibrated_alignment']:.4f} -> "
            f"{ls['mean_calibrated_alignment']:.4f} (gain={ls['alignment_gain']:+.4f})"
        )
        for cond_key in ("final_equal", "best_layer_equal", "best_layer_weighted"):
            cond = w_data["ablation"][cond_key]
            sb = cond["soft_best"]
            hg = cond["hard_ghost"]
            print(
                f"  {cond_key:20s} | cal_align={cond['calibrated_alignment']:.4f} | "
                f"SOFT(P={sb['precision']:.4f}, R={sb['recall']:.4f}, F1={sb['f1']:.4f}, "
                f"mode={cond['soft_best_mode']}@{sb['threshold']:.3f}) | "
                f"HARD(P={hg['precision']:.4f}, R={hg['recall']:.4f}, F1={hg['f1']:.4f}, E={int(hg['n_edges'])})"
            )
        for g_key in ("hard_ghost", "soft_best_f1_ghost"):
            fp = w_data["lcc_spectra"][g_key]
            spec_str = ", ".join(f"{v:.4f}" for v in fp["lcc_nonzero_laplacian_spectrum"])
            print(
                f"  LCC {g_key:18s} | lcc={fp['lcc_n_nodes']}/{fp['n_nodes']} "
                f"(E={fp['lcc_n_edges']}, comp={fp['n_connected_components']}) | "
                f"Fiedler={fp['lcc_fiedler_value']:.5f} | spec=[{spec_str}]"
            )
    print("=" * 90)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Project Ghost M6.5 Cross-World Instrument Upgrade Benchmark."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/exp02b_instrument_upgrade"),
        help="Directory to write figures/, report_upgrade.html, and summary_upgrade.json.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast lightweight verification configuration.",
    )
    parser.add_argument("--k", type=int, default=10, help="k-NN neighborhood size.")
    parser.add_argument(
        "--min-agreement",
        type=float,
        default=0.67,
        help="Minimum consensus agreement ratio for hard Ghost edges.",
    )
    args = parser.parse_args(argv)

    summary = run_instrument_upgrade(
        output_dir=args.output_dir,
        quick=args.quick,
        k=args.k,
        min_agreement=args.min_agreement,
    )
    _print_summary(summary)


if __name__ == "__main__":
    main()
