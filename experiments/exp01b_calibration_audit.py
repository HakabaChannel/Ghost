"""M4.5 Instrument Calibration Audit: Soft Consensus Pareto Curves & Separatrix Density Control.

Answers two research review questions with zero data leakage:
1. Does soft-weighted consensus (mean_weight / agreement_ratio x mutual_min / union_mean)
   yield a Precision-Recall Pareto operating point that surpasses single Bodies?
2. Does high Ghost degree on the separatrix persist under uniform phase-space sampling,
   or is it driven by stratified sampling density bias?

Usage:
    python experiments/exp01b_calibration_audit.py --output-dir artifacts/exp01b_calibration
    python experiments/exp01b_calibration_audit.py --output-dir artifacts/exp01b_calibration --quick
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
    HistorySeqBody,
    NumericMLPBody,
    VisionCNNBody,
    compute_regression_metrics,
)
from ghost.core.knn import build_local_chart
from ghost.eval import (
    ParetoSweepResult,
    compute_regime_breakdown,
    compute_regime_density_stats,
    run_alignment_probe,
    sweep_consensus_pareto,
)
from ghost.viz import (
    plot_consensus_pareto_pr_curve,
    plot_separatrix_density_control,
    render_calibration_html_report,
)
from ghost.worlds.pendulum import PendulumWorld


def _phase_space_cylindrical_coords(world: PendulumWorld, anchors: Any) -> np.ndarray:
    """Exact cylindrical phase-space coordinates used by PendulumWorld.ground_truth_chart."""
    theta = np.asarray(anchors.metadata["theta"], dtype=np.float64)
    omega = np.asarray(anchors.metadata["omega"], dtype=np.float64)
    return np.stack(
        [np.sin(theta), np.cos(theta), omega / world.omega_scale], axis=1
    ).astype(np.float64, copy=False)


def _sweep_all_four_modes(
    charts: list[Any],
    gt_chart: Any,
    thresholds: np.ndarray,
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
            )
    return results


def run_calibration_audit(
    *,
    output_dir: str | Path = Path("artifacts/exp01b_calibration"),
    quick: bool = False,
    n_train: int | None = None,
    n_eval_stratified: int | None = None,
    n_eval_uniform: int | None = None,
    train_seed: int = 1001,
    eval_stratified_seed: int = 2002,
    eval_uniform_seed: int = 3003,
    k: int = 10,
    min_agreement: float = 0.67,
    metric: str = "cosine",
) -> dict[str, Any]:
    """Run the full M4.5 non-leaking calibration audit end-to-end."""
    out_dir = Path(output_dir)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    if quick:
        n_train_val = 300 if n_train is None else n_train
        n_eval_strat_val = 90 if n_eval_stratified is None else n_eval_stratified
        n_eval_unif_val = 120 if n_eval_uniform is None else n_eval_uniform
        epochs_mlp = 30
        epochs_cnn = 24
        epochs_seq = 30
        n_perm_align = 40
    else:
        n_train_val = 1200 if n_train is None else n_train
        n_eval_strat_val = 240 if n_eval_stratified is None else n_eval_stratified
        n_eval_unif_val = 360 if n_eval_uniform is None else n_eval_uniform
        epochs_mlp = 80
        epochs_cnn = 60
        epochs_seq = 80
        n_perm_align = 200

    world = PendulumWorld()

    # Strict non-leakage split: train_anchors is completely separate from both eval sets.
    train_anchors = world.sample_anchors(n=n_train_val, seed=train_seed)
    eval_stratified = world.sample_anchors(n=n_eval_strat_val, seed=eval_stratified_seed)
    eval_uniform = world.sample_uniform_anchors(n=n_eval_unif_val, seed=eval_uniform_seed)

    train_views = world.render_views(train_anchors)
    train_targets = world.render_targets(train_anchors, horizon_steps=1)["next_state"]

    # Train 3 heterogeneous Bodies on train_anchors ONLY (same hyperparameters as exp01).
    bodies = [
        ("numeric", NumericMLPBody(body_id="body_numeric_mlp", init_seed=101)),
        ("image", VisionCNNBody(body_id="body_vision_cnn", init_seed=202)),
        ("sequence", HistorySeqBody(body_id="body_history_seq", init_seed=303)),
    ]
    epoch_map = {
        "numeric": epochs_mlp,
        "image": epochs_cnn,
        "sequence": epochs_seq,
    }
    train_seeds = {
        "numeric": 1101,
        "image": 1202,
        "sequence": 1303,
    }
    for view_key, body in bodies:
        body.fit(
            train_views[view_key],
            train_targets,
            seed=train_seeds[view_key],
            epochs=epoch_map[view_key],
        )

    # Evaluate the exact same trained 3 Bodies on BOTH holdout sets.
    thresholds = np.unique(
        np.concatenate(
            [
                np.linspace(0.02, 1.0, 50, dtype=np.float64),
                np.array([1.0 / 6.0, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.67, 5.0 / 6.0, 1.0]),
            ]
        )
    )

    def _evaluate_condition(anchors: Any, probe_seed: int) -> dict[str, Any]:
        views = world.render_views(anchors)
        targets = world.render_targets(anchors, horizon_steps=1)["next_state"]
        gt_chart = world.ground_truth_chart(anchors, k=k)

        reg_metrics: dict[str, dict[str, float]] = {}
        latent_map: dict[str, Any] = {}
        charts: list[Any] = []
        for view_key, body in bodies:
            preds = body.predict(views[view_key])
            reg_metrics[body.body_id] = compute_regression_metrics(targets, preds)
            emb = body.extract_embeddings(views[view_key], ["latent"])["latent"]
            latent_map[body.body_id] = emb
            charts.append(build_local_chart(emb, k=k, metric=metric, mutual_only=False))

        probe = run_alignment_probe(
            world_id=world.world_id,
            bodies_embeddings=latent_map,
            gt_chart=gt_chart,
            k=k,
            metric=metric,
            min_agreement=min_agreement,
            n_permutations=n_perm_align,
            seed=probe_seed,
        )
        regimes = [str(r) for r in anchors.metadata["regime"]]
        regime_breakdown = compute_regime_breakdown(
            ghost=probe.consensus.ghost,
            regimes=regimes,
            n_nodes=anchors.n_anchors,
        )
        true_coords = _phase_space_cylindrical_coords(world, anchors)
        density_stats = compute_regime_density_stats(
            true_coords,
            regimes=regimes,
            k=k,
            is_distance_matrix=False,
            metric="euclidean",
        )
        pareto_results = _sweep_all_four_modes(charts, gt_chart, thresholds)
        return {
            "holdout_metrics": reg_metrics,
            "probe": probe,
            "regime_breakdown": regime_breakdown,
            "density_stats": density_stats,
            "pareto": pareto_results,
        }

    strat_res = _evaluate_condition(eval_stratified, probe_seed=5001)
    unif_res = _evaluate_condition(eval_uniform, probe_seed=5002)

    # Render the 2 required calibration figures.
    fig1_path = plot_consensus_pareto_pr_curve(
        sweep_results=strat_res["pareto"],
        output_path=figures_dir / "01_consensus_pareto_pr_curve.png",
        hard_consensus_point=strat_res["probe"].ghost_gt_metrics,
        title="M4.5 Soft Consensus Precision-Recall Pareto Curves (Stratified Holdout)",
    )
    fig2_path = plot_separatrix_density_control(
        stratified_regime_breakdown=strat_res["regime_breakdown"],
        uniform_regime_breakdown=unif_res["regime_breakdown"],
        stratified_density_stats=strat_res["density_stats"],
        uniform_density_stats=unif_res["density_stats"],
        output_path=figures_dir / "02_separatrix_density_control.png",
        title=(
            f"M4.5 Separatrix Density Control "
            f"(Stratified n={n_eval_strat_val} vs Uniform n={n_eval_unif_val})"
        ),
    )

    fig_paths = {
        "01_consensus_pareto_pr_curve": fig1_path,
        "02_separatrix_density_control": fig2_path,
    }

    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary: dict[str, Any] = {
        "world_id": world.world_id,
        "created_at": created_at,
        "config": {
            "quick": quick,
            "n_train": n_train_val,
            "n_eval_stratified": n_eval_strat_val,
            "n_eval_uniform": n_eval_unif_val,
            "train_seed": train_seed,
            "eval_stratified_seed": eval_stratified_seed,
            "eval_uniform_seed": eval_uniform_seed,
            "k": k,
            "metric": metric,
            "min_agreement": min_agreement,
            "n_perm_align": n_perm_align,
            "epochs": epoch_map,
            "uniform_omega_max": float(eval_uniform.metadata["omega_max"]),
        },
        "holdout_metrics": {
            "stratified": strat_res["holdout_metrics"],
            "uniform": unif_res["holdout_metrics"],
        },
        "stratified_probe": strat_res["probe"].to_dict(),
        "uniform_probe": unif_res["probe"].to_dict(),
        "pareto_stratified": {
            key: val.to_dict() for key, val in strat_res["pareto"].items()
        },
        "pareto_uniform": {
            key: val.to_dict() for key, val in unif_res["pareto"].items()
        },
        "density_control": {
            "stratified": {
                "n_eval": n_eval_strat_val,
                "regime_breakdown": strat_res["regime_breakdown"],
                "density_stats": strat_res["density_stats"],
            },
            "uniform": {
                "n_eval": n_eval_unif_val,
                "regime_breakdown": unif_res["regime_breakdown"],
                "density_stats": unif_res["density_stats"],
            },
        },
        "artifacts": {
            "output_dir": out_dir.as_posix(),
            "figures": {name: p.as_posix() for name, p in fig_paths.items()},
        },
    }

    summary_path = out_dir / "summary_calibration.json"
    report_path = render_calibration_html_report(
        summary=summary,
        figure_paths=fig_paths,
        output_path=out_dir / "report_calibration.html",
    )
    summary["artifacts"]["summary_path"] = summary_path.as_posix()
    summary["artifacts"]["report_path"] = report_path.as_posix()

    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def _print_summary(summary: dict[str, Any]) -> None:
    cfg = summary["config"]
    print("=" * 84)
    print(f"Project Ghost M4.5 Calibration Audit — {summary['world_id']}")
    print(
        f"Config: n_train={cfg['n_train']} (seed={cfg['train_seed']}), "
        f"n_eval_strat={cfg['n_eval_stratified']} (seed={cfg['eval_stratified_seed']}), "
        f"n_eval_unif={cfg['n_eval_uniform']} (seed={cfg['eval_uniform_seed']}, "
        f"omega_max={cfg['uniform_omega_max']:.3f}), k={cfg['k']}, metric={cfg['metric']}"
    )
    print("-" * 84)
    print("[Q1: Soft Consensus PR Pareto Curves vs Single Bodies (Stratified Holdout)]")
    pareto_s = summary["pareto_stratified"]
    first_sw = next(iter(pareto_s.values()))
    for bid, bm in first_sw["body_metrics"].items():
        print(
            f"  SINGLE {bid:22s} | P={bm['precision']:.4f} | R={bm['recall']:.4f} | "
            f"F1={bm['f1']:.4f} | edges={int(bm['n_edges'])}"
        )
    hgt = summary["stratified_probe"]["ghost_gt_metrics"]
    print(
        f"  HARD   {'M4_CONSENSUS_GHOST':22s} | P={hgt['precision']:.4f} | R={hgt['recall']:.4f} | "
        f"F1={hgt['f1']:.4f} | edges={int(hgt['n_edges'])} (tau={cfg['min_agreement']:.2f})"
    )
    for key, sw in pareto_s.items():
        bp = sw["best_f1_point"]
        print(
            f"  SOFT   {key:28s} | tau={bp['threshold']:.4f} | P={bp['precision']:.4f} | "
            f"R={bp['recall']:.4f} | F1={bp['f1']:.4f} | edges={int(bp['n_edges'])}"
        )

    print("-" * 84)
    print("[Q2: Separatrix Density Control (Stratified vs Uniform)]")
    for cond in ("stratified", "uniform"):
        block = summary["density_control"][cond]
        print(f"  -- Condition: {cond.upper()} (n={block['n_eval']}) --")
        rb = block["regime_breakdown"]
        ds = block["density_stats"]
        for regime in sorted(rb.keys()):
            r = rb[regime]
            d = ds[regime]
            print(
                f"    {regime:12s} | n={int(r['n_nodes']):3d} | "
                f"r_bar_k={d['mean_knn_distance']:.4f} (med={d['median_knn_distance']:.4f}) | "
                f"mean_deg={r['mean_degree']:.3f} | "
                f"mean_w={r['mean_agreement_weight']:.4f} | "
                f"isolated={r['isolated_node_ratio']:.3f}"
            )
    print("=" * 84)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Project Ghost M4.5 Calibration Audit."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/exp01b_calibration"),
        help="Directory to write figures/, report_calibration.html, and summary_calibration.json.",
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
        help="Minimum consensus agreement ratio for hard Ghost comparison.",
    )
    parser.add_argument(
        "--n-uniform",
        type=int,
        default=None,
        help="Optional override for number of uniform holdout anchors.",
    )
    args = parser.parse_args(argv)

    summary = run_calibration_audit(
        output_dir=args.output_dir,
        quick=args.quick,
        k=args.k,
        min_agreement=args.min_agreement,
        n_eval_uniform=args.n_uniform,
    )
    _print_summary(summary)


if __name__ == "__main__":
    main()
