"""Phase 2 integrated experiment: Birth of the Lorenz 3D Chaos Ghost & Cross-World Comparison (M6, R6-3).

Usage:
    python experiments/exp02_lorenz_ghost.py --output-dir artifacts/exp02_lorenz
    python experiments/exp02_lorenz_ghost.py --output-dir artifacts/exp02_lorenz --quick
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
    load_body_registry_entry,
    save_body_registry_entry,
)
from ghost.core.types import BodyRegistryEntry, GhostGraph
from ghost.eval import (
    ParetoSweepResult,
    compute_regime_breakdown,
    compute_regime_density_stats,
    run_alignment_probe,
    run_layer_convergence_probe,
    sweep_consensus_pareto,
)
from ghost.viz import (
    plot_cross_world_atlas_comparison,
    plot_layer_convergence_heatmaps,
    plot_lorenz_attractor_ghost_map,
    plot_lorenz_pareto_and_regime_density,
    plot_untrained_vs_trained_alignment,
    render_lorenz_html_report,
)
from ghost.worlds.lorenz import LorenzWorld, normalize_state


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


def _load_optional_pendulum_summary(
    pendulum_summary_path: str | Path | None,
) -> dict[str, Any] | None:
    if pendulum_summary_path is None:
        return None
    p = Path(pendulum_summary_path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def run_experiment(
    *,
    output_dir: str | Path = Path("artifacts/exp02_lorenz"),
    artifacts_root: str | Path | None = None,
    pendulum_summary_path: str | Path | None = Path("artifacts/exp01_pendulum/summary.json"),
    quick: bool = False,
    n_train: int | None = None,
    n_eval: int | None = None,
    train_seed: int = 4001,
    eval_seed: int = 5002,
    horizon_steps: int = 5,
    k: int = 10,
    min_agreement: float = 0.67,
    metric: str = "cosine",
) -> dict[str, Any]:
    """Run the full Phase 2 non-leaking Lorenz 3D Chaos Ghost experiment end-to-end."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art_root = Path(artifacts_root) if artifacts_root is not None else out_dir.parent
    atlases_dir = art_root / "atlases"
    registry_dir = art_root / "body_registry"
    atlases_dir.mkdir(parents=True, exist_ok=True)
    registry_dir.mkdir(parents=True, exist_ok=True)

    if quick:
        n_train_val = 320 if n_train is None else n_train
        n_eval_val = 90 if n_eval is None else n_eval
        epochs_mlp = 30
        epochs_cnn = 24
        epochs_seq = 30
        n_perm_align = 40
        n_perm_layer = 25
    else:
        n_train_val = 1600 if n_train is None else n_train
        n_eval_val = 300 if n_eval is None else n_eval
        epochs_mlp = 80
        epochs_cnn = 60
        epochs_seq = 80
        n_perm_align = 200
        n_perm_layer = 100

    # Strict non-leakage split: train_anchors and eval_anchors are sampled independently.
    world = LorenzWorld()
    train_anchors = world.sample_anchors(n=n_train_val, seed=train_seed)
    eval_anchors = world.sample_anchors(n=n_eval_val, seed=eval_seed)

    train_views = world.render_views(train_anchors)
    train_targets = world.render_targets(train_anchors, horizon_steps=horizon_steps)["next_state"]

    eval_views = world.render_views(eval_anchors)
    eval_targets = world.render_targets(eval_anchors, horizon_steps=horizon_steps)["next_state"]
    eval_gt_chart = world.ground_truth_chart(eval_anchors, k=k)

    # Initialize 3 heterogeneous Bodies for Lorenz 3D chaos.
    bodies = [
        ("numeric", NumericMLPBody(body_id="lorenz_numeric_mlp", input_dim=3, output_dim=3, init_seed=101)),
        (
            "image",
            VisionCNNBody(
                body_id="lorenz_vision_cnn",
                in_channels=2,
                image_size=world.image_size,
                output_dim=3,
                init_seed=202,
            ),
        ),
        (
            "sequence",
            HistorySeqBody(
                body_id="lorenz_history_seq",
                sequence_length=world.sequence_length,
                input_dim=1,
                output_dim=3,
                init_seed=303,
            ),
        ),
    ]

    # Step 1: Untrained latent embeddings, pre-train holdout MSE, and alignment probe on eval_anchors.
    pre_metrics: dict[str, dict[str, float]] = {}
    untrained_latent = {}
    for view_key, body in bodies:
        pre_preds = body.predict(eval_views[view_key])
        pre_metrics[body.body_id] = compute_regression_metrics(eval_targets, pre_preds)
        untrained_latent[body.body_id] = body.extract_embeddings(
            eval_views[view_key], ["latent"]
        )["latent"]

    untrained_report = run_alignment_probe(
        world_id=world.world_id,
        bodies_embeddings=untrained_latent,
        gt_chart=eval_gt_chart,
        k=k,
        metric=metric,
        min_agreement=min_agreement,
        n_permutations=n_perm_align,
        seed=6001,
    )

    # Step 2: Independent supervised training on train_anchors ONLY.
    epoch_map = {
        "numeric": epochs_mlp,
        "image": epochs_cnn,
        "sequence": epochs_seq,
    }
    train_seeds = {
        "numeric": 2101,
        "image": 2202,
        "sequence": 2303,
    }
    holdout_metrics: dict[str, dict[str, float]] = {}
    for view_key, body in bodies:
        t0 = time.perf_counter()
        body.fit(
            train_views[view_key],
            train_targets,
            seed=train_seeds[view_key],
            epochs=epoch_map[view_key],
        )
        train_elapsed = float(time.perf_counter() - t0)
        eval_preds = body.predict(eval_views[view_key])
        post_m = compute_regression_metrics(eval_targets, eval_preds)
        holdout_metrics[body.body_id] = {
            "parameter_count": int(body.parameter_count),
            "train_time_sec": train_elapsed,
            "pre_mse": float(pre_metrics[body.body_id]["mse"]),
            "pre_r2": float(pre_metrics[body.body_id]["r2"]),
            "mse": float(post_m["mse"]),
            "r2": float(post_m["r2"]),
        }

    # Step 3: Trained all-layer embeddings & M4 + M4.5 probes on holdout eval_anchors.
    trained_all_layers = {
        body.body_id: body.extract_embeddings(eval_views[view_key], body.available_layers)
        for view_key, body in bodies
    }
    trained_latent = {
        body_id: layer_map["latent"] for body_id, layer_map in trained_all_layers.items()
    }

    trained_report = run_alignment_probe(
        world_id=world.world_id,
        bodies_embeddings=trained_latent,
        gt_chart=eval_gt_chart,
        k=k,
        metric=metric,
        min_agreement=min_agreement,
        n_permutations=n_perm_align,
        seed=6002,
    )

    layer_report = run_layer_convergence_probe(
        bodies_layer_embeddings=trained_all_layers,
        k=k,
        metric=metric,
        n_permutations=n_perm_layer,
        seed=6003,
    )

    thresholds = np.unique(
        np.concatenate(
            [
                np.linspace(0.02, 1.0, 50, dtype=np.float64),
                np.array([1.0 / 6.0, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.67, 5.0 / 6.0, 1.0]),
            ]
        )
    )
    trained_charts_list = [trained_report.charts[body.body_id] for _, body in bodies]
    pareto_results = _sweep_all_four_modes(trained_charts_list, eval_gt_chart, thresholds)

    eval_regimes = [str(r) for r in eval_anchors.metadata["regime"]]
    regime_breakdown = compute_regime_breakdown(
        ghost=trained_report.consensus.ghost,
        regimes=eval_regimes,
        n_nodes=eval_anchors.n_anchors,
    )

    eval_xyz = np.asarray(eval_anchors.metadata["xyz"], dtype=np.float64)
    eval_true_coords = normalize_state(eval_xyz).astype(np.float64, copy=False)
    regime_density_stats = compute_regime_density_stats(
        eval_true_coords,
        regimes=eval_regimes,
        k=k,
        is_distance_matrix=False,
        metric="euclidean",
    )

    # Step 4: Persist Atlas & BodyRegistry entries and verify JSON round-trip integrity.
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    atlas_id = "lorenz_v1_atlas"
    atlas_path = atlases_dir / f"{atlas_id}.json"
    atlas_payload = _serialize_atlas(
        atlas_id=atlas_id,
        world_id=world.world_id,
        ghost=trained_report.consensus.ghost,
        fingerprint_dict=trained_report.fingerprint.to_dict(),
        metadata={
            "created_at": created_at,
            "quick": quick,
            "n_train": n_train_val,
            "n_eval": n_eval_val,
            "train_seed": train_seed,
            "eval_seed": eval_seed,
            "horizon_steps": horizon_steps,
            "k": k,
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
        raise RuntimeError("Lorenz Atlas JSON round-trip verification failed.")

    registry_entries_dicts: list[dict[str, Any]] = []
    for view_key, body in bodies:
        weights_file = registry_dir / f"{body.body_id}.pt"
        body.export_weights(weights_file)
        entry = BodyRegistryEntry(
            entry_id=f"reg_{world.world_id}_{body.body_id}",
            body_spec=body.spec(),
            atlas_id=atlas_id,
            world_id=world.world_id,
            weights_path=weights_file.as_posix(),
            metrics={
                "holdout_mse": float(holdout_metrics[body.body_id]["mse"]),
                "holdout_r2": float(holdout_metrics[body.body_id]["r2"]),
                "gt_precision": float(trained_report.body_gt_metrics[body.body_id]["precision"]),
                "gt_recall": float(trained_report.body_gt_metrics[body.body_id]["recall"]),
                "gt_f1": float(trained_report.body_gt_metrics[body.body_id]["f1"]),
                "mean_calibrated_alignment": float(trained_report.mean_calibrated_alignment),
            },
            created_at=created_at,
            metadata={
                "train_seed": train_seeds[view_key],
                "epochs": epoch_map[view_key],
                "n_train": n_train_val,
                "n_eval": n_eval_val,
                "horizon_steps": horizon_steps,
            },
        )
        entry_path = registry_dir / f"{body.body_id}.json"
        save_body_registry_entry(entry, entry_path)
        restored_entry = load_body_registry_entry(entry_path)
        if restored_entry != entry:
            raise RuntimeError(f"BodyRegistryEntry round-trip mismatch for {body.body_id}.")
        registry_entries_dicts.append(entry.to_dict())

    # Step 5: Assemble summary dict, render 5 PNGs (incl. cross-world comparison) + report.html + summary.json.
    pendulum_summary = _load_optional_pendulum_summary(pendulum_summary_path)

    summary: dict[str, Any] = {
        "world_id": world.world_id,
        "atlas_id": atlas_id,
        "created_at": created_at,
        "config": {
            "quick": quick,
            "n_train": n_train_val,
            "n_eval": n_eval_val,
            "train_seed": train_seed,
            "eval_seed": eval_seed,
            "horizon_steps": horizon_steps,
            "k": k,
            "metric": metric,
            "min_agreement": min_agreement,
            "n_perm_align": n_perm_align,
            "n_perm_layer": n_perm_layer,
            "epochs": epoch_map,
            "pendulum_summary_loaded": pendulum_summary is not None,
        },
        "holdout_metrics": holdout_metrics,
        "untrained_probe": untrained_report.to_dict(),
        "trained_probe": trained_report.to_dict(),
        "layer_convergence": layer_report.to_dict(),
        "pareto": {key: val.to_dict() for key, val in pareto_results.items()},
        "regime_breakdown": regime_breakdown,
        "regime_density_stats": regime_density_stats,
        "body_registry_entries": registry_entries_dicts,
        "artifacts": {
            "output_dir": out_dir.as_posix(),
            "atlas_path": atlas_path.as_posix(),
            "registry_dir": registry_dir.as_posix(),
        },
    }

    fig_paths = {
        "01_untrained_vs_trained_alignment": plot_untrained_vs_trained_alignment(
            untrained_report,
            trained_report,
            out_dir / "01_untrained_vs_trained_alignment.png",
        ),
        "02_layer_convergence_heatmaps": plot_layer_convergence_heatmaps(
            layer_report,
            out_dir / "02_layer_convergence_heatmaps.png",
        ),
        "03_lorenz_attractor_ghost_map": plot_lorenz_attractor_ghost_map(
            xyz=eval_xyz,
            regimes=eval_regimes,
            ghost=trained_report.consensus.ghost,
            body_charts=trained_report.charts,
            output_path=out_dir / "03_lorenz_attractor_ghost_map.png",
        ),
        "04_pareto_and_regime_density": plot_lorenz_pareto_and_regime_density(
            sweep_results=pareto_results,
            regime_breakdown=regime_breakdown,
            density_stats=regime_density_stats,
            output_path=out_dir / "04_pareto_and_regime_density.png",
            hard_consensus_point=trained_report.ghost_gt_metrics,
        ),
        "05_cross_world_atlas_comparison": plot_cross_world_atlas_comparison(
            lorenz_summary=summary,
            output_path=out_dir / "05_cross_world_atlas_comparison.png",
            pendulum_summary=pendulum_summary,
        ),
    }

    summary["artifacts"]["figures"] = {k_name: p.as_posix() for k_name, p in fig_paths.items()}

    report_path = render_lorenz_html_report(
        summary=summary,
        figure_paths=fig_paths,
        output_path=out_dir / "report.html",
        pendulum_summary=pendulum_summary,
    )
    summary_path = out_dir / "summary.json"
    summary["artifacts"]["summary_path"] = summary_path.as_posix()
    summary["artifacts"]["report_path"] = report_path.as_posix()

    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def _print_summary(
    summary: dict[str, Any],
    pendulum_summary: dict[str, Any] | None = None,
) -> None:
    print("=" * 84)
    print(f"Project Ghost Phase 2 Experiment — {summary['world_id']}")
    cfg = summary["config"]
    print(
        f"Config: n_train={cfg['n_train']} (seed={cfg['train_seed']}), "
        f"n_eval={cfg['n_eval']} (seed={cfg['eval_seed']}), "
        f"horizon={cfg['horizon_steps']}, k={cfg['k']}, metric={cfg['metric']}, "
        f"min_agreement={cfg['min_agreement']}"
    )
    print("-" * 84)
    print("[Holdout Regression Metrics]")
    for bid, hm in summary["holdout_metrics"].items():
        print(
            f"  {bid:20s} | params={int(hm['parameter_count']):6d} | "
            f"time={hm['train_time_sec']:6.2f}s | "
            f"pre_MSE={hm['pre_mse']:.6f} -> post_MSE={hm['mse']:.6f} | R2={hm['r2']:.4f}"
        )

    u_probe = summary["untrained_probe"]
    t_probe = summary["trained_probe"]
    print("-" * 84)
    print("[Untrained vs Trained Pairwise Alignment]")
    for pair_key, tc in t_probe["pairwise_calibrations"].items():
        uc = u_probe["pairwise_calibrations"][pair_key]
        u_cka = u_probe["pairwise_linear_cka"][pair_key]
        t_cka = t_probe["pairwise_linear_cka"][pair_key]
        print(
            f"  {pair_key:42s} | "
            f"CKA: {u_cka:.3f}->{t_cka:.3f} | "
            f"Raw: {uc['raw_score']:.3f}->{tc['raw_score']:.3f} | "
            f"Cal: {uc['calibrated_score']:.3f}->{tc['calibrated_score']:.3f} (p={tc['p_value']:.4f})"
        )
    print(
        f"  Mean Calibrated Alignment: {u_probe['mean_calibrated_alignment']:.4f} -> "
        f"{t_probe['mean_calibrated_alignment']:.4f}"
    )
    print(
        f"  Ghost Undirected Edges:    {u_probe['fingerprint']['n_edges']} -> "
        f"{t_probe['fingerprint']['n_edges']}"
    )

    print("-" * 84)
    print("[Layer-by-Layer Depth-Calibrated T_max]")
    for pair_key, linfo in summary["layer_convergence"]["pairs"].items():
        bp = linfo["best_layer_pair"]
        print(
            f"  {pair_key:42s} | best=({bp[0]}, {bp[1]}) | "
            f"raw_max={linfo['raw_max']:.4f} | T_max={linfo['calibrated_t_max']:.4f} | "
            f"p={linfo['p_value']:.4f}"
        )

    print("-" * 84)
    print("[Ground-Truth Purity: Single Bodies vs Hard Ghost vs Soft Pareto Best F1]")
    for bid, gtm in t_probe["body_gt_metrics"].items():
        print(
            f"  SINGLE {bid:26s} | P={gtm['precision']:.4f} | R={gtm['recall']:.4f} | "
            f"F1={gtm['f1']:.4f} | edges={int(gtm['n_edges'])}"
        )
    gg = t_probe["ghost_gt_metrics"]
    print(
        f"  HARD   {'CONSENSUS_GHOST':26s} | P={gg['precision']:.4f} | R={gg['recall']:.4f} | "
        f"F1={gg['f1']:.4f} | edges={int(gg['n_edges'])}"
    )
    for key, sw in summary["pareto"].items():
        bp = sw["best_f1_point"]
        print(
            f"  SOFT   {key:26s} | tau={bp['threshold']:.4f} | P={bp['precision']:.4f} | "
            f"R={bp['recall']:.4f} | F1={bp['f1']:.4f} | edges={int(bp['n_edges'])}"
        )

    print("-" * 84)
    print("[3-Regime Local Density r_bar_k & Ghost Consensus Breakdown]")
    rb = summary["regime_breakdown"]
    ds = summary["regime_density_stats"]
    for r_label in ("left_wing", "transition", "right_wing"):
        if r_label not in rb:
            continue
        r_stat = rb[r_label]
        d_stat = ds[r_label]
        print(
            f"  {r_label:12s} | n={int(r_stat['n_nodes']):3d} | "
            f"r_bar_k={d_stat['mean_knn_distance']:.4f} (med={d_stat['median_knn_distance']:.4f}) | "
            f"mean_deg={r_stat['mean_degree']:.3f} | "
            f"mean_w={r_stat['mean_agreement_weight']:.4f} | "
            f"isolated={r_stat['isolated_node_ratio']:.3f}"
        )

    fp = t_probe["fingerprint"]
    print("-" * 84)
    print("[Lorenz GhostFingerprint]")
    print(
        f"  nodes={fp['n_nodes']}, undirected_edges={fp['n_edges']}, "
        f"density={fp['density']:.4f}, mean_deg={fp['mean_degree']:.3f}+/-{fp['std_degree']:.3f}, "
        f"clustering={fp['mean_clustering_coeff']:.4f}, "
        f"components={fp['n_connected_components']} (largest={fp['largest_component_ratio']:.3f})"
    )
    l_spec = ", ".join(f"{v:.4f}" for v in fp["laplacian_spectrum"])
    print(f"  laplacian_spectrum=[{l_spec}]")

    if pendulum_summary is not None and pendulum_summary.get("trained_probe"):
        p_fp = pendulum_summary["trained_probe"]["fingerprint"]
        p_spec = ", ".join(f"{v:.4f}" for v in p_fp["laplacian_spectrum"])
        print("-" * 84)
        print("[Cross-World Comparison: Pendulum vs Lorenz]")
        print(
            f"  Pendulum: clustering={p_fp['mean_clustering_coeff']:.4f}, "
            f"largest_comp={p_fp['largest_component_ratio']:.3f}, "
            f"cal_align={pendulum_summary['trained_probe']['mean_calibrated_alignment']:.4f}, "
            f"spectrum=[{p_spec}]"
        )
        print(
            f"  Lorenz:   clustering={fp['mean_clustering_coeff']:.4f}, "
            f"largest_comp={fp['largest_component_ratio']:.3f}, "
            f"cal_align={t_probe['mean_calibrated_alignment']:.4f}, "
            f"spectrum=[{l_spec}]"
        )
    print("=" * 84)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Project Ghost Phase 2 Lorenz 3D Chaos Observatory Experiment."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/exp02_lorenz"),
        help="Directory to write 5 PNGs, report.html, and summary.json.",
    )
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=None,
        help="Root directory for atlases/ and body_registry/ (defaults to output-dir parent).",
    )
    parser.add_argument(
        "--pendulum-summary",
        type=Path,
        default=Path("artifacts/exp01_pendulum/summary.json"),
        help="Path to exp01 Pendulum summary.json for cross-world comparison.",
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

    summary = run_experiment(
        output_dir=args.output_dir,
        artifacts_root=args.artifacts_root,
        pendulum_summary_path=args.pendulum_summary,
        quick=args.quick,
        k=args.k,
        min_agreement=args.min_agreement,
    )
    pendulum_summary = _load_optional_pendulum_summary(args.pendulum_summary)
    _print_summary(summary, pendulum_summary=pendulum_summary)


if __name__ == "__main__":
    main()
