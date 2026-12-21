"""Phase 1 integrated experiment: Birth of the Pendulum Ghost across 3 heterogeneous Bodies (M4, R4-5).

Usage:
    python experiments/exp01_pendulum_ghost.py --output-dir artifacts/exp01_pendulum
    python experiments/exp01_pendulum_ghost.py --output-dir artifacts/exp01_pendulum --quick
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
    load_body_registry_entry,
    save_body_registry_entry,
)
from ghost.core.types import BodyRegistryEntry, GhostGraph
from ghost.eval import (
    compute_regime_breakdown,
    run_alignment_probe,
    run_layer_convergence_probe,
)
from ghost.viz import (
    plot_layer_convergence_heatmaps,
    plot_phase_space_ghost_map,
    plot_purity_and_regime_breakdown,
    plot_untrained_vs_trained_alignment,
    render_html_report,
)
from ghost.worlds.pendulum import PendulumWorld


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


def run_experiment(
    *,
    output_dir: str | Path = Path("artifacts/exp01_pendulum"),
    artifacts_root: str | Path | None = None,
    quick: bool = False,
    n_train: int | None = None,
    n_eval: int | None = None,
    train_seed: int = 1001,
    eval_seed: int = 2002,
    k: int = 10,
    min_agreement: float = 0.67,
    metric: str = "cosine",
) -> dict[str, Any]:
    """Run the full Phase 1 non-leaking pendulum Ghost experiment end-to-end."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art_root = Path(artifacts_root) if artifacts_root is not None else out_dir.parent
    atlases_dir = art_root / "atlases"
    registry_dir = art_root / "body_registry"
    atlases_dir.mkdir(parents=True, exist_ok=True)
    registry_dir.mkdir(parents=True, exist_ok=True)

    if quick:
        n_train_val = 300 if n_train is None else n_train
        n_eval_val = 90 if n_eval is None else n_eval
        epochs_mlp = 30
        epochs_cnn = 24
        epochs_seq = 30
        n_perm_align = 50
        n_perm_layer = 30
    else:
        n_train_val = 1200 if n_train is None else n_train
        n_eval_val = 240 if n_eval is None else n_eval
        epochs_mlp = 80
        epochs_cnn = 60
        epochs_seq = 80
        n_perm_align = 200
        n_perm_layer = 100

    # Strict non-leakage split: train_anchors and eval_anchors are sampled independently.
    world = PendulumWorld()
    train_anchors = world.sample_anchors(n=n_train_val, seed=train_seed)
    eval_anchors = world.sample_anchors(n=n_eval_val, seed=eval_seed)

    train_views = world.render_views(train_anchors)
    train_targets = world.render_targets(train_anchors, horizon_steps=1)["next_state"]

    eval_views = world.render_views(eval_anchors)
    eval_targets = world.render_targets(eval_anchors, horizon_steps=1)["next_state"]
    eval_gt_chart = world.ground_truth_chart(eval_anchors, k=k)

    # Initialize 3 heterogeneous Bodies.
    bodies = [
        ("numeric", NumericMLPBody(body_id="body_numeric_mlp", init_seed=101)),
        ("image", VisionCNNBody(body_id="body_vision_cnn", init_seed=202)),
        ("sequence", HistorySeqBody(body_id="body_history_seq", init_seed=303)),
    ]

    # Step 1: Untrained latent embeddings & alignment probe on holdout eval_anchors.
    untrained_latent = {
        body.body_id: body.extract_embeddings(eval_views[view_key], ["latent"])["latent"]
        for view_key, body in bodies
    }
    untrained_report = run_alignment_probe(
        world_id=world.world_id,
        bodies_embeddings=untrained_latent,
        gt_chart=eval_gt_chart,
        k=k,
        metric=metric,
        min_agreement=min_agreement,
        n_permutations=n_perm_align,
        seed=4001,
    )

    # Step 2: Independent supervised training on train_anchors ONLY.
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
    holdout_metrics: dict[str, dict[str, float]] = {}
    for view_key, body in bodies:
        body.fit(
            train_views[view_key],
            train_targets,
            seed=train_seeds[view_key],
            epochs=epoch_map[view_key],
        )
        eval_preds = body.predict(eval_views[view_key])
        holdout_metrics[body.body_id] = compute_regression_metrics(
            eval_targets, eval_preds
        )

    # Step 3: Trained all-layer embeddings & probes on holdout eval_anchors.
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
        seed=4002,
    )

    layer_report = run_layer_convergence_probe(
        bodies_layer_embeddings=trained_all_layers,
        k=k,
        metric=metric,
        n_permutations=n_perm_layer,
        seed=4003,
    )

    eval_regimes = [str(r) for r in eval_anchors.metadata["regime"]]
    regime_breakdown = compute_regime_breakdown(
        ghost=trained_report.consensus.ghost,
        regimes=eval_regimes,
        n_nodes=eval_anchors.n_anchors,
    )

    # Step 4: Persist Atlas & BodyRegistry entries and verify JSON round-trip integrity.
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    atlas_id = "pendulum_v1_atlas"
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
        raise RuntimeError("Atlas JSON round-trip verification failed.")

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
            },
        )
        entry_path = registry_dir / f"{body.body_id}.json"
        save_body_registry_entry(entry, entry_path)
        restored_entry = load_body_registry_entry(entry_path)
        if restored_entry != entry:
            raise RuntimeError(f"BodyRegistryEntry round-trip mismatch for {body.body_id}.")
        registry_entries_dicts.append(entry.to_dict())

    # Step 5: Render 4 static PNG figures + self-contained HTML report + summary.json.
    theta_eval = np.asarray(eval_anchors.metadata["theta"], dtype=np.float64)
    omega_eval = np.asarray(eval_anchors.metadata["omega"], dtype=np.float64)
    phase_coords = np.column_stack((theta_eval, omega_eval))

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
        "03_phase_space_ghost_map": plot_phase_space_ghost_map(
            coords_2d=phase_coords,
            regimes=eval_regimes,
            ghost=trained_report.consensus.ghost,
            body_charts=trained_report.charts,
            output_path=out_dir / "03_phase_space_ghost_map.png",
            axis_labels=(r"$\theta$ (rad)", r"$\omega$ (rad/s)"),
            title="Pendulum Phase Space Ghost Topology Map",
            wrap_x_threshold=float(np.pi),
        ),
        "04_purity_and_regime_breakdown": plot_purity_and_regime_breakdown(
            trained_report,
            regime_breakdown,
            out_dir / "04_purity_and_regime_breakdown.png",
        ),
    }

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
            "k": k,
            "metric": metric,
            "min_agreement": min_agreement,
            "n_perm_align": n_perm_align,
            "n_perm_layer": n_perm_layer,
            "epochs": epoch_map,
        },
        "holdout_metrics": holdout_metrics,
        "untrained_probe": untrained_report.to_dict(),
        "trained_probe": trained_report.to_dict(),
        "layer_convergence": layer_report.to_dict(),
        "regime_breakdown": regime_breakdown,
        "body_registry_entries": registry_entries_dicts,
        "artifacts": {
            "output_dir": out_dir.as_posix(),
            "atlas_path": atlas_path.as_posix(),
            "registry_dir": registry_dir.as_posix(),
            "figures": {k_name: p.as_posix() for k_name, p in fig_paths.items()},
        },
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    report_path = render_html_report(
        summary=summary,
        figure_paths=fig_paths,
        output_path=out_dir / "report.html",
    )
    summary["artifacts"]["summary_path"] = summary_path.as_posix()
    summary["artifacts"]["report_path"] = report_path.as_posix()
    return summary


def _print_summary(summary: dict[str, Any]) -> None:
    print("=" * 78)
    print(f"Project Ghost Phase 1 Experiment — {summary['world_id']}")
    cfg = summary["config"]
    print(
        f"Config: n_train={cfg['n_train']} (seed={cfg['train_seed']}), "
        f"n_eval={cfg['n_eval']} (seed={cfg['eval_seed']}), "
        f"k={cfg['k']}, metric={cfg['metric']}, min_agreement={cfg['min_agreement']}"
    )
    print("-" * 78)
    print("[Holdout Regression Metrics]")
    for bid, hm in summary["holdout_metrics"].items():
        print(f"  {bid:20s} | MSE={hm['mse']:.6f} | R2={hm['r2']:.4f}")

    u_probe = summary["untrained_probe"]
    t_probe = summary["trained_probe"]
    print("-" * 78)
    print("[Untrained vs Trained Pairwise Alignment]")
    for pair_key, tc in t_probe["pairwise_calibrations"].items():
        uc = u_probe["pairwise_calibrations"][pair_key]
        u_cka = u_probe["pairwise_linear_cka"][pair_key]
        t_cka = t_probe["pairwise_linear_cka"][pair_key]
        print(
            f"  {pair_key:38s} | "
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

    print("-" * 78)
    print("[Layer-by-Layer Depth-Calibrated T_max]")
    for pair_key, linfo in summary["layer_convergence"]["pairs"].items():
        bp = linfo["best_layer_pair"]
        print(
            f"  {pair_key:38s} | best=({bp[0]}, {bp[1]}) | "
            f"raw_max={linfo['raw_max']:.4f} | T_max={linfo['calibrated_t_max']:.4f} | "
            f"p={linfo['p_value']:.4f}"
        )

    print("-" * 78)
    print("[Ground-Truth Neighborhood Purity]")
    for bid, gtm in t_probe["body_gt_metrics"].items():
        print(
            f"  {bid:20s} | P={gtm['precision']:.4f} | R={gtm['recall']:.4f} | "
            f"F1={gtm['f1']:.4f} | edges={gtm['n_edges']}"
        )
    gg = t_probe["ghost_gt_metrics"]
    print(
        f"  {'CONSENSUS_GHOST':20s} | P={gg['precision']:.4f} | R={gg['recall']:.4f} | "
        f"F1={gg['f1']:.4f} | edges={gg['n_edges']}"
    )

    print("-" * 78)
    print("[Regime Breakdown]")
    for r_label, stats in sorted(summary["regime_breakdown"].items()):
        print(
            f"  {r_label:12s} | n={stats['n_nodes']:3d} | "
            f"mean_deg={stats['mean_degree']:.3f} | "
            f"mean_w={stats['mean_agreement_weight']:.3f} | "
            f"isolated={stats['isolated_node_ratio']:.3f}"
        )

    fp = t_probe["fingerprint"]
    print("-" * 78)
    print("[GhostFingerprint]")
    print(
        f"  nodes={fp['n_nodes']}, undirected_edges={fp['n_edges']}, "
        f"density={fp['density']:.4f}, mean_deg={fp['mean_degree']:.3f}+/-{fp['std_degree']:.3f}, "
        f"clustering={fp['mean_clustering_coeff']:.4f}, "
        f"components={fp['n_connected_components']} (largest={fp['largest_component_ratio']:.3f})"
    )
    spec_str = ", ".join(f"{v:.4f}" for v in fp["laplacian_spectrum"])
    print(f"  laplacian_spectrum=[{spec_str}]")
    print("=" * 78)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Project Ghost Phase 1 Pendulum Observatory Experiment."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/exp01_pendulum"),
        help="Directory to write PNGs, report.html, and summary.json.",
    )
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=None,
        help="Root directory for atlases/ and body_registry/ (defaults to output-dir parent).",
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
        help="Minimum consensus agreement ratio for Ghost edges.",
    )
    args = parser.parse_args(argv)

    summary = run_experiment(
        output_dir=args.output_dir,
        artifacts_root=args.artifacts_root,
        quick=args.quick,
        k=args.k,
        min_agreement=args.min_agreement,
    )
    _print_summary(summary)


if __name__ == "__main__":
    main()
