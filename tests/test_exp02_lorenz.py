"""Verification tests for M6 HistorySeqBody generalization, Lorenz viewer, and exp02 (R6-4)."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ghost.bodies import HistorySeqBody, compute_mse, load_body_registry_entry
from ghost.core.types import ObservationView
from ghost.viz import (
    plot_cross_world_atlas_comparison,
    render_lorenz_html_report,
)
from ghost.worlds.lorenz import LorenzWorld
from ghost.worlds.pendulum import PendulumWorld

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_exp02_module():
    exp_path = _REPO_ROOT / "experiments" / "exp02_lorenz_ghost.py"
    spec = importlib.util.spec_from_file_location("exp02_lorenz_ghost", exp_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. HistorySeqBody 1D (N, H, 1) generalization & 2D backward compatibility
# ---------------------------------------------------------------------------


def test_history_seq_body_1d_and_2d_backward_compat() -> None:
    """R6-4 (1): HistorySeqBody trains, predicts, and extracts layers for (N, H, 1) and (N, H, 2)."""
    # 1D Takens sequence view from LorenzWorld
    lorenz = LorenzWorld(sequence_length=16)
    tr_anchors = lorenz.sample_anchors(n=120, seed=11)
    ev_anchors = lorenz.sample_anchors(n=40, seed=22)

    tr_seq = lorenz.render_views(tr_anchors)["sequence"]
    ev_seq = lorenz.render_views(ev_anchors)["sequence"]
    tr_targets = lorenz.render_targets(tr_anchors, horizon_steps=5)["next_state"]
    ev_targets = lorenz.render_targets(ev_anchors, horizon_steps=5)["next_state"]

    assert tr_seq.data.shape == (120, 16, 1)
    assert ev_seq.data.shape == (40, 16, 1)

    body_1d = HistorySeqBody(
        body_id="lorenz_history_seq",
        sequence_length=16,
        input_dim=1,
        output_dim=3,
        init_seed=7,
    )
    spec_1d = body_1d.spec()
    assert spec_1d.input_shape == (16, 1)
    assert spec_1d.hyperparams["input_features"] == 1

    pre_mse = compute_mse(ev_targets, body_1d.predict(ev_seq))
    body_1d.fit(tr_seq, tr_targets, seed=42, epochs=25, batch_size=32)
    post_preds = body_1d.predict(ev_seq)
    post_mse = compute_mse(ev_targets, post_preds)
    assert post_preds.shape == (40, 3)
    assert bool(np.all(np.isfinite(post_preds)))
    assert post_mse < pre_mse

    bundles = body_1d.extract_embeddings(ev_seq, body_1d.available_layers)
    assert set(bundles.keys()) == {"seq_1", "seq_2", "latent"}
    for layer_name, bundle in bundles.items():
        assert bundle.embeddings.shape == (40, spec_1d.layer_dims[layer_name])
        assert bool(np.all(np.isfinite(bundle.embeddings)))

    # 2D default backward compatibility on PendulumWorld (N, 8, 2)
    pendulum = PendulumWorld(sequence_length=8)
    p_anchors = pendulum.sample_anchors(n=30, seed=5)
    p_seq = pendulum.render_views(p_anchors)["sequence"]
    assert p_seq.data.shape == (30, 8, 2)

    body_2d = HistorySeqBody(init_seed=3)
    assert body_2d.spec().input_shape == (8, 2)
    p_bundles = body_2d.extract_embeddings(p_seq, body_2d.available_layers)
    assert p_bundles["latent"].embeddings.shape == (30, body_2d.spec().layer_dims["latent"])

    # Shape guard: default 2D body rejects 1D sequence view
    with pytest.raises(ValueError):
        body_2d.predict(ev_seq)

    # Conflicting input_features vs input_dim rejected
    with pytest.raises(ValueError):
        HistorySeqBody(input_features=2, input_dim=1)

    # Non-positive input_dim rejected
    with pytest.raises(ValueError):
        HistorySeqBody(input_dim=0)

    # 1D body rejects 2D view
    bad_2d_view = ObservationView(
        view_name="bad_seq",
        modality="sequence",
        anchor_ids=ev_seq.anchor_ids,
        data=np.zeros((40, 16, 2), dtype=np.float64),
    )
    with pytest.raises(ValueError):
        body_1d.predict(bad_2d_view)


# ---------------------------------------------------------------------------
# 2. Domain-agnostic AST boundary check for lorenz_viewer.py
# ---------------------------------------------------------------------------


def test_lorenz_viewer_does_not_import_worlds() -> None:
    """Visualization module must remain cleanly decoupled from ghost.worlds."""
    src_path = _REPO_ROOT / "src" / "ghost" / "viz" / "lorenz_viewer.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("ghost.worlds")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("ghost.worlds")


# ---------------------------------------------------------------------------
# 3. Lightweight end-to-end exp02 --quick test
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_exp02_lorenz_quick_end_to_end(tmp_path: Path) -> None:
    """R6-4 (2): exp02_lorenz_ghost quick run produces all artifacts and raises alignment."""
    exp02 = _load_exp02_module()
    out_dir = tmp_path / "exp02_lorenz"
    pendulum_path = _REPO_ROOT / "artifacts" / "exp01_pendulum" / "summary.json"
    summary = exp02.run_experiment(
        output_dir=out_dir,
        artifacts_root=tmp_path,
        pendulum_summary_path=pendulum_path if pendulum_path.is_file() else None,
        quick=True,
    )

    # 1. All 5 PNG figures exist and are > 10 KB each.
    expected_pngs = [
        "01_untrained_vs_trained_alignment.png",
        "02_layer_convergence_heatmaps.png",
        "03_lorenz_attractor_ghost_map.png",
        "04_pareto_and_regime_density.png",
        "05_cross_world_atlas_comparison.png",
    ]
    for name in expected_pngs:
        p = out_dir / name
        assert p.is_file(), f"Missing PNG: {p}"
        assert p.stat().st_size > 10 * 1024, (
            f"PNG {name} too small: {p.stat().st_size} bytes"
        )

    # 2. report.html exists and embeds all 5 Base64 PNGs.
    report_html = out_dir / "report.html"
    assert report_html.is_file()
    html_text = report_html.read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 5

    # 3. summary.json & atlas JSON exist and are valid JSON.
    summary_json = out_dir / "summary.json"
    assert summary_json.is_file()
    loaded_summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert loaded_summary["world_id"] == "lorenz_attractor_v1"
    assert "pareto" in loaded_summary and len(loaded_summary["pareto"]) == 4
    assert "regime_density_stats" in loaded_summary
    assert set(loaded_summary["regime_breakdown"].keys()).issubset(
        {"left_wing", "transition", "right_wing"}
    )

    atlas_json = tmp_path / "atlases" / "lorenz_v1_atlas.json"
    assert atlas_json.is_file()
    loaded_atlas = json.loads(atlas_json.read_text(encoding="utf-8"))
    assert loaded_atlas["atlas_id"] == "lorenz_v1_atlas"
    assert loaded_atlas["world_id"] == "lorenz_attractor_v1"
    assert loaded_atlas["ghost_present"] is True

    # 4. body_registry has .pt and .json for all 3 Lorenz bodies and round-trips cleanly.
    registry_dir = tmp_path / "body_registry"
    for body_id in ("lorenz_numeric_mlp", "lorenz_vision_cnn", "lorenz_history_seq"):
        pt_file = registry_dir / f"{body_id}.pt"
        json_file = registry_dir / f"{body_id}.json"
        assert pt_file.is_file(), f"Missing weights: {pt_file}"
        assert pt_file.stat().st_size > 0
        assert json_file.is_file(), f"Missing registry entry: {json_file}"
        entry = load_body_registry_entry(json_file)
        assert entry.body_spec.body_id == body_id
        assert entry.world_id == "lorenz_attractor_v1"

    # 5. Trained mean calibrated alignment rises clearly over untrained baseline.
    untrained_cal = summary["untrained_probe"]["mean_calibrated_alignment"]
    trained_cal = summary["trained_probe"]["mean_calibrated_alignment"]
    assert trained_cal > untrained_cal + 0.05, (
        f"Expected trained calibrated alignment ({trained_cal:.4f}) to clearly exceed "
        f"untrained ({untrained_cal:.4f})."
    )
    assert summary["trained_probe"]["fingerprint"]["n_edges"] > 0


# ---------------------------------------------------------------------------
# 4. Cross-world comparison figure & fallback test
# ---------------------------------------------------------------------------


def test_cross_world_atlas_comparison_with_and_without_pendulum(tmp_path: Path) -> None:
    """R6-4 (3): 05_cross_world_atlas_comparison.png works with real/dummy exp01 and fallback None."""
    lorenz_dummy = {
        "world_id": "lorenz_attractor_v1",
        "created_at": "2026-12-20T00:00:00Z",
        "config": {"min_agreement": 0.67},
        "holdout_metrics": {},
        "untrained_probe": {
            "mean_calibrated_alignment": 0.12,
            "mean_linear_cka": 0.15,
            "fingerprint": {"n_edges": 50},
            "pairwise_calibrations": {},
            "pairwise_linear_cka": {},
        },
        "trained_probe": {
            "mean_calibrated_alignment": 0.58,
            "mean_linear_cka": 0.76,
            "ghost_gt_metrics": {"precision": 0.72, "recall": 0.41, "f1": 0.52, "n_edges": 1100},
            "body_gt_metrics": {},
            "pairwise_calibrations": {},
            "pairwise_linear_cka": {},
            "fingerprint": {
                "n_nodes": 300,
                "n_edges": 550,
                "density": 0.012,
                "mean_degree": 3.67,
                "std_degree": 1.45,
                "mean_clustering_coeff": 0.54,
                "n_connected_components": 2,
                "largest_component_ratio": 0.97,
                "laplacian_spectrum": [0.0, 0.0, 0.012, 0.025, 0.041, 0.059, 0.072, 0.091],
            },
        },
        "layer_convergence": {"pairs": {}},
        "pareto": {},
        "regime_breakdown": {},
        "regime_density_stats": {},
        "body_registry_entries": [],
    }

    real_pendulum_path = _REPO_ROOT / "artifacts" / "exp01_pendulum" / "summary.json"
    if real_pendulum_path.is_file():
        pendulum_summary = json.loads(real_pendulum_path.read_text(encoding="utf-8"))
    else:
        pendulum_summary = {
            "world_id": "pendulum_nonlinear_v1",
            "trained_probe": {
                "mean_calibrated_alignment": 0.63,
                "mean_linear_cka": 0.78,
                "ghost_gt_metrics": {"precision": 0.67, "recall": 0.37, "f1": 0.48, "n_edges": 1312},
                "fingerprint": {
                    "n_nodes": 240,
                    "n_edges": 656,
                    "density": 0.023,
                    "mean_degree": 5.47,
                    "std_degree": 2.01,
                    "mean_clustering_coeff": 0.616,
                    "n_connected_components": 3,
                    "largest_component_ratio": 0.9875,
                    "laplacian_spectrum": [0.0, 0.0, 0.0, 0.0008, 0.0030, 0.0040, 0.0086, 0.0095],
                },
            },
        }

    # With Pendulum summary
    png_both = plot_cross_world_atlas_comparison(
        lorenz_dummy,
        tmp_path / "05_cross_world_both.png",
        pendulum_summary=pendulum_summary,
    )
    assert png_both.is_file()
    assert png_both.stat().st_size > 10 * 1024

    # Fallback without Pendulum summary (None)
    png_solo = plot_cross_world_atlas_comparison(
        lorenz_dummy,
        tmp_path / "05_cross_world_solo.png",
        pendulum_summary=None,
    )
    assert png_solo.is_file()
    assert png_solo.stat().st_size > 10 * 1024

    # HTML report with Pendulum summary includes both worlds
    html_both = render_lorenz_html_report(
        lorenz_dummy,
        {"05_cross_world_atlas_comparison": png_both},
        tmp_path / "report_both.html",
        pendulum_summary=pendulum_summary,
    )
    text_both = html_both.read_text(encoding="utf-8")
    assert "pendulum_nonlinear_v1" in text_both
    assert "lorenz_attractor_v1" in text_both
    assert text_both.count("data:image/png;base64,") == 1
