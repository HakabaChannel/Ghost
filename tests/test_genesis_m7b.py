"""Strict verification tests for M7B Lorenz 3D Chaos Genesis & 2-world dashboard (R7B-1, R7B-2, R7B-3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXP_DIR = _REPO_ROOT / "experiments"
if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

from ghost.bodies import HistorySeqBody, VisionCNNBody, load_body_registry_entry
from ghost.core.consensus import extract_consensus_ghost
from ghost.core.types import BodyRegistryEntry, GhostGraph, LocalChart, ObservationView
from ghost.genesis import GenesisConfig, sculpt_body_from_ghost
from ghost.viz import (
    plot_cross_world_genesis_comparison,
    render_genesis_html_report,
)
from ghost.worlds.lorenz import LorenzWorld


def _make_lorenz_synthetic_ghost(
    world: LorenzWorld,
    modality: str,
    *,
    n: int = 64,
    seed: int = 9601,
) -> tuple[ObservationView, GhostGraph]:
    """Build a valid aligned (ObservationView, GhostGraph) from LorenzWorld GT chart."""
    anchors = world.sample_anchors(n=n, seed=seed)
    view = world.render_views(anchors)[modality]
    gt_chart = world.ground_truth_chart(anchors, k=8)
    chart_b = LocalChart(
        source_id="lorenz_gt_copy",
        layer_name=gt_chart.layer_name,
        anchor_ids=gt_chart.anchor_ids,
        k=gt_chart.k,
        neighbors=gt_chart.neighbors,
        weights=gt_chart.weights,
    )
    cons = extract_consensus_ghost(
        world_id=world.world_id,
        charts=[gt_chart, chart_b],
        min_agreement=0.67,
        mutual=False,
        n_permutations=10,
        seed=seed + 1,
    )
    assert cons.ghost is not None
    return view, cons.ghost


def test_lorenz_vision_cnn_conv3_intermediate_injection_updates_upstream_only() -> None:
    """R7B-3(1): Sculpting VisionCNNBody at conv_3 updates conv_1..conv_3 only; fc_1/latent/head stay bit-identical."""
    world = LorenzWorld()
    view, ghost = _make_lorenz_synthetic_ghost(world, "image", n=48, seed=9611)
    body = VisionCNNBody(
        body_id="test_lorenz_cnn_conv3",
        in_channels=2,
        image_size=world.image_size,
        output_dim=3,
        init_seed=42,
    )

    before = {name: p.detach().clone() for name, p in body.model.named_parameters()}
    cfg = GenesisConfig(epochs=20, lr=3e-3, weight_decay=1e-3, temperature=0.10, seed=101)
    result = sculpt_body_from_ghost(body, view, ghost, "conv_3", cfg)
    after = {name: p.detach().clone() for name, p in body.model.named_parameters()}

    assert result.target_layer == "conv_3"
    expected_upstream = (
        "conv_1.weight",
        "conv_1.bias",
        "conv_2.weight",
        "conv_2.bias",
        "conv_3.weight",
        "conv_3.bias",
    )
    expected_downstream = (
        "fc_1.weight",
        "fc_1.bias",
        "latent.weight",
        "latent.bias",
        "head.weight",
        "head.bias",
    )
    for up_name in expected_upstream:
        assert up_name in result.updated_param_names
        assert not torch.equal(before[up_name], after[up_name]), f"{up_name} did not update"
    for down_name in expected_downstream:
        assert down_name in result.frozen_param_names
        assert torch.equal(before[down_name], after[down_name]), f"{down_name} unexpectedly changed"


def test_lorenz_history_seq_seq2_intermediate_injection_updates_upstream_only() -> None:
    """R7B-3(2): Sculpting HistorySeqBody(input_dim=1) at seq_2 updates seq_1/seq_2 only; latent/head stay bit-identical."""
    world = LorenzWorld()
    view, ghost = _make_lorenz_synthetic_ghost(world, "sequence", n=48, seed=9621)
    body = HistorySeqBody(
        body_id="test_lorenz_seq_seq2",
        sequence_length=world.sequence_length,
        input_dim=1,
        output_dim=3,
        init_seed=43,
    )

    before = {name: p.detach().clone() for name, p in body.model.named_parameters()}
    cfg = GenesisConfig(epochs=20, lr=3e-3, weight_decay=1e-3, temperature=0.10, seed=102)
    result = sculpt_body_from_ghost(body, view, ghost, "seq_2", cfg)
    after = {name: p.detach().clone() for name, p in body.model.named_parameters()}

    assert result.target_layer == "seq_2"
    expected_upstream = ("seq_1.weight", "seq_1.bias", "seq_2.weight", "seq_2.bias")
    expected_downstream = ("latent.weight", "latent.bias", "head.weight", "head.bias")

    for up_name in expected_upstream:
        assert up_name in result.updated_param_names
        assert not torch.equal(before[up_name], after[up_name]), f"{up_name} did not update"
    for down_name in expected_downstream:
        assert down_name in result.frozen_param_names
        assert torch.equal(before[down_name], after[down_name]), f"{down_name} unexpectedly changed"


@pytest.mark.slow
def test_exp04_lorenz_genesis_quick_end_to_end(tmp_path: Path) -> None:
    """R7B-3(3): End-to-end --quick execution verifying 4 PNGs, HTML report, registry & unseen metrics."""
    import exp04_lorenz_genesis

    out_dir = tmp_path / "exp04_lorenz_genesis"
    pendulum_path = _REPO_ROOT / "artifacts" / "exp03_mini_genesis" / "summary.json"
    summary = exp04_lorenz_genesis.run_experiment(
        output_dir=out_dir,
        artifacts_root=tmp_path,
        pendulum_genesis_summary_path=pendulum_path if pendulum_path.is_file() else None,
        quick=True,
    )

    # 1. Verify summary.json, 4 PNGs (>10KB each), and report.html (4 embedded Base64 PNGs).
    assert (out_dir / "summary.json").is_file()
    expected_pngs = (
        "01_three_condition_control.png",
        "02_layer_injection_ablation.png",
        "03_loss_and_rank_health.png",
        "04_cross_world_genesis_comparison.png",
    )
    for png_name in expected_pngs:
        png_path = out_dir / png_name
        assert png_path.is_file(), f"Missing PNG: {png_name}"
        assert png_path.stat().st_size > 10_000, f"PNG too small ({png_path.stat().st_size} bytes): {png_name}"

    report_path = out_dir / "report.html"
    assert report_path.is_file()
    report_html = report_path.read_text(encoding="utf-8")
    assert report_html.count("data:image/png;base64,") >= 4

    # 2. Verify 2 body_registry exports (.pt + .json round-trip).
    exports = summary["registry_exports"]
    assert len(exports) == 2
    for item in exports:
        assert item["roundtrip_ok"] is True
        pt_path = Path(item["weights_path"])
        json_path = Path(item["json_path"])
        assert pt_path.is_file() and pt_path.stat().st_size > 0
        assert json_path.is_file()
        entry = load_body_registry_entry(json_path)
        assert BodyRegistryEntry.from_json(entry.to_json()) == entry

    # 3. Experiment A (numeric + seq(seq_2) -> vision_cnn) on unseen eval_anchors.
    exp_a = summary["experiment_a_numeric_seq_to_vision_cnn"]
    assert exp_a["teacher_ghost"]["selected_layers"]["lorenz_teacher_history_seq"] == "seq_2"
    cond_a = exp_a["conditions"]
    a_untrained = cond_a["untrained"]["primary_metrics"]
    a_null = cond_a["shuffled_null_ghost"]["primary_metrics"]
    a_real_conv3 = cond_a["real_ghost_conv_3"]["primary_metrics"]
    a_real_lat = cond_a["real_ghost_latent"]["primary_metrics"]

    assert a_real_conv3["is_collapsed"] is False
    assert a_real_conv3["effective_rank"] > 2.0
    assert a_real_lat["is_collapsed"] is False
    assert a_real_lat["effective_rank"] > 2.0

    best_a_ref = max(
        a_real_conv3["ref_ghost_calibrated_alignment"],
        a_real_lat["ref_ghost_calibrated_alignment"],
    )
    best_a_r2 = max(a_real_conv3["linear_probe_r2"], a_real_lat["linear_probe_r2"])
    assert best_a_ref > a_null["ref_ghost_calibrated_alignment"] + 0.10
    assert best_a_ref > a_untrained["ref_ghost_calibrated_alignment"] + 0.10
    assert best_a_r2 > a_null["linear_probe_r2"] + 0.15
    assert best_a_r2 > a_untrained["linear_probe_r2"] + 0.15

    # 4. Experiment B (numeric + vision -> history_seq) on unseen eval_anchors.
    cond_b = summary["experiment_b_numeric_vision_to_history_seq"]["conditions"]
    b_untrained = cond_b["untrained"]["primary_metrics"]
    b_null = cond_b["shuffled_null_ghost"]["primary_metrics"]
    b_real_seq2 = cond_b["real_ghost_seq_2"]["primary_metrics"]
    b_real_lat = cond_b["real_ghost_latent"]["primary_metrics"]

    assert b_real_seq2["is_collapsed"] is False
    assert b_real_seq2["effective_rank"] > 2.0
    assert b_real_lat["is_collapsed"] is False
    assert b_real_lat["effective_rank"] > 2.0

    best_b_ref = max(
        b_real_seq2["ref_ghost_calibrated_alignment"],
        b_real_lat["ref_ghost_calibrated_alignment"],
    )
    assert best_b_ref > b_null["ref_ghost_calibrated_alignment"] + 0.05
    assert best_b_ref > b_untrained["ref_ghost_calibrated_alignment"] + 0.05


def test_cross_world_genesis_comparison_with_and_without_pendulum_fallback(tmp_path: Path) -> None:
    """R7B-3(4): 04_cross_world_genesis_comparison.png renders cleanly (>10KB) with and without exp03 summary."""

    def _mock_layer_metrics(ref_cal: float, gt_cal: float, r2: float, mse: float, erank: float) -> dict[str, object]:
        return {
            "ref_ghost_calibrated_alignment": ref_cal,
            "gt_calibrated_alignment": gt_cal,
            "gt_f1": gt_cal + 0.1,
            "linear_probe_r2": r2,
            "linear_probe_mse": mse,
            "effective_rank": erank,
            "is_collapsed": False,
        }

    lorenz_summary = {
        "experiment": "exp04_lorenz_genesis",
        "world_id": "lorenz_3d_chaos_v1",
        "created_at": "2026-12-20T00:00:00Z",
        "quick": True,
        "k": 10,
        "metric": "cosine",
        "split": {
            "sampling": "sample_anchors",
            "teacher_train": {"n": 500, "seed": 7001},
            "genesis": {"n": 150, "seed": 7002},
            "eval": {"n": 100, "seed": 7003},
        },
        "teachers": {
            "lorenz_teacher_numeric_mlp": {"modality": "numeric", "holdout_r2": 0.99, "holdout_mse": 0.01},
        },
        "experiment_a_numeric_seq_to_vision_cnn": {
            "teacher_ghost": {
                "selected_layers": {"lorenz_teacher_numeric_mlp": "layer_2", "lorenz_teacher_history_seq": "seq_2"},
                "n_edges": 1200,
                "calibrated_alignment_score": 0.65,
            },
            "conditions": {
                "untrained": {
                    "target_layer": "latent",
                    "primary_metrics": _mock_layer_metrics(0.10, 0.08, 0.05, 0.90, 4.0),
                    "all_layers": {
                        "conv_3": _mock_layer_metrics(0.12, 0.09, 0.10, 0.85, 5.0),
                        "latent": _mock_layer_metrics(0.10, 0.08, 0.05, 0.90, 4.0),
                    },
                },
                "shuffled_null_ghost": {
                    "target_layer": "latent",
                    "primary_metrics": _mock_layer_metrics(0.08, 0.05, 0.04, 0.92, 6.0),
                    "all_layers": {
                        "conv_3": _mock_layer_metrics(0.11, 0.06, 0.08, 0.88, 7.0),
                        "latent": _mock_layer_metrics(0.08, 0.05, 0.04, 0.92, 6.0),
                    },
                },
                "real_ghost_conv_3": {
                    "target_layer": "conv_3",
                    "primary_metrics": _mock_layer_metrics(0.55, 0.30, 0.82, 0.18, 14.0),
                    "all_layers": {
                        "conv_3": _mock_layer_metrics(0.55, 0.30, 0.82, 0.18, 14.0),
                        "latent": _mock_layer_metrics(0.45, 0.25, 0.72, 0.28, 10.0),
                    },
                },
                "real_ghost_latent": {
                    "target_layer": "latent",
                    "primary_metrics": _mock_layer_metrics(0.62, 0.34, 0.86, 0.14, 16.0),
                    "all_layers": {
                        "conv_3": _mock_layer_metrics(0.50, 0.28, 0.80, 0.20, 12.0),
                        "latent": _mock_layer_metrics(0.62, 0.34, 0.86, 0.14, 16.0),
                    },
                },
            },
        },
        "experiment_b_numeric_vision_to_history_seq": {
            "teacher_ghost": {
                "selected_layers": {"lorenz_teacher_numeric_mlp": "layer_2", "lorenz_teacher_vision_cnn": "latent"},
                "n_edges": 1150,
                "calibrated_alignment_score": 0.60,
            },
            "conditions": {
                "untrained": {
                    "target_layer": "latent",
                    "primary_metrics": _mock_layer_metrics(0.20, 0.15, 0.40, 0.60, 5.0),
                    "all_layers": {
                        "seq_2": _mock_layer_metrics(0.22, 0.16, 0.42, 0.58, 5.5),
                        "latent": _mock_layer_metrics(0.20, 0.15, 0.40, 0.60, 5.0),
                    },
                },
                "shuffled_null_ghost": {
                    "target_layer": "latent",
                    "primary_metrics": _mock_layer_metrics(0.18, 0.12, 0.35, 0.65, 6.0),
                    "all_layers": {
                        "seq_2": _mock_layer_metrics(0.19, 0.13, 0.37, 0.63, 6.2),
                        "latent": _mock_layer_metrics(0.18, 0.12, 0.35, 0.65, 6.0),
                    },
                },
                "real_ghost_seq_2": {
                    "target_layer": "seq_2",
                    "primary_metrics": _mock_layer_metrics(0.58, 0.32, 0.80, 0.20, 15.0),
                    "all_layers": {
                        "seq_2": _mock_layer_metrics(0.58, 0.32, 0.80, 0.20, 15.0),
                        "latent": _mock_layer_metrics(0.52, 0.28, 0.75, 0.25, 11.0),
                    },
                },
                "real_ghost_latent": {
                    "target_layer": "latent",
                    "primary_metrics": _mock_layer_metrics(0.54, 0.29, 0.77, 0.23, 14.0),
                    "all_layers": {
                        "seq_2": _mock_layer_metrics(0.49, 0.26, 0.74, 0.26, 12.0),
                        "latent": _mock_layer_metrics(0.54, 0.29, 0.77, 0.23, 14.0),
                    },
                },
            },
        },
        "registry_exports": [],
    }

    # Case 1: With Pendulum exp03 summary (real file if present, otherwise equivalent structure).
    exp03_path = _REPO_ROOT / "artifacts" / "exp03_mini_genesis" / "summary.json"
    if exp03_path.is_file():
        pendulum_summary = json.loads(exp03_path.read_text(encoding="utf-8"))
    else:
        pendulum_summary = {
            "experiment_a_vision_seq_to_numeric_mlp": {
                "conditions": {
                    "untrained": {"primary_metrics": _mock_layer_metrics(0.30, 0.60, 0.99, 0.001, 2.6)},
                    "shuffled_null_ghost": {"primary_metrics": _mock_layer_metrics(0.58, 0.35, 0.99, 0.001, 5.0)},
                    "real_ghost_layer_2": {"primary_metrics": _mock_layer_metrics(0.79, 0.24, 0.998, 0.014, 16.2)},
                    "real_ghost_latent": {"primary_metrics": _mock_layer_metrics(0.78, 0.23, 0.985, 0.141, 16.8)},
                }
            },
            "experiment_b_numeric_seq_to_vision_cnn": {
                "conditions": {
                    "untrained": {"primary_metrics": _mock_layer_metrics(0.20, 0.10, 0.00, 9.8, 1.4)},
                    "shuffled_null_ghost": {"primary_metrics": _mock_layer_metrics(0.10, 0.04, 0.03, 9.5, 8.6)},
                    "real_ghost": {"primary_metrics": _mock_layer_metrics(0.73, 0.28, 0.89, 1.1, 17.4)},
                }
            },
        }

    png_both = plot_cross_world_genesis_comparison(
        lorenz_summary=lorenz_summary,
        output_path=tmp_path / "cross_both.png",
        pendulum_summary=pendulum_summary,
    )
    assert png_both.is_file() and png_both.stat().st_size > 10_000

    # Case 2: Fallback without Pendulum exp03 summary (pendulum_summary=None).
    png_fallback = plot_cross_world_genesis_comparison(
        lorenz_summary=lorenz_summary,
        output_path=tmp_path / "cross_fallback.png",
        pendulum_summary=None,
    )
    assert png_fallback.is_file() and png_fallback.stat().st_size > 10_000

    html_fallback = render_genesis_html_report(
        lorenz_summary=lorenz_summary,
        figure_paths={"04_cross_world_genesis_comparison": png_fallback},
        output_path=tmp_path / "report_fallback.html",
        pendulum_summary=None,
    )
    assert html_fallback.is_file()
    assert "data:image/png;base64," in html_fallback.read_text(encoding="utf-8")
