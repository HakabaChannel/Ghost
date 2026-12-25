"""End-to-end and fallback verification tests for M7C-2 (R7C2-1 .. R7C2-3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.exp05_weight_diffusion import run_experiment
from ghost.core.types import BodyRegistryEntry, GhostGraph
from ghost.genesis import ConditionalWeightDiffusion
from ghost.viz import (
    plot_alignment_and_subspace_diagnostics,
    plot_novelty_and_diversity_analysis,
    plot_sculpting_vs_diffusion_and_ood,
    plot_zero_grad_four_condition_control,
    render_weight_diffusion_html_report,
)


def _make_synthetic_reload_ghost() -> GhostGraph:
    """Create a small deterministic GhostGraph for ConditionalWeightDiffusion.load() check."""
    n = 16
    edges = []
    weights = []
    for i in range(n):
        for step in (1, 2):
            for nb in ((i + step) % n, (i - step) % n):
                edges.append((i, nb))
                weights.append(0.8 if step == 1 else 0.5)
    return GhostGraph(
        world_id="reload_check_world",
        anchor_ids=np.arange(n, dtype=np.int64),
        source_ids=("src_a", "src_b"),
        adjacency_indices=np.asarray(edges, dtype=np.int64),
        edge_weights=np.asarray(weights, dtype=np.float64),
        null_baseline_mean=0.10,
        null_baseline_std=0.02,
        calibrated_alignment_score=0.75,
    )


@pytest.mark.slow
def test_exp05_weight_diffusion_quick_end_to_end(tmp_path: Path) -> None:
    """End-to-end quick run verifying corpus registry, alignment, 0-grad causal control, and reload."""
    # Sanity-check backward-compatible exports from ghost.viz.
    assert callable(plot_alignment_and_subspace_diagnostics)
    assert callable(plot_zero_grad_four_condition_control)
    assert callable(plot_novelty_and_diversity_analysis)
    assert callable(plot_sculpting_vs_diffusion_and_ood)
    assert callable(render_weight_diffusion_html_report)

    out_dir = tmp_path / "exp05_out"
    reg_dir = tmp_path / "m7c_corpus"

    summary = run_experiment(
        output_dir=out_dir,
        registry_dir=reg_dir,
        quick=True,
    )

    # 1. Verify all required output artifacts exist and meet size/content requirements.
    summary_path = out_dir / "summary.json"
    report_path = out_dir / "report.html"
    model_path = out_dir / "weight_diffusion_model.pt"
    assert summary_path.is_file()
    assert report_path.is_file()
    assert model_path.is_file()

    loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded_summary["experiment"] == "exp05_weight_diffusion"
    assert loaded_summary["config"]["parameter_count"] == 6595

    expected_pngs = (
        "01_alignment_and_subspace.png",
        "02_zero_grad_four_condition_control.png",
        "03_novelty_and_diversity.png",
        "04_sculpting_vs_diffusion_and_ood.png",
    )
    for png_name in expected_pngs:
        png_path = out_dir / png_name
        assert png_path.is_file(), f"Missing PNG: {png_name}"
        assert png_path.stat().st_size > 10_000, (
            f"PNG {png_name} is too small ({png_path.stat().st_size} bytes)"
        )

    html_text = report_path.read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") >= 4

    # 2. Verify BodyRegistryEntry (.json + .pt) persistence and round-trip for both worlds.
    json_files = sorted(reg_dir.glob("*.json"))
    pt_files = sorted(reg_dir.glob("*.pt"))
    assert len(json_files) >= 10
    assert len(pt_files) == len(json_files)

    seen_worlds: set[str] = set()
    for jf in json_files:
        entry = BodyRegistryEntry.from_json(jf.read_text(encoding="utf-8"))
        seen_worlds.add(entry.world_id)
        assert Path(entry.weights_path).is_file()
        assert entry.metadata.get("parameter_count") == 6595
    assert len(seen_worlds) == 2

    # 3. Verify canonical neuron alignment strictly reduced within-world pairwise L2 distance.
    align = summary["alignment_diagnostics"]
    assert align["max_forward_discrepancy"] < 1e-4
    assert align["after"]["pendulum_within_l2"]["mean"] < align["before"]["pendulum_within_l2"]["mean"]
    assert align["after"]["lorenz_within_l2"]["mean"] < align["before"]["lorenz_within_l2"]["mean"]
    assert align["after"]["combined_within_l2"]["mean"] < align["before"]["combined_within_l2"]["mean"]

    # 4. Verify causal Ghost conditioning at 0 gradient steps on BOTH Pendulum and Lorenz.
    for world_key in ("pendulum", "lorenz"):
        conds = summary["zero_grad_evaluation"][world_key]["conditions"]
        matched_lat = conds["matched_ghost_zero_grad"]["layers"]["latent"]
        swapped_lat = conds["swapped_ghost_cond"]["layers"]["latent"]
        random_lat = conds["random_init"]["layers"]["latent"]

        matched_ref = float(matched_lat["ref_ghost_calibrated_alignment"]["mean"])
        swapped_ref = float(swapped_lat["ref_ghost_calibrated_alignment"]["mean"])
        random_ref = float(random_lat["ref_ghost_calibrated_alignment"]["mean"])

        assert matched_ref > swapped_ref + 0.05, (
            f"{world_key}: matched ref_cal ({matched_ref:.4f}) did not beat "
            f"swapped ({swapped_ref:.4f}) by > 0.05"
        )
        if world_key == "pendulum":
            assert matched_ref > random_ref + 0.05, (
                f"{world_key}: matched ref_cal ({matched_ref:.4f}) did not beat "
                f"random_init ({random_ref:.4f}) by > 0.05"
            )
        else:
            corpus_oracle_ref = float(
                summary["zero_grad_evaluation"]["lorenz"]["corpus_oracle"]["layers"]["latent"][
                    "ref_ghost_calibrated_alignment"
                ]["mean"]
            )
            assert matched_ref >= corpus_oracle_ref - 0.08, (
                f"{world_key}: matched ref_cal ({matched_ref:.4f}) fell too far below "
                f"corpus_oracle ({corpus_oracle_ref:.4f}) by > 0.08"
            )
            assert matched_ref >= 0.50, (
                f"{world_key}: matched ref_cal ({matched_ref:.4f}) must be >= 0.50"
            )
        assert matched_lat["any_collapsed"] is False
        assert float(matched_lat["effective_rank"]["mean"]) > 2.0

        # Non-memorization (min L2 > 0) and stochastic diversity (pairwise seed L2 > 0).
        min_l2 = float(conds["matched_ghost_zero_grad"]["min_corpus_l2"]["mean"])
        div_l2 = float(conds["matched_ghost_zero_grad"]["pairwise_seed_l2"]["mean"])
        assert min_l2 > 0.0, f"{world_key}: generated weights must not copy corpus (min_l2={min_l2})"
        assert div_l2 > 0.0, f"{world_key}: generated weights must vary across seeds (div_l2={div_l2})"

    # 5. Verify ConditionalWeightDiffusion.load() deterministic re-sampling.
    assert float(summary["diffusion_training"]["model_reload_max_abs_diff"]) < 1e-6
    reloaded_a = ConditionalWeightDiffusion.load(model_path)
    reloaded_b = ConditionalWeightDiffusion.load(model_path)
    check_ghost = _make_synthetic_reload_ghost()
    w_a = reloaded_a.sample_weights(check_ghost, seed=424242)
    w_b = reloaded_b.sample_weights(check_ghost, seed=424242)
    assert w_a.shape == (6595,)
    assert np.allclose(w_a, w_b, atol=1e-6)


def test_sculpting_vs_diffusion_viewer_fallback_without_prior_summaries(tmp_path: Path) -> None:
    """plot_sculpting_vs_diffusion_and_ood renders cleanly (> 10 KB) without exp03/exp04 summaries."""

    def _layer_block(ref: float, gt: float, r2: float) -> dict[str, Any]:
        return {
            "layers": {
                "layer_2": {
                    "ref_ghost_calibrated_alignment": {"mean": ref * 0.95, "std": 0.02},
                    "gt_calibrated_alignment": {"mean": gt * 0.95, "std": 0.02},
                    "linear_probe_r2": {"mean": r2, "std": 0.01},
                },
                "latent": {
                    "ref_ghost_calibrated_alignment": {"mean": ref, "std": 0.02},
                    "gt_calibrated_alignment": {"mean": gt, "std": 0.02},
                    "linear_probe_r2": {"mean": r2, "std": 0.01},
                },
            }
        }

    minimal_summary: dict[str, Any] = {
        "zero_grad_evaluation": {
            "pendulum": {
                "conditions": {
                    "matched_ghost_zero_grad": _layer_block(0.72, 0.58, 0.99),
                }
            },
            "lorenz": {
                "conditions": {
                    "matched_ghost_zero_grad": _layer_block(0.65, 0.52, 0.96),
                }
            },
        },
        "ood_variants": {
            "pendulum_ood": {
                "conditions": {
                    "random_init": _layer_block(0.24, 0.45, 0.92),
                    "swapped_ghost_cond": _layer_block(0.30, 0.48, 0.93),
                    "matched_ghost_zero_grad": _layer_block(0.64, 0.55, 0.98),
                }
            },
            "lorenz_ood": {
                "conditions": {
                    "random_init": _layer_block(0.22, 0.35, 0.85),
                    "swapped_ghost_cond": _layer_block(0.26, 0.38, 0.87),
                    "matched_ghost_zero_grad": _layer_block(0.58, 0.49, 0.95),
                }
            },
        },
        # Explicitly absent / unavailable prior M7A/M7B sculpting summaries.
        "prior_sculpting_comparison": {"available": False, "sources": [], "entries": []},
    }

    out_png = tmp_path / "fallback_04.png"
    result_path = plot_sculpting_vs_diffusion_and_ood(minimal_summary, out_png)
    assert result_path == out_png
    assert out_png.is_file()
    assert out_png.stat().st_size > 10_000

    # Also verify when key is completely omitted.
    minimal_summary.pop("prior_sculpting_comparison")
    out_png_omitted = tmp_path / "fallback_04_omitted.png"
    plot_sculpting_vs_diffusion_and_ood(minimal_summary, out_png_omitted)
    assert out_png_omitted.is_file()
    assert out_png_omitted.stat().st_size > 10_000
