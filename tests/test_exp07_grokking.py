"""Verification tests for M8B Grokking 3-view Consensus Ghost, viewer, and exp07 (R8B-4)."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ghost.bodies.registry import load_body_registry_entry
from ghost.viz import (
    plot_grokking_phase_transition_dynamics,
    plot_layer_s1_vs_t2_and_convergence,
    plot_s1_circle_ghost_topology,
    plot_three_world_atlas_comparison,
    plot_wd_vs_null_and_rewired_control,
    render_grokking_html_report,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_exp07_module() -> Any:
    exp_path = _REPO_ROOT / "experiments" / "exp07_grokking_ghost.py"
    spec = importlib.util.spec_from_file_location("exp07_grokking_ghost", exp_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Fourier circle concentration metrics (R8B-1, R8B-4 #1)
# ---------------------------------------------------------------------------


def test_compute_fourier_circle_metrics_sine_vs_noise_and_zero() -> None:
    """R8B-4 (1): Pure single sinusoid gives >=0.99 concentration; Gaussian noise is much lower."""
    exp07 = _load_exp07_module()
    p = 59
    rng = np.random.default_rng(12345)

    # Repeat each residue class 4 times so N = 4 * p
    targets = np.repeat(np.arange(p, dtype=np.int64), 4)
    freq_k = 7
    angles = 2.0 * np.pi * freq_k * targets.astype(np.float64) / float(p)

    # Pure single-frequency sinusoid embedded across 8 dimensions with varied phase/amplitude
    phases = np.linspace(0.0, np.pi, 8)
    sine_emb = np.column_stack([np.cos(angles + ph) for ph in phases])
    m_sine = exp07.compute_fourier_circle_metrics(sine_emb, targets, p)

    assert m_sine["top1_energy_ratio"] >= 0.99
    assert m_sine["top5_energy_ratio"] >= 0.99
    assert m_sine["ipr"] >= 0.99
    assert abs(m_sine["effective_frequencies"] - 1.0) <= 0.02

    # Random Gaussian noise across 32 dimensions: energy spreads across K = (p-1)//2 = 29 freqs
    noise_emb = rng.standard_normal((targets.shape[0], 32))
    m_noise = exp07.compute_fourier_circle_metrics(noise_emb, targets, p)

    assert m_noise["top5_energy_ratio"] < 0.55
    assert m_noise["ipr"] < 0.15
    assert m_noise["top5_energy_ratio"] < m_sine["top5_energy_ratio"] - 0.40
    assert m_noise["ipr"] < m_sine["ipr"] - 0.80
    assert m_noise["effective_frequencies"] > 5.0

    # Zero-variance constant embeddings must return finite 0.0 without NaN/Inf
    const_emb = np.ones((targets.shape[0], 16), dtype=np.float64) * 3.14
    m_const = exp07.compute_fourier_circle_metrics(const_emb, targets, p)
    for key in ("top5_energy_ratio", "top1_energy_ratio", "ipr", "effective_frequencies"):
        assert m_const[key] == 0.0
        assert np.isfinite(m_const[key])


def test_grokking_viewer_is_strictly_domain_agnostic() -> None:
    """Ensure src/ghost/viz/grokking_viewer.py never imports from ghost.worlds."""
    viewer_path = _REPO_ROOT / "src" / "ghost" / "viz" / "grokking_viewer.py"
    tree = ast.parse(viewer_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("ghost.worlds")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("ghost.worlds")

    # Sanity check public exports are callable
    for fn in (
        plot_grokking_phase_transition_dynamics,
        plot_layer_s1_vs_t2_and_convergence,
        plot_s1_circle_ghost_topology,
        plot_wd_vs_null_and_rewired_control,
        plot_three_world_atlas_comparison,
        render_grokking_html_report,
    ):
        assert callable(fn)


# ---------------------------------------------------------------------------
# 2. End-to-end --quick run test in tmp_path (R8B-3, R8B-4 #2)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_exp07_quick_end_to_end(tmp_path: Path) -> None:
    """R8B-4 (2): Lightweight --quick end-to-end execution generates all artifacts and controls."""
    exp07 = _load_exp07_module()
    out_dir = tmp_path / "exp07_quick_out"

    summary = exp07.run_experiment(
        output_dir=out_dir,
        pendulum_summary_path=None,
        lorenz_summary_path=None,
        quick=True,
    )

    # 1. Verify all 5 PNGs exist and are > 10 KB
    expected_pngs = (
        "01_grokking_phase_transition_dynamics.png",
        "02_layer_s1_vs_t2_and_convergence.png",
        "03_s1_circle_ghost_topology.png",
        "04_wd_vs_null_and_rewired_control.png",
        "05_three_world_atlas_comparison.png",
    )
    for fname in expected_pngs:
        fpath = out_dir / fname
        assert fpath.is_file(), f"Missing PNG: {fpath}"
        assert fpath.stat().st_size > 10_000, f"PNG too small ({fpath.stat().st_size} bytes): {fpath}"

    # 2. Verify report.html embeds all 5 Base64 PNGs
    report_path = out_dir / "report.html"
    assert report_path.is_file()
    html_text = report_path.read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 5

    # 3. Verify summary.json round-trips cleanly
    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded_summary["world_id"] == "modular_add_p23_v1"

    # 4. Verify Atlas JSON and 6 BodyRegistry (.pt + .json) files exist inside isolated out_dir
    atlas_path = out_dir / "atlases" / "modular_add_p23_v1_atlas.json"
    assert atlas_path.is_file()
    atlas_data = json.loads(atlas_path.read_text(encoding="utf-8"))
    assert atlas_data["ghost_present"] is True
    assert len(atlas_data["ghost"]["source_ids"]) == 3

    reg_dir = out_dir / "body_registry"
    expected_body_ids = (
        "modular_p23_grok_transformer",
        "modular_p23_grok_onehot",
        "modular_p23_grok_binary",
        "modular_p23_mem_transformer",
        "modular_p23_mem_onehot",
        "modular_p23_mem_binary",
    )
    for bid in expected_body_ids:
        pt_file = reg_dir / f"{bid}.pt"
        json_file = reg_dir / f"{bid}.json"
        assert pt_file.is_file(), f"Missing weights: {pt_file}"
        assert json_file.is_file(), f"Missing registry JSON: {json_file}"
        entry = load_body_registry_entry(json_file)
        assert entry.body_spec.body_id == bid

    # 5. Verify 3-view Consensus Ghost and Rewired Null (ER) clustering collapse
    four_ctrl = summary["four_condition_control"]
    assert four_ctrl["grokking"]["ghost_present"] is True
    assert four_ctrl["grokking"]["n_sources"] == 3
    real_cc = float(four_ctrl["grokking"]["fingerprint"]["mean_clustering_coeff"])
    er_cc = float(four_ctrl["rewired_er"]["fingerprint"]["mean_clustering_coeff"])
    assert er_cc < real_cc, f"Expected ER rewired clustering ({er_cc}) < real Ghost ({real_cc})"

    # 6. Verify grokking group mean val_acc clearly increases from step 0 to final step
    grok_traj = summary["trajectories"]["grokking"]
    step0_val = float(
        np.mean([grok_traj[0]["bodies"][r]["val_acc"] for r in ("transformer", "onehot", "binary")])
    )
    final_val = float(
        np.mean([grok_traj[-1]["bodies"][r]["val_acc"] for r in ("transformer", "onehot", "binary")])
    )
    assert final_val > step0_val + 0.10, (
        f"Expected grokking final mean val_acc ({final_val:.4f}) > step 0 ({step0_val:.4f}) + 0.10"
    )


# ---------------------------------------------------------------------------
# 3. Three-world atlas comparison fallback & multi-world rendering (R8B-4 #3)
# ---------------------------------------------------------------------------


def test_three_world_atlas_comparison_with_and_without_prior_worlds(tmp_path: Path) -> None:
    """R8B-4 (3): 05_three_world_atlas_comparison renders cleanly with 3 worlds and with None fallback."""
    dummy_modular = {
        "world_id": "modular_add_p59_v1",
        "trained_probe": {
            "mean_calibrated_alignment": 0.72,
            "ghost_gt_metrics": {"f1": 0.68, "precision": 0.75, "recall": 0.62},
            "fingerprint": {
                "mean_clustering_coeff": 0.64,
                "largest_component_ratio": 1.0,
                "laplacian_spectrum": [0.0, 0.012, 0.014, 0.045, 0.049, 0.102, 0.108, 0.180],
            },
        },
    }
    dummy_pendulum = {
        "world_id": "pendulum_nonlinear_v1",
        "trained_probe": {
            "mean_calibrated_alignment": 0.63,
            "ghost_gt_metrics": {"f1": 0.48, "precision": 0.67, "recall": 0.37},
            "fingerprint": {
                "mean_clustering_coeff": 0.62,
                "largest_component_ratio": 0.99,
                "laplacian_spectrum": [0.0, 0.0, 0.0, 0.001, 0.003, 0.004, 0.009, 0.010],
            },
        },
    }
    dummy_lorenz = {
        "world_id": "lorenz_attractor_v1",
        "trained_probe": {
            "mean_calibrated_alignment": 0.56,
            "ghost_gt_metrics": {"f1": 0.64, "precision": 0.87, "recall": 0.51},
            "fingerprint": {
                "mean_clustering_coeff": 0.58,
                "largest_component_ratio": 0.97,
                "laplacian_spectrum": [0.0, 0.002, 0.005, 0.011, 0.019, 0.025, 0.032, 0.041],
            },
        },
    }

    # Case A: All 3 worlds provided
    out_3w = tmp_path / "three_world_full.png"
    plot_three_world_atlas_comparison(
        modular_summary=dummy_modular,
        output_path=out_3w,
        pendulum_summary=dummy_pendulum,
        lorenz_summary=dummy_lorenz,
    )
    assert out_3w.is_file()
    assert out_3w.stat().st_size > 10_000

    # Case B: Both prior worlds None (graceful standalone fallback)
    out_1w = tmp_path / "three_world_fallback.png"
    plot_three_world_atlas_comparison(
        modular_summary=dummy_modular,
        output_path=out_1w,
        pendulum_summary=None,
        lorenz_summary=None,
    )
    assert out_1w.is_file()
    assert out_1w.stat().st_size > 10_000
