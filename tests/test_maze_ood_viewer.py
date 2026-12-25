"""Unit and contract tests for Batch R2-C _common.py, maze_ood_viewer, and --render-only CLI."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ghost.viz import (
    plot_four_world_fault_closure,
    plot_four_world_wd_causal_and_ofat,
    plot_maze_geometry_and_consensus,
    plot_two_axis_ood_and_phase_transition,
    render_all_maze_ood_artifacts,
    render_maze_ood_html_report,
)
from ghost.viz._common import (
    _encode_png_base64,
    _ensure_parent,
    _fmt,
    _fmt_num,
    _fmt_pm,
    _normalize_zero,
)
from ghost.viz import instant_grokking_viewer

_REPO_ROOT = Path(__file__).resolve().parents[1]
_VIZ_DIR = _REPO_ROOT / "src" / "ghost" / "viz"
_COMMON_PATH = _VIZ_DIR / "_common.py"
_VIEWER_PATH = _VIZ_DIR / "maze_ood_viewer.py"
_SCRIPT_PATH = _REPO_ROOT / "experiments" / "exp10_maze_ood_and_4world.py"
_PROD_SUMMARY_PATH = _REPO_ROOT / "artifacts" / "exp10_maze_ood" / "summary.json"

_NEG_ZERO_PATTERN = re.compile(r"(?<![0-9])-0\.0+(?![0-9])")

_EXISTING_TEN_VIEWERS = (
    "atlas_viewer",
    "calibration_viewer",
    "continuous_diffusion_viewer",
    "genesis_viewer",
    "grokking_viewer",
    "instant_grokking_viewer",
    "lorenz_viewer",
    "unified_3world_wd_viewer",
    "upgrade_viewer",
    "weight_diffusion_viewer",
)

_EXPECTED_ARTIFACT_KEYS = {
    "01_maze_geometry_and_consensus",
    "02_two_axis_ood_and_phase_transition",
    "03_four_world_fault_closure",
    "04_four_world_wd_causal_and_ofat",
    "report",
}


def _check_ast_isolation(path: Path, forbidden_prefixes: tuple[str, ...]) -> None:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert), f"Bare assert forbidden in {path.name}:{node.lineno}"
        if isinstance(node, ast.Import):
            for alias in node.names:
                for prefix in forbidden_prefixes:
                    assert not (
                        alias.name == prefix or alias.name.startswith(prefix + ".")
                    ), f"Forbidden import in {path.name}: {alias.name!r}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for prefix in forbidden_prefixes:
                assert not (
                    mod == prefix or mod.startswith(prefix + ".")
                ), f"Forbidden from-import in {path.name}: {mod!r}"


def test_common_and_maze_ood_viewer_ast_isolation() -> None:
    """INV-1: No ghost.worlds/scipy/pickle/torch imports and zero bare asserts."""
    _check_ast_isolation(_COMMON_PATH, ("ghost.worlds", "scipy", "pickle", "torch", "numpy", "matplotlib"))
    _check_ast_isolation(_VIEWER_PATH, ("ghost.worlds", "scipy", "pickle", "torch"))

    for fn in (
        plot_maze_geometry_and_consensus,
        plot_two_axis_ood_and_phase_transition,
        plot_four_world_fault_closure,
        plot_four_world_wd_causal_and_ofat,
        render_maze_ood_html_report,
        render_all_maze_ood_artifacts,
        _ensure_parent,
        _encode_png_base64,
        _normalize_zero,
        _fmt_num,
        _fmt,
        _fmt_pm,
    ):
        assert callable(fn)


def test_common_consolidation_and_negative_zero_normalization_r7() -> None:
    """Phase U-2 / R-7: Shared _common.py normalizes -0.000 and all 10 viewers delegate to it."""
    assert _normalize_zero(-0.0, digits=4) == 0.0
    assert _normalize_zero(-1e-9, digits=4) == 0.0
    assert _normalize_zero(-0.00004, digits=4) == 0.0
    assert _normalize_zero(-0.1234, digits=4) == pytest.approx(-0.1234)

    for digits in (2, 3, 4):
        for val in (-0.0, -1e-9, -0.00004, 0.0):
            assert not _fmt_num(val, digits=digits).startswith("-")
            assert not _fmt_num(val, digits=digits, signed=True).startswith("-")
            assert not _fmt(val, digits=digits).startswith("-")
            assert "-0." not in _fmt_pm(val, val, digits=digits)

    assert _fmt_num(-0.1234, digits=4) == "-0.1234"
    assert _fmt_num(-0.1234, digits=4, signed=True) == "-0.1234"
    assert _fmt(-0.9123, digits=4) == "-0.9123"
    assert _fmt(None) == "N/A"
    # Preserve instant_grokking_viewer default none_str="—"
    assert instant_grokking_viewer._fmt(None) == "—"
    assert instant_grokking_viewer._fmt(-0.00004, digits=4) == "0.0000"

    for mod_name in _EXISTING_TEN_VIEWERS:
        vpath = _VIZ_DIR / f"{mod_name}.py"
        src = vpath.read_text(encoding="utf-8")
        assert "from ghost.viz._common import" in src, f"{mod_name} does not import from ghost.viz._common"
        tree = ast.parse(src, filename=str(vpath))
        top_defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        for dup_fn in ("_encode_png_base64", "_ensure_parent", "_normalize_zero", "_fmt_num", "_fmt_pm"):
            assert dup_fn not in top_defs, f"{mod_name} still defines duplicate {dup_fn}"
        if mod_name != "instant_grokking_viewer":
            assert "_fmt" not in top_defs, f"{mod_name} still defines duplicate _fmt"
        mod = importlib.import_module(f"ghost.viz.{mod_name}")
        assert callable(getattr(mod, "_encode_png_base64"))
        assert callable(getattr(mod, "_ensure_parent"))


def test_render_real_exp10_summary_if_present(tmp_path: Path) -> None:
    """Render 4 PNGs + standalone report.html from real exp10 summary.json into tmp_path."""
    if not _PROD_SUMMARY_PATH.is_file():
        pytest.skip("Real artifacts/exp10_maze_ood/summary.json not present.")

    summary = json.loads(_PROD_SUMMARY_PATH.read_text(encoding="utf-8"))
    out_dir = tmp_path / "exp10_render_real"
    rendered = render_all_maze_ood_artifacts(summary, out_dir)

    assert set(rendered.keys()) == _EXPECTED_ARTIFACT_KEYS
    for path in rendered.values():
        assert path.is_file()
        assert path.stat().st_size > 1000

    html_text = rendered["report"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4
    assert _NEG_ZERO_PATTERN.search(html_text) is None
    for gate_key in ("R2-G1", "R2-G2", "R2-G3", "R2-G4", "R2-G5", "R2-G6"):
        assert gate_key in html_text
    assert "PASS" in html_text
    assert "FAIL" in html_text


def _make_synthetic_dummy_summary() -> dict[str, Any]:
    def _stat(m: float, s: float = 0.01) -> dict[str, float]:
        return {"mean": m, "std": s}

    def _conds(metric_key: str, m_val: float, r_val: float, s_val: float, l2: float = 10.0) -> dict[str, Any]:
        return {
            "conditions": {
                "random_init": {metric_key: _stat(0.05), "trunk_l2": _stat(10.0)},
                "matched": {metric_key: _stat(m_val), "trunk_l2": _stat(l2)},
                "swapped": {metric_key: _stat(s_val), "trunk_l2": _stat(10.0)},
                "rewired_deg": {metric_key: _stat(r_val), "trunk_l2": _stat(10.0)},
                "rewired_er": {metric_key: _stat(r_val), "trunk_l2": _stat(10.0)},
                "supervised_oracle": {metric_key: _stat(0.95), "trunk_l2": _stat(10.0)},
            }
        }

    return {
        "schema_version": "synthetic_dummy_v1",
        "created_at": "2099-01-01T00:00:00Z",
        "total_elapsed_sec": 12.3,
        "gates": {
            "R2-G1": "PASS",
            "R2-G2": "PASS",
            "R2-G3": "PASS",
            "R2-G4": "PASS",
            "R2-G5": "PASS",
            "R2-G5_details": {
                "per_world_matched_beats_controls": {
                    "pendulum": True,
                    "lorenz": True,
                    "modular": True,
                    "maze": True,
                }
            },
            "R2-G6": "PASS",
        },
        "maze_corpus": {
            "holdout_vs_corpus_world_overlap_ratio": 0.0,
            "corpus_bodies": [
                {
                    "key": "dummy_b00",
                    "braid_ratio": 0.0,
                    "maze_seed": 1,
                    "maze_geometry": {"betti_1": 0, "mean_detour_ratio": 2.1, "dead_end_ratio": 0.3, "gt_vs_euclidean_overlap": 0.4},
                    "consensus_ghost": {"gt_maze_cal": 0.62, "largest_component_ratio": 1.0},
                    "raw_3view_gt_cal": {"image": 0.2},
                    "rewired_null_gt_cal": {"rewired_deg": -0.00001},
                    "val_r2": {"a": 0.91},
                },
                {
                    "key": "dummy_b80",
                    "braid_ratio": 0.8,
                    "maze_seed": 2,
                    "maze_geometry": {"betti_1": 200, "mean_detour_ratio": 1.1, "dead_end_ratio": 0.02, "gt_vs_euclidean_overlap": 0.9},
                    "consensus_ghost": {"gt_maze_cal": 0.64, "largest_component_ratio": 1.0},
                    "raw_3view_gt_cal": {"image": 0.2},
                    "rewired_null_gt_cal": {"rewired_deg": 0.01},
                    "val_r2": {"a": 0.92},
                },
            ],
            "unseen_holdout_bodies": [
                {
                    "key": "holdout_tree",
                    "braid_ratio": 0.02,
                    "maze_geometry": {"betti_1": 5, "mean_detour_ratio": 1.9, "dead_end_ratio": 0.28, "gt_vs_euclidean_overlap": 0.45},
                    "consensus_ghost": {"gt_maze_cal": 0.61, "largest_component_ratio": 1.0},
                    "raw_3view_gt_cal": {"image": 0.2},
                    "rewired_null_gt_cal": {"rewired_deg": 0.0},
                    "val_r2": {"a": 0.93},
                }
            ],
        },
        "r1_lowo_validation": {
            "primary_k2": {
                "per_world": {
                    "pendulum": {"auroc_ood_ratio": 0.99, "pass": True, "known_items": [{"atlas_ood_ratio": 0.5}], "unknown_items": [{"atlas_ood_ratio": 1.5}]},
                    "lorenz": {"auroc_ood_ratio": 0.98, "pass": True, "known_items": [{"atlas_ood_ratio": 0.4}], "unknown_items": [{"atlas_ood_ratio": 1.8}]},
                    "modular": {"auroc_ood_ratio": 1.0, "pass": True, "known_items": [{"atlas_ood_ratio": 0.6}], "unknown_items": [{"atlas_ood_ratio": 5.0}]},
                }
            }
        },
        "three_world_ood": {
            "atlas_size": 18,
            "auroc": {
                "axis1_ood_ratio_maze_vs_known_holdout": 0.95,
                "axis2_all_structured_vs_rewired_null": 1.0,
                "axis2_maze_vs_rewired_null": 1.0,
            },
            "broken_noise_diagnostics": {"n_broken_noise": 18, "n_total": 18, "max_struct_z_score": 0.8},
            "quadrant_counts": {"known_in_atlas_holdout": {"known_in_atlas": 6}},
            "known_holdout_summary": [{"label": "pendulum", "atlas_ood_ratio": 0.5, "struct_z_score": 400.0}],
            "maze_gt_summary": {
                "braid_0.00": {"atlas_ood_ratio": 2.0, "struct_z_score": 900.0},
                "braid_0.80": {"atlas_ood_ratio": 0.8, "struct_z_score": 800.0},
            },
            "maze_corpus_summary": {
                "dummy_b00": {"atlas_ood_ratio": 1.8, "struct_z_score": 500.0},
                "dummy_b80": {"atlas_ood_ratio": 0.7, "struct_z_score": 500.0},
            },
            "maze_unseen_holdout_summary": {
                "holdout_tree": {"braid_ratio": 0.02, "atlas_ood_ratio": 1.7, "struct_z_score": 450.0}
            },
            "broken_noise_per_item": [{"atlas_ood_ratio": 3.0, "struct_z_score": 0.5}],
            "phase_transition_curve": {
                "spearman_rho_all_corpus": -0.9123,
                "spearman_rho_regime_means": -0.9123,
                "by_braid_ratio": [
                    {"braid_ratio": 0.0, "mean_atlas_ood_ratio": 1.8, "std_atlas_ood_ratio": 0.05, "per_seed": [{"atlas_ood_ratio": 1.8}]},
                    {"braid_ratio": 0.8, "mean_atlas_ood_ratio": 0.7, "std_atlas_ood_ratio": 0.05, "per_seed": [{"atlas_ood_ratio": 0.7}]},
                ],
            },
            "per_cluster_thresholds": {"pendulum": 0.4, "lorenz": 0.5, "modular": 1.0},
            "geo_per_cluster_thresholds": {"pendulum": 0.2, "lorenz": 0.6, "modular": 0.9},
        },
        "four_world_fault_closure": {
            "atlas_size": 30,
            "broken_noise_22_after": {"n_broken_noise": 22, "n_total": 22, "max_struct_z_score": 0.9},
            "known_3world_holdout_after": {"n_known_in_atlas": 6, "n_total": 6, "items": [{"label": "pendulum", "atlas_ood_ratio": 0.52, "quadrant": "known_in_atlas"}]},
            "per_cluster_thresholds": {"pendulum": 0.41, "lorenz": 0.51, "modular": 1.01, "maze": 0.45},
            "geo_per_cluster_thresholds": {"pendulum": 0.21, "lorenz": 0.61, "modular": 0.91, "maze": 0.35},
            "unseen_maze_transitions": {
                "holdout_tree": {
                    "before_3world": {"atlas_ood_ratio": 1.7, "closest_cluster": "lorenz", "quadrant": "unknown_frontier", "struct_z_score": 450.0},
                    "after_4world": {"atlas_ood_ratio": 0.4, "closest_cluster": "maze", "quadrant": "known_in_atlas"},
                }
            },
        },
        "four_world_wd": {
            "per_domain_trunk_l2": {
                "pendulum": {"mean": 10.0, "std": 0.1},
                "lorenz": {"mean": 10.0, "std": 0.1},
                "modular": {"mean": 10.0, "std": 0.1},
                "maze": {"mean": 10.0, "std": 0.1},
            },
            "svd_reconstruction_ceiling": {
                "svd_variance_ratios": {"cumulative_2d": 0.6123, "by_dim": {"24": 0.95}},
                "by_latent_dim": {
                    "24": {"explained_variance_ratio": 0.95, "per_domain_mean_rel_l2_error": {"pendulum": 0.1, "lorenz": 0.1, "modular": 0.1, "maze": 0.1}}
                },
            },
            "causal_evaluation": {
                "pendulum": _conds("frozen_probe_r2", 0.91, 0.20, 0.21),
                "lorenz": _conds("frozen_probe_r2", 0.89, 0.20, 0.21),
                "modular": _conds("frozen_probe_accuracy", 0.6543, 0.1111, 0.05),
                "maze": _conds("frozen_probe_r2", 0.7123, 0.15, 0.12),
            },
        },
        "ofat_cond_ood_decay": {
            "comparison_on_vs_off": {
                "maze": {
                    "matched": {"raw_rms_norm": 0.5, "ood_gate_on": 1.0, "weight_max_abs_diff": 0.0, "probe_delta_on_minus_off": -0.00001},
                    "rewired_deg": {"raw_rms_norm": 5.5, "ood_gate_on": 0.01, "weight_max_abs_diff": 1.1, "probe_delta_on_minus_off": 0.12},
                }
            }
        },
    }


def test_dynamic_binding_no_hardcoded_real_metrics_p6(tmp_path: Path) -> None:
    """P-6: Synthetic dummy JSON must render dummy values with ZERO leakage of real run numbers."""
    dummy = _make_synthetic_dummy_summary()
    rendered = render_all_maze_ood_artifacts(dummy, tmp_path / "dummy_out")
    html_text = rendered["report"].read_text(encoding="utf-8")

    assert html_text.count("data:image/png;base64,") == 4
    assert _NEG_ZERO_PATTERN.search(html_text) is None

    # Dummy values must appear
    for expected in ("0.7123", "0.6543", "-0.9123", "0.1111", "61.23%"):
        assert expected in html_text, f"Missing expected dummy value {expected!r}"

    # Real run numbers must NOT leak
    for leaked in ("0.8531", "0.3251", "0.1405", "0.3060", "1.048", "18.51", "35.20"):
        assert leaked not in html_text, f"Hardcoded real run number leaked into HTML: {leaked!r}"

    # Conditional caveats must NOT falsely trigger on uniform/agreeing dummy data
    assert "GT vs Learned Phase-Transition Divergence" not in html_text
    assert "Cross-Domain Trunk L2 Asymmetry" not in html_text
    assert "4-World Atlas Known-Holdout Retention Shift" not in html_text
    assert "FAIL" not in html_text


@pytest.mark.parametrize(
    "minimal_summary",
    [
        {},
        {"schema_version": "legacy_v0", "gates": {"R2-G1": "PASS"}},
        {"maze_corpus": {"corpus_bodies": []}, "three_world_ood": {}},
    ],
)
def test_minimal_and_legacy_schema_compat_r7(tmp_path: Path, minimal_summary: dict[str, Any]) -> None:
    """R-7: Viewer must render cleanly on empty or partial legacy summary payloads."""
    rendered = render_all_maze_ood_artifacts(minimal_summary, tmp_path / "minimal")
    assert set(rendered.keys()) == _EXPECTED_ARTIFACT_KEYS
    for path in rendered.values():
        assert path.is_file()
        assert path.stat().st_size > 500
    html_text = rendered["report"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4
    assert _NEG_ZERO_PATTERN.search(html_text) is None


@pytest.mark.slow
def test_exp10_render_only_cli_is_readonly(tmp_path: Path) -> None:
    """Verify --render-only exists and never modifies summary.json."""
    help_proc = subprocess.run(
        [sys.executable, str(_SCRIPT_PATH), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--render-only" in help_proc.stdout

    out_dir = tmp_path / "ro_cli"
    out_dir.mkdir()
    summary_path = out_dir / "summary.json"
    summary_bytes = json.dumps(_make_synthetic_dummy_summary(), indent=2).encode("utf-8")
    summary_path.write_bytes(summary_bytes)
    sha_before = hashlib.sha256(summary_path.read_bytes()).hexdigest()

    proc = subprocess.run(
        [sys.executable, str(_SCRIPT_PATH), "--render-only", "--output-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Rendered report:" in proc.stdout
    sha_after = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    assert sha_before == sha_after

    for fname in (
        "01_maze_geometry_and_consensus.png",
        "02_two_axis_ood_and_phase_transition.png",
        "03_four_world_fault_closure.png",
        "04_four_world_wd_causal_and_ofat.png",
        "report.html",
    ):
        assert (out_dir / fname).is_file()
