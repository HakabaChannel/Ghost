"""Unit and contract tests for Batch R2W5-C dyck_ood_viewer and --render-only CLI."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ghost.viz import (
    plot_depth_phase_transition_and_sensitivity,
    plot_dfa_contrast_and_broken_noise_audit,
    plot_dyck_bodies_and_consensus,
    plot_four_to_five_world_fault_closure,
    render_all_dyck_ood_artifacts,
    render_dyck_ood_html_report,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_VIEWER_PATH = _REPO_ROOT / "src" / "ghost" / "viz" / "dyck_ood_viewer.py"
_PROD_SUMMARY_PATH = _REPO_ROOT / "artifacts" / "exp11_dyck_ood" / "summary.json"

_NEG_ZERO_PATTERN = re.compile(r"(?<![0-9])-0\.0+(?![0-9])")

_EXPECTED_ARTIFACT_KEYS = {
    "01_dyck_bodies_and_consensus",
    "02_depth_phase_transition_and_sensitivity",
    "03_four_to_five_world_fault_closure",
    "04_dfa_contrast_and_broken_noise_audit",
    "report",
}


def test_dyck_ood_viewer_ast_isolation_and_common_usage() -> None:
    """INV-1: No ghost.worlds/scipy/pickle/torch imports, zero bare asserts, reuses _common."""
    source = _VIEWER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_VIEWER_PATH))
    forbidden_prefixes = ("ghost.worlds", "scipy", "pickle", "torch")

    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert), f"Bare assert forbidden in dyck_ood_viewer.py:{node.lineno}"
        if isinstance(node, ast.Import):
            for alias in node.names:
                for prefix in forbidden_prefixes:
                    assert not (
                        alias.name == prefix or alias.name.startswith(prefix + ".")
                    ), f"Forbidden import in dyck_ood_viewer.py: {alias.name!r}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for prefix in forbidden_prefixes:
                assert not (
                    mod == prefix or mod.startswith(prefix + ".")
                ), f"Forbidden from-import in dyck_ood_viewer.py: {mod!r}"

    assert "from ghost.viz._common import" in source
    top_defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    for dup_fn in ("_encode_png_base64", "_ensure_parent", "_normalize_zero", "_fmt_num", "_fmt", "_fmt_pm"):
        assert dup_fn not in top_defs, f"dyck_ood_viewer.py must not redefine {dup_fn}"

    for fn in (
        plot_dyck_bodies_and_consensus,
        plot_depth_phase_transition_and_sensitivity,
        plot_four_to_five_world_fault_closure,
        plot_dfa_contrast_and_broken_noise_audit,
        render_dyck_ood_html_report,
        render_all_dyck_ood_artifacts,
    ):
        assert callable(fn)


def test_render_real_exp11_summary_if_present(tmp_path: Path) -> None:
    """Render 4 PNGs + standalone report.html from real exp11 summary.json into tmp_path."""
    if not _PROD_SUMMARY_PATH.is_file():
        pytest.skip("Real artifacts/exp11_dyck_ood/summary.json not present.")

    summary = json.loads(_PROD_SUMMARY_PATH.read_text(encoding="utf-8"))
    out_dir = tmp_path / "exp11_render_real"
    rendered = render_all_dyck_ood_artifacts(summary, out_dir)

    assert set(rendered.keys()) == _EXPECTED_ARTIFACT_KEYS
    for path in rendered.values():
        assert path.is_file()
        assert path.stat().st_size > 1000

    html_text = rendered["report"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4
    assert _NEG_ZERO_PATTERN.search(html_text) is None
    for gate_key in ("R2W5B-G1", "R2W5B-G2", "R2W5B-G3", "R2W5B-G4", "R2W5B-G5"):
        assert gate_key in html_text
    assert "PASS" in html_text
    assert "FAIL" in html_text


def _make_score(
    atlas: float,
    loc: float,
    geo: float,
    cluster: str,
    quadrant: str,
    z: float,
    a1: float = 10.0,
    a2: float = 245.6,
    sp: float = 24.56,
) -> dict[str, Any]:
    return {
        "atlas_ood_ratio": atlas,
        "local_block_ood_ratio": loc,
        "geodesic_block_ood_ratio": geo,
        "dominant_atlas_block": "geodesic" if geo >= loc else "local_spectral",
        "closest_cluster": cluster,
        "quadrant": quadrant,
        "is_ood_atlas": atlas > 1.0,
        "is_structured": z > 3.0,
        "struct_z_score": z,
        "struct_empirical_p": 0.01 if z > 3.0 else 0.5,
        "axis1_latency_ms": a1,
        "axis2_latency_ms": a2,
        "total_latency_ms": a1 + a2,
        "speedup_ratio": sp,
    }


def _make_synthetic_dummy_summary() -> dict[str, Any]:
    def _body(exact: float) -> dict[str, Any]:
        return {
            "eval_metrics": {"exact_match_acc": exact, "slot_acc": 0.995, "top_of_stack_acc": 0.99},
            "oracle_vs_random_probe": {"oracle_gt_random_exact": True, "oracle_gt_random_slot": True},
            "latent_health": {"is_collapsed": False},
            "elapsed_sec": 1.0,
        }

    def _world(wk: str, role: str, is_dyck: bool, exact: float, deg: float) -> dict[str, Any]:
        return {
            "world_key": wk,
            "role": role,
            "is_dyck": is_dyck,
            "is_depth_ladder": role == "ladder_shallow",
            "params": {},
            "string_overlap_rate": 0.0,
            "selected_layers": {"t": "latent", "g": "latent", "c": "latent"},
            "reliability_weights": {"t": 0.34, "g": 0.33, "c": 0.33},
            "bodies": {"transformer": _body(exact), "gru": _body(exact), "pair_cnn": _body(exact)},
            "consensus_ghost": {
                "calibrated_alignment": 0.4444,
                "f1": 0.5555,
                "precision": 0.6,
                "recall": 0.5,
                "min_agreement": 0.6,
                "stats": {"lcc_ratio": 1.0, "isolated_ratio": 0.0, "mean_degree": deg, "n_cc": 1},
            },
            "max_raw_view_calibrated_alignment": 0.05,
            "max_raw_view_f1": 0.1,
            "rewired_nulls": {"max_null_calibrated_alignment": -0.00001, "max_null_f1": 0.01},
            "beats_max_raw_views_cal": True,
            "beats_max_rewired_null_cal": True,
        }

    sec1 = {
        "dyck_d4": _world("dyck_d4", "ladder_shallow", True, 0.9123, 8.8),
        "dyck_d7": _world("dyck_d7", "corpus", True, 0.9555, 8.5),
        "holdout_dyck_d8": _world("holdout_dyck_d8", "holdout_deep", True, 0.9666, 9.0),
        "dfa_dummy": _world("dfa_dummy", "dfa_contrast", False, 0.8888, 8.6),
    }

    return {
        "schema_version": "synthetic_dyck_dummy_v1",
        "created_at": "2099-01-01T00:00:00Z",
        "quick_mode": False,
        "total_elapsed_sec": 42.0,
        "runtime": {"device": "cpu", "amp_dtype": "fp32", "amp_enabled": False, "bf16_eval_fp32": True},
        "resume_audit": {"n_trained": 4, "n_resumed": 0},
        "gates": {
            "R2W5B-G1": {"status": "PASS"},
            "R2W5B-G2": {"status": "PASS"},
            "R2W5B-G3": {"status": "PASS"},
            "R2W5B-G4": {"status": "PASS"},
            "R2W5B-G5": {"status": "PASS"},
        },
        "section1_worlds_and_bodies": sec1,
        "section2_depth_phase_transition": {
            "ladder_world_keys": ["dyck_d4", "dyck_d7"],
            "spearman_rho_gt_atlas_4w": 0.5555,
            "spearman_rho_gt_geo_4w": 0.5555,
            "spearman_rho_consensus_atlas_4w": 0.7777,
            "spearman_rho_consensus_geo_4w": 0.7777,
            "rows": [
                {
                    "world_key": "dyck_d4",
                    "n_types": 2,
                    "max_depth": 4,
                    "n_states": 15,
                    "shared_from_corpus": False,
                    "gt_4w": _make_score(1.5, 1.1, 1.5, "modular", "unknown_frontier", 300.0),
                    "gt_5w": _make_score(1.5, 1.1, 1.5, "modular", "unknown_frontier", 300.0),
                    "consensus_4w": _make_score(0.7, 0.7, 0.5, "modular", "known_in_atlas", 200.0),
                    "consensus_5w": _make_score(0.5, 0.5, 0.4, "dyck", "known_in_atlas", 200.0),
                },
                {
                    "world_key": "dyck_d7",
                    "n_types": 2,
                    "max_depth": 7,
                    "n_states": 127,
                    "shared_from_corpus": True,
                    "gt_4w": _make_score(2.2, 1.2, 2.2, "modular", "unknown_frontier", 400.0),
                    "gt_5w": _make_score(2.2, 1.2, 2.2, "modular", "unknown_frontier", 400.0),
                    "consensus_4w": _make_score(1.4, 0.8, 1.4, "modular", "unknown_frontier", 250.0),
                    "consensus_5w": _make_score(0.4, 0.4, 0.3, "dyck", "known_in_atlas", 250.0),
                },
            ],
            "sensitivity_060_vs_066": [
                {
                    "world_key": "dyck_d4",
                    "max_depth": 4,
                    "min_agreement_060": {"atlas_4w_ood_ratio": 0.7, "mean_degree": 8.8},
                    "min_agreement_066": {"atlas_4w_ood_ratio": 0.8, "mean_degree": 8.2},
                }
            ],
        },
        "section3_4w_to_5w_closure": {
            "atlas_4w_reconstruction_audit": {
                "max_abs_diff": 0.0,
                "thresholds_local": {"pendulum": 0.4, "lorenz": 0.5, "modular": 1.0, "maze": 0.45},
                "thresholds_geo": {"pendulum": 0.2, "lorenz": 0.6, "modular": 0.9, "maze": 0.5},
                "verified_within_1e10": True,
            },
            "atlas_5w_expansion_audit": {
                "atlas_4w_size": 30,
                "atlas_5w_size": 42,
                "max_existing_4_cluster_threshold_drift": 0.0,
                "roundtrip_max_abs_diff": 0.0,
                "thresholds_5w_local": {"pendulum": 0.4, "lorenz": 0.5, "modular": 1.0, "maze": 0.45, "dyck": 0.55},
                "thresholds_5w_geo": {"pendulum": 0.2, "lorenz": 0.6, "modular": 0.9, "maze": 0.5, "dyck": 0.85},
            },
            "dyck_corpus_4w_detection": {
                "n_total": 1,
                "n_unknown_frontier_4w": 1,
                "detection_rate_4w": 1.0,
                "worlds": {
                    "dyck_d7": {
                        "max_depth": 7,
                        "n_types": 2,
                        "world_seed": 42,
                        "score_4w": _make_score(1.4, 0.8, 1.4, "modular", "unknown_frontier", 250.0),
                        "score_5w": _make_score(0.4, 0.4, 0.3, "dyck", "known_in_atlas", 250.0),
                    }
                },
            },
            "unseen_deep_dyck_holdouts": {
                "holdout_dyck_d8": {
                    "max_depth": 8,
                    "n_types": 2,
                    "world_seed": 99,
                    "detected_unknown_frontier_4w": True,
                    "closed_to_dyck_5w": True,
                    "score_4w": _make_score(1.8, 0.9, 1.8, "modular", "unknown_frontier", 310.0),
                    "score_5w": _make_score(0.45, 0.45, 0.35, "dyck", "known_in_atlas", 310.0),
                }
            },
            "unseen_shallow_dyck_holdout": {},
            "known_3w_holdout_zero_drift": {
                "n_graphs": 1,
                "known_in_atlas_4w": 1,
                "known_in_atlas_5w": 1,
                "max_atlas_ood_ratio_drift": 0.0,
                "max_existing_4_cluster_ratio_drift": 0.0,
                "split_vs_full_axis1_max_abs_diff": 0.0,
                "items": [
                    {
                        "label": "pendulum",
                        "world_id": "dummy_pen",
                        "atlas_ood_ratio_drift": 0.0,
                        "score_4w": _make_score(0.5, 0.5, 0.4, "pendulum", "known_in_atlas", 200.0),
                        "score_5w": _make_score(0.5, 0.5, 0.4, "pendulum", "known_in_atlas", 200.0),
                    }
                ],
            },
            "broken_noise_5w": {
                "n_total": 10,
                "n_unstructured": 10,
                "n_quadrant_broken_noise": 10,
                "unstructured_rejection_rate": 1.0,
                "quadrant_rejection_rate": 1.0,
                "items": [
                    {
                        "tag": f"dummy_bn_{i}",
                        "source_tag": "dummy",
                        "rewire_mode": "degree_preserving" if i % 2 == 0 else "erdos_renyi",
                        "score_5w": _make_score(2.5, 2.5, 1.8, "modular", "broken_noise", -0.00001),
                    }
                    for i in range(10)
                ],
            },
            "dfa_contrasts": {
                "dfa_dummy": {
                    "mode": "ring",
                    "params": {},
                    "gt_4w": _make_score(1.5, 1.1, 1.5, "modular", "unknown_frontier", 300.0),
                    "gt_5w": _make_score(1.5, 1.1, 1.5, "modular", "unknown_frontier", 300.0),
                    "consensus_4w": _make_score(1.6, 1.2, 1.6, "modular", "unknown_frontier", 280.0),
                    "consensus_5w": _make_score(1.4, 1.1, 1.4, "modular", "unknown_frontier", 280.0),
                    "stays_unknown_frontier_5w_gt": True,
                    "stays_unknown_frontier_5w_consensus": True,
                }
            },
            "latency_summary": {
                "n_evaluations": 10,
                "mean_axis1_speedup_ratio": 24.56,
                "min_axis1_speedup_ratio": 20.0,
            },
        },
    }


def test_dynamic_binding_no_hardcoded_real_metrics_p6(tmp_path: Path) -> None:
    """P-6: Synthetic dummy JSON renders dummy values with ZERO leakage of real run numbers or notices."""
    dummy = _make_synthetic_dummy_summary()
    rendered = render_all_dyck_ood_artifacts(dummy, tmp_path / "dummy_out")
    html_text = rendered["report"].read_text(encoding="utf-8")

    assert html_text.count("data:image/png;base64,") == 4
    assert _NEG_ZERO_PATTERN.search(html_text) is None

    # Dummy values must appear
    for expected in ("0.9123", "0.7777", "24.56", "10/10", "unknown_frontier"):
        assert expected in html_text, f"Missing expected dummy value {expected!r}"

    # Real run numbers must NOT leak
    for leaked in ("0.9325", "1247.5", "35.10", "136.13", "1.489", "1.688", "0.923", "33/34"):
        assert leaked not in html_text, f"Hardcoded real run number leaked into HTML: {leaked!r}"

    # Conditional caveats and FAIL must NOT trigger on clean dummy payload
    assert "FAIL" not in html_text
    assert "Consensus Degree Below 7.0 Threshold" not in html_text
    assert "Broken Noise 5W Rejection Leak" not in html_text
    assert "DFA Consensus Resolution Boundary" not in html_text


@pytest.mark.parametrize(
    "minimal_summary",
    [
        {},
        {"schema_version": "legacy_v0", "gates": {"R2W5B-G1": {"status": "PASS"}}},
        {
            "section1_worlds_and_bodies": {},
            "section2_depth_phase_transition": {},
            "section3_4w_to_5w_closure": {},
        },
    ],
)
def test_minimal_and_legacy_schema_compat_r7(tmp_path: Path, minimal_summary: dict[str, Any]) -> None:
    """R-7: Viewer must render cleanly on empty or partial legacy summary payloads."""
    rendered = render_all_dyck_ood_artifacts(minimal_summary, tmp_path / "minimal")
    assert set(rendered.keys()) == _EXPECTED_ARTIFACT_KEYS
    for path in rendered.values():
        assert path.is_file()
        assert path.stat().st_size > 500
    html_text = rendered["report"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4
    assert _NEG_ZERO_PATTERN.search(html_text) is None


@pytest.mark.slow
def test_dyck_ood_viewer_render_only_cli_is_readonly(tmp_path: Path) -> None:
    """Verify --render-only CLI never modifies summary.json and emits all 5 files."""
    out_dir = tmp_path / "ro_cli"
    out_dir.mkdir()
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(_make_synthetic_dummy_summary(), indent=2), encoding="utf-8")
    sha_before = hashlib.sha256(summary_path.read_bytes()).hexdigest()

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ghost.viz.dyck_ood_viewer",
            "--render-only",
            "--summary",
            str(summary_path),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Rendered report:" in proc.stdout
    sha_after = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    assert sha_before == sha_after

    for fname in (
        "01_dyck_bodies_and_consensus.png",
        "02_depth_phase_transition_and_sensitivity.png",
        "03_four_to_five_world_fault_closure.png",
        "04_dfa_contrast_and_broken_noise_audit.png",
        "report.html",
    ):
        assert (out_dir / fname).is_file()
