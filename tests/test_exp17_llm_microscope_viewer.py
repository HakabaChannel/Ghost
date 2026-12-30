"""Contract tests for headless exp17 LLM Microscope viewer (``exp17_llm_microscope_viewer``).

Covers:
1. AST static checks (INV-1 forbidden imports == 0, bare ``assert`` == 0, ``_common`` reuse).
2. Public exports from ``ghost.viz``.
3. Anti-hardcode dynamic binding (synthetic custom models, scenarios, metrics, and ``NO_GO``).
4. Minimal / legacy / OFAT-absent / 6W-absent / pilot payload fallbacks.
5. Signed-zero normalization (``-1e-9`` / ``-0.0`` -> no ``-0.000`` / ``-0.00`` in HTML).
6. CLI ``--render-only`` read-only SHA-256 immutability check.
7. Pure NumPy Mann-Whitney U AUROC exact values (1.0, 0.0, tie 0.5).
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import ghost.viz as ghost_viz
from ghost.viz.exp17_llm_microscope_viewer import (
    _auroc_numpy,
    main,
    render_all_exp17_llm_microscope_artifacts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VIEWER_PATH = REPO_ROOT / "src" / "ghost" / "viz" / "exp17_llm_microscope_viewer.py"
FORBIDDEN_IMPORTS = ("ghost.worlds", "scipy", "pickle", "torch", "transformers", "ghost.probe")
EXPECTED_PNGS = (
    "01_depth_trajectory_and_ofat.png",
    "02_anomaly_subfamily_and_self_atlas.png",
    "03_sheaf_commutator_and_logic_corrupt.png",
    "04_model_telemetry_gates_and_6w_profile.png",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_exp17_summary(*, neg_zero: bool = False) -> dict[str, Any]:
    nz = -1e-9 if neg_zero else 0.0
    neg_z = -0.0 if neg_zero else 0.0
    bodies = ["alpha_tf", "beta_ssm"]

    per_scenario: dict[str, Any] = {
        "syn_norm_comm_1": {
            "scenario_id": "syn_norm_comm_1",
            "family": "syn_comm_fam",
            "split": "eval_normal",
            "cluster_label": "syn_comm",
            "algebra_class": "commutative",
            "anomaly_label": 0,
            "is_state_tracking": True,
            "raw_cal": 0.71,
            "surface_controlled_cal": 0.6123,
            "novel_edge_retention_ratio": 0.55,
            "axis2_struct_z": 9.2,
            "self_atlas_ood_ratio": 0.62,
            "self_atlas_closest_cluster": "syn_comm",
            "mean_linear_cka": 0.88,
            "mean_output_entropy": 1.15 if not neg_zero else nz,
            "accuracies": {"alpha_tf": 0.81, "beta_ssm": 0.74},
            "commutator": {
                "mean_commutator_norm": 1.25 if not neg_zero else neg_z,
                "std_commutator_norm": 0.12,
                "mean_commutator_z": 2.4,
                "per_body": {
                    "alpha_tf": {"commutator_norm": 1.20},
                    "beta_ssm": {"commutator_norm": 1.30},
                },
            },
            "auxiliary_6w_atlas": {"atlas_ood_ratio": 1.8, "closest_cluster": "syn_cluster_a"},
        },
        "syn_norm_noncomm_1": {
            "scenario_id": "syn_norm_noncomm_1",
            "family": "syn_noncomm_fam",
            "split": "eval_normal",
            "cluster_label": "syn_noncomm",
            "algebra_class": "noncommutative",
            "anomaly_label": 0,
            "is_state_tracking": True,
            "raw_cal": 0.68,
            "surface_controlled_cal": 0.58,
            "novel_edge_retention_ratio": 0.52,
            "axis2_struct_z": 8.6,
            "self_atlas_ood_ratio": 0.71,
            "self_atlas_closest_cluster": "syn_noncomm",
            "mean_linear_cka": 0.82,
            "mean_output_entropy": 1.45,
            "accuracies": {"alpha_tf": 0.72, "beta_ssm": 0.65},
            "commutator": {
                "mean_commutator_norm": 2.95,
                "std_commutator_norm": 0.18,
                "mean_commutator_z": 5.1,
                "per_body": {
                    "alpha_tf": {"commutator_norm": 2.85},
                    "beta_ssm": {"commutator_norm": 3.05},
                },
            },
            "auxiliary_6w_atlas": {"atlas_ood_ratio": 2.1, "closest_cluster": "syn_cluster_a"},
        },
        "syn_anom_case_1": {
            "scenario_id": "syn_anom_case_1",
            "family": "syn_anom_fam",
            "split": "eval_anomaly",
            "cluster_label": "syn_anom",
            "algebra_class": "broken_rule",
            "anomaly_label": 1,
            "is_state_tracking": True,
            "raw_cal": 0.41,
            "surface_controlled_cal": 0.22 if not neg_zero else nz,
            "novel_edge_retention_ratio": 0.48,
            "axis2_struct_z": 4.1,
            "self_atlas_ood_ratio": 1.92,
            "self_atlas_closest_cluster": "syn_noncomm",
            "mean_linear_cka": 0.91,
            "mean_output_entropy": 2.25,
            "accuracies": {"alpha_tf": 0.21, "beta_ssm": 0.18},
            "commutator": {
                "mean_commutator_norm": 4.80,
                "std_commutator_norm": 0.25,
                "mean_commutator_z": 8.4,
                "per_body": {
                    "alpha_tf": {"commutator_norm": 4.70},
                    "beta_ssm": {"commutator_norm": 4.90},
                },
            },
            "auxiliary_6w_atlas": {"atlas_ood_ratio": 3.4, "closest_cluster": "syn_cluster_b"},
        },
    }

    return {
        "schema_version": "exp17_synthetic.v1",
        "mode": "synthetic",
        "runtime_sec": 12.34,
        "config_signature": "deadbeef1234567890",
        "body_ids": bodies,
        "body_families": {"alpha_tf": "transformer", "beta_ssm": "ssm"},
        "depth_pcts": [0.0, 25.0, 50.0, 75.0, 100.0],
        "selected_depth_pct": 75.0,
        "config": {
            "gate_min_surface_controlled_cal": 0.05,
            "gate_min_auroc": 0.75,
            "gate_min_struct_z": 3.0,
        },
        "extraction_metadata": {
            "layer0_extraction_mode": "synthetic_l0",
            "storage_dtype_requested": "float32",
            "all_finite_by_body": {"alpha_tf": True, "beta_ssm": True},
            "single_token_target_rates": {"alpha_tf": 0.95, "beta_ssm": 0.92},
            "candidate_collision_rates": {"alpha_tf": 0.001, "beta_ssm": 0.002},
            "per_model_accuracy": {"alpha_tf": 0.6123, "beta_ssm": 0.5432},
            "per_model_vocab_accuracy": {"alpha_tf": 0.501, "beta_ssm": 0.442},
            "per_model_entropy": {"alpha_tf": 1.85, "beta_ssm": 2.15 if not neg_zero else nz},
        },
        "depth_summary_eval_normal": {
            "0": {
                "depth_pct": 0.0,
                "mean_raw_cal": 0.91,
                "mean_surface_controlled_cal": 0.0 if not neg_zero else nz,
                "mean_novel_edge_retention_ratio": 0.0,
                "mean_controlled_p_value": 1.0,
                "same_family_surface_controlled_cal": 0.0,
                "cross_family_surface_controlled_cal": 0.0,
            },
            "50": {
                "depth_pct": 50.0,
                "mean_raw_cal": 0.74,
                "mean_surface_controlled_cal": 0.48,
                "mean_novel_edge_retention_ratio": 0.41,
                "mean_controlled_p_value": 0.012,
                "same_family_surface_controlled_cal": 0.51,
                "cross_family_surface_controlled_cal": 0.45,
            },
            "75": {
                "depth_pct": 75.0,
                "mean_raw_cal": 0.78,
                "mean_surface_controlled_cal": 0.6123,
                "mean_novel_edge_retention_ratio": 0.53,
                "mean_controlled_p_value": 0.004,
                "same_family_surface_controlled_cal": 0.64,
                "cross_family_surface_controlled_cal": 0.59,
            },
            "100": {
                "depth_pct": 100.0,
                "mean_raw_cal": 0.52,
                "mean_surface_controlled_cal": 0.31,
                "mean_novel_edge_retention_ratio": 0.46,
                "mean_controlled_p_value": 0.025,
                "same_family_surface_controlled_cal": 0.35,
                "cross_family_surface_controlled_cal": 0.28,
            },
        },
        "ofat_preprocess_comparison": {
            "selected_depth_pct": 75.0,
            "has_layer0": True,
            "conditions": {
                "cond_alpha__mask_on": {
                    "apply_layer0_mask": True,
                    "mean_raw_cal": 0.78,
                    "mean_surface_controlled_cal": 0.6123,
                    "mean_novel_edge_retention_ratio": 0.53,
                    "mean_controlled_p_value": 0.004,
                    "mean_linear_cka": 0.84,
                },
                "cond_beta__mask_off": {
                    "apply_layer0_mask": False,
                    "mean_raw_cal": 0.78,
                    "mean_surface_controlled_cal": 0.78,
                    "mean_novel_edge_retention_ratio": 1.0,
                    "mean_controlled_p_value": 0.004,
                    "mean_linear_cka": 0.84,
                },
            },
        },
        "anomaly_summary": {
            "self_atlas_ood_ratio_auroc": 0.8888,
            "axis2_neg_struct_z_auroc": 0.4444,
            "baseline_neg_linear_cka_auroc": 0.3333,
            "baseline_bidir_linear_cka_auroc": 0.6667,
            "baseline_output_entropy_auroc": 0.5555,
            "baseline_bidir_output_entropy_auroc": 0.5555,
            "best_ghost_anomaly_auroc": 0.8888,
            "best_baseline_anomaly_auroc": 0.6667,
        },
        "commutator_summary": {
            "commutator_norm_auroc": 0.6111,
            "eval_commutator_norm_auroc": 0.5111,
            "mean_comm_norm": 1.25,
            "mean_noncomm_norm": 2.95,
            "best_baseline_auroc": 0.8000,
            "all_state_split": {
                "baseline_output_entropy_auroc": 0.8000,
                "baseline_linear_cka_auroc": 0.6000,
            },
        },
        "auxiliary_6w_atlas": {
            "loaded": True,
            "mean_ood_ratio_by_split": {"eval_normal": 1.95, "eval_anomaly": 3.40},
            "closest_cluster_counts": {"syn_cluster_a": 2, "syn_cluster_b": 1},
        },
        "gate_evaluation": {
            "verdict": "NO_GO",
            "all_gates_passed": False,
            "gates_passed_count": 2,
            "gates_total_count": 5,
            "gates": {
                "E17-G1": {"name": "syn_g1", "passed": True, "observed": {"ok": True}, "criterion": "ok"},
                "E17-G2": {"name": "syn_g2", "passed": True, "observed": {"ctrl": 0.6123}, "criterion": ">= 0.05"},
                "E17-G3": {"name": "syn_g3", "passed": False, "observed": {"z": 2.1 if not neg_zero else nz}, "criterion": ">= 3.0"},
                "E17-G4": {"name": "syn_g4", "passed": False, "observed": {"auroc": 0.6111}, "criterion": ">= 0.75"},
                "E17-G5": {"name": "syn_g5", "passed": False, "observed": {"auroc": 0.8888}, "criterion": "strictly > baseline"},
            },
        },
        "per_scenario": per_scenario,
    }


def test_ast_inv1_zero_bare_assert_and_common_reuse() -> None:
    src = VIEWER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(VIEWER_PATH))

    violations: list[str] = []
    bare_asserts = 0
    uses_common = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for forb in FORBIDDEN_IMPORTS:
                    if alias.name == forb or alias.name.startswith(f"{forb}."):
                        violations.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "ghost.viz._common":
                uses_common = True
            for forb in FORBIDDEN_IMPORTS:
                if mod == forb or mod.startswith(f"{forb}."):
                    violations.append(mod)
        elif isinstance(node, ast.Assert):
            bare_asserts += 1

    assert violations == [], f"INV-1 forbidden imports detected: {violations}"
    assert bare_asserts == 0, f"Bare assert detected in viewer: {bare_asserts}"
    assert uses_common, "Viewer must reuse helpers from ghost.viz._common"


def test_ghost_viz_exports() -> None:
    expected_exports = (
        "plot_depth_trajectory_and_ofat",
        "plot_anomaly_subfamily_and_self_atlas",
        "plot_sheaf_commutator_and_logic_corrupt",
        "plot_model_telemetry_gates_and_6w_profile",
        "render_exp17_llm_microscope_html_report",
        "render_all_exp17_llm_microscope_artifacts",
    )
    for name in expected_exports:
        assert hasattr(ghost_viz, name), f"Missing export {name} in ghost.viz"
        assert name in ghost_viz.__all__, f"Missing {name} in ghost.viz.__all__"


def test_anti_hardcode_synthetic_summary(tmp_path: Path) -> None:
    summary_path = tmp_path / "synthetic_exp17.json"
    out_dir = tmp_path / "out"
    summary_path.write_text(json.dumps(_make_synthetic_exp17_summary()), encoding="utf-8")

    outputs = render_all_exp17_llm_microscope_artifacts(summary_path, out_dir)
    for png in EXPECTED_PNGS:
        p = out_dir / png
        assert p.is_file() and p.stat().st_size > 1000
    assert outputs["report"].is_file()

    html_text = outputs["report"].read_text(encoding="utf-8")
    for expected in ("alpha_tf", "beta_ssm", "0.6123", "0.8888", "NO_GO", "2/5", "syn_anom_fam"):
        assert expected in html_text, f"Missing synthetic token {expected!r} in report.html"

    leaked = ("qwen25_1p5b", "smollm2_1p7b", "mamba_1p4b", "0.2673", "0.7639", "0.7031", "anom_cf_geo_false_premise")
    for bad in leaked:
        assert bad not in html_text, f"Production string/metric leaked into synthetic HTML: {bad!r}"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {
            "schema_version": "legacy_v0",
            "mode": "eval",
            "ofat_preprocess_comparison": None,
            "auxiliary_6w_atlas": {"loaded": False},
        },
        {
            "schema_version": "exp17_pilot.v1",
            "mode": "pilot",
            "selected_depth_pct": 50.0,
            "pilot_diagnostics": {
                "depth_summary_normal": {
                    "0": {"depth_pct": 0.0, "mean_raw_cal": 0.80, "mean_surface_controlled_cal": 0.0},
                    "50": {"depth_pct": 50.0, "mean_raw_cal": 0.55, "mean_surface_controlled_cal": 0.25},
                }
            },
            "auxiliary_6w_atlas": {"loaded": False},
        },
    ],
)
def test_minimal_legacy_and_pilot_fallbacks(tmp_path: Path, payload: dict[str, Any]) -> None:
    summary_path = tmp_path / "fallback_summary.json"
    out_dir = tmp_path / "out"
    summary_path.write_text(json.dumps(payload), encoding="utf-8")

    outputs = render_all_exp17_llm_microscope_artifacts(summary_path, out_dir)
    for png in EXPECTED_PNGS:
        p = out_dir / png
        assert p.is_file() and p.stat().st_size > 1000
    assert outputs["report"].is_file()
    html_text = outputs["report"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4


def test_signed_zero_normalization(tmp_path: Path) -> None:
    summary_path = tmp_path / "neg_zero.json"
    out_dir = tmp_path / "out"
    summary_path.write_text(json.dumps(_make_synthetic_exp17_summary(neg_zero=True)), encoding="utf-8")

    outputs = render_all_exp17_llm_microscope_artifacts(summary_path, out_dir)
    html_text = outputs["report"].read_text(encoding="utf-8")
    assert "-0.000" not in html_text
    assert "-0.00" not in html_text


def test_cli_render_only_preserves_summary_sha256(tmp_path: Path) -> None:
    summary_path = tmp_path / "cli_summary.json"
    out_dir = tmp_path / "cli_out"
    summary_path.write_text(json.dumps(_make_synthetic_exp17_summary()), encoding="utf-8")
    hash_before = _sha256(summary_path)

    rc = main(
        [
            "--summary-json",
            str(summary_path),
            "--out-dir",
            str(out_dir),
            "--render-only",
        ]
    )
    assert rc == 0
    assert _sha256(summary_path) == hash_before
    for png in EXPECTED_PNGS:
        assert (out_dir / png).is_file() and (out_dir / png).stat().st_size > 1000
    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4


def test_pure_numpy_auroc_exact_cases() -> None:
    assert _auroc_numpy([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert _auroc_numpy([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    assert _auroc_numpy([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert _auroc_numpy([0, 1, 0, 1], [1.0, 1.0, 2.0, 2.0]) == pytest.approx(0.5)
    assert _auroc_numpy([0, 0], [0.1, 0.2]) is None
    assert _auroc_numpy([], []) is None
