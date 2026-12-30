"""Fast contract tests for ``exp17b_ghost_projection_pilot`` CLI and P-6 viewer.

Covers:
1. Static AST isolation, zero bare ``assert``, ``ghost.viz._common`` reuse, and zero
   hardcoded production model/scenario tokens in both CLI runner and viewer.
2. ``validate_output_dir`` artifact write guard.
3. End-to-end ``--quick`` runner + strict JSON load + 4-PNG + base64 HTML render.
4. ``ghost.viz`` public exports and ``__all__``.
5. Anti-hardcode synthetic summary binding (custom bodies, metrics, ``PIVOT`` verdict).
6. Minimal / legacy / empty payload fallback rendering.
7. Signed-zero normalization (no ``-0.000`` / ``-0.00`` in ``report.html``).
8. CLI ``--render-only`` read-only SHA-256 immutability of ``summary.json``.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

import ghost.viz as ghost_viz
from ghost.probe import load_json_strict
from ghost.viz.exp17b_projection_viewer import (
    main as viewer_main,
    render_all_exp17b_projection_artifacts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = REPO_ROOT / "experiments" / "exp17b_ghost_projection_pilot.py"
VIEWER_PATH = REPO_ROOT / "src" / "ghost" / "viz" / "exp17b_projection_viewer.py"

RUNNER_FORBIDDEN_IMPORTS = ("torch", "transformers", "scipy", "sklearn", "pickle")
VIEWER_FORBIDDEN_IMPORTS = (
    "ghost.worlds",
    "scipy",
    "pickle",
    "torch",
    "transformers",
    "ghost.probe",
)
FORBIDDEN_HARDCODE_TOKENS = ("qwen", "mamba", "smollm", "anom_halluc")

EXPECTED_PNGS = (
    "01_pillar1_depth_readout_gap.png",
    "02_pillar2_pure_ghost_background.png",
    "03_pillar3_lomo_spectral_projection.png",
    "04_pillar4_sheaf_and_gates.png",
)

EXPECTED_VIZ_EXPORTS = (
    "plot_pillar1_depth_readout_gap",
    "plot_pillar2_pure_ghost_background",
    "plot_pillar3_lomo_spectral_projection",
    "plot_pillar4_sheaf_and_gates",
    "render_all_exp17b_projection_artifacts",
    "render_exp17b_projection_html_report",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_runner_module() -> Any:
    spec = importlib.util.spec_from_file_location("exp17b_ghost_projection_pilot", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _collect_imports(tree: ast.AST) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def _make_synthetic_exp17b_summary(*, neg_zero: bool = False) -> dict[str, Any]:
    nz = -1e-9 if neg_zero else 0.0
    neg_z = -0.0 if neg_zero else 0.0
    bodies = ["alpha_body", "beta_body"]

    return {
        "schema_version": "exp17b_projection_summary_v1",
        "analysis_version": "exp17b_projection_v1",
        "mode": "synthetic_test",
        "runtime_sec": 1.23,
        "source_activations_dir": None,
        "source_manifest_config_signature": "abcdef1234567890",
        "source_manifest_sha256": "0123456789abcdef",
        "body_ids": bodies,
        "body_families": {"alpha_body": "fam_x", "beta_body": "fam_y"},
        "source_models_metadata": {
            "alpha_body": {
                "family": "fam_x",
                "hidden_dim": 64,
                "n_layers": 12,
                "hf_model_id": "org/alpha-body",
            },
            "beta_body": {
                "family": "fam_y",
                "hidden_dim": 96,
                "n_layers": 16,
                "hf_model_id": "org/beta-body",
            },
        },
        "depth_pcts": [0.0, 50.0, 100.0],
        "config": {
            "analysis_depth_pct": 50.0,
            "layer0_depth_pct": 0.0,
            "lomo_default_lambda": 1.0,
            "lomo_lambda_grid": [0.0, 0.5, 1.0, 2.0],
        },
        "pool_summary": {
            "n_total_scenarios": 3,
            "counts": {
                "primary_state_normal": 1,
                "secondary_qa_normal": 1,
                "anomaly_state_corrupt": 1,
                "anomaly_qa_cf": 0,
                "excluded_degenerate": 0,
            },
            "scenario_ids_by_pool": {
                "primary_state_normal": ["syn_prim_1"],
                "secondary_qa_normal": ["syn_qa_1"],
                "anomaly_state_corrupt": ["syn_corr_1"],
                "anomaly_qa_cf": [],
                "excluded_degenerate": [],
            },
            "max_group_overlap_ratio": nz,
        },
        "pillar1_depth_readout": {
            "by_pool": {
                "primary_state_normal": {
                    "n_scenarios": 1,
                    "mean_majority_acc": 0.25,
                    "mean_uniform_chance_acc": 0.25,
                    "mean_by_depth": {"0": 0.31, "50": 0.7321, "100": 0.65},
                    "mean_analysis_depth_ridge_acc": 0.7321,
                    "mean_layer0_ridge_acc": 0.31,
                    "mean_native_llm_acc": 0.42,
                    "mean_gap_vs_native": 0.3121 if not neg_zero else nz,
                    "mean_gap_vs_d0": 0.4221 if not neg_zero else neg_z,
                    "mean_label_permuted_null_acc": 0.24 if not neg_zero else nz,
                },
                "secondary_qa_normal": {
                    "n_scenarios": 1,
                    "mean_majority_acc": 0.25,
                    "mean_analysis_depth_ridge_acc": 0.61,
                    "mean_layer0_ridge_acc": 0.35,
                    "mean_native_llm_acc": 0.40,
                    "mean_gap_vs_native": 0.21,
                    "mean_gap_vs_d0": 0.26,
                    "mean_label_permuted_null_acc": 0.25,
                },
                "anomaly_state_corrupt": {
                    "n_scenarios": 1,
                    "mean_majority_acc": 0.25,
                    "mean_analysis_depth_ridge_acc": 0.29,
                    "mean_layer0_ridge_acc": 0.27,
                    "mean_native_llm_acc": 0.25,
                    "mean_gap_vs_native": 0.04,
                    "mean_gap_vs_d0": 0.02,
                    "mean_label_permuted_null_acc": 0.25,
                },
                "anomaly_qa_cf": {"n_scenarios": 0},
            },
            "per_scenario": {
                "syn_prim_1": {
                    "scenario_id": "syn_prim_1",
                    "pool": "primary_state_normal",
                    "per_body": {
                        "alpha_body": {
                            "by_depth": {
                                "0": {"depth_pct": 0.0, "ridge_acc": 0.30},
                                "50": {"depth_pct": 50.0, "ridge_acc": 0.7321},
                                "100": {"depth_pct": 100.0, "ridge_acc": 0.64},
                            },
                            "analysis_depth_ridge_acc": 0.7321,
                            "layer0_ridge_acc": 0.30,
                            "native_llm_acc": 0.41,
                            "gap_vs_native": 0.3221 if not neg_zero else nz,
                            "gap_vs_d0": 0.4321,
                            "label_permuted_null_acc": 0.24,
                        },
                        "beta_body": {
                            "by_depth": {
                                "0": {"depth_pct": 0.0, "ridge_acc": 0.32},
                                "50": {"depth_pct": 50.0, "ridge_acc": 0.7321},
                                "100": {"depth_pct": 100.0, "ridge_acc": 0.66},
                            },
                            "analysis_depth_ridge_acc": 0.7321,
                            "layer0_ridge_acc": 0.32,
                            "native_llm_acc": 0.43,
                            "gap_vs_native": 0.3021,
                            "gap_vs_d0": 0.4121,
                            "label_permuted_null_acc": 0.24,
                        },
                    },
                },
            },
        },
        "pillar2_pure_ghost": {
            "by_pool": {
                "primary_state_normal": {
                    "n_scenarios": 1,
                    "n_controlled_collapsed": 0,
                    "mean_majority_acc": 0.25,
                    "mean_controlled_harmonic_acc": 0.62,
                    "mean_inductive_controlled_harmonic_acc": 0.58,
                    "mean_controlled_eigenmap_acc": 0.56,
                    "mean_raw_harmonic_acc": 0.64,
                    "mean_single_body_harmonic_acc": 0.59,
                    "mean_layer0_graph_harmonic_acc": 0.33,
                    "mean_rewired_null_harmonic_acc": 0.25,
                    "mean_gain_vs_rewired_null_harmonic": 0.37 if not neg_zero else nz,
                    "mean_gain_vs_layer0_harmonic": 0.29 if not neg_zero else neg_z,
                },
                "secondary_qa_normal": {"n_scenarios": 0},
                "anomaly_state_corrupt": {"n_scenarios": 0},
                "anomaly_qa_cf": {"n_scenarios": 0},
            },
            "per_scenario": {
                "syn_prim_1": {
                    "scenario_id": "syn_prim_1",
                    "pool": "primary_state_normal",
                    "controlled_harmonic_acc": 0.62,
                    "rewired_null_harmonic_acc": 0.25,
                },
                "syn_corr_1": {
                    "scenario_id": "syn_corr_1",
                    "pool": "anomaly_state_corrupt",
                    "controlled_harmonic_acc": 0.27,
                    "rewired_null_harmonic_acc": 0.26,
                },
            },
        },
        "pillar3_lomo_projection": {
            "by_pool": {
                "primary_state_normal": {
                    "n_scenarios": 1,
                    "mean_unprojected_acc": 0.70,
                    "mean_lomo_controlled_acc": 0.8123,
                    "mean_inductive_lomo_controlled_acc": 0.76,
                    "mean_self_controlled_acc": 0.78,
                    "mean_layer0_graph_lomo_acc": 0.68,
                    "mean_rewired_null_lomo_acc": 0.66,
                    "mean_gain_vs_unprojected": 0.1123 if not neg_zero else nz,
                    "mean_gain_vs_rewired_null": 0.1523,
                    "mean_gain_vs_layer0": 0.1323,
                    "mean_lambda_sweep": {"0": 0.70, "0.5": 0.77, "1": 0.8123, "2": 0.79},
                },
                "secondary_qa_normal": {"n_scenarios": 0},
                "anomaly_state_corrupt": {"n_scenarios": 0},
                "anomaly_qa_cf": {"n_scenarios": 0},
            },
            "per_scenario": {
                "syn_prim_1": {
                    "scenario_id": "syn_prim_1",
                    "pool": "primary_state_normal",
                    "per_target_body": {
                        "alpha_body": {
                            "target_body": "alpha_body",
                            "target_family": "fam_x",
                            "donor_families": ["fam_y"],
                            "all_donors_cross_family": True,
                            "any_donor_cross_family": True,
                            "unprojected_acc": 0.69,
                            "lomo_controlled_acc": 0.8123,
                            "inductive_lomo_controlled_acc": 0.75,
                            "rewired_null_lomo_acc": 0.65,
                            "layer0_graph_lomo_acc": 0.67,
                            "self_controlled_acc": 0.77,
                        },
                        "beta_body": {
                            "target_body": "beta_body",
                            "target_family": "fam_y",
                            "donor_families": ["fam_x"],
                            "all_donors_cross_family": True,
                            "any_donor_cross_family": True,
                            "unprojected_acc": 0.71,
                            "lomo_controlled_acc": 0.8123,
                            "inductive_lomo_controlled_acc": 0.77,
                            "rewired_null_lomo_acc": 0.67,
                            "layer0_graph_lomo_acc": 0.69,
                            "self_controlled_acc": 0.79,
                        },
                    },
                },
            },
        },
        "pillar4_sheaf_generalization": {
            "n_primary_state_normal": 1,
            "n_anomaly_state_corrupt": 1,
            "min_train_edge_coverage": 1.0,
            "normal_vs_corrupt_auroc": 0.91,
            "normal_summary": {
                "sheaf_orthogonal_cosine": 0.74,
                "translation_only_cosine": 0.51,
                "raw_identity_cosine": 0.42,
                "rewired_action_null_cosine": 0.12 if not neg_zero else nz,
                "delta_vs_translation_cosine": 0.23 if not neg_zero else neg_z,
                "sheaf_orthogonal_nn_top1_acc": 0.68,
            },
            "corrupt_summary": {
                "sheaf_orthogonal_cosine": 0.08 if not neg_zero else nz,
                "translation_only_cosine": 0.05,
                "raw_identity_cosine": 0.04,
                "rewired_action_null_cosine": 0.01,
                "delta_vs_translation_cosine": 0.03,
                "sheaf_orthogonal_nn_top1_acc": 0.11,
            },
        },
        "gates": {
            "verdict": "PIVOT",
            "n_scientific_gates_passed": 0,
            "gates": {
                "E17B-G1": {
                    "name": "leakage_and_null_hygiene",
                    "passed": True,
                    "observed": {"max_group_overlap_ratio": nz, "p4_min_train_edge_coverage": 1.0},
                    "criterion": "hygiene checks",
                },
                "E17B-G2": {
                    "name": "depth_readout_gap",
                    "passed": False,
                    "observed": {"p1_d50_ridge_acc": 0.7321, "gap_vs_native": nz},
                    "criterion": "gap >= 0.10",
                },
                "E17B-G3": {
                    "name": "pure_ghost_background_readout",
                    "passed": False,
                    "observed": {"p2_controlled_harmonic_acc": 0.62, "gain_vs_rewired_null": neg_z},
                    "criterion": "gain >= 0.10",
                },
                "E17B-G4": {
                    "name": "lomo_cross_arch_spectral_projection",
                    "passed": False,
                    "observed": {"p3_lomo_controlled_acc": 0.8123},
                    "criterion": "lomo > controls",
                },
                "E17B-G5": {
                    "name": "sheaf_transition_generalization_and_corruption",
                    "passed": False,
                    "observed": {"p4_normal_sheaf_cosine": 0.74, "p4_normal_vs_corrupt_auroc": 0.91},
                    "criterion": "sheaf > controls and AUROC >= 0.80",
                },
            },
        },
    }


# ---------------------------------------------------------------------------
# 1. Static AST Isolation & Zero Bare Asserts
# ---------------------------------------------------------------------------


def test_runner_static_ast_isolation_and_no_hardcodes() -> None:
    src = RUNNER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(RUNNER_PATH))

    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Bare assert found in runner at lines {bare_asserts}"

    imports = _collect_imports(tree)
    for mod in imports:
        for bad in RUNNER_FORBIDDEN_IMPORTS:
            assert mod != bad and not mod.startswith(f"{bad}."), (
                f"Forbidden import {mod!r} in {RUNNER_PATH}"
            )

    low = src.lower()
    for tok in FORBIDDEN_HARDCODE_TOKENS:
        assert tok not in low, f"Hardcoded token {tok!r} leaked in {RUNNER_PATH}"


def test_viewer_static_ast_isolation_common_reuse_and_no_hardcodes() -> None:
    src = VIEWER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(VIEWER_PATH))

    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Bare assert found in viewer at lines {bare_asserts}"

    imports = _collect_imports(tree)
    for mod in imports:
        for bad in VIEWER_FORBIDDEN_IMPORTS:
            assert mod != bad and not mod.startswith(f"{bad}."), (
                f"Forbidden import {mod!r} in {VIEWER_PATH}"
            )
    assert "ghost.viz._common" in imports, "Viewer must reuse ghost.viz._common helpers"

    low = src.lower()
    for tok in FORBIDDEN_HARDCODE_TOKENS:
        assert tok not in low, f"Hardcoded token {tok!r} leaked in {VIEWER_PATH}"


# ---------------------------------------------------------------------------
# 2. validate_output_dir Artifact Guard
# ---------------------------------------------------------------------------


def test_validate_output_dir_artifact_guard() -> None:
    runner = _load_runner_module()
    with pytest.raises(ValueError, match="artifacts"):
        runner.validate_output_dir(Path("artifacts") / "exp17b_test")
    with pytest.raises(ValueError, match="artifacts"):
        runner.validate_output_dir(Path("tmp") / "ARTIFACTS" / "sub")

    allowed = runner.validate_output_dir(
        Path("artifacts") / "exp17b_test", allow_artifacts_output=True
    )
    assert allowed == Path("artifacts") / "exp17b_test"

    safe = runner.validate_output_dir(Path("/tmp") / "exp17b_safe")
    assert safe == Path("/tmp") / "exp17b_safe"


# ---------------------------------------------------------------------------
# 3. End-to-End --quick Runner + Strict JSON + Viewer Render
# ---------------------------------------------------------------------------


def test_end_to_end_quick_runner_and_viewer_render(tmp_path: Path) -> None:
    runner = _load_runner_module()
    out_dir = tmp_path / "quick_run"
    rc = runner.main(["--quick", "--output-dir", str(out_dir)])
    assert rc == 0

    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    summary = load_json_strict(summary_path)
    assert summary["schema_version"] == "exp17b_projection_summary_v1"
    assert summary["mode"] == "quick_mock"
    assert summary["source_activations_dir"] is None
    assert summary["source_manifest_config_signature"] is None
    assert summary["source_manifest_sha256"] is None
    assert summary["pool_summary"]["max_group_overlap_ratio"] == 0.0
    assert summary["gates"]["gates"]["E17B-G1"]["passed"] is True

    rendered = render_all_exp17b_projection_artifacts(summary_path, out_dir)
    for png_name in EXPECTED_PNGS:
        p = out_dir / png_name
        assert p.is_file() and p.stat().st_size > 2000

    report_path = rendered["report"]
    assert report_path == out_dir / "report.html"
    report_html = report_path.read_text(encoding="utf-8")
    assert report_html.count("data:image/png;base64,") == 4


# ---------------------------------------------------------------------------
# 4. ghost.viz Public Exports
# ---------------------------------------------------------------------------


def test_ghost_viz_public_exports() -> None:
    for sym in EXPECTED_VIZ_EXPORTS:
        assert hasattr(ghost_viz, sym), f"Missing export ghost.viz.{sym}"
        assert sym in ghost_viz.__all__, f"{sym} missing from ghost.viz.__all__"


# ---------------------------------------------------------------------------
# 5. Anti-Hardcode Synthetic Summary Test
# ---------------------------------------------------------------------------


def test_viewer_anti_hardcode_synthetic_summary(tmp_path: Path) -> None:
    syn = _make_synthetic_exp17b_summary(neg_zero=False)
    s_path = tmp_path / "summary.json"
    s_path.write_text(json.dumps(syn), encoding="utf-8")

    out_dir = tmp_path / "rendered"
    render_all_exp17b_projection_artifacts(s_path, out_dir)

    for png_name in EXPECTED_PNGS:
        assert (out_dir / png_name).stat().st_size > 2000

    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4
    for expected in ("alpha_body", "beta_body", "0.7321", "0.8123", "PIVOT"):
        assert expected in html_text, f"Dynamic token {expected!r} missing from report.html"

    low = html_text.lower()
    for prod_tok in ("qwen25_1p5b", "smollm2_1p7b", "mamba_1p4b"):
        assert prod_tok not in low, f"Production token {prod_tok!r} leaked into synthetic report"


# ---------------------------------------------------------------------------
# 6. Minimal / Legacy / Empty Fallback Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"schema_version": "legacy_v0", "mode": "partial"},
        {
            "pool_summary": {"n_total_scenarios": 1, "counts": {"primary_state_normal": 1}},
            "gates": {"verdict": "INVALID", "gates": {}},
        },
    ],
)
def test_viewer_minimal_and_empty_fallbacks(tmp_path: Path, payload: dict[str, Any]) -> None:
    s_path = tmp_path / "summary.json"
    s_path.write_text(json.dumps(payload), encoding="utf-8")
    out_dir = tmp_path / "out"

    render_all_exp17b_projection_artifacts(s_path, out_dir)
    for png_name in EXPECTED_PNGS:
        p = out_dir / png_name
        assert p.is_file() and p.stat().st_size > 1500
    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4


# ---------------------------------------------------------------------------
# 7. Signed-Zero Normalization Test
# ---------------------------------------------------------------------------


def test_viewer_signed_zero_normalization(tmp_path: Path) -> None:
    syn = _make_synthetic_exp17b_summary(neg_zero=True)
    s_path = tmp_path / "summary.json"
    s_path.write_text(json.dumps(syn), encoding="utf-8")
    out_dir = tmp_path / "out"

    render_all_exp17b_projection_artifacts(s_path, out_dir)
    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "-0.000" not in html_text
    assert "-0.00" not in html_text


# ---------------------------------------------------------------------------
# 8. CLI --render-only Read-Only Immutability Test
# ---------------------------------------------------------------------------


def test_viewer_cli_render_only_immutability(tmp_path: Path) -> None:
    syn = _make_synthetic_exp17b_summary(neg_zero=False)
    s_path = tmp_path / "summary.json"
    s_path.write_text(json.dumps(syn, indent=2), encoding="utf-8")
    before = _sha256(s_path)

    out_dir = tmp_path / "cli_out"
    rc = viewer_main(
        [
            "--summary-json",
            str(s_path),
            "--out-dir",
            str(out_dir),
            "--render-only",
        ]
    )
    assert rc == 0
    assert _sha256(s_path) == before
    for png_name in EXPECTED_PNGS:
        assert (out_dir / png_name).is_file()
    assert (out_dir / "report.html").is_file()
