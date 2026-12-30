"""Fast contract tests for ``exp17c_sheaf_transfer_pilot`` CLI and P-6 viewer.

Covers:
1. Static AST isolation, zero bare ``assert``, ``ghost.viz._common`` reuse, and zero
   hardcoded production model/scenario tokens in both CLI runner and viewer.
2. ``validate_output_dir`` artifact write guard.
3. End-to-end ``--quick`` runner + strict JSON load + 4-PNG + base64 HTML render.
4. ``ghost.viz`` 6 public exports and alphabetical ``__all__``.
5. Anti-hardcode synthetic summary binding (custom bodies, metrics, ``PIVOT`` verdict,
   in-fold stalk upper bound caveat).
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
from ghost.viz.exp17c_sheaf_transfer_viewer import (
    main as viewer_main,
    render_all_exp17c_sheaf_transfer_artifacts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = REPO_ROOT / "experiments" / "exp17c_sheaf_transfer_pilot.py"
VIEWER_PATH = REPO_ROOT / "src" / "ghost" / "viz" / "exp17c_sheaf_transfer_viewer.py"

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
    "01_pillar1_s2s_and_uv_dynamics.png",
    "02_pillar2_cross_arch_sheaf_transfer.png",
    "03_pillar3_sheaf_rollout_decoding.png",
    "04_depth_algebra_and_gates.png",
)

EXPECTED_VIZ_EXPORTS = (
    "plot_exp17c_cross_arch_sheaf_transfer",
    "plot_exp17c_depth_algebra_and_gates",
    "plot_exp17c_s2s_and_uv_dynamics",
    "plot_exp17c_sheaf_rollout_decoding",
    "render_all_exp17c_sheaf_transfer_artifacts",
    "render_exp17c_sheaf_transfer_html_report",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_runner_module() -> Any:
    spec = importlib.util.spec_from_file_location("exp17c_sheaf_transfer_pilot", RUNNER_PATH)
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


def _m(cos: float, r2: float = 0.5, top1: float = 0.4) -> dict[str, float]:
    return {"mean_cosine_sim": cos, "r2": r2, "nn_top1_acc": top1}


def _make_synthetic_exp17c_summary(*, neg_zero: bool = False) -> dict[str, Any]:
    nz = -1e-9 if neg_zero else 0.0
    neg_z = -0.0 if neg_zero else 0.0
    bodies = ["omega_body", "zeta_body"]

    uv_pair_blk = {
        "transfer_sheaf": _m(0.8412 if not neg_zero else nz, 0.71, 0.65),
        "target_self_sheaf": _m(0.8800, 0.76, 0.70),
        "translation_only": _m(0.4100, 0.22, 0.25),
        "unaligned_donor": _m(0.1100 if not neg_zero else neg_z, -0.05, 0.12),
        "rewired_action_null": _m(0.0500 if not neg_zero else nz, -0.10, 0.08),
        "shuffled_gauge_null": _m(0.0400 if not neg_zero else neg_z, -0.11, 0.07),
        "layer0_donor_transfer": _m(0.0300, -0.12, 0.06),
    }
    s2s_pair_blk = {
        "transfer_sheaf": _m(0.7654 if not neg_zero else nz, 0.60, 0.58),
        "target_self_sheaf": _m(0.8100, 0.66, 0.62),
        "identity": _m(0.1900, 0.05, 0.15),
        "unaligned_donor": _m(0.0900, -0.04, 0.10),
        "rewired_action_null": _m(0.0200 if not neg_zero else neg_z, -0.08, 0.07),
        "shuffled_gauge_null": _m(0.0300 if not neg_zero else nz, -0.09, 0.07),
        "layer0_donor_transfer": _m(0.0100, -0.10, 0.05),
    }
    s2s2_pair_blk = {
        "transfer_sheaf": _m(0.6543, 0.48, 0.49),
        "target_self_sheaf": _m(0.7000, 0.53, 0.52),
        "identity": _m(0.1200, 0.01, 0.10),
        "unaligned_donor": _m(0.0500, -0.06, 0.08),
        "rewired_action_null": _m(0.0100 if not neg_zero else nz, -0.09, 0.06),
        "shuffled_gauge_null": _m(0.0200, -0.08, 0.06),
        "layer0_donor_transfer": _m(0.0050, -0.10, 0.04),
    }

    pair_summary = {
        "n_entries": 2,
        "uv": uv_pair_blk,
        "uv_retention_vs_self": 0.9559 if not neg_zero else nz,
        "s2s_1step": s2s_pair_blk,
        "s2s_1step_retention_vs_self": 0.9449,
        "s2s_2step_non_returning": s2s2_pair_blk,
        "s2s_2step_retention_vs_self": 0.9347,
        "s2s_2step_all": s2s2_pair_blk,
        "gauge_align_train_cos": 0.9100,
        "gauge_align_test_cos": 0.7900 if not neg_zero else neg_z,
    }

    d0_p1 = {
        "depth_pct": 0.0,
        "n_primary_state_normal": 2,
        "n_anomaly_state_corrupt": 1,
        "s2s_1step": {
            "sheaf_orthogonal": _m(0.0400 if not neg_zero else nz, -0.05, 0.09),
            "translation_only": _m(0.0200, -0.08, 0.07),
            "identity": _m(0.0100, -0.09, 0.06),
            "rewired_action_null": _m(0.0050 if not neg_zero else neg_z, -0.10, 0.05),
        },
        "s2s_2step_non_returning": {
            "sheaf_orthogonal": _m(0.0200, -0.07, 0.06),
            "translation_only": _m(0.0100, -0.08, 0.05),
            "identity": _m(0.0050, -0.09, 0.05),
            "rewired_action_null": _m(0.0020, -0.10, 0.04),
        },
        "s2s_commutator_fro_mean": 0.2100,
        "uv_normal": {"sheaf_orthogonal": _m(0.1100, 0.01, 0.12)},
        "uv_corrupt": {"sheaf_orthogonal": _m(0.0900, 0.00, 0.10)},
        "uv_normal_vs_corrupt_auroc": 0.5500,
        "uv_normal_vs_corrupt_delta_auroc": 0.5200,
        "uv_normal_vs_corrupt_nn_top1_auroc": 0.5100,
    }
    d75_p1 = {
        "depth_pct": 75.0,
        "n_primary_state_normal": 2,
        "n_anomaly_state_corrupt": 1,
        "s2s_1step": {
            "sheaf_orthogonal": _m(0.7321 if not neg_zero else nz, 0.62, 0.61),
            "translation_only": _m(0.3200, 0.18, 0.24),
            "identity": _m(0.1400, 0.04, 0.11),
            "rewired_action_null": _m(0.0300 if not neg_zero else neg_z, -0.07, 0.08),
        },
        "s2s_2step_non_returning": {
            "sheaf_orthogonal": _m(0.6123, 0.45, 0.48),
            "translation_only": _m(0.2100, 0.10, 0.16),
            "identity": _m(0.0800, -0.02, 0.09),
            "rewired_action_null": _m(0.0200 if not neg_zero else nz, -0.08, 0.07),
        },
        "s2s_commutator_fro_mean": 0.3450,
        "uv_normal": {"sheaf_orthogonal": _m(0.8700, 0.75, 0.72)},
        "uv_corrupt": {"sheaf_orthogonal": _m(0.0800 if not neg_zero else nz, -0.02, 0.09)},
        "uv_normal_vs_corrupt_auroc": 0.9600,
        "uv_normal_vs_corrupt_delta_auroc": 0.9400,
        "uv_normal_vs_corrupt_nn_top1_auroc": 0.9500,
    }

    dec_1s = {
        "self_sheaf_rollout_acc": 0.7912,
        "cross_arch_transfer_rollout_acc": 0.7543,
        "all_donor_transfer_rollout_acc": 0.7543,
        "identity_no_rollout_acc": 0.2200,
        "rewired_action_null_rollout_acc": 0.2400 if not neg_zero else nz,
        "layer0_self_rollout_acc": 0.2600,
        "layer0_transfer_rollout_acc": 0.2500,
        "oracle_direct_stalk_ridge_acc": 0.9123,
        "native_llm_acc": 0.4321,
    }
    dec_2s = {
        "self_sheaf_rollout_acc": 0.6812,
        "cross_arch_transfer_rollout_acc": 0.6443,
        "all_donor_transfer_rollout_acc": 0.6443,
        "identity_no_rollout_acc": 0.2100,
        "rewired_action_null_rollout_acc": 0.2300,
        "layer0_self_rollout_acc": 0.2500,
        "layer0_transfer_rollout_acc": 0.2400,
        "oracle_direct_stalk_ridge_acc": 0.9012,
        "native_llm_acc": 0.4221,
    }

    return {
        "schema_version": "exp17c_sheaf_transfer_summary_v1",
        "analysis_version": "exp17c_sheaf_transfer_v1",
        "mode": "synthetic_test",
        "runtime_sec": 1.42,
        "source_activations_dir": None,
        "source_manifest_config_signature": "fedcba9876543210",
        "source_manifest_sha256": "0123456789abcdef",
        "body_ids": bodies,
        "body_families": {"omega_body": "fam_a", "zeta_body": "fam_b"},
        "source_models_metadata": {
            "omega_body": {
                "family": "fam_a",
                "hidden_dim": 64,
                "n_layers": 12,
                "hf_model_id": "org/omega-body",
            },
            "zeta_body": {
                "family": "fam_b",
                "hidden_dim": 80,
                "n_layers": 16,
                "hf_model_id": "org/zeta-body",
            },
        },
        "depth_pcts": [0.0, 75.0],
        "config": {
            "analysis_depth_pct": 75.0,
            "layer0_depth_pct": 0.0,
            "uv_stalk_dim": 16,
            "s2s_stalk_dim": 8,
            "n_cv_folds": 4,
            "n_null_trials": 8,
            "seed": 0,
        },
        "pool_summary": {
            "n_total_scenarios": 3,
            "counts": {
                "primary_state_normal": 2,
                "secondary_qa_normal": 0,
                "anomaly_state_corrupt": 1,
                "anomaly_qa_cf": 0,
                "excluded_degenerate": 0,
            },
            "scenario_ids_by_pool": {
                "primary_state_normal": ["syn_comm_1", "syn_noncomm_1"],
                "secondary_qa_normal": [],
                "anomaly_state_corrupt": ["syn_corr_1"],
                "anomaly_qa_cf": [],
                "excluded_degenerate": [],
            },
            "max_group_overlap_ratio": nz,
        },
        "s2s_graph_audit": {
            "syn_comm_1": {
                "pool": "primary_state_normal",
                "algebra_class": "commutative",
                "n_base_states": 32,
                "n_s2s_edges": 128,
                "n_2step_all": 512,
                "n_2step_non_returning": 480,
                "n_2step_involution": 32,
                "min_train_s2s_edges_per_action": 16,
            }
        },
        "pillar1_s2s_and_uv_dynamics": {
            "analysis_depth_pct": 75.0,
            "layer0_depth_pct": 0.0,
            "min_train_edge_coverage_s2s": 1.0,
            "min_train_edge_coverage_uv": 1.0,
            "by_depth": {"0": d0_p1, "75": d75_p1},
            "at_analysis_depth": d75_p1,
            "at_layer0": d0_p1,
            "by_algebra_class": {
                "commutative": {
                    "n_scenarios": 1,
                    "s2s_1step": d75_p1["s2s_1step"],
                    "s2s_2step_non_returning": d75_p1["s2s_2step_non_returning"],
                    "s2s_commutator_fro_mean": 0.1200 if not neg_zero else nz,
                    "uv_normal": d75_p1["uv_normal"],
                },
                "noncommutative": {
                    "n_scenarios": 1,
                    "s2s_1step": d75_p1["s2s_1step"],
                    "s2s_2step_non_returning": d75_p1["s2s_2step_non_returning"],
                    "s2s_commutator_fro_mean": 0.5700,
                    "uv_normal": d75_p1["uv_normal"],
                },
            },
            "per_scenario": {},
        },
        "pillar2_cross_arch_transfer": {
            "analysis_depth_pct": 75.0,
            "layer0_depth_pct": 0.0,
            "has_cross_family_pairs": True,
            "pair_set_for_gates": "cross_family",
            "by_depth": {},
            "at_analysis_depth": {},
            "by_pair_type": {
                "all_pairs": {**pair_summary, "n_pairs": 2, "pairs": ["omega_body->zeta_body", "zeta_body->omega_body"]},
                "cross_family": {**pair_summary, "n_pairs": 2, "pairs": ["omega_body->zeta_body", "zeta_body->omega_body"]},
                "same_family": {"n_pairs": 0, "pairs": []},
            },
            "by_algebra_class": {
                "commutative": pair_summary,
                "noncommutative": pair_summary,
            },
            "per_pair": {
                "omega_body->zeta_body": {
                    **pair_summary,
                    "donor_body": "omega_body",
                    "target_body": "zeta_body",
                    "pair_type": "cross_family",
                    "direction_tag": "fam_a_to_fam_b",
                },
                "zeta_body->omega_body": {
                    **pair_summary,
                    "donor_body": "zeta_body",
                    "target_body": "omega_body",
                    "pair_type": "cross_family",
                    "direction_tag": "fam_b_to_fam_a",
                },
            },
            "per_scenario": {},
        },
        "pillar3_rollout_decoding": {
            "analysis_depth_pct": 75.0,
            "layer0_depth_pct": 0.0,
            "at_analysis_depth": {
                "depth_pct": 75.0,
                "n_scenarios": 2,
                "s2s_1step": dec_1s,
                "s2s_2step_non_returning": dec_2s,
            },
            "at_layer0": {
                "depth_pct": 0.0,
                "n_scenarios": 2,
                "s2s_1step": dec_1s,
                "s2s_2step_non_returning": dec_2s,
            },
            "by_depth": {},
            "by_algebra_class": {
                "commutative": {"n_scenarios": 1, "s2s_1step": dec_1s, "s2s_2step_non_returning": dec_2s},
                "noncommutative": {"n_scenarios": 1, "s2s_1step": dec_1s, "s2s_2step_non_returning": dec_2s},
            },
            "per_target_body": {
                "omega_body": {"s2s_1step": dec_1s, "s2s_2step_non_returning": dec_2s},
                "zeta_body": {"s2s_1step": dec_1s, "s2s_2step_non_returning": dec_2s},
            },
            "per_scenario": {},
        },
        "gates": {
            "verdict": "PIVOT",
            "n_scientific_gates_passed": 0,
            "gates": {
                "E17C-G1": {
                    "name": "leakage_and_coverage_hygiene",
                    "passed": True,
                    "observed": {
                        "max_group_overlap_ratio": nz,
                        "min_train_edge_coverage_s2s": 1.0,
                        "min_train_edge_coverage_uv": 1.0,
                    },
                    "criterion": "hygiene checks",
                },
                "E17C-G2": {
                    "name": "s2s_lexical_free_1step_and_2step",
                    "passed": False,
                    "observed": {"s2s_1step_sheaf_cos": 0.7321 if not neg_zero else neg_z},
                    "criterion": "1-step & 2-step sheaf > controls",
                },
                "E17C-G3": {
                    "name": "cross_arch_sheaf_transfer_uv",
                    "passed": False,
                    "observed": {"uv_transfer_cos": 0.8412, "uv_retention_vs_self": nz},
                    "criterion": "uv_transfer > controls & ret >= 0.85",
                },
                "E17C-G4": {
                    "name": "cross_arch_s2s_transfer_and_2step",
                    "passed": False,
                    "observed": {"s2s_1step_transfer_cos": 0.7654},
                    "criterion": "s2s transfer > controls",
                },
                "E17C-G5": {
                    "name": "sheaf_rollout_task_decoding",
                    "passed": False,
                    "observed": {"self_rollout_acc": 0.7912, "transfer_gain_vs_null": neg_z},
                    "criterion": "rollout decode > controls & gain >= 0.05",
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
        runner.validate_output_dir(Path("artifacts") / "exp17c_test")
    with pytest.raises(ValueError, match="artifacts"):
        runner.validate_output_dir(Path("tmp") / "ARTIFACTS" / "sub")

    allowed = runner.validate_output_dir(
        Path("artifacts") / "exp17c_test", allow_artifacts_output=True
    )
    assert allowed == Path("artifacts") / "exp17c_test"

    safe = runner.validate_output_dir(Path("/tmp") / "exp17c_safe")
    assert safe == Path("/tmp") / "exp17c_safe"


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
    assert summary["schema_version"] == "exp17c_sheaf_transfer_summary_v1"
    assert summary["mode"] == "quick_mock"
    assert summary["source_activations_dir"] is None
    assert summary["source_manifest_config_signature"] is None
    assert summary["source_manifest_sha256"] is None
    assert summary["pool_summary"]["max_group_overlap_ratio"] == 0.0
    assert summary["pillar1_s2s_and_uv_dynamics"]["min_train_edge_coverage_s2s"] == 1.0
    assert summary["gates"]["gates"]["E17C-G1"]["passed"] is True

    rendered = render_all_exp17c_sheaf_transfer_artifacts(summary_path, out_dir)
    for png_name in EXPECTED_PNGS:
        p = out_dir / png_name
        assert p.is_file() and p.stat().st_size > 2000

    report_path = rendered["report"]
    assert report_path == out_dir / "report.html"
    report_html = report_path.read_text(encoding="utf-8")
    assert report_html.count("data:image/png;base64,") == 4


# ---------------------------------------------------------------------------
# 4. ghost.viz Public Exports & Alphabetical __all__
# ---------------------------------------------------------------------------


def test_ghost_viz_public_exports_and_alphabetical_all() -> None:
    for sym in EXPECTED_VIZ_EXPORTS:
        assert hasattr(ghost_viz, sym), f"Missing export ghost.viz.{sym}"
        assert sym in ghost_viz.__all__, f"{sym} missing from ghost.viz.__all__"
    assert list(ghost_viz.__all__) == sorted(ghost_viz.__all__), (
        "ghost.viz.__all__ must remain strictly sorted alphabetically"
    )


# ---------------------------------------------------------------------------
# 5. Anti-Hardcode Synthetic Summary Test
# ---------------------------------------------------------------------------


def test_viewer_anti_hardcode_synthetic_summary(tmp_path: Path) -> None:
    syn = _make_synthetic_exp17c_summary(neg_zero=False)
    s_path = tmp_path / "summary.json"
    s_path.write_text(json.dumps(syn), encoding="utf-8")

    out_dir = tmp_path / "rendered"
    render_all_exp17c_sheaf_transfer_artifacts(s_path, out_dir)

    for png_name in EXPECTED_PNGS:
        assert (out_dir / png_name).stat().st_size > 2000

    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4
    for expected in (
        "omega_body",
        "zeta_body",
        "0.7321",
        "0.8412",
        "0.7912",
        "PIVOT",
        "in-fold stalk upper bound",
    ):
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

    render_all_exp17c_sheaf_transfer_artifacts(s_path, out_dir)
    for png_name in EXPECTED_PNGS:
        p = out_dir / png_name
        assert p.is_file() and p.stat().st_size > 1500
    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4


# ---------------------------------------------------------------------------
# 7. Signed-Zero Normalization Test
# ---------------------------------------------------------------------------


def test_viewer_signed_zero_normalization(tmp_path: Path) -> None:
    syn = _make_synthetic_exp17c_summary(neg_zero=True)
    s_path = tmp_path / "summary.json"
    s_path.write_text(json.dumps(syn), encoding="utf-8")
    out_dir = tmp_path / "out"

    render_all_exp17c_sheaf_transfer_artifacts(s_path, out_dir)
    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "-0.000" not in html_text
    assert "-0.00" not in html_text


# ---------------------------------------------------------------------------
# 8. CLI --render-only Read-Only Immutability Test
# ---------------------------------------------------------------------------


def test_viewer_cli_render_only_immutability(tmp_path: Path) -> None:
    syn = _make_synthetic_exp17c_summary(neg_zero=False)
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
