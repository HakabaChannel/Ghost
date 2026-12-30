"""Fast contract tests for ``exp17d_sheaf_steer`` Stage 2 analyzer, P-6 viewer, and Colab notebook.

Covers:
1. Static AST isolation, zero bare ``assert``, zero ``pickle``/``torch``/``transformers``/``scipy``/``sklearn``
   in both ``exp17d_sheaf_steer_analyze.py`` and ``exp17d_sheaf_steer_viewer.py``,
   zero hardcoded model/scenario tokens, and ``ghost.viz._common`` reuse.
2. ``validate_output_dir`` artifact write guard.
3. ``ghost.viz`` 6 new public exports and strict alphabetical ``__all__``.
4. End-to-end Stage 1 (``exp17d_sheaf_steer_run.py --mode quick --mock-models``) ->
   Stage 2 (``exp17d_sheaf_steer_analyze.py``) -> strict JSON load (``STRONG_GO``) ->
   4 PNGs (> 10 KB each) + standalone ``report.html`` (4 base64 PNGs, zero ``-0.000``/``-0.00``),
   plus Stage 2 ``--high-base-readout-threshold`` override and ``--no-render``.
5. ``--render-only`` read-only SHA-256 immutability of ``summary.json`` (analyzer + viewer CLI).
6. Anti-hardcode synthetic summary binding (custom bodies ``omega_body`` / ``zeta_body``,
   custom metrics, ``PIVOT`` verdict, zero production token leaks).
7. Minimal / legacy / empty summary fallback rendering without crash + signed-zero
   (``-1e-9``, ``-0.0``) sanitization check.
8. Colab notebook JSON structural validation (``nbformat`` 4.x, >= 5 cells referencing
   ``exp17d_sheaf_steer_run.py`` and ``exp17d_sheaf_steer_analyze.py``).
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import pytest

import ghost.viz as ghost_viz
from ghost.probe import (
    SHEAF_STEER_SUMMARY_SCHEMA_VERSION,
    load_json_strict,
)
from ghost.viz.exp17d_sheaf_steer_viewer import (
    main as viewer_main,
    render_all_exp17d_sheaf_steer_artifacts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE1_PATH = REPO_ROOT / "experiments" / "exp17d_sheaf_steer_run.py"
ANALYZER_PATH = REPO_ROOT / "experiments" / "exp17d_sheaf_steer_analyze.py"
VIEWER_PATH = REPO_ROOT / "src" / "ghost" / "viz" / "exp17d_sheaf_steer_viewer.py"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "exp17d_sheaf_steer_colab.ipynb"

ANALYZER_FORBIDDEN_IMPORTS = ("torch", "transformers", "scipy", "sklearn", "pickle")
VIEWER_FORBIDDEN_IMPORTS = (
    "ghost.worlds",
    "ghost.probe",
    "scipy",
    "sklearn",
    "pickle",
    "torch",
    "transformers",
)
FORBIDDEN_HARDCODE_TOKENS = ("qwen", "mamba", "smollm", "eval_noncomm_affine")

EXPECTED_PNGS = (
    "01_mode_a_causal_steering.png",
    "02_mode_b_live_repair.png",
    "03_alpha_sweep_and_readout_stratification.png",
    "04_hygiene_and_gates.png",
)

EXPECTED_VIZ_EXPORTS = (
    "plot_exp17d_alpha_sweep_and_readout_stratification",
    "plot_exp17d_hygiene_and_gates",
    "plot_exp17d_mode_a_causal_steering",
    "plot_exp17d_mode_b_live_repair",
    "render_all_exp17d_sheaf_steer_artifacts",
    "render_exp17d_sheaf_steer_html_report",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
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


def _m(
    mf: float,
    f_acc: float = 0.55,
    t_acc: float = 0.52,
    lpg: float = 0.45,
    ent: float = 0.12,
    kl: float = 0.08,
) -> dict[str, float]:
    return {
        "target_cand_acc": t_acc,
        "flip_target_cand_acc": f_acc,
        "base_cand_acc": 0.40,
        "flip_base_cand_acc": 0.35,
        "target_logprob_mean": -1.10,
        "target_logprob_gain": lpg,
        "margin_flip_all": mf * 0.95,
        "margin_flip": mf,
        "mean_entropy": 0.95,
        "entropy_shift_abs": ent,
        "mean_cand_kl_vs_base": kl,
    }


def _make_synthetic_exp17d_summary(*, neg_zero: bool = False) -> dict[str, Any]:
    nz = -1e-9 if neg_zero else 0.0
    neg_z = -0.0 if neg_zero else 0.0

    mode_a = {
        "oracle_full": _m(2.4100, 0.9100, 0.9000, 1.4000, 0.2500),
        "oracle_subspace_k8": _m(1.9234 if not neg_zero else nz, 0.8400, 0.8300, 1.1500, 0.2100),
        "oracle_subspace_k16": _m(2.0500, 0.8600, 0.8500, 1.2200, 0.2200),
        "self_sheaf": _m(1.4321 if not neg_zero else neg_z, 0.7200, 0.7100, 0.8800, 0.1800),
        "self_sheaf_k16": _m(1.5100, 0.7400, 0.7300, 0.9200, 0.1900),
        "cross_arch_transfer": _m(1.2345 if not neg_zero else nz, 0.6789, 0.6600, 0.7400, 0.1600),
        "cross_arch_transfer_k16": _m(1.2900, 0.6900, 0.6800, 0.7800, 0.1700),
        "unaligned_donor": _m(0.1100 if not neg_zero else neg_z, 0.2400, 0.2500, 0.0500, 0.1100),
        "shuffled_gauge_null": _m(0.0400 if not neg_zero else nz, 0.2100, 0.2200, 0.0100, 0.1000),
        "rewired_action_null": _m(-0.1200 if not neg_zero else neg_z, 0.1800, 0.1900, -0.0800, 0.1400),
        "layer0_donor_transfer": _m(0.0300, 0.2000, 0.2100, 0.0100, 0.0900),
        "norm_matched_random": _m(0.0200 if not neg_zero else nz, 0.1900, 0.2000, 0.0000, 0.1000),
        "no_intervention": _m(nz, 0.2000, 0.2200, neg_z, nz, nz),
    }
    mode_a2s = {
        "oracle_full": _m(2.1000, 0.8800),
        "oracle_subspace_k8": _m(1.6500, 0.7900),
        "self_2step": _m(1.1200, 0.6400),
        "cross_arch_transfer_2step": _m(0.9876 if not neg_zero else nz, 0.6100),
        "shuffled_gauge_null_2step": _m(0.0500 if not neg_zero else neg_z, 0.2200),
        "rewired_action_null_2step": _m(-0.0800, 0.1900),
        "norm_matched_random_2step": _m(0.0100, 0.2000),
        "no_intervention": _m(nz, 0.2000, 0.2000, neg_z, nz, nz),
    }
    mode_b = {
        "no_intervention": _m(nz, 0.3100, 0.3100, neg_z, nz, nz),
        "mean_shift_only": _m(0.2500, 0.3600, 0.3600, 0.1400, 0.0900),
        "stalk_only_self": _m(0.4100, 0.4300, 0.4300, 0.2200, 0.1300),
        "stalk_only_transfer": _m(0.3800, 0.4100, 0.4100, 0.1900, 0.1200),
        "self_sheaf_repair": _m(1.3100, 0.7400, 0.7400, 0.8900, 0.1700),
        "cross_arch_transfer_repair": _m(1.1800, 0.7123, 0.7123, 0.7900 if not neg_zero else nz, 0.1600),
        "rewired_action_null_repair": _m(-0.1500, 0.2500, 0.2500, -0.1000 if not neg_zero else neg_z, 0.1400),
        "shuffled_gauge_null_repair": _m(0.0500, 0.3200, 0.3200, 0.0200, 0.1200),
        "norm_matched_random_repair": _m(0.0200, 0.3000, 0.3000, 0.0100, 0.1100),
        "oracle_subspace_repair": _m(1.8500, 0.8300, 0.8300, 1.1200, 0.2000),
        "oracle_full_repair": _m(2.3500, 0.9100, 0.9100, 1.4500, 0.2300),
    }

    alpha_sweep = {
        "no_intervention": {"0p0": mode_a["no_intervention"]},
        "self_sheaf": {
            "0p5": _m(0.75, 0.50, 0.50, 0.45, 0.09),
            "1p0": mode_a["self_sheaf"],
            "1p5": _m(1.80, 0.78, 0.77, 1.05, 0.31),
            "2p0": _m(2.05, 0.80, 0.79, 1.18, 0.52),
        },
        "cross_arch_transfer": {
            "0p5": _m(0.62, 0.46, 0.46, 0.38, 0.08),
            "1p0": mode_a["cross_arch_transfer"],
            "1p5": _m(1.52, 0.72, 0.71, 0.91, 0.28),
            "2p0": _m(1.70, 0.73, 0.72, 0.99, 0.46),
        },
        "rewired_action_null": {
            "0p5": _m(-0.05, 0.19, 0.20, -0.04, 0.07),
            "1p0": mode_a["rewired_action_null"],
            "1p5": _m(-0.18, 0.17, 0.18, -0.11, 0.22),
            "2p0": _m(-0.22, 0.16, 0.17, -0.15, 0.38),
        },
    }

    return {
        "schema_version": SHEAF_STEER_SUMMARY_SCHEMA_VERSION,
        "analysis_version": "exp17d_sheaf_steer_v1",
        "mode": "synthetic_test",
        "mock_models": True,
        "runtime_sec": 0.42,
        "config": {
            "analysis_depth_pct": 75.0,
            "layer0_depth_pct": 0.0,
            "stalk_dim": 8,
            "alt_stalk_dim": 16,
            "n_cv_folds": 4,
            "alpha_grid": [0.0, 0.5, 1.0, 1.5, 2.0],
            "primary_alpha": 1.0,
            "include_two_step": True,
            "seed": 0,
            "min_class_count_threshold": 2,
            "high_base_readout_threshold": 0.50,
            "gate_max_entropy_shift": 1.5,
            "gate_max_hook_logit_diff_bf16": 1e-2,
            "gate_max_hook_logit_diff_fp32": 1e-4,
            "gate_min_shard_cosine": 0.999,
        },
        "body_ids": ["omega_body", "zeta_body"],
        "body_families": {"omega_body": "fam_alpha", "zeta_body": "fam_beta"},
        "scenario_ids": ["syn_comm_01", "syn_noncomm_01"],
        "pool_counts": {"primary_state_normal": 2, "excluded_degenerate": 0},
        "hygiene": {
            "n_primary_scenarios": 2,
            "n_excluded_scenarios": 0,
            "n_scenarios_covered": 2,
            "n_bodies": 2,
            "n_shards": 4,
            "total_s2s_edges": 256,
            "total_s2s_flip_edges": 240,
            "total_two_step_paths": 800,
            "max_group_overlap_ratio": nz,
            "min_train_edge_coverage_s2s": 1.0,
            "max_hook_logit_abs_diff": nz,
            "min_shard_cosine": 0.9999,
            "used_fallback_hook_count": 0,
            "any_low_precision_dtype": False,
            "hook_logit_diff_tolerance": 1e-4,
            "all_metrics_finite": True,
        },
        "stage1_manifest_summary": {
            "config_signature": "abcdef0123456789" * 4,
            "exp17_config_signature": "0123456789abcdef",
            "seed": 0,
            "bf16_requested": False,
            "force_full_hook": False,
            "models": [
                {
                    "body_id": "omega_body",
                    "hf_model_id": "org/omega-body",
                    "family": "fam_alpha",
                    "dtype_used": "float32",
                    "max_hook_logit_abs_diff": nz,
                    "min_shard_cosine": 1.0,
                    "used_fallback_hook": False,
                    "elapsed_sec": 0.15,
                },
                {
                    "body_id": "zeta_body",
                    "hf_model_id": "org/zeta-body",
                    "family": "fam_beta",
                    "dtype_used": "float32",
                    "max_hook_logit_abs_diff": neg_z,
                    "min_shard_cosine": 0.9999,
                    "used_fallback_hook": False,
                    "elapsed_sec": 0.18,
                },
            ],
            "aggregate_stats": {"total_elapsed_sec": 0.33},
        },
        "mode_a": mode_a,
        "mode_a_by_group": {
            "cross_family": mode_a,
            "fam_alpha_to_fam_beta": mode_a,
            "fam_beta_to_fam_alpha": mode_a,
        },
        "mode_a_by_pair": {
            "omega_body->zeta_body": mode_a,
            "zeta_body->omega_body": mode_a,
        },
        "mode_a_by_target_body": {"omega_body": mode_a, "zeta_body": mode_a},
        "mode_a_by_algebra": {"commutative": mode_a, "noncommutative": mode_a},
        "mode_a_alpha_sweep": alpha_sweep,
        "mode_a2s": mode_a2s,
        "mode_a2s_by_group": {"cross_family": mode_a2s},
        "mode_a2s_by_pair": {
            "omega_body->zeta_body": mode_a2s,
            "zeta_body->omega_body": mode_a2s,
        },
        "mode_a2s_by_algebra": {"commutative": mode_a2s, "noncommutative": mode_a2s},
        "mode_b": mode_b,
        "mode_b_by_group": {"cross_family": mode_b},
        "mode_b_by_pair": {
            "omega_body->zeta_body": mode_b,
            "zeta_body->omega_body": mode_b,
        },
        "mode_b_by_target_body": {"omega_body": mode_b, "zeta_body": mode_b},
        "mode_b_by_algebra": {"commutative": mode_b, "noncommutative": mode_b},
        "mode_b_alpha_sweep": {"no_intervention": {"0p0": mode_b["no_intervention"]}},
        "readout_stratification": {
            "threshold": 0.50,
            "high_base_readout": {
                "n_shards": 2,
                "mean_base_native_acc": 0.78,
                "mode_a_self_margin_flip": 1.60,
                "mode_a_xarch_margin_flip": 1.40,
                "mode_a_self_flip_acc": 0.76,
                "mode_a_xarch_flip_acc": 0.71,
                "mode_b_self_acc_gain": 0.45,
                "mode_b_xarch_acc_gain": 0.41 if not neg_zero else nz,
            },
            "low_base_readout": {
                "n_shards": 2,
                "mean_base_native_acc": 0.30,
                "mode_a_self_margin_flip": 1.25,
                "mode_a_xarch_margin_flip": 1.05,
                "mode_a_self_flip_acc": 0.68,
                "mode_a_xarch_flip_acc": 0.64,
                "mode_b_self_acc_gain": 0.39,
                "mode_b_xarch_acc_gain": 0.35 if not neg_zero else neg_z,
            },
            "correlations": {
                "base_acc_vs_mode_a_self_margin_flip": {"n": 4, "pearson": 0.81, "spearman": 0.80},
                "base_acc_vs_mode_a_xarch_margin_flip": {"n": 4, "pearson": 0.77 if not neg_zero else nz, "spearman": 0.75},
                "base_acc_vs_mode_b_self_acc_gain": {"n": 4, "pearson": 0.65, "spearman": 0.60},
                "base_acc_vs_mode_b_xarch_acc_gain": {"n": 4, "pearson": 0.62 if not neg_zero else neg_z, "spearman": 0.58},
            },
            "per_shard": [
                {
                    "target_body_id": "omega_body",
                    "scenario_id": "syn_comm_01",
                    "base_native_acc": 0.82,
                    "mode_a_self_margin_flip": 1.65,
                    "mode_a_self_flip_acc": 0.78,
                    "mode_a_xarch_margin_flip": 1.45,
                    "mode_a_xarch_flip_acc": 0.72,
                    "mode_b_base_acc": 0.32,
                    "mode_b_self_acc": 0.78,
                    "mode_b_self_acc_gain": 0.46,
                    "mode_b_xarch_acc": 0.74,
                    "mode_b_xarch_acc_gain": 0.42,
                },
                {
                    "target_body_id": "omega_body",
                    "scenario_id": "syn_noncomm_01",
                    "base_native_acc": 0.34,
                    "mode_a_self_margin_flip": 1.30,
                    "mode_a_self_flip_acc": 0.70,
                    "mode_a_xarch_margin_flip": 1.10,
                    "mode_a_xarch_flip_acc": 0.66,
                    "mode_b_base_acc": 0.30,
                    "mode_b_self_acc": 0.70,
                    "mode_b_self_acc_gain": 0.40,
                    "mode_b_xarch_acc": 0.66,
                    "mode_b_xarch_acc_gain": 0.36,
                },
                {
                    "target_body_id": "zeta_body",
                    "scenario_id": "syn_comm_01",
                    "base_native_acc": 0.74,
                    "mode_a_self_margin_flip": 1.55,
                    "mode_a_self_flip_acc": 0.74,
                    "mode_a_xarch_margin_flip": 1.35,
                    "mode_a_xarch_flip_acc": 0.70,
                    "mode_b_base_acc": 0.31,
                    "mode_b_self_acc": 0.75,
                    "mode_b_self_acc_gain": 0.44,
                    "mode_b_xarch_acc": 0.71,
                    "mode_b_xarch_acc_gain": 0.40,
                },
                {
                    "target_body_id": "zeta_body",
                    "scenario_id": "syn_noncomm_01",
                    "base_native_acc": 0.26,
                    "mode_a_self_margin_flip": 1.20,
                    "mode_a_self_flip_acc": 0.66,
                    "mode_a_xarch_margin_flip": 1.00,
                    "mode_a_xarch_flip_acc": 0.62,
                    "mode_b_base_acc": 0.29,
                    "mode_b_self_acc": 0.67,
                    "mode_b_self_acc_gain": 0.38,
                    "mode_b_xarch_acc": 0.63,
                    "mode_b_xarch_acc_gain": 0.34,
                },
            ],
        },
        "gates": {
            "verdict": "PIVOT",
            "n_scientific_gates_passed": 0,
            "gates": {
                "E17D-G1": {
                    "name": "hook_fidelity_and_hygiene",
                    "passed": True,
                    "checks": {"zero_group_overlap": True, "full_s2s_train_edge_coverage": True},
                },
                "E17D-G2": {
                    "name": "mode_a_self_sheaf_causal_steering",
                    "passed": False,
                    "checks": {"self_margin_flip_positive": False},
                },
                "E17D-G3": {
                    "name": "mode_a_cross_arch_zero_shot_steering",
                    "passed": False,
                    "checks": {"xarch_margin_flip_positive": False},
                },
                "E17D-G4": {
                    "name": "mode_b_live_action_repair",
                    "passed": False,
                    "checks": {"xarch_repair_beats_mean_shift_acc": False},
                },
                "E17D-G5": {
                    "name": "cross_arch_bidirectional_and_fluency_safety",
                    "passed": False,
                    "checks": {"xarch_mode_a_fluency_safe": False},
                },
            },
        },
    }


# ---------------------------------------------------------------------------
# 1. Static AST Isolation, Zero Bare Asserts, No Hardcodes & _common Reuse
# ---------------------------------------------------------------------------


def test_analyzer_static_ast_isolation_and_no_hardcodes() -> None:
    src = ANALYZER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(ANALYZER_PATH))

    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Bare assert found in analyzer at lines {bare_asserts}"

    imports = _collect_imports(tree)
    for mod in imports:
        for bad in ANALYZER_FORBIDDEN_IMPORTS:
            assert mod != bad and not mod.startswith(f"{bad}."), (
                f"Forbidden import {mod!r} in {ANALYZER_PATH}"
            )

    low = src.lower()
    for tok in FORBIDDEN_HARDCODE_TOKENS:
        assert tok not in low, f"Hardcoded token {tok!r} leaked in {ANALYZER_PATH}"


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
# 2. validate_output_dir Artifact Write Guard
# ---------------------------------------------------------------------------


def test_validate_output_dir_artifact_guard() -> None:
    analyzer = _load_module("exp17d_sheaf_steer_analyze", ANALYZER_PATH)
    with pytest.raises(ValueError, match="artifacts"):
        analyzer.validate_output_dir(Path("artifacts") / "exp17d_test")
    with pytest.raises(ValueError, match="artifacts"):
        analyzer.validate_output_dir(Path("nested") / "ARTIFACTS" / "sub")

    allowed = analyzer.validate_output_dir(
        Path("artifacts") / "exp17d_test", allow_artifacts_output=True
    )
    assert allowed == Path("artifacts") / "exp17d_test"

    safe = analyzer.validate_output_dir(Path("/tmp") / "exp17d_safe")
    assert safe == Path("/tmp") / "exp17d_safe"


# ---------------------------------------------------------------------------
# 3. ghost.viz Public Exports & Strict Alphabetical __all__
# ---------------------------------------------------------------------------


def test_ghost_viz_public_exports_and_alphabetical_all() -> None:
    for sym in EXPECTED_VIZ_EXPORTS:
        assert hasattr(ghost_viz, sym), f"Missing export ghost.viz.{sym}"
        assert sym in ghost_viz.__all__, f"{sym} missing from ghost.viz.__all__"
    assert list(ghost_viz.__all__) == sorted(ghost_viz.__all__), (
        "ghost.viz.__all__ must remain strictly sorted alphabetically"
    )


# ---------------------------------------------------------------------------
# 4 & 5. End-to-End Stage 1 -> Stage 2 -> PNG/HTML + --render-only Immutability
# ---------------------------------------------------------------------------


def test_e2e_stage1_stage2_and_render_only_immutability(tmp_path: Path) -> None:
    stage1 = _load_module("exp17d_sheaf_steer_run", STAGE1_PATH)
    analyzer = _load_module("exp17d_sheaf_steer_analyze", ANALYZER_PATH)

    run_dir = tmp_path / "e2e_quick"
    rc1 = stage1.main(["--mode", "quick", "--mock-models", "--output-dir", str(run_dir)])
    assert rc1 == 0
    assert (run_dir / "steer_shards" / "manifest.json").is_file()

    # Pass parent run_dir directly to test manifest resolution of <dir>/steer_shards/manifest.json
    rc2 = analyzer.main(["--shards-dir", str(run_dir), "--output-dir", str(run_dir)])
    assert rc2 == 0

    summary_path = run_dir / "summary.json"
    assert summary_path.is_file()
    summary = load_json_strict(summary_path)
    assert summary["schema_version"] == SHEAF_STEER_SUMMARY_SCHEMA_VERSION
    assert summary["mode"] == "quick"
    assert summary["mock_models"] is True
    assert summary["gates"]["verdict"] == "STRONG_GO"
    assert summary["gates"]["gates"]["E17D-G1"]["passed"] is True
    assert "stage1_manifest_summary" in summary
    assert len(summary["stage1_manifest_summary"]["models"]) >= 2

    for png_name in EXPECTED_PNGS:
        p = run_dir / png_name
        assert p.is_file() and p.stat().st_size > 10_000, (
            f"Expected {png_name} > 10 KB, got {p.stat().st_size if p.is_file() else 'missing'}"
        )

    report_path = run_dir / "report.html"
    assert report_path.is_file()
    html_text = report_path.read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4
    assert "-0.000" not in html_text
    assert "-0.00" not in html_text
    assert "-0.0%" not in html_text

    # Test --render-only preserves summary.json byte-identical SHA-256
    before_sha = _sha256(summary_path)
    rc_ro = analyzer.main(["--render-only", "--output-dir", str(run_dir)])
    assert rc_ro == 0
    assert _sha256(summary_path) == before_sha

    # Also test standalone viewer CLI --render-only
    viz_out = tmp_path / "viz_only"
    rc_v = viewer_main(
        ["--summary-json", str(summary_path), "--output-dir", str(viz_out), "--render-only"]
    )
    assert rc_v == 0
    assert _sha256(summary_path) == before_sha
    for png_name in EXPECTED_PNGS:
        assert (viz_out / png_name).is_file()
    assert (viz_out / "report.html").is_file()

    # Test Stage 2 --high-base-readout-threshold override & --no-render
    re_dir = tmp_path / "recheck_thr"
    rc_re = analyzer.main(
        [
            "--shards-dir",
            str(run_dir / "steer_shards"),
            "--output-dir",
            str(re_dir),
            "--high-base-readout-threshold",
            "0.75",
            "--no-render",
        ]
    )
    assert rc_re == 0
    re_summary = load_json_strict(re_dir / "summary.json")
    assert re_summary["readout_stratification"]["threshold"] == pytest.approx(0.75)
    assert not (re_dir / "report.html").exists()


# ---------------------------------------------------------------------------
# 6. Anti-Hardcode Synthetic Summary Test
# ---------------------------------------------------------------------------


def test_viewer_anti_hardcode_synthetic_summary(tmp_path: Path) -> None:
    syn = _make_synthetic_exp17d_summary(neg_zero=False)
    out_dir = tmp_path / "synthetic_rendered"

    rendered = render_all_exp17d_sheaf_steer_artifacts(syn, out_dir)
    assert "report_html" in rendered
    for png_name in EXPECTED_PNGS:
        p = out_dir / png_name
        assert p.is_file() and p.stat().st_size > 10_000

    html_text = rendered["report_html"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4
    for expected in (
        "omega_body",
        "zeta_body",
        "fam_alpha",
        "fam_beta",
        "1.2345",
        "0.7123",
        "0.9876",
        "PIVOT",
    ):
        assert expected in html_text, f"Dynamic token {expected!r} missing from report.html"

    # Strip opaque base64 PNG payloads before substring checks so 4-letter
    # tokens (e.g. "qwen") cannot collide with random base64 bytes.
    html_prose = re.sub(
        r"data:image/png;base64,[A-Za-z0-9+/=]+",
        "data:image/png;base64,<PNG>",
        html_text,
    )
    low = html_prose.lower()
    for prod_tok in ("qwen", "mamba", "smollm", "qwen25_1p5b", "smollm2_1p7b", "mamba_1p4b"):
        assert prod_tok not in low, f"Production token {prod_tok!r} leaked into synthetic report"


# ---------------------------------------------------------------------------
# 7. Minimal / Legacy / Empty Fallbacks & Signed-Zero Sanitization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"schema_version": "legacy_v0", "mode": "partial"},
        {
            "hygiene": {"n_shards": 0, "all_metrics_finite": True},
            "gates": {"verdict": "INVALID", "gates": {}},
        },
    ],
)
def test_viewer_minimal_and_empty_fallbacks(tmp_path: Path, payload: dict[str, Any]) -> None:
    out_dir = tmp_path / "fallback_out"
    rendered = render_all_exp17d_sheaf_steer_artifacts(payload, out_dir)
    for png_name in EXPECTED_PNGS:
        p = out_dir / png_name
        assert p.is_file() and p.stat().st_size > 2000
    html_text = rendered["report_html"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4


def test_viewer_signed_zero_normalization(tmp_path: Path) -> None:
    syn = _make_synthetic_exp17d_summary(neg_zero=True)
    out_dir = tmp_path / "signed_zero_out"
    rendered = render_all_exp17d_sheaf_steer_artifacts(syn, out_dir)
    html_text = rendered["report_html"].read_text(encoding="utf-8")
    assert "-0.000" not in html_text
    assert "-0.00" not in html_text
    assert "-0.0%" not in html_text


# ---------------------------------------------------------------------------
# 8. Colab Notebook Structural Validation
# ---------------------------------------------------------------------------


def test_colab_notebook_json_structure() -> None:
    assert NOTEBOOK_PATH.is_file(), f"Notebook missing at {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    assert isinstance(nb.get("nbformat_minor"), int) and nb["nbformat_minor"] >= 0
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 5
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 5

    all_src = "\n".join(
        "".join(c.get("source", [])) if isinstance(c.get("source"), list) else str(c.get("source", ""))
        for c in cells
    )
    assert "exp17d_sheaf_steer_run.py" in all_src
    assert "exp17d_sheaf_steer_analyze.py" in all_src
    assert "--resume" in all_src
    assert "E17D-G1" in all_src
