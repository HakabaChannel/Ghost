"""Contract tests for Batch 3B-C headless 6-World LoRA-WD viewer (``w6_lora_wd_viewer``).

Covers:
1. AST static checks (INV-1 forbidden imports == 0, bare ``assert`` == 0).
2. Public exports from ``ghost.viz``.
3. Anti-hardcode dynamic binding (synthetic custom worlds, numbers, and ``PARTIAL`` status).
4. Minimal / legacy schema fallback compatibility (``{}`` and partial dict).
5. Signed-zero normalization (``-1e-9`` -> ``0.000``, no ``-0.000`` in HTML).
6. CLI ``--render-only`` read-only SHA-256 immutability check (``--summary-json`` + ``--out-dir`` / ``--output-dir``).
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import ghost.viz as ghost_viz
from ghost.viz.w6_lora_wd_viewer import (
    main,
    render_all_w6_lora_wd_artifacts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VIEWER_PATH = REPO_ROOT / "src" / "ghost" / "viz" / "w6_lora_wd_viewer.py"
FORBIDDEN_IMPORTS = ("ghost.worlds", "scipy", "pickle", "torch")
EXPECTED_PNGS = (
    "01_w6_corpus_and_interpolation.png",
    "02_6w_svd_and_causal_controls.png",
    "03_reflow_pareto_and_ood_ofat.png",
    "04_6w_two_stage_rocket_curves.png",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_6w_summary(*, neg_zero: bool = False) -> dict[str, Any]:
    val_a = -1e-9 if neg_zero else 0.4242
    val_b = -1e-9 if neg_zero else 0.7373
    zero_v = -0.0 if neg_zero else 0.0
    worlds = ("world_one", "world_two", "world_three", "world_four", "world_five", "world_six")
    inits = (
        "reflow_4step_matched",
        "reflow_1step_matched",
        "matched_l2_random",
        "rewired_deg",
        "zero_init",
    )

    corp_pu: dict[str, Any] = {}
    test_pu: dict[str, Any] = {}
    interp_pu: dict[str, Any] = {}
    ce_pu: dict[str, Any] = {}
    nd_pu: dict[str, Any] = {}
    cz_pu: dict[str, Any] = {}
    rew_cmp: dict[str, Any] = {}
    t2a_pu: dict[str, Any] = {}
    t2b_pu: dict[str, Any] = {}
    shape_tbl: dict[str, Any] = {}

    for idx, u in enumerate(worlds):
        dm = 0.7373 if idx == 0 else (0.55 + 0.05 * idx)
        pm = val_a if idx == 0 else (0.60 + 0.04 * idx)
        corp_pu[u] = {
            "mean_direct_metric": dm,
            "std_direct_metric": 0.015,
            "mean_probe_metric": pm,
            "std_probe_metric": 0.012,
            "mean_final_lora_l2": 4.2 + 2.5 * idx,
            "mean_effective_rank": 5.0 + 1.5 * idx,
            "anchored_scale": 2.0 if idx >= 4 else 1.0,
        }
        test_pu[u] = {
            "mean_direct_metric": dm - 0.02,
            "std_direct_metric": 0.01,
            "mean_probe_metric": 0.70,
            "std_probe_metric": 0.01,
        }
        interp_pu[u] = {
            "interp_direct_metric": {"mean": 0.4242 if idx == 0 else 0.35},
            "interp_probe_metric": {"mean": 0.55},
        }
        shape_tbl[u] = {
            "output_dim": 120 if idx >= 4 else 8,
            "latent_dim": 32,
            "anchored_scale": 2.0 if idx >= 4 else 1.0,
        }
        nd_pu[u] = {"mean_energy_retention": 0.91 + 0.01 * idx}
        cz_pu[u] = {"mean_energy_retention": 0.12 if idx == 0 else 0.55 + 0.05 * idx}
        ce_pu[u] = {
            "direct_wins": {
                "matched_gt_random_init": True,
                "matched_gt_swapped": True,
                "matched_gt_rewired_deg": True,
                "matched_gt_rewired_er": idx < 5,
            },
            "probe_wins": {
                "matched_gt_random_init": True,
                "matched_gt_swapped": True,
                "matched_gt_rewired_deg": True,
                "matched_gt_rewired_er": True,
            },
            "conditions": {
                "random_init": {"direct_metric": {"mean": val_a, "std": 0.01}, "probe_metric": {"mean": 0.10, "std": 0.01}},
                "matched": {"direct_metric": {"mean": 0.7373 if idx == 0 else 0.50, "std": 0.02}, "probe_metric": {"mean": 0.80, "std": 0.01}},
                "swapped": {"direct_metric": {"mean": -0.20, "std": 0.03}, "probe_metric": {"mean": 0.15, "std": 0.02}},
                "rewired_deg": {"direct_metric": {"mean": -0.10, "std": 0.02}, "probe_metric": {"mean": 0.12, "std": 0.02}},
                "rewired_er": {"direct_metric": {"mean": -0.25 if idx < 5 else 0.52, "std": 0.03}, "probe_metric": {"mean": 0.11, "std": 0.02}},
                "supervised_oracle": {"direct_metric": {"mean": 0.91, "std": 0.01}, "probe_metric": {"mean": 0.92, "std": 0.01}},
            },
        }
        rew_cmp[u] = {
            "rewired_deg": {"ood_gate_on_mean": 0.005, "ood_gate_off_mean": 1.0},
            "rewired_er": {"ood_gate_on_mean": 0.004, "ood_gate_off_mean": 1.0},
        }
        t2a_pu[u] = {
            "reflow_4step_step0_direct": 0.65,
            "reflow_4step_final_direct": 0.62,
            "rewired_deg_final_direct": 0.05,
        }
        t2b_pu[u] = {
            "inits": {
                ik: {
                    "trajectory_mean": [
                        {"step": 0, "direct_metric": val_b if ik == "zero_init" else (0.50 if "reflow" in ik else 0.10)},
                        {"step": 50, "direct_metric": 0.70 if "reflow" in ik else 0.25},
                        {"step": 100, "direct_metric": 0.85 if "reflow" in ik else 0.40},
                    ]
                }
                for ik in inits
            },
            "summary_deltas": {
                "reflow4_step0_direct": 0.50,
                "reflow4_final_direct": 0.85,
                "reflow1_final_direct": 0.82,
                "matched_l2_random_final_direct": 0.40,
                "rewired_deg_final_direct": 0.38,
            },
        }

    return {
        "experiment": "synthetic_6w_lora_wd",
        "schema_version": "exp16_6world_lora_wd.v1",
        "mode": "synthetic",
        "created_at": "2026-12-29T00:00:00Z",
        "elapsed_seconds": 17.5,
        "primary_head_mode": "anchored_harmonic",
        "shape_ratio_scale_rule": "2.0 if output_dim > latent_dim else 1.0",
        "shape_ratio_scale_table": shape_tbl,
        "ghost_state_sampling_version": "dispersed_thinning_v2",
        "trainable_param_count": 50_176,
        "n_layer_groups": 13,
        "canonical_backbone_fingerprint_sha256": "cafebabe" * 8,
        "runtime": {"device": "cpu", "amp_dtype": "torch.float32"},
        "resume_telemetry": {
            "resume_enabled": False,
            "trained_primary_corpus_count": 12,
            "resumed_primary_corpus_count": 0,
            "trained_primary_test_count": 6,
            "resumed_primary_test_count": 0,
        },
        "ast_self_check": {"pass": True, "inv1_pass": True, "bare_assert_count": 0},
        "gate_evaluation": {
            "overall_status": "PARTIAL",
            "n_passed": 4,
            "n_total": 5,
            "gates": {
                "S3B-G1": "PASS",
                "S3B-G2": "PASS",
                "S3B-G3": "PASS",
                "S3B-G4": "PASS",
                "S3B-G5": "FAIL",
            },
            "gate_details": {"S3B-G5": {"track2b_worlds_beating_both_controls_ge_min": False}},
        },
        "stage1_primary": {
            "corpus_summary": {"max_frozen_non_lora_diff": zero_v, "per_universe": corp_pu},
            "test_targets_summary": {"per_universe": test_pu},
            "interpolation": {"per_universe": interp_pu},
            "test_vs_corpus_anchor_overlap": {
                "overall_mean_overlap_ratio": zero_v,
                "overall_max_overlap_ratio": 0.02,
            },
        },
        "stage2_wd_reflow": {
            "teacher_checkpoint_roundtrip": {"exact_roundtrip": True, "max_abs_diff": zero_v},
            "joint_6w_svd_comparison": {
                "raw_l2_ratio": 4.5,
                "dir_l2_ratio": 1.001,
                "modes": {
                    "norm_decoupled_group": {
                        "min_domain_energy_retention": 0.91,
                        "per_universe": nd_pu,
                    },
                    "coord_zscore": {
                        "min_domain_energy_retention": 0.12,
                        "per_universe": cz_pu,
                    },
                },
            },
            "causal_evaluation": {
                "direct_win_counts": {"total_wins": 23, "total_comparisons": 24},
                "probe_win_counts": {"total_wins": 24, "total_comparisons": 24},
                "six_universe_means": {"matched_direct": 0.4242, "matched_probe": 0.7373},
                "per_universe": ce_pu,
            },
            "ofat_cond_ood_decay": {
                "in_domain_max_abs_diff": zero_v,
                "n_in_domain_worlds_checked": 6,
                "mean_rewired_ood_gate": 0.0045,
                "rewired_comparison": rew_cmp,
            },
            "reflow": {
                "teacher_steps": 40,
                "teacher_six_universe_mean_direct_metric": 0.4242,
                "teacher_six_universe_mean_probe_metric": 0.7373,
                "teacher_latency": {"pure_ode_mean_ms": 80.0, "net_forward_nfe": 158, "steps": 40},
                "student_checkpoint_roundtrip": {"exact_roundtrip": True, "max_abs_diff": zero_v},
                "student_steps_eval": {
                    "step_1": {
                        "steps": 1,
                        "six_universe_mean_direct_metric": 0.41,
                        "six_universe_mean_probe_metric": 0.71,
                        "retention_vs_teacher_direct_mean": 0.9665,
                        "retention_vs_teacher_probe_mean": 0.9630,
                        "pure_ode_speedup_ratio": 17.5,
                        "latency": {"pure_ode_mean_ms": 4.57, "net_forward_nfe": 1},
                    },
                    "step_4": {
                        "steps": 4,
                        "six_universe_mean_direct_metric": 0.43,
                        "six_universe_mean_probe_metric": 0.74,
                        "retention_vs_teacher_direct_mean": 1.0137,
                        "retention_vs_teacher_probe_mean": 1.0037,
                        "pure_ode_speedup_ratio": 5.0,
                        "latency": {"pure_ode_mean_ms": 16.0, "net_forward_nfe": 7},
                    },
                },
            },
        },
        "stage3_rocket": {
            "track2a_labelless_sculpt": {
                "anchor_weight_ofat": {
                    "regression_drop_w0": 0.55,
                    "regression_drop_w2": 0.11,
                    "regression_drop_reduction_ratio": 0.80,
                },
                "per_universe": t2a_pu,
            },
            "track2b_supervised_ttt": {
                "final_step": 100,
                "per_universe": t2b_pu,
            },
        },
    }


def test_ast_inv1_and_zero_bare_assert() -> None:
    src = VIEWER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(VIEWER_PATH))

    violations: list[str] = []
    bare_asserts = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for forb in FORBIDDEN_IMPORTS:
                    if alias.name == forb or alias.name.startswith(f"{forb}."):
                        violations.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for forb in FORBIDDEN_IMPORTS:
                if mod == forb or mod.startswith(f"{forb}."):
                    violations.append(mod)
        elif isinstance(node, ast.Assert):
            bare_asserts += 1

    assert violations == [], f"INV-1 forbidden imports detected: {violations}"
    assert bare_asserts == 0, f"Bare assert detected in viewer: {bare_asserts}"


def test_ghost_viz_exports() -> None:
    expected_exports = (
        "plot_w6_corpus_and_interpolation",
        "plot_6w_svd_and_causal_controls",
        "plot_reflow_pareto_and_ood_ofat",
        "plot_6w_two_stage_rocket_curves",
        "render_w6_lora_wd_html_report",
        "render_all_w6_lora_wd_artifacts",
    )
    for name in expected_exports:
        assert hasattr(ghost_viz, name), f"Missing export {name} in ghost.viz"
        assert name in ghost_viz.__all__, f"Missing {name} in ghost.viz.__all__"


def test_anti_hardcode_synthetic_summary(tmp_path: Path) -> None:
    summary_path = tmp_path / "synthetic_summary.json"
    out_dir = tmp_path / "out"
    summary_path.write_text(json.dumps(_make_synthetic_6w_summary()), encoding="utf-8")

    outputs = render_all_w6_lora_wd_artifacts(summary_path, out_dir)
    for png in EXPECTED_PNGS:
        p = out_dir / png
        assert p.is_file() and p.stat().st_size > 1000
    assert outputs["report"].is_file()

    html_text = outputs["report"].read_text(encoding="utf-8")
    for expected in ("world_one", "world_six", "0.4242", "0.7373", "17.5", "PARTIAL"):
        assert expected in html_text, f"Missing synthetic token {expected!r} in report.html"

    leaked = ("0.5375", "112.69", "0.9300", "d80_j3_scaled")
    for bad in leaked:
        assert bad not in html_text, f"Hardcoded metric leaked into HTML: {bad!r}"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"schema_version": "legacy_v0", "experiment": "minimal_partial"},
    ],
)
def test_minimal_and_legacy_schema_fallback(tmp_path: Path, payload: dict[str, Any]) -> None:
    summary_path = tmp_path / "legacy_summary.json"
    out_dir = tmp_path / "out"
    summary_path.write_text(json.dumps(payload), encoding="utf-8")

    outputs = render_all_w6_lora_wd_artifacts(summary_path, out_dir)
    for png in EXPECTED_PNGS:
        p = out_dir / png
        assert p.is_file() and p.stat().st_size > 1000
    assert outputs["report"].is_file()
    html_text = outputs["report"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") >= 4


def test_signed_zero_normalization(tmp_path: Path) -> None:
    summary_path = tmp_path / "neg_zero.json"
    out_dir = tmp_path / "out"
    summary_path.write_text(json.dumps(_make_synthetic_6w_summary(neg_zero=True)), encoding="utf-8")

    outputs = render_all_w6_lora_wd_artifacts(summary_path, out_dir)
    html_text = outputs["report"].read_text(encoding="utf-8")
    assert "-0.000" not in html_text
    assert "-0.00" not in html_text


def test_cli_render_only_preserves_summary_sha256(tmp_path: Path) -> None:
    summary_path = tmp_path / "cli_summary.json"
    out_dir = tmp_path / "cli_out"
    summary_path.write_text(json.dumps(_make_synthetic_6w_summary()), encoding="utf-8")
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
    assert html_text.count("data:image/png;base64,") >= 4
