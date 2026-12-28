"""Contract tests for Phase U-3.5 Batch U3.5-C headless viewer (``u35_anchored_rocket_viewer``).

Covers:
1. AST static checks (INV-1 forbidden imports == 0, bare ``assert`` == 0).
2. Public exports from ``ghost.viz``.
3. Anti-hardcode dynamic binding (synthetic custom worlds, numbers, and ``PARTIAL`` status).
4. Minimal / legacy schema fallback compatibility (``{}`` and partial dict).
5. Signed-zero normalization (``-1e-9`` -> ``0.000``, no ``-0.000`` in HTML).
6. CLI ``--render-only`` read-only SHA-256 immutability check.
7. Real-artifact render verification into ``tmp_path`` (when present).
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import ghost.viz as ghost_viz
from ghost.viz.u35_anchored_rocket_viewer import (
    main,
    render_all_u35_anchored_rocket_artifacts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VIEWER_PATH = REPO_ROOT / "src" / "ghost" / "viz" / "u35_anchored_rocket_viewer.py"
REAL_SUMMARY_PATH = REPO_ROOT / "artifacts" / "exp13_u35_anchored_rocket" / "summary.json"
FORBIDDEN_IMPORTS = ("ghost.worlds", "scipy", "pickle", "torch")
EXPECTED_PNGS = (
    "01_head_basis_ofat_and_corpus.png",
    "02_causal_direct_and_reflow_pareto.png",
    "03_track2a_labelless_sculpting.png",
    "04_track2b_supervised_rocket_curves.png",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_summary(*, neg_zero: bool = False) -> dict[str, Any]:
    val_a = -1e-9 if neg_zero else 0.4242
    val_b = -1e-9 if neg_zero else 0.7373
    zero_v = -0.0 if neg_zero else 0.0
    return {
        "experiment": "synthetic_u35_test",
        "schema_version": "exp13_u35_anchored_rocket.v1",
        "mode": "synthetic",
        "created_at": "2026-12-28T00:00:00Z",
        "elapsed_seconds": 17.5,
        "primary_head_mode": "anchored_harmonic",
        "shape_ratio_scale_rule": "2.0 if output_dim > latent_dim else 1.0",
        "trainable_param_count": 2048,
        "n_layer_groups": 6,
        "canonical_backbone_fingerprint_sha256": "cafebabe" * 8,
        "runtime": {
            "device": "cpu",
            "amp_dtype": "torch.float32",
            "bf16_eval_fp32": True,
        },
        "resume_telemetry": {
            "resume_enabled": False,
            "trained_primary_corpus_count": 4,
            "resumed_primary_corpus_count": 0,
            "trained_primary_test_count": 2,
            "resumed_primary_test_count": 0,
            "trained_ofat_count": 2,
            "resumed_ofat_count": 0,
        },
        "ast_self_check": {
            "pass": True,
            "inv1_pass": True,
            "bare_assert_count": 0,
            "script_bare_assert_count": 0,
        },
        "gate_evaluation": {
            "overall_status": "PARTIAL",
            "n_passed": 5,
            "n_total": 6,
            "gates": {
                "U35B-G1": "PASS",
                "U35B-G2": "PASS",
                "U35B-G3": "PASS",
                "U35B-G4": "PASS",
                "U35B-G5": "PASS",
                "U35B-G6": "FAIL",
            },
            "details": {
                "U35B-G6": {"synthetic_gate_check": False},
            },
        },
        "stage1_primary": {
            "corpus_summary": {
                "max_frozen_non_lora_diff": zero_v,
                "per_universe": {
                    "alpha_world": {
                        "mean_direct_metric": 0.7373,
                        "std_direct_metric": 0.015,
                        "mean_probe_metric": val_a,
                        "std_probe_metric": 0.012,
                        "mean_final_lora_l2": 4.2,
                        "mean_effective_rank": 5.1,
                    },
                    "beta_world": {
                        "mean_direct_metric": 0.8181,
                        "std_direct_metric": 0.02,
                        "mean_probe_metric": 0.7373,
                        "std_probe_metric": 0.018,
                        "mean_final_lora_l2": 6.3,
                        "mean_effective_rank": 7.4,
                        "mean_f_top5": 0.654,
                    },
                },
            },
            "test_targets_summary": {
                "per_universe": {
                    "alpha_world": {"mean_direct_metric": 0.70, "std_direct_metric": 0.01, "mean_probe_metric": 0.68, "std_probe_metric": 0.01},
                    "beta_world": {"mean_direct_metric": 0.79, "std_direct_metric": 0.02, "mean_probe_metric": 0.74, "std_probe_metric": 0.02},
                },
            },
            "interpolation": {
                "per_universe": {
                    "alpha_world": {"interp_direct_metric": {"mean": 0.4242}, "interp_probe_metric": {"mean": 0.55}},
                    "beta_world": {"interp_direct_metric": {"mean": 0.31}, "interp_probe_metric": {"mean": 0.44}},
                },
            },
            "test_vs_corpus_anchor_overlap": {
                "overall_mean_overlap_ratio": zero_v,
                "overall_max_overlap_ratio": 0.02,
            },
        },
        "stage2_wd_reflow": {
            "teacher_checkpoint_roundtrip": {"exact_roundtrip": True, "max_abs_diff": zero_v},
            "causal_evaluation": {
                "direct_win_counts": {"total_wins": 8, "total_comparisons": 8},
                "probe_win_counts": {"total_wins": 8, "total_comparisons": 8},
                "five_universe_means": {"matched_direct": 0.4242, "matched_probe": 0.7373},
                "per_universe": {
                    "alpha_world": {
                        "direct_wins": {"matched_gt_random_init": True, "matched_gt_swapped": True, "matched_gt_rewired_deg": True, "matched_gt_rewired_er": True},
                        "probe_wins": {"matched_gt_random_init": True, "matched_gt_swapped": True, "matched_gt_rewired_deg": True, "matched_gt_rewired_er": True},
                        "conditions": {
                            "random_init": {"direct_metric": {"mean": val_a, "std": 0.01}, "probe_metric": {"mean": 0.1, "std": 0.01}},
                            "matched": {"direct_metric": {"mean": 0.7373, "std": 0.02}, "probe_metric": {"mean": 0.80, "std": 0.01}},
                            "swapped": {"direct_metric": {"mean": -0.25, "std": 0.05}, "probe_metric": {"mean": 0.2, "std": 0.02}},
                            "rewired_deg": {"direct_metric": {"mean": -0.15, "std": 0.03}, "probe_metric": {"mean": 0.15, "std": 0.02}},
                            "rewired_er": {"direct_metric": {"mean": -0.35, "std": 0.04}, "probe_metric": {"mean": 0.12, "std": 0.02}},
                            "supervised_oracle": {"direct_metric": {"mean": 0.91, "std": 0.01}, "probe_metric": {"mean": 0.92, "std": 0.01}},
                        },
                    },
                    "beta_world": {
                        "direct_wins": {"matched_gt_random_init": True, "matched_gt_swapped": True, "matched_gt_rewired_deg": True, "matched_gt_rewired_er": True},
                        "probe_wins": {"matched_gt_random_init": True, "matched_gt_swapped": True, "matched_gt_rewired_deg": True, "matched_gt_rewired_er": True},
                        "conditions": {
                            "random_init": {"direct_metric": {"mean": 0.02, "std": 0.01}, "probe_metric": {"mean": 0.03, "std": 0.01}},
                            "matched": {"direct_metric": {"mean": 0.4242, "std": 0.02}, "probe_metric": {"mean": 0.6746, "std": 0.02}},
                            "swapped": {"direct_metric": {"mean": 0.01, "std": 0.01}, "probe_metric": {"mean": 0.05, "std": 0.01}},
                            "rewired_deg": {"direct_metric": {"mean": 0.02, "std": 0.01}, "probe_metric": {"mean": 0.06, "std": 0.01}},
                            "rewired_er": {"direct_metric": {"mean": 0.01, "std": 0.01}, "probe_metric": {"mean": 0.04, "std": 0.01}},
                            "supervised_oracle": {"direct_metric": {"mean": 0.95, "std": 0.01}, "probe_metric": {"mean": 0.96, "std": 0.01}},
                        },
                    },
                },
            },
            "reflow": {
                "teacher_steps": 20,
                "teacher_five_universe_mean_direct_metric": 0.4242,
                "teacher_five_universe_mean_probe_metric": 0.7373,
                "teacher_latency": {"pure_ode_mean_ms": 80.0, "net_forward_nfe": 40, "steps": 20},
                "student_checkpoint_roundtrip": {"exact_roundtrip": True, "max_abs_diff": zero_v},
                "student_steps_eval": {
                    "step_1": {
                        "steps": 1,
                        "five_universe_mean_direct_metric": 0.41,
                        "five_universe_mean_probe_metric": 0.71,
                        "retention_vs_teacher_direct_mean": 0.9665,
                        "retention_vs_teacher_probe_mean": 0.9630,
                        "pure_ode_speedup_ratio": 17.5,
                        "latency": {"pure_ode_mean_ms": 4.57, "net_forward_nfe": 1, "steps": 1},
                    },
                    "step_4": {
                        "steps": 4,
                        "five_universe_mean_direct_metric": 0.43,
                        "five_universe_mean_probe_metric": 0.74,
                        "retention_vs_teacher_direct_mean": 1.0137,
                        "retention_vs_teacher_probe_mean": 1.0037,
                        "pure_ode_speedup_ratio": 5.0,
                        "latency": {"pure_ode_mean_ms": 16.0, "net_forward_nfe": 7, "steps": 4},
                    },
                },
            },
        },
        "stage3_head_ofat": {
            "modes": {
                "free_head": {
                    "solo_summary": {"per_universe": {"alpha_world": {"mean_direct_metric": 0.6}, "beta_world": {"mean_direct_metric": 0.7}}},
                    "interpolation": {"five_universe_mean_interp_direct_metric": -0.22},
                    "wd_causal": {"five_universe_means": {"matched_direct": -0.30, "matched_probe": 0.60}, "direct_win_counts": {"total_wins": 2, "total_comparisons": 8}, "probe_win_counts": {"total_wins": 7, "total_comparisons": 8}},
                },
                "anchored_qr": {
                    "solo_summary": {"per_universe": {"alpha_world": {"mean_direct_metric": 0.8}, "beta_world": {"mean_direct_metric": 0.2}}},
                    "interpolation": {"five_universe_mean_interp_direct_metric": 0.41},
                    "wd_causal": {"five_universe_means": {"matched_direct": 0.40, "matched_probe": 0.72}, "direct_win_counts": {"total_wins": 7, "total_comparisons": 8}, "probe_win_counts": {"total_wins": 7, "total_comparisons": 8}},
                },
                "anchored_harmonic": {
                    "solo_summary": {"per_universe": {"alpha_world": {"mean_direct_metric": 0.9}, "beta_world": {"mean_direct_metric": 0.95}}},
                    "interpolation": {"five_universe_mean_interp_direct_metric": 0.4242},
                    "wd_causal": {"five_universe_means": {"matched_direct": 0.4242, "matched_probe": 0.7373}, "direct_win_counts": {"total_wins": 8, "total_comparisons": 8}, "probe_win_counts": {"total_wins": 8, "total_comparisons": 8}},
                },
            },
        },
        "stage4_rocket": {
            "track2a_labelless_sculpt": {
                "primary_latent_anchor_weight": 2.0,
                "max_frozen_non_lora_diff": zero_v,
                "anchor_weight_ofat": {
                    "regression_drop_w0": 0.55,
                    "regression_drop_w2": 0.11,
                    "regression_drop_reduction_ratio": 0.80,
                    "by_weight": {
                        "0.00": {
                            "latent_anchor_weight": 0.0,
                            "five_universe_mean_latent_drift_rms": 1.1,
                            "per_universe": {
                                "alpha_world": {"final_latent_drift_rms": 1.05},
                                "beta_world": {"final_latent_drift_rms": 1.15},
                            },
                        },
                        "2.00": {
                            "latent_anchor_weight": 2.0,
                            "five_universe_mean_latent_drift_rms": 0.35,
                            "per_universe": {
                                "alpha_world": {"final_latent_drift_rms": 0.25},
                                "beta_world": {"final_latent_drift_rms": 0.45},
                            },
                        },
                    },
                },
                "per_universe": {
                    "alpha_world": {
                        "reflow_4step_step0_direct": 0.7373,
                        "reflow_4step_final_direct": 0.70,
                        "reflow_4step_direct_delta": -0.0373,
                        "reflow_4step_step0_probe": 0.80,
                        "reflow_4step_final_probe": 0.81,
                        "reflow_4step_probe_delta": 0.01,
                        "matched_l2_random_final_direct": -0.5,
                        "matched_l2_random_final_probe": 0.2,
                        "rewired_deg_final_direct": -0.2,
                        "rewired_deg_final_probe": 0.15,
                    },
                    "beta_world": {
                        "reflow_4step_step0_direct": 0.20,
                        "reflow_4step_final_direct": 0.4242,
                        "reflow_4step_direct_delta": 0.2242,
                        "reflow_4step_step0_probe": 0.30,
                        "reflow_4step_final_probe": 0.52,
                        "reflow_4step_probe_delta": 0.22,
                        "matched_l2_random_final_direct": 0.01,
                        "matched_l2_random_final_probe": 0.05,
                        "rewired_deg_final_direct": 0.02,
                        "rewired_deg_final_probe": 0.08,
                    },
                },
            },
            "track2b_supervised_ttt": {
                "final_step": 100,
                "per_universe": {
                    "alpha_world": {
                        "inits": {
                            "reflow_4step_matched": {"trajectory_mean": [{"step": 0, "direct_metric": 0.7373}, {"step": 50, "direct_metric": 0.85}, {"step": 100, "direct_metric": 0.90}]},
                            "reflow_1step_matched": {"trajectory_mean": [{"step": 0, "direct_metric": 0.65}, {"step": 50, "direct_metric": 0.82}, {"step": 100, "direct_metric": 0.88}]},
                            "matched_l2_random": {"trajectory_mean": [{"step": 0, "direct_metric": -0.4}, {"step": 50, "direct_metric": 0.5}, {"step": 100, "direct_metric": 0.7}]},
                            "rewired_deg": {"trajectory_mean": [{"step": 0, "direct_metric": -0.2}, {"step": 50, "direct_metric": 0.4}, {"step": 100, "direct_metric": 0.65}]},
                            "zero_init": {"trajectory_mean": [{"step": 0, "direct_metric": -0.8}, {"step": 50, "direct_metric": 0.3}, {"step": 100, "direct_metric": 0.6}]},
                        },
                        "summary_deltas": {
                            "reflow4_step0_direct": 0.7373,
                            "reflow4_final_direct": 0.90,
                            "reflow1_final_direct": 0.88,
                            "matched_l2_random_final_direct": 0.70,
                            "rewired_deg_final_direct": 0.65,
                            "matched_l2_random_step_to_match_reflow4_mid": None,
                            "rewired_deg_step_to_match_reflow4_mid": None,
                        },
                    },
                    "beta_world": {
                        "inits": {
                            "reflow_4step_matched": {"trajectory_mean": [{"step": 0, "direct_metric": 0.25}, {"step": 50, "direct_metric": 0.55}, {"step": 100, "direct_metric": 0.82}]},
                            "reflow_1step_matched": {"trajectory_mean": [{"step": 0, "direct_metric": 0.10}, {"step": 50, "direct_metric": 0.40}, {"step": 100, "direct_metric": 0.74}]},
                            "matched_l2_random": {"trajectory_mean": [{"step": 0, "direct_metric": 0.01}, {"step": 50, "direct_metric": 0.05}, {"step": 100, "direct_metric": 0.12}]},
                            "rewired_deg": {"trajectory_mean": [{"step": 0, "direct_metric": 0.02}, {"step": 50, "direct_metric": 0.08}, {"step": 100, "direct_metric": 0.18}]},
                            "zero_init": {"trajectory_mean": [{"step": 0, "direct_metric": val_b}, {"step": 50, "direct_metric": 0.04}, {"step": 100, "direct_metric": 0.10}]},
                        },
                        "summary_deltas": {
                            "reflow4_step0_direct": 0.25,
                            "reflow4_final_direct": 0.82,
                            "reflow1_final_direct": 0.74,
                            "matched_l2_random_final_direct": 0.12,
                            "rewired_deg_final_direct": 0.18,
                            "reflow4_step0_f_top5": 0.15,
                            "reflow4_final_f_top5": 0.51,
                            "matched_l2_random_step_to_match_reflow4_mid": None,
                            "rewired_deg_step_to_match_reflow4_mid": None,
                        },
                    },
                },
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
        "plot_head_basis_ofat_and_corpus",
        "plot_causal_direct_and_reflow_pareto",
        "plot_track2a_labelless_sculpting",
        "plot_track2b_supervised_rocket_curves",
        "render_u35_anchored_rocket_html_report",
        "render_all_u35_anchored_rocket_artifacts",
    )
    for name in expected_exports:
        assert hasattr(ghost_viz, name), f"Missing export {name} in ghost.viz"
        assert name in ghost_viz.__all__, f"Missing {name} in ghost.viz.__all__"


def test_anti_hardcode_synthetic_summary(tmp_path: Path) -> None:
    summary_path = tmp_path / "synthetic_summary.json"
    out_dir = tmp_path / "out"
    summary_path.write_text(json.dumps(_make_synthetic_summary()), encoding="utf-8")

    outputs = render_all_u35_anchored_rocket_artifacts(summary_path, out_dir)
    for png in EXPECTED_PNGS:
        p = out_dir / png
        assert p.is_file() and p.stat().st_size > 1000
    assert outputs["report"].is_file()

    html_text = outputs["report"].read_text(encoding="utf-8")
    for expected in ("alpha_world", "beta_world", "0.4242", "0.7373", "17.5", "PARTIAL"):
        assert expected in html_text, f"Missing synthetic token {expected!r} in report.html"

    leaked = ("0.5375", "0.5461", "112.69", "0.9300")
    for bad in leaked:
        assert bad not in html_text, f"Hardcoded production metric leaked into HTML: {bad!r}"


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

    outputs = render_all_u35_anchored_rocket_artifacts(summary_path, out_dir)
    for png in EXPECTED_PNGS:
        p = out_dir / png
        assert p.is_file() and p.stat().st_size > 1000
    assert outputs["report"].is_file()
    html_text = outputs["report"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") >= 4


def test_signed_zero_normalization(tmp_path: Path) -> None:
    summary_path = tmp_path / "neg_zero.json"
    out_dir = tmp_path / "out"
    summary_path.write_text(json.dumps(_make_synthetic_summary(neg_zero=True)), encoding="utf-8")

    outputs = render_all_u35_anchored_rocket_artifacts(summary_path, out_dir)
    html_text = outputs["report"].read_text(encoding="utf-8")
    assert "-0.000" not in html_text
    assert "-0.00" not in html_text


def test_cli_render_only_preserves_summary_sha256(tmp_path: Path) -> None:
    summary_path = tmp_path / "cli_summary.json"
    out_dir = tmp_path / "cli_out"
    summary_path.write_text(json.dumps(_make_synthetic_summary()), encoding="utf-8")
    hash_before = _sha256(summary_path)

    rc = main(
        [
            "--summary",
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


def test_real_artifact_render_smoke(tmp_path: Path) -> None:
    if not REAL_SUMMARY_PATH.is_file():
        pytest.skip(f"Real artifact not present: {REAL_SUMMARY_PATH}")
    out_dir = tmp_path / "real_render"
    outputs = render_all_u35_anchored_rocket_artifacts(REAL_SUMMARY_PATH, out_dir)
    for png in EXPECTED_PNGS:
        p = out_dir / png
        assert p.is_file() and p.stat().st_size > 5000
    html_text = outputs["report"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4
    assert "-0.000" not in html_text
