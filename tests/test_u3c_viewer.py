"""Contract tests for Phase U-3 Batch U3-C headless viewer (``u3_lora_wd_viewer``).

Covers:
1. AST static checks (INV-1 forbidden imports == 0, bare ``assert`` == 0).
2. Dynamic binding / anti-hardcoding (synthetic unknown worlds + zero leak of prod metrics).
3. Minimal / legacy schema backward compatibility (``{}`` and partial JSON).
4. Signed-zero normalization (no ``-0.000`` / ``-0.00`` in rendered HTML).
5. CLI ``--render-only`` input SHA-256 immutability and ``artifacts/`` write guard.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from ghost.viz import u3_lora_wd_viewer
from ghost.viz.u3_lora_wd_viewer import (
    main,
    render_all_u3_lora_wd_artifacts,
)

VIEWER_PATH = Path(__file__).resolve().parents[1] / "src" / "ghost" / "viz" / "u3_lora_wd_viewer.py"
FORBIDDEN_IMPORTS = ("ghost.worlds", "scipy", "pickle", "torch")
EXPECTED_PNGS = (
    "fig1_corpus_and_normalization_ofat.png",
    "fig2_five_world_causal_and_direct_gap.png",
    "fig3_cfg_ood_ofat_diagnostics.png",
    "fig4_reflow_distillation_pareto.png",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_summary(*, neg_zero: bool = False) -> dict[str, Any]:
    nz = -1e-8 if neg_zero else 0.4242
    nz_zero = -0.0 if neg_zero else 0.0
    return {
        "experiment": "synthetic_u3_test",
        "schema_version": "exp12_u3_5world_wd.v1",
        "mode": "synthetic",
        "created_at": "2026-12-26T00:00:00Z",
        "elapsed_seconds": 12.34,
        "trainable_param_count": 1024,
        "n_layer_groups": 4,
        "canonical_backbone_fingerprint_sha256": "deadbeef" * 8,
        "runtime": {
            "device": "cpu",
            "amp_dtype": "torch.float32",
            "bf16_eval_fp32": True,
        },
        "resume_telemetry": {
            "resume_enabled": False,
            "trained_corpus_count": 4,
            "resumed_corpus_count": 0,
            "trained_test_count": 2,
            "resumed_test_count": 0,
        },
        "ast_self_check": {
            "pass": True,
            "inv1_pass": True,
            "bare_assert_count": 0,
            "script_bare_assert_count": 0,
        },
        "test_vs_corpus_anchor_overlap": {
            "overall_mean_overlap_ratio": 0.0,
            "overall_max_overlap_ratio": 0.0,
        },
        "weight_diffusion": {
            "conditioner_feature_dim": 32,
            "teacher_checkpoint_roundtrip": {
                "exact_roundtrip": True,
                "max_abs_diff": nz_zero,
                "format": "ghost_conditional_weight_diffusion_safetensors_v3",
            },
        },
        "gate_evaluation": {
            "overall_status": "PASS",
            "n_passed": 5,
            "n_total": 5,
            "gates": {
                "U3B-G1": "PASS",
                "U3B-G2": "PASS",
                "U3B-G3": "PASS",
                "U3B-G4": "PASS",
                "U3B-G5": "PASS",
            },
            "details": {
                "U3B-G1": {"check_a": True},
                "U3B-G2": {"alpha_world_quality": True, "beta_world_quality": True},
                "U3B-G3": {"min_svd_retention_ge_0p90": True},
                "U3B-G4": {"matched_gt_random": True},
                "U3B-G5": {"reflow_ok": True},
            },
        },
        "corpus_summary": {
            "n_total_trunks": 4,
            "per_universe": {
                "alpha_world": {
                    "mean_val_r2": 0.7319,
                    "std_val_r2": 0.0123,
                    "mean_probe_r2": nz,
                    "std_probe_r2": 0.01,
                    "mean_final_lora_l2": 3.5,
                    "std_final_lora_l2": 0.2,
                    "mean_effective_rank": 4.2,
                },
                "beta_world": {
                    "mean_val_acc": 0.8123,
                    "std_val_acc": 0.02,
                    "mean_probe_acc": 0.7319,
                    "std_probe_acc": 0.015,
                    "mean_final_lora_l2": 5.1,
                    "std_final_lora_l2": 0.3,
                    "mean_effective_rank": 6.4,
                    "mean_f_top5": 0.88,
                },
            },
        },
        "test_targets_summary": {
            "n_total_trunks": 2,
            "per_universe": {
                "alpha_world": {
                    "mean_val_r2": 0.71,
                    "std_val_r2": 0.01,
                    "mean_probe_r2": 0.69,
                    "std_probe_r2": 0.02,
                },
                "beta_world": {
                    "mean_val_acc": 0.78,
                    "std_val_acc": 0.01,
                    "mean_probe_acc": 0.75,
                    "std_probe_acc": 0.02,
                },
            },
        },
        "ofat_normalization": {
            "raw_cross_domain_l2_ratio": 1.46,
            "raw_lora_l2_by_universe": {"alpha_world": 3.5, "beta_world": 5.1},
            "modes": {
                "coord_zscore": {
                    "direction_l2_ratio": 1.4,
                    "min_retention_ratio": 0.55,
                    "explained_variance_ratio": 0.91,
                    "five_universe_mean_matched_probe": 0.4242,
                    "total_latent_dim": 12,
                    "svd_retention_ratio_by_universe": {"alpha_world": 0.55, "beta_world": 0.72},
                },
                "norm_decoupled_group": {
                    "direction_l2_ratio": 1.0,
                    "min_retention_ratio": 0.95,
                    "explained_variance_ratio": 0.97,
                    "five_universe_mean_matched_probe": 0.7319,
                    "total_latent_dim": 16,
                    "svd_retention_ratio_by_universe": {"alpha_world": 0.95, "beta_world": 0.98},
                },
            },
        },
        "causal_evaluation": {
            "win_counts": {
                "matched_gt_random_init": 2,
                "matched_gt_swapped": 2,
                "matched_gt_rewired_deg": 2,
                "matched_gt_rewired_er": 2,
            },
            "per_universe": {
                "alpha_world": {
                    "probe_metric_name": "probe_r2",
                    "direct_metric_name": "val_r2",
                    "causal_wins": {
                        "matched_gt_random_init": True,
                        "matched_gt_swapped": True,
                        "matched_gt_rewired_deg": True,
                        "matched_gt_rewired_er": True,
                    },
                    "conditions": {
                        "random_init": {"probe_metric": {"mean": 0.10, "std": 0.01}, "direct_metric": {"mean": nz, "std": 0.01}},
                        "matched": {"probe_metric": {"mean": 0.7319, "std": 0.02}, "direct_metric": {"mean": 0.4242 if not neg_zero else -1e-8, "std": 0.01}},
                        "swapped": {"probe_metric": {"mean": 0.21, "std": 0.02}, "direct_metric": {"mean": 0.05, "std": 0.01}},
                        "rewired_deg": {"probe_metric": {"mean": 0.18, "std": 0.02}, "direct_metric": {"mean": 0.02, "std": 0.01}},
                        "rewired_er": {"probe_metric": {"mean": 0.15, "std": 0.02}, "direct_metric": {"mean": 0.01, "std": 0.01}},
                        "supervised_oracle": {"probe_metric": {"mean": 0.91, "std": 0.01}, "direct_metric": {"mean": 0.92, "std": 0.01}},
                    },
                },
                "beta_world": {
                    "probe_metric_name": "probe_acc",
                    "direct_metric_name": "val_acc",
                    "causal_wins": {
                        "matched_gt_random_init": True,
                        "matched_gt_swapped": True,
                        "matched_gt_rewired_deg": True,
                        "matched_gt_rewired_er": True,
                    },
                    "conditions": {
                        "random_init": {"probe_metric": {"mean": 0.05, "std": 0.01}, "direct_metric": {"mean": 0.05, "std": 0.01}},
                        "matched": {"probe_metric": {"mean": 0.4242 if not neg_zero else -0.0, "std": 0.02}, "direct_metric": {"mean": 0.31, "std": 0.01}},
                        "swapped": {"probe_metric": {"mean": 0.12, "std": 0.01}, "direct_metric": {"mean": 0.10, "std": 0.01}},
                        "rewired_deg": {"probe_metric": {"mean": 0.11, "std": 0.01}, "direct_metric": {"mean": 0.09, "std": 0.01}},
                        "rewired_er": {"probe_metric": {"mean": 0.09, "std": 0.01}, "direct_metric": {"mean": 0.08, "std": 0.01}},
                        "supervised_oracle": {"probe_metric": {"mean": 0.98, "std": 0.01}, "direct_metric": {"mean": 0.99, "std": 0.01}},
                    },
                },
            },
        },
        "ofat_clamped_cfg": {
            "clip_modes": ["clip_3p0", "clip_none"],
            "guidance_scales": [1.0, 1.5],
            "results": {
                "clip_3p0": {
                    "w_1.0": {
                        "guidance_scale": 1.0,
                        "five_universe_mean_probe_metric": 0.50,
                        "per_universe_probe_metric": {"alpha_world": 0.60, "beta_world": 0.40},
                    },
                    "w_1.5": {
                        "guidance_scale": 1.5,
                        "five_universe_mean_probe_metric": 0.58,
                        "per_universe_probe_metric": {"alpha_world": 0.73, "beta_world": 0.43},
                    },
                },
                "clip_none": {
                    "w_1.0": {
                        "guidance_scale": 1.0,
                        "five_universe_mean_probe_metric": 0.50,
                        "per_universe_probe_metric": {"alpha_world": 0.60, "beta_world": 0.40},
                    },
                    "w_1.5": {
                        "guidance_scale": 1.5,
                        "five_universe_mean_probe_metric": 0.58,
                        "per_universe_probe_metric": {"alpha_world": 0.73, "beta_world": 0.43},
                    },
                },
            },
        },
        "ofat_cond_ood_decay": {
            "decay_scale_on": 1.5,
            "threshold": 2.5,
            "in_domain_max_abs_diff": nz_zero,
            "n_in_domain_corpus_checked": 4,
            "n_in_domain_test_checked": 2,
            "extreme_ood_comparison": {
                "alpha_world": {"ood_gate_off": 1.0, "ood_gate_on": nz_zero},
                "beta_world": {"ood_gate_off": 1.0, "ood_gate_on": nz_zero},
            },
            "rewired_comparison": {
                "alpha_world": {
                    "rewired_deg": {"ood_gate_on_mean": 0.02},
                    "rewired_er": {"ood_gate_on_mean": 0.03},
                },
                "beta_world": {
                    "rewired_deg": {"ood_gate_on_mean": 0.01},
                    "rewired_er": {"ood_gate_on_mean": 0.02},
                },
            },
        },
        "reflow_distillation": {
            "teacher_steps": 20,
            "teacher_five_universe_mean_probe_metric": 0.5781,
            "teacher_latency": {"pure_ode_mean_ms": 50.0, "net_forward_nfe": 40, "steps": 20},
            "student_checkpoint_roundtrip": {
                "exact_roundtrip": True,
                "max_abs_diff": nz_zero,
                "format": "ghost_conditional_weight_diffusion_safetensors_v3",
            },
            "student_steps_eval": {
                "step_1": {
                    "steps": 1,
                    "five_universe_mean_probe_metric": 0.55,
                    "retention_vs_teacher_mean": 0.9514,
                    "pure_ode_speedup_ratio": 12.34,
                    "latency": {"pure_ode_mean_ms": 4.05, "net_forward_nfe": 1, "steps": 1},
                    "per_universe_retention_vs_teacher": {"alpha_world": 0.94, "beta_world": 0.96},
                },
                "step_4": {
                    "steps": 4,
                    "five_universe_mean_probe_metric": 0.58,
                    "retention_vs_teacher_mean": 1.0033,
                    "pure_ode_speedup_ratio": 4.5,
                    "latency": {"pure_ode_mean_ms": 11.11, "net_forward_nfe": 4, "steps": 4},
                    "per_universe_retention_vs_teacher": {"alpha_world": 1.01, "beta_world": 1.0},
                },
            },
        },
    }


def test_ast_inv1_and_no_bare_assert() -> None:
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


def test_dynamic_binding_and_no_hardcoded_prod_values(tmp_path: Path) -> None:
    summary_path = tmp_path / "synthetic_summary.json"
    out_dir = tmp_path / "out"
    summary_path.write_text(json.dumps(_make_synthetic_summary()), encoding="utf-8")

    outputs = render_all_u3_lora_wd_artifacts(summary_path, out_dir)
    for png in EXPECTED_PNGS:
        p = out_dir / png
        assert p.is_file() and p.stat().st_size > 1000
    assert outputs["report"].is_file()

    html_text = outputs["report"].read_text(encoding="utf-8")
    for expected in ("alpha_world", "beta_world", "0.4242", "0.7319", "12.34"):
        assert expected in html_text, f"Missing synthetic value {expected!r} in report.html"

    leaked = ("0.6237", "0.8507", "0.5473", "109.50", "maze_quality", "modular_quality")
    for bad in leaked:
        assert bad not in html_text, f"Hardcoded production token leaked into HTML: {bad!r}"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"schema_version": "legacy_v0", "experiment": "minimal_legacy"},
    ],
)
def test_minimal_and_legacy_schema_compatibility(tmp_path: Path, payload: dict[str, Any]) -> None:
    summary_path = tmp_path / "legacy_summary.json"
    out_dir = tmp_path / "out"
    summary_path.write_text(json.dumps(payload), encoding="utf-8")

    outputs = render_all_u3_lora_wd_artifacts(summary_path, out_dir)
    for png in EXPECTED_PNGS:
        assert (out_dir / png).is_file() and (out_dir / png).stat().st_size > 1000
    assert outputs["report"].is_file()
    html_text = outputs["report"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") >= 4


def test_negative_zero_normalization(tmp_path: Path) -> None:
    summary_path = tmp_path / "neg_zero.json"
    out_dir = tmp_path / "out"
    summary_path.write_text(json.dumps(_make_synthetic_summary(neg_zero=True)), encoding="utf-8")

    outputs = render_all_u3_lora_wd_artifacts(summary_path, out_dir)
    html_text = outputs["report"].read_text(encoding="utf-8")
    assert "-0.000" not in html_text
    assert "-0.00" not in html_text


def test_cli_render_only_immutability_and_artifacts_guard(tmp_path: Path) -> None:
    summary_path = tmp_path / "cli_summary.json"
    out_dir = tmp_path / "cli_out"
    summary_path.write_text(json.dumps(_make_synthetic_summary()), encoding="utf-8")
    hash_before = _sha256(summary_path)

    rc = main(
        [
            "--summary-path",
            str(summary_path),
            "--output-dir",
            str(out_dir),
            "--render-only",
        ]
    )
    assert rc == 0
    assert _sha256(summary_path) == hash_before

    for png in EXPECTED_PNGS:
        assert (out_dir / png).is_file()
    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") >= 4

    # artifacts/ guard must refuse without --allow-artifacts-output
    guarded_dir = tmp_path / "artifacts" / "should_fail"
    with pytest.raises(ValueError, match="artifacts/"):
        main(
            [
                "--summary-path",
                str(summary_path),
                "--output-dir",
                str(guarded_dir),
                "--render-only",
            ]
        )

    # Sanity: module exports all 6 public functions
    for fn_name in (
        "plot_corpus_and_normalization_ofat",
        "plot_five_world_causal_and_direct_gap",
        "plot_cfg_and_ood_ofat_diagnostics",
        "plot_reflow_distillation_pareto",
        "render_u3_lora_wd_html_report",
        "render_all_u3_lora_wd_artifacts",
    ):
        assert hasattr(u3_lora_wd_viewer, fn_name)
