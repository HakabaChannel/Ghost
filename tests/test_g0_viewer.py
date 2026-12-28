"""Tests for Phase G-0 / G-0.5 Direct-on-Ghost Viewer (INV-1, P-6 dynamic binding, legacy schema)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from ghost.viz import g0_direct_ghost_viewer as viewer

_VIEWER_PATH = Path(__file__).resolve().parents[1] / "src" / "ghost" / "viz" / "g0_direct_ghost_viewer.py"


def _make_dummy_summary(*, include_g05_audits: bool = True) -> dict[str, Any]:
    """Build synthetic dummy summary with unique sentinel numbers (no real run metrics)."""
    worlds: dict[str, Any] = {
        "alpha_cont": {
            "family": "continuous_graph",
            "mode1": {
                "metric_name": "r2",
                "n_causal_wins": 3,
                "delta_vs_raw_input_kernel": 0.3141,
                "conditions": {
                    "matched_sheaf_hopfield": {
                        "direct_metric": 0.7777,
                        "probe_metric": 0.7888,
                        "health": {"effective_rank": 6.5, "is_collapsed": False},
                    },
                    "raw_input_kernel": {"direct_metric": 0.4636},
                    "scalar_diffusion": {"direct_metric": 0.7500},
                    "rewired_deg": {"direct_metric": -0.00001},
                    "rewired_er": {"direct_metric": 0.0500},
                    "swapped": {"direct_metric": -0.1234},
                },
            },
            "mode2": {
                "n_causal_wins": 3,
                "oracle_gt_random": True,
                "conditions": {
                    "matched_frozen_substrate": {
                        "direct_metric": 0.8123,
                        "probe_metric": 0.8234,
                        "param_counts": {"trainable_boundary_params": 1111},
                        "health": {"effective_rank": 5.2, "is_collapsed": False},
                    },
                    "rewired_deg_substrate": {"direct_metric": 0.5111},
                    "rewired_er_substrate": {"direct_metric": 0.5222},
                    "swapped_substrate": {"direct_metric": 0.4333},
                    "vanilla_transformer": {
                        "direct_metric": 0.7654,
                        "param_counts": {"total_trainable_params": 44444},
                    },
                    "random_init": {"direct_metric": -0.00002},
                },
                "latency_telemetry": {
                    "ghost_substrate_ms_per_batch": 1.11,
                    "vanilla_transformer_ms_per_batch": 0.99,
                    "latency_ratio_vs_transformer": 1.12,
                },
            },
        },
        "beta_disc": {
            "family": "discrete_algorithmic",
            "commutator_norm": 9.876,
            "mode1": {
                "metric_name": "exact_match",
                "n_causal_wins": 3,
                "delta_vs_raw_input_kernel": 0.6543,
                "delta_vs_scalar_diffusion": 0.7654,
                "conditions": {
                    "matched_action_householder": {
                        "direct_metric": 0.8888,
                        "probe_metric": 0.6666,
                        "health": {"effective_rank": 22.1, "is_collapsed": False},
                    },
                    "scalar_diffusion": {"direct_metric": 0.1234},
                    "raw_input_kernel": {"direct_metric": 0.2345},
                    "rewired_deg": {"direct_metric": 0.0111},
                    "rewired_er": {"direct_metric": 0.0122},
                    "swapped": {"direct_metric": 0.0222},
                },
            },
            "mode2": {
                "n_causal_wins": 3,
                "oracle_gt_random": True,
                "conditions": {
                    "matched_frozen_substrate": {
                        "direct_metric": 0.6789,
                        "probe_metric": 0.6543,
                        "param_counts": {"trainable_boundary_params": 22222},
                        "health": {"effective_rank": 12.4, "is_collapsed": False},
                    },
                    "rewired_deg_substrate": {"direct_metric": 0.0100},
                    "rewired_er_substrate": {"direct_metric": 0.0150},
                    "swapped_substrate": {"direct_metric": 0.0250},
                    "vanilla_transformer": {
                        "direct_metric": 0.5432,
                        "param_counts": {"total_trainable_params": 55555},
                    },
                    "random_init": {"direct_metric": 0.0010},
                },
                "latency_telemetry": {
                    "ghost_substrate_ms_per_batch": 0.85,
                    "vanilla_transformer_ms_per_batch": 1.10,
                    "latency_ratio_vs_transformer": 0.77,
                },
            },
        },
    }
    payload: dict[str, Any] = {
        "schema_version": "exp14_g0_direct_ghost_exec.v1",
        "phase_revision": "SYNTH-TEST",
        "elapsed_seconds": 12.34,
        "runtime": {"device": "cpu"},
        "universe_order": ["alpha_cont", "beta_disc"],
        "safetensors_audit": {"exact_zero_roundtrip": True},
        "worlds": worlds,
        "gate_evaluation": {
            "overall_verdict": "PASS",
            "n_gates_passed": 4,
            "n_gates_total": 4,
            "gates": {
                "G0-1": {
                    "name": "Synthetic Causal",
                    "status": "PASS",
                    "passed": True,
                    "mode1_causal_wins": 15,
                    "mode2_causal_wins": 15,
                    "oracle_gt_random_worlds": 5,
                },
                "G0-2": {
                    "name": "Synthetic Trap-1",
                    "status": "PASS",
                    "passed": True,
                    "mean_mode1_delta_r2_vs_raw": 0.3141,
                    "mean_mode2_continuous_direct_r2": 0.8123,
                },
                "G0-3": {
                    "name": "Synthetic Trap-3",
                    "status": "PASS",
                    "passed": True,
                    "modular_householder_acc": 0.9123,
                    "modular_delta_vs_scalar": 0.8123,
                    "dyck_householder_exact": 0.8888,
                    "dyck_delta_vs_scalar": 0.7654,
                },
                "G0-4": {
                    "name": "Synthetic Latency",
                    "status": "PASS",
                    "passed": True,
                    "max_latency_ratio_vs_transformer": 1.12,
                    "mean_latency_ratio_vs_transformer": 0.945,
                    "threshold_max_latency_ratio": 2.0,
                    "safetensors_exact_roundtrip": True,
                },
            },
        },
    }
    if include_g05_audits:
        payload["g05_audits"] = {
            "all_exact_equivalent_lt_1e5": True,
            "exact_equivalence_max_abs_diff": {
                "alpha_cont_cache_vs_uncached": 1.2e-7,
                "beta_disc_fast_vs_sequential": 3.4e-7,
            },
            "ofat_continuous_mlp_vs_geometric": {
                "alpha_cont": {
                    "mlp_causal_margin_vs_deg": 0.012,
                    "geometric_causal_margin_vs_deg": 0.301,
                }
            },
            "ofat_discrete_hopfield_vs_linear": {
                "beta_disc": {
                    "linear_readout_direct_metric": 0.222,
                    "hopfield_readout_direct_metric": 0.6789,
                }
            },
        }
    return payload


def test_viewer_ast_layer_isolation_and_zero_bare_assert() -> None:
    """Enforce INV-1 (no ghost.worlds/scipy/pickle/torch) and zero bare asserts in viewer."""
    source = _VIEWER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_VIEWER_PATH))
    forbidden_roots = {"scipy", "pickle", "torch"}

    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert), f"Bare assert found at line {node.lineno}."
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in forbidden_roots, f"Forbidden import {alias.name!r}."
                assert not alias.name.startswith("ghost.worlds"), f"Forbidden import {alias.name!r}."
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            assert root not in forbidden_roots, f"Forbidden import from {mod!r}."
            assert not mod.startswith("ghost.worlds"), f"Forbidden import from {mod!r}."


def test_viewer_dynamic_binding_no_hardcoded_metrics_and_read_only(tmp_path: Path) -> None:
    """Render synthetic dummy JSON, verify zero hardcoded real metrics, no -0.000, and read-only."""
    summary_path = tmp_path / "summary.json"
    dummy = _make_dummy_summary(include_g05_audits=True)
    raw_bytes = (json.dumps(dummy, indent=2) + "\n").encode("utf-8")
    summary_path.write_bytes(raw_bytes)

    rc = viewer.main(["--summary", str(summary_path), "--output-dir", str(tmp_path), "--render-only"])
    assert rc == 0
    # Strict read-only: summary.json must be byte-identical.
    assert summary_path.read_bytes() == raw_bytes

    html_path = tmp_path / "report.html"
    assert html_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")

    # Sentinel values from dummy JSON must appear.
    assert "SYNTH-TEST" in html_text
    assert "0.7777" in html_text
    assert "0.8888" in html_text
    assert "data:image/png;base64," in html_text
    # Signed zero must never appear.
    assert "-0.0000" not in html_text
    assert "-0.000" not in html_text
    # Real run numbers or real universe names must NOT leak into synthetic report.
    for leaked in ("0.8999", "0.8111", "0.8647", "Pendulum", "Lorenz", "Dyck-2"):
        assert leaked not in html_text, f"Hardcoded string leaked into synthetic report: {leaked!r}"

    for fname in (
        "fig1_mode1_causal_breakthrough.png",
        "fig2_mode2_causal_and_tf.png",
        "fig3_latency_and_params.png",
        "fig4_gates_and_health.png",
    ):
        fpath = tmp_path / fname
        assert fpath.is_file() and fpath.stat().st_size > 2000


def test_viewer_legacy_minimal_schema_backward_compatibility(tmp_path: Path) -> None:
    """Viewer must render legacy G-0 summaries lacking g05_audits and minimal empty schemas."""
    # 1. Legacy G-0 summary without g05_audits
    legacy_path = tmp_path / "legacy_summary.json"
    legacy_path.write_text(json.dumps(_make_dummy_summary(include_g05_audits=False)), encoding="utf-8")
    out_legacy = tmp_path / "legacy_out"
    res = viewer.render_direct_ghost_report(legacy_path, out_legacy)
    assert res["report_html"].is_file()

    # 2. Bare minimal schema
    min_path = tmp_path / "minimal_summary.json"
    min_path.write_text(json.dumps({"schema_version": "legacy.v0", "worlds": {}}), encoding="utf-8")
    out_min = tmp_path / "min_out"
    res_min = viewer.render_direct_ghost_report(min_path, out_min)
    assert res_min["report_html"].is_file()
