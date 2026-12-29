"""Unit and contract tests for Batch W6-C group_ood_viewer (INV-1, P-6, R-7)."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

from ghost.viz import (
    plot_diameter_ladder_and_solvability,
    plot_dual_track_g_and_a,
    plot_five_to_six_world_fault_closure,
    plot_group_bodies_and_consensus,
    render_all_group_ood_artifacts,
    render_group_ood_html_report,
)
from ghost.viz import group_ood_viewer as viewer

_REPO_ROOT = Path(__file__).resolve().parents[1]
_VIEWER_PATH = _REPO_ROOT / "src" / "ghost" / "viz" / "group_ood_viewer.py"
_NEG_ZERO_PATTERN = re.compile(r"(?<![0-9])-0\.0+(?![0-9])")

_EXPECTED_PNG_NAMES = (
    "group_bodies_and_consensus.png",
    "five_to_six_world_fault_closure.png",
    "diameter_ladder_and_solvability.png",
    "dual_track_g_commutator_and_a_harmonic.png",
)


def _make_dummy_summary() -> dict[str, Any]:
    def _ood(ratio: float, z: float, cluster: str, quad: str) -> dict[str, Any]:
        return {
            "atlas_ood_ratio": ratio,
            "local_block_ood_ratio": ratio * 0.9,
            "geodesic_block_ood_ratio": ratio,
            "closest_cluster": cluster,
            "quadrant": quad,
            "struct_z_score": z,
        }

    def _world(wk: str, role: str, acc: float, cal: float, r5: float, r6: float, diam: int) -> dict[str, Any]:
        return {
            "world_key": wk,
            "role": role,
            "diameter": diam,
            "selected_layers": {"g": "gru_2", "c": "conv_3", "t": "block_4"},
            "bodies": {
                "transformer": {"eval_acc": acc, "random_eval_acc": 0.01},
                "gru": {"eval_acc": min(0.99, acc + 0.1), "random_eval_acc": 0.01},
                "pair_cnn": {"eval_acc": max(0.05, acc - 0.1), "random_eval_acc": 0.01},
            },
            "max_raw_cal": 0.02,
            "consensus_060": {
                "gt_cal": cal,
                "gt_f1": 0.4321,
                "beats_max_raw_cal": True,
                "beats_max_null_cal": True,
                "rewired_nulls": {"max_null_cal": -1e-6},
                "stats": {"lcc_ratio": 0.98, "isolated_ratio": 0.02, "mean_degree": 6.4},
                "ood_5w": _ood(r5, 12.345, "lorenz", "unknown_frontier"),
                "ood_6w": _ood(r6, 12.345, "group", "known_in_atlas"),
            },
            "diagnostic_latent_only_060": {
                "gt_cal": cal + 0.015,
            },
        }

    sec1 = {
        "dummy_group_alpha": _world("dummy_group_alpha", "corpus", 0.7319, 0.2222, 2.2, 0.31, 14),
        "dummy_holdout_beta": _world("dummy_holdout_beta", "holdout", 0.8123, 0.2444, 2.5, 0.42, 16),
    }

    return {
        "schema_version": "synthetic_group_dummy_v1",
        "total_elapsed_sec": 123.45,
        "config": {
            "ghost_state_sampling_version": "dummy_sampling_v9",
            "n_unique_worlds": 2,
        },
        "runtime": {"device": "cpu"},
        "resume_audit": {"n_resumed": 1, "n_trained": 1},
        "gates": {
            "W6B-G1": {"status": "PASS", "n_dn_target_worlds_pass": 2},
            "W6B-G2": {"status": "PASS", "broken_noise_6w_quadrant": "4/4"},
            "W6B-G3": {"status": "PASS", "undirected_isomorphism_gt_axis1_diff": 0.0},
            "W6B-G4": {"status": "PASS", "track_a_anchored_harmonic_ok": True},
            "W6B-G5": {"status": "PASS", "weights_format": "safetensors"},
        },
        "section1_worlds_and_bodies": sec1,
        "section2_contrasts_and_ladders": {
            "diameter_ladder": {
                "spearman_rho_gt_atlas_5w": 0.888,
                "spearman_rho_consensus_atlas_5w": -0.777,
                "gt_only_reference_dummy": {"diameter": 30, "ood_5w": {"atlas_ood_ratio": 2.9}},
                "rows": [
                    {
                        "world_key": "dummy_group_alpha",
                        "diameter": 14,
                        "gt_ood_5w": _ood(2.1, 12.345, "lorenz", "unknown_frontier"),
                        "consensus_ood_5w": _ood(2.2, 12.345, "lorenz", "unknown_frontier"),
                        "consensus_ood_6w": _ood(0.31, 12.345, "group", "known_in_atlas"),
                    },
                    {
                        "world_key": "dummy_holdout_beta",
                        "diameter": 16,
                        "gt_ood_5w": _ood(2.7, 12.345, "lorenz", "unknown_frontier"),
                        "consensus_ood_5w": _ood(2.5, 12.345, "lorenz", "unknown_frontier"),
                        "consensus_ood_6w": _ood(0.42, 12.345, "group", "known_in_atlas"),
                    },
                ],
            },
            "solvability_contrast": {
                "rows": [
                    {
                        "world_key": "dummy_group_alpha",
                        "solvable": True,
                        "derived_length": 2,
                        "body_eval_acc": {"transformer": 0.7319, "gru": 0.8319, "pair_cnn": 0.6319},
                        "track_g_mode1_matched": 0.99,
                    }
                ]
            },
        },
        "section3_5w_to_6w_closure": {
            "atlas_6w_expansion_audit": {
                "max_existing_5_cluster_threshold_drift": -0.0,
                "roundtrip_max_abs_diff": -1e-6,
            },
            "broken_noise_6w": {
                "n_quadrant_broken_noise": 4,
                "n_total": 4,
                "items": [
                    {"atlas_ood_ratio_6w": 2.4, "struct_z_score_6w": -1e-6},
                    {"atlas_ood_ratio_6w": 1.9, "struct_z_score_6w": 0.25},
                ],
            },
            "latency_summary": {"mean_axis1_speedup_ratio": 12.345},
            "unseen_holdouts_5w_to_6w_closure": {
                "dummy_holdout_beta": {
                    "ood_5w": _ood(2.5, 12.345, "lorenz", "unknown_frontier"),
                    "ood_6w": _ood(0.42, 12.345, "group", "known_in_atlas"),
                }
            },
        },
        "section4_track_g_mode1_and_commutator": {
            "families": {
                "dummy_abelian": {
                    "mode1_matched": 1.0,
                    "mode1_scalar": 0.01,
                    "mode1_rewired_deg": 0.02,
                    "mode1_rewired_er": 0.01,
                    "commutator_norm": 3.21e-12,
                    "is_non_abelian": False,
                    "cpu_latency": {"mode1_vs_neural_latency_ratio": 5.5},
                },
                "dummy_nonabelian": {
                    "mode1_matched": 0.98,
                    "mode1_scalar": 0.02,
                    "mode1_rewired_deg": 0.01,
                    "mode1_rewired_er": 0.01,
                    "commutator_norm": 12.345,
                    "is_non_abelian": True,
                    "cpu_latency": {"mode1_vs_neural_latency_ratio": 9.1},
                },
            },
            "undirected_isomorphism_control": {
                "gt_axis1_ood_diff": -0.0,
                "commutator_norm_ratio": 1.23e12,
            },
        },
        "section5_track_a_and_atlas_v1_schema": {
            "track_a_anchored_harmonic": {
                "latent_dim": 32,
                "random_init": {"direct_acc": 0.01, "probe_acc": 0.02, "health": {"effective_rank": 2.1}},
                "trained": {"direct_acc": 0.7319, "probe_acc": 0.4567, "health": {"effective_rank": 11.5}},
            },
            "atlas_v1_transition_schema": {
                "n_worlds_verified": 2,
                "total_transition_records": 9876,
                "all_exact_group_mul_ok": True,
            },
        },
    }


def test_group_ood_viewer_ast_isolation_and_zero_bare_assert() -> None:
    """INV-1: No ghost.worlds/scipy/pickle/torch imports, zero bare asserts, reuses _common."""
    source = _VIEWER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_VIEWER_PATH))
    forbidden_prefixes = ("ghost.worlds", "scipy", "pickle", "torch")

    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert), f"Bare assert found at line {node.lineno}"
        if isinstance(node, ast.Import):
            for alias in node.names:
                for prefix in forbidden_prefixes:
                    assert not (
                        alias.name == prefix or alias.name.startswith(prefix + ".")
                    ), f"Forbidden import: {alias.name!r}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for prefix in forbidden_prefixes:
                assert not (
                    mod == prefix or mod.startswith(prefix + ".")
                ), f"Forbidden from-import: {mod!r}"

    assert "from ghost.viz._common import" in source
    for fn in (
        plot_group_bodies_and_consensus,
        plot_five_to_six_world_fault_closure,
        plot_diameter_ladder_and_solvability,
        plot_dual_track_g_and_a,
        render_group_ood_html_report,
        render_all_group_ood_artifacts,
    ):
        assert callable(fn)


def test_group_ood_viewer_dynamic_binding_and_neg_zero(tmp_path: Path) -> None:
    """P-6: Synthetic dummy JSON renders sentinels with zero leakage and zero -0.000."""
    dummy = _make_dummy_summary()
    out_dir = tmp_path / "dummy_out"
    rendered = render_all_group_ood_artifacts(dummy, out_dir)

    for png_name in _EXPECTED_PNG_NAMES:
        fpath = out_dir / png_name
        assert fpath.is_file()
        data = fpath.read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(data) > 2000

    html_text = rendered["report"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4

    # Sentinel dummy names and numbers must appear
    for expected in (
        "dummy_group_alpha",
        "dummy_holdout_beta",
        "0.7319",
        "12.3450",
        "9876",
        "dummy_sampling_v9",
    ):
        assert expected in html_text, f"Missing expected sentinel {expected!r}"

    # Production-specific strings must NOT leak
    for leaked in ("40094", "37.07", "17.8885", "holdout_d91_j3_s342"):
        assert leaked not in html_text, f"Hardcoded production string leaked: {leaked!r}"

    # No signed zeros
    assert "-0.000" not in html_text
    assert "-0.00" not in html_text
    assert _NEG_ZERO_PATTERN.search(html_text) is None


@pytest.mark.parametrize(
    "minimal_summary",
    [
        {},
        {"gates": {}, "section1_worlds_and_bodies": {}},
        {
            "gates": {"W6B-G1": {"status": "PASS"}},
            "section1_worlds_and_bodies": {},
            "section2_contrasts_and_ladders": {},
            "section3_5w_to_6w_closure": {},
            "section4_track_g_mode1_and_commutator": {},
            "section5_track_a_and_atlas_v1_schema": {},
        },
    ],
)
def test_group_ood_viewer_minimal_legacy_schema_compat(
    tmp_path: Path, minimal_summary: dict[str, Any]
) -> None:
    """R-7: Viewer must render cleanly on empty or minimal legacy summary payloads."""
    out_dir = tmp_path / "min_out"
    rendered = render_all_group_ood_artifacts(minimal_summary, out_dir)
    for png_name in _EXPECTED_PNG_NAMES:
        fpath = out_dir / png_name
        assert fpath.is_file()
        assert fpath.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    html_text = rendered["report"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4
    assert _NEG_ZERO_PATTERN.search(html_text) is None


def test_group_ood_viewer_render_only_cli_preserves_sha256(tmp_path: Path) -> None:
    """CLI --render-only must generate all 4 PNGs + report.html without touching summary.json."""
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(_make_dummy_summary(), indent=2), encoding="utf-8")
    sha_before = hashlib.sha256(summary_path.read_bytes()).hexdigest()

    out_dir = tmp_path / "cli_out"
    rc = viewer.main(
        ["--summary-json", str(summary_path), "--output-dir", str(out_dir), "--render-only"]
    )
    assert rc == 0
    sha_after = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    assert sha_before == sha_after

    for fname in (*_EXPECTED_PNG_NAMES, "report.html"):
        assert (out_dir / fname).is_file()
