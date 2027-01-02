"""Synthetic, contract, AST-isolation, and real-artifact audit tests for Milestone M1D."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from ghost.probe import load_json_strict, save_json_atomic

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = REPO_ROOT / "experiments" / "exp17_readout_decomposition_audit.py"
REAL_17B_PATH = REPO_ROOT / "artifacts" / "exp17b_ghost_projection_pilot" / "summary.json"
REAL_17D_PATH = REPO_ROOT / "artifacts" / "exp17d_sheaf_steer" / "summary.json"
REAL_M1D_PATH = (
    REPO_ROOT / "artifacts" / "exp17d_sheaf_steer" / "readout_decomposition_summary.json"
)


def _load_audit_mod() -> Any:
    spec = importlib.util.spec_from_file_location(
        "exp17_readout_decomposition_audit_testmod", str(AUDIT_SCRIPT)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {AUDIT_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp17_readout_decomposition_audit_testmod"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def audit_mod() -> Any:
    return _load_audit_mod()


def _assert_json_finite(payload: Any) -> None:
    encoded = json.dumps(payload, allow_nan=False)
    assert isinstance(encoded, str) and len(encoded) > 0


def _build_synthetic_summaries(
    *,
    body_ids: list[str],
    comm_sids: list[str],
    noncomm_sids: list[str],
    high_pairs: set[tuple[str, str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    per_scenario_pool: dict[str, Any] = {}
    per_scenario_17b: dict[str, Any] = {}
    per_shard_17d: list[dict[str, Any]] = []

    all_sids = [(sid, "commutative") for sid in comm_sids] + [
        (sid, "noncommutative") for sid in noncomm_sids
    ]

    for s_idx, (sid, alg) in enumerate(all_sids):
        per_scenario_pool[sid] = {
            "scenario_id": sid,
            "pool": "primary_state_normal",
            "algebra_class": alg,
        }
        per_body_17b: dict[str, Any] = {}
        for b_idx, bid in enumerate(body_ids):
            is_high = (bid, sid) in high_pairs
            if alg == "commutative":
                d75 = 0.14 + 0.01 * b_idx + 0.002 * s_idx
                nat17b = 0.15 + 0.005 * b_idx
                nat17d = 0.80 if is_high else 0.12 + 0.01 * b_idx
                omf = 0.08 + 0.01 * b_idx
                ofa = 0.12 + 0.01 * b_idx
                otp = 0.04 + 0.005 * b_idx
                stp = 0.005
                xtp = 0.004
            else:
                d75 = 0.65 if is_high else 0.60 + 0.01 * b_idx
                nat17b = 0.40 if is_high else 0.22 + 0.01 * b_idx
                nat17d = 0.78 if is_high else 0.24 + 0.01 * b_idx
                omf = (1.10 if is_high else 0.14) + 0.01 * b_idx
                ofa = (0.34 if is_high else 0.22) + 0.01 * b_idx
                otp = (0.60 if is_high else 0.07) + 0.005 * b_idx
                stp = -0.02 if is_high else 0.004
                xtp = -0.01 if is_high else 0.015

            per_body_17b[bid] = {
                "by_depth": {
                    "0": {"ridge_acc": 0.12},
                    "50": {"ridge_acc": 0.5 * (0.12 + d75)},
                    "75": {"ridge_acc": d75},
                },
                "native_llm_acc": nat17b,
            }
            per_shard_17d.append(
                {
                    "target_body_id": bid,
                    "scenario_id": sid,
                    "base_native_acc": nat17d,
                    "mode_a_oracle_full_margin_flip": omf,
                    "mode_a_oracle_full_flip_acc": ofa,
                    "mode_a_oracle_full_true_push": otp,
                    "mode_a_self_true_push": stp,
                    "mode_a_xarch_true_push": xtp,
                }
            )
        per_scenario_17b[sid] = {"scenario_id": sid, "per_body": per_body_17b}

    sum_17b = {
        "analysis_version": "exp17b_projection_v1",
        "body_ids": body_ids,
        "per_scenario_pool": per_scenario_pool,
        "pillar1_depth_readout": {"per_scenario": per_scenario_17b},
    }
    sum_17d = {
        "analysis_version": "exp17d_sheaf_steer_v1",
        "body_ids": body_ids,
        "readout_stratification": {
            "threshold": 0.5,
            "per_shard": per_shard_17d,
        },
    }
    return sum_17b, sum_17d


# ---------------------------------------------------------------------------
# 1. AST Isolation & Zero Bare Asserts
# ---------------------------------------------------------------------------


def test_m1d_ast_isolation_and_zero_bare_asserts() -> None:
    forbidden = (
        "torch",
        "transformers",
        "scipy",
        "sklearn",
        "pickle",
        "matplotlib",
        "ghost.worlds",
        "ghost.viz",
    )
    tree = ast.parse(AUDIT_SCRIPT.read_text(encoding="utf-8"), filename=str(AUDIT_SCRIPT))
    bare_asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert len(bare_asserts) == 0, f"Found bare assert in {AUDIT_SCRIPT}"

    for node in ast.walk(tree):
        mods: list[str] = []
        if isinstance(node, ast.Import):
            mods.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
        for mod in mods:
            assert not any(
                mod == bad or mod.startswith(bad + ".") for bad in forbidden
            ), f"Forbidden import {mod!r} in {AUDIT_SCRIPT}"


# ---------------------------------------------------------------------------
# 2. Output Guard, Read-Only Guarantee, & Synthetic Decomposition Tests
# ---------------------------------------------------------------------------


def test_synthetic_decomposition_partition_cis_and_guards(
    audit_mod: Any, tmp_path: Path
) -> None:
    body_ids = ["mamba_1p4b", "qwen25_1p5b", "smollm2_1p7b"]
    comm_sids = [f"eval_comm_{i}" for i in range(8)]
    noncomm_sids = [f"eval_noncomm_{i}" for i in range(8)]

    # Exactly 10 high_readout (all noncomm): 1 mamba, 5 qwen, 4 smollm2
    high_pairs: set[tuple[str, str]] = {
        ("mamba_1p4b", noncomm_sids[0]),
        *[("qwen25_1p5b", noncomm_sids[i]) for i in range(5)],
        *[("smollm2_1p7b", noncomm_sids[i]) for i in range(4)],
    }
    sum_17b, sum_17d = _build_synthetic_summaries(
        body_ids=body_ids,
        comm_sids=comm_sids,
        noncomm_sids=noncomm_sids,
        high_pairs=high_pairs,
    )

    p17b = tmp_path / "exp17b_summary.json"
    p17d = tmp_path / "exp17d_summary.json"
    save_json_atomic(p17b, sum_17b)
    save_json_atomic(p17d, sum_17d)
    hash_17b_before = hashlib.sha256(p17b.read_bytes()).hexdigest()
    hash_17d_before = hashlib.sha256(p17d.read_bytes()).hexdigest()

    # Artifacts output guard
    with pytest.raises(ValueError, match="allow-artifacts-output"):
        audit_mod.run_readout_decomposition_audit(
            p17b,
            p17d,
            output_dir=Path("artifacts/forbidden_dir"),
            allow_artifacts_output=False,
        )

    out_dir = tmp_path / "out"
    res1 = audit_mod.run_readout_decomposition_audit(
        p17b,
        p17d,
        output_dir=out_dir,
        n_boot=500,
        seed=17000,
    )
    res2 = audit_mod.run_readout_decomposition_audit(
        p17b,
        p17d,
        output_dir=None,
        n_boot=500,
        seed=17000,
    )

    # Read-only input guarantee
    assert hashlib.sha256(p17b.read_bytes()).hexdigest() == hash_17b_before
    assert hashlib.sha256(p17d.read_bytes()).hexdigest() == hash_17d_before

    out_file = out_dir / "readout_decomposition_summary.json"
    assert out_file.is_file()
    loaded = load_json_strict(out_file)
    _assert_json_finite(loaded)

    # Deterministic across identical seeds
    assert res1["strata"] == res2["strata"]
    assert loaded["counts"]["total_shards"] == 48
    assert loaded["counts"]["high_readout"] == 10
    assert loaded["counts"]["low_readout"] == 38
    assert loaded["counts"]["low_readout_commutative_internal_limit"] == 24
    assert loaded["counts"]["low_readout_noncomm_readout_bottleneck_candidate"] == 14
    assert loaded["counts"]["low_readout_commutative_pct_of_total"] == pytest.approx(50.0)
    assert loaded["counts"]["low_readout_noncomm_pct_of_low_readout"] == pytest.approx(
        100.0 * 14.0 / 38.0
    )

    lo_noncomm = loaded["strata"]["low_readout_noncomm_readout_bottleneck_candidate"]
    gap_ci = lo_noncomm["probe_d75_minus_exp17b_native_gap_ci"]
    assert gap_ci["ci_low"] <= gap_ci["point_estimate"] <= gap_ci["ci_high"]
    assert gap_ci["ci_low"] > 0.30

    # Per-body counts match partition
    assert loaded["per_body_summary"]["mamba_1p4b"]["low_readout_noncomm_readout_bottleneck_candidate"]["n_shards"] == 7
    assert loaded["per_body_summary"]["qwen25_1p5b"]["low_readout_noncomm_readout_bottleneck_candidate"]["n_shards"] == 3
    assert loaded["per_body_summary"]["smollm2_1p7b"]["low_readout_noncomm_readout_bottleneck_candidate"]["n_shards"] == 4


def test_canonical_count_mismatch_and_smaller_synthetic_mode(
    audit_mod: Any, tmp_path: Path
) -> None:
    body_ids = ["mamba_1p4b", "qwen25_1p5b", "smollm2_1p7b"]
    comm_sids = ["eval_comm_a", "eval_comm_b"]
    noncomm_sids = ["eval_noncomm_a", "eval_noncomm_b"]
    high_pairs = {("qwen25_1p5b", "eval_noncomm_a")}

    sum_17b, sum_17d = _build_synthetic_summaries(
        body_ids=body_ids,
        comm_sids=comm_sids,
        noncomm_sids=noncomm_sids,
        high_pairs=high_pairs,
    )
    p17b = tmp_path / "small_17b.json"
    p17d = tmp_path / "small_17d.json"
    save_json_atomic(p17b, sum_17b)
    save_json_atomic(p17d, sum_17d)

    # Strict canonical count verification rejects non-48 shard count
    with pytest.raises(ValueError, match="Canonical 48-shard"):
        audit_mod.run_readout_decomposition_audit(p17b, p17d)

    # Disabling canonical count assertion works cleanly on smaller synthetic suites
    out_dir = tmp_path / "small_out"
    exit_code = audit_mod.main(
        [
            "--exp17b-summary",
            str(p17b),
            "--exp17d-summary",
            str(p17d),
            "--output-dir",
            str(out_dir),
            "--n-boot",
            "200",
            "--no-verify-canonical-counts",
        ]
    )
    assert exit_code == 0
    small_res = load_json_strict(out_dir / "readout_decomposition_summary.json")
    assert small_res["counts"]["total_shards"] == 12
    assert small_res["counts"]["high_readout"] == 1
    assert small_res["counts"]["low_readout"] == 11
    assert small_res["counts"]["low_readout_commutative_internal_limit"] == 6
    assert small_res["counts"]["low_readout_noncomm_readout_bottleneck_candidate"] == 5


# ---------------------------------------------------------------------------
# 3. Real Frozen-Artifact Contract & Cross-Reference Audit Tests
# ---------------------------------------------------------------------------


def test_real_exp17_readout_decomposition_audit() -> None:
    if not (REAL_17B_PATH.is_file() and REAL_17D_PATH.is_file() and REAL_M1D_PATH.is_file()):
        pytest.skip("Real exp17b/exp17d/M1D summary artifacts not present.")

    audit_mod = _load_audit_mod()
    saved = load_json_strict(REAL_M1D_PATH)
    _assert_json_finite(saved)

    # Recompute strictly read-only in memory and verify exact match on counts & strata
    recomputed = audit_mod.run_readout_decomposition_audit(
        REAL_17B_PATH, REAL_17D_PATH, output_dir=None
    )
    assert saved["counts"] == recomputed["counts"]
    assert saved["strata"] == recomputed["strata"]
    assert saved["exp17b_reference_means"] == recomputed["exp17b_reference_means"]

    counts = saved["counts"]
    assert counts["total_shards"] == 48
    assert counts["high_readout"] == 10
    assert counts["high_readout_pct_of_total"] == pytest.approx(100.0 * 10.0 / 48.0, abs=1e-6)
    assert counts["low_readout"] == 38
    assert counts["low_readout_pct_of_total"] == pytest.approx(100.0 * 38.0 / 48.0, abs=1e-6)
    assert counts["low_readout_commutative_internal_limit"] == 24
    assert counts["low_readout_commutative_pct_of_total"] == pytest.approx(50.0, abs=1e-6)
    assert counts["low_readout_commutative_pct_of_low_readout"] == pytest.approx(
        100.0 * 24.0 / 38.0, abs=1e-6
    )
    assert counts["low_readout_noncomm_readout_bottleneck_candidate"] == 14
    assert counts["low_readout_noncomm_pct_of_total"] == pytest.approx(
        100.0 * 14.0 / 48.0, abs=1e-6
    )
    assert counts["low_readout_noncomm_pct_of_low_readout"] == pytest.approx(
        100.0 * 14.0 / 38.0, abs=1e-6
    )

    # Exact cross-reference against exp17b all-24 comm vs all-24 noncomm means
    ref = saved["exp17b_reference_means"]
    assert ref["all_commutative"]["n_shards"] == 24
    assert ref["all_commutative"]["d75_ridge_acc"] == pytest.approx(0.140625, abs=1e-9)
    assert ref["all_commutative"]["native_llm_acc"] == pytest.approx(0.15260416666666668, abs=1e-9)
    assert ref["all_noncommutative"]["n_shards"] == 24
    assert ref["all_noncommutative"]["d75_ridge_acc"] == pytest.approx(0.6315104166666666, abs=1e-9)
    assert ref["all_noncommutative"]["native_llm_acc"] == pytest.approx(0.30442708333333335, abs=1e-9)

    strata = saved["strata"]
    lo_comm = strata["low_readout_commutative_internal_limit"]
    assert lo_comm["exp17b_d75_ridge_acc"] == pytest.approx(0.140625, abs=1e-9)
    assert lo_comm["exp17b_native_llm_acc"] == pytest.approx(0.15260416666666668, abs=1e-9)
    assert lo_comm["exp17d_base_native_acc"] == pytest.approx(0.125, abs=1e-9)

    lo_noncomm = strata["low_readout_noncomm_readout_bottleneck_candidate"]
    assert lo_noncomm["exp17b_d75_ridge_acc"] == pytest.approx(0.6138392857142857, abs=1e-9)
    assert lo_noncomm["exp17b_native_llm_acc"] == pytest.approx(0.23660714285714285, abs=1e-9)
    assert lo_noncomm["exp17d_base_native_acc"] == pytest.approx(0.234375, abs=1e-9)
    assert lo_noncomm["probe_d75_minus_exp17b_native_gap_ci"]["ci_low"] > 0.25
    assert lo_noncomm["probe_d75_minus_exp17d_native_gap_ci"]["ci_low"] > 0.25

    # Per-body counts sum cleanly
    pbs = saved["per_body_summary"]
    assert pbs["mamba_1p4b"]["high_readout"]["n_shards"] == 1
    assert pbs["mamba_1p4b"]["low_readout_commutative_internal_limit"]["n_shards"] == 8
    assert pbs["mamba_1p4b"]["low_readout_noncomm_readout_bottleneck_candidate"]["n_shards"] == 7
    assert pbs["qwen25_1p5b"]["high_readout"]["n_shards"] == 5
    assert pbs["qwen25_1p5b"]["low_readout_commutative_internal_limit"]["n_shards"] == 8
    assert pbs["qwen25_1p5b"]["low_readout_noncomm_readout_bottleneck_candidate"]["n_shards"] == 3
    assert pbs["smollm2_1p7b"]["high_readout"]["n_shards"] == 4
    assert pbs["smollm2_1p7b"]["low_readout_commutative_internal_limit"]["n_shards"] == 8
    assert pbs["smollm2_1p7b"]["low_readout_noncomm_readout_bottleneck_candidate"]["n_shards"] == 4
