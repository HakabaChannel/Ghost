"""Unit, contract, and frozen-shard audit tests for exp17c CPU re-analysis (M1B)."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ghost.probe import (
    SHEAF_TRANSFER_ANALYSIS_VERSION,
    ScenarioPrompt,
    ScenarioSpec,
    SheafTransferConfig,
    load_json_strict,
    run_sheaf_transfer_pilot_analysis,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SHEAF_TRANSFER_PATH = REPO_ROOT / "src" / "ghost" / "probe" / "sheaf_transfer.py"
RUNNER_PATH = REPO_ROOT / "experiments" / "exp17c_sheaf_transfer_pilot.py"
FROZEN_SUMMARY_PATH = (
    REPO_ROOT / "artifacts" / "exp17c_sheaf_transfer_pilot" / "summary.json"
)


def _load_runner_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "exp17c_sheaf_transfer_pilot", RUNNER_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_cyclic_group_scenario(
    *,
    scenario_id: str,
    n_base_states: int = 32,
    algebra_class: str = "commutative",
    seed: int = 0,
) -> ScenarioSpec:
    n_actions = 4
    block = 1 + n_actions
    n_nodes = n_base_states * block
    anchor_ids = np.arange(n_nodes, dtype=np.int64)
    shifts = (1, 3, 5, 7)
    n_classes = 4
    cands = tuple(f"cls_{c}" for c in range(n_classes))

    prompts: list[ScenarioPrompt] = []
    uv_transitions: list[tuple[int, int, int]] = []
    s2s_transitions: list[tuple[int, int, int]] = []

    for b in range(n_base_states):
        src_idx = b * block
        base_cls = b % n_classes
        prompts.append(
            ScenarioPrompt(
                anchor_id=src_idx,
                prompt=f"Ex1\nAnswer: cls_0\nEx2\nAnswer: cls_1\nNow: State [idx={b}] | Op: none\nAnswer:",
                target_answer=cands[base_cls],
                candidate_answers=cands,
                base_state_idx=b,
                action_idx=None,
            )
        )
        for a in range(n_actions):
            dst_idx = src_idx + 1 + a
            next_b = (b + shifts[a]) % n_base_states
            dst_cls = next_b % n_classes
            prompts.append(
                ScenarioPrompt(
                    anchor_id=dst_idx,
                    prompt=f"Ex1\nAnswer: cls_0\nEx2\nAnswer: cls_1\nNow: State [idx={b}] | Op: shift_{a}\nAnswer:",
                    target_answer=cands[dst_cls],
                    candidate_answers=cands,
                    base_state_idx=b,
                    action_idx=a,
                )
            )
            uv_transitions.append((src_idx, a, dst_idx))
            s2s_transitions.append((src_idx, a, next_b * block))

    return ScenarioSpec(
        scenario_id=scenario_id,
        family="normal_comm_state" if algebra_class == "commutative" else "normal_noncomm_state",
        split="eval_normal",
        cluster_label="group_synth",
        anomaly_label=0,
        is_state_tracking=True,
        algebra_class=algebra_class,
        seed=seed,
        anchor_ids=anchor_ids,
        prompts=tuple(prompts),
        action_labels=("s1", "s3", "s5", "s7"),
        transitions=np.asarray(uv_transitions, dtype=np.int64),
        n_base_states=n_base_states,
        domain_key=f"synth_{scenario_id}",
        metadata={"state_to_state_transitions": np.asarray(s2s_transitions, dtype=np.int64)},
    )


def _make_fourier_embeddings(
    scenario: ScenarioSpec,
    *,
    body_dims: dict[str, int],
    seed: int = 0,
    noise_sd: float = 0.0,
    latent_noise_sd: float = 0.0,
    scale_factor: float = 1.0,
) -> tuple[dict[str, dict[float, np.ndarray]], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    n = len(scenario.prompts)
    n_base = int(scenario.n_base_states or 0)
    shifts = (1, 3, 5, 7)
    latent_dim = 8
    freqs = (1, 2, 3, max(n_base // 4, 4))

    z_base = np.zeros((n_base, latent_dim), dtype=np.float64)
    for b in range(n_base):
        for p, freq in enumerate(freqs):
            ang = 2.0 * math.pi * float(freq * b) / float(n_base)
            amp = 1.0 + 0.15 * float(p)
            z_base[b, 2 * p] = amp * math.cos(ang)
            z_base[b, 2 * p + 1] = amp * math.sin(ang)

    h_latent = np.zeros((n, latent_dim), dtype=np.float64)
    block = 5
    for b in range(n_base):
        src = b * block
        h_latent[src] = z_base[b]
        for a in range(4):
            dst = src + 1 + a
            next_b = (b + shifts[a]) % n_base
            h_latent[dst] = z_base[next_b]

    l0_latent = rng.normal(0.0, 1.0, size=(n, latent_dim))
    acts: dict[str, dict[float, np.ndarray]] = {}
    cc: dict[str, np.ndarray] = {}

    for bid, dim in sorted(body_dims.items()):
        w_deep, _ = np.linalg.qr(rng.standard_normal((dim, latent_dim)))
        w_l0, _ = np.linalg.qr(rng.standard_normal((dim, latent_dim)))
        emb_d0 = (500.0 + (l0_latent @ w_l0.T) * 0.4 + rng.normal(0.0, 0.05, size=(n, dim))) * scale_factor
        h_body = h_latent
        if latent_noise_sd > 0.0:
            h_body = h_body + rng.normal(0.0, latent_noise_sd, size=(n, latent_dim))
        emb_deep = h_body @ w_deep.T
        if noise_sd > 0.0:
            emb_deep = emb_deep + rng.normal(0.0, noise_sd, size=(n, dim))
        acts[bid] = {0.0: emb_d0, 75.0: emb_deep * scale_factor}
        cc[bid] = rng.choice([0.0, 1.0], size=n, p=[0.6, 0.4])

    return acts, cc


# ---------------------------------------------------------------------------
# 1. AST & Layer Isolation
# ---------------------------------------------------------------------------


def test_m1b_ast_isolation_and_zero_bare_asserts() -> None:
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
    for path in (SHEAF_TRANSFER_PATH, RUNNER_PATH):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        bare_asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert bare_asserts == [], f"Bare assert found in {path}"
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.append(node.module)
            for mod in mods:
                assert not any(
                    mod == bad or mod.startswith(f"{bad}.") for bad in forbidden
                ), f"Forbidden import {mod!r} in {path}"
        low = src.lower()
        for tok in ("qwen", "mamba", "smollm"):
            assert tok not in low, f"Hardcoded model token {tok!r} in {path}"


# ---------------------------------------------------------------------------
# 2. Pillar 3 Strict Slices & Identity Collapse on flip_only
# ---------------------------------------------------------------------------


def test_pillar3_strict_slices_exact_counts_and_flip_identity_collapse() -> None:
    sc_comm = _build_cyclic_group_scenario(
        scenario_id="slice_comm", n_base_states=32, algebra_class="commutative", seed=1
    )
    sc_noncomm = _build_cyclic_group_scenario(
        scenario_id="slice_noncomm", n_base_states=32, algebra_class="noncommutative", seed=2
    )
    body_dims = {"body_ssm": 24, "body_tf_a": 28, "body_tf_b": 32}
    body_families = {
        "body_ssm": "ssm",
        "body_tf_a": "transformer",
        "body_tf_b": "transformer",
    }

    acts: dict[str, dict[str, dict[float, np.ndarray]]] = {}
    cc: dict[str, dict[str, np.ndarray]] = {}
    for idx, sc in enumerate((sc_comm, sc_noncomm)):
        a_m, cc_m = _make_fourier_embeddings(sc, body_dims=body_dims, seed=10 + idx)
        acts[sc.scenario_id] = a_m
        cc[sc.scenario_id] = cc_m

    cfg = SheafTransferConfig(
        analysis_depth_pct=75.0,
        layer0_depth_pct=0.0,
        uv_stalk_dim=8,
        s2s_stalk_dim=8,
        n_cv_folds=4,
        n_null_trials=4,
        seed=0,
    )
    res = run_sheaf_transfer_pilot_analysis(
        [sc_comm, sc_noncomm],
        acts,
        candidate_correct_by_scenario=cc,
        body_families=body_families,
        config=cfg,
    )
    assert res["analysis_version"] == SHEAF_TRANSFER_ANALYSIS_VERSION
    json.dumps(res, allow_nan=False)

    slices = res["pillar3_rollout_decoding"]["strict_slices"]
    assert set(slices.keys()) == {
        "all_s2s_edges",
        "flip_only",
        "unknown_dst_only",
        "flip_and_unknown_dst",
    }

    # In cyclic Z_32 with odd shifts (1, 3, 5, 7) and y = b mod 4, every edge changes class!
    # Total unique 1-step edges = 2 scenarios * 32 states * 4 actions = 256; across 3 bodies = 768.
    all_1s = slices["all_s2s_edges"]["s2s_1step"]
    flip_1s = slices["flip_only"]["s2s_1step"]
    unk_1s = slices["unknown_dst_only"]["s2s_1step"]
    fu_1s = slices["flip_and_unknown_dst"]["s2s_1step"]

    assert all_1s["n_unique_scenario_edges"] == 256
    assert all_1s["n_eval_edges"] == 256 * 3
    assert flip_1s["n_unique_scenario_edges"] == 256
    assert flip_1s["n_eval_edges"] == 256 * 3
    assert 0 < unk_1s["n_eval_edges"] < all_1s["n_eval_edges"]
    assert fu_1s["n_eval_edges"] <= min(flip_1s["n_eval_edges"], unk_1s["n_eval_edges"])

    # On flip_only, identity_no_rollout predicts from u0 (whose true label != y[u1]), so identity acc stays near zero!
    assert flip_1s["identity_no_rollout_acc"] < 0.15
    assert flip_1s["self_sheaf_rollout_acc"] > 0.90
    assert flip_1s["self_sheaf_rollout_acc"] - flip_1s["identity_no_rollout_acc"] > 0.75
    assert flip_1s["cross_arch_transfer_rollout_acc"] > 0.90
    assert fu_1s["self_sheaf_rollout_acc"] > 0.80
    assert fu_1s["cross_arch_transfer_rollout_acc"] > 0.80
    assert fu_1s["self_sheaf_rollout_acc"] - fu_1s["identity_no_rollout_acc"] > 0.50

    expected_7_keys = {
        "self_sheaf_rollout_acc",
        "cross_arch_transfer_rollout_acc",
        "all_donor_transfer_rollout_acc",
        "identity_no_rollout_acc",
        "rewired_action_null_rollout_acc",
        "oracle_direct_stalk_ridge_acc",
        "native_llm_acc",
    }
    for sname in slices:
        for step_k in ("s2s_1step", "s2s_2step_non_returning"):
            assert expected_7_keys.issubset(set(slices[sname][step_k].keys()))
        assert set(slices[sname]["per_target_body"].keys()) == set(body_dims.keys())
        for bid in body_dims:
            for step_k in ("s2s_1step", "s2s_2step_non_returning"):
                assert expected_7_keys.issubset(
                    set(slices[sname]["per_target_body"][bid][step_k].keys())
                )


# ---------------------------------------------------------------------------
# 3. Rank Ablation, Clamping, Scalar-Shrinkage R^2 & O(k) DOF Support Audit
# ---------------------------------------------------------------------------


def test_rank_ablation_clamping_shrinkage_r2_and_dof_support_audit() -> None:
    # A. Small n_base=16 (n_train_base=12 -> max_eff_rank=11) verifies safe clamping at k=16, 23.
    sc_small = _build_cyclic_group_scenario(
        scenario_id="small_z16", n_base_states=16, algebra_class="commutative", seed=5
    )
    acts_s, cc_s = _make_fourier_embeddings(
        sc_small, body_dims={"b_a": 20, "b_b": 24}, seed=15, noise_sd=0.05
    )
    res_small = run_sheaf_transfer_pilot_analysis(
        [sc_small],
        {sc_small.scenario_id: acts_s},
        candidate_correct_by_scenario={sc_small.scenario_id: cc_s},
        body_families={"b_a": "ssm", "b_b": "transformer"},
        config=SheafTransferConfig(uv_stalk_dim=8, s2s_stalk_dim=8, n_cv_folds=4, n_null_trials=3, seed=0),
    )
    ra_small = res_small["pillar2_cross_arch_transfer"]["rank_ablation"]
    assert ra_small == res_small["statistical_audit"]["rank_ablation"]
    assert ra_small["max_effective_rank"] == 11
    assert ra_small["by_k"]["8"]["clamped"] is False
    assert ra_small["by_k"]["16"]["clamped"] is True
    assert ra_small["by_k"]["16"]["k_effective"] == 11
    assert ra_small["by_k"]["23"]["clamped"] is True
    assert ra_small["by_k"]["23"]["k_effective"] == 11
    assert ra_small["by_k"]["23"]["k_over_max_eff_rank"] == 1.0

    # B. Standard n_base=32 with high noise (SNR < 1 -> cos < 0.5, unshrunk R^2 < 0 -> shrunk R^2 > 0)
    # and verify extreme scale invariance (1.0 vs 1e4).
    sc_noisy = _build_cyclic_group_scenario(
        scenario_id="noisy_z32", n_base_states=32, algebra_class="noncommutative", seed=7
    )
    res_by_scale: dict[float, dict[str, Any]] = {}
    for sf in (1.0, 1e4):
        acts_n, cc_n = _make_fourier_embeddings(
            sc_noisy,
            body_dims={"b_a": 36, "b_b": 40},
            seed=77,
            latent_noise_sd=0.80,
            scale_factor=sf,
        )
        res_n = run_sheaf_transfer_pilot_analysis(
            [sc_noisy],
            {sc_noisy.scenario_id: acts_n},
            candidate_correct_by_scenario={sc_noisy.scenario_id: cc_n},
            body_families={"b_a": "ssm", "b_b": "transformer"},
            config=SheafTransferConfig(uv_stalk_dim=8, s2s_stalk_dim=8, n_cv_folds=4, n_null_trials=3, seed=0),
        )
        json.dumps(res_n, allow_nan=False)
        res_by_scale[sf] = res_n

    ref = res_by_scale[1.0]
    ra = ref["statistical_audit"]["rank_ablation"]
    assert ra["max_effective_rank"] == 23
    assert ra["overall_base_centered_max_rank"] == 31
    assert all(not ra["by_k"][str(k)]["clamped"] for k in (2, 4, 8, 16, 23))
    evrs = [ra["by_k"][str(k)]["explained_variance_ratio_mean"] for k in (2, 4, 8, 16, 23)]
    assert all(0.0 <= e <= 1.0 for e in evrs)
    assert all(evrs[i] <= evrs[i + 1] + 1e-12 for i in range(len(evrs) - 1))

    # Scalar-shrinkage R^2 & 2*cos - 1 identity check.
    shrink = ref["statistical_audit"]["scalar_shrinkage_r2_audit"]
    for src_key in ("self", "cross_arch_transfer"):
        s1 = shrink[src_key]["s2s_1step"]
        assert s1["mean_cosine_sim"] < 0.50
        assert s1["unshrunk_r2"] < 0.0
        assert abs(s1["unshrunk_r2"] - s1["identity_2cos_minus_1"]) < 0.08
        assert 0.0 < s1["mean_alpha"] < 1.0
        assert s1["shrunk_r2"] > 0.0
        assert s1["shrunk_r2_positive"] is True
        assert s1["shrunk_r2"] > s1["unshrunk_r2"]
        assert s1["cosine_invariance_max_abs_diff"] < 1e-10

    # Extreme scale invariance on shrinkage audit.
    s1_ref = ref["statistical_audit"]["scalar_shrinkage_r2_audit"]["cross_arch_transfer"]["s2s_1step"]
    s1_scaled = res_by_scale[1e4]["statistical_audit"]["scalar_shrinkage_r2_audit"]["cross_arch_transfer"]["s2s_1step"]
    assert abs(s1_ref["mean_alpha"] - s1_scaled["mean_alpha"]) < 1e-8
    assert abs(s1_ref["shrunk_r2"] - s1_scaled["shrunk_r2"]) < 1e-8

    # O(k) DOF support audit check.
    dof = ref["statistical_audit"]["dof_support_audit"]
    assert dof["available"] is True
    assert dof["per_k"]["2"]["orthogonal_dof"] == 1
    assert dof["per_k"]["8"]["orthogonal_dof"] == 28
    assert dof["per_k"]["8"]["underdetermined"] is True
    assert dof["per_k"]["23"]["orthogonal_dof"] == 253
    assert dof["per_k"]["23"]["underdetermined"] is True


# ---------------------------------------------------------------------------
# 4. Quick CLI Runner Contract
# ---------------------------------------------------------------------------


def test_quick_cli_emits_m1b_statistical_audit_and_strict_slices(tmp_path: Path) -> None:
    runner = _load_runner_module()
    out_dir = tmp_path / "m1b_quick"
    rc = runner.main(["--quick", "--output-dir", str(out_dir)])
    assert rc == 0

    summary = load_json_strict(out_dir / "summary.json")
    assert summary["analysis_version"] == SHEAF_TRANSFER_ANALYSIS_VERSION
    assert "strict_slices" in summary["pillar3_rollout_decoding"]
    assert "rank_ablation" in summary["pillar2_cross_arch_transfer"]
    assert set(summary["statistical_audit"].keys()) == {
        "rank_ablation",
        "scalar_shrinkage_r2_audit",
        "dof_support_audit",
    }


# ---------------------------------------------------------------------------
# 5. Real Frozen-Shard Summary Audit (Cross-Check Against SPEC.md §3.3)
# ---------------------------------------------------------------------------


def _has_signed_zero(obj: Any) -> bool:
    if isinstance(obj, float):
        return obj == 0.0 and math.copysign(1.0, obj) < 0.0
    if isinstance(obj, dict):
        return any(_has_signed_zero(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_signed_zero(v) for v in obj)
    return False


def test_frozen_exp17c_summary_m1b_audit_cross_check() -> None:
    if not FROZEN_SUMMARY_PATH.is_file():
        pytest.skip(f"Frozen summary not present: {FROZEN_SUMMARY_PATH}")

    summary = load_json_strict(FROZEN_SUMMARY_PATH)
    json.dumps(summary, allow_nan=False)
    assert not _has_signed_zero(summary)
    assert summary["analysis_version"] == SHEAF_TRANSFER_ANALYSIS_VERSION
    assert summary["gates"]["verdict"] == "STRONG_GO"

    # Pillar 3 strict slices exact edge counts from frozen 16 scenarios * 3 bodies.
    slices = summary["pillar3_rollout_decoding"]["strict_slices"]
    all_1s = slices["all_s2s_edges"]["s2s_1step"]
    flip_1s = slices["flip_only"]["s2s_1step"]
    unk_1s = slices["unknown_dst_only"]["s2s_1step"]
    fu_1s = slices["flip_and_unknown_dst"]["s2s_1step"]

    assert all_1s["n_unique_scenario_edges"] == 862
    assert all_1s["n_eval_edges"] == 2586
    assert flip_1s["n_unique_scenario_edges"] == 676
    assert flip_1s["n_eval_edges"] == 2028
    assert 0 < unk_1s["n_eval_edges"] < all_1s["n_eval_edges"]
    assert 0 < fu_1s["n_eval_edges"] <= min(flip_1s["n_eval_edges"], unk_1s["n_eval_edges"])

    # Per-target body exact counts (3 bodies * 676 = 2028; 3 * 862 = 2586).
    for bid in summary["body_ids"]:
        assert slices["all_s2s_edges"]["per_target_body"][bid]["s2s_1step"]["n_eval_edges"] == 862
        assert slices["flip_only"]["per_target_body"][bid]["s2s_1step"]["n_eval_edges"] == 676

    # Rank ablation & O(k) DOF support audit.
    ra = summary["statistical_audit"]["rank_ablation"]
    assert ra == summary["pillar2_cross_arch_transfer"]["rank_ablation"]
    assert ra["max_effective_rank"] == 23
    assert ra["overall_base_centered_max_rank"] == 31
    assert set(ra["by_k"].keys()) == {"2", "4", "8", "16", "23"}
    assert ra["by_k"]["8"]["k_over_max_eff_rank"] == pytest.approx(8.0 / 23.0, abs=1e-9)

    dof = summary["statistical_audit"]["dof_support_audit"]
    assert dof["per_k"]["8"]["underdetermined"] is True
    assert 7.0 <= dof["mean_train_s2s_edges_per_action"] <= 11.5
    assert 0.25 <= dof["per_k"]["8"]["support_ratio"] <= 0.45

    # Scalar-shrinkage R^2 verifies 2*cos - 1 identity and strictly improves R^2 across all slices
    # (turning cross_arch_transfer 1-step strictly positive).
    shrink = summary["statistical_audit"]["scalar_shrinkage_r2_audit"]
    assert shrink["cross_arch_transfer"]["s2s_1step"]["shrunk_r2"] > 0.0
    for src_k in ("self", "cross_arch_transfer"):
        for step_k in ("s2s_1step", "s2s_2step_non_returning"):
            blk = shrink[src_k][step_k]
            assert blk["unshrunk_r2"] < 0.0
            assert abs(blk["unshrunk_r2"] - blk["identity_2cos_minus_1"]) < 0.03
            assert blk["shrunk_r2"] > blk["unshrunk_r2"]
            assert blk["cosine_invariance_max_abs_diff"] < 1e-10
