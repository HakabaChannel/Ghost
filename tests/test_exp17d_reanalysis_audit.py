"""Synthetic and real-artifact statistical audit tests for ``exp17d`` CPU re-analysis (M1A)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ghost.probe import (
    SheafSteerConfig,
    aggregate_steer_shards,
    alpha_to_tag,
    build_exp17_scenarios,
    classify_scenario_pool,
    compute_steer_condition_metrics,
    load_json_strict,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_SUMMARY_PATH = REPO_ROOT / "artifacts" / "exp17d_sheaf_steer" / "summary.json"

M1D_REQUIRED_FIELDS = (
    "mode_a_oracle_full_margin_flip",
    "mode_a_oracle_full_flip_acc",
    "mode_a_oracle_full_true_push",
    "mode_a_self_true_push",
    "mode_a_xarch_true_push",
)


def _assert_json_finite(payload: Any) -> None:
    encoded = json.dumps(payload, allow_nan=False)
    assert isinstance(encoded, str) and len(encoded) > 0


# ---------------------------------------------------------------------------
# 1. Synthetic TRUE_PUSH & C == 2 Fallback Tests
# ---------------------------------------------------------------------------


def test_compute_steer_condition_metrics_true_push_and_c2_fallback() -> None:
    # Pure source erasure (delta_lp_src = -2.0, delta_lp_dst = +0.5, distractors = +0.5):
    # target_logprob_gain == +0.5 purely from softmax -Delta log Z spillover -> TRUE_PUSH == 0.0!
    lp_base = np.array(
        [
            [-1.0, -2.0, -2.0, -2.0],
            [-2.0, -1.0, -2.0, -2.0],
        ],
        dtype=np.float64,
    )
    lp_erasure = np.array(
        [
            [-3.0, -1.5, -1.5, -1.5],
            [-1.5, -3.0, -1.5, -1.5],
        ],
        dtype=np.float64,
    )
    ent = np.array([1.0, 1.0], dtype=np.float64)
    src = np.array([0, 1], dtype=np.int64)
    dst = np.array([1, 0], dtype=np.int64)
    flip = np.array([True, True], dtype=bool)

    m_erasure = compute_steer_condition_metrics(
        lp_erasure, lp_base, ent, ent, src, dst, flip
    )
    assert m_erasure["target_logprob_gain"] == pytest.approx(0.5, abs=1e-12)
    assert m_erasure["softmax_spillover"] == pytest.approx(0.5, abs=1e-12)
    assert m_erasure["true_push"] == pytest.approx(0.0, abs=1e-12)
    assert m_erasure["true_push_all"] == pytest.approx(0.0, abs=1e-12)

    # Genuine destination push (+1.2 on dst, +0.2 on distractors -> TRUE_PUSH == +1.0).
    lp_push = np.array(
        [
            [-2.5, -0.8, -1.8, -1.8],
            [-0.8, -2.5, -1.8, -1.8],
        ],
        dtype=np.float64,
    )
    m_push = compute_steer_condition_metrics(
        lp_push, lp_base, ent, ent, src, dst, flip
    )
    assert m_push["target_logprob_gain"] == pytest.approx(1.2, abs=1e-12)
    assert m_push["softmax_spillover"] == pytest.approx(0.2, abs=1e-12)
    assert m_push["true_push"] == pytest.approx(1.0, abs=1e-12)
    assert m_push["true_push"] + m_push["softmax_spillover"] == pytest.approx(
        m_push["target_logprob_gain"], abs=1e-12
    )

    # Degenerate C == 2 (src != dst -> 0 distractors): finite 0.0 fallback.
    lp_c2_base = np.array([[-0.5, -1.5], [-1.5, -0.5]], dtype=np.float64)
    lp_c2_st = np.array([[-1.5, -0.5], [-0.5, -1.5]], dtype=np.float64)
    m_c2 = compute_steer_condition_metrics(
        lp_c2_st, lp_c2_base, ent, ent, src, dst, flip
    )
    assert m_c2["true_push"] == 0.0
    assert m_c2["true_push_all"] == 0.0
    assert m_c2["softmax_spillover"] == 0.0
    assert m_c2["softmax_spillover_all"] == 0.0
    _assert_json_finite(m_c2)


# ---------------------------------------------------------------------------
# 2. Synthetic Aggregation Weights Imbalance, LOSO Reversal, & M1D Fields
# ---------------------------------------------------------------------------


def _make_synthetic_shard(
    *,
    target_body_id: str,
    scenario_id: str,
    donor_ids: list[str],
    body_families: dict[str, str],
    base_native_acc: float,
    self_push: float,
    xarch_push_by_donor: dict[str, float],
    oracle_push: float,
    n_edges: int = 8,
) -> dict[str, Any]:
    n_cands = 4
    src_idx = np.zeros((n_edges,), dtype=np.int64)
    dst_idx = np.ones((n_edges,), dtype=np.int64)
    flip_mask = np.ones((n_edges,), dtype=bool)
    flip_mask[-1] = False  # mix flip and non-flip edges

    base_lp = np.full((n_edges, n_cands), -2.0, dtype=np.float64)
    base_lp[:, 0] = -0.5
    base_ent = np.full((n_edges,), 1.0, dtype=np.float64)

    def _make_lp(push: float) -> np.ndarray:
        lp = base_lp.copy()
        lp[:, 1] += push
        return lp

    a1 = alpha_to_tag(1.0)
    a0 = alpha_to_tag(0.0)
    tensors: dict[str, np.ndarray] = {}

    for prefix in ("mode_a", "mode_a2s", "mode_b"):
        tensors[f"{prefix}_src_cand_idx"] = src_idx.copy()
        tensors[f"{prefix}_dst_cand_idx"] = dst_idx.copy()
        tensors[f"{prefix}_flip_mask"] = flip_mask.copy()
        tensors[f"{prefix}__no_intervention__a{a0}__cand_lp"] = base_lp.copy()
        tensors[f"{prefix}__no_intervention__a{a0}__ent"] = base_ent.copy()

    # Mode A conditions
    tensors[f"mode_a__oracle_full__a{a1}__cand_lp"] = _make_lp(oracle_push)
    tensors[f"mode_a__oracle_full__a{a1}__ent"] = base_ent.copy()
    tensors[f"mode_a__oracle_subspace_k8__a{a1}__cand_lp"] = _make_lp(oracle_push * 0.8)
    tensors[f"mode_a__oracle_subspace_k8__a{a1}__ent"] = base_ent.copy()
    tensors[f"mode_a__self_sheaf__a{a1}__cand_lp"] = _make_lp(self_push)
    tensors[f"mode_a__self_sheaf__a{a1}__ent"] = base_ent.copy()
    tensors[f"mode_a__rewired_action_null__a{a1}__cand_lp"] = _make_lp(-0.2)
    tensors[f"mode_a__rewired_action_null__a{a1}__ent"] = base_ent.copy()

    # Mode A 2-step conditions
    tensors[f"mode_a2s__oracle_full__a{a1}__cand_lp"] = _make_lp(oracle_push * 0.9)
    tensors[f"mode_a2s__oracle_full__a{a1}__ent"] = base_ent.copy()
    tensors[f"mode_a2s__oracle_subspace_k8__a{a1}__cand_lp"] = _make_lp(oracle_push * 0.7)
    tensors[f"mode_a2s__oracle_subspace_k8__a{a1}__ent"] = base_ent.copy()
    tensors[f"mode_a2s__self_2step__a{a1}__cand_lp"] = _make_lp(self_push * 0.8)
    tensors[f"mode_a2s__self_2step__a{a1}__ent"] = base_ent.copy()
    tensors[f"mode_a2s__rewired_action_null_2step__a{a1}__cand_lp"] = _make_lp(-0.15)
    tensors[f"mode_a2s__rewired_action_null_2step__a{a1}__ent"] = base_ent.copy()

    # Mode B conditions
    tensors[f"mode_b__self_sheaf_repair__a{a1}__cand_lp"] = _make_lp(self_push * 0.6)
    tensors[f"mode_b__self_sheaf_repair__a{a1}__ent"] = base_ent.copy()
    tensors[f"mode_b__mean_shift_only__a{a1}__cand_lp"] = _make_lp(0.05)
    tensors[f"mode_b__mean_shift_only__a{a1}__ent"] = base_ent.copy()
    tensors[f"mode_b__rewired_action_null_repair__a{a1}__cand_lp"] = _make_lp(-0.1)
    tensors[f"mode_b__rewired_action_null_repair__a{a1}__ent"] = base_ent.copy()

    for d_id in donor_ids:
        xp = xarch_push_by_donor[d_id]
        tensors[f"mode_a__cross_arch_transfer__{d_id}__a{a1}__cand_lp"] = _make_lp(xp)
        tensors[f"mode_a__cross_arch_transfer__{d_id}__a{a1}__ent"] = base_ent.copy()
        tensors[f"mode_a__shuffled_gauge_null__{d_id}__a{a1}__cand_lp"] = _make_lp(-0.05)
        tensors[f"mode_a__shuffled_gauge_null__{d_id}__a{a1}__ent"] = base_ent.copy()

        tensors[f"mode_a2s__cross_arch_transfer_2step__{d_id}__a{a1}__cand_lp"] = _make_lp(xp * 0.8)
        tensors[f"mode_a2s__cross_arch_transfer_2step__{d_id}__a{a1}__ent"] = base_ent.copy()
        tensors[f"mode_a2s__shuffled_gauge_null_2step__{d_id}__a{a1}__cand_lp"] = _make_lp(-0.04)
        tensors[f"mode_a2s__shuffled_gauge_null_2step__{d_id}__a{a1}__ent"] = base_ent.copy()

        tensors[f"mode_b__cross_arch_transfer_repair__{d_id}__a{a1}__cand_lp"] = _make_lp(xp * 0.5)
        tensors[f"mode_b__cross_arch_transfer_repair__{d_id}__a{a1}__ent"] = base_ent.copy()
        tensors[f"mode_b__shuffled_gauge_null_repair__{d_id}__a{a1}__cand_lp"] = _make_lp(-0.03)
        tensors[f"mode_b__shuffled_gauge_null_repair__{d_id}__a{a1}__ent"] = base_ent.copy()

    n_corr = int(round(base_native_acc * 16.0))
    base_corr = np.zeros((16,), dtype=np.float64)
    base_corr[:n_corr] = 1.0
    tensors["base_native_correct"] = base_corr

    meta = {
        "body_id": target_body_id,
        "body_family": body_families[target_body_id],
        "scenario_id": scenario_id,
        "donor_body_ids": donor_ids,
        "hygiene": {
            "max_group_overlap_ratio": 0.0,
            "min_train_edge_coverage_s2s": 1.0,
            "n_edges": n_edges,
            "n_flip_edges": int(np.count_nonzero(flip_mask)),
            "n_two_step_paths": n_edges,
        },
        "hook_fidelity": {
            "max_hook_logit_abs_diff": 0.0,
            "min_shard_cosine": 1.0,
            "used_fallback_hook": False,
            "dtype_used": "float32",
        },
    }
    return {"tensors": tensors, "metadata": meta}


def test_aggregate_steer_shards_weights_imbalance_loso_reversal_and_m1d_fields() -> None:
    full_suite = build_exp17_scenarios(n_anchors=40, quick=True, seed=17000)
    primary_scs = [
        sc for sc in full_suite if classify_scenario_pool(sc)["pool"] == "primary_state_normal"
    ]
    scs = primary_scs[:3]
    assert len(scs) == 3
    sc_hi_dom, sc_hi_other, sc_low = [sc.scenario_id for sc in scs]

    body_families = {"body_ssm": "ssm", "body_tf1": "transformer", "body_tf2": "transformer"}
    bodies = sorted(body_families.keys())

    shards: dict[str, dict[str, dict[str, Any]]] = {b: {} for b in bodies}
    for bid in bodies:
        donors = [d for d in bodies if d != bid]
        # Scenario 1 (high readout): xarch >> self_sheaf on body_ssm (2 cross-family pairs vs 1)
        x_map_1 = {d: (2.4 if bid == "body_ssm" else 1.2) for d in donors}
        shards[bid][sc_hi_dom] = _make_synthetic_shard(
            target_body_id=bid,
            scenario_id=sc_hi_dom,
            donor_ids=donors,
            body_families=body_families,
            base_native_acc=0.75,
            self_push=0.6,
            xarch_push_by_donor=x_map_1,
            oracle_push=2.8,
        )
        # Scenario 2 (high readout): xarch < self_sheaf slightly, so excluding sc_hi_dom flips sign!
        x_map_2 = {d: 0.4 for d in donors}
        shards[bid][sc_hi_other] = _make_synthetic_shard(
            target_body_id=bid,
            scenario_id=sc_hi_other,
            donor_ids=donors,
            body_families=body_families,
            base_native_acc=0.625,
            self_push=0.7,
            xarch_push_by_donor=x_map_2,
            oracle_push=2.0,
        )
        # Scenario 3 (low readout)
        x_map_3 = {d: 0.1 for d in donors}
        shards[bid][sc_low] = _make_synthetic_shard(
            target_body_id=bid,
            scenario_id=sc_low,
            donor_ids=donors,
            body_families=body_families,
            base_native_acc=0.25,
            self_push=0.2,
            xarch_push_by_donor=x_map_3,
            oracle_push=0.8,
        )

    summary = aggregate_steer_shards(
        scs, shards, body_families=body_families, config=SheafSteerConfig(seed=17000)
    )
    _assert_json_finite(summary)

    # Check M1D fields propagated to both per_shard and stratum summaries
    strat = summary["readout_stratification"]
    assert strat["high_base_readout"]["n_shards"] == 6
    assert strat["low_base_readout"]["n_shards"] == 3
    for field in M1D_REQUIRED_FIELDS:
        assert field in strat["high_base_readout"]
        assert field in strat["low_base_readout"]
        for row in strat["per_shard"]:
            assert field in row

    # Check statistical_audit sections
    audit = summary["statistical_audit"]
    w_audit = audit["aggregation_weights_audit"]
    assert w_audit["weight_imbalance_detected"] is True
    assert w_audit["n_pairs_per_target_body"]["body_ssm"]["n_cross_family_donors"] == 2
    assert w_audit["n_pairs_per_target_body"]["body_tf1"]["n_cross_family_donors"] == 1

    # In sc_hi_dom, body_ssm has 2 cross-family donors with higher push (2.4 vs 1.2),
    # so pair_weighted_mean > target_shard_mean!
    cmp_hi = w_audit["comparisons"]["mode_a"]["HIGH_READOUT"]["cross_arch_transfer"]
    assert cmp_hi["pair_weighted_mean"]["true_push"] > cmp_hi["target_shard_mean"]["true_push"]
    assert cmp_hi["diff_pair_minus_shard"]["true_push"] > 0.0

    # Check LOSO reversal when excluding sc_hi_dom
    loso_hi = audit["loso_sensitivity"]["high_readout_scenarios"]
    assert loso_hi["available"] is True
    assert loso_hi["any_xarch_minus_self_margin_flip_reversal"] is True
    assert loso_hi["any_xarch_minus_self_true_push_reversal"] is True
    assert sc_hi_dom in loso_hi["margin_flip_reversal_items"]
    assert sc_hi_dom in loso_hi["true_push_reversal_items"]

    # Check effective_flip_edge_counts_and_cis
    eff = audit["effective_flip_edge_counts_and_cis"]["mode_a"]["strata"]
    assert eff["ALL"]["n_flip_edges"] == 9 * 7
    assert eff["HIGH_READOUT"]["n_flip_edges"] == 6 * 7
    assert eff["LOW_READOUT"]["n_flip_edges"] == 3 * 7
    ci_entry = eff["HIGH_READOUT"]["conditions"]["cross_arch_transfer"]["true_push"]["shard_ci"]
    assert ci_entry["ci_low"] <= ci_entry["point_estimate"] <= ci_entry["ci_high"]


# ---------------------------------------------------------------------------
# 3. Real Frozen-Artifact Audit Tests (artifacts/exp17d_sheaf_steer/summary.json)
# ---------------------------------------------------------------------------


def test_real_exp17d_summary_reanalysis_audit() -> None:
    if not REAL_SUMMARY_PATH.is_file():
        pytest.skip("Real exp17d summary.json not present in artifacts/.")

    summary = load_json_strict(REAL_SUMMARY_PATH)
    _assert_json_finite(summary)

    hyg = summary["hygiene"]
    assert hyg["n_shards"] == 48
    assert hyg["total_s2s_edges"] == 2586
    assert hyg["total_s2s_flip_edges"] == 2028
    assert hyg["all_metrics_finite"] is True

    # 1. Propagated M1D fields
    strat = summary["readout_stratification"]
    assert strat["high_base_readout"]["n_shards"] == 10
    assert strat["low_base_readout"]["n_shards"] == 38
    assert len(strat["per_shard"]) == 48
    for field in M1D_REQUIRED_FIELDS:
        assert field in strat["high_base_readout"]
        assert field in strat["low_base_readout"]
        for row in strat["per_shard"]:
            assert field in row

    # 2. TRUE_PUSH summary cross-checks (both pair_weighted and target_shard)
    audit = summary["statistical_audit"]
    tp_a_hi_pw = audit["true_push_summary"]["mode_a"]["HIGH_READOUT"]["pair_weighted"]
    assert tp_a_hi_pw["cross_arch_transfer"]["true_push"] == pytest.approx(0.023248, abs=1e-4)
    assert tp_a_hi_pw["shuffled_gauge_null"]["true_push"] == pytest.approx(-0.033569, abs=1e-4)
    assert tp_a_hi_pw["rewired_action_null"]["true_push"] == pytest.approx(-0.091002, abs=1e-4)
    assert tp_a_hi_pw["cross_arch_transfer"]["true_push"] > tp_a_hi_pw["shuffled_gauge_null"]["true_push"]
    assert tp_a_hi_pw["cross_arch_transfer"]["true_push"] > tp_a_hi_pw["rewired_action_null"]["true_push"]

    tp_a_hi_ts = audit["true_push_summary"]["mode_a"]["HIGH_READOUT"]["target_shard"]
    assert tp_a_hi_ts["cross_arch_transfer"]["true_push"] > tp_a_hi_ts["shuffled_gauge_null"]["true_push"]
    assert tp_a_hi_ts["cross_arch_transfer"]["true_push"] > tp_a_hi_ts["rewired_action_null"]["true_push"]

    for agg_mode in ("pair_weighted", "target_shard"):
        tp_2s_hi = audit["true_push_summary"]["mode_a2s"]["HIGH_READOUT"][agg_mode]
        assert tp_2s_hi["cross_arch_transfer_2step"]["true_push"] > 0.0
        assert (
            tp_2s_hi["cross_arch_transfer_2step"]["true_push"]
            > tp_2s_hi["shuffled_gauge_null_2step"]["true_push"]
        )
        assert (
            tp_2s_hi["cross_arch_transfer_2step"]["true_push"]
            > tp_2s_hi["rewired_action_null_2step"]["true_push"]
        )

    # 3. Aggregation weights imbalance audit
    w_audit = audit["aggregation_weights_audit"]
    assert w_audit["weight_imbalance_detected"] is True
    n_pairs = w_audit["n_pairs_per_target_body"]
    assert n_pairs["mamba_1p4b"]["n_cross_family_donors"] == 2
    assert n_pairs["qwen25_1p5b"]["n_cross_family_donors"] == 1
    assert n_pairs["smollm2_1p7b"]["n_cross_family_donors"] == 1

    # 4. Effective flip edge counts & CIs
    eff_a = audit["effective_flip_edge_counts_and_cis"]["mode_a"]["strata"]
    assert eff_a["ALL"]["n_flip_edges"] == 2028
    assert eff_a["HIGH_READOUT"]["n_flip_edges"] + eff_a["LOW_READOUT"]["n_flip_edges"] == 2028
    for s_name in ("ALL", "HIGH_READOUT", "LOW_READOUT"):
        for cond_map in eff_a[s_name]["conditions"].values():
            for m_map in cond_map.values():
                for ci_kind in ("shard_ci", "edge_ci"):
                    ci = m_map[ci_kind]
                    assert ci["ci_low"] <= ci["point_estimate"] <= ci["ci_high"]

    # 5. LOSO sensitivity & eval_noncomm_affine_mod9 dominance / shard exclusion reversal
    loso_sc = audit["loso_sensitivity"]["high_readout_scenarios"]
    assert loso_sc["available"] is True
    assert loso_sc["cross_arch_transfer_margin_flip"]["dominance_warning"] is True
    assert loso_sc["cross_arch_transfer_margin_flip"]["most_influential_id"] == "eval_noncomm_affine_mod9"
    sc_aff = loso_sc["per_item_xarch_vs_self"]["eval_noncomm_affine_mod9"]
    assert sc_aff["xarch_margin_flip_abs_delta_share"] > 0.25

    loso_sh = audit["loso_sensitivity"]["high_readout_shards"]
    assert loso_sh["available"] is True
    assert loso_sh["any_xarch_minus_self_margin_flip_reversal"] is True
    assert "mamba_1p4b::eval_noncomm_affine_mod9" in loso_sh["margin_flip_reversal_items"]
    sh_aff = loso_sh["per_item_xarch_vs_self"]["mamba_1p4b::eval_noncomm_affine_mod9"]
    assert sh_aff["margin_flip_sign_flipped"] is True
    assert sh_aff["true_push_sign_flipped"] is True
    assert sh_aff["xarch_margin_flip_sum_contribution_share"] == pytest.approx(0.40644, abs=1e-3)
