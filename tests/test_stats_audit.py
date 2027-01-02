"""Unit and AST isolation tests for ``ghost.eval.stats_audit`` (Phase 0 / M0a)."""

from __future__ import annotations

import ast
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from ghost.eval import (
    audit_orthogonal_dof_support,
    audit_permutation_floor,
    compute_true_push_from_cand_lp,
    exact_mann_whitney_auroc,
    leave_one_out_sensitivity,
    mc_auroc_power_estimate,
    paired_auroc_diff_ci,
    sample_std_unbiased,
    stratified_bootstrap_auroc_ci,
)
from ghost.eval.stats_audit import _norm_ppf

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _assert_json_finite(payload: object) -> None:
    encoded = json.dumps(payload, allow_nan=False)
    assert isinstance(encoded, str) and len(encoded) > 0


# ---------------------------------------------------------------------------
# 1. Exact Mann-Whitney U AUROC (no inversion, ties, brute-force DP, N > 40)
# ---------------------------------------------------------------------------


def test_exact_mw_auroc_no_inversion_and_validation() -> None:
    # Inverted scores: negatives strictly above positives -> AUROC == 0.0 (NOT 1.0!)
    res_inv = exact_mann_whitney_auroc(
        [0.1, 0.2, 0.3],
        [0.7, 0.8, 0.9],
        alternative="greater",
        direction_label="higher_is_positive",
    )
    assert res_inv["auroc"] == pytest.approx(0.0, abs=1e-12)
    assert res_inv["u_statistic"] == pytest.approx(0.0, abs=1e-12)
    assert res_inv["method"] == "exact_dp"
    assert res_inv["p_greater"] == pytest.approx(1.0, abs=1e-12)
    assert res_inv["p_less"] == pytest.approx(1.0 / 20.0, abs=1e-12)
    assert res_inv["p_two_sided"] == pytest.approx(2.0 / 20.0, abs=1e-12)
    assert res_inv["p_value"] == pytest.approx(1.0, abs=1e-12)
    assert res_inv["direction_label"] == "higher_is_positive"
    _assert_json_finite(res_inv)

    # Selecting alternative="less" returns p_less
    res_less = exact_mann_whitney_auroc([0.1, 0.2, 0.3], [0.7, 0.8, 0.9], alternative="less")
    assert res_less["auroc"] == pytest.approx(0.0, abs=1e-12)
    assert res_less["p_value"] == pytest.approx(1.0 / 20.0, abs=1e-12)

    # Partial inversion (AUC < 0.5) stays < 0.5
    res_partial = exact_mann_whitney_auroc([0.1, 0.6, 0.2], [0.5, 0.7, 0.8])
    assert res_partial["auroc"] < 0.5
    assert res_partial["auroc"] == pytest.approx(1.0 / 9.0, abs=1e-12)

    with pytest.raises(ValueError):
        exact_mann_whitney_auroc([], [1.0, 2.0])
    with pytest.raises(ValueError):
        exact_mann_whitney_auroc([1.0, float("nan")], [1.0, 2.0])
    with pytest.raises(ValueError):
        exact_mann_whitney_auroc([1.0, 2.0], [3.0], alternative="invalid")


@pytest.mark.parametrize(
    ("pos", "neg"),
    [
        ([3.0, 1.0, 4.0, 2.0], [0.5, 1.5, 2.5, 3.5, 4.5]),
        ([1.0, 2.0, 2.0, 3.0], [1.0, 2.0, 3.0, 3.0, 4.0]),
        ([5.0, 5.0, 5.0], [5.0, 5.0, 5.0, 5.0]),
        ([0.2, 0.2, 0.8, 0.9, 0.9], [0.1, 0.2, 0.5, 0.9, 1.0, 1.1]),
    ],
)
def test_exact_mw_dp_matches_brute_force_enumeration(
    pos: list[float], neg: list[float]
) -> None:
    pos_arr = np.asarray(pos, dtype=np.float64)
    neg_arr = np.asarray(neg, dtype=np.float64)
    n_pos = len(pos_arr)
    n_neg = len(neg_arr)
    combined = np.concatenate([pos_arr, neg_arr])
    n_tot = len(combined)

    # Brute-force average ranks and subset enumeration over all C(N, n_pos) subsets.
    avg_ranks = np.empty(n_tot, dtype=np.float64)
    for i, val in enumerate(combined):
        n_lt = int(np.count_nonzero(combined < val))
        n_eq = int(np.count_nonzero(combined == val))
        avg_ranks[i] = n_lt + 0.5 * (n_eq + 1.0)

    r_obs = float(np.sum(avg_ranks[:n_pos]))
    u_obs = r_obs - 0.5 * n_pos * (n_pos + 1)
    auc_expected = u_obs / float(n_pos * n_neg)

    all_subsets = list(itertools.combinations(range(n_tot), n_pos))
    ge_cnt = 0
    le_cnt = 0
    for subset in all_subsets:
        r_sub = float(sum(avg_ranks[idx] for idx in subset))
        if r_sub >= r_obs - 1e-12:
            ge_cnt += 1
        if r_sub <= r_obs + 1e-12:
            le_cnt += 1

    total = float(len(all_subsets))
    p_ge_bf = ge_cnt / total
    p_le_bf = le_cnt / total
    p_two_bf = min(1.0, 2.0 * min(p_ge_bf, p_le_bf))

    res = exact_mann_whitney_auroc(pos_arr, neg_arr, alternative="two-sided")
    assert res["method"] == "exact_dp"
    assert res["auroc"] == pytest.approx(auc_expected, abs=1e-12)
    assert res["u_statistic"] == pytest.approx(u_obs, abs=1e-12)
    assert res["p_greater"] == pytest.approx(p_ge_bf, abs=1e-12)
    assert res["p_less"] == pytest.approx(p_le_bf, abs=1e-12)
    assert res["p_two_sided"] == pytest.approx(p_two_bf, abs=1e-12)
    assert res["p_value"] == pytest.approx(p_two_bf, abs=1e-12)
    _assert_json_finite(res)


def test_exact_mw_normal_approx_large_n_and_ties() -> None:
    rng = np.random.default_rng(123)
    pos = rng.normal(1.2, 1.0, size=25)
    neg = rng.normal(0.0, 1.0, size=25)
    res = exact_mann_whitney_auroc(pos, neg, alternative="two-sided")
    assert res["method"] == "normal_approx"
    assert res["n_pos"] == 25
    assert res["n_neg"] == 25
    assert res["auroc"] > 0.7
    assert res["p_greater"] < 0.01
    assert res["p_two_sided"] < 0.02
    assert res["p_less"] > 0.99
    _assert_json_finite(res)

    # All-tied large N > 40 must not divide by zero
    tied = np.ones(22, dtype=np.float64)
    res_tied = exact_mann_whitney_auroc(tied, tied, alternative="two-sided")
    assert res_tied["method"] == "normal_approx"
    assert res_tied["auroc"] == pytest.approx(0.5, abs=1e-12)
    assert res_tied["p_value"] == pytest.approx(1.0, abs=1e-12)
    _assert_json_finite(res_tied)


# ---------------------------------------------------------------------------
# 2. Stratified bootstrap 95% CI & paired AUROC difference CI
# ---------------------------------------------------------------------------


def test_stratified_bootstrap_auroc_ci_determinism_and_large_n_ties() -> None:
    rng = np.random.default_rng(7)
    pos = rng.normal(1.0, 1.0, size=12)
    neg = rng.normal(0.0, 1.0, size=12)

    r1 = stratified_bootstrap_auroc_ci(pos, neg, n_boot=1000, alpha=0.05, seed=42)
    r2 = stratified_bootstrap_auroc_ci(pos, neg, n_boot=1000, alpha=0.05, seed=42)
    assert r1 == r2
    assert 0.0 <= r1["ci_low"] <= r1["point_estimate"] <= r1["ci_high"] <= 1.0
    assert r1["boot_std_ddof1"] > 0.0
    assert r1["n_pos"] == 12
    assert r1["n_neg"] == 12
    _assert_json_finite(r1)

    # Large N (n_pos * n_neg > 2000) with heavy ties matches pairwise tie-aware AUROC.
    pos_big = rng.integers(0, 5, size=50).astype(np.float64)
    neg_big = rng.integers(0, 5, size=50).astype(np.float64)
    r_big = stratified_bootstrap_auroc_ci(pos_big, neg_big, n_boot=300, seed=9)
    assert 0.0 <= r_big["ci_low"] <= r_big["ci_high"] <= 1.0
    _assert_json_finite(r_big)


def test_paired_auroc_diff_ci_preserves_paired_correlation() -> None:
    rng = np.random.default_rng(2026)
    base_pos = rng.normal(1.0, 1.5, size=20)
    base_neg = rng.normal(0.0, 1.5, size=20)

    # Detector A adds a consistent +0.35 shift to positives over B (strongly paired).
    pos_b = base_pos
    neg_b = base_neg
    pos_a = base_pos + 0.35
    neg_a = base_neg

    paired = paired_auroc_diff_ci(pos_a, neg_a, pos_b, neg_b, n_boot=2000, seed=11)
    assert paired["diff"] == pytest.approx(paired["auroc_a"] - paired["auroc_b"], abs=1e-12)
    assert paired["ci_low"] <= paired["diff"] <= paired["ci_high"]

    # Unpaired CI variance (if A and B were resampled independently) would be much wider
    # than paired CI width when A and B share latent item noise.
    ci_a = stratified_bootstrap_auroc_ci(pos_a, neg_a, n_boot=2000, seed=11)
    ci_b = stratified_bootstrap_auroc_ci(pos_b, neg_b, n_boot=2000, seed=12)
    paired_width = paired["ci_high"] - paired["ci_low"]
    indep_std = math.sqrt(ci_a["boot_std_ddof1"] ** 2 + ci_b["boot_std_ddof1"] ** 2)
    indep_width = 2.0 * 1.96 * indep_std
    assert paired_width < 0.7 * indep_width

    # Identical detectors -> diff = 0, not significant
    same = paired_auroc_diff_ci(pos_b, neg_b, pos_b, neg_b, n_boot=500, seed=3)
    assert same["diff"] == pytest.approx(0.0, abs=1e-12)
    assert same["ci_low"] == pytest.approx(0.0, abs=1e-12)
    assert same["ci_high"] == pytest.approx(0.0, abs=1e-12)
    assert same["significant"] is False
    _assert_json_finite(paired)


# ---------------------------------------------------------------------------
# 3. Leave-one-out sensitivity
# ---------------------------------------------------------------------------


def test_leave_one_out_sensitivity_dominance_and_sign_flip() -> None:
    items = {
        "s1": 0.01,
        "s2": -0.02,
        "s3": 0.01,
        "s4": -0.01,
        "outlier": 0.15,
    }
    res = leave_one_out_sensitivity(
        items,
        lambda sub: float(np.mean([v for _, v in sub])),
        dominance_threshold=0.25,
    )
    assert res["n_items"] == 5
    assert res["baseline"] == pytest.approx(0.028, abs=1e-12)
    assert res["most_influential_id"] == "outlier"
    assert res["most_influential_loo"] == pytest.approx(-0.0025, abs=1e-12)
    assert res["any_sign_flip"] is True
    assert res["dominance_warning"] is True
    assert res["per_item"]["outlier"]["sign_flipped"] is True
    # For an unweighted mean with one positive deviation above mean and 4 below,
    # sum_{i != outlier} |delta_i| == |delta_outlier| identically -> share == 0.5.
    assert res["per_item"]["outlier"]["abs_delta_share"] == pytest.approx(0.5, abs=1e-12)
    _assert_json_finite(res)

    # Stable balanced items -> no dominance warning, no sign flip
    balanced = [("a", 1.0), ("b", 1.02), ("c", 0.98), ("d", 1.01), ("e", 0.99)]
    res_ok = leave_one_out_sensitivity(
        balanced,
        lambda sub: float(np.mean([v for _, v in sub])),
        dominance_threshold=0.25,
    )
    assert res_ok["any_sign_flip"] is False
    assert res_ok["dominance_warning"] is False

    with pytest.raises(ValueError):
        leave_one_out_sensitivity([("only_one", 1.0)], lambda sub: 1.0)
    with pytest.raises(ValueError):
        leave_one_out_sensitivity([("dup", 1.0), ("dup", 2.0)], lambda sub: 1.0)


# ---------------------------------------------------------------------------
# 4. Permutation floor & Holm-Bonferroni / BH-FDR
# ---------------------------------------------------------------------------


def test_audit_permutation_floor_holm_bh_monotonicity_and_warnings() -> None:
    # 5 tests at floor-ish budget (n_permutations = 200 -> floor = 1/201)
    p_map = {
        "t1": 1.0 / 201.0,
        "t2": 1.0 / 201.0,
        "t3": 0.02,
        "t4": 0.04,
        "t5": 0.50,
    }
    res_low = audit_permutation_floor(p_map, n_permutations=200, alpha=0.05)
    assert res_low["permutation_floor"] == pytest.approx(1.0 / 201.0, abs=1e-12)
    assert res_low["at_floor_count"] == 2
    assert res_low["at_floor_ratio"] == pytest.approx(0.4, abs=1e-12)
    assert res_low["low_permutation_budget_warning"] is True
    assert res_low["recommended_min_permutations"] == 2000

    # Exact manual Holm-Bonferroni & BH-FDR check:
    # sorted p: [1/201, 1/201, 0.02, 0.04, 0.50]
    # Holm raw: [5/201, 4/201, 0.06, 0.08, 0.50] -> cumulative max preserves order
    assert res_low["p_holm"]["t1"] == pytest.approx(5.0 / 201.0, abs=1e-12)
    assert res_low["p_holm"]["t2"] == pytest.approx(5.0 / 201.0, abs=1e-12)
    assert res_low["p_holm"]["t3"] == pytest.approx(0.06, abs=1e-12)
    assert res_low["p_holm"]["t4"] == pytest.approx(0.08, abs=1e-12)
    assert res_low["p_holm"]["t5"] == pytest.approx(0.50, abs=1e-12)
    # BH raw: [5/1*(1/201), 5/2*(1/201), 5/3*0.02, 5/4*0.04, 5/5*0.50]
    #       = [5/201=0.02487, 2.5/201=0.01244, 0.03333, 0.05, 0.50]
    # BH cumulative min from right forces t1 <= t2 = 2.5/201!
    assert res_low["p_bh_fdr"]["t1"] == pytest.approx(2.5 / 201.0, abs=1e-12)
    assert res_low["p_bh_fdr"]["t2"] == pytest.approx(2.5 / 201.0, abs=1e-12)
    assert res_low["p_bh_fdr"]["t3"] == pytest.approx(0.05 / 1.5, abs=1e-12)
    assert res_low["p_bh_fdr"]["t4"] == pytest.approx(0.05, abs=1e-12)
    assert res_low["n_sig_raw"] == 4
    assert res_low["n_sig_holm"] == 2
    assert res_low["n_sig_bh_fdr"] == 4
    _assert_json_finite(res_low)

    # Sequence input & high budget (2000 perms for 5 tests -> no warning)
    res_hi = audit_permutation_floor([0.001, 0.01, 0.2, 0.5, 0.9], n_permutations=2000)
    assert isinstance(res_hi["p_holm"], list)
    assert res_hi["low_permutation_budget_warning"] is False
    assert all(0.0 <= a <= b <= 1.0 for a, b in zip(res_hi["p_holm"][:-1], res_hi["p_holm"][1:]))
    assert all(
        0.0 <= a <= b <= 1.0 for a, b in zip(res_hi["p_bh_fdr"][:-1], res_hi["p_bh_fdr"][1:])
    )

    with pytest.raises(ValueError):
        audit_permutation_floor([0.0, 0.5], n_permutations=1000)


# ---------------------------------------------------------------------------
# 5. TRUE_PUSH from cand_lp (-Delta log Z invariance, flip_mask, C=2 fallback)
# ---------------------------------------------------------------------------


def test_compute_true_push_log_z_invariance_and_c2_fallback() -> None:
    rng = np.random.default_rng(99)
    e_count, c_count = 6, 5
    lp_base = rng.normal(-2.0, 0.5, size=(e_count, c_count))
    delta_raw = rng.normal(0.0, 0.2, size=(e_count, c_count))
    src_idx = np.array([0, 1, 2, 3, 4, 0], dtype=np.int64)
    dst_idx = np.array([1, 2, 3, 4, 0, 2], dtype=np.int64)
    flip_mask = np.array([True, False, True, False, True, False], dtype=bool)

    # Pure uniform -Delta log Z shift should yield TRUE_PUSH == 0.0
    const_shift = np.array([-0.5, 0.3, -1.2, 0.7, 0.0, -0.8], dtype=np.float64)[:, None]
    tp_pure_shift = compute_true_push_from_cand_lp(
        lp_base + const_shift, lp_base, src_idx, dst_idx, flip_mask=flip_mask
    )
    assert tp_pure_shift["true_push_valid"] is True
    assert tp_pure_shift["true_push_all"] == pytest.approx(0.0, abs=1e-12)
    assert tp_pure_shift["true_push_flip"] == pytest.approx(0.0, abs=1e-12)
    assert tp_pure_shift["delta_lp_dst_all"] != pytest.approx(0.0, abs=1e-2)

    # Arbitrary per-edge additive constant added to steered log-probs must cancel identically
    lp_steered = lp_base + delta_raw
    res_a = compute_true_push_from_cand_lp(
        lp_steered, lp_base, src_idx, dst_idx, flip_mask=flip_mask
    )
    res_b = compute_true_push_from_cand_lp(
        lp_steered + const_shift * 3.7, lp_base, src_idx, dst_idx, flip_mask=flip_mask
    )
    assert res_a["true_push_all"] == pytest.approx(res_b["true_push_all"], abs=1e-12)
    assert res_a["true_push_flip"] == pytest.approx(res_b["true_push_flip"], abs=1e-12)
    assert res_a["n_flip_edges"] == 3
    assert res_a["per_edge_true_push"] == pytest.approx(
        res_b["per_edge_true_push"], abs=1e-12
    )
    _assert_json_finite(res_a)

    # C == 2 with src != dst -> |D_e| == 0 -> safe fallback (true_push_valid=False)
    lp2_b = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.float64)
    lp2_s = np.array([[-0.5, 0.2], [0.1, -0.4]], dtype=np.float64)
    res_c2 = compute_true_push_from_cand_lp(
        lp2_s,
        lp2_b,
        np.array([0, 1], dtype=np.int64),
        np.array([1, 0], dtype=np.int64),
        flip_mask=np.array([True, False], dtype=bool),
    )
    assert res_c2["true_push_valid"] is False
    assert res_c2["true_push_all"] is None
    assert res_c2["true_push_flip"] is None
    assert res_c2["spillover_all"] is None
    assert res_c2["spillover_flip"] is None
    assert res_c2["per_edge_true_push"] is None
    assert math.isfinite(res_c2["delta_lp_dst_all"])
    assert math.isfinite(res_c2["delta_lp_dst_flip"])
    _assert_json_finite(res_c2)


# ---------------------------------------------------------------------------
# 6. Orthogonal DOF support audit
# ---------------------------------------------------------------------------


def test_audit_orthogonal_dof_support() -> None:
    res = audit_orthogonal_dof_support(8, 10.1)
    assert res["k"] == 8
    assert res["orthogonal_dof"] == 28
    assert res["support_ratio"] == pytest.approx(10.1 / 28.0, abs=1e-12)
    assert res["underdetermined"] is True
    assert res["low_support_warning"] is True
    _assert_json_finite(res)

    res_ok = audit_orthogonal_dof_support(4, 10.1, min_support_ratio=1.5)
    assert res_ok["orthogonal_dof"] == 6
    assert res_ok["underdetermined"] is False
    assert res_ok["low_support_warning"] is False  # 10.1 / 6 = 1.683 >= 1.5

    res_warn = audit_orthogonal_dof_support(4, 8.0, min_support_ratio=1.5)
    assert res_warn["underdetermined"] is False
    assert res_warn["low_support_warning"] is True  # 8/6 = 1.333 < 1.5


# ---------------------------------------------------------------------------
# 7. MC AUROC power estimate & sample_std_unbiased
# ---------------------------------------------------------------------------


def test_mc_auroc_power_estimate_exact_vs_normal_and_monotonicity() -> None:
    # _norm_ppf sanity & symmetry
    assert _norm_ppf(0.5) == pytest.approx(0.0, abs=1e-8)
    assert _norm_ppf(0.975) == pytest.approx(1.9599639845, abs=1e-7)
    assert _norm_ppf(0.025) == pytest.approx(-_norm_ppf(0.975), abs=1e-12)

    p_4_12 = mc_auroc_power_estimate(4, 12, 0.75, n_mc=1500, seed=5)
    p_12_12 = mc_auroc_power_estimate(12, 12, 0.75, n_mc=1500, seed=5)
    p_12_12_hi = mc_auroc_power_estimate(12, 12, 0.88, n_mc=1500, seed=5)
    p_30_30 = mc_auroc_power_estimate(30, 30, 0.75, n_mc=1500, seed=5)

    assert p_4_12["method"] == "exact_dp"
    assert p_12_12["method"] == "exact_dp"
    assert p_30_30["method"] == "normal_approx"
    assert p_4_12["underpowered_warning"] is True
    assert p_12_12["underpowered_warning"] is True
    assert p_4_12["power"] < p_12_12["power"] < p_30_30["power"]
    assert p_12_12["power"] < p_12_12_hi["power"]

    # Discrete floor: C(4, 2) = 6 -> min two-sided exact p is 2/6 = 0.333 > 0.05 -> power == 0.0
    p_tiny = mc_auroc_power_estimate(2, 2, 0.90, alpha=0.05, n_mc=200, seed=1)
    assert p_tiny["method"] == "exact_dp"
    assert p_tiny["power"] == pytest.approx(0.0, abs=1e-12)
    assert p_tiny["underpowered_warning"] is True
    _assert_json_finite(p_12_12)
    _assert_json_finite(p_30_30)


def test_sample_std_unbiased() -> None:
    assert sample_std_unbiased([]) == 0.0
    assert sample_std_unbiased([3.5]) == 0.0
    vals = [1.0, 2.0, 3.0, 4.0]
    assert sample_std_unbiased(vals) == pytest.approx(float(np.std(vals, ddof=1)), abs=1e-12)


# ---------------------------------------------------------------------------
# 8. AST Layer Isolation & Zero Bare Asserts
# ---------------------------------------------------------------------------


def test_stats_audit_ast_isolation_and_zero_bare_asserts() -> None:
    forbidden_prefixes = (
        "scipy",
        "torch",
        "transformers",
        "pickle",
        "sklearn",
        "matplotlib",
        "ghost.worlds",
        "ghost.bodies",
        "ghost.viz",
        "ghost.probe",
    )
    for rel in ("src/ghost/eval/stats_audit.py", "src/ghost/eval/__init__.py"):
        src_path = _REPO_ROOT / rel
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                pytest.fail(f"Bare assert statement forbidden in {rel} (line {node.lineno}).")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(
                        alias.name == p or alias.name.startswith(p + ".")
                        for p in forbidden_prefixes
                    ), f"Forbidden import {alias.name} in {rel}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not any(
                    mod == p or mod.startswith(p + ".") for p in forbidden_prefixes
                ), f"Forbidden from-import {mod} in {rel}"
