"""Domain-agnostic statistical rigor & audit utilities for Ghost evaluations (Phase 0 / M0a).

This module MUST remain strictly domain-agnostic and dependency-minimal:
only the Python standard library and ``numpy`` are permitted here
(NO ``scipy``, ``torch``, ``transformers``, ``pickle``, or ``ghost.worlds``).
ZERO bare ``assert`` statements are permitted.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

_EPS: float = 1e-12
_POWER_TARGET: float = 0.80


def _clean_float(value: float) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Expected finite float, got {value!r}.")
    return 0.0 if fval == 0.0 else fval


def _validate_int_min(value: Any, name: str, *, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {min_value} (got {value!r}).")
    ival = int(value)
    if ival < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {ival}).")
    return ival


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite real number (got {value!r}).")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r}).")
    if min_value is not None:
        if strict_min and fval <= min_value:
            raise ValueError(f"{name} must be > {min_value} (got {fval}).")
        if not strict_min and fval < min_value:
            raise ValueError(f"{name} must be >= {min_value} (got {fval}).")
    if max_value is not None:
        if strict_max and fval >= max_value:
            raise ValueError(f"{name} must be < {max_value} (got {fval}).")
        if not strict_max and fval > max_value:
            raise ValueError(f"{name} must be <= {max_value} (got {fval}).")
    return _clean_float(fval)


def _validate_finite_real_1d(
    values: Sequence[float] | np.ndarray,
    name: str,
    *,
    min_len: int = 1,
) -> np.ndarray:
    if isinstance(values, (str, bytes, bytearray, bool)):
        raise ValueError(f"{name} must be a 1D sequence/array of finite real numbers.")
    arr_raw = np.asarray(values)
    if np.issubdtype(arr_raw.dtype, np.bool_) or not (
        np.issubdtype(arr_raw.dtype, np.integer)
        or np.issubdtype(arr_raw.dtype, np.floating)
    ):
        raise ValueError(f"{name} must have real numeric dtype (got {arr_raw.dtype}).")
    arr = np.asarray(arr_raw, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional (got shape {arr.shape}).")
    if arr.shape[0] < min_len:
        raise ValueError(f"{name} must have length >= {min_len} (got {arr.shape[0]}).")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _validate_finite_real_2d(
    values: Any,
    name: str,
) -> np.ndarray:
    if isinstance(values, (str, bytes, bytearray, bool)):
        raise ValueError(f"{name} must be a 2D numeric array.")
    arr_raw = np.asarray(values)
    if np.issubdtype(arr_raw.dtype, np.bool_) or not (
        np.issubdtype(arr_raw.dtype, np.integer)
        or np.issubdtype(arr_raw.dtype, np.floating)
    ):
        raise ValueError(f"{name} must have real numeric dtype (got {arr_raw.dtype}).")
    arr = np.asarray(arr_raw, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-dimensional (got shape {arr.shape}).")
    if arr.shape[0] < 1 or arr.shape[1] < 2:
        raise ValueError(
            f"{name} must have shape (E >= 1, C >= 2) (got {arr.shape})."
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _average_ranks_1d(values: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Compute 1-based average ranks and tie-group sizes for a 1D finite array."""
    n = int(values.shape[0])
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks_sorted = np.empty(n, dtype=np.float64)
    tie_sizes: list[int] = []

    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        count = j - i
        avg_rank = 0.5 * ((i + 1) + j)
        ranks_sorted[i:j] = avg_rank
        if count > 1:
            tie_sizes.append(count)
        i = j

    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks, tie_sizes


def _exact_mw_dp_pmf(ranks: np.ndarray, n_pos: int) -> dict[int, int]:
    """Exact DP over doubled average ranks ``r2 = round(2 * rank)`` for subset size ``n_pos``."""
    r2_list = [int(round(2.0 * float(r))) for r in ranks]
    dp: list[dict[int, int]] = [{} for _ in range(n_pos + 1)]
    dp[0][0] = 1
    for idx, r2 in enumerate(r2_list):
        max_c = min(idx + 1, n_pos)
        for c in range(max_c, 0, -1):
            prev = dp[c - 1]
            if not prev:
                continue
            cur = dp[c]
            for s2, cnt in prev.items():
                ns2 = s2 + r2
                cur[ns2] = cur.get(ns2, 0) + cnt
    return dp[n_pos]


def _normal_sf_from_z(z: float) -> float:
    """Upper-tail standard normal survival function ``P(Z >= z)`` via ``math.erfc``."""
    return float(min(1.0, max(0.0, 0.5 * math.erfc(z / math.sqrt(2.0)))))


def _norm_ppf(p: float) -> float:
    """Acklam rational approximation to the standard normal inverse CDF ``Phi^{-1}(p)``."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be in (0.0, 1.0) (got {p!r}).")

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q) + c[5]
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        return num / den
    if p <= p_high:
        q = p - 0.5
        r = q * q
        num = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r) + a[5]) * q
        den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1.0
        return num / den
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q) + c[5]
    den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
    return -(num / den)


def _batch_mw_auroc(pos_batch: np.ndarray, neg_batch: np.ndarray) -> np.ndarray:
    """Exact tie-aware vectorized Mann-Whitney AUROC for batches ``(B, n_pos)``, ``(B, n_neg)``."""
    b_size, n_pos = pos_batch.shape
    n_neg = neg_batch.shape[1]
    if n_pos * n_neg <= 2000:
        gt = pos_batch[:, :, None] > neg_batch[:, None, :]
        eq = pos_batch[:, :, None] == neg_batch[:, None, :]
        u_vals = np.sum(gt, axis=(1, 2)) + 0.5 * np.sum(eq, axis=(1, 2))
        return u_vals / float(n_pos * n_neg)

    combined = np.concatenate([pos_batch, neg_batch], axis=1)
    n_tot = n_pos + n_neg
    order = np.argsort(combined, axis=1, kind="mergesort")
    sorted_vals = np.take_along_axis(combined, order, axis=1)

    idx_grid = np.broadcast_to(np.arange(n_tot, dtype=np.int64), (b_size, n_tot))
    is_new_left = np.ones((b_size, n_tot), dtype=bool)
    is_new_left[:, 1:] = sorted_vals[:, 1:] > sorted_vals[:, :-1]
    left_idx = np.maximum.accumulate(np.where(is_new_left, idx_grid, 0), axis=1)

    is_new_right = np.ones((b_size, n_tot), dtype=bool)
    is_new_right[:, :-1] = sorted_vals[:, :-1] < sorted_vals[:, 1:]
    right_idx = np.minimum.accumulate(
        np.where(is_new_right, idx_grid, n_tot - 1)[:, ::-1], axis=1
    )[:, ::-1]

    avg_ranks_sorted = 1.0 + 0.5 * (left_idx + right_idx)
    ranks = np.empty((b_size, n_tot), dtype=np.float64)
    np.put_along_axis(ranks, order, avg_ranks_sorted, axis=1)
    r_pos = np.sum(ranks[:, :n_pos], axis=1)
    u_vals = r_pos - 0.5 * n_pos * (n_pos + 1)
    return u_vals / float(n_pos * n_neg)


def _compute_auroc_only(pos: np.ndarray, neg: np.ndarray) -> float:
    n_pos = int(pos.shape[0])
    n_neg = int(neg.shape[0])
    combined = np.concatenate([pos, neg])
    ranks, _ = _average_ranks_1d(combined)
    r1 = float(np.sum(ranks[:n_pos]))
    u1 = r1 - 0.5 * n_pos * (n_pos + 1)
    return _clean_float(u1 / float(n_pos * n_neg))


def exact_mann_whitney_auroc(
    pos_scores: Sequence[float] | np.ndarray,
    neg_scores: Sequence[float] | np.ndarray,
    *,
    alternative: str = "greater",
    direction_label: str = "higher_is_positive",
) -> dict[str, Any]:
    """Compute strictly one-directional Mann-Whitney U AUROC and exact/normal p-values.

    Never applies ``max(AUC, 1 - AUC)``; scores below 0.5 remain below 0.5.
    For ``N = n_pos + n_neg <= 40``, computes the exact permutation distribution
    under ``H_0`` (with exact tie handling) via dynamic programming over doubled ranks.
    For ``N > 40``, uses the tie-corrected and continuity-corrected normal approximation.
    """
    pos = _validate_finite_real_1d(pos_scores, "pos_scores", min_len=1)
    neg = _validate_finite_real_1d(neg_scores, "neg_scores", min_len=1)
    if alternative not in ("greater", "less", "two-sided"):
        raise ValueError(
            f"alternative must be 'greater', 'less', or 'two-sided' (got {alternative!r})."
        )
    if not isinstance(direction_label, str) or not direction_label:
        raise ValueError("direction_label must be a non-empty string.")

    n_pos = int(pos.shape[0])
    n_neg = int(neg.shape[0])
    n_tot = n_pos + n_neg

    combined = np.concatenate([pos, neg])
    ranks, tie_sizes = _average_ranks_1d(combined)
    r1 = float(np.sum(ranks[:n_pos]))
    u_stat = _clean_float(r1 - 0.5 * n_pos * (n_pos + 1))
    auroc = _clean_float(min(1.0, max(0.0, u_stat / float(n_pos * n_neg))))

    if n_tot <= 40:
        method = "exact_dp"
        s2_obs = int(round(2.0 * r1))
        pmf = _exact_mw_dp_pmf(ranks, n_pos)
        total = float(sum(pmf.values()))
        p_greater = min(
            1.0, sum(cnt for s2, cnt in pmf.items() if s2 >= s2_obs) / total
        )
        p_less = min(
            1.0, sum(cnt for s2, cnt in pmf.items() if s2 <= s2_obs) / total
        )
        p_two_sided = min(1.0, 2.0 * min(p_greater, p_less))
    else:
        method = "normal_approx"
        mu_u = 0.5 * n_pos * n_neg
        tie_term = sum(t * t * t - t for t in tie_sizes)
        denom_tie = float(n_tot * (n_tot - 1))
        var_u = (n_pos * n_neg / 12.0) * (
            (n_tot + 1.0) - (tie_term / denom_tie if denom_tie > 0.0 else 0.0)
        )
        if var_u <= 0.0:
            p_greater = 1.0
            p_less = 1.0
            p_two_sided = 1.0
        else:
            sigma_u = math.sqrt(var_u)
            z_greater = (u_stat - mu_u - 0.5) / sigma_u
            z_less = (u_stat - mu_u + 0.5) / sigma_u
            p_greater = _normal_sf_from_z(z_greater)
            p_less = _normal_sf_from_z(-z_less)
            p_two_sided = min(1.0, 2.0 * min(p_greater, p_less))

    if alternative == "greater":
        p_selected = p_greater
    elif alternative == "less":
        p_selected = p_less
    else:
        p_selected = p_two_sided

    return {
        "auroc": _clean_float(auroc),
        "u_statistic": _clean_float(u_stat),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "p_greater": _clean_float(p_greater),
        "p_less": _clean_float(p_less),
        "p_two_sided": _clean_float(p_two_sided),
        "p_value": _clean_float(p_selected),
        "alternative": alternative,
        "direction_label": direction_label,
        "method": method,
    }


def stratified_bootstrap_auroc_ci(
    pos_scores: Sequence[float] | np.ndarray,
    neg_scores: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Deterministic stratified bootstrap confidence interval for AUROC."""
    pos = _validate_finite_real_1d(pos_scores, "pos_scores", min_len=1)
    neg = _validate_finite_real_1d(neg_scores, "neg_scores", min_len=1)
    n_boot_i = _validate_int_min(n_boot, "n_boot", min_value=1)
    alpha_f = _validate_finite_float(
        alpha, "alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True
    )
    seed_i = _validate_int_min(seed, "seed", min_value=0)

    n_pos = int(pos.shape[0])
    n_neg = int(neg.shape[0])
    n_tot = n_pos + n_neg
    point_est = _compute_auroc_only(pos, neg)

    rng = np.random.default_rng(seed_i)
    boot_aucs = np.empty(n_boot_i, dtype=np.float64)
    batch_size = max(1, min(n_boot_i, 200_000 // max(n_tot, 1)))

    for start in range(0, n_boot_i, batch_size):
        cur_b = min(batch_size, n_boot_i - start)
        idx_pos = rng.integers(0, n_pos, size=(cur_b, n_pos))
        idx_neg = rng.integers(0, n_neg, size=(cur_b, n_neg))
        boot_aucs[start : start + cur_b] = _batch_mw_auroc(pos[idx_pos], neg[idx_neg])

    ci_low, ci_high = np.quantile(boot_aucs, [0.5 * alpha_f, 1.0 - 0.5 * alpha_f])
    boot_mean = float(np.mean(boot_aucs))
    boot_std = float(np.std(boot_aucs, ddof=1)) if n_boot_i >= 2 else 0.0

    return {
        "point_estimate": _clean_float(point_est),
        "ci_low": _clean_float(float(ci_low)),
        "ci_high": _clean_float(float(ci_high)),
        "alpha": _clean_float(alpha_f),
        "n_boot": n_boot_i,
        "boot_mean": _clean_float(boot_mean),
        "boot_std_ddof1": _clean_float(boot_std),
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def paired_auroc_diff_ci(
    pos_a: Sequence[float] | np.ndarray,
    neg_a: Sequence[float] | np.ndarray,
    pos_b: Sequence[float] | np.ndarray,
    neg_b: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired stratified bootstrap CI for ``AUROC(A) - AUROC(B)`` on shared items."""
    pa = _validate_finite_real_1d(pos_a, "pos_a", min_len=1)
    na = _validate_finite_real_1d(neg_a, "neg_a", min_len=1)
    pb = _validate_finite_real_1d(pos_b, "pos_b", min_len=1)
    nb = _validate_finite_real_1d(neg_b, "neg_b", min_len=1)
    if pa.shape[0] != pb.shape[0]:
        raise ValueError(
            f"pos_a and pos_b must have equal length (got {pa.shape[0]} vs {pb.shape[0]})."
        )
    if na.shape[0] != nb.shape[0]:
        raise ValueError(
            f"neg_a and neg_b must have equal length (got {na.shape[0]} vs {nb.shape[0]})."
        )

    n_boot_i = _validate_int_min(n_boot, "n_boot", min_value=1)
    alpha_f = _validate_finite_float(
        alpha, "alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True
    )
    seed_i = _validate_int_min(seed, "seed", min_value=0)

    n_pos = int(pa.shape[0])
    n_neg = int(na.shape[0])
    n_tot = n_pos + n_neg

    auroc_a = _compute_auroc_only(pa, na)
    auroc_b = _compute_auroc_only(pb, nb)
    diff = _clean_float(auroc_a - auroc_b)

    rng = np.random.default_rng(seed_i)
    diffs = np.empty(n_boot_i, dtype=np.float64)
    batch_size = max(1, min(n_boot_i, 200_000 // max(n_tot, 1)))

    for start in range(0, n_boot_i, batch_size):
        cur_b = min(batch_size, n_boot_i - start)
        idx_pos = rng.integers(0, n_pos, size=(cur_b, n_pos))
        idx_neg = rng.integers(0, n_neg, size=(cur_b, n_neg))
        auc_a_b = _batch_mw_auroc(pa[idx_pos], na[idx_neg])
        auc_b_b = _batch_mw_auroc(pb[idx_pos], nb[idx_neg])
        diffs[start : start + cur_b] = auc_a_b - auc_b_b

    ci_low_raw, ci_high_raw = np.quantile(diffs, [0.5 * alpha_f, 1.0 - 0.5 * alpha_f])
    ci_low = _clean_float(float(ci_low_raw))
    ci_high = _clean_float(float(ci_high_raw))

    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    p_two_sided = min(1.0, 2.0 * min(p_le, p_ge))
    significant = bool(ci_low > 0.0 or ci_high < 0.0)

    return {
        "auroc_a": _clean_float(auroc_a),
        "auroc_b": _clean_float(auroc_b),
        "diff": diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_diff_le_zero": _clean_float(p_le),
        "p_two_sided_boot": _clean_float(p_two_sided),
        "significant": significant,
        "alpha": _clean_float(alpha_f),
        "n_boot": n_boot_i,
    }


def leave_one_out_sensitivity(
    items: Sequence[tuple[str, Any]] | Mapping[str, Any],
    metric_fn: Callable[[list[tuple[str, Any]]], float],
    *,
    dominance_threshold: float = 0.25,
) -> dict[str, Any]:
    """Leave-one-out / leave-one-scenario-out sensitivity and dominance audit."""
    thresh = _validate_finite_float(
        dominance_threshold,
        "dominance_threshold",
        min_value=0.0,
        max_value=1.0,
        strict_min=True,
    )
    if not callable(metric_fn):
        raise ValueError("metric_fn must be callable.")

    if isinstance(items, Mapping):
        item_list = [(str(k), v) for k, v in items.items()]
    elif isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
        item_list = []
        seen_ids: set[str] = set()
        for idx, pair in enumerate(items):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError(
                    f"items[{idx}] must be a (str, value) 2-tuple (got {pair!r})."
                )
            item_id, val = pair
            if not isinstance(item_id, str) or not item_id:
                raise ValueError(f"items[{idx}] id must be a non-empty string.")
            if item_id in seen_ids:
                raise ValueError(f"Duplicate item id in items: {item_id!r}.")
            seen_ids.add(item_id)
            item_list.append((item_id, val))
    else:
        raise ValueError("items must be a Mapping or Sequence of (id, value) pairs.")

    n_items = len(item_list)
    if n_items < 2:
        raise ValueError(f"items must contain at least 2 entries (got {n_items}).")

    baseline = _validate_finite_float(metric_fn(list(item_list)), "baseline")

    loo_records: list[tuple[str, float, float, float, bool]] = []
    for idx, (item_id, _) in enumerate(item_list):
        subset = item_list[:idx] + item_list[idx + 1 :]
        loo_val = _validate_finite_float(metric_fn(subset), f"loo[{item_id}]")
        delta = _clean_float(loo_val - baseline)
        rel_delta = _clean_float(abs(delta) / max(abs(baseline), _EPS))
        sign_flipped = bool(
            (baseline > 0.0 and loo_val <= 0.0)
            or (baseline < 0.0 and loo_val >= 0.0)
        )
        loo_records.append((item_id, loo_val, delta, rel_delta, sign_flipped))

    sum_abs_deltas = sum(abs(rec[2]) for rec in loo_records)
    per_item: dict[str, dict[str, Any]] = {}
    most_influential: tuple[str, float, float, float] | None = None

    for item_id, loo_val, delta, rel_delta, sign_flipped in loo_records:
        share = _clean_float(abs(delta) / max(sum_abs_deltas, _EPS))
        per_item[item_id] = {
            "loo_value": _clean_float(loo_val),
            "delta": _clean_float(delta),
            "rel_delta": _clean_float(rel_delta),
            "abs_delta_share": share,
            "sign_flipped": sign_flipped,
        }
        if most_influential is None or abs(delta) > abs(most_influential[2]):
            most_influential = (item_id, loo_val, delta, share)

    loo_vals = [rec[1] for rec in loo_records]
    rel_deltas = [rec[3] for rec in loo_records]
    any_sign_flip = any(rec[4] for rec in loo_records)
    dominance_warning = bool(
        any(rd >= thresh for rd in rel_deltas) or any_sign_flip
    )

    if most_influential is None:
        raise ValueError("Internal error: empty LOO records.")

    return {
        "baseline": baseline,
        "n_items": n_items,
        "min_loo": _clean_float(min(loo_vals)),
        "max_loo": _clean_float(max(loo_vals)),
        "max_abs_delta": _clean_float(max(abs(rec[2]) for rec in loo_records)),
        "max_rel_delta": _clean_float(max(rel_deltas)),
        "most_influential_id": most_influential[0],
        "most_influential_loo": _clean_float(most_influential[1]),
        "most_influential_delta": _clean_float(most_influential[2]),
        "most_influential_abs_delta_share": _clean_float(most_influential[3]),
        "any_sign_flip": any_sign_flip,
        "dominance_warning": dominance_warning,
        "per_item": per_item,
    }


def audit_permutation_floor(
    p_values: Sequence[float] | Mapping[str, float],
    *,
    n_permutations: int,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Audit permutation-test floor saturation and apply Holm-Bonferroni & BH-FDR."""
    n_perm = _validate_int_min(n_permutations, "n_permutations", min_value=1)
    alpha_f = _validate_finite_float(
        alpha, "alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True
    )

    is_mapping = isinstance(p_values, Mapping)
    if is_mapping:
        keys = [str(k) for k in p_values.keys()]
        raw_vals = [
            _validate_finite_float(
                v,
                f"p_values[{k!r}]",
                min_value=0.0,
                max_value=1.0,
                strict_min=True,
            )
            for k, v in p_values.items()
        ]
    elif isinstance(p_values, Sequence) and not isinstance(p_values, (str, bytes)):
        keys = []
        raw_vals = [
            _validate_finite_float(
                v, f"p_values[{idx}]", min_value=0.0, max_value=1.0, strict_min=True
            )
            for idx, v in enumerate(p_values)
        ]
    else:
        raise ValueError("p_values must be a Sequence or Mapping of floats in (0.0, 1.0].")

    n_tests = len(raw_vals)
    if n_tests < 1:
        raise ValueError("p_values must contain at least 1 test p-value.")

    p_arr = np.asarray(raw_vals, dtype=np.float64)
    order = np.argsort(p_arr, kind="mergesort")

    # Holm-Bonferroni step-down adjusted p-values (monotonic non-decreasing in sorted order).
    holm_sorted = np.empty(n_tests, dtype=np.float64)
    for r in range(n_tests):
        holm_sorted[r] = min(1.0, float(n_tests - r) * float(p_arr[order[r]]))
    for r in range(1, n_tests):
        if holm_sorted[r] < holm_sorted[r - 1]:
            holm_sorted[r] = holm_sorted[r - 1]
    p_holm_arr = np.empty(n_tests, dtype=np.float64)
    p_holm_arr[order] = holm_sorted

    # Benjamini-Hochberg step-up adjusted p-values (monotonic non-decreasing in sorted order).
    bh_sorted = np.empty(n_tests, dtype=np.float64)
    for r in range(n_tests):
        bh_sorted[r] = min(1.0, (float(n_tests) / float(r + 1)) * float(p_arr[order[r]]))
    for r in range(n_tests - 2, -1, -1):
        if bh_sorted[r] > bh_sorted[r + 1]:
            bh_sorted[r] = bh_sorted[r + 1]
    p_bh_arr = np.empty(n_tests, dtype=np.float64)
    p_bh_arr[order] = bh_sorted

    floor = _clean_float(1.0 / float(n_perm + 1))
    at_floor_count = int(sum(1 for p in raw_vals if p <= floor + 1e-12))
    at_floor_ratio = _clean_float(float(at_floor_count) / float(n_tests))
    recommended_min = max(2000, 20 * n_tests)
    low_budget_warn = bool(n_perm < 1000 or (n_tests >= 5 and n_perm < 2000))

    raw_out: list[float] | dict[str, float]
    holm_out: list[float] | dict[str, float]
    bh_out: list[float] | dict[str, float]
    if is_mapping:
        raw_out = {k: _clean_float(v) for k, v in zip(keys, raw_vals)}
        holm_out = {k: _clean_float(float(v)) for k, v in zip(keys, p_holm_arr)}
        bh_out = {k: _clean_float(float(v)) for k, v in zip(keys, p_bh_arr)}
    else:
        raw_out = [_clean_float(v) for v in raw_vals]
        holm_out = [_clean_float(float(v)) for v in p_holm_arr]
        bh_out = [_clean_float(float(v)) for v in p_bh_arr]

    return {
        "n_tests": n_tests,
        "n_permutations": n_perm,
        "permutation_floor": floor,
        "at_floor_count": at_floor_count,
        "at_floor_ratio": at_floor_ratio,
        "low_permutation_budget_warning": low_budget_warn,
        "recommended_min_permutations": recommended_min,
        "alpha": _clean_float(alpha_f),
        "raw_p_values": raw_out,
        "p_holm": holm_out,
        "p_bh_fdr": bh_out,
        "n_sig_raw": int(sum(1 for v in raw_vals if v <= alpha_f)),
        "n_sig_holm": int(np.count_nonzero(p_holm_arr <= alpha_f)),
        "n_sig_bh_fdr": int(np.count_nonzero(p_bh_arr <= alpha_f)),
    }


def compute_true_push_from_cand_lp(
    cand_lp_steered: np.ndarray,
    cand_lp_base: np.ndarray,
    src_idx: np.ndarray,
    dst_idx: np.ndarray,
    flip_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute softmax-spillover-free ``TRUE_PUSH`` from candidate log-probabilities.

    For each edge ``e``, subtracts the mean steered-minus-base log-prob shift across all
    non-source, non-destination distractors ``D_e``, cancelling any uniform ``-Delta log Z``
    normalization shift. Returns ``true_push_valid=False`` (with ``None`` for distractor
    aggregates) when any edge has zero distractors (e.g. ``C == 2`` with ``src != dst``).
    """
    lp_st = _validate_finite_real_2d(cand_lp_steered, "cand_lp_steered")
    lp_bs = _validate_finite_real_2d(cand_lp_base, "cand_lp_base")
    if lp_st.shape != lp_bs.shape:
        raise ValueError(
            f"cand_lp_steered and cand_lp_base must have matching shape "
            f"(got {lp_st.shape} vs {lp_bs.shape})."
        )
    n_edges, n_cands = lp_st.shape

    src_arr = np.asarray(src_idx)
    dst_arr = np.asarray(dst_idx)
    for idx_arr, label in ((src_arr, "src_idx"), (dst_arr, "dst_idx")):
        if np.issubdtype(idx_arr.dtype, np.bool_) or not np.issubdtype(
            idx_arr.dtype, np.integer
        ):
            raise ValueError(f"{label} must have integer dtype (got {idx_arr.dtype}).")
        if idx_arr.shape != (n_edges,):
            raise ValueError(
                f"{label} must have shape ({n_edges},) (got {idx_arr.shape})."
            )
        if bool(np.any(idx_arr < 0)) or bool(np.any(idx_arr >= n_cands)):
            raise ValueError(
                f"{label} indices must lie in [0, {n_cands - 1}]."
            )

    f_mask: np.ndarray | None = None
    if flip_mask is not None:
        f_arr = np.asarray(flip_mask)
        if not np.issubdtype(f_arr.dtype, np.bool_):
            raise ValueError(f"flip_mask must have bool dtype (got {f_arr.dtype}).")
        if f_arr.shape != (n_edges,):
            raise ValueError(
                f"flip_mask must have shape ({n_edges},) (got {f_arr.shape})."
            )
        f_mask = f_arr

    delta_lp = lp_st - lp_bs
    edge_rows = np.arange(n_edges, dtype=np.int64)
    delta_lp_dst = delta_lp[edge_rows, dst_arr]
    delta_lp_dst_all = _clean_float(float(np.mean(delta_lp_dst)))

    has_flips = f_mask is not None and bool(np.any(f_mask))
    n_flip_edges = int(np.count_nonzero(f_mask)) if f_mask is not None else 0
    delta_lp_dst_flip = (
        _clean_float(float(np.mean(delta_lp_dst[f_mask]))) if has_flips else 0.0
    )

    dist_mask = np.ones((n_edges, n_cands), dtype=bool)
    dist_mask[edge_rows, src_arr] = False
    dist_mask[edge_rows, dst_arr] = False
    n_dist = np.sum(dist_mask, axis=1)

    if bool(np.any(n_dist < 1)):
        return {
            "true_push_valid": False,
            "n_edges": n_edges,
            "n_flip_edges": n_flip_edges,
            "true_push_all": None,
            "true_push_flip": None,
            "delta_lp_dst_all": delta_lp_dst_all,
            "delta_lp_dst_flip": delta_lp_dst_flip,
            "spillover_all": None,
            "spillover_flip": None,
            "per_edge_true_push": None,
        }

    spill_per_edge = np.sum(np.where(dist_mask, delta_lp, 0.0), axis=1) / n_dist.astype(
        np.float64
    )
    tp_per_edge = delta_lp_dst - spill_per_edge

    true_push_all = _clean_float(float(np.mean(tp_per_edge)))
    spillover_all = _clean_float(float(np.mean(spill_per_edge)))
    true_push_flip = (
        _clean_float(float(np.mean(tp_per_edge[f_mask]))) if has_flips else None
    )
    spillover_flip = (
        _clean_float(float(np.mean(spill_per_edge[f_mask]))) if has_flips else None
    )

    return {
        "true_push_valid": True,
        "n_edges": n_edges,
        "n_flip_edges": n_flip_edges,
        "true_push_all": true_push_all,
        "true_push_flip": true_push_flip,
        "delta_lp_dst_all": delta_lp_dst_all,
        "delta_lp_dst_flip": delta_lp_dst_flip,
        "spillover_all": spillover_all,
        "spillover_flip": spillover_flip,
        "per_edge_true_push": [_clean_float(float(v)) for v in tp_per_edge],
    }


def audit_orthogonal_dof_support(
    k: int,
    n_train_edges_per_action: float,
    *,
    min_support_ratio: float = 1.0,
) -> dict[str, Any]:
    """Compare ``O(k)`` degrees of freedom ``k*(k-1)//2`` against training edges per action."""
    k_i = _validate_int_min(k, "k", min_value=2)
    n_edges_f = _validate_finite_float(
        n_train_edges_per_action, "n_train_edges_per_action", min_value=0.0
    )
    min_ratio = _validate_finite_float(
        min_support_ratio, "min_support_ratio", min_value=0.0, strict_min=True
    )

    dof = k_i * (k_i - 1) // 2
    support_ratio = _clean_float(n_edges_f / float(dof))
    underdetermined = bool(support_ratio < 1.0)
    low_support_warning = bool(support_ratio < min_ratio)

    return {
        "k": k_i,
        "orthogonal_dof": dof,
        "n_train_edges_per_action": n_edges_f,
        "support_ratio": support_ratio,
        "underdetermined": underdetermined,
        "low_support_warning": low_support_warning,
    }


def mc_auroc_power_estimate(
    n_pos: int,
    n_neg: int,
    target_auroc: float,
    *,
    alpha: float = 0.05,
    n_mc: int = 2000,
    seed: int = 0,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Monte Carlo statistical power for Mann-Whitney AUROC under a binormal model.

    Calibrates rejection critical values against the exact Mann-Whitney U null
    distribution when ``n_pos + n_neg <= 40`` and uses the continuity-corrected
    normal approximation when ``n_pos + n_neg > 40``.
    """
    n_pos_i = _validate_int_min(n_pos, "n_pos", min_value=1)
    n_neg_i = _validate_int_min(n_neg, "n_neg", min_value=1)
    target_f = _validate_finite_float(
        target_auroc,
        "target_auroc",
        min_value=0.0,
        max_value=1.0,
        strict_min=True,
        strict_max=True,
    )
    alpha_f = _validate_finite_float(
        alpha, "alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True
    )
    n_mc_i = _validate_int_min(n_mc, "n_mc", min_value=1)
    seed_i = _validate_int_min(seed, "seed", min_value=0)
    if alternative not in ("greater", "less", "two-sided"):
        raise ValueError(
            f"alternative must be 'greater', 'less', or 'two-sided' (got {alternative!r})."
        )

    n_tot = n_pos_i + n_neg_i
    delta_mu = math.sqrt(2.0) * _norm_ppf(target_f)
    rng = np.random.default_rng(seed_i)

    max_u = n_pos_i * n_neg_i
    if n_tot <= 40:
        method = "exact_dp"
        no_tie_ranks = np.arange(1, n_tot + 1, dtype=np.float64)
        pmf = _exact_mw_dp_pmf(no_tie_ranks, n_pos_i)
        total = float(sum(pmf.values()))
        s2_offset = n_pos_i * (n_pos_i + 1)

        sorted_s2 = sorted(pmf.keys())
        s2_to_p_ge: dict[int, float] = {}
        running = 0
        for s2 in reversed(sorted_s2):
            running += pmf[s2]
            s2_to_p_ge[s2] = min(1.0, running / total)

        s2_to_p_le: dict[int, float] = {}
        running = 0
        for s2 in sorted_s2:
            running += pmf[s2]
            s2_to_p_le[s2] = min(1.0, running / total)

        reject_u = np.zeros(max_u + 1, dtype=bool)
        for s2 in sorted_s2:
            u_int = (s2 - s2_offset) // 2
            p_ge = s2_to_p_ge[s2]
            p_le = s2_to_p_le[s2]
            if alternative == "greater":
                p_val = p_ge
            elif alternative == "less":
                p_val = p_le
            else:
                p_val = min(1.0, 2.0 * min(p_ge, p_le))
            reject_u[u_int] = bool(p_val <= alpha_f)
    else:
        method = "normal_approx"
        mu_u = 0.5 * n_pos_i * n_neg_i
        sigma_u = math.sqrt(n_pos_i * n_neg_i * (n_tot + 1.0) / 12.0)

    rejects = 0
    batch_size = max(1, min(n_mc_i, 200_000 // max(n_tot, 1)))
    for start in range(0, n_mc_i, batch_size):
        cur_b = min(batch_size, n_mc_i - start)
        x_neg = rng.normal(0.0, 1.0, size=(cur_b, n_neg_i))
        x_pos = rng.normal(delta_mu, 1.0, size=(cur_b, n_pos_i))
        aucs = _batch_mw_auroc(x_pos, x_neg)
        u_vals = aucs * float(max_u)

        if n_tot <= 40:
            u_rounded = np.rint(u_vals).astype(np.int64)
            exact_int_mask = np.abs(u_vals - u_rounded) < 1e-9
            if bool(np.all(exact_int_mask)):
                rejects += int(np.count_nonzero(reject_u[u_rounded]))
            else:
                for b_idx in range(cur_b):
                    if exact_int_mask[b_idx]:
                        rejects += int(reject_u[u_rounded[b_idx]])
                    else:
                        res = exact_mann_whitney_auroc(
                            x_pos[b_idx], x_neg[b_idx], alternative=alternative
                        )
                        if res["p_value"] <= alpha_f:
                            rejects += 1
        else:
            for u_val in u_vals:
                z_g = (float(u_val) - mu_u - 0.5) / sigma_u
                z_l = (float(u_val) - mu_u + 0.5) / sigma_u
                p_g = _normal_sf_from_z(z_g)
                p_l = _normal_sf_from_z(-z_l)
                if alternative == "greater":
                    p_val = p_g
                elif alternative == "less":
                    p_val = p_l
                else:
                    p_val = min(1.0, 2.0 * min(p_g, p_l))
                if p_val <= alpha_f:
                    rejects += 1

    power = _clean_float(float(rejects) / float(n_mc_i))
    return {
        "n_pos": n_pos_i,
        "n_neg": n_neg_i,
        "target_auroc": _clean_float(target_f),
        "alpha": _clean_float(alpha_f),
        "alternative": alternative,
        "method": method,
        "n_mc": n_mc_i,
        "power": power,
        "underpowered_warning": bool(power < _POWER_TARGET),
    }


def sample_std_unbiased(values: Sequence[float] | np.ndarray) -> float:
    """Unbiased sample standard deviation (``ddof=1``) returning ``0.0`` when ``len < 2``."""
    arr = _validate_finite_real_1d(values, "values", min_len=0)
    if arr.shape[0] < 2:
        return 0.0
    return _clean_float(float(np.std(arr, ddof=1)))
