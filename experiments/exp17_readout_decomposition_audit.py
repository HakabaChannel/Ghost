"""Stage 2 pure-NumPy 2-layer readout decomposition audit (`exp17b x exp17d`, Milestone M1D).

Joins all 48 ``(target_body_id, scenario_id)`` shards across ``exp17b``
(internal ``d75`` linear probe readout and 160-prompt native LLM accuracy) and
``exp17d`` (base-state native accuracy, ``oracle_full`` margin flip / flip acc /
``TRUE_PUSH``, ``self_sheaf`` ``TRUE_PUSH``, and ``cross_arch_transfer`` ``TRUE_PUSH``).

Decomposes the 38/48 ``LOW_READOUT`` shards (``base_native_acc < 0.50``) into:
- ``low_readout_commutative_internal_limit`` (24/48 = 50.00% of total, 63.16% of low_readout):
  internal ``d75`` linear probe also fails (~14.06%), indicating an internal
  state-computation limit rather than a readout bottleneck.
- ``low_readout_noncomm_readout_bottleneck_candidate`` (14/48 = 29.17% of total, 36.84% of low_readout):
  internal ``d75`` linear probe succeeds (~61.38%) while native readout fails
  (~23.66% in exp17b / ~23.44% in exp17d), identifying genuine readout-bottleneck
  candidates.

Hard invariants (INV-1 / Local CPU Isolation):
- ZERO imports of ``torch``, ``transformers``, ``scipy``, ``sklearn``, ``pickle``,
  ``matplotlib``, ``ghost.worlds``, or ``ghost.viz``.
- ZERO bare ``assert`` statements (raises explicit ``ValueError`` / ``FileNotFoundError``).
- Read-only inputs: never modifies ``exp17b`` or ``exp17d`` ``summary.json``.
- Refuses to write under any ``artifacts`` path segment unless
  ``--allow-artifacts-output`` is passed explicitly.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ghost.eval.stats_audit import sample_std_unbiased
from ghost.probe import load_json_strict, save_json_atomic

ANALYSIS_VERSION: str = "exp17_readout_decomposition_v1"
SCHEMA_VERSION: str = "exp17_readout_decomposition_summary_v1"
OUTPUT_FILENAME: str = "readout_decomposition_summary.json"


# ---------------------------------------------------------------------------
# Output Guard & Validation Helpers
# ---------------------------------------------------------------------------


def validate_output_dir(
    output_dir: str | Path,
    *,
    allow_artifacts_output: bool = False,
) -> Path:
    """Reject writing under any ``artifacts`` path segment unless explicitly allowed."""
    out_path = Path(output_dir)
    if (
        any(part.lower() == "artifacts" for part in out_path.parts)
        and not allow_artifacts_output
    ):
        raise ValueError(
            f"Refusing to write outputs under 'artifacts' ({out_path}) without "
            "--allow-artifacts-output. Use a temporary directory or pass "
            "--allow-artifacts-output explicitly."
        )
    return out_path


def _clean_float(value: Any, name: str = "value") -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite real number (got {value!r}).")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r}).")
    return 0.0 if fval == 0.0 else fval


def _all_nested_numbers_finite(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float, np.integer, np.floating)):
        return math.isfinite(float(obj))
    if isinstance(obj, Mapping):
        return all(_all_nested_numbers_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_nested_numbers_finite(v) for v in obj)
    return False


def _bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 17000,
) -> dict[str, Any]:
    """Deterministic percentile bootstrap CI for the sample mean."""
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or int(n_boot) < 1:
        raise ValueError(f"n_boot must be an integer >= 1 (got {n_boot!r}).")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie in (0, 1) (got {alpha!r}).")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError(f"seed must be an integer >= 0 (got {seed!r}).")

    n_boot_i = int(n_boot)
    alpha_f = float(alpha)
    seed_i = int(seed)
    arr = np.asarray([_clean_float(v, "bootstrap_value") for v in values], dtype=np.float64)
    n = int(arr.shape[0])
    if n == 0:
        return {
            "n": 0,
            "point_estimate": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "boot_mean": 0.0,
            "boot_std_ddof1": 0.0,
            "sample_std_ddof1": 0.0,
            "n_boot": n_boot_i,
            "alpha": _clean_float(alpha_f, "alpha"),
            "seed": seed_i,
        }

    point_est = _clean_float(float(np.mean(arr)), "point_estimate")
    std_ddof1 = _clean_float(sample_std_unbiased(arr), "sample_std_ddof1")
    if n == 1:
        return {
            "n": 1,
            "point_estimate": point_est,
            "ci_low": point_est,
            "ci_high": point_est,
            "boot_mean": point_est,
            "boot_std_ddof1": 0.0,
            "sample_std_ddof1": std_ddof1,
            "n_boot": n_boot_i,
            "alpha": _clean_float(alpha_f, "alpha"),
            "seed": seed_i,
        }

    rng = np.random.default_rng(seed_i)
    boot_means = np.empty(n_boot_i, dtype=np.float64)
    batch_size = max(1, min(n_boot_i, 200_000 // max(n, 1)))
    for start in range(0, n_boot_i, batch_size):
        cur_b = min(batch_size, n_boot_i - start)
        idx = rng.integers(0, n, size=(cur_b, n))
        boot_means[start : start + cur_b] = np.mean(arr[idx], axis=1)

    ci_low_raw, ci_high_raw = np.quantile(
        boot_means, [0.5 * alpha_f, 1.0 - 0.5 * alpha_f]
    )
    return {
        "n": n,
        "point_estimate": point_est,
        "ci_low": _clean_float(float(ci_low_raw), "ci_low"),
        "ci_high": _clean_float(float(ci_high_raw), "ci_high"),
        "boot_mean": _clean_float(float(np.mean(boot_means)), "boot_mean"),
        "boot_std_ddof1": _clean_float(
            float(np.std(boot_means, ddof=1)) if n_boot_i >= 2 else 0.0,
            "boot_std_ddof1",
        ),
        "sample_std_ddof1": std_ddof1,
        "n_boot": n_boot_i,
        "alpha": _clean_float(alpha_f, "alpha"),
        "seed": seed_i,
    }


def _mean_and_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    mean_v = _clean_float(float(np.mean(arr)), "mean")
    std_v = _clean_float(sample_std_unbiased(arr), "std_ddof1")
    return mean_v, std_v


def _resolve_algebra_class(
    scenario_id: str,
    exp17b_summary: Mapping[str, Any],
    shard_row: Mapping[str, Any],
) -> str:
    pools = exp17b_summary.get("per_scenario_pool")
    if isinstance(pools, Mapping) and scenario_id in pools:
        entry = pools[scenario_id]
        if isinstance(entry, Mapping):
            alg = entry.get("algebra_class")
            if alg in ("commutative", "noncommutative"):
                return str(alg)
    shard_alg = shard_row.get("algebra_class")
    if shard_alg in ("commutative", "noncommutative"):
        return str(shard_alg)
    if "_comm_" in scenario_id:
        return "commutative"
    if "_noncomm_" in scenario_id:
        return "noncommutative"
    raise ValueError(
        f"Could not resolve algebra_class ('commutative' or 'noncommutative') "
        f"for scenario {scenario_id!r}."
    )


def _summarize_shard_subset(
    rows: Sequence[Mapping[str, Any]],
    *,
    total_shards: int,
    low_readout_total: int,
    body_ids: Sequence[str],
    n_boot: int,
    alpha: float,
    seed: int,
    include_per_body: bool = True,
) -> dict[str, Any]:
    n = len(rows)
    pct_of_total = _clean_float((100.0 * n / float(total_shards)) if total_shards > 0 else 0.0)
    pct_of_low = _clean_float((100.0 * n / float(low_readout_total)) if low_readout_total > 0 else 0.0)

    d75_vals = [float(r["exp17b_d75_ridge_acc"]) for r in rows]
    d50_vals = [float(r["exp17b_d50_ridge_acc"]) for r in rows]
    d0_vals = [float(r["exp17b_d0_ridge_acc"]) for r in rows]
    nat17b_vals = [float(r["exp17b_native_llm_acc"]) for r in rows]
    nat17d_vals = [float(r["exp17d_base_native_acc"]) for r in rows]
    gap17b_vals = [float(r["probe_d75_minus_exp17b_native"]) for r in rows]
    gap17d_vals = [float(r["probe_d75_minus_exp17d_native"]) for r in rows]

    oracle_mf_vals = [float(r["mode_a_oracle_full_margin_flip"]) for r in rows]
    oracle_fa_vals = [float(r["mode_a_oracle_full_flip_acc"]) for r in rows]
    oracle_tp_vals = [float(r["mode_a_oracle_full_true_push"]) for r in rows]
    self_tp_vals = [float(r["mode_a_self_true_push"]) for r in rows]
    xarch_tp_vals = [float(r["mode_a_xarch_true_push"]) for r in rows]

    d75_mean, d75_std = _mean_and_std(d75_vals)
    d50_mean, d50_std = _mean_and_std(d50_vals)
    d0_mean, d0_std = _mean_and_std(d0_vals)
    nat17b_mean, nat17b_std = _mean_and_std(nat17b_vals)
    nat17d_mean, nat17d_std = _mean_and_std(nat17d_vals)

    gap17b_ci = _bootstrap_mean_ci(
        gap17b_vals, n_boot=n_boot, alpha=alpha, seed=seed + 11
    )
    gap17d_ci = _bootstrap_mean_ci(
        gap17d_vals, n_boot=n_boot, alpha=alpha, seed=seed + 29
    )

    oracle_mf_mean, oracle_mf_std = _mean_and_std(oracle_mf_vals)
    oracle_fa_mean, oracle_fa_std = _mean_and_std(oracle_fa_vals)
    oracle_tp_mean, oracle_tp_std = _mean_and_std(oracle_tp_vals)
    self_tp_mean, self_tp_std = _mean_and_std(self_tp_vals)
    xarch_tp_mean, xarch_tp_std = _mean_and_std(xarch_tp_vals)

    out: dict[str, Any] = {
        "n_shards": n,
        "pct_of_total": pct_of_total,
        "pct_of_low_readout": pct_of_low,
        "exp17b_d75_ridge_acc": d75_mean,
        "exp17b_d75_ridge_acc_std_ddof1": d75_std,
        "exp17b_d50_ridge_acc": d50_mean,
        "exp17b_d50_ridge_acc_std_ddof1": d50_std,
        "exp17b_d0_ridge_acc": d0_mean,
        "exp17b_d0_ridge_acc_std_ddof1": d0_std,
        "exp17b_native_llm_acc": nat17b_mean,
        "exp17b_native_llm_acc_std_ddof1": nat17b_std,
        "exp17d_base_native_acc": nat17d_mean,
        "exp17d_base_native_acc_std_ddof1": nat17d_std,
        "probe_d75_minus_exp17b_native_gap": gap17b_ci["point_estimate"],
        "probe_d75_minus_exp17b_native_gap_ci": gap17b_ci,
        "probe_d75_minus_exp17d_native_gap": gap17d_ci["point_estimate"],
        "probe_d75_minus_exp17d_native_gap_ci": gap17d_ci,
        "exp17d_mode_a_oracle_full_margin_flip": oracle_mf_mean,
        "exp17d_mode_a_oracle_full_margin_flip_std_ddof1": oracle_mf_std,
        "exp17d_mode_a_oracle_full_flip_acc": oracle_fa_mean,
        "exp17d_mode_a_oracle_full_flip_acc_std_ddof1": oracle_fa_std,
        "exp17d_mode_a_oracle_full_true_push": oracle_tp_mean,
        "exp17d_mode_a_oracle_full_true_push_std_ddof1": oracle_tp_std,
        "exp17d_mode_a_self_true_push": self_tp_mean,
        "exp17d_mode_a_self_true_push_std_ddof1": self_tp_std,
        "exp17d_mode_a_xarch_true_push": xarch_tp_mean,
        "exp17d_mode_a_xarch_true_push_std_ddof1": xarch_tp_std,
    }

    if include_per_body:
        per_body: dict[str, dict[str, Any]] = {}
        for b_idx, bid in enumerate(body_ids):
            b_rows = [r for r in rows if r["target_body_id"] == bid]
            per_body[bid] = _summarize_shard_subset(
                b_rows,
                total_shards=total_shards,
                low_readout_total=low_readout_total,
                body_ids=body_ids,
                n_boot=n_boot,
                alpha=alpha,
                seed=seed + 1009 * (b_idx + 1),
                include_per_body=False,
            )
        out["per_body"] = per_body

    return out


# ---------------------------------------------------------------------------
# Core Audit Entrypoint
# ---------------------------------------------------------------------------


def run_readout_decomposition_audit(
    exp17b_summary_path: str | Path,
    exp17d_summary_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    allow_artifacts_output: bool = False,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 17000,
    verify_canonical_counts: bool = True,
) -> dict[str, Any]:
    """Run the ``exp17b x exp17d`` 2-layer readout decomposition audit (Milestone M1D)."""
    t0 = time.perf_counter()
    p17b = Path(exp17b_summary_path)
    p17d = Path(exp17d_summary_path)

    out_dir: Path | None = None
    if output_dir is not None:
        out_dir = validate_output_dir(
            output_dir, allow_artifacts_output=bool(allow_artifacts_output)
        )

    summary_17b = load_json_strict(p17b)
    summary_17d = load_json_strict(p17d)

    rs = summary_17d.get("readout_stratification")
    if not isinstance(rs, Mapping):
        raise ValueError("exp17d summary is missing 'readout_stratification'.")
    per_shard_17d = rs.get("per_shard")
    if not isinstance(per_shard_17d, list) or len(per_shard_17d) == 0:
        raise ValueError("exp17d summary is missing a non-empty 'readout_stratification.per_shard' list.")
    threshold = _clean_float(rs.get("threshold", 0.5), "readout_stratification.threshold")

    p1 = summary_17b.get("pillar1_depth_readout")
    if not isinstance(p1, Mapping) or not isinstance(p1.get("per_scenario"), Mapping):
        raise ValueError("exp17b summary is missing 'pillar1_depth_readout.per_scenario'.")
    per_scenario_17b: Mapping[str, Any] = p1["per_scenario"]

    required_17d_fields = (
        "target_body_id",
        "scenario_id",
        "base_native_acc",
        "mode_a_oracle_full_margin_flip",
        "mode_a_oracle_full_flip_acc",
        "mode_a_oracle_full_true_push",
        "mode_a_self_true_push",
        "mode_a_xarch_true_push",
    )

    joined_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for idx, row in enumerate(per_shard_17d):
        if not isinstance(row, Mapping):
            raise ValueError(f"exp17d per_shard[{idx}] must be an object.")
        missing = [k for k in required_17d_fields if k not in row]
        if missing:
            raise ValueError(
                f"exp17d per_shard[{idx}] is missing required M1A fields: {missing}."
            )
        bid = str(row["target_body_id"])
        sid = str(row["scenario_id"])
        key = (bid, sid)
        if key in seen_keys:
            raise ValueError(f"Duplicate shard key {key!r} in exp17d per_shard.")
        seen_keys.add(key)

        if sid not in per_scenario_17b:
            raise ValueError(
                f"Scenario {sid!r} from exp17d per_shard not found in exp17b pillar1_depth_readout.per_scenario."
            )
        sc_17b = per_scenario_17b[sid]
        per_body_17b = sc_17b.get("per_body")
        if not isinstance(per_body_17b, Mapping) or bid not in per_body_17b:
            raise ValueError(
                f"Target body {bid!r} for scenario {sid!r} not found in exp17b pillar1_depth_readout.per_scenario[{sid!r}].per_body."
            )
        body_entry_17b = per_body_17b[bid]
        by_depth_17b = body_entry_17b.get("by_depth")
        if not isinstance(by_depth_17b, Mapping):
            raise ValueError(
                f"Missing 'by_depth' in exp17b for ({bid!r}, {sid!r})."
            )
        for depth_key in ("0", "50", "75"):
            if depth_key not in by_depth_17b or "ridge_acc" not in by_depth_17b[depth_key]:
                raise ValueError(
                    f"Missing depth {depth_key!r} ridge_acc in exp17b for ({bid!r}, {sid!r})."
                )
        if "native_llm_acc" not in body_entry_17b:
            raise ValueError(
                f"Missing 'native_llm_acc' in exp17b for ({bid!r}, {sid!r})."
            )

        alg = _resolve_algebra_class(sid, summary_17b, row)
        d75_acc = _clean_float(by_depth_17b["75"]["ridge_acc"], "d75.ridge_acc")
        d50_acc = _clean_float(by_depth_17b["50"]["ridge_acc"], "d50.ridge_acc")
        d0_acc = _clean_float(by_depth_17b["0"]["ridge_acc"], "d0.ridge_acc")
        nat17b = _clean_float(body_entry_17b["native_llm_acc"], "exp17b.native_llm_acc")
        nat17d = _clean_float(row["base_native_acc"], "exp17d.base_native_acc")

        is_high = bool(nat17d >= threshold)
        if is_high:
            stratum = (
                "high_readout_commutative"
                if alg == "commutative"
                else "high_readout_noncomm"
            )
        else:
            stratum = (
                "low_readout_commutative_internal_limit"
                if alg == "commutative"
                else "low_readout_noncomm_readout_bottleneck_candidate"
            )

        joined_rows.append(
            {
                "target_body_id": bid,
                "scenario_id": sid,
                "algebra_class": alg,
                "is_high_readout": is_high,
                "stratum": stratum,
                "exp17b_d75_ridge_acc": d75_acc,
                "exp17b_d50_ridge_acc": d50_acc,
                "exp17b_d0_ridge_acc": d0_acc,
                "exp17b_native_llm_acc": nat17b,
                "exp17d_base_native_acc": nat17d,
                "probe_d75_minus_exp17b_native": _clean_float(d75_acc - nat17b),
                "probe_d75_minus_exp17d_native": _clean_float(d75_acc - nat17d),
                "mode_a_oracle_full_margin_flip": _clean_float(
                    row["mode_a_oracle_full_margin_flip"], "mode_a_oracle_full_margin_flip"
                ),
                "mode_a_oracle_full_flip_acc": _clean_float(
                    row["mode_a_oracle_full_flip_acc"], "mode_a_oracle_full_flip_acc"
                ),
                "mode_a_oracle_full_true_push": _clean_float(
                    row["mode_a_oracle_full_true_push"], "mode_a_oracle_full_true_push"
                ),
                "mode_a_self_true_push": _clean_float(
                    row["mode_a_self_true_push"], "mode_a_self_true_push"
                ),
                "mode_a_xarch_true_push": _clean_float(
                    row["mode_a_xarch_true_push"], "mode_a_xarch_true_push"
                ),
            }
        )

    joined_rows.sort(key=lambda r: (r["target_body_id"], r["scenario_id"]))
    body_ids = sorted({str(r["target_body_id"]) for r in joined_rows})

    high_rows = [r for r in joined_rows if r["is_high_readout"]]
    low_rows = [r for r in joined_rows if not r["is_high_readout"]]
    low_comm_rows = [r for r in low_rows if r["algebra_class"] == "commutative"]
    low_noncomm_rows = [r for r in low_rows if r["algebra_class"] == "noncommutative"]
    high_comm_rows = [r for r in high_rows if r["algebra_class"] == "commutative"]
    high_noncomm_rows = [r for r in high_rows if r["algebra_class"] == "noncommutative"]
    all_comm_rows = [r for r in joined_rows if r["algebra_class"] == "commutative"]
    all_noncomm_rows = [r for r in joined_rows if r["algebra_class"] == "noncommutative"]

    total_shards = len(joined_rows)
    n_high = len(high_rows)
    n_low = len(low_rows)
    n_low_comm = len(low_comm_rows)
    n_low_noncomm = len(low_noncomm_rows)

    if verify_canonical_counts:
        expected = (
            ("total_shards", total_shards, 48),
            ("high_readout", n_high, 10),
            ("low_readout", n_low, 38),
            ("low_readout_commutative_internal_limit", n_low_comm, 24),
            ("low_readout_noncomm_readout_bottleneck_candidate", n_low_noncomm, 14),
        )
        mismatches = [
            f"{label}={obs} (expected {exp})"
            for label, obs, exp in expected
            if obs != exp
        ]
        if mismatches:
            raise ValueError(
                "Canonical 48-shard readout decomposition counts mismatch: "
                + ", ".join(mismatches)
            )

    strata_inputs: tuple[tuple[str, list[dict[str, Any]], int], ...] = (
        ("all_shards", joined_rows, 0),
        ("high_readout", high_rows, 101),
        ("low_readout", low_rows, 202),
        ("low_readout_commutative_internal_limit", low_comm_rows, 303),
        ("low_readout_noncomm_readout_bottleneck_candidate", low_noncomm_rows, 404),
        ("all_commutative", all_comm_rows, 505),
        ("all_noncommutative", all_noncomm_rows, 606),
    )
    strata: dict[str, dict[str, Any]] = {}
    for s_name, s_rows, s_offset in strata_inputs:
        strata[s_name] = _summarize_shard_subset(
            s_rows,
            total_shards=total_shards,
            low_readout_total=n_low,
            body_ids=body_ids,
            n_boot=n_boot,
            alpha=alpha,
            seed=int(seed) + s_offset,
            include_per_body=True,
        )

    per_body_summary: dict[str, dict[str, Any]] = {}
    for bid in body_ids:
        b_all = [r for r in joined_rows if r["target_body_id"] == bid]
        per_body_summary[bid] = {
            "total_shards": len(b_all),
            "high_readout": strata["high_readout"]["per_body"][bid],
            "low_readout": strata["low_readout"]["per_body"][bid],
            "low_readout_commutative_internal_limit": strata[
                "low_readout_commutative_internal_limit"
            ]["per_body"][bid],
            "low_readout_noncomm_readout_bottleneck_candidate": strata[
                "low_readout_noncomm_readout_bottleneck_candidate"
            ]["per_body"][bid],
            "all_commutative": strata["all_commutative"]["per_body"][bid],
            "all_noncommutative": strata["all_noncommutative"]["per_body"][bid],
        }

    # Independent cross-reference against all primary_state_normal scenarios in exp17b
    pools = summary_17b.get("per_scenario_pool")
    exp17b_bodies = [str(b) for b in summary_17b.get("body_ids", body_ids)]
    exp17b_comm_d75: list[float] = []
    exp17b_comm_nat: list[float] = []
    exp17b_noncomm_d75: list[float] = []
    exp17b_noncomm_nat: list[float] = []
    if isinstance(pools, Mapping):
        for sid, pool_info in sorted(pools.items()):
            if not isinstance(pool_info, Mapping):
                continue
            if pool_info.get("pool") != "primary_state_normal":
                continue
            alg = pool_info.get("algebra_class")
            sc_17b = per_scenario_17b.get(sid, {})
            pb_17b = sc_17b.get("per_body", {}) if isinstance(sc_17b, Mapping) else {}
            for bid in exp17b_bodies:
                b_ent = pb_17b.get(bid)
                if not isinstance(b_ent, Mapping):
                    continue
                d75_val = _clean_float(b_ent["by_depth"]["75"]["ridge_acc"])
                nat_val = _clean_float(b_ent["native_llm_acc"])
                if alg == "commutative":
                    exp17b_comm_d75.append(d75_val)
                    exp17b_comm_nat.append(nat_val)
                elif alg == "noncommutative":
                    exp17b_noncomm_d75.append(d75_val)
                    exp17b_noncomm_nat.append(nat_val)

    exp17b_comm_d75_mean, _ = _mean_and_std(exp17b_comm_d75)
    exp17b_comm_nat_mean, _ = _mean_and_std(exp17b_comm_nat)
    exp17b_noncomm_d75_mean, _ = _mean_and_std(exp17b_noncomm_d75)
    exp17b_noncomm_nat_mean, _ = _mean_and_std(exp17b_noncomm_nat)

    counts = {
        "total_shards": total_shards,
        "high_readout": n_high,
        "high_readout_pct_of_total": _clean_float(100.0 * n_high / float(total_shards)),
        "low_readout": n_low,
        "low_readout_pct_of_total": _clean_float(100.0 * n_low / float(total_shards)),
        "low_readout_commutative_internal_limit": n_low_comm,
        "low_readout_commutative_pct_of_total": _clean_float(
            100.0 * n_low_comm / float(total_shards)
        ),
        "low_readout_commutative_pct_of_low_readout": _clean_float(
            (100.0 * n_low_comm / float(n_low)) if n_low > 0 else 0.0
        ),
        "low_readout_noncomm_readout_bottleneck_candidate": n_low_noncomm,
        "low_readout_noncomm_pct_of_total": _clean_float(
            100.0 * n_low_noncomm / float(total_shards)
        ),
        "low_readout_noncomm_pct_of_low_readout": _clean_float(
            (100.0 * n_low_noncomm / float(n_low)) if n_low > 0 else 0.0
        ),
        "high_readout_commutative": len(high_comm_rows),
        "high_readout_noncomm": len(high_noncomm_rows),
        "all_commutative": len(all_comm_rows),
        "all_noncommutative": len(all_noncomm_rows),
    }

    result: dict[str, Any] = {
        "analysis_version": ANALYSIS_VERSION,
        "schema_version": SCHEMA_VERSION,
        "inputs": {
            "exp17b_summary_path": str(p17b),
            "exp17d_summary_path": str(p17d),
            "exp17b_analysis_version": str(summary_17b.get("analysis_version", "unknown")),
            "exp17d_analysis_version": str(summary_17d.get("analysis_version", "unknown")),
        },
        "threshold": threshold,
        "body_ids": body_ids,
        "counts": counts,
        "strata": strata,
        "per_body_summary": per_body_summary,
        "exp17b_reference_means": {
            "all_commutative": {
                "n_shards": len(exp17b_comm_d75),
                "d75_ridge_acc": exp17b_comm_d75_mean,
                "native_llm_acc": exp17b_comm_nat_mean,
                "probe_d75_minus_native_gap": _clean_float(
                    exp17b_comm_d75_mean - exp17b_comm_nat_mean
                ),
            },
            "all_noncommutative": {
                "n_shards": len(exp17b_noncomm_d75),
                "d75_ridge_acc": exp17b_noncomm_d75_mean,
                "native_llm_acc": exp17b_noncomm_nat_mean,
                "probe_d75_minus_native_gap": _clean_float(
                    exp17b_noncomm_d75_mean - exp17b_noncomm_nat_mean
                ),
            },
        },
        "per_shard": joined_rows,
        "runtime_sec": _clean_float(time.perf_counter() - t0, "runtime_sec"),
        "all_metrics_finite": True,
    }

    if not _all_nested_numbers_finite(result):
        raise ValueError("Non-finite numeric value detected in readout decomposition summary.")

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_json_atomic(out_dir / OUTPUT_FILENAME, result)

    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 2 pure-NumPy 2-layer readout decomposition audit "
            "(exp17b x exp17d, Milestone M1D)."
        )
    )
    parser.add_argument(
        "--exp17b-summary",
        type=Path,
        default=Path("artifacts/exp17b_ghost_projection_pilot/summary.json"),
        help="Read-only path to exp17b summary.json.",
    )
    parser.add_argument(
        "--exp17d-summary",
        type=Path,
        default=Path("artifacts/exp17d_sheaf_steer/summary.json"),
        help="Read-only path to exp17d summary.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory in which to write readout_decomposition_summary.json.",
    )
    parser.add_argument(
        "--allow-artifacts-output",
        action="store_true",
        help="Explicitly allow writing outputs under an 'artifacts' path segment.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=10000,
        help="Bootstrap replicates for probe-minus-native 95%% CIs (default: 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=17000,
        help="Deterministic bootstrap RNG seed (default: 17000).",
    )
    parser.add_argument(
        "--no-verify-canonical-counts",
        action="store_true",
        help="Disable strict 48/10/38/24/14 canonical shard count assertion (for synthetic runs).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``exp17_readout_decomposition_audit``."""
    args = build_arg_parser().parse_args(argv)
    summary = run_readout_decomposition_audit(
        args.exp17b_summary,
        args.exp17d_summary,
        output_dir=args.output_dir,
        allow_artifacts_output=bool(args.allow_artifacts_output),
        n_boot=int(args.n_boot),
        seed=int(args.seed),
        verify_canonical_counts=not bool(args.no_verify_canonical_counts),
    )
    counts = summary["counts"]
    lo_c = summary["strata"]["low_readout_commutative_internal_limit"]
    lo_n = summary["strata"]["low_readout_noncomm_readout_bottleneck_candidate"]
    print(
        f"[exp17_m1d] total={counts['total_shards']} high={counts['high_readout']} "
        f"low={counts['low_readout']} (comm_limit={counts['low_readout_commutative_internal_limit']}, "
        f"noncomm_bottleneck={counts['low_readout_noncomm_readout_bottleneck_candidate']}) | "
        f"comm_d75={lo_c['exp17b_d75_ridge_acc']:.4f} vs nat17b={lo_c['exp17b_native_llm_acc']:.4f} | "
        f"noncomm_d75={lo_n['exp17b_d75_ridge_acc']:.4f} vs nat17b={lo_n['exp17b_native_llm_acc']:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
