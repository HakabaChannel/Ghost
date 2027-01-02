"""Domain-agnostic pure-NumPy active cross-architecture orthogonal sheaf steering engine (exp17d).

Builds leakage-free CV steering plans, computes candidate log-prob / margin-flip /
fluency metrics, aggregates Stage 1 steering shards across bodies and scenarios,
and evaluates pre-registered decision gates ``E17D-G1..G5``.

Modes supported:
- Mode A (1-step causal state steering on base prompts ``p_base(u0) -> y(u1)``)
  with strict subspace-only perturbation ``||(I - V_k V_k^T) delta_h||_F == 0``,
  alpha sweep, and ``alt_stalk_dim`` OFAT ablation.
- Mode A 2-Step Bonus (zero-shot composed operator ``Q_b Q_a`` on
  ``non_returning_2step`` paths ``u0 -> u1 -> u2``, ``u2 != u0``).
- Mode B (live action-prompt repair on ``p_act(u0, a) -> y(u1)``) comparing
  Formula B2 (train-only lexical offset removal + stalk substitution) against
  ``mean_shift_only`` and Formula B1 (stalk-only OFAT ablation).

INV-1 Strict Layer Isolation:
Only Python standard library, ``numpy``, ``ghost.core``, ``ghost.eval``,
``ghost.genesis``, and ``ghost.probe`` are imported here.
ZERO bare ``assert`` statements; ZERO hardcoded model IDs, scenario IDs,
embedding dimensions, or run numbers.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ghost.core.sheaf import (
    conjugate_sheaf_operators,
    fit_action_sheaf_operators,
    fit_orthogonal_gauge,
)
from ghost.core.types import EmbeddingBundle
from ghost.eval.stats_audit import (
    compute_true_push_from_cand_lp,
    leave_one_out_sensitivity,
    sample_std_unbiased,
)
from ghost.probe.projection import (
    POOL_NAMES,
    build_cv_folds,
    classify_scenario_pool,
)
from ghost.probe.scenarios import ScenarioSpec
from ghost.probe.sheaf_transfer import extract_state_to_state_graph

SHEAF_STEER_ANALYSIS_VERSION: str = "exp17d_sheaf_steer_v1"
SHEAF_STEER_SHARD_SCHEMA_VERSION: str = "exp17d_steer_shard_v1"
SHEAF_STEER_MANIFEST_SCHEMA_VERSION: str = "exp17d_steer_manifest_v1"
SHEAF_STEER_SUMMARY_SCHEMA_VERSION: str = "exp17d_sheaf_steer_summary_v1"

_EPS: float = 1e-12
_SCALE_EPS: float = 1e-15


# ---------------------------------------------------------------------------
# Strict Validation & Numerical Helpers (Zero Bare Asserts)
# ---------------------------------------------------------------------------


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
    strict_pos: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite real number (got {value!r}).")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r}).")
    if strict_pos and fval <= 0.0:
        raise ValueError(f"{name} must be > 0.0 (got {fval}).")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {fval}).")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {fval}).")
    return fval


def _validate_float_tuple(
    values: Any,
    name: str,
    *,
    min_value: float | None = None,
) -> tuple[float, ...]:
    if (
        isinstance(values, (str, bytes))
        or not isinstance(values, Sequence)
        or len(values) == 0
    ):
        raise ValueError(f"{name} must be a non-empty sequence of finite real numbers.")
    return tuple(
        _validate_finite_float(v, f"{name}[{idx}]", min_value=min_value)
        for idx, v in enumerate(values)
    )


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return False
    return math.isfinite(float(value))


def _safe_mean(values: Sequence[float]) -> float:
    if len(values) == 0:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Cannot average non-finite values.")
    return float(np.mean(arr))


def alpha_to_tag(alpha: float) -> str:
    """Format a finite alpha scalar into a safe, deterministic tensor-key tag (e.g. ``1p0``)."""
    val = _validate_finite_float(alpha, "alpha", min_value=0.0)
    if abs(val) <= 1e-12:
        val = 0.0
    text = f"{val:.6g}"
    if "." not in text and "e" not in text and "E" not in text:
        text = f"{text}.0"
    return text.replace(".", "p").replace("-", "m")


def _extract_embedding_array(
    raw: Any,
    *,
    expected_n: int,
    anchor_ids: np.ndarray,
    label: str,
) -> np.ndarray:
    if isinstance(raw, EmbeddingBundle):
        if raw.anchor_ids.shape != anchor_ids.shape or not np.array_equal(
            raw.anchor_ids, anchor_ids
        ):
            raise ValueError(f"Anchor ID mismatch in EmbeddingBundle for {label}.")
        arr = np.asarray(raw.embeddings, dtype=np.float64)
    else:
        if isinstance(raw, (str, bytes, bytearray, bool)):
            raise ValueError(f"{label} must be a 2D numeric array or EmbeddingBundle.")
        arr_raw = np.asarray(raw)
        if np.issubdtype(arr_raw.dtype, np.bool_) or not (
            np.issubdtype(arr_raw.dtype, np.integer)
            or np.issubdtype(arr_raw.dtype, np.floating)
        ):
            raise ValueError(
                f"{label} must have real numeric dtype (got {arr_raw.dtype})."
            )
        arr = np.asarray(arr_raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != expected_n or arr.shape[1] < 1:
        raise ValueError(
            f"{label} must have shape ({expected_n}, D >= 1), got {arr.shape}."
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{label} contains non-finite values (NaN or Inf).")
    return arr


def _lookup_depth_array(
    depth_map: Mapping[float, Any],
    depth_pct: float,
    *,
    expected_n: int,
    anchor_ids: np.ndarray,
    label: str,
) -> np.ndarray:
    if not isinstance(depth_map, Mapping) or len(depth_map) == 0:
        raise ValueError(f"{label} must be a non-empty depth_pct -> array mapping.")
    for k_raw, val in depth_map.items():
        if math.isclose(float(k_raw), float(depth_pct), rel_tol=0.0, abs_tol=1e-6):
            return _extract_embedding_array(
                val,
                expected_n=expected_n,
                anchor_ids=anchor_ids,
                label=f"{label}[d={depth_pct:g}]",
            )
    raise ValueError(
        f"Depth {depth_pct:g} not found in {label} (available: {sorted(float(k) for k in depth_map.keys())})."
    )


def _fit_train_svd_right_basis(
    x_train_centered: np.ndarray,
    stalk_dim: int,
) -> np.ndarray:
    """Fit deterministic sign-fixed economy SVD right singular vectors on train fold only.

    Strictly scale-invariant via single-scalar normalization prior to SVD.
    """
    dim = int(x_train_centered.shape[1])
    scale = float(np.max(np.abs(x_train_centered)))
    if not math.isfinite(scale) or scale <= _SCALE_EPS:
        return np.zeros((dim, 0), dtype=np.float64)

    _, _, vt = np.linalg.svd(x_train_centered / scale, full_matrices=False)
    r_eff = min(int(stalk_dim), int(vt.shape[0]))
    vt_r = vt[:r_eff].copy()
    max_cols = np.argmax(np.abs(vt_r), axis=1)
    pivots = vt_r[np.arange(r_eff), max_cols]
    signs = np.where(pivots < 0.0, -1.0, 1.0)
    vt_r *= signs[:, None]
    return vt_r.T.astype(np.float64, copy=False)


def _project_to_stalk_coords(
    x_centered: np.ndarray,
    v_basis: np.ndarray,
    stalk_dim: int,
) -> np.ndarray:
    out = np.zeros((x_centered.shape[0], stalk_dim), dtype=np.float64)
    r_eff = int(v_basis.shape[1])
    if r_eff > 0:
        out[:, :r_eff] = x_centered @ v_basis
    return out


def _lift_stalk_delta(
    delta_z: np.ndarray,
    v_basis: np.ndarray,
) -> np.ndarray:
    """Lift a stalk delta ``(k,)`` strictly into ``span(V_basis)`` of ambient ``R^D``."""
    dim = int(v_basis.shape[0])
    r_eff = int(v_basis.shape[1])
    if r_eff == 0:
        return np.zeros((dim,), dtype=np.float64)
    return (delta_z[:r_eff] @ v_basis.T).astype(np.float64, copy=False)


def _sample_single_derangement(
    n_actions: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Deterministically sample one fixed-point-free permutation of ``range(n_actions)``."""
    if n_actions < 2:
        return np.arange(n_actions, dtype=np.int64)
    if n_actions <= 6:
        derangs = [
            np.asarray(perm, dtype=np.int64)
            for perm in itertools.permutations(range(n_actions))
            if all(perm[i] != i for i in range(n_actions))
        ]
        return derangs[int(rng.integers(0, len(derangs)))]

    identity = np.arange(n_actions, dtype=np.int64)
    for _ in range(128):
        cand = rng.permutation(n_actions).astype(np.int64)
        if bool(np.all(cand != identity)):
            return cand
    shift = int(rng.integers(1, n_actions))
    return np.roll(identity, shift)


def _sample_non_identity_permutation(
    n_items: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Deterministically sample a non-identity permutation of ``range(n_items)``."""
    identity = np.arange(n_items, dtype=np.int64)
    if n_items < 2:
        return identity
    for _ in range(64):
        perm = rng.permutation(n_items).astype(np.int64)
        if not bool(np.array_equal(perm, identity)):
            return perm
    return np.roll(identity, 1)


def _sample_norm_matched_vector(
    dim: int,
    target_norm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample a deterministic vector in ``R^dim`` with exact L2 norm ``target_norm``."""
    if dim <= 0 or target_norm <= 0.0:
        return np.zeros((max(dim, 0),), dtype=np.float64)
    for _ in range(32):
        vec = rng.standard_normal(dim).astype(np.float64)
        nrm = float(np.linalg.norm(vec))
        if math.isfinite(nrm) and nrm > _SCALE_EPS:
            return (vec / nrm) * float(target_norm)
    fallback = np.zeros((dim,), dtype=np.float64)
    fallback[0] = float(target_norm)
    return fallback


def _classify_donor_pair_direction(
    donor_body_id: str,
    target_body_id: str,
    body_families: Mapping[str, str] | None,
) -> dict[str, str]:
    if (
        body_families is not None
        and donor_body_id in body_families
        and target_body_id in body_families
    ):
        src_fam = str(body_families[donor_body_id]).strip().lower()
        dst_fam = str(body_families[target_body_id]).strip().lower()
        if src_fam and dst_fam:
            pair_type = "same_family" if src_fam == dst_fam else "cross_family"
            return {
                "pair_type": pair_type,
                "direction": f"{src_fam}_to_{dst_fam}",
                "source_family": src_fam,
                "target_family": dst_fam,
            }
    return {
        "pair_type": "unknown",
        "direction": "unknown",
        "source_family": "unknown",
        "target_family": "unknown",
    }


def _average_rank_1d(values: np.ndarray) -> np.ndarray:
    """Compute average ranks (1-based) with exact tie averaging for Spearman correlation."""
    n = int(values.shape[0])
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * float(i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _safe_pearson_and_spearman(
    xs: Sequence[float],
    ys: Sequence[float],
) -> dict[str, float | int]:
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have equal length.")
    n = len(xs)
    if n < 3:
        return {"n": int(n), "pearson": 0.0, "spearman": 0.0}
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if not bool(np.all(np.isfinite(x))) or not bool(np.all(np.isfinite(y))):
        raise ValueError("Correlation inputs must be finite.")

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        ac = a - float(np.mean(a))
        bc = b - float(np.mean(b))
        na = float(np.linalg.norm(ac))
        nb = float(np.linalg.norm(bc))
        if na <= _EPS or nb <= _EPS:
            return 0.0
        return float(np.clip(float(np.dot(ac, bc)) / (na * nb), -1.0, 1.0))

    return {
        "n": int(n),
        "pearson": _corr(x, y),
        "spearman": _corr(_average_rank_1d(x), _average_rank_1d(y)),
    }


def _all_nested_numbers_finite(obj: Any) -> bool:
    if obj is None or isinstance(obj, (str, bool)):
        return True
    if isinstance(obj, (int, float, np.integer, np.floating)):
        return math.isfinite(float(obj))
    if isinstance(obj, Mapping):
        return all(_all_nested_numbers_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_nested_numbers_finite(v) for v in obj)
    if isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.floating):
            return bool(np.all(np.isfinite(obj)))
        return True
    return True


# ---------------------------------------------------------------------------
# 1. Frozen Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SheafSteerConfig:
    """Frozen configuration and pre-registered gate thresholds for exp17d."""

    analysis_depth_pct: float = 75.0
    layer0_depth_pct: float = 0.0
    stalk_dim: int = 8
    alt_stalk_dim: int = 16
    n_cv_folds: int = 4
    alpha_grid: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0)
    primary_alpha: float = 1.0
    include_two_step: bool = True
    seed: int = 0
    min_class_count_threshold: int = 2
    high_base_readout_threshold: float = 0.50
    gate_max_entropy_shift: float = 1.5
    gate_max_hook_logit_diff_bf16: float = 1e-2
    gate_max_hook_logit_diff_fp32: float = 1e-4
    gate_min_shard_cosine: float = 0.999

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "analysis_depth_pct",
            _validate_finite_float(
                self.analysis_depth_pct,
                "analysis_depth_pct",
                min_value=0.0,
                max_value=100.0,
            ),
        )
        object.__setattr__(
            self,
            "layer0_depth_pct",
            _validate_finite_float(
                self.layer0_depth_pct,
                "layer0_depth_pct",
                min_value=0.0,
                max_value=100.0,
            ),
        )
        object.__setattr__(
            self,
            "stalk_dim",
            _validate_int_min(self.stalk_dim, "stalk_dim", min_value=2),
        )
        object.__setattr__(
            self,
            "alt_stalk_dim",
            _validate_int_min(self.alt_stalk_dim, "alt_stalk_dim", min_value=2),
        )
        object.__setattr__(
            self,
            "n_cv_folds",
            _validate_int_min(self.n_cv_folds, "n_cv_folds", min_value=2),
        )
        grid = _validate_float_tuple(
            self.alpha_grid, "alpha_grid", min_value=0.0
        )
        p_alpha = _validate_finite_float(
            self.primary_alpha, "primary_alpha", strict_pos=True
        )
        if not any(math.isclose(v, 0.0, rel_tol=0.0, abs_tol=1e-12) for v in grid):
            raise ValueError("alpha_grid must contain 0.0.")
        if not any(math.isclose(v, p_alpha, rel_tol=1e-9, abs_tol=1e-12) for v in grid):
            raise ValueError(
                f"alpha_grid must contain primary_alpha ({p_alpha})."
            )
        object.__setattr__(self, "alpha_grid", grid)
        object.__setattr__(self, "primary_alpha", p_alpha)

        if not isinstance(self.include_two_step, bool):
            raise ValueError("include_two_step must be a bool.")
        object.__setattr__(
            self, "seed", _validate_int_min(self.seed, "seed", min_value=0)
        )
        object.__setattr__(
            self,
            "min_class_count_threshold",
            _validate_int_min(
                self.min_class_count_threshold,
                "min_class_count_threshold",
                min_value=1,
            ),
        )
        object.__setattr__(
            self,
            "high_base_readout_threshold",
            _validate_finite_float(
                self.high_base_readout_threshold,
                "high_base_readout_threshold",
                min_value=0.0,
                max_value=1.0,
            ),
        )
        object.__setattr__(
            self,
            "gate_max_entropy_shift",
            _validate_finite_float(
                self.gate_max_entropy_shift,
                "gate_max_entropy_shift",
                strict_pos=True,
            ),
        )
        object.__setattr__(
            self,
            "gate_max_hook_logit_diff_bf16",
            _validate_finite_float(
                self.gate_max_hook_logit_diff_bf16,
                "gate_max_hook_logit_diff_bf16",
                strict_pos=True,
            ),
        )
        object.__setattr__(
            self,
            "gate_max_hook_logit_diff_fp32",
            _validate_finite_float(
                self.gate_max_hook_logit_diff_fp32,
                "gate_max_hook_logit_diff_fp32",
                strict_pos=True,
            ),
        )
        object.__setattr__(
            self,
            "gate_min_shard_cosine",
            _validate_finite_float(
                self.gate_min_shard_cosine,
                "gate_min_shard_cosine",
                min_value=-1.0,
                max_value=1.0,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_depth_pct": float(self.analysis_depth_pct),
            "layer0_depth_pct": float(self.layer0_depth_pct),
            "stalk_dim": int(self.stalk_dim),
            "alt_stalk_dim": int(self.alt_stalk_dim),
            "n_cv_folds": int(self.n_cv_folds),
            "alpha_grid": [float(v) for v in self.alpha_grid],
            "primary_alpha": float(self.primary_alpha),
            "include_two_step": bool(self.include_two_step),
            "seed": int(self.seed),
            "min_class_count_threshold": int(self.min_class_count_threshold),
            "high_base_readout_threshold": float(self.high_base_readout_threshold),
            "gate_max_entropy_shift": float(self.gate_max_entropy_shift),
            "gate_max_hook_logit_diff_bf16": float(self.gate_max_hook_logit_diff_bf16),
            "gate_max_hook_logit_diff_fp32": float(self.gate_max_hook_logit_diff_fp32),
            "gate_min_shard_cosine": float(self.gate_min_shard_cosine),
        }


# ---------------------------------------------------------------------------
# 2. Leakage-Free Steering Plan Builder
# ---------------------------------------------------------------------------


def _fit_body_fold_basis_and_operators(
    x_raw: np.ndarray,
    tr_base: np.ndarray,
    tr_src_anchors: np.ndarray,
    tr_dst_anchors: np.ndarray,
    tr_actions: np.ndarray,
    n_actions: int,
    stalk_dim: int,
) -> dict[str, Any]:
    mu_tr = np.mean(x_raw[tr_base], axis=0, keepdims=True)
    v_basis = _fit_train_svd_right_basis(x_raw[tr_base] - mu_tr, stalk_dim)
    z_all = _project_to_stalk_coords(x_raw - mu_tr, v_basis, stalk_dim)

    if tr_src_anchors.size > 0:
        fit = fit_action_sheaf_operators(
            z_all[tr_src_anchors],
            z_all[tr_dst_anchors],
            tr_actions,
            n_actions,
            action_center=False,
        )
    else:
        fit = fit_action_sheaf_operators(
            np.zeros((0, stalk_dim), dtype=np.float64),
            np.zeros((0, stalk_dim), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
            n_actions,
            action_center=False,
        )

    return {
        "mu_tr": mu_tr[0],
        "v_basis": v_basis,
        "z_all": z_all,
        "operators": fit["operators"],
        "edge_coverage": float(fit["edge_coverage"]),
        "min_edges_per_action": int(fit["min_edges_per_action"]),
    }


def build_scenario_steering_plan(
    scenario: ScenarioSpec,
    activations_by_body: Mapping[str, Mapping[float, np.ndarray]],
    target_body_id: str,
    donor_body_ids: Sequence[str],
    *,
    body_families: Mapping[str, str] | None = None,
    config: SheafSteerConfig | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Construct zero-leakage CV steering delta vectors for Mode A (1-step & 2-step) and Mode B.

    Every steering delta for an edge starting at base anchor ``u0`` is fit
    exclusively on ``train_f`` of the unique CV fold ``f`` where ``u0 in test_f``.
    """
    if not isinstance(scenario, ScenarioSpec):
        raise ValueError("scenario must be a ScenarioSpec instance.")
    if not isinstance(activations_by_body, Mapping) or len(activations_by_body) < 2:
        raise ValueError("activations_by_body must contain at least 2 bodies.")
    if not isinstance(target_body_id, str) or target_body_id not in activations_by_body:
        raise ValueError(
            f"target_body_id {target_body_id!r} not found in activations_by_body."
        )
    if (
        isinstance(donor_body_ids, (str, bytes))
        or not isinstance(donor_body_ids, Sequence)
        or len(donor_body_ids) < 1
    ):
        raise ValueError("donor_body_ids must be a non-empty sequence of body IDs.")

    donors = tuple(str(d) for d in donor_body_ids)
    if len(set(donors)) != len(donors):
        raise ValueError("donor_body_ids must not contain duplicates.")
    for d in donors:
        if d == target_body_id:
            raise ValueError(
                f"donor_body_ids must exclude target_body_id ({target_body_id!r})."
            )
        if d not in activations_by_body:
            raise ValueError(f"Donor body {d!r} not found in activations_by_body.")

    if not scenario.is_state_tracking or scenario.action_labels is None:
        raise ValueError(
            f"Scenario {scenario.scenario_id!r} must be a state-tracking scenario with action_labels."
        )

    cfg = SheafSteerConfig() if config is None else config
    if not isinstance(cfg, SheafSteerConfig):
        raise ValueError("config must be a SheafSteerConfig instance or None.")
    run_seed = cfg.seed if seed is None else _validate_int_min(seed, "seed", min_value=0)

    n_anchors = scenario.n_anchors
    n_actions = len(scenario.action_labels)
    k_main = int(cfg.stalk_dim)
    k_alt = int(cfg.alt_stalk_dim)

    # Extract target and donor arrays at analysis depth and layer-0 depth.
    x_tgt_d75 = _lookup_depth_array(
        activations_by_body[target_body_id],
        cfg.analysis_depth_pct,
        expected_n=n_anchors,
        anchor_ids=scenario.anchor_ids,
        label=target_body_id,
    )
    dim_b = int(x_tgt_d75.shape[1])

    x_donor_d75: dict[str, np.ndarray] = {}
    x_donor_d0: dict[str, np.ndarray] = {}
    for donor_id in donors:
        x_donor_d75[donor_id] = _lookup_depth_array(
            activations_by_body[donor_id],
            cfg.analysis_depth_pct,
            expected_n=n_anchors,
            anchor_ids=scenario.anchor_ids,
            label=donor_id,
        )
        x_donor_d0[donor_id] = _lookup_depth_array(
            activations_by_body[donor_id],
            cfg.layer0_depth_pct,
            expected_n=n_anchors,
            anchor_ids=scenario.anchor_ids,
            label=donor_id,
        )

    # Extract s2s graph and strict GroupKFold splits.
    s2s_graph = extract_state_to_state_graph(scenario)
    base_anchors = s2s_graph["base_anchor_indices"]
    s2s_edges = s2s_graph["s2s_edges"]
    two_step_paths = (
        s2s_graph["two_step_non_returning"]
        if cfg.include_two_step
        else np.zeros((0, 5), dtype=np.int64)
    )
    n_edges = int(s2s_edges.shape[0])
    n_two_step = int(two_step_paths.shape[0])
    if n_edges < 1:
        raise ValueError(
            f"Scenario {scenario.scenario_id!r} has 0 state-to-state (s2s) edges."
        )

    folds, max_overlap = build_cv_folds(
        scenario, n_folds=cfg.n_cv_folds, seed=run_seed
    )

    # Map every base anchor u0 to its unique test fold.
    fold_of_base: dict[int, int] = {}
    for f_idx, (_tr_idx, te_idx) in enumerate(folds):
        te_set = set(te_idx.tolist())
        for u in base_anchors.tolist():
            if int(u) in te_set:
                if int(u) in fold_of_base:
                    raise ValueError(
                        f"Base anchor {u} appears in multiple test folds in {scenario.scenario_id!r}."
                    )
                fold_of_base[int(u)] = f_idx

    if len(fold_of_base) != int(base_anchors.shape[0]):
        raise ValueError(
            f"Not all base anchors were assigned to a test fold in {scenario.scenario_id!r}."
        )

    # Fit per-fold models strictly on train_f.
    fold_models: list[dict[str, Any]] = []
    min_train_edge_cov = 1.0
    v_basis_k_by_fold: list[np.ndarray] = []
    v_basis_k16_by_fold: list[np.ndarray] = []

    for f_idx, (tr_idx, _te_idx) in enumerate(folds):
        tr_set = set(tr_idx.tolist())
        tr_base = np.asarray(
            [int(u) for u in base_anchors.tolist() if int(u) in tr_set],
            dtype=np.int64,
        )
        if tr_base.size < 2:
            raise ValueError(
                f"Fold {f_idx} of {scenario.scenario_id!r} has fewer than 2 train base states."
            )

        tr_src_list: list[int] = []
        tr_act_list: list[int] = []
        tr_dst_list: list[int] = []
        for row_i in range(n_edges):
            u0 = int(s2s_edges[row_i, 0])
            act = int(s2s_edges[row_i, 1])
            u1 = int(s2s_edges[row_i, 2])
            if u0 in tr_set and u1 in tr_set:
                tr_src_list.append(u0)
                tr_act_list.append(act)
                tr_dst_list.append(u1)

        tr_src_arr = np.asarray(tr_src_list, dtype=np.int64)
        tr_act_arr = np.asarray(tr_act_list, dtype=np.int64)
        tr_dst_arr = np.asarray(tr_dst_list, dtype=np.int64)

        tgt_main = _fit_body_fold_basis_and_operators(
            x_tgt_d75,
            tr_base,
            tr_src_arr,
            tr_dst_arr,
            tr_act_arr,
            n_actions,
            k_main,
        )
        tgt_alt = _fit_body_fold_basis_and_operators(
            x_tgt_d75,
            tr_base,
            tr_src_arr,
            tr_dst_arr,
            tr_act_arr,
            n_actions,
            k_alt,
        )
        if tgt_main["edge_coverage"] < min_train_edge_cov:
            min_train_edge_cov = float(tgt_main["edge_coverage"])

        v_basis_k_by_fold.append(tgt_main["v_basis"])
        v_basis_k16_by_fold.append(tgt_alt["v_basis"])

        # Train-only per-action prompt means on target d75 at {u + 1 + a : u in tr_base}.
        mu_act_tr = np.zeros((n_actions, dim_b), dtype=np.float64)
        for a_idx in range(n_actions):
            act_anchors = tr_base + 1 + a_idx
            if bool(np.any(act_anchors < 0)) or bool(np.any(act_anchors >= n_anchors)):
                raise ValueError(
                    f"Action anchor index out of range in {scenario.scenario_id!r}."
                )
            for aa in act_anchors.tolist():
                if scenario.prompts[int(aa)].action_idx != a_idx:
                    raise ValueError(
                        f"Prompt[{aa}].action_idx ({scenario.prompts[int(aa)].action_idx}) "
                        f"!= expected {a_idx} in {scenario.scenario_id!r}."
                    )
            mu_act_tr[a_idx] = np.mean(x_tgt_d75[act_anchors], axis=0)

        # Deterministic fixed-point-free derangement for rewired_action_null.
        fold_rng = np.random.default_rng(run_seed * 100003 + f_idx * 997 + 17)
        derang_pi = _sample_single_derangement(n_actions, fold_rng)

        # Per-donor conjugated operators & symmetric donor controls.
        donor_ops: dict[str, dict[str, np.ndarray]] = {}
        z_tgt_tr_main = tgt_main["z_all"][tr_base]
        z_tgt_tr_alt = tgt_alt["z_all"][tr_base]

        for d_idx, donor_id in enumerate(donors):
            don_main = _fit_body_fold_basis_and_operators(
                x_donor_d75[donor_id],
                tr_base,
                tr_src_arr,
                tr_dst_arr,
                tr_act_arr,
                n_actions,
                k_main,
            )
            don_alt = _fit_body_fold_basis_and_operators(
                x_donor_d75[donor_id],
                tr_base,
                tr_src_arr,
                tr_dst_arr,
                tr_act_arr,
                n_actions,
                k_alt,
            )
            don_d0 = _fit_body_fold_basis_and_operators(
                x_donor_d0[donor_id],
                tr_base,
                tr_src_arr,
                tr_dst_arr,
                tr_act_arr,
                n_actions,
                k_main,
            )

            z_don_tr_main = don_main["z_all"][tr_base]
            z_don_tr_alt = don_alt["z_all"][tr_base]
            z_don_tr_d0 = don_d0["z_all"][tr_base]

            r_ab_main = fit_orthogonal_gauge(z_don_tr_main, z_tgt_tr_main)
            q_hat_main = conjugate_sheaf_operators(don_main["operators"], r_ab_main)

            r_ab_alt = fit_orthogonal_gauge(z_don_tr_alt, z_tgt_tr_alt)
            q_hat_alt = conjugate_sheaf_operators(don_alt["operators"], r_ab_alt)

            shuf_rng = np.random.default_rng(
                run_seed * 100003 + f_idx * 997 + d_idx * 131 + 53
            )
            perm_local = _sample_non_identity_permutation(int(tr_base.shape[0]), shuf_rng)
            r_shuf = fit_orthogonal_gauge(z_don_tr_main[perm_local], z_tgt_tr_main)
            q_shuf = conjugate_sheaf_operators(don_main["operators"], r_shuf)

            r_ab_d0 = fit_orthogonal_gauge(z_don_tr_d0, z_tgt_tr_main)
            q_hat_d0 = conjugate_sheaf_operators(don_d0["operators"], r_ab_d0)

            donor_ops[donor_id] = {
                "cross_arch": q_hat_main,
                "cross_arch_k16": q_hat_alt,
                "unaligned": don_main["operators"],
                "shuffled_gauge": q_shuf,
                "layer0": q_hat_d0,
            }

        fold_models.append(
            {
                "tgt_main": tgt_main,
                "tgt_alt": tgt_alt,
                "mu_act_tr": mu_act_tr,
                "derang_pi": derang_pi,
                "donor_ops": donor_ops,
            }
        )

    # Allocate Mode A 1-step & Mode B delta arrays (E, D_B) in float64.
    mode_a_keys: list[str] = [
        "self_sheaf",
        "self_sheaf_k16",
        "oracle_subspace_k8",
        "oracle_subspace_k16",
        "oracle_full",
        "rewired_action_null",
        "norm_matched_random",
    ]
    for donor_id in donors:
        mode_a_keys.extend(
            [
                f"cross_arch_transfer__{donor_id}",
                f"cross_arch_transfer_k16__{donor_id}",
                f"unaligned_donor__{donor_id}",
                f"shuffled_gauge_null__{donor_id}",
                f"layer0_donor_transfer__{donor_id}",
            ]
        )

    mode_b_keys: list[str] = [
        "self_sheaf_repair",
        "rewired_action_null_repair",
        "mean_shift_only",
        "oracle_subspace_repair",
        "oracle_full_repair",
        "norm_matched_random_repair",
        "stalk_only_self",
    ]
    for donor_id in donors:
        mode_b_keys.extend(
            [
                f"cross_arch_transfer_repair__{donor_id}",
                f"shuffled_gauge_null_repair__{donor_id}",
                f"stalk_only_transfer__{donor_id}",
            ]
        )

    mode_a_deltas: dict[str, np.ndarray] = {
        k: np.zeros((n_edges, dim_b), dtype=np.float64) for k in mode_a_keys
    }
    mode_b_deltas: dict[str, np.ndarray] = {
        k: np.zeros((n_edges, dim_b), dtype=np.float64) for k in mode_b_keys
    }

    mode_a_prompt_anchors = np.zeros((n_edges,), dtype=np.int64)
    mode_b_prompt_anchors = np.zeros((n_edges,), dtype=np.int64)
    edge_dst_anchors = np.zeros((n_edges,), dtype=np.int64)
    edge_actions = np.zeros((n_edges,), dtype=np.int64)
    edge_flip_mask = np.zeros((n_edges,), dtype=bool)
    edge_fold_indices = np.zeros((n_edges,), dtype=np.int64)

    rand_a_rng = np.random.default_rng(run_seed * 100003 + 7001)
    rand_b_rng = np.random.default_rng(run_seed * 100003 + 9001)

    for e_idx in range(n_edges):
        u0 = int(s2s_edges[e_idx, 0])
        act = int(s2s_edges[e_idx, 1])
        u1 = int(s2s_edges[e_idx, 2])
        act_anchor = u0 + 1 + act
        if act_anchor < 0 or act_anchor >= n_anchors:
            raise ValueError(
                f"Mode B action anchor {act_anchor} out of bounds in {scenario.scenario_id!r}."
            )
        if scenario.prompts[act_anchor].action_idx != act:
            raise ValueError(
                f"Mode B prompt[{act_anchor}].action_idx mismatch in {scenario.scenario_id!r}."
            )

        f_idx = fold_of_base[u0]
        fm = fold_models[f_idx]
        tgt_main = fm["tgt_main"]
        tgt_alt = fm["tgt_alt"]
        mu_base_tr = tgt_main["mu_tr"]
        mu_act_a = fm["mu_act_tr"][act]
        v_main = tgt_main["v_basis"]
        v_alt = tgt_alt["v_basis"]
        r_eff_main = int(v_main.shape[1])
        pi_act = int(fm["derang_pi"][act])

        z_u0_main = tgt_main["z_all"][u0]
        z_u1_main = tgt_main["z_all"][u1]
        z_u0_alt = tgt_alt["z_all"][u0]
        z_u1_alt = tgt_alt["z_all"][u1]

        q_self_main = tgt_main["operators"]
        q_self_alt = tgt_alt["operators"]

        z_self_main = z_u0_main @ q_self_main[act].T
        z_self_alt = z_u0_alt @ q_self_alt[act].T
        z_rewired_main = z_u0_main @ q_self_main[pi_act].T

        # Mode A deltas (strictly inside span(V_B_k), except oracle_full).
        mode_a_deltas["self_sheaf"][e_idx] = _lift_stalk_delta(
            z_self_main - z_u0_main, v_main
        )
        mode_a_deltas["self_sheaf_k16"][e_idx] = _lift_stalk_delta(
            z_self_alt - z_u0_alt, v_alt
        )
        mode_a_deltas["oracle_subspace_k8"][e_idx] = _lift_stalk_delta(
            z_u1_main - z_u0_main, v_main
        )
        mode_a_deltas["oracle_subspace_k16"][e_idx] = _lift_stalk_delta(
            z_u1_alt - z_u0_alt, v_alt
        )
        mode_a_deltas["oracle_full"][e_idx] = x_tgt_d75[u1] - x_tgt_d75[u0]
        mode_a_deltas["rewired_action_null"][e_idx] = _lift_stalk_delta(
            z_rewired_main - z_u0_main, v_main
        )

        self_stalk_norm = float(
            np.linalg.norm((z_self_main - z_u0_main)[:r_eff_main])
        )
        rand_delta_k = _sample_norm_matched_vector(
            r_eff_main, self_stalk_norm, rand_a_rng
        )
        mode_a_deltas["norm_matched_random"][e_idx] = (
            (rand_delta_k @ v_main.T)
            if r_eff_main > 0
            else np.zeros((dim_b,), dtype=np.float64)
        )

        for donor_id in donors:
            d_ops = fm["donor_ops"][donor_id]
            z_xarch_main = z_u0_main @ d_ops["cross_arch"][act].T
            z_xarch_alt = z_u0_alt @ d_ops["cross_arch_k16"][act].T
            z_unaligned = z_u0_main @ d_ops["unaligned"][act].T
            z_shuf = z_u0_main @ d_ops["shuffled_gauge"][act].T
            z_l0 = z_u0_main @ d_ops["layer0"][act].T

            mode_a_deltas[f"cross_arch_transfer__{donor_id}"][e_idx] = _lift_stalk_delta(
                z_xarch_main - z_u0_main, v_main
            )
            mode_a_deltas[f"cross_arch_transfer_k16__{donor_id}"][
                e_idx
            ] = _lift_stalk_delta(z_xarch_alt - z_u0_alt, v_alt)
            mode_a_deltas[f"unaligned_donor__{donor_id}"][e_idx] = _lift_stalk_delta(
                z_unaligned - z_u0_main, v_main
            )
            mode_a_deltas[f"shuffled_gauge_null__{donor_id}"][
                e_idx
            ] = _lift_stalk_delta(z_shuf - z_u0_main, v_main)
            mode_a_deltas[f"layer0_donor_transfer__{donor_id}"][
                e_idx
            ] = _lift_stalk_delta(z_l0 - z_u0_main, v_main)

        # Mode B deltas on prompt p_act(u0, a) at anchor act_anchor.
        h_act = x_tgt_d75[act_anchor]
        mean_shift = mu_base_tr - mu_act_a
        z_act_centered = _project_to_stalk_coords(
            (h_act - mu_act_a)[None, :], v_main, k_main
        )[0]
        z_act_base_ref = _project_to_stalk_coords(
            (h_act - mu_base_tr)[None, :], v_main, k_main
        )[0]

        # Formula B2: (mu_base_tr - mu_act_tr[a]) + (z_hat - z_act_centered) @ V_B_k.T
        mode_b_deltas["mean_shift_only"][e_idx] = mean_shift
        mode_b_deltas["self_sheaf_repair"][e_idx] = mean_shift + _lift_stalk_delta(
            z_self_main - z_act_centered, v_main
        )
        mode_b_deltas["rewired_action_null_repair"][
            e_idx
        ] = mean_shift + _lift_stalk_delta(z_rewired_main - z_act_centered, v_main)
        mode_b_deltas["oracle_subspace_repair"][
            e_idx
        ] = mean_shift + _lift_stalk_delta(z_u1_main - z_act_centered, v_main)
        mode_b_deltas["oracle_full_repair"][e_idx] = x_tgt_d75[u1] - h_act

        self_b_stalk_norm = float(
            np.linalg.norm((z_self_main - z_act_centered)[:r_eff_main])
        )
        rand_b_k = _sample_norm_matched_vector(
            r_eff_main, self_b_stalk_norm, rand_b_rng
        )
        mode_b_deltas["norm_matched_random_repair"][e_idx] = mean_shift + (
            (rand_b_k @ v_main.T)
            if r_eff_main > 0
            else np.zeros((dim_b,), dtype=np.float64)
        )

        # Formula B1 (stalk-only OFAT ablation, NO offset removal).
        mode_b_deltas["stalk_only_self"][e_idx] = _lift_stalk_delta(
            z_self_main - z_act_base_ref, v_main
        )

        for donor_id in donors:
            d_ops = fm["donor_ops"][donor_id]
            z_xarch_main = z_u0_main @ d_ops["cross_arch"][act].T
            z_shuf = z_u0_main @ d_ops["shuffled_gauge"][act].T
            mode_b_deltas[f"cross_arch_transfer_repair__{donor_id}"][
                e_idx
            ] = mean_shift + _lift_stalk_delta(z_xarch_main - z_act_centered, v_main)
            mode_b_deltas[f"shuffled_gauge_null_repair__{donor_id}"][
                e_idx
            ] = mean_shift + _lift_stalk_delta(z_shuf - z_act_centered, v_main)
            mode_b_deltas[f"stalk_only_transfer__{donor_id}"][
                e_idx
            ] = _lift_stalk_delta(z_xarch_main - z_act_base_ref, v_main)

        mode_a_prompt_anchors[e_idx] = u0
        mode_b_prompt_anchors[e_idx] = act_anchor
        edge_dst_anchors[e_idx] = u1
        edge_actions[e_idx] = act
        edge_flip_mask[e_idx] = (
            scenario.prompts[u1].target_answer != scenario.prompts[u0].target_answer
        )
        edge_fold_indices[e_idx] = f_idx

    # Allocate & populate Mode A 2-Step Bonus deltas (only when include_two_step & P > 0).
    mode_a2s_keys: list[str] = [
        "oracle_full",
        "oracle_subspace_k8",
        "self_2step",
        "rewired_action_null_2step",
        "norm_matched_random_2step",
    ]
    for donor_id in donors:
        mode_a2s_keys.extend(
            [
                f"cross_arch_transfer_2step__{donor_id}",
                f"shuffled_gauge_null_2step__{donor_id}",
            ]
        )

    mode_a2s_deltas: dict[str, np.ndarray] = {
        k: np.zeros((n_two_step, dim_b), dtype=np.float64) for k in mode_a2s_keys
    }
    two_step_prompt_anchors = np.zeros((n_two_step,), dtype=np.int64)
    two_step_dst_anchors = np.zeros((n_two_step,), dtype=np.int64)
    two_step_flip_mask = np.zeros((n_two_step,), dtype=bool)
    two_step_fold_indices = np.zeros((n_two_step,), dtype=np.int64)

    rand_2s_rng = np.random.default_rng(run_seed * 100003 + 11003)

    for p_idx in range(n_two_step):
        u0 = int(two_step_paths[p_idx, 0])
        act_a = int(two_step_paths[p_idx, 1])
        act_b = int(two_step_paths[p_idx, 3])
        u2 = int(two_step_paths[p_idx, 4])

        f_idx = fold_of_base[u0]
        fm = fold_models[f_idx]
        tgt_main = fm["tgt_main"]
        v_main = tgt_main["v_basis"]
        r_eff_main = int(v_main.shape[1])
        pi_a = int(fm["derang_pi"][act_a])
        pi_b = int(fm["derang_pi"][act_b])

        z_u0_main = tgt_main["z_all"][u0]
        z_u2_main = tgt_main["z_all"][u2]
        q_self = tgt_main["operators"]

        # Composed operator in row-vector convention: (z_u0 @ Q[a].T) @ Q[b].T = z_u0 @ (Q[b] @ Q[a]).T
        z_self_2s = (z_u0_main @ q_self[act_a].T) @ q_self[act_b].T
        z_rewired_2s = (z_u0_main @ q_self[pi_a].T) @ q_self[pi_b].T

        mode_a2s_deltas["oracle_full"][p_idx] = x_tgt_d75[u2] - x_tgt_d75[u0]
        mode_a2s_deltas["oracle_subspace_k8"][p_idx] = _lift_stalk_delta(
            z_u2_main - z_u0_main, v_main
        )
        mode_a2s_deltas["self_2step"][p_idx] = _lift_stalk_delta(
            z_self_2s - z_u0_main, v_main
        )
        mode_a2s_deltas["rewired_action_null_2step"][p_idx] = _lift_stalk_delta(
            z_rewired_2s - z_u0_main, v_main
        )

        self_2s_norm = float(
            np.linalg.norm((z_self_2s - z_u0_main)[:r_eff_main])
        )
        rand_2s_k = _sample_norm_matched_vector(
            r_eff_main, self_2s_norm, rand_2s_rng
        )
        mode_a2s_deltas["norm_matched_random_2step"][p_idx] = (
            (rand_2s_k @ v_main.T)
            if r_eff_main > 0
            else np.zeros((dim_b,), dtype=np.float64)
        )

        for donor_id in donors:
            d_ops = fm["donor_ops"][donor_id]
            q_xa = d_ops["cross_arch"]
            q_sh = d_ops["shuffled_gauge"]
            z_xa_2s = (z_u0_main @ q_xa[act_a].T) @ q_xa[act_b].T
            z_sh_2s = (z_u0_main @ q_sh[act_a].T) @ q_sh[act_b].T
            mode_a2s_deltas[f"cross_arch_transfer_2step__{donor_id}"][
                p_idx
            ] = _lift_stalk_delta(z_xa_2s - z_u0_main, v_main)
            mode_a2s_deltas[f"shuffled_gauge_null_2step__{donor_id}"][
                p_idx
            ] = _lift_stalk_delta(z_sh_2s - z_u0_main, v_main)

        two_step_prompt_anchors[p_idx] = u0
        two_step_dst_anchors[p_idx] = u2
        two_step_flip_mask[p_idx] = (
            scenario.prompts[u2].target_answer != scenario.prompts[u0].target_answer
        )
        two_step_fold_indices[p_idx] = f_idx

    # Build deterministic (condition, alpha) evaluation schedules.
    pos_alphas = [float(a) for a in cfg.alpha_grid if float(a) > 0.0]
    p_alpha = float(cfg.primary_alpha)

    mode_a_schedule: list[tuple[str, float]] = [("no_intervention", 0.0)]
    sweep_a_conds = ["self_sheaf", "rewired_action_null"] + [
        f"cross_arch_transfer__{d}" for d in donors
    ]
    for cond in sweep_a_conds:
        for a_val in pos_alphas:
            mode_a_schedule.append((cond, a_val))
    primary_only_a_conds = [
        "oracle_full",
        "oracle_subspace_k8",
        "oracle_subspace_k16",
        "self_sheaf_k16",
        "norm_matched_random",
    ]
    for d in donors:
        primary_only_a_conds.extend(
            [
                f"cross_arch_transfer_k16__{d}",
                f"unaligned_donor__{d}",
                f"shuffled_gauge_null__{d}",
                f"layer0_donor_transfer__{d}",
            ]
        )
    for cond in primary_only_a_conds:
        mode_a_schedule.append((cond, p_alpha))

    mode_a2s_schedule: list[tuple[str, float]] = []
    if n_two_step > 0:
        mode_a2s_schedule.append(("no_intervention", 0.0))
        for cond in mode_a2s_keys:
            mode_a2s_schedule.append((cond, p_alpha))

    mode_b_schedule: list[tuple[str, float]] = [("no_intervention", 0.0)]
    sweep_b_conds = ["self_sheaf_repair", "rewired_action_null_repair"] + [
        f"cross_arch_transfer_repair__{d}" for d in donors
    ]
    for cond in sweep_b_conds:
        for a_val in pos_alphas:
            mode_b_schedule.append((cond, a_val))
    primary_only_b_conds = [
        "mean_shift_only",
        "oracle_subspace_repair",
        "oracle_full_repair",
        "norm_matched_random_repair",
        "stalk_only_self",
    ]
    for d in donors:
        primary_only_b_conds.extend(
            [
                f"shuffled_gauge_null_repair__{d}",
                f"stalk_only_transfer__{d}",
            ]
        )
    for cond in primary_only_b_conds:
        mode_b_schedule.append((cond, p_alpha))

    donor_pair_directions = {
        donor_id: _classify_donor_pair_direction(
            donor_id, target_body_id, body_families
        )
        for donor_id in donors
    }

    hygiene = {
        "max_group_overlap_ratio": float(max_overlap),
        "min_train_edge_coverage_s2s": float(min_train_edge_cov),
        "n_edges": int(n_edges),
        "n_flip_edges": int(np.count_nonzero(edge_flip_mask)),
        "n_two_step_paths": int(n_two_step),
        "n_two_step_flip_paths": int(np.count_nonzero(two_step_flip_mask)),
        "n_base_states": int(base_anchors.shape[0]),
    }

    # Verify strict finiteness across all generated deltas.
    for delta_dict in (mode_a_deltas, mode_b_deltas, mode_a2s_deltas):
        for k, arr in delta_dict.items():
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(
                    f"Non-finite steering delta detected for condition {k!r} in {scenario.scenario_id!r}."
                )

    return {
        "scenario_id": scenario.scenario_id,
        "target_body_id": target_body_id,
        "donor_body_ids": list(donors),
        "donor_pair_directions": donor_pair_directions,
        "base_anchor_indices": base_anchors,
        "mode_a_prompt_anchors": mode_a_prompt_anchors,
        "mode_b_prompt_anchors": mode_b_prompt_anchors,
        "edge_dst_anchors": edge_dst_anchors,
        "edge_actions": edge_actions,
        "edge_flip_mask": edge_flip_mask,
        "edge_fold_indices": edge_fold_indices,
        "two_step_prompt_anchors": two_step_prompt_anchors,
        "two_step_dst_anchors": two_step_dst_anchors,
        "two_step_flip_mask": two_step_flip_mask,
        "two_step_fold_indices": two_step_fold_indices,
        "v_basis_k_by_fold": v_basis_k_by_fold,
        "v_basis_k16_by_fold": v_basis_k16_by_fold,
        "mode_a_deltas": mode_a_deltas,
        "mode_a_schedule": mode_a_schedule,
        "mode_a2s_deltas": mode_a2s_deltas,
        "mode_a2s_schedule": mode_a2s_schedule,
        "mode_b_deltas": mode_b_deltas,
        "mode_b_schedule": mode_b_schedule,
        "hygiene": hygiene,
        "config": cfg.to_dict(),
    }


# ---------------------------------------------------------------------------
# 3. Per-Condition Causal Steering Metrics
# ---------------------------------------------------------------------------


def compute_steer_condition_metrics(
    cand_logprobs: np.ndarray,
    base_cand_logprobs: np.ndarray,
    entropies: np.ndarray,
    base_entropies: np.ndarray,
    src_target_cand_idx: np.ndarray,
    dst_target_cand_idx: np.ndarray,
    flip_mask: np.ndarray,
) -> dict[str, float]:
    """Compute exact finite candidate accuracy, margin-flip, entropy shift, and KL metrics."""
    lp = np.asarray(cand_logprobs, dtype=np.float64)
    lp_base = np.asarray(base_cand_logprobs, dtype=np.float64)
    ent = np.asarray(entropies, dtype=np.float64)
    ent_base = np.asarray(base_entropies, dtype=np.float64)
    src_raw = np.asarray(src_target_cand_idx)
    dst_raw = np.asarray(dst_target_cand_idx)
    flip_raw = np.asarray(flip_mask)

    if lp.ndim != 2 or lp_base.ndim != 2 or lp.shape != lp_base.shape:
        raise ValueError(
            f"cand_logprobs {lp.shape} and base_cand_logprobs {lp_base.shape} must be matching 2D arrays."
        )
    n_edges, n_cands = int(lp.shape[0]), int(lp.shape[1])
    if n_edges < 1 or n_cands < 2:
        raise ValueError(
            f"cand_logprobs must have shape (E >= 1, C >= 2), got {lp.shape}."
        )
    if ent.shape != (n_edges,) or ent_base.shape != (n_edges,):
        raise ValueError(
            f"entropies {ent.shape} and base_entropies {ent_base.shape} must have shape ({n_edges},)."
        )
    if (
        not np.issubdtype(src_raw.dtype, np.integer)
        or np.issubdtype(src_raw.dtype, np.bool_)
        or not np.issubdtype(dst_raw.dtype, np.integer)
        or np.issubdtype(dst_raw.dtype, np.bool_)
    ):
        raise ValueError("src_target_cand_idx and dst_target_cand_idx must have integer dtype.")
    src_idx = np.asarray(src_raw, dtype=np.int64)
    dst_idx = np.asarray(dst_raw, dtype=np.int64)
    if src_idx.shape != (n_edges,) or dst_idx.shape != (n_edges,):
        raise ValueError("src_target_cand_idx and dst_target_cand_idx must have shape (E,).")
    if (
        bool(np.any(src_idx < 0))
        or bool(np.any(src_idx >= n_cands))
        or bool(np.any(dst_idx < 0))
        or bool(np.any(dst_idx >= n_cands))
    ):
        raise ValueError(f"Candidate indices must be in [0, {n_cands}).")
    if flip_raw.shape != (n_edges,):
        raise ValueError(f"flip_mask must have shape ({n_edges},), got {flip_raw.shape}.")
    flip = np.asarray(flip_raw, dtype=bool)

    if (
        not bool(np.all(np.isfinite(lp)))
        or not bool(np.all(np.isfinite(lp_base)))
        or not bool(np.all(np.isfinite(ent)))
        or not bool(np.all(np.isfinite(ent_base)))
    ):
        raise ValueError("Metric inputs contain non-finite values.")

    pred_idx = np.argmax(lp, axis=1)
    target_cand_acc = float(np.mean(pred_idx == dst_idx))
    base_cand_acc = float(np.mean(pred_idx == src_idx))

    has_flips = bool(np.any(flip))
    if has_flips:
        flip_target_cand_acc = float(np.mean(pred_idx[flip] == dst_idx[flip]))
        flip_base_cand_acc = float(np.mean(pred_idx[flip] == src_idx[flip]))
    else:
        flip_target_cand_acc = target_cand_acc
        flip_base_cand_acc = base_cand_acc

    row_i = np.arange(n_edges, dtype=np.int64)
    lp_st_dst = lp[row_i, dst_idx]
    lp_st_src = lp[row_i, src_idx]
    lp_ba_dst = lp_base[row_i, dst_idx]
    lp_ba_src = lp_base[row_i, src_idx]

    target_logprob_mean = float(np.mean(lp_st_dst))
    target_logprob_gain = float(np.mean(lp_st_dst - lp_ba_dst))

    margin_delta = (lp_st_dst - lp_st_src) - (lp_ba_dst - lp_ba_src)
    margin_flip_all = float(np.mean(margin_delta))
    margin_flip = float(np.mean(margin_delta[flip])) if has_flips else margin_flip_all

    mean_entropy = float(np.mean(ent))
    entropy_shift_abs = float(np.mean(np.abs(ent - ent_base)))

    # Candidate-normalized KL divergence KL(P_steered || P_base), strictly finite.
    lp_shift = lp - np.max(lp, axis=1, keepdims=True)
    log_p = lp_shift - np.log(np.sum(np.exp(lp_shift), axis=1, keepdims=True))
    lqb_shift = lp_base - np.max(lp_base, axis=1, keepdims=True)
    log_q = lqb_shift - np.log(np.sum(np.exp(lqb_shift), axis=1, keepdims=True))
    p = np.exp(log_p)
    kl_terms = np.where(p > 0.0, p * (log_p - log_q), 0.0)
    kl_rows = np.maximum(np.sum(kl_terms, axis=1), 0.0)
    mean_cand_kl_vs_base = float(np.mean(kl_rows))

    tp_res = compute_true_push_from_cand_lp(
        lp,
        lp_base,
        src_idx,
        dst_idx,
        flip_mask=flip,
    )
    if bool(tp_res["true_push_valid"]):
        tp_all = float(tp_res["true_push_all"])
        tp_flip = (
            float(tp_res["true_push_flip"])
            if tp_res["true_push_flip"] is not None
            else tp_all
        )
        sp_all = float(tp_res["spillover_all"])
        sp_flip = (
            float(tp_res["spillover_flip"])
            if tp_res["spillover_flip"] is not None
            else sp_all
        )
    else:
        tp_all = 0.0
        tp_flip = 0.0
        sp_all = 0.0
        sp_flip = 0.0

    metrics = {
        "target_cand_acc": target_cand_acc,
        "flip_target_cand_acc": flip_target_cand_acc,
        "base_cand_acc": base_cand_acc,
        "flip_base_cand_acc": flip_base_cand_acc,
        "target_logprob_mean": target_logprob_mean,
        "target_logprob_gain": target_logprob_gain,
        "margin_flip_all": margin_flip_all,
        "margin_flip": margin_flip,
        "true_push": tp_flip,
        "true_push_all": tp_all,
        "softmax_spillover": sp_flip,
        "softmax_spillover_all": sp_all,
        "mean_entropy": mean_entropy,
        "entropy_shift_abs": entropy_shift_abs,
        "mean_cand_kl_vs_base": mean_cand_kl_vs_base,
    }
    if not _all_nested_numbers_finite(metrics):
        raise ValueError("Computed non-finite steering metrics.")
    return metrics


# ---------------------------------------------------------------------------
# 4. Stage 2 Shard Aggregation & Pre-Registered Gates (E17D-G1..G5)
# ---------------------------------------------------------------------------


_AUDIT_KEY_CONDITIONS_1STEP: tuple[str, ...] = (
    "oracle_full",
    "oracle_subspace_k8",
    "self_sheaf",
    "cross_arch_transfer",
    "shuffled_gauge_null",
    "rewired_action_null",
)
_AUDIT_KEY_CONDITIONS_2STEP: tuple[str, ...] = (
    "oracle_full",
    "oracle_subspace_k8",
    "self_2step",
    "cross_arch_transfer_2step",
    "shuffled_gauge_null_2step",
    "rewired_action_null_2step",
)
_TRUE_PUSH_SUMMARY_METRICS: tuple[str, ...] = (
    "true_push",
    "true_push_all",
    "softmax_spillover",
    "softmax_spillover_all",
    "target_logprob_gain",
    "margin_flip",
    "margin_flip_all",
    "flip_target_cand_acc",
    "target_cand_acc",
)
_WEIGHT_AUDIT_METRICS: tuple[str, ...] = (
    "true_push",
    "margin_flip",
    "flip_target_cand_acc",
    "target_logprob_gain",
    "target_cand_acc",
)


def _extract_shard_edge_stats(
    tensors: Mapping[str, np.ndarray],
    prefix: str,
    *,
    primary_tag: str,
    zero_tag: str,
    allowed_base_conds: set[str],
) -> dict[str, Any]:
    entries = _parse_mode_tensor_entries(tensors, prefix)
    if len(entries) == 0:
        return {"n_edges": 0, "n_flip_edges": 0, "vectors": {}}

    base_lp_key = f"{prefix}__no_intervention__a{zero_tag}__cand_lp"
    src_key = f"{prefix}_src_cand_idx"
    dst_key = f"{prefix}_dst_cand_idx"
    flip_key = f"{prefix}_flip_mask"
    base_lp = np.asarray(tensors[base_lp_key], dtype=np.float64)
    src_idx = np.asarray(tensors[src_key], dtype=np.int64)
    dst_idx = np.asarray(tensors[dst_key], dtype=np.int64)
    flip_mask = np.asarray(tensors[flip_key], dtype=bool)

    n_edges = int(base_lp.shape[0])
    n_flip_edges = int(np.count_nonzero(flip_mask))
    has_flips = n_flip_edges > 0
    eval_mask = flip_mask if has_flips else np.ones((n_edges,), dtype=bool)
    row_i = np.arange(n_edges, dtype=np.int64)
    base_margin = base_lp[row_i, dst_idx] - base_lp[row_i, src_idx]

    vectors: dict[str, np.ndarray] = {}
    for cond_name, alpha_tag, lp_key, _ in entries:
        base_cond, _ = _split_donor_condition(cond_name)
        if base_cond not in allowed_base_conds:
            continue
        is_primary = (base_cond == "no_intervention" and alpha_tag == zero_tag) or (
            base_cond != "no_intervention" and alpha_tag == primary_tag
        )
        if not is_primary:
            continue

        lp = np.asarray(tensors[lp_key], dtype=np.float64)
        pred_idx = np.argmax(lp, axis=1)
        flip_acc_vec = (pred_idx[eval_mask] == dst_idx[eval_mask]).astype(np.float64)
        margin_delta = (lp[row_i, dst_idx] - lp[row_i, src_idx]) - base_margin
        margin_vec = margin_delta[eval_mask]

        tp_res = compute_true_push_from_cand_lp(
            lp, base_lp, src_idx, dst_idx, flip_mask=flip_mask
        )
        if bool(tp_res["true_push_valid"]) and tp_res["per_edge_true_push"] is not None:
            tp_all_vec = np.asarray(tp_res["per_edge_true_push"], dtype=np.float64)
            tp_vec = tp_all_vec[eval_mask]
        else:
            tp_vec = np.zeros_like(margin_vec)

        vectors[cond_name] = np.column_stack([flip_acc_vec, tp_vec, margin_vec])

    return {
        "n_edges": n_edges,
        "n_flip_edges": n_flip_edges,
        "vectors": vectors,
    }


def _stratified_bootstrap_mean_ci(
    grouped_arrays: Sequence[np.ndarray],
    *,
    n_boot: int,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    non_empty = [
        np.asarray(arr, dtype=np.float64)
        for arr in grouped_arrays
        if len(arr) > 0
    ]
    if len(non_empty) == 0:
        return {
            "n": 0,
            "n_groups": 0,
            "point_estimate": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "boot_mean": 0.0,
            "boot_std_ddof1": 0.0,
            "sample_std_ddof1": 0.0,
            "n_boot": int(n_boot),
            "alpha": float(alpha),
        }

    all_vals = np.concatenate(non_empty)
    n_total = int(all_vals.shape[0])
    point_est = float(np.mean(all_vals))
    std_ddof1 = sample_std_unbiased(all_vals)

    if n_total == 1:
        return {
            "n": 1,
            "n_groups": int(len(non_empty)),
            "point_estimate": point_est,
            "ci_low": point_est,
            "ci_high": point_est,
            "boot_mean": point_est,
            "boot_std_ddof1": 0.0,
            "sample_std_ddof1": std_ddof1,
            "n_boot": int(n_boot),
            "alpha": float(alpha),
        }

    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(n_boot), dtype=np.float64)
    batch_size = max(1, min(int(n_boot), 200_000 // max(n_total, 1)))

    for start in range(0, int(n_boot), batch_size):
        cur_b = min(batch_size, int(n_boot) - start)
        batch_sum = np.zeros((cur_b,), dtype=np.float64)
        for grp in non_empty:
            m_g = int(grp.shape[0])
            if m_g == 1:
                batch_sum += float(grp[0])
            else:
                idx = rng.integers(0, m_g, size=(cur_b, m_g))
                batch_sum += np.sum(grp[idx], axis=1)
        boot_means[start : start + cur_b] = batch_sum / float(n_total)

    ci_low, ci_high = np.quantile(boot_means, [0.5 * alpha, 1.0 - 0.5 * alpha])
    return {
        "n": n_total,
        "n_groups": int(len(non_empty)),
        "point_estimate": point_est,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "boot_mean": float(np.mean(boot_means)),
        "boot_std_ddof1": float(np.std(boot_means, ddof=1)) if n_boot >= 2 else 0.0,
        "sample_std_ddof1": std_ddof1,
        "n_boot": int(n_boot),
        "alpha": float(alpha),
    }


def _select_primary_donors_for_shard(
    pair_dirs: Mapping[str, Mapping[str, str]],
    *,
    has_any_cross_family: bool,
) -> list[str]:
    if has_any_cross_family:
        selected = [
            d_id
            for d_id, pinfo in sorted(pair_dirs.items())
            if pinfo.get("pair_type") in ("cross_family", "unknown")
        ]
        if selected:
            return selected
    return sorted(pair_dirs.keys())


def _compute_stratum_pair_and_shard_means(
    stratum_records: Sequence[dict[str, Any]],
    *,
    mode_key: str,
    primary_alpha_tag: str,
    zero_alpha_tag: str,
    has_any_cross_family: bool,
    metric_keys: Sequence[str],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    pair_rows: dict[str, list[dict[str, float]]] = {}
    shard_rows: dict[str, list[dict[str, float]]] = {}

    for rec in stratum_records:
        metrics_map: dict[tuple[str, str], dict[str, float]] = rec[mode_key]
        if len(metrics_map) == 0:
            continue
        pair_dirs = rec["donor_pair_directions"]
        selected_donors = set(
            _select_primary_donors_for_shard(
                pair_dirs, has_any_cross_family=has_any_cross_family
            )
        )

        per_shard_donor_rows: dict[str, list[dict[str, float]]] = {}
        for (cond_name, a_tag), m_dict in metrics_map.items():
            base_cond, donor_id = _split_donor_condition(cond_name)
            is_primary = (base_cond == "no_intervention" and a_tag == zero_alpha_tag) or (
                base_cond != "no_intervention" and a_tag == primary_alpha_tag
            )
            if not is_primary:
                continue

            if donor_id is None:
                pair_rows.setdefault(base_cond, []).append(m_dict)
                shard_rows.setdefault(base_cond, []).append(m_dict)
            elif donor_id in selected_donors:
                pair_rows.setdefault(base_cond, []).append(m_dict)
                per_shard_donor_rows.setdefault(base_cond, []).append(m_dict)

        for base_cond, d_rows in per_shard_donor_rows.items():
            shard_rows.setdefault(base_cond, []).append(_average_metric_dicts(d_rows))

    def _summarize(src: dict[str, list[dict[str, float]]]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for cond, rows in sorted(src.items()):
            avg = _average_metric_dicts(rows)
            out[cond] = {k: float(avg[k]) for k in metric_keys if k in avg}
        return out

    return _summarize(pair_rows), _summarize(shard_rows)


def _build_loso_block(
    stratum_records: Sequence[dict[str, Any]],
    *,
    primary_alpha_tag: str,
    has_any_cross_family: bool,
    group_by: str,
) -> dict[str, Any]:
    if len(stratum_records) < 2:
        return {
            "available": False,
            "n_items": int(len(stratum_records)),
            "n_shards": int(len(stratum_records)),
        }

    enriched_rows: list[dict[str, Any]] = []
    for rec in stratum_records:
        ma = rec["mode_a"]
        pair_dirs = rec["donor_pair_directions"]
        selected_donors = _select_primary_donors_for_shard(
            pair_dirs, has_any_cross_family=has_any_cross_family
        )
        self_m = ma[("self_sheaf", primary_alpha_tag)]
        xa_mfs: list[float] = []
        xa_tps: list[float] = []
        for d_id in selected_donors:
            k_a = (f"cross_arch_transfer__{d_id}", primary_alpha_tag)
            if k_a in ma:
                xa_mfs.append(float(ma[k_a]["margin_flip"]))
                xa_tps.append(float(ma[k_a]["true_push"]))
        enriched_rows.append(
            {
                "scenario_id": str(rec["scenario_id"]),
                "target_body_id": str(rec["target_body_id"]),
                "self_mf": float(self_m["margin_flip"]),
                "self_tp": float(self_m["true_push"]),
                "xa_mf": _safe_mean(xa_mfs) if xa_mfs else 0.0,
                "xa_tp": _safe_mean(xa_tps) if xa_tps else 0.0,
            }
        )

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in enriched_rows:
        if group_by == "scenario":
            gid = row["scenario_id"]
        else:
            gid = f"{row['target_body_id']}::{row['scenario_id']}"
        grouped.setdefault(gid, []).append(row)

    items = sorted(grouped.items(), key=lambda kv: kv[0])
    if len(items) < 2:
        return {
            "available": False,
            "n_items": int(len(items)),
            "n_shards": int(len(enriched_rows)),
        }

    def _mean_field(field: str) -> Any:
        def _fn(sub_items: list[tuple[str, Any]]) -> float:
            vals = [float(r[field]) for _, sl in sub_items for r in sl]
            return _safe_mean(vals)

        return _fn

    def _mean_diff(field_a: str, field_b: str) -> Any:
        def _fn(sub_items: list[tuple[str, Any]]) -> float:
            vals = [float(r[field_a]) - float(r[field_b]) for _, sl in sub_items for r in sl]
            return _safe_mean(vals)

        return _fn

    loo_self_mf = leave_one_out_sensitivity(items, _mean_field("self_mf"))
    loo_xa_mf = leave_one_out_sensitivity(items, _mean_field("xa_mf"))
    loo_diff_mf = leave_one_out_sensitivity(items, _mean_diff("xa_mf", "self_mf"))

    loo_self_tp = leave_one_out_sensitivity(items, _mean_field("self_tp"))
    loo_xa_tp = leave_one_out_sensitivity(items, _mean_field("xa_tp"))
    loo_diff_tp = leave_one_out_sensitivity(items, _mean_diff("xa_tp", "self_tp"))

    total_xa_mf_sum = sum(r["xa_mf"] for r in enriched_rows)
    total_xa_tp_sum = sum(r["xa_tp"] for r in enriched_rows)

    per_item_impact: dict[str, dict[str, Any]] = {}
    mf_reversals: list[str] = []
    tp_reversals: list[str] = []

    for gid, sl in items:
        s_mf_entry = loo_self_mf["per_item"][gid]
        x_mf_entry = loo_xa_mf["per_item"][gid]
        d_mf_entry = loo_diff_mf["per_item"][gid]
        s_tp_entry = loo_self_tp["per_item"][gid]
        x_tp_entry = loo_xa_tp["per_item"][gid]
        d_tp_entry = loo_diff_tp["per_item"][gid]

        if bool(d_mf_entry["sign_flipped"]):
            mf_reversals.append(gid)
        if bool(d_tp_entry["sign_flipped"]):
            tp_reversals.append(gid)

        xa_mf_base = float(loo_xa_mf["baseline"])
        xa_tp_base = float(loo_xa_tp["baseline"])
        gid_xa_mf_sum = sum(r["xa_mf"] for r in sl)
        gid_xa_tp_sum = sum(r["xa_tp"] for r in sl)

        per_item_impact[gid] = {
            "n_shards_in_item": int(len(sl)),
            "excl_self_margin_flip": float(s_mf_entry["loo_value"]),
            "excl_xarch_margin_flip": float(x_mf_entry["loo_value"]),
            "excl_xarch_minus_self_margin_flip": float(d_mf_entry["loo_value"]),
            "margin_flip_sign_flipped": bool(d_mf_entry["sign_flipped"]),
            "xarch_margin_flip_abs_delta_share": float(x_mf_entry["abs_delta_share"]),
            "xarch_margin_flip_baseline_drop_share": float(
                (xa_mf_base - float(x_mf_entry["loo_value"])) / max(abs(xa_mf_base), _EPS)
            ),
            "xarch_margin_flip_sum_contribution_share": float(
                gid_xa_mf_sum / max(abs(total_xa_mf_sum), _EPS)
            ),
            "excl_self_true_push": float(s_tp_entry["loo_value"]),
            "excl_xarch_true_push": float(x_tp_entry["loo_value"]),
            "excl_xarch_minus_self_true_push": float(d_tp_entry["loo_value"]),
            "true_push_sign_flipped": bool(d_tp_entry["sign_flipped"]),
            "xarch_true_push_abs_delta_share": float(x_tp_entry["abs_delta_share"]),
            "xarch_true_push_baseline_drop_share": float(
                (xa_tp_base - float(x_tp_entry["loo_value"])) / max(abs(xa_tp_base), _EPS)
            ),
            "xarch_true_push_sum_contribution_share": float(
                gid_xa_tp_sum / max(abs(total_xa_tp_sum), _EPS)
            ),
        }

    return {
        "available": True,
        "n_items": int(len(items)),
        "n_shards": int(len(enriched_rows)),
        "self_sheaf_margin_flip": loo_self_mf,
        "cross_arch_transfer_margin_flip": loo_xa_mf,
        "xarch_minus_self_margin_flip": loo_diff_mf,
        "self_sheaf_true_push": loo_self_tp,
        "cross_arch_transfer_true_push": loo_xa_tp,
        "xarch_minus_self_true_push": loo_diff_tp,
        "any_xarch_minus_self_margin_flip_reversal": bool(len(mf_reversals) > 0),
        "margin_flip_reversal_items": mf_reversals,
        "any_xarch_minus_self_true_push_reversal": bool(len(tp_reversals) > 0),
        "true_push_reversal_items": tp_reversals,
        "per_item_xarch_vs_self": per_item_impact,
    }


def _build_statistical_audit(
    shard_records: Sequence[dict[str, Any]],
    *,
    primary_alpha_tag: str,
    zero_alpha_tag: str,
    readout_threshold: float,
    seed: int,
) -> dict[str, Any]:
    has_any_cross_family = any(
        pinfo.get("pair_type") == "cross_family"
        for rec in shard_records
        for pinfo in rec["donor_pair_directions"].values()
    )

    strata_records: dict[str, list[dict[str, Any]]] = {
        "ALL": list(shard_records),
        "HIGH_READOUT": [
            r for r in shard_records if float(r["base_native_acc"]) >= readout_threshold
        ],
        "LOW_READOUT": [
            r for r in shard_records if float(r["base_native_acc"]) < readout_threshold
        ],
    }

    # 1. true_push_summary across mode_a, mode_a2s, mode_b x (ALL, HIGH_READOUT, LOW_READOUT)
    true_push_summary: dict[str, dict[str, Any]] = {}
    for mode_key in ("mode_a", "mode_a2s", "mode_b"):
        true_push_summary[mode_key] = {}
        for s_name, s_recs in strata_records.items():
            pw_sum, ts_sum = _compute_stratum_pair_and_shard_means(
                s_recs,
                mode_key=mode_key,
                primary_alpha_tag=primary_alpha_tag,
                zero_alpha_tag=zero_alpha_tag,
                has_any_cross_family=has_any_cross_family,
                metric_keys=_TRUE_PUSH_SUMMARY_METRICS,
            )
            true_push_summary[mode_key][s_name] = {
                "n_shards": int(len(s_recs)),
                "pair_weighted": pw_sum,
                "target_shard": ts_sum,
            }

    # 2. aggregation_weights_audit
    body_stats: dict[str, dict[str, Any]] = {}
    all_bodies = sorted({str(r["target_body_id"]) for r in shard_records})
    for bid in all_bodies:
        b_all = [r for r in strata_records["ALL"] if str(r["target_body_id"]) == bid]
        b_hi = [r for r in strata_records["HIGH_READOUT"] if str(r["target_body_id"]) == bid]
        b_lo = [r for r in strata_records["LOW_READOUT"] if str(r["target_body_id"]) == bid]
        sample_pdirs = b_all[0]["donor_pair_directions"] if b_all else {}
        n_total_donors = int(len(sample_pdirs))
        n_cf_donors = int(
            sum(1 for info in sample_pdirs.values() if info.get("pair_type") == "cross_family")
        )
        n_sf_donors = int(
            sum(1 for info in sample_pdirs.values() if info.get("pair_type") == "same_family")
        )
        n_eff_donors = n_cf_donors if has_any_cross_family and n_cf_donors > 0 else n_total_donors
        body_stats[bid] = {
            "n_total_donors": n_total_donors,
            "n_cross_family_donors": n_cf_donors,
            "n_same_family_donors": n_sf_donors,
            "n_shards_all": int(len(b_all)),
            "n_shards_high_readout": int(len(b_hi)),
            "n_shards_low_readout": int(len(b_lo)),
            "n_cross_family_pairs_all": int(len(b_all) * n_eff_donors),
            "n_cross_family_pairs_high_readout": int(len(b_hi) * n_eff_donors),
            "n_cross_family_pairs_low_readout": int(len(b_lo) * n_eff_donors),
        }

    tot_pairs_all = max(sum(v["n_cross_family_pairs_all"] for v in body_stats.values()), 1)
    tot_shards_all = max(len(strata_records["ALL"]), 1)
    tot_pairs_hi = max(sum(v["n_cross_family_pairs_high_readout"] for v in body_stats.values()), 1)
    tot_shards_hi = max(len(strata_records["HIGH_READOUT"]), 1)
    for v in body_stats.values():
        v["pair_weight_share_all"] = float(v["n_cross_family_pairs_all"] / tot_pairs_all)
        v["shard_weight_share_all"] = float(v["n_shards_all"] / tot_shards_all)
        v["pair_weight_share_high_readout"] = (
            float(v["n_cross_family_pairs_high_readout"] / tot_pairs_hi)
            if len(strata_records["HIGH_READOUT"]) > 0
            else 0.0
        )
        v["shard_weight_share_high_readout"] = (
            float(v["n_shards_high_readout"] / tot_shards_hi)
            if len(strata_records["HIGH_READOUT"]) > 0
            else 0.0
        )

    cf_counts = {v["n_cross_family_donors"] for v in body_stats.values()}
    weight_imbalance = bool(len(cf_counts) > 1)

    weight_comparisons: dict[str, dict[str, Any]] = {}
    for mode_key in ("mode_a", "mode_a2s", "mode_b"):
        weight_comparisons[mode_key] = {}
        for s_name, s_recs in strata_records.items():
            pw_sum, ts_sum = _compute_stratum_pair_and_shard_means(
                s_recs,
                mode_key=mode_key,
                primary_alpha_tag=primary_alpha_tag,
                zero_alpha_tag=zero_alpha_tag,
                has_any_cross_family=has_any_cross_family,
                metric_keys=_WEIGHT_AUDIT_METRICS,
            )
            cond_cmp: dict[str, Any] = {}
            for cond in sorted(set(pw_sum.keys()) & set(ts_sum.keys())):
                # Only donor-aggregated conditions can diverge between pair-weighted and target-shard.
                is_donor_cond = any(
                    _split_donor_condition(c_full)[0] == cond
                    and _split_donor_condition(c_full)[1] is not None
                    for rec in s_recs
                    for c_full, _ in rec[mode_key].keys()
                )
                if not is_donor_cond:
                    continue
                pw_m = pw_sum[cond]
                ts_m = ts_sum[cond]
                diff_m = {
                    mk: float(pw_m[mk] - ts_m[mk])
                    for mk in _WEIGHT_AUDIT_METRICS
                    if mk in pw_m and mk in ts_m
                }
                cond_cmp[cond] = {
                    "pair_weighted_mean": pw_m,
                    "target_shard_mean": ts_m,
                    "diff_pair_minus_shard": diff_m,
                }
            weight_comparisons[mode_key][s_name] = cond_cmp

    aggregation_weights_audit: dict[str, Any] = {
        "weight_imbalance_detected": weight_imbalance,
        "n_pairs_per_target_body": body_stats,
        "comparisons": weight_comparisons,
    }

    # 3. effective_flip_edge_counts_and_cis (1-step & 2-step)
    effective_flip_counts_and_cis: dict[str, Any] = {}
    for mode_label, edge_key, key_conds in (
        ("mode_a", "edge_stats_1step", _AUDIT_KEY_CONDITIONS_1STEP),
        ("mode_a2s", "edge_stats_2step", _AUDIT_KEY_CONDITIONS_2STEP),
    ):
        strata_out: dict[str, Any] = {}
        for s_name, s_recs in strata_records.items():
            active_recs = [r for r in s_recs if r[edge_key]["n_edges"] > 0]
            n_edges_s = sum(int(r[edge_key]["n_edges"]) for r in active_recs)
            n_flip_s = sum(int(r[edge_key]["n_flip_edges"]) for r in active_recs)
            flip_frac = float(n_flip_s / n_edges_s) if n_edges_s > 0 else 0.0

            cond_cis: dict[str, Any] = {}
            if len(active_recs) > 0:
                for cond_idx, base_cond in enumerate(key_conds):
                    shard_vecs_by_body: dict[str, list[list[float]]] = {}
                    edge_vecs_per_shard: list[np.ndarray] = []

                    for rec in active_recs:
                        vecs_map: dict[str, np.ndarray] = rec[edge_key]["vectors"]
                        bid = str(rec["target_body_id"])
                        if base_cond in vecs_map:
                            ev = vecs_map[base_cond]
                        else:
                            selected_donors = _select_primary_donors_for_shard(
                                rec["donor_pair_directions"],
                                has_any_cross_family=has_any_cross_family,
                            )
                            donor_evs = [
                                vecs_map[f"{base_cond}__{d_id}"]
                                for d_id in selected_donors
                                if f"{base_cond}__{d_id}" in vecs_map
                            ]
                            if not donor_evs:
                                continue
                            ev = np.mean(np.stack(donor_evs, axis=0), axis=0)

                        edge_vecs_per_shard.append(ev)
                        shard_means = np.mean(ev, axis=0)
                        shard_vecs_by_body.setdefault(bid, []).append(shard_means.tolist())

                    if not edge_vecs_per_shard:
                        continue

                    metric_cis: dict[str, Any] = {}
                    for m_idx, m_name in enumerate(
                        ("flip_target_cand_acc", "true_push", "margin_flip")
                    ):
                        shard_groups = [
                            np.asarray([row[m_idx] for row in rows], dtype=np.float64)
                            for _, rows in sorted(shard_vecs_by_body.items())
                        ]
                        edge_groups = [ev[:, m_idx] for ev in edge_vecs_per_shard]
                        boot_seed_s = int(seed) + cond_idx * 97 + m_idx * 13 + 1
                        boot_seed_e = int(seed) + cond_idx * 97 + m_idx * 13 + 5003
                        shard_ci = _stratified_bootstrap_mean_ci(
                            shard_groups, n_boot=10000, alpha=0.05, seed=boot_seed_s
                        )
                        edge_ci = _stratified_bootstrap_mean_ci(
                            edge_groups, n_boot=2000, alpha=0.05, seed=boot_seed_e
                        )
                        metric_cis[m_name] = {
                            "shard_ci": shard_ci,
                            "edge_ci": edge_ci,
                        }
                    cond_cis[base_cond] = metric_cis

            strata_out[s_name] = {
                "n_shards": int(len(active_recs)),
                "n_edges": int(n_edges_s),
                "n_flip_edges": int(n_flip_s),
                "flip_edge_fraction": flip_frac,
                "conditions": cond_cis,
            }
        effective_flip_counts_and_cis[mode_label] = {"strata": strata_out}

    # 4. loso_sensitivity
    loso_sensitivity: dict[str, Any] = {
        "all_scenarios": _build_loso_block(
            strata_records["ALL"],
            primary_alpha_tag=primary_alpha_tag,
            has_any_cross_family=has_any_cross_family,
            group_by="scenario",
        ),
        "high_readout_scenarios": _build_loso_block(
            strata_records["HIGH_READOUT"],
            primary_alpha_tag=primary_alpha_tag,
            has_any_cross_family=has_any_cross_family,
            group_by="scenario",
        ),
        "high_readout_shards": _build_loso_block(
            strata_records["HIGH_READOUT"],
            primary_alpha_tag=primary_alpha_tag,
            has_any_cross_family=has_any_cross_family,
            group_by="shard",
        ),
        "low_readout_scenarios": _build_loso_block(
            strata_records["LOW_READOUT"],
            primary_alpha_tag=primary_alpha_tag,
            has_any_cross_family=has_any_cross_family,
            group_by="scenario",
        ),
    }

    return {
        "true_push_summary": true_push_summary,
        "aggregation_weights_audit": aggregation_weights_audit,
        "effective_flip_edge_counts_and_cis": effective_flip_counts_and_cis,
        "loso_sensitivity": loso_sensitivity,
    }


def _average_metric_dicts(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if len(rows) == 0:
        return {}
    keys = sorted(rows[0].keys())
    return {k: _safe_mean([float(r[k]) for r in rows]) for k in keys}


def _split_donor_condition(cond_name: str) -> tuple[str, str | None]:
    if "__" in cond_name:
        base, donor = cond_name.split("__", 1)
        return base, donor
    return cond_name, None


def _parse_mode_tensor_entries(
    tensors: Mapping[str, np.ndarray],
    prefix: str,
) -> list[tuple[str, str, str, str]]:
    """Return sorted ``(cond_name, alpha_tag, lp_key, ent_key)`` for a mode prefix."""
    full_prefix = f"{prefix}__"
    suffix = "__cand_lp"
    entries: list[tuple[str, str, str, str]] = []
    for key in sorted(tensors.keys()):
        if not key.startswith(full_prefix) or not key.endswith(suffix):
            continue
        body = key[len(full_prefix) : -len(suffix)]
        if "__a" not in body:
            continue
        cond_name, alpha_tag = body.rsplit("__a", 1)
        ent_key = f"{full_prefix}{cond_name}__a{alpha_tag}__ent"
        if ent_key not in tensors:
            raise ValueError(f"Missing matching entropy tensor {ent_key!r} for {key!r}.")
        entries.append((cond_name, alpha_tag, key, ent_key))
    return entries


def _compute_shard_mode_metrics(
    tensors: Mapping[str, np.ndarray],
    prefix: str,
) -> dict[tuple[str, str], dict[str, float]]:
    entries = _parse_mode_tensor_entries(tensors, prefix)
    if len(entries) == 0:
        return {}

    zero_tag = alpha_to_tag(0.0)
    base_lp_key = f"{prefix}__no_intervention__a{zero_tag}__cand_lp"
    base_ent_key = f"{prefix}__no_intervention__a{zero_tag}__ent"
    if base_lp_key not in tensors or base_ent_key not in tensors:
        raise ValueError(f"Missing no_intervention baseline tensors for {prefix!r}.")

    src_key = f"{prefix}_src_cand_idx"
    dst_key = f"{prefix}_dst_cand_idx"
    flip_key = f"{prefix}_flip_mask"
    for rk in (src_key, dst_key, flip_key):
        if rk not in tensors:
            raise ValueError(f"Missing index tensor {rk!r} for {prefix!r}.")

    base_lp = tensors[base_lp_key]
    base_ent = tensors[base_ent_key]
    src_idx = tensors[src_key]
    dst_idx = tensors[dst_key]
    flip_mask = tensors[flip_key]

    out: dict[tuple[str, str], dict[str, float]] = {}
    for cond_name, alpha_tag, lp_key, ent_key in entries:
        out[(cond_name, alpha_tag)] = compute_steer_condition_metrics(
            tensors[lp_key],
            base_lp,
            tensors[ent_key],
            base_ent,
            src_idx,
            dst_idx,
            flip_mask,
        )
    return out


def _aggregate_mode_buckets(
    shard_records: Sequence[dict[str, Any]],
    *,
    mode_key: str,
    primary_alpha_tag: str,
    zero_alpha_tag: str,
) -> dict[str, Any]:
    """Aggregate per-shard condition metrics into overall, group, pair, body, algebra, and alpha views."""
    # Buckets at primary alpha (and no_intervention at 0.0).
    non_donor_all: dict[str, list[dict[str, float]]] = {}
    donor_by_group: dict[str, dict[str, list[dict[str, float]]]] = {}
    donor_all_pairs: dict[str, list[dict[str, float]]] = {}
    non_donor_by_group: dict[str, dict[str, list[dict[str, float]]]] = {}

    by_pair: dict[str, dict[str, list[dict[str, float]]]] = {}
    by_target_body: dict[str, dict[str, list[dict[str, float]]]] = {}
    by_algebra: dict[str, dict[str, list[dict[str, float]]]] = {}
    alpha_sweep: dict[str, dict[str, list[dict[str, float]]]] = {}

    for rec in shard_records:
        metrics_map: dict[tuple[str, str], dict[str, float]] = rec[mode_key]
        if len(metrics_map) == 0:
            continue
        target_body = str(rec["target_body_id"])
        alg_cls = str(rec["algebra_class"] or "unknown")
        pair_dirs: Mapping[str, Mapping[str, str]] = rec["donor_pair_directions"]

        # Groups present on this shard (for attaching symmetric non-donor controls to each group).
        shard_groups: set[str] = set()
        for info in pair_dirs.values():
            pt = str(info.get("pair_type", "unknown"))
            dr = str(info.get("direction", "unknown"))
            shard_groups.add(pt)
            if pt == "cross_family" and dr != "unknown":
                shard_groups.add(dr)

        for (cond_name, a_tag), m_dict in metrics_map.items():
            base_cond, donor_id = _split_donor_condition(cond_name)

            # Alpha sweep collection (for donor-parameterized conditions, restrict to cross_family if available).
            if donor_id is None:
                alpha_sweep.setdefault(base_cond, {}).setdefault(a_tag, []).append(m_dict)
            else:
                pinfo = pair_dirs.get(donor_id, {})
                if pinfo.get("pair_type") in ("cross_family", "unknown", None):
                    alpha_sweep.setdefault(base_cond, {}).setdefault(a_tag, []).append(
                        m_dict
                    )

            is_primary = (base_cond == "no_intervention" and a_tag == zero_alpha_tag) or (
                base_cond != "no_intervention" and a_tag == primary_alpha_tag
            )
            if not is_primary:
                continue

            if donor_id is None:
                non_donor_all.setdefault(base_cond, []).append(m_dict)
                by_target_body.setdefault(target_body, {}).setdefault(base_cond, []).append(
                    m_dict
                )
                by_algebra.setdefault(alg_cls, {}).setdefault(base_cond, []).append(m_dict)
                for grp in shard_groups:
                    non_donor_by_group.setdefault(grp, {}).setdefault(base_cond, []).append(
                        m_dict
                    )
                for d_id in pair_dirs.keys():
                    pair_label = f"{d_id}->{target_body}"
                    by_pair.setdefault(pair_label, {}).setdefault(base_cond, []).append(
                        m_dict
                    )
            else:
                pinfo = pair_dirs.get(donor_id, {})
                pt = str(pinfo.get("pair_type", "unknown"))
                dr = str(pinfo.get("direction", "unknown"))
                pair_label = f"{donor_id}->{target_body}"

                donor_all_pairs.setdefault(base_cond, []).append(m_dict)
                donor_by_group.setdefault(pt, {}).setdefault(base_cond, []).append(m_dict)
                if pt == "cross_family" and dr != "unknown":
                    donor_by_group.setdefault(dr, {}).setdefault(base_cond, []).append(
                        m_dict
                    )
                by_pair.setdefault(pair_label, {}).setdefault(base_cond, []).append(m_dict)
                if pt in ("cross_family", "unknown"):
                    by_target_body.setdefault(target_body, {}).setdefault(
                        base_cond, []
                    ).append(m_dict)
                    by_algebra.setdefault(alg_cls, {}).setdefault(base_cond, []).append(
                        m_dict
                    )

    # Primary summary dictionary: non-donor controls + cross_family donor metrics (fallback all pairs).
    summary: dict[str, dict[str, float]] = {}
    for cond, rows in sorted(non_donor_all.items()):
        summary[cond] = _average_metric_dicts(rows)

    donor_primary_source = (
        donor_by_group["cross_family"]
        if "cross_family" in donor_by_group and len(donor_by_group["cross_family"]) > 0
        else donor_all_pairs
    )
    for cond, rows in sorted(donor_primary_source.items()):
        summary[cond] = _average_metric_dicts(rows)

    by_group_out: dict[str, dict[str, dict[str, float]]] = {}
    all_group_names = sorted(set(donor_by_group.keys()) | set(non_donor_by_group.keys()))
    for grp in all_group_names:
        merged: dict[str, dict[str, float]] = {}
        for cond, rows in sorted(non_donor_by_group.get(grp, {}).items()):
            merged[cond] = _average_metric_dicts(rows)
        for cond, rows in sorted(donor_by_group.get(grp, {}).items()):
            merged[cond] = _average_metric_dicts(rows)
        by_group_out[grp] = merged

    by_pair_out = {
        pair: {cond: _average_metric_dicts(rows) for cond, rows in sorted(cmap.items())}
        for pair, cmap in sorted(by_pair.items())
    }
    by_target_out = {
        bid: {cond: _average_metric_dicts(rows) for cond, rows in sorted(cmap.items())}
        for bid, cmap in sorted(by_target_body.items())
    }
    by_alg_out = {
        alg: {cond: _average_metric_dicts(rows) for cond, rows in sorted(cmap.items())}
        for alg, cmap in sorted(by_algebra.items())
    }
    alpha_sweep_out = {
        cond: {
            a_tag: _average_metric_dicts(rows) for a_tag, rows in sorted(amap.items())
        }
        for cond, amap in sorted(alpha_sweep.items())
    }

    return {
        "summary": summary,
        "by_group": by_group_out,
        "by_pair": by_pair_out,
        "by_target_body": by_target_out,
        "by_algebra": by_alg_out,
        "alpha_sweep": alpha_sweep_out,
    }


def aggregate_steer_shards(
    scenarios: Sequence[ScenarioSpec],
    shard_results_by_body_scenario: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    body_families: Mapping[str, str] | None = None,
    config: SheafSteerConfig | None = None,
) -> dict[str, Any]:
    """Pure-NumPy Stage 2 aggregator turning Stage 1 steering shards into summary + gates."""
    if isinstance(scenarios, (str, bytes)) or not isinstance(scenarios, Sequence) or len(scenarios) == 0:
        raise ValueError("scenarios must be a non-empty sequence of ScenarioSpec instances.")
    if (
        not isinstance(shard_results_by_body_scenario, Mapping)
        or len(shard_results_by_body_scenario) == 0
    ):
        raise ValueError("shard_results_by_body_scenario must be a non-empty mapping.")

    cfg = SheafSteerConfig() if config is None else config
    if not isinstance(cfg, SheafSteerConfig):
        raise ValueError("config must be a SheafSteerConfig instance or None.")

    sc_by_id: dict[str, ScenarioSpec] = {}
    pool_counts: dict[str, int] = {p: 0 for p in POOL_NAMES}
    for sc in scenarios:
        if not isinstance(sc, ScenarioSpec):
            raise ValueError("All elements of scenarios must be ScenarioSpec instances.")
        sc_by_id[sc.scenario_id] = sc
        pinfo = classify_scenario_pool(
            sc, min_class_count_threshold=cfg.min_class_count_threshold
        )
        pool_counts[pinfo["pool"]] = pool_counts.get(pinfo["pool"], 0) + 1

    # Infer body_families from metadata when omitted.
    inferred_families: dict[str, str] = (
        {str(k): str(v) for k, v in body_families.items()}
        if body_families is not None
        else {}
    )
    for bid, sc_map in shard_results_by_body_scenario.items():
        if str(bid) not in inferred_families:
            for shard in sc_map.values():
                meta = shard.get("metadata", {})
                fam = meta.get("body_family")
                if isinstance(fam, str) and fam.strip():
                    inferred_families[str(bid)] = fam.strip()
                    break

    primary_tag = alpha_to_tag(cfg.primary_alpha)
    zero_tag = alpha_to_tag(0.0)

    shard_records: list[dict[str, Any]] = []
    max_overlap = 0.0
    min_edge_cov = 1.0
    max_hook_diff = 0.0
    min_shard_cos = 1.0
    fallback_hook_count = 0
    any_low_prec = False
    total_s2s_edges = 0
    total_s2s_flip_edges = 0
    total_two_step_paths = 0
    scenarios_covered: set[str] = set()
    bodies_covered: set[str] = set()

    for body_id, sc_map in sorted(shard_results_by_body_scenario.items()):
        bid = str(body_id)
        if not isinstance(sc_map, Mapping) or len(sc_map) == 0:
            raise ValueError(f"Empty scenario map for body {bid!r}.")
        bodies_covered.add(bid)

        for sc_id, shard in sorted(sc_map.items()):
            sid = str(sc_id)
            if sid not in sc_by_id:
                raise ValueError(
                    f"Shard scenario_id {sid!r} not found in provided scenarios."
                )
            sc = sc_by_id[sid]
            scenarios_covered.add(sid)

            tensors = shard.get("tensors")
            meta = shard.get("metadata")
            if not isinstance(tensors, Mapping) or not isinstance(meta, Mapping):
                raise ValueError(
                    f"Shard ({bid!r}, {sid!r}) must contain 'tensors' and 'metadata' mappings."
                )

            mode_a_metrics = _compute_shard_mode_metrics(tensors, "mode_a")
            mode_a2s_metrics = _compute_shard_mode_metrics(tensors, "mode_a2s")
            mode_b_metrics = _compute_shard_mode_metrics(tensors, "mode_b")
            if len(mode_a_metrics) == 0 or len(mode_b_metrics) == 0:
                raise ValueError(
                    f"Shard ({bid!r}, {sid!r}) is missing Mode A or Mode B metrics."
                )

            hyg = meta.get("hygiene", {})
            max_overlap = max(
                max_overlap, float(hyg.get("max_group_overlap_ratio", 0.0))
            )
            min_edge_cov = min(
                min_edge_cov, float(hyg.get("min_train_edge_coverage_s2s", 0.0))
            )
            total_s2s_edges += int(hyg.get("n_edges", 0))
            total_s2s_flip_edges += int(hyg.get("n_flip_edges", 0))
            total_two_step_paths += int(hyg.get("n_two_step_paths", 0))

            hook_fid = meta.get("hook_fidelity", {})
            max_hook_diff = max(
                max_hook_diff, float(hook_fid.get("max_hook_logit_abs_diff", 0.0))
            )
            min_shard_cos = min(
                min_shard_cos, float(hook_fid.get("min_shard_cosine", 1.0))
            )
            if bool(hook_fid.get("used_fallback_hook", False)):
                fallback_hook_count += 1
            dtype_used = str(hook_fid.get("dtype_used", "float32")).lower()
            if "bf16" in dtype_used or "bfloat16" in dtype_used or "float16" in dtype_used or "fp16" in dtype_used:
                any_low_prec = True

            # Determine donor pair directions dynamically.
            donor_ids = [str(d) for d in meta.get("donor_body_ids", ())]
            if len(donor_ids) == 0:
                inferred_donors: set[str] = set()
                for c_name, _ in mode_a_metrics.keys():
                    _, d_id = _split_donor_condition(c_name)
                    if d_id is not None:
                        inferred_donors.add(d_id)
                donor_ids = sorted(inferred_donors)

            meta_pair_dirs = meta.get("donor_pair_directions")
            pair_dirs: dict[str, dict[str, str]] = {}
            for d_id in donor_ids:
                if (
                    inferred_families
                    and d_id in inferred_families
                    and bid in inferred_families
                ):
                    pair_dirs[d_id] = _classify_donor_pair_direction(
                        d_id, bid, inferred_families
                    )
                elif isinstance(meta_pair_dirs, Mapping) and d_id in meta_pair_dirs:
                    pair_dirs[d_id] = {
                        str(k): str(v) for k, v in meta_pair_dirs[d_id].items()
                    }
                else:
                    pair_dirs[d_id] = _classify_donor_pair_direction(
                        d_id, bid, inferred_families
                    )

            if "base_native_correct" in tensors:
                base_corr = np.asarray(tensors["base_native_correct"], dtype=np.float64)
                base_native_acc = float(np.mean(base_corr)) if base_corr.size > 0 else 0.0
            else:
                base_native_acc = float(meta.get("base_native_acc", 0.0))

            edge_stats_1step = _extract_shard_edge_stats(
                tensors,
                "mode_a",
                primary_tag=primary_tag,
                zero_tag=zero_tag,
                allowed_base_conds=set(_AUDIT_KEY_CONDITIONS_1STEP),
            )
            edge_stats_2step = _extract_shard_edge_stats(
                tensors,
                "mode_a2s",
                primary_tag=primary_tag,
                zero_tag=zero_tag,
                allowed_base_conds=set(_AUDIT_KEY_CONDITIONS_2STEP),
            )

            shard_records.append(
                {
                    "target_body_id": bid,
                    "scenario_id": sid,
                    "algebra_class": sc.algebra_class,
                    "donor_pair_directions": pair_dirs,
                    "base_native_acc": base_native_acc,
                    "mode_a": mode_a_metrics,
                    "mode_a2s": mode_a2s_metrics,
                    "mode_b": mode_b_metrics,
                    "edge_stats_1step": edge_stats_1step,
                    "edge_stats_2step": edge_stats_2step,
                }
            )

    agg_a = _aggregate_mode_buckets(
        shard_records,
        mode_key="mode_a",
        primary_alpha_tag=primary_tag,
        zero_alpha_tag=zero_tag,
    )
    agg_a2s = _aggregate_mode_buckets(
        shard_records,
        mode_key="mode_a2s",
        primary_alpha_tag=primary_tag,
        zero_alpha_tag=zero_tag,
    )
    agg_b = _aggregate_mode_buckets(
        shard_records,
        mode_key="mode_b",
        primary_alpha_tag=primary_tag,
        zero_alpha_tag=zero_tag,
    )

    # Readout stratification (high_base_readout vs low_base_readout + Pearson/Spearman).
    per_shard_readout: list[dict[str, Any]] = []
    for rec in shard_records:
        ma = rec["mode_a"]
        mb = rec["mode_b"]
        pair_dirs = rec["donor_pair_directions"]

        self_a_mf = float(ma[("self_sheaf", primary_tag)]["margin_flip"])
        self_a_acc = float(ma[("self_sheaf", primary_tag)]["flip_target_cand_acc"])
        self_a_tp = float(ma[("self_sheaf", primary_tag)]["true_push"])
        oracle_full_entry = ma.get(("oracle_full", primary_tag), {})
        oracle_full_a_mf = float(oracle_full_entry.get("margin_flip", 0.0))
        oracle_full_a_acc = float(oracle_full_entry.get("flip_target_cand_acc", 0.0))
        oracle_full_a_tp = float(oracle_full_entry.get("true_push", 0.0))
        base_b_acc = float(mb[("no_intervention", zero_tag)]["target_cand_acc"])
        self_b_acc = float(mb[("self_sheaf_repair", primary_tag)]["target_cand_acc"])
        self_b_gain = self_b_acc - base_b_acc

        xa_a_mfs: list[float] = []
        xa_a_accs: list[float] = []
        xa_a_tps: list[float] = []
        xa_b_accs: list[float] = []
        for d_id, pinfo in pair_dirs.items():
            if pinfo.get("pair_type") not in ("cross_family", "unknown"):
                continue
            k_a = (f"cross_arch_transfer__{d_id}", primary_tag)
            if k_a in ma:
                xa_a_mfs.append(float(ma[k_a]["margin_flip"]))
                xa_a_accs.append(float(ma[k_a]["flip_target_cand_acc"]))
                xa_a_tps.append(float(ma[k_a]["true_push"]))
            k_b = (f"cross_arch_transfer_repair__{d_id}", primary_tag)
            if k_b in mb:
                xa_b_accs.append(float(mb[k_b]["target_cand_acc"]))

        xarch_a_mf = _safe_mean(xa_a_mfs) if xa_a_mfs else 0.0
        xarch_a_acc = _safe_mean(xa_a_accs) if xa_a_accs else 0.0
        xarch_a_tp = _safe_mean(xa_a_tps) if xa_a_tps else 0.0
        xarch_b_acc = _safe_mean(xa_b_accs) if xa_b_accs else base_b_acc
        xarch_b_gain = xarch_b_acc - base_b_acc

        per_shard_readout.append(
            {
                "target_body_id": rec["target_body_id"],
                "scenario_id": rec["scenario_id"],
                "base_native_acc": float(rec["base_native_acc"]),
                "mode_a_self_margin_flip": self_a_mf,
                "mode_a_self_flip_acc": self_a_acc,
                "mode_a_self_true_push": self_a_tp,
                "mode_a_xarch_margin_flip": xarch_a_mf,
                "mode_a_xarch_flip_acc": xarch_a_acc,
                "mode_a_xarch_true_push": xarch_a_tp,
                "mode_a_oracle_full_margin_flip": oracle_full_a_mf,
                "mode_a_oracle_full_flip_acc": oracle_full_a_acc,
                "mode_a_oracle_full_true_push": oracle_full_a_tp,
                "mode_b_base_acc": base_b_acc,
                "mode_b_self_acc": self_b_acc,
                "mode_b_self_acc_gain": self_b_gain,
                "mode_b_xarch_acc": xarch_b_acc,
                "mode_b_xarch_acc_gain": xarch_b_gain,
            }
        )

    thr = float(cfg.high_base_readout_threshold)
    high_rows = [r for r in per_shard_readout if r["base_native_acc"] >= thr]
    low_rows = [r for r in per_shard_readout if r["base_native_acc"] < thr]

    def _summarize_stratum(rows: Sequence[dict[str, Any]]) -> dict[str, float | int]:
        if len(rows) == 0:
            return {
                "n_shards": 0,
                "mean_base_native_acc": 0.0,
                "mode_a_self_margin_flip": 0.0,
                "mode_a_xarch_margin_flip": 0.0,
                "mode_a_self_flip_acc": 0.0,
                "mode_a_xarch_flip_acc": 0.0,
                "mode_a_self_true_push": 0.0,
                "mode_a_xarch_true_push": 0.0,
                "mode_a_oracle_full_margin_flip": 0.0,
                "mode_a_oracle_full_flip_acc": 0.0,
                "mode_a_oracle_full_true_push": 0.0,
                "mode_b_self_acc_gain": 0.0,
                "mode_b_xarch_acc_gain": 0.0,
            }
        return {
            "n_shards": int(len(rows)),
            "mean_base_native_acc": _safe_mean([r["base_native_acc"] for r in rows]),
            "mode_a_self_margin_flip": _safe_mean(
                [r["mode_a_self_margin_flip"] for r in rows]
            ),
            "mode_a_xarch_margin_flip": _safe_mean(
                [r["mode_a_xarch_margin_flip"] for r in rows]
            ),
            "mode_a_self_flip_acc": _safe_mean(
                [r["mode_a_self_flip_acc"] for r in rows]
            ),
            "mode_a_xarch_flip_acc": _safe_mean(
                [r["mode_a_xarch_flip_acc"] for r in rows]
            ),
            "mode_a_self_true_push": _safe_mean(
                [r["mode_a_self_true_push"] for r in rows]
            ),
            "mode_a_xarch_true_push": _safe_mean(
                [r["mode_a_xarch_true_push"] for r in rows]
            ),
            "mode_a_oracle_full_margin_flip": _safe_mean(
                [r["mode_a_oracle_full_margin_flip"] for r in rows]
            ),
            "mode_a_oracle_full_flip_acc": _safe_mean(
                [r["mode_a_oracle_full_flip_acc"] for r in rows]
            ),
            "mode_a_oracle_full_true_push": _safe_mean(
                [r["mode_a_oracle_full_true_push"] for r in rows]
            ),
            "mode_b_self_acc_gain": _safe_mean(
                [r["mode_b_self_acc_gain"] for r in rows]
            ),
            "mode_b_xarch_acc_gain": _safe_mean(
                [r["mode_b_xarch_acc_gain"] for r in rows]
            ),
        }

    base_accs_vec = [r["base_native_acc"] for r in per_shard_readout]
    readout_stratification = {
        "threshold": thr,
        "high_base_readout": _summarize_stratum(high_rows),
        "low_base_readout": _summarize_stratum(low_rows),
        "correlations": {
            "base_acc_vs_mode_a_self_margin_flip": _safe_pearson_and_spearman(
                base_accs_vec, [r["mode_a_self_margin_flip"] for r in per_shard_readout]
            ),
            "base_acc_vs_mode_a_xarch_margin_flip": _safe_pearson_and_spearman(
                base_accs_vec, [r["mode_a_xarch_margin_flip"] for r in per_shard_readout]
            ),
            "base_acc_vs_mode_b_self_acc_gain": _safe_pearson_and_spearman(
                base_accs_vec, [r["mode_b_self_acc_gain"] for r in per_shard_readout]
            ),
            "base_acc_vs_mode_b_xarch_acc_gain": _safe_pearson_and_spearman(
                base_accs_vec, [r["mode_b_xarch_acc_gain"] for r in per_shard_readout]
            ),
        },
        "per_shard": per_shard_readout,
    }

    hook_tol = (
        float(cfg.gate_max_hook_logit_diff_bf16)
        if any_low_prec
        else float(cfg.gate_max_hook_logit_diff_fp32)
    )
    n_primary = int(pool_counts.get("primary_state_normal", 0))
    n_excluded = int(pool_counts.get("excluded_degenerate", 0))

    hygiene: dict[str, Any] = {
        "n_primary_scenarios": n_primary,
        "n_excluded_scenarios": n_excluded,
        "n_scenarios_covered": int(len(scenarios_covered)),
        "n_bodies": int(len(bodies_covered)),
        "n_shards": int(len(shard_records)),
        "total_s2s_edges": int(total_s2s_edges),
        "total_s2s_flip_edges": int(total_s2s_flip_edges),
        "total_two_step_paths": int(total_two_step_paths),
        "max_group_overlap_ratio": float(max_overlap),
        "min_train_edge_coverage_s2s": float(min_edge_cov),
        "max_hook_logit_abs_diff": float(max_hook_diff),
        "min_shard_cosine": float(min_shard_cos),
        "used_fallback_hook_count": int(fallback_hook_count),
        "any_low_precision_dtype": bool(any_low_prec),
        "hook_logit_diff_tolerance": float(hook_tol),
        "all_metrics_finite": True,
    }

    statistical_audit = _build_statistical_audit(
        shard_records,
        primary_alpha_tag=primary_tag,
        zero_alpha_tag=zero_tag,
        readout_threshold=thr,
        seed=int(cfg.seed),
    )

    aggregated: dict[str, Any] = {
        "schema_version": SHEAF_STEER_SUMMARY_SCHEMA_VERSION,
        "analysis_version": SHEAF_STEER_ANALYSIS_VERSION,
        "config": cfg.to_dict(),
        "body_ids": sorted(bodies_covered),
        "body_families": dict(sorted(inferred_families.items())),
        "scenario_ids": sorted(scenarios_covered),
        "pool_counts": pool_counts,
        "hygiene": hygiene,
        "mode_a": agg_a["summary"],
        "mode_a_by_group": agg_a["by_group"],
        "mode_a_by_pair": agg_a["by_pair"],
        "mode_a_by_target_body": agg_a["by_target_body"],
        "mode_a_by_algebra": agg_a["by_algebra"],
        "mode_a_alpha_sweep": agg_a["alpha_sweep"],
        "mode_a2s": agg_a2s["summary"],
        "mode_a2s_by_group": agg_a2s["by_group"],
        "mode_a2s_by_pair": agg_a2s["by_pair"],
        "mode_a2s_by_algebra": agg_a2s["by_algebra"],
        "mode_b": agg_b["summary"],
        "mode_b_by_group": agg_b["by_group"],
        "mode_b_by_pair": agg_b["by_pair"],
        "mode_b_by_target_body": agg_b["by_target_body"],
        "mode_b_by_algebra": agg_b["by_algebra"],
        "mode_b_alpha_sweep": agg_b["alpha_sweep"],
        "readout_stratification": readout_stratification,
        "statistical_audit": statistical_audit,
    }

    all_finite = _all_nested_numbers_finite(aggregated)
    aggregated["hygiene"]["all_metrics_finite"] = bool(all_finite)
    aggregated["gates"] = evaluate_exp17d_gates(aggregated, config=cfg)
    return aggregated


def _get_metric(
    section: Mapping[str, Any],
    cond: str,
    metric: str,
) -> float | None:
    entry = section.get(cond)
    if not isinstance(entry, Mapping):
        return None
    val = entry.get(metric)
    if not _is_finite_number(val):
        return None
    return float(val)


def evaluate_exp17d_gates(
    aggregated: Mapping[str, Any],
    *,
    config: SheafSteerConfig | None = None,
) -> dict[str, Any]:
    """Evaluate pre-registered exp17d decision gates ``E17D-G1..G5`` without softening."""
    if not isinstance(aggregated, Mapping):
        raise ValueError("aggregated must be a mapping.")
    cfg = SheafSteerConfig() if config is None else config
    if not isinstance(cfg, SheafSteerConfig):
        raise ValueError("config must be a SheafSteerConfig instance or None.")

    hyg = aggregated.get("hygiene", {})
    mode_a = aggregated.get("mode_a", {})
    mode_a_by_group = aggregated.get("mode_a_by_group", {})
    mode_b = aggregated.get("mode_b", {})

    # --- E17D-G1: Hook Fidelity & Hygiene ---
    any_low_prec = bool(hyg.get("any_low_precision_dtype", False))
    hook_tol = (
        float(cfg.gate_max_hook_logit_diff_bf16)
        if any_low_prec
        else float(cfg.gate_max_hook_logit_diff_fp32)
    )
    max_ov = hyg.get("max_group_overlap_ratio")
    min_cov = hyg.get("min_train_edge_coverage_s2s")
    n_prim = hyg.get("n_primary_scenarios", 0)
    n_excl = hyg.get("n_excluded_scenarios", 0)
    all_fin = bool(hyg.get("all_metrics_finite", False)) and _all_nested_numbers_finite(
        {"mode_a": mode_a, "mode_b": mode_b}
    )
    max_hdiff = hyg.get("max_hook_logit_abs_diff")
    min_cos = hyg.get("min_shard_cosine")

    oracle_mf = _get_metric(mode_a, "oracle_subspace_k8", "margin_flip")
    oracle_acc = _get_metric(mode_a, "oracle_subspace_k8", "flip_target_cand_acc")
    base_a_acc = _get_metric(mode_a, "no_intervention", "flip_target_cand_acc")

    g1_checks = {
        "zero_group_overlap": _is_finite_number(max_ov) and float(max_ov) == 0.0,
        "full_s2s_train_edge_coverage": _is_finite_number(min_cov)
        and float(min_cov) == 1.0,
        "primary_scenarios_present": isinstance(n_prim, (int, np.integer))
        and not isinstance(n_prim, bool)
        and int(n_prim) >= 1,
        "zero_excluded_scenarios": isinstance(n_excl, (int, np.integer))
        and not isinstance(n_excl, bool)
        and int(n_excl) == 0,
        "all_metrics_finite": bool(all_fin),
        "hook_logit_diff_within_tol": _is_finite_number(max_hdiff)
        and float(max_hdiff) <= hook_tol,
        "shard_cosine_within_tol": _is_finite_number(min_cos)
        and float(min_cos) >= float(cfg.gate_min_shard_cosine),
        "oracle_subspace_positive_margin_flip": oracle_mf is not None and oracle_mf > 0.0,
        "oracle_subspace_beats_no_intervention_acc": oracle_acc is not None
        and base_a_acc is not None
        and oracle_acc > base_a_acc,
    }
    g1_pass = all(g1_checks.values())

    # --- E17D-G2: Mode A Self-Sheaf Causal Steering ---
    self_mf = _get_metric(mode_a, "self_sheaf", "margin_flip")
    rew_mf = _get_metric(mode_a, "rewired_action_null", "margin_flip")
    rand_mf = _get_metric(mode_a, "norm_matched_random", "margin_flip")
    l0_mf = _get_metric(mode_a, "layer0_donor_transfer", "margin_flip")

    self_acc = _get_metric(mode_a, "self_sheaf", "flip_target_cand_acc")
    rew_acc = _get_metric(mode_a, "rewired_action_null", "flip_target_cand_acc")
    rand_acc = _get_metric(mode_a, "norm_matched_random", "flip_target_cand_acc")

    g2_checks = {
        "self_margin_flip_positive": self_mf is not None and self_mf > 0.0,
        "self_beats_rewired_margin_flip": self_mf is not None
        and rew_mf is not None
        and self_mf > rew_mf,
        "self_beats_random_margin_flip": self_mf is not None
        and rand_mf is not None
        and self_mf > rand_mf,
        "self_beats_layer0_margin_flip": self_mf is not None
        and l0_mf is not None
        and self_mf > l0_mf,
        "self_beats_no_intervention_acc": self_acc is not None
        and base_a_acc is not None
        and self_acc > base_a_acc,
        "self_beats_rewired_acc": self_acc is not None
        and rew_acc is not None
        and self_acc > rew_acc,
        "self_beats_random_acc": self_acc is not None
        and rand_acc is not None
        and self_acc > rand_acc,
    }
    g2_pass = all(g2_checks.values())

    # --- E17D-G3: Mode A Cross-Architecture Zero-Shot Steering ---
    cf_sec = (
        mode_a_by_group["cross_family"]
        if isinstance(mode_a_by_group, Mapping) and "cross_family" in mode_a_by_group
        else mode_a
    )
    xa_mf = _get_metric(cf_sec, "cross_arch_transfer", "margin_flip")
    cf_base_mf = _get_metric(cf_sec, "no_intervention", "margin_flip")
    cf_unaligned_mf = _get_metric(cf_sec, "unaligned_donor", "margin_flip")
    cf_shuf_mf = _get_metric(cf_sec, "shuffled_gauge_null", "margin_flip")
    cf_rew_mf = _get_metric(cf_sec, "rewired_action_null", "margin_flip")
    cf_rand_mf = _get_metric(cf_sec, "norm_matched_random", "margin_flip")
    cf_l0_mf = _get_metric(cf_sec, "layer0_donor_transfer", "margin_flip")

    xa_acc = _get_metric(cf_sec, "cross_arch_transfer", "flip_target_cand_acc")
    cf_base_acc = _get_metric(cf_sec, "no_intervention", "flip_target_cand_acc")
    cf_rew_acc = _get_metric(cf_sec, "rewired_action_null", "flip_target_cand_acc")
    cf_shuf_acc = _get_metric(cf_sec, "shuffled_gauge_null", "flip_target_cand_acc")

    g3_checks = {
        "xarch_margin_flip_positive": xa_mf is not None and xa_mf > 0.0,
        "xarch_beats_no_intervention_mf": xa_mf is not None
        and cf_base_mf is not None
        and xa_mf > cf_base_mf,
        "xarch_beats_unaligned_mf": xa_mf is not None
        and cf_unaligned_mf is not None
        and xa_mf > cf_unaligned_mf,
        "xarch_beats_shuffled_gauge_mf": xa_mf is not None
        and cf_shuf_mf is not None
        and xa_mf > cf_shuf_mf,
        "xarch_beats_rewired_mf": xa_mf is not None
        and cf_rew_mf is not None
        and xa_mf > cf_rew_mf,
        "xarch_beats_random_mf": xa_mf is not None
        and cf_rand_mf is not None
        and xa_mf > cf_rand_mf,
        "xarch_beats_layer0_mf": xa_mf is not None
        and cf_l0_mf is not None
        and xa_mf > cf_l0_mf,
        "xarch_beats_no_intervention_acc": xa_acc is not None
        and cf_base_acc is not None
        and xa_acc > cf_base_acc,
        "xarch_beats_rewired_acc": xa_acc is not None
        and cf_rew_acc is not None
        and xa_acc > cf_rew_acc,
        "xarch_beats_shuffled_gauge_acc": xa_acc is not None
        and cf_shuf_acc is not None
        and xa_acc > cf_shuf_acc,
    }
    g3_pass = all(g3_checks.values())

    # --- E17D-G4: Mode B Live Action Repair ---
    b_base_acc = _get_metric(mode_b, "no_intervention", "target_cand_acc")
    b_ms_acc = _get_metric(mode_b, "mean_shift_only", "target_cand_acc")
    b_rew_acc = _get_metric(mode_b, "rewired_action_null_repair", "target_cand_acc")
    b_self_acc = _get_metric(mode_b, "self_sheaf_repair", "target_cand_acc")
    b_xa_acc = _get_metric(mode_b, "cross_arch_transfer_repair", "target_cand_acc")

    b_xa_lpg = _get_metric(mode_b, "cross_arch_transfer_repair", "target_logprob_gain")
    b_ms_lpg = _get_metric(mode_b, "mean_shift_only", "target_logprob_gain")
    b_rew_lpg = _get_metric(mode_b, "rewired_action_null_repair", "target_logprob_gain")

    g4_checks = {
        "xarch_repair_beats_no_intervention_acc": b_xa_acc is not None
        and b_base_acc is not None
        and b_xa_acc > b_base_acc,
        "xarch_repair_beats_mean_shift_acc": b_xa_acc is not None
        and b_ms_acc is not None
        and b_xa_acc > b_ms_acc,
        "xarch_repair_beats_rewired_acc": b_xa_acc is not None
        and b_rew_acc is not None
        and b_xa_acc > b_rew_acc,
        "self_repair_beats_no_intervention_acc": b_self_acc is not None
        and b_base_acc is not None
        and b_self_acc > b_base_acc,
        "self_repair_beats_mean_shift_acc": b_self_acc is not None
        and b_ms_acc is not None
        and b_self_acc > b_ms_acc,
        "self_repair_beats_rewired_acc": b_self_acc is not None
        and b_rew_acc is not None
        and b_self_acc > b_rew_acc,
        "xarch_repair_positive_logprob_gain": b_xa_lpg is not None and b_xa_lpg > 0.0,
        "xarch_repair_beats_mean_shift_logprob_gain": b_xa_lpg is not None
        and b_ms_lpg is not None
        and b_xa_lpg > b_ms_lpg,
        "xarch_repair_beats_rewired_logprob_gain": b_xa_lpg is not None
        and b_rew_lpg is not None
        and b_xa_lpg > b_rew_lpg,
    }
    g4_pass = all(g4_checks.values())

    # --- E17D-G5: Cross-Arch Bidirectional & Fluency Safety ---
    n_bodies = int(hyg.get("n_bodies", 0)) if _is_finite_number(hyg.get("n_bodies", 0)) else 0
    cross_dir_keys = sorted(
        k
        for k in (mode_a_by_group.keys() if isinstance(mode_a_by_group, Mapping) else ())
        if "_to_" in str(k)
        and str(k).split("_to_", 1)[0] != str(k).split("_to_", 1)[1]
    )
    min_req_dirs = 2 if n_bodies >= 3 else 1
    dir_checks: dict[str, bool] = {
        "required_cross_family_directions_present": len(cross_dir_keys) >= min_req_dirs
    }
    for d_key in cross_dir_keys:
        d_sec = mode_a_by_group[d_key]
        d_xa_mf = _get_metric(d_sec, "cross_arch_transfer", "margin_flip")
        d_rew_mf = _get_metric(d_sec, "rewired_action_null", "margin_flip")
        d_shuf_mf = _get_metric(d_sec, "shuffled_gauge_null", "margin_flip")
        dir_checks[f"{d_key}_positive_and_beats_nulls"] = (
            d_xa_mf is not None
            and d_rew_mf is not None
            and d_shuf_mf is not None
            and d_xa_mf > 0.0
            and d_xa_mf > d_rew_mf
            and d_xa_mf > d_shuf_mf
        )

    xa_ent_shift = _get_metric(cf_sec, "cross_arch_transfer", "entropy_shift_abs")
    self_ent_shift = _get_metric(mode_a, "self_sheaf", "entropy_shift_abs")
    b_xa_ent_shift = _get_metric(
        mode_b, "cross_arch_transfer_repair", "entropy_shift_abs"
    )
    max_ent = float(cfg.gate_max_entropy_shift)

    g5_checks: dict[str, bool] = {
        **dir_checks,
        "xarch_mode_a_fluency_safe": xa_ent_shift is not None
        and xa_ent_shift <= max_ent,
        "self_mode_a_fluency_safe": self_ent_shift is not None
        and self_ent_shift <= max_ent,
        "xarch_mode_b_fluency_safe": b_xa_ent_shift is not None
        and b_xa_ent_shift <= max_ent,
    }
    g5_pass = all(g5_checks.values())

    sci_flags = (g2_pass, g3_pass, g4_pass, g5_pass)
    n_sci_passed = int(sum(1 for f in sci_flags if f))

    if not g1_pass:
        verdict = "INVALID"
    elif n_sci_passed >= 3 and g3_pass:
        verdict = "STRONG_GO"
    elif n_sci_passed >= 1:
        verdict = "PARTIAL_GO"
    else:
        verdict = "PIVOT"

    return {
        "verdict": verdict,
        "n_scientific_gates_passed": n_sci_passed,
        "gates": {
            "E17D-G1": {
                "name": "hook_fidelity_and_hygiene",
                "passed": bool(g1_pass),
                "checks": g1_checks,
            },
            "E17D-G2": {
                "name": "mode_a_self_sheaf_causal_steering",
                "passed": bool(g2_pass),
                "checks": g2_checks,
            },
            "E17D-G3": {
                "name": "mode_a_cross_arch_zero_shot_steering",
                "passed": bool(g3_pass),
                "checks": g3_checks,
            },
            "E17D-G4": {
                "name": "mode_b_live_action_repair",
                "passed": bool(g4_pass),
                "checks": g4_checks,
            },
            "E17D-G5": {
                "name": "cross_arch_bidirectional_and_fluency_safety",
                "passed": bool(g5_pass),
                "checks": g5_checks,
            },
        },
    }
