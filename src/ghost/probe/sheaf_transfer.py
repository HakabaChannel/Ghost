"""Domain-agnostic pure-NumPy sheaf transfer & rollout pilot engine (exp17c).

Evaluates four complementary empirical pillars on multi-body, multi-depth
representation shards without GPU training or domain/model hardcoding:
- Pillar 1: Lexical-free State-to-State (``s2s``) 1-step & zero-shot 2-step
  sheaf operator rollout (``Q_a``, ``Q_b Q_a``) alongside full depth-trajectory
  ``u -> v`` prompt-transition sheaf dynamics and corruption collapse.
- Pillar 2: Cross-architecture zero-shot orthogonal gauge conjugation transfer
  ``Q_hat_a^(A->B) = R_{A->B} Q_a^(A) R_{A->B}^T`` fit strictly on static train
  base states (zero target transitions) with 5 symmetric causal controls.
- Pillar 3: End-to-end task answer decoding from pure latent sheaf rollout
  (``self_sheaf`` and cross-architecture ``transfer_sheaf``) via train-only
  dual-kernel Ridge readout heads.
- Pillar 4 / Gates: Algebraic stratification (commutative vs non-commutative)
  and pre-registered ``E17C-G1..G5`` decision gates.

INV-1 Strict Layer Isolation:
Only Python standard library, ``numpy``, ``ghost.core``, ``ghost.eval``,
``ghost.genesis`` (``ood_detector``), and ``ghost.probe`` are imported here.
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
from ghost.eval.stats_audit import audit_orthogonal_dof_support
from ghost.genesis.ood_detector import TwoAxisOODDetector
from ghost.probe.commutator import compute_transition_edge_coverage
from ghost.probe.projection import (
    POOL_NAMES,
    build_cv_folds,
    classify_scenario_pool,
    fit_predict_dual_ridge_fold,
)
from ghost.probe.scenarios import ScenarioSpec, _STATE_DOMAIN_REGISTRY

SHEAF_TRANSFER_ANALYSIS_VERSION: str = "exp17c_sheaf_transfer_v1"

_EPS: float = 1e-12
_SCALE_EPS: float = 1e-15
_RANK_ABLATION_KS: tuple[int, ...] = (2, 4, 8, 16, 23)


# ---------------------------------------------------------------------------
# Strict Validation & Numerical Helpers (Zero Bare Asserts)
# ---------------------------------------------------------------------------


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
    strict_pos: bool = False,
    min_value: float | None = None,
) -> tuple[float, ...]:
    if (
        isinstance(values, (str, bytes))
        or not isinstance(values, Sequence)
        or len(values) == 0
    ):
        raise ValueError(f"{name} must be a non-empty sequence of finite real numbers.")
    return tuple(
        _validate_finite_float(
            v,
            f"{name}[{idx}]",
            min_value=min_value,
            strict_pos=strict_pos,
        )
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


def _safe_optional_mean(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    if len(clean) == 0:
        return None
    return _safe_mean(clean)


def _format_depth_key(depth_pct: float) -> str:
    return f"{float(depth_pct):g}"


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


def _extract_candidate_correct_array(
    raw: Any,
    *,
    expected_n: int,
    label: str,
) -> np.ndarray:
    if isinstance(raw, (str, bytes, bytearray)):
        raise ValueError(f"{label} must be a 1D boolean/numeric sequence.")
    arr_raw = np.asarray(raw)
    if arr_raw.ndim != 1 or arr_raw.shape[0] != expected_n:
        raise ValueError(
            f"{label} must have shape ({expected_n},), got {arr_raw.shape}."
        )
    arr = np.asarray(arr_raw, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{label} contains non-finite values.")
    return arr


def _encode_targets(scenario: ScenarioSpec) -> tuple[np.ndarray, tuple[str, ...]]:
    classes = tuple(sorted({p.target_answer for p in scenario.prompts}))
    cls_to_idx = {cls: i for i, cls in enumerate(classes)}
    y_idx = np.asarray(
        [cls_to_idx[p.target_answer] for p in scenario.prompts],
        dtype=np.int64,
    )
    return y_idx, classes


def _fit_train_svd_right_basis(
    x_train_centered: np.ndarray,
    stalk_dim: int,
) -> np.ndarray:
    """Fit deterministic sign-fixed economy SVD right singular vectors on train fold only."""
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


def _sample_action_derangements(
    n_actions: int,
    n_trials: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Deterministically sample ``n_trials`` fixed-point-free action permutations (derangements)."""
    if n_actions < 2:
        return [np.arange(n_actions, dtype=np.int64) for _ in range(n_trials)]

    if n_actions <= 6:
        all_derang = [
            np.asarray(perm, dtype=np.int64)
            for perm in itertools.permutations(range(n_actions))
            if all(perm[i] != i for i in range(n_actions))
        ]
        order = rng.permutation(len(all_derang))
        out: list[np.ndarray] = []
        for t in range(n_trials):
            if t < len(all_derang):
                out.append(all_derang[int(order[t])])
            else:
                out.append(all_derang[int(rng.integers(0, len(all_derang)))])
        return out

    identity = np.arange(n_actions, dtype=np.int64)
    out = []
    for _ in range(n_trials):
        chosen: np.ndarray | None = None
        for _attempt in range(128):
            cand = rng.permutation(n_actions).astype(np.int64)
            if bool(np.all(cand != identity)):
                chosen = cand
                break
        if chosen is None:
            shift = int(rng.integers(1, n_actions))
            chosen = np.roll(identity, shift)
        out.append(chosen)
    return out


def _compute_retention_vs_self(transfer_val: float, self_val: float) -> float:
    if self_val <= 1e-6:
        return 0.0
    return float(transfer_val / max(self_val, 1e-6))


# ---------------------------------------------------------------------------
# 1. Frozen Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SheafTransferConfig:
    """Frozen configuration and pre-registered gate thresholds for exp17c."""

    analysis_depth_pct: float = 75.0
    layer0_depth_pct: float = 0.0
    uv_stalk_dim: int = 16
    s2s_stalk_dim: int = 8
    n_cv_folds: int = 4
    n_null_trials: int = 8
    ridge_alpha_grid: tuple[float, ...] = (
        1e-3,
        1e-2,
        1e-1,
        1.0,
        10.0,
        100.0,
        1000.0,
    )
    min_class_count_threshold: int = 2
    seed: int = 0
    gate_min_uv_transfer_retention: float = 0.85
    gate_min_rollout_decode_gain_vs_null: float = 0.05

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
            "uv_stalk_dim",
            _validate_int_min(self.uv_stalk_dim, "uv_stalk_dim", min_value=2),
        )
        object.__setattr__(
            self,
            "s2s_stalk_dim",
            _validate_int_min(self.s2s_stalk_dim, "s2s_stalk_dim", min_value=2),
        )
        object.__setattr__(
            self,
            "n_cv_folds",
            _validate_int_min(self.n_cv_folds, "n_cv_folds", min_value=2),
        )
        object.__setattr__(
            self,
            "n_null_trials",
            _validate_int_min(self.n_null_trials, "n_null_trials", min_value=1),
        )
        object.__setattr__(
            self,
            "ridge_alpha_grid",
            _validate_float_tuple(
                self.ridge_alpha_grid, "ridge_alpha_grid", strict_pos=True
            ),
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
            self, "seed", _validate_int_min(self.seed, "seed", min_value=0)
        )
        object.__setattr__(
            self,
            "gate_min_uv_transfer_retention",
            _validate_finite_float(
                self.gate_min_uv_transfer_retention,
                "gate_min_uv_transfer_retention",
                min_value=0.0,
                max_value=1.0,
            ),
        )
        object.__setattr__(
            self,
            "gate_min_rollout_decode_gain_vs_null",
            _validate_finite_float(
                self.gate_min_rollout_decode_gain_vs_null,
                "gate_min_rollout_decode_gain_vs_null",
                min_value=0.0,
                max_value=1.0,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_depth_pct": float(self.analysis_depth_pct),
            "layer0_depth_pct": float(self.layer0_depth_pct),
            "uv_stalk_dim": int(self.uv_stalk_dim),
            "s2s_stalk_dim": int(self.s2s_stalk_dim),
            "n_cv_folds": int(self.n_cv_folds),
            "n_null_trials": int(self.n_null_trials),
            "ridge_alpha_grid": [float(v) for v in self.ridge_alpha_grid],
            "min_class_count_threshold": int(self.min_class_count_threshold),
            "seed": int(self.seed),
            "gate_min_uv_transfer_retention": float(
                self.gate_min_uv_transfer_retention
            ),
            "gate_min_rollout_decode_gain_vs_null": float(
                self.gate_min_rollout_decode_gain_vs_null
            ),
        }


# ---------------------------------------------------------------------------
# 2. Pure-Math Reusable Sheaf Transfer Primitives
# ---------------------------------------------------------------------------


def extract_state_to_state_graph(scenario: ScenarioSpec) -> dict[str, Any]:
    """Extract lexical-free State-to-State (``s2s``) 1-step edges and 2-step chained paths.

    Priority order (zero scenario-ID hardcoding):
    1. Explicit ``scenario.metadata["state_to_state_transitions"]`` array ``(E, 3)``.
    2. Domain registry fallback via ``scenario.domain_key`` in ``_STATE_DOMAIN_REGISTRY``.
    3. Empty ``s2s`` edge table for non-state or corrupted scenarios.
    """
    if not isinstance(scenario, ScenarioSpec):
        raise ValueError("scenario must be a ScenarioSpec instance.")

    base_anchor_indices = np.asarray(
        sorted(
            idx for idx, p in enumerate(scenario.prompts) if p.action_idx is None
        ),
        dtype=np.int64,
    )
    base_set = set(base_anchor_indices.tolist())

    s2s_edges = np.zeros((0, 3), dtype=np.int64)
    meta_trans = scenario.metadata.get("state_to_state_transitions")

    if meta_trans is not None:
        if scenario.action_labels is None or len(scenario.action_labels) < 1:
            raise ValueError(
                f"Scenario {scenario.scenario_id!r} provides state_to_state_transitions "
                "without action_labels."
            )
        n_actions = len(scenario.action_labels)
        arr = np.asarray(meta_trans)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(
                f"state_to_state_transitions in {scenario.scenario_id!r} must have "
                f"shape (E, 3), got {arr.shape}."
            )
        if arr.shape[0] > 0:
            if not np.issubdtype(arr.dtype, np.integer) or np.issubdtype(
                arr.dtype, np.bool_
            ):
                raise ValueError(
                    f"state_to_state_transitions in {scenario.scenario_id!r} must have integer dtype."
                )
            arr_i64 = np.asarray(arr, dtype=np.int64)
            validated_rows: list[tuple[int, int, int]] = []
            for row_idx in range(arr_i64.shape[0]):
                u0 = int(arr_i64[row_idx, 0])
                act = int(arr_i64[row_idx, 1])
                u1 = int(arr_i64[row_idx, 2])
                if u0 not in base_set or u1 not in base_set:
                    raise ValueError(
                        f"s2s edge ({u0}, {act}, {u1}) in {scenario.scenario_id!r} "
                        "must connect base-state anchors (action_idx is None)."
                    )
                if act < 0 or act >= n_actions:
                    raise ValueError(
                        f"s2s edge action {act} out of range [0, {n_actions}) "
                        f"in {scenario.scenario_id!r}."
                    )
                validated_rows.append((u0, act, u1))
            s2s_edges = np.asarray(validated_rows, dtype=np.int64)
    elif (
        scenario.is_state_tracking
        and scenario.action_labels is not None
        and scenario.domain_key in _STATE_DOMAIN_REGISTRY
    ):
        dom = _STATE_DOMAIN_REGISTRY[scenario.domain_key]
        n_actions = len(scenario.action_labels)
        fmt_to_state = {dom.format_state(st): st for st in dom.all_states()}
        fmt_to_anchor: dict[str, int] = {}
        anchor_to_fmt: dict[int, str] = {}
        marker = "Now: State ["
        for idx in base_anchor_indices.tolist():
            text = scenario.prompts[idx].prompt
            if marker not in text:
                continue
            after = text.split(marker, 1)[1]
            if "]" not in after:
                continue
            s_str = after.split("]", 1)[0]
            if s_str in fmt_to_state:
                fmt_to_anchor[s_str] = idx
                anchor_to_fmt[idx] = s_str

        edge_rows: list[tuple[int, int, int]] = []
        for u0 in base_anchor_indices.tolist():
            s_str = anchor_to_fmt.get(u0)
            if s_str is None:
                continue
            st0 = fmt_to_state[s_str]
            for a_idx in range(n_actions):
                st1 = dom.apply_action(st0, a_idx)
                s1_str = dom.format_state(st1)
                u1 = fmt_to_anchor.get(s1_str)
                if u1 is not None:
                    edge_rows.append((u0, a_idx, u1))
        if len(edge_rows) > 0:
            s2s_edges = np.asarray(edge_rows, dtype=np.int64)

    # Build 2-step chained paths (u0, a, u1, b, u2) from 1-step s2s_edges.
    adj: dict[int, list[tuple[int, int]]] = {}
    for row_idx in range(s2s_edges.shape[0]):
        u0 = int(s2s_edges[row_idx, 0])
        a = int(s2s_edges[row_idx, 1])
        u1 = int(s2s_edges[row_idx, 2])
        adj.setdefault(u0, []).append((a, u1))

    two_all_rows: list[tuple[int, int, int, int, int]] = []
    two_nr_rows: list[tuple[int, int, int, int, int]] = []
    two_inv_rows: list[tuple[int, int, int, int, int]] = []
    for row_idx in range(s2s_edges.shape[0]):
        u0 = int(s2s_edges[row_idx, 0])
        a = int(s2s_edges[row_idx, 1])
        u1 = int(s2s_edges[row_idx, 2])
        for b, u2 in adj.get(u1, ()):
            tup = (u0, a, u1, b, u2)
            two_all_rows.append(tup)
            if u2 != u0:
                two_nr_rows.append(tup)
            else:
                two_inv_rows.append(tup)

    def _to_5col(rows: list[tuple[int, int, int, int, int]]) -> np.ndarray:
        if len(rows) == 0:
            return np.zeros((0, 5), dtype=np.int64)
        return np.asarray(rows, dtype=np.int64)

    return {
        "base_anchor_indices": base_anchor_indices,
        "s2s_edges": s2s_edges,
        "two_step_all": _to_5col(two_all_rows),
        "two_step_non_returning": _to_5col(two_nr_rows),
        "two_step_involution": _to_5col(two_inv_rows),
    }


def evaluate_operator_predictions(
    z_pred: np.ndarray,
    z_true: np.ndarray,
    z_gallery: np.ndarray,
    true_gallery_idx: np.ndarray,
) -> dict[str, float]:
    """Evaluate predicted stalk vectors via scale-invariant cosine, R^2, and NN top-1 accuracy."""
    pred = np.asarray(z_pred, dtype=np.float64)
    true = np.asarray(z_true, dtype=np.float64)
    gal = np.asarray(z_gallery, dtype=np.float64)
    tidx_raw = np.asarray(true_gallery_idx)

    if pred.ndim != 2 or true.ndim != 2 or pred.shape != true.shape or pred.shape[0] < 1:
        raise ValueError(
            f"z_pred {pred.shape} and z_true {true.shape} must be non-empty 2D arrays with equal shape."
        )
    if gal.ndim != 2 or gal.shape[0] < 1 or gal.shape[1] != pred.shape[1]:
        raise ValueError(
            f"z_gallery must have shape (G >= 1, {pred.shape[1]}), got {gal.shape}."
        )
    if not np.issubdtype(tidx_raw.dtype, np.integer) or np.issubdtype(tidx_raw.dtype, np.bool_):
        raise ValueError("true_gallery_idx must have integer dtype.")
    tidx = np.asarray(tidx_raw, dtype=np.int64)
    if tidx.ndim != 1 or tidx.shape[0] != pred.shape[0]:
        raise ValueError(
            f"true_gallery_idx must be 1D of length {pred.shape[0]}, got {tidx.shape}."
        )
    if bool(np.any(tidx < 0)) or bool(np.any(tidx >= gal.shape[0])):
        raise ValueError(
            f"true_gallery_idx values must be in [0, {gal.shape[0]})."
        )
    if (
        not bool(np.all(np.isfinite(pred)))
        or not bool(np.all(np.isfinite(true)))
        or not bool(np.all(np.isfinite(gal)))
    ):
        raise ValueError("z_pred, z_true, and z_gallery must contain only finite values.")

    # Scale-invariant normalization for cosine and R^2.
    pred_scale = float(np.max(np.abs(pred)))
    true_scale = float(np.max(np.abs(true)))
    gal_scale = float(np.max(np.abs(gal)))
    joint_scale = max(pred_scale, true_scale)

    if joint_scale <= _SCALE_EPS:
        return {
            "mean_cosine_sim": 0.0,
            "r2": 0.0,
            "nn_top1_acc": 0.0,
        }

    pred_s = pred / joint_scale
    true_s = true / joint_scale
    pred_norms = np.linalg.norm(pred_s, axis=1)
    true_norms = np.linalg.norm(true_s, axis=1)
    valid_cos = (pred_norms > _SCALE_EPS) & (true_norms > _SCALE_EPS)
    cos_sims = np.zeros(pred.shape[0], dtype=np.float64)
    if bool(np.any(valid_cos)):
        dots = np.sum(pred_s[valid_cos] * true_s[valid_cos], axis=1)
        denom = pred_norms[valid_cos] * true_norms[valid_cos]
        cos_sims[valid_cos] = np.clip(dots / np.maximum(denom, _SCALE_EPS), -1.0, 1.0)
    mean_cos = float(np.mean(cos_sims))

    diff = pred_s - true_s
    ss_res = float(np.sum(diff * diff))
    ss_tot = float(np.sum(true_s * true_s))
    if ss_tot <= _SCALE_EPS:
        r2 = 0.0
    else:
        r2 = float(1.0 - ss_res / ss_tot)

    if gal_scale <= _SCALE_EPS:
        nn_top1 = 0.0
    else:
        gal_s = gal / gal_scale
        gal_norms = np.linalg.norm(gal_s, axis=1)
        gal_unit = np.zeros_like(gal_s)
        valid_gal = gal_norms > _SCALE_EPS
        if bool(np.any(valid_gal)):
            gal_unit[valid_gal] = gal_s[valid_gal] / gal_norms[valid_gal, None]

        pred_unit = np.zeros_like(pred_s)
        valid_pred = pred_norms > _SCALE_EPS
        if bool(np.any(valid_pred)):
            pred_unit[valid_pred] = pred_s[valid_pred] / pred_norms[valid_pred, None]

        sim_mat = pred_unit @ gal_unit.T
        row_idx = np.arange(pred.shape[0])
        true_sims = sim_mat[row_idx, tidx].copy()
        if gal.shape[0] == 1:
            nn_top1 = float(np.mean(valid_pred & valid_gal[tidx]))
        else:
            sim_mat[row_idx, tidx] = -np.inf
            other_max = np.max(sim_mat, axis=1)
            nn_top1 = float(
                np.mean(valid_pred & valid_gal[tidx] & (true_sims > other_max))
            )

    return {
        "mean_cosine_sim": float(mean_cos),
        "r2": float(r2),
        "nn_top1_acc": float(nn_top1),
    }


# ---------------------------------------------------------------------------
# Internal Per-Fold Basis & Operator Cache Builders (0% Leakage)
# ---------------------------------------------------------------------------


def _build_s2s_fold_state(
    x_raw: np.ndarray,
    base_anchors: np.ndarray,
    train_idx: np.ndarray,
    s2s_edges: np.ndarray,
    n_actions: int,
    stalk_dim: int,
) -> dict[str, Any]:
    """Fit train-base SVD basis, scaled base stalk coords, and pure linear ``s2s`` ``Q_a``."""
    tr_set = set(train_idx.tolist())
    n_base = int(base_anchors.shape[0])
    anchor_to_local = {int(a): i for i, a in enumerate(base_anchors.tolist())}
    tr_base_anchors = np.asarray(
        [int(a) for a in base_anchors.tolist() if int(a) in tr_set],
        dtype=np.int64,
    )
    tr_base_local = np.asarray(
        [anchor_to_local[int(a)] for a in tr_base_anchors.tolist()],
        dtype=np.int64,
    )
    if tr_base_anchors.size < 1:
        raise ValueError("Empty train base-state set in s2s fold.")

    mu_tr = np.mean(x_raw[tr_base_anchors], axis=0, keepdims=True)
    x_tr_c = x_raw[tr_base_anchors] - mu_tr
    v_basis = _fit_train_svd_right_basis(x_tr_c, stalk_dim)
    z_base = _project_to_stalk_coords(x_raw[base_anchors] - mu_tr, v_basis, stalk_dim)
    s_tr = float(np.max(np.abs(z_base[tr_base_local])))
    if math.isfinite(s_tr) and s_tr > _SCALE_EPS:
        z_base = z_base / s_tr

    # Strict train x train s2s edges (BOTH u0 and u1 in train_base).
    tr_u_loc: list[int] = []
    tr_a_list: list[int] = []
    tr_v_loc: list[int] = []
    for row_idx in range(s2s_edges.shape[0]):
        u0 = int(s2s_edges[row_idx, 0])
        a = int(s2s_edges[row_idx, 1])
        u1 = int(s2s_edges[row_idx, 2])
        if u0 in tr_set and u1 in tr_set:
            tr_u_loc.append(anchor_to_local[u0])
            tr_a_list.append(a)
            tr_v_loc.append(anchor_to_local[u1])

    if len(tr_u_loc) > 0:
        tr_u_arr = np.asarray(tr_u_loc, dtype=np.int64)
        tr_v_arr = np.asarray(tr_v_loc, dtype=np.int64)
        tr_a_arr = np.asarray(tr_a_list, dtype=np.int64)
        fit = fit_action_sheaf_operators(
            z_base[tr_u_arr],
            z_base[tr_v_arr],
            tr_a_arr,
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
        "z_base": z_base,
        "tr_base_local": tr_base_local,
        "anchor_to_local": anchor_to_local,
        "n_base": n_base,
        "operators": fit["operators"],
        "translation_deltas": fit["translation_deltas"],
        "edge_coverage": float(fit["edge_coverage"]),
        "min_edges_per_action": int(fit["min_edges_per_action"]),
        "commutator_fro_mean": float(fit["commutator_fro_mean"]),
    }


def _build_uv_fold_state(
    scenario: ScenarioSpec,
    x_raw: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    stalk_dim: int,
) -> dict[str, Any]:
    """Fit train-only action-centered & global-centered ``uv`` bases and ``Q_a``."""
    if scenario.transitions is None or scenario.action_labels is None:
        raise ValueError(
            f"Scenario {scenario.scenario_id!r} lacks transitions or action_labels."
        )
    trans = np.asarray(scenario.transitions, dtype=np.int64)
    n_actions = len(scenario.action_labels)
    tr_set = set(train_idx.tolist())
    te_set = set(test_idx.tolist())

    tr_mask = np.asarray(
        [
            (int(u) in tr_set and int(v) in tr_set)
            for u, v in zip(trans[:, 0], trans[:, 2])
        ],
        dtype=bool,
    )
    te_mask = np.asarray(
        [
            (int(u) in te_set and int(v) in te_set)
            for u, v in zip(trans[:, 0], trans[:, 2])
        ],
        dtype=bool,
    )
    if int(np.count_nonzero(tr_mask)) + int(np.count_nonzero(te_mask)) != int(
        trans.shape[0]
    ):
        raise ValueError(
            f"Cross-fold transition leakage detected in {scenario.scenario_id!r}."
        )
    train_trans = trans[tr_mask]
    test_trans = trans[te_mask]
    if train_trans.shape[0] < 1 or test_trans.shape[0] < 1:
        raise ValueError(
            f"Empty train or test transitions in {scenario.scenario_id!r}."
        )

    expected_tr_src = [
        int(i)
        for i in train_idx.tolist()
        if scenario.prompts[int(i)].action_idx is None
    ]
    tr_cov, _ = compute_transition_edge_coverage(
        train_trans,
        n_actions,
        expected_src_indices=expected_tr_src if len(expected_tr_src) > 0 else None,
    )

    # 1. Global train-only centering & SVD (for raw_identity baseline).
    mu_glob = np.mean(x_raw[train_idx], axis=0, keepdims=True)
    x_tr_glob = x_raw[train_idx] - mu_glob
    v_glob = _fit_train_svd_right_basis(x_tr_glob, stalk_dim)
    s_all = _project_to_stalk_coords(x_raw - mu_glob, v_glob, stalk_dim)
    s_scale = float(np.max(np.abs(s_all[train_idx])))
    if math.isfinite(s_scale) and s_scale > _SCALE_EPS:
        s_all = s_all / s_scale

    # 2. Per-action train-only centering & SVD (removes lexical action offsets cleanly).
    tr_src_nodes = sorted({int(u) for u in train_trans[:, 0].tolist()})
    te_src_nodes = sorted({int(u) for u in test_trans[:, 0].tolist()})
    tr_dst_by_act = [
        sorted({int(v) for v in train_trans[train_trans[:, 1] == a, 2].tolist()})
        for a in range(n_actions)
    ]
    te_dst_by_act = [
        sorted({int(v) for v in test_trans[test_trans[:, 1] == a, 2].tolist()})
        for a in range(n_actions)
    ]

    tr_groups = [set(tr_src_nodes)] + [set(g) for g in tr_dst_by_act]
    te_groups = [set(te_src_nodes)] + [set(g) for g in te_dst_by_act]
    disjoint_tr = sum(len(g) for g in tr_groups) == len(set().union(*tr_groups))
    disjoint_te = sum(len(g) for g in te_groups) == len(set().union(*te_groups))
    non_empty_tr = all(len(g) >= 1 for g in tr_groups)

    x_act = x_raw.copy()
    action_centered = False
    if disjoint_tr and disjoint_te and non_empty_tr:
        action_centered = True
        mu_src = np.mean(x_raw[tr_src_nodes], axis=0)
        x_act[tr_src_nodes] -= mu_src
        if len(te_src_nodes) > 0:
            x_act[te_src_nodes] -= mu_src
        for a in range(n_actions):
            mu_a = np.mean(x_raw[tr_dst_by_act[a]], axis=0)
            x_act[tr_dst_by_act[a]] -= mu_a
            if len(te_dst_by_act[a]) > 0:
                x_act[te_dst_by_act[a]] -= mu_a
        assigned = set().union(*tr_groups, *te_groups)
        for idx_other in range(x_raw.shape[0]):
            if idx_other not in assigned:
                x_act[idx_other] -= mu_glob[0]
    else:
        x_act -= mu_glob

    v_act = _fit_train_svd_right_basis(x_act[train_idx], stalk_dim)
    z_all = _project_to_stalk_coords(x_act, v_act, stalk_dim)
    z_scale = float(np.max(np.abs(z_all[train_idx])))
    if math.isfinite(z_scale) and z_scale > _SCALE_EPS:
        z_all = z_all / z_scale

    fit = fit_action_sheaf_operators(
        z_all[train_trans[:, 0]],
        z_all[train_trans[:, 2]],
        train_trans[:, 1],
        n_actions,
        action_center=True,
    )

    tr_base_anchors = np.asarray(expected_tr_src, dtype=np.int64)
    return {
        "z_all": z_all,
        "s_all": s_all,
        "train_trans": train_trans,
        "test_trans": test_trans,
        "tr_base_anchors": tr_base_anchors,
        "operators": fit["operators"],
        "edge_coverage": float(min(tr_cov, float(fit["edge_coverage"]))),
        "action_centered": bool(action_centered),
        "commutator_fro_mean": float(fit["commutator_fro_mean"]),
    }


def _extract_test_s2s_splits(
    s2s_graph: Mapping[str, Any],
    test_idx: np.ndarray,
    anchor_to_local: Mapping[int, int],
) -> dict[str, np.ndarray]:
    """Filter held-out 1-step and 2-step s2s paths whose starting state u0 is in test_idx."""
    te_set = set(test_idx.tolist())
    edges = np.asarray(s2s_graph["s2s_edges"], dtype=np.int64)
    two_all = np.asarray(s2s_graph["two_step_all"], dtype=np.int64)
    two_nr = np.asarray(s2s_graph["two_step_non_returning"], dtype=np.int64)
    two_inv = np.asarray(s2s_graph["two_step_involution"], dtype=np.int64)

    def _filter_1step(arr: np.ndarray) -> np.ndarray:
        rows = [
            (anchor_to_local[int(u0)], int(a), anchor_to_local[int(u1)])
            for u0, a, u1 in arr.tolist()
            if int(u0) in te_set
        ]
        return (
            np.asarray(rows, dtype=np.int64)
            if len(rows) > 0
            else np.zeros((0, 3), dtype=np.int64)
        )

    def _filter_2step(arr: np.ndarray) -> np.ndarray:
        rows = [
            (
                anchor_to_local[int(u0)],
                int(a),
                anchor_to_local[int(u1)],
                int(b),
                anchor_to_local[int(u2)],
            )
            for u0, a, u1, b, u2 in arr.tolist()
            if int(u0) in te_set
        ]
        return (
            np.asarray(rows, dtype=np.int64)
            if len(rows) > 0
            else np.zeros((0, 5), dtype=np.int64)
        )

    return {
        "test_1step": _filter_1step(edges),
        "test_2step_all": _filter_2step(two_all),
        "test_2step_nr": _filter_2step(two_nr),
        "test_2step_inv": _filter_2step(two_inv),
    }


def _average_metric_dicts(
    dicts: Sequence[Mapping[str, float]],
) -> dict[str, float] | None:
    if len(dicts) == 0:
        return None
    keys = ("mean_cosine_sim", "r2", "nn_top1_acc")
    return {k: _safe_mean([float(d[k]) for d in dicts]) for k in keys}


def _average_condition_dicts(
    items: Sequence[Mapping[str, Mapping[str, float] | None]],
    cond_names: Sequence[str],
) -> dict[str, dict[str, float] | None]:
    out: dict[str, dict[str, float] | None] = {}
    for c in cond_names:
        valid = [item[c] for item in items if item.get(c) is not None]
        out[c] = _average_metric_dicts(valid)  # type: ignore[arg-type]
    return out


# ---------------------------------------------------------------------------
# 3. Pillar 1 — Lexical-Free s2s & u->v Depth-Trajectory Dynamics
# ---------------------------------------------------------------------------


def _eval_s2s_1step_conditions(
    z_base: np.ndarray,
    operators: np.ndarray,
    translation_deltas: np.ndarray,
    test_1step: np.ndarray,
    derangements: Sequence[np.ndarray],
) -> dict[str, dict[str, float]] | None:
    if test_1step.shape[0] == 0:
        return None
    u0 = test_1step[:, 0]
    a = test_1step[:, 1]
    u1 = test_1step[:, 2]
    z_u0 = z_base[u0]
    z_u1 = z_base[u1]

    pred_sheaf = np.einsum("ti,tji->tj", z_u0, operators[a])
    pred_trans = z_u0 + translation_deltas[a]
    pred_id = z_u0

    m_sheaf = evaluate_operator_predictions(pred_sheaf, z_u1, z_base, u1)
    m_trans = evaluate_operator_predictions(pred_trans, z_u1, z_base, u1)
    m_id = evaluate_operator_predictions(pred_id, z_u1, z_base, u1)

    null_list = []
    for perm in derangements:
        pred_null = np.einsum("ti,tji->tj", z_u0, operators[perm[a]])
        null_list.append(evaluate_operator_predictions(pred_null, z_u1, z_base, u1))
    m_null = _average_metric_dicts(null_list)
    if m_null is None:
        raise ValueError("Empty derangement list for rewired_action_null.")

    return {
        "sheaf_orthogonal": m_sheaf,
        "translation_only": m_trans,
        "identity": m_id,
        "rewired_action_null": m_null,
    }


def _eval_s2s_2step_conditions(
    z_base: np.ndarray,
    operators: np.ndarray,
    translation_deltas: np.ndarray,
    test_2step: np.ndarray,
    derangements: Sequence[np.ndarray],
) -> dict[str, dict[str, float]] | None:
    if test_2step.shape[0] == 0:
        return None
    u0 = test_2step[:, 0]
    a = test_2step[:, 1]
    b = test_2step[:, 3]
    u2 = test_2step[:, 4]
    z_u0 = z_base[u0]
    z_u2 = z_base[u2]

    # Pure zero-shot 2-step linear rollout: (z_u0 @ Q_a.T) @ Q_b.T
    z_mid = np.einsum("ti,tji->tj", z_u0, operators[a])
    pred_sheaf = np.einsum("ti,tji->tj", z_mid, operators[b])
    pred_trans = z_u0 + translation_deltas[a] + translation_deltas[b]
    pred_id = z_u0

    m_sheaf = evaluate_operator_predictions(pred_sheaf, z_u2, z_base, u2)
    m_trans = evaluate_operator_predictions(pred_trans, z_u2, z_base, u2)
    m_id = evaluate_operator_predictions(pred_id, z_u2, z_base, u2)

    null_list = []
    for perm in derangements:
        z_mid_n = np.einsum("ti,tji->tj", z_u0, operators[perm[a]])
        pred_null = np.einsum("ti,tji->tj", z_mid_n, operators[perm[b]])
        null_list.append(evaluate_operator_predictions(pred_null, z_u2, z_base, u2))
    m_null = _average_metric_dicts(null_list)
    if m_null is None:
        raise ValueError("Empty derangement list for 2-step rewired_action_null.")

    return {
        "sheaf_orthogonal": m_sheaf,
        "translation_only": m_trans,
        "identity": m_id,
        "rewired_action_null": m_null,
    }


def _eval_uv_conditions(
    z_all: np.ndarray,
    s_all: np.ndarray,
    operators: np.ndarray,
    test_trans: np.ndarray,
    derangements: Sequence[np.ndarray],
) -> dict[str, dict[str, float]]:
    te_u = test_trans[:, 0]
    te_a = test_trans[:, 1]
    te_v = test_trans[:, 2]

    unique_dst = np.asarray(sorted({int(v) for v in te_v.tolist()}), dtype=np.int64)
    dst_to_pos = {int(v): pos for pos, v in enumerate(unique_dst.tolist())}
    true_pos = np.asarray([dst_to_pos[int(v)] for v in te_v.tolist()], dtype=np.int64)

    pred_sheaf = np.einsum("ti,tji->tj", z_all[te_u], operators[te_a])
    m_sheaf = evaluate_operator_predictions(
        pred_sheaf, z_all[te_v], z_all[unique_dst], true_pos
    )
    m_trans = evaluate_operator_predictions(
        z_all[te_u], z_all[te_v], z_all[unique_dst], true_pos
    )
    m_raw = evaluate_operator_predictions(
        s_all[te_u], s_all[te_v], s_all[unique_dst], true_pos
    )

    null_list = []
    for perm in derangements:
        pred_null = np.einsum("ti,tji->tj", z_all[te_u], operators[perm[te_a]])
        null_list.append(
            evaluate_operator_predictions(
                pred_null, z_all[te_v], z_all[unique_dst], true_pos
            )
        )
    m_null = _average_metric_dicts(null_list)
    if m_null is None:
        raise ValueError("Empty derangement list for uv rewired_action_null.")

    return {
        "sheaf_orthogonal": m_sheaf,
        "translation_only": m_trans,
        "raw_identity": m_raw,
        "rewired_action_null": m_null,
    }


def evaluate_pillar1_s2s_and_uv_dynamics(
    scenarios: Sequence[ScenarioSpec],
    activations_by_scenario: Mapping[str, Mapping[str, Mapping[float, Any]]],
    folds_by_scenario: Mapping[str, Sequence[tuple[np.ndarray, np.ndarray]]],
    pool_by_scenario: Mapping[str, Mapping[str, Any]],
    s2s_graphs_by_scenario: Mapping[str, Mapping[str, Any]],
    *,
    depth_pcts: Sequence[float],
    config: SheafTransferConfig | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Evaluate Pillar 1: lexical-free ``s2s`` 1-step/2-step rollout & ``u->v`` depth trajectory."""
    cfg = SheafTransferConfig() if config is None else config
    base_seed = (
        cfg.seed if seed is None else _validate_int_min(seed, "seed", min_value=0)
    )
    sorted_depths = tuple(sorted(float(d) for d in depth_pcts))
    if len(sorted_depths) == 0:
        raise ValueError("depth_pcts must be non-empty.")

    s2s_cond_names = (
        "sheaf_orthogonal",
        "translation_only",
        "identity",
        "rewired_action_null",
    )
    uv_cond_names = (
        "sheaf_orthogonal",
        "translation_only",
        "raw_identity",
        "rewired_action_null",
    )

    min_cov_s2s: float | None = None
    min_cov_uv: float | None = None

    by_depth: dict[str, dict[str, Any]] = {}
    per_scenario_analysis: dict[str, dict[str, Any]] = {}

    # Track algebra-class breakdown at analysis_depth_pct.
    alg_accum: dict[str, dict[str, list[Any]]] = {
        "commutative": {
            "s2s_1step": [],
            "s2s_2step_non_returning": [],
            "s2s_commutator_fro_mean": [],
            "uv": [],
        },
        "noncommutative": {
            "s2s_1step": [],
            "s2s_2step_non_returning": [],
            "s2s_commutator_fro_mean": [],
            "uv": [],
        },
    }

    for d_idx, depth in enumerate(sorted_depths):
        d_key = _format_depth_key(depth)
        is_analysis_depth = math.isclose(
            depth, cfg.analysis_depth_pct, rel_tol=0.0, abs_tol=1e-9
        )

        depth_s2s_1step_list: list[dict[str, dict[str, float] | None]] = []
        depth_s2s_2nr_list: list[dict[str, dict[str, float] | None]] = []
        depth_s2s_2all_list: list[dict[str, dict[str, float] | None]] = []
        depth_s2s_2inv_list: list[dict[str, dict[str, float] | None]] = []
        depth_s2s_comm_list: list[float] = []

        depth_uv_normal_list: list[dict[str, dict[str, float] | None]] = []
        depth_uv_corrupt_list: list[dict[str, dict[str, float] | None]] = []
        normal_uv_cos_vals: list[float] = []
        corrupt_uv_cos_vals: list[float] = []
        normal_uv_delta_vals: list[float] = []
        corrupt_uv_delta_vals: list[float] = []
        normal_uv_top1_vals: list[float] = []
        corrupt_uv_top1_vals: list[float] = []

        for s_idx, sc in enumerate(scenarios):
            pinfo = pool_by_scenario[sc.scenario_id]
            pool = str(pinfo["pool"])
            if not sc.is_state_tracking or sc.transitions is None or sc.action_labels is None:
                continue
            if pool not in ("primary_state_normal", "anomaly_state_corrupt"):
                continue

            sc_acts = activations_by_scenario[sc.scenario_id]
            body_ids = tuple(sorted(sc_acts.keys()))
            folds = folds_by_scenario[sc.scenario_id]
            n = len(sc.prompts)
            n_actions = len(sc.action_labels)
            s2s_graph = s2s_graphs_by_scenario[sc.scenario_id]
            base_anchors = np.asarray(s2s_graph["base_anchor_indices"], dtype=np.int64)
            s2s_edges = np.asarray(s2s_graph["s2s_edges"], dtype=np.int64)

            # Track 1B: u -> v across both normal and corrupt state-tracking scenarios.
            uv_body_results: list[dict[str, dict[str, float] | None]] = []
            sc_uv_min_cov = 1.0
            for b_idx, bid in enumerate(body_ids):
                x_raw = _extract_embedding_array(
                    sc_acts[bid][depth],
                    expected_n=n,
                    anchor_ids=sc.anchor_ids,
                    label=f"{sc.scenario_id}/{bid}/d{d_key}",
                )
                fold_uv_res: list[dict[str, dict[str, float]]] = []
                for f_idx, (tr_idx, te_idx) in enumerate(folds):
                    uv_state = _build_uv_fold_state(
                        sc, x_raw, tr_idx, te_idx, cfg.uv_stalk_dim
                    )
                    sc_uv_min_cov = min(sc_uv_min_cov, float(uv_state["edge_coverage"]))
                    rng_uv = np.random.default_rng(
                        base_seed + 1009 + d_idx * 997 + s_idx * 131 + b_idx * 29 + f_idx * 7
                    )
                    derangs = _sample_action_derangements(
                        n_actions, cfg.n_null_trials, rng_uv
                    )
                    fold_uv_res.append(
                        _eval_uv_conditions(
                            uv_state["z_all"],
                            uv_state["s_all"],
                            uv_state["operators"],
                            uv_state["test_trans"],
                            derangs,
                        )
                    )
                uv_body_results.append(
                    _average_condition_dicts(fold_uv_res, uv_cond_names)
                )

            if min_cov_uv is None or sc_uv_min_cov < min_cov_uv:
                min_cov_uv = float(sc_uv_min_cov)

            sc_uv_summary = _average_condition_dicts(uv_body_results, uv_cond_names)
            uv_sheaf_cos = float(sc_uv_summary["sheaf_orthogonal"]["mean_cosine_sim"])  # type: ignore[index]
            uv_trans_cos = float(sc_uv_summary["translation_only"]["mean_cosine_sim"])  # type: ignore[index]
            uv_top1 = float(sc_uv_summary["sheaf_orthogonal"]["nn_top1_acc"])  # type: ignore[index]
            uv_delta = float(uv_sheaf_cos - uv_trans_cos)

            if pool == "primary_state_normal":
                depth_uv_normal_list.append(sc_uv_summary)
                normal_uv_cos_vals.append(uv_sheaf_cos)
                normal_uv_delta_vals.append(uv_delta)
                normal_uv_top1_vals.append(uv_top1)
            else:
                depth_uv_corrupt_list.append(sc_uv_summary)
                corrupt_uv_cos_vals.append(uv_sheaf_cos)
                corrupt_uv_delta_vals.append(uv_delta)
                corrupt_uv_top1_vals.append(uv_top1)

            # Track 1A: lexical-free s2s on primary_state_normal scenarios.
            sc_s2s_1_summary: dict[str, dict[str, float] | None] | None = None
            sc_s2s_2nr_summary: dict[str, dict[str, float] | None] | None = None
            sc_s2s_2all_summary: dict[str, dict[str, float] | None] | None = None
            sc_s2s_2inv_summary: dict[str, dict[str, float] | None] | None = None
            sc_s2s_comm: float | None = None
            sc_s2s_min_cov = 1.0

            if pool == "primary_state_normal":
                s2s_1_bodies: list[dict[str, dict[str, float] | None]] = []
                s2s_2nr_bodies: list[dict[str, dict[str, float] | None]] = []
                s2s_2all_bodies: list[dict[str, dict[str, float] | None]] = []
                s2s_2inv_bodies: list[dict[str, dict[str, float] | None]] = []
                s2s_comm_bodies: list[float] = []

                for b_idx, bid in enumerate(body_ids):
                    x_raw = _extract_embedding_array(
                        sc_acts[bid][depth],
                        expected_n=n,
                        anchor_ids=sc.anchor_ids,
                        label=f"{sc.scenario_id}/{bid}/d{d_key}",
                    )
                    f_1s: list[dict[str, dict[str, float]]] = []
                    f_2nr: list[dict[str, dict[str, float]]] = []
                    f_2all: list[dict[str, dict[str, float]]] = []
                    f_2inv: list[dict[str, dict[str, float]]] = []
                    f_comms: list[float] = []

                    for f_idx, (tr_idx, te_idx) in enumerate(folds):
                        s2s_state = _build_s2s_fold_state(
                            x_raw,
                            base_anchors,
                            tr_idx,
                            s2s_edges,
                            n_actions,
                            cfg.s2s_stalk_dim,
                        )
                        sc_s2s_min_cov = min(
                            sc_s2s_min_cov, float(s2s_state["edge_coverage"])
                        )
                        f_comms.append(float(s2s_state["commutator_fro_mean"]))

                        splits = _extract_test_s2s_splits(
                            s2s_graph, te_idx, s2s_state["anchor_to_local"]
                        )
                        rng_s2s = np.random.default_rng(
                            base_seed
                            + 2027
                            + d_idx * 997
                            + s_idx * 131
                            + b_idx * 29
                            + f_idx * 7
                        )
                        derangs = _sample_action_derangements(
                            n_actions, cfg.n_null_trials, rng_s2s
                        )

                        res_1 = _eval_s2s_1step_conditions(
                            s2s_state["z_base"],
                            s2s_state["operators"],
                            s2s_state["translation_deltas"],
                            splits["test_1step"],
                            derangs,
                        )
                        if res_1 is not None:
                            f_1s.append(res_1)

                        res_2nr = _eval_s2s_2step_conditions(
                            s2s_state["z_base"],
                            s2s_state["operators"],
                            s2s_state["translation_deltas"],
                            splits["test_2step_nr"],
                            derangs,
                        )
                        if res_2nr is not None:
                            f_2nr.append(res_2nr)

                        res_2all = _eval_s2s_2step_conditions(
                            s2s_state["z_base"],
                            s2s_state["operators"],
                            s2s_state["translation_deltas"],
                            splits["test_2step_all"],
                            derangs,
                        )
                        if res_2all is not None:
                            f_2all.append(res_2all)

                        res_2inv = _eval_s2s_2step_conditions(
                            s2s_state["z_base"],
                            s2s_state["operators"],
                            s2s_state["translation_deltas"],
                            splits["test_2step_inv"],
                            derangs,
                        )
                        if res_2inv is not None:
                            f_2inv.append(res_2inv)

                    if len(f_1s) > 0:
                        s2s_1_bodies.append(
                            _average_condition_dicts(f_1s, s2s_cond_names)
                        )
                    if len(f_2nr) > 0:
                        s2s_2nr_bodies.append(
                            _average_condition_dicts(f_2nr, s2s_cond_names)
                        )
                    if len(f_2all) > 0:
                        s2s_2all_bodies.append(
                            _average_condition_dicts(f_2all, s2s_cond_names)
                        )
                    if len(f_2inv) > 0:
                        s2s_2inv_bodies.append(
                            _average_condition_dicts(f_2inv, s2s_cond_names)
                        )
                    s2s_comm_bodies.append(_safe_mean(f_comms))

                if min_cov_s2s is None or sc_s2s_min_cov < min_cov_s2s:
                    min_cov_s2s = float(sc_s2s_min_cov)

                if len(s2s_1_bodies) > 0:
                    sc_s2s_1_summary = _average_condition_dicts(
                        s2s_1_bodies, s2s_cond_names
                    )
                    depth_s2s_1step_list.append(sc_s2s_1_summary)
                if len(s2s_2nr_bodies) > 0:
                    sc_s2s_2nr_summary = _average_condition_dicts(
                        s2s_2nr_bodies, s2s_cond_names
                    )
                    depth_s2s_2nr_list.append(sc_s2s_2nr_summary)
                if len(s2s_2all_bodies) > 0:
                    sc_s2s_2all_summary = _average_condition_dicts(
                        s2s_2all_bodies, s2s_cond_names
                    )
                    depth_s2s_2all_list.append(sc_s2s_2all_summary)
                if len(s2s_2inv_bodies) > 0:
                    sc_s2s_2inv_summary = _average_condition_dicts(
                        s2s_2inv_bodies, s2s_cond_names
                    )
                    depth_s2s_2inv_list.append(sc_s2s_2inv_summary)
                sc_s2s_comm = _safe_mean(s2s_comm_bodies)
                depth_s2s_comm_list.append(sc_s2s_comm)

            if is_analysis_depth:
                per_scenario_analysis[sc.scenario_id] = {
                    "scenario_id": sc.scenario_id,
                    "pool": pool,
                    "algebra_class": sc.algebra_class,
                    "min_train_edge_coverage_uv": float(sc_uv_min_cov),
                    "min_train_edge_coverage_s2s": (
                        float(sc_s2s_min_cov)
                        if pool == "primary_state_normal"
                        else None
                    ),
                    "s2s_1step": sc_s2s_1_summary,
                    "s2s_2step_non_returning": sc_s2s_2nr_summary,
                    "s2s_2step_all": sc_s2s_2all_summary,
                    "s2s_2step_involution": sc_s2s_2inv_summary,
                    "s2s_commutator_fro_mean": sc_s2s_comm,
                    "uv": sc_uv_summary,
                    "uv_delta_vs_translation_cosine": uv_delta,
                }
                if (
                    pool == "primary_state_normal"
                    and sc.algebra_class in alg_accum
                ):
                    bucket = alg_accum[sc.algebra_class]
                    if sc_s2s_1_summary is not None:
                        bucket["s2s_1step"].append(sc_s2s_1_summary)
                    if sc_s2s_2nr_summary is not None:
                        bucket["s2s_2step_non_returning"].append(sc_s2s_2nr_summary)
                    if sc_s2s_comm is not None:
                        bucket["s2s_commutator_fro_mean"].append(sc_s2s_comm)
                    bucket["uv"].append(sc_uv_summary)

        has_both = len(normal_uv_cos_vals) > 0 and len(corrupt_uv_cos_vals) > 0
        auroc_cos = (
            float(
                TwoAxisOODDetector.compute_auroc(
                    normal_uv_cos_vals, corrupt_uv_cos_vals
                )
            )
            if has_both
            else None
        )
        auroc_delta = (
            float(
                TwoAxisOODDetector.compute_auroc(
                    normal_uv_delta_vals, corrupt_uv_delta_vals
                )
            )
            if has_both
            else None
        )
        auroc_top1 = (
            float(
                TwoAxisOODDetector.compute_auroc(
                    normal_uv_top1_vals, corrupt_uv_top1_vals
                )
            )
            if has_both
            else None
        )

        by_depth[d_key] = {
            "depth_pct": float(depth),
            "n_primary_state_normal": int(len(depth_uv_normal_list)),
            "n_anomaly_state_corrupt": int(len(depth_uv_corrupt_list)),
            "s2s_1step": (
                _average_condition_dicts(depth_s2s_1step_list, s2s_cond_names)
                if len(depth_s2s_1step_list) > 0
                else None
            ),
            "s2s_2step_non_returning": (
                _average_condition_dicts(depth_s2s_2nr_list, s2s_cond_names)
                if len(depth_s2s_2nr_list) > 0
                else None
            ),
            "s2s_2step_all": (
                _average_condition_dicts(depth_s2s_2all_list, s2s_cond_names)
                if len(depth_s2s_2all_list) > 0
                else None
            ),
            "s2s_2step_involution": (
                _average_condition_dicts(depth_s2s_2inv_list, s2s_cond_names)
                if len(depth_s2s_2inv_list) > 0
                else None
            ),
            "s2s_commutator_fro_mean": (
                _safe_mean(depth_s2s_comm_list)
                if len(depth_s2s_comm_list) > 0
                else None
            ),
            "uv_normal": (
                _average_condition_dicts(depth_uv_normal_list, uv_cond_names)
                if len(depth_uv_normal_list) > 0
                else None
            ),
            "uv_corrupt": (
                _average_condition_dicts(depth_uv_corrupt_list, uv_cond_names)
                if len(depth_uv_corrupt_list) > 0
                else None
            ),
            "uv_normal_vs_corrupt_auroc": auroc_cos,
            "uv_normal_vs_corrupt_delta_auroc": auroc_delta,
            "uv_normal_vs_corrupt_nn_top1_auroc": auroc_top1,
        }

    by_algebra_class: dict[str, dict[str, Any]] = {}
    for cls_name, bucket in alg_accum.items():
        by_algebra_class[cls_name] = {
            "n_scenarios": int(len(bucket["uv"])),
            "s2s_1step": (
                _average_condition_dicts(bucket["s2s_1step"], s2s_cond_names)
                if len(bucket["s2s_1step"]) > 0
                else None
            ),
            "s2s_2step_non_returning": (
                _average_condition_dicts(
                    bucket["s2s_2step_non_returning"], s2s_cond_names
                )
                if len(bucket["s2s_2step_non_returning"]) > 0
                else None
            ),
            "s2s_commutator_fro_mean": (
                _safe_mean(bucket["s2s_commutator_fro_mean"])
                if len(bucket["s2s_commutator_fro_mean"]) > 0
                else None
            ),
            "uv_normal": (
                _average_condition_dicts(bucket["uv"], uv_cond_names)
                if len(bucket["uv"]) > 0
                else None
            ),
        }

    a_key = _format_depth_key(cfg.analysis_depth_pct)
    l0_key = _format_depth_key(cfg.layer0_depth_pct)
    return {
        "analysis_depth_pct": float(cfg.analysis_depth_pct),
        "layer0_depth_pct": float(cfg.layer0_depth_pct),
        "min_train_edge_coverage_s2s": (
            0.0 if min_cov_s2s is None else float(min_cov_s2s)
        ),
        "min_train_edge_coverage_uv": (
            0.0 if min_cov_uv is None else float(min_cov_uv)
        ),
        "by_depth": by_depth,
        "at_analysis_depth": by_depth.get(a_key),
        "at_layer0": by_depth.get(l0_key),
        "by_algebra_class": by_algebra_class,
        "per_scenario": per_scenario_analysis,
    }


# ---------------------------------------------------------------------------
# 4. Pillar 2 — Cross-Architecture Zero-Shot Gauge Conjugation Transfer
# ---------------------------------------------------------------------------


_TRANSFER_UV_CONDS: tuple[str, ...] = (
    "transfer_sheaf",
    "target_self_sheaf",
    "translation_only",
    "unaligned_donor",
    "rewired_action_null",
    "shuffled_gauge_null",
    "layer0_donor_transfer",
)

_TRANSFER_S2S_CONDS: tuple[str, ...] = (
    "transfer_sheaf",
    "target_self_sheaf",
    "identity",
    "unaligned_donor",
    "rewired_action_null",
    "shuffled_gauge_null",
    "layer0_donor_transfer",
)


def _classify_pair_tags(
    donor: str,
    target: str,
    body_families: Mapping[str, str] | None,
) -> tuple[bool, str]:
    if body_families is None:
        return False, "same_family"
    fam_a = str(body_families.get(donor, "unknown")).strip().lower()
    fam_b = str(body_families.get(target, "unknown")).strip().lower()
    if fam_a == fam_b:
        return False, "same_family"
    return True, f"{fam_a}_to_{fam_b}"


def _summarize_transfer_block(
    items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if len(items) == 0:
        return {
            "n_entries": 0,
            "uv": None,
            "uv_retention_vs_self": None,
            "s2s_1step": None,
            "s2s_1step_retention_vs_self": None,
            "s2s_2step_non_returning": None,
            "s2s_2step_retention_vs_self": None,
            "s2s_2step_all": None,
            "gauge_align_train_cos": None,
            "gauge_align_test_cos": None,
        }

    uv_list = [it["uv"] for it in items if it.get("uv") is not None]
    s1_list = [it["s2s_1step"] for it in items if it.get("s2s_1step") is not None]
    s2nr_list = [
        it["s2s_2step_non_returning"]
        for it in items
        if it.get("s2s_2step_non_returning") is not None
    ]
    s2all_list = [
        it["s2s_2step_all"] for it in items if it.get("s2s_2step_all") is not None
    ]

    uv_avg = (
        _average_condition_dicts(uv_list, _TRANSFER_UV_CONDS)
        if len(uv_list) > 0
        else None
    )
    s1_avg = (
        _average_condition_dicts(s1_list, _TRANSFER_S2S_CONDS)
        if len(s1_list) > 0
        else None
    )
    s2nr_avg = (
        _average_condition_dicts(s2nr_list, _TRANSFER_S2S_CONDS)
        if len(s2nr_list) > 0
        else None
    )
    s2all_avg = (
        _average_condition_dicts(s2all_list, _TRANSFER_S2S_CONDS)
        if len(s2all_list) > 0
        else None
    )

    uv_ret = (
        _compute_retention_vs_self(
            float(uv_avg["transfer_sheaf"]["mean_cosine_sim"]),  # type: ignore[index]
            float(uv_avg["target_self_sheaf"]["mean_cosine_sim"]),  # type: ignore[index]
        )
        if uv_avg is not None
        and uv_avg.get("transfer_sheaf") is not None
        and uv_avg.get("target_self_sheaf") is not None
        else None
    )
    s1_ret = (
        _compute_retention_vs_self(
            float(s1_avg["transfer_sheaf"]["mean_cosine_sim"]),  # type: ignore[index]
            float(s1_avg["target_self_sheaf"]["mean_cosine_sim"]),  # type: ignore[index]
        )
        if s1_avg is not None
        and s1_avg.get("transfer_sheaf") is not None
        and s1_avg.get("target_self_sheaf") is not None
        else None
    )
    s2_ret = (
        _compute_retention_vs_self(
            float(s2nr_avg["transfer_sheaf"]["mean_cosine_sim"]),  # type: ignore[index]
            float(s2nr_avg["target_self_sheaf"]["mean_cosine_sim"]),  # type: ignore[index]
        )
        if s2nr_avg is not None
        and s2nr_avg.get("transfer_sheaf") is not None
        and s2nr_avg.get("target_self_sheaf") is not None
        else None
    )

    return {
        "n_entries": int(len(items)),
        "uv": uv_avg,
        "uv_retention_vs_self": uv_ret,
        "s2s_1step": s1_avg,
        "s2s_1step_retention_vs_self": s1_ret,
        "s2s_2step_non_returning": s2nr_avg,
        "s2s_2step_retention_vs_self": s2_ret,
        "s2s_2step_all": s2all_avg,
        "gauge_align_train_cos": _safe_optional_mean(
            [it.get("gauge_align_train_cos") for it in items]
        ),
        "gauge_align_test_cos": _safe_optional_mean(
            [it.get("gauge_align_test_cos") for it in items]
        ),
    }


def _eval_pair_uv_transfer_fold(
    donor_uv: Mapping[str, Any],
    target_uv: Mapping[str, Any],
    donor_uv_l0: Mapping[str, Any],
    derangements: Sequence[np.ndarray],
    rng: np.random.Generator,
    n_null_trials: int,
) -> dict[str, dict[str, float]]:
    tr_base = target_uv["tr_base_anchors"]
    z_a = donor_uv["z_all"]
    z_b = target_uv["z_all"]
    q_a = donor_uv["operators"]
    q_b = target_uv["operators"]
    z_a_l0 = donor_uv_l0["z_all"]
    q_a_l0 = donor_uv_l0["operators"]

    test_trans = target_uv["test_trans"]
    te_u = test_trans[:, 0]
    te_a = test_trans[:, 1]
    te_v = test_trans[:, 2]

    unique_dst = np.asarray(sorted({int(v) for v in te_v.tolist()}), dtype=np.int64)
    dst_to_pos = {int(v): pos for pos, v in enumerate(unique_dst.tolist())}
    true_pos = np.asarray([dst_to_pos[int(v)] for v in te_v.tolist()], dtype=np.int64)

    # Static orthogonal gauge fit STRICTLY on static train base states (ZERO target transitions!).
    r_ab = fit_orthogonal_gauge(z_a[tr_base], z_b[tr_base])
    q_hat = conjugate_sheaf_operators(q_a, r_ab)

    # Layer-0 donor control.
    r_l0 = fit_orthogonal_gauge(z_a_l0[tr_base], z_b[tr_base])
    q_hat_l0 = conjugate_sheaf_operators(q_a_l0, r_l0)

    def _eval_ops(ops: np.ndarray, act_idx: np.ndarray) -> dict[str, float]:
        pred = np.einsum("ti,tji->tj", z_b[te_u], ops[act_idx])
        return evaluate_operator_predictions(pred, z_b[te_v], z_b[unique_dst], true_pos)

    m_transfer = _eval_ops(q_hat, te_a)
    m_self = _eval_ops(q_b, te_a)
    m_trans = evaluate_operator_predictions(
        z_b[te_u], z_b[te_v], z_b[unique_dst], true_pos
    )
    m_unaligned = _eval_ops(q_a, te_a)
    m_l0 = _eval_ops(q_hat_l0, te_a)

    rewired_list = [_eval_ops(q_hat, perm[te_a]) for perm in derangements]
    m_rewired = _average_metric_dicts(rewired_list)

    shuf_list = []
    n_tb = int(tr_base.shape[0])
    for _ in range(n_null_trials):
        perm_b = rng.permutation(n_tb)
        r_perm = fit_orthogonal_gauge(z_a[tr_base][perm_b], z_b[tr_base])
        q_perm = conjugate_sheaf_operators(q_a, r_perm)
        shuf_list.append(_eval_ops(q_perm, te_a))
    m_shuf = _average_metric_dicts(shuf_list)

    if m_rewired is None or m_shuf is None:
        raise ValueError("Null evaluation lists must be non-empty.")

    return {
        "transfer_sheaf": m_transfer,
        "target_self_sheaf": m_self,
        "translation_only": m_trans,
        "unaligned_donor": m_unaligned,
        "rewired_action_null": m_rewired,
        "shuffled_gauge_null": m_shuf,
        "layer0_donor_transfer": m_l0,
    }


def _eval_pair_s2s_transfer_fold(
    donor_s2s: Mapping[str, Any],
    target_s2s: Mapping[str, Any],
    donor_s2s_l0: Mapping[str, Any],
    splits: Mapping[str, np.ndarray],
    derangements: Sequence[np.ndarray],
    rng: np.random.Generator,
    n_null_trials: int,
) -> dict[str, Any]:
    tr_loc = target_s2s["tr_base_local"]
    n_base = int(target_s2s["n_base"])
    tr_loc_set = set(tr_loc.tolist())
    te_loc = np.asarray(
        [i for i in range(n_base) if i not in tr_loc_set], dtype=np.int64
    )

    z_a = donor_s2s["z_base"]
    z_b = target_s2s["z_base"]
    q_a = donor_s2s["operators"]
    q_b = target_s2s["operators"]
    z_a_l0 = donor_s2s_l0["z_base"]
    q_a_l0 = donor_s2s_l0["operators"]

    r_ab = fit_orthogonal_gauge(z_a[tr_loc], z_b[tr_loc])
    q_hat = conjugate_sheaf_operators(q_a, r_ab)

    r_l0 = fit_orthogonal_gauge(z_a_l0[tr_loc], z_b[tr_loc])
    q_hat_l0 = conjugate_sheaf_operators(q_a_l0, r_l0)

    # Pre-sample shuffled gauge operators once per fold for consistent 1-step & 2-step null.
    shuf_q_list: list[np.ndarray] = []
    n_tb = int(tr_loc.shape[0])
    for _ in range(n_null_trials):
        perm_b = rng.permutation(n_tb)
        r_perm = fit_orthogonal_gauge(z_a[tr_loc][perm_b], z_b[tr_loc])
        shuf_q_list.append(conjugate_sheaf_operators(q_a, r_perm))

    # Diagnostic static base alignment cosine on train and held-out test base states.
    align_tr = evaluate_operator_predictions(
        z_a[tr_loc] @ r_ab.T, z_b[tr_loc], z_b, tr_loc
    )["mean_cosine_sim"]
    align_te = (
        evaluate_operator_predictions(
            z_a[te_loc] @ r_ab.T, z_b[te_loc], z_b, te_loc
        )["mean_cosine_sim"]
        if te_loc.size > 0
        else None
    )

    def _eval_1step(arr: np.ndarray) -> dict[str, dict[str, float]] | None:
        if arr.shape[0] == 0:
            return None
        u0, a, u1 = arr[:, 0], arr[:, 1], arr[:, 2]
        zu0, zu1 = z_b[u0], z_b[u1]

        def _op(ops: np.ndarray, act_idx: np.ndarray) -> dict[str, float]:
            pred = np.einsum("ti,tji->tj", zu0, ops[act_idx])
            return evaluate_operator_predictions(pred, zu1, z_b, u1)

        m_rew = _average_metric_dicts([_op(q_hat, perm[a]) for perm in derangements])
        m_shuf = _average_metric_dicts([_op(qp, a) for qp in shuf_q_list])
        if m_rew is None or m_shuf is None:
            raise ValueError("Null 1-step transfer lists must be non-empty.")
        return {
            "transfer_sheaf": _op(q_hat, a),
            "target_self_sheaf": _op(q_b, a),
            "identity": evaluate_operator_predictions(zu0, zu1, z_b, u1),
            "unaligned_donor": _op(q_a, a),
            "rewired_action_null": m_rew,
            "shuffled_gauge_null": m_shuf,
            "layer0_donor_transfer": _op(q_hat_l0, a),
        }

    def _eval_2step(arr: np.ndarray) -> dict[str, dict[str, float]] | None:
        if arr.shape[0] == 0:
            return None
        u0, a, b, u2 = arr[:, 0], arr[:, 1], arr[:, 3], arr[:, 4]
        zu0, zu2 = z_b[u0], z_b[u2]

        def _op2(ops: np.ndarray, act_a: np.ndarray, act_b: np.ndarray) -> dict[str, float]:
            z_mid = np.einsum("ti,tji->tj", zu0, ops[act_a])
            pred = np.einsum("ti,tji->tj", z_mid, ops[act_b])
            return evaluate_operator_predictions(pred, zu2, z_b, u2)

        m_rew = _average_metric_dicts(
            [_op2(q_hat, perm[a], perm[b]) for perm in derangements]
        )
        m_shuf = _average_metric_dicts([_op2(qp, a, b) for qp in shuf_q_list])
        if m_rew is None or m_shuf is None:
            raise ValueError("Null 2-step transfer lists must be non-empty.")
        return {
            "transfer_sheaf": _op2(q_hat, a, b),
            "target_self_sheaf": _op2(q_b, a, b),
            "identity": evaluate_operator_predictions(zu0, zu2, z_b, u2),
            "unaligned_donor": _op2(q_a, a, b),
            "rewired_action_null": m_rew,
            "shuffled_gauge_null": m_shuf,
            "layer0_donor_transfer": _op2(q_hat_l0, a, b),
        }

    return {
        "s2s_1step": _eval_1step(splits["test_1step"]),
        "s2s_2step_non_returning": _eval_2step(splits["test_2step_nr"]),
        "s2s_2step_all": _eval_2step(splits["test_2step_all"]),
        "gauge_align_train_cos": float(align_tr),
        "gauge_align_test_cos": align_te,
    }


def _evaluate_s2s_rank_ablation(
    primary_scenarios: Sequence[ScenarioSpec],
    activations_by_scenario: Mapping[str, Mapping[str, Mapping[float, Any]]],
    folds_by_scenario: Mapping[str, Sequence[tuple[np.ndarray, np.ndarray]]],
    s2s_graphs_by_scenario: Mapping[str, Mapping[str, Any]],
    *,
    body_ids: Sequence[str],
    ordered_pairs: Sequence[tuple[str, str]],
    pair_meta: Mapping[str, Mapping[str, Any]],
    has_cross_family: bool,
    cfg: SheafTransferConfig,
    base_seed: int,
) -> dict[str, Any]:
    """Evaluate s2s 1-step & 2-step self/transfer across ``k in (2, 4, 8, 16, 23)``."""
    depth = float(cfg.analysis_depth_pct)
    d_key = _format_depth_key(depth)
    pair_set_used = "cross_family" if has_cross_family else "all_pairs"
    active_pairs = [
        (d, t)
        for d, t in ordered_pairs
        if (not has_cross_family)
        or pair_meta[f"{d}->{t}"]["pair_type"] == "cross_family"
    ]

    # Precompute full centered SVD once per (scenario, body, fold).
    svd_cache: dict[str, list[dict[str, dict[str, Any]]]] = {}
    fold_splits_by_sc: dict[str, list[dict[str, np.ndarray]]] = {}
    min_fold_eff_rank: int | None = None
    min_overall_base_rank: int | None = None

    max_req_k = max(_RANK_ABLATION_KS)
    for sc in primary_scenarios:
        sc_acts = activations_by_scenario[sc.scenario_id]
        folds = folds_by_scenario[sc.scenario_id]
        n = len(sc.prompts)
        s2s_graph = s2s_graphs_by_scenario[sc.scenario_id]
        base_anchors = np.asarray(s2s_graph["base_anchor_indices"], dtype=np.int64)
        s2s_edges = np.asarray(s2s_graph["s2s_edges"], dtype=np.int64)
        anchor_to_local = {int(a): i for i, a in enumerate(base_anchors.tolist())}

        x_by_body = {
            bid: _extract_embedding_array(
                sc_acts[bid][depth],
                expected_n=n,
                anchor_ids=sc.anchor_ids,
                label=f"{sc.scenario_id}/{bid}/d{d_key}",
            )
            for bid in body_ids
        }
        sc_base_rank = min(
            max(int(base_anchors.shape[0]) - 1, 1),
            min(int(x_by_body[bid].shape[1]) for bid in body_ids),
        )
        if min_overall_base_rank is None or sc_base_rank < min_overall_base_rank:
            min_overall_base_rank = sc_base_rank

        sc_folds: list[dict[str, dict[str, Any]]] = []
        sc_splits: list[dict[str, np.ndarray]] = []
        for tr_idx, te_idx in folds:
            tr_set = set(tr_idx.tolist())
            tr_base_anchors = np.asarray(
                [int(a) for a in base_anchors.tolist() if int(a) in tr_set],
                dtype=np.int64,
            )
            tr_base_local = np.asarray(
                [anchor_to_local[int(a)] for a in tr_base_anchors.tolist()],
                dtype=np.int64,
            )
            tr_u_loc: list[int] = []
            tr_a_list: list[int] = []
            tr_v_loc: list[int] = []
            for row_idx in range(s2s_edges.shape[0]):
                u0 = int(s2s_edges[row_idx, 0])
                a = int(s2s_edges[row_idx, 1])
                u1 = int(s2s_edges[row_idx, 2])
                if u0 in tr_set and u1 in tr_set:
                    tr_u_loc.append(anchor_to_local[u0])
                    tr_a_list.append(a)
                    tr_v_loc.append(anchor_to_local[u1])

            fold_map: dict[str, dict[str, Any]] = {}
            for bid in body_ids:
                x_raw = x_by_body[bid]
                fold_rank = min(
                    max(int(tr_base_anchors.size) - 1, 1), int(x_raw.shape[1])
                )
                if min_fold_eff_rank is None or fold_rank < min_fold_eff_rank:
                    min_fold_eff_rank = fold_rank

                mu_tr = np.mean(x_raw[tr_base_anchors], axis=0, keepdims=True)
                x_tr_c = x_raw[tr_base_anchors] - mu_tr
                scale = float(np.max(np.abs(x_tr_c)))
                if not math.isfinite(scale) or scale <= _SCALE_EPS:
                    v_full = np.zeros((x_raw.shape[1], 0), dtype=np.float64)
                    s_vals = np.zeros((0,), dtype=np.float64)
                    total_var = 0.0
                else:
                    _, s_vals, vt = np.linalg.svd(x_tr_c / scale, full_matrices=False)
                    total_var = float(np.sum(s_vals * s_vals))
                    r_take = min(max_req_k, int(vt.shape[0]))
                    vt_r = vt[:r_take].copy()
                    max_cols = np.argmax(np.abs(vt_r), axis=1)
                    pivots = vt_r[np.arange(r_take), max_cols]
                    signs = np.where(pivots < 0.0, -1.0, 1.0)
                    vt_r *= signs[:, None]
                    v_full = vt_r.T.astype(np.float64, copy=False)

                x_base_c = x_raw[base_anchors] - mu_tr
                z_proj_full = (
                    x_base_c @ v_full
                    if v_full.shape[1] > 0
                    else np.zeros((base_anchors.shape[0], 0), dtype=np.float64)
                )
                fold_map[bid] = {
                    "z_proj_full": z_proj_full,
                    "s_vals": s_vals,
                    "total_var": total_var,
                    "tr_base_local": tr_base_local,
                    "tr_u_arr": np.asarray(tr_u_loc, dtype=np.int64),
                    "tr_v_arr": np.asarray(tr_v_loc, dtype=np.int64),
                    "tr_a_arr": np.asarray(tr_a_list, dtype=np.int64),
                }
            sc_folds.append(fold_map)
            sc_splits.append(_extract_test_s2s_splits(s2s_graph, te_idx, anchor_to_local))
        svd_cache[sc.scenario_id] = sc_folds
        fold_splits_by_sc[sc.scenario_id] = sc_splits

    max_eff_rank = 0 if min_fold_eff_rank is None else int(min_fold_eff_rank)
    overall_base_rank = 0 if min_overall_base_rank is None else int(min_overall_base_rank)
    if max_eff_rank < 2:
        return {
            "available": False,
            "depth_pct": depth,
            "k_grid_requested": [int(k) for k in _RANK_ABLATION_KS],
            "pair_set_used": pair_set_used,
            "max_effective_rank": max_eff_rank,
            "overall_base_centered_max_rank": overall_base_rank,
            "by_k": {},
        }

    eval_cache_by_keff: dict[int, dict[str, Any]] = {}
    by_k: dict[str, dict[str, Any]] = {}

    for k_req in _RANK_ABLATION_KS:
        k_eff = min(int(k_req), max_eff_rank)
        if k_eff in eval_cache_by_keff:
            cached = dict(eval_cache_by_keff[k_eff])
            cached["k_requested"] = int(k_req)
            cached["clamped"] = bool(k_eff != int(k_req))
            by_k[str(k_req)] = cached
            continue

        evr_all: list[float] = []
        evr_by_body: dict[str, list[float]] = {bid: [] for bid in body_ids}
        self_1s_scs: list[dict[str, dict[str, float] | None]] = []
        self_2nr_scs: list[dict[str, dict[str, float] | None]] = []
        pair_1s_entries: dict[str, list[dict[str, dict[str, float]]]] = {
            f"{d}->{t}": [] for d, t in active_pairs
        }
        pair_2nr_entries: dict[str, list[dict[str, dict[str, float]]]] = {
            f"{d}->{t}": [] for d, t in active_pairs
        }

        for s_idx, sc in enumerate(primary_scenarios):
            n_actions = len(sc.action_labels)  # type: ignore[arg-type]
            sc_folds = svd_cache[sc.scenario_id]
            sc_splits = fold_splits_by_sc[sc.scenario_id]

            # Build k_eff stalk coordinates & operators per fold/body.
            k_fold_states: list[dict[str, dict[str, Any]]] = []
            for f_idx, f_map in enumerate(sc_folds):
                cur_states: dict[str, dict[str, Any]] = {}
                for bid in body_ids:
                    info = f_map[bid]
                    z_proj = info["z_proj_full"]
                    z_k = np.zeros((z_proj.shape[0], k_eff), dtype=np.float64)
                    take = min(k_eff, int(z_proj.shape[1]))
                    if take > 0:
                        z_k[:, :take] = z_proj[:, :take]
                    tr_loc = info["tr_base_local"]
                    s_tr = float(np.max(np.abs(z_k[tr_loc])))
                    if math.isfinite(s_tr) and s_tr > _SCALE_EPS:
                        z_k = z_k / s_tr

                    s_vals = info["s_vals"]
                    t_var = float(info["total_var"])
                    evr = (
                        float(np.sum(s_vals[:take] * s_vals[:take]) / t_var)
                        if t_var > _SCALE_EPS and take > 0
                        else 0.0
                    )
                    evr_all.append(_clean_float(evr))
                    evr_by_body[bid].append(_clean_float(evr))

                    tr_u = info["tr_u_arr"]
                    if tr_u.size > 0:
                        fit = fit_action_sheaf_operators(
                            z_k[tr_u],
                            z_k[info["tr_v_arr"]],
                            info["tr_a_arr"],
                            n_actions,
                            action_center=False,
                        )
                    else:
                        fit = fit_action_sheaf_operators(
                            np.zeros((0, k_eff), dtype=np.float64),
                            np.zeros((0, k_eff), dtype=np.float64),
                            np.zeros((0,), dtype=np.int64),
                            n_actions,
                            action_center=False,
                        )
                    cur_states[bid] = {
                        "z_base": z_k,
                        "tr_base_local": tr_loc,
                        "n_base": int(z_k.shape[0]),
                        "operators": fit["operators"],
                        "translation_deltas": fit["translation_deltas"],
                    }
                k_fold_states.append(cur_states)

            # Self evaluation across bodies (Pillar 1 style).
            sc_1_bodies: list[dict[str, dict[str, float] | None]] = []
            sc_2_bodies: list[dict[str, dict[str, float] | None]] = []
            for b_idx, bid in enumerate(body_ids):
                f_1s: list[dict[str, dict[str, float]]] = []
                f_2nr: list[dict[str, dict[str, float]]] = []
                for f_idx in range(len(sc_folds)):
                    rng_self = np.random.default_rng(
                        base_seed + 6101 + k_eff * 313 + s_idx * 131 + b_idx * 29 + f_idx * 7
                    )
                    derangs = _sample_action_derangements(
                        n_actions, cfg.n_null_trials, rng_self
                    )
                    st = k_fold_states[f_idx][bid]
                    r1 = _eval_s2s_1step_conditions(
                        st["z_base"],
                        st["operators"],
                        st["translation_deltas"],
                        sc_splits[f_idx]["test_1step"],
                        derangs,
                    )
                    if r1 is not None:
                        f_1s.append(r1)
                    r2 = _eval_s2s_2step_conditions(
                        st["z_base"],
                        st["operators"],
                        st["translation_deltas"],
                        sc_splits[f_idx]["test_2step_nr"],
                        derangs,
                    )
                    if r2 is not None:
                        f_2nr.append(r2)
                if len(f_1s) > 0:
                    sc_1_bodies.append(_average_condition_dicts(f_1s, ("sheaf_orthogonal", "translation_only", "identity", "rewired_action_null")))
                if len(f_2nr) > 0:
                    sc_2_bodies.append(_average_condition_dicts(f_2nr, ("sheaf_orthogonal", "translation_only", "identity", "rewired_action_null")))
            if len(sc_1_bodies) > 0:
                self_1s_scs.append(_average_condition_dicts(sc_1_bodies, ("sheaf_orthogonal", "translation_only", "identity", "rewired_action_null")))
            if len(sc_2_bodies) > 0:
                self_2nr_scs.append(_average_condition_dicts(sc_2_bodies, ("sheaf_orthogonal", "translation_only", "identity", "rewired_action_null")))

            # Transfer evaluation across active pairs (Pillar 2 style).
            for p_idx, (donor, target) in enumerate(active_pairs):
                pkey = f"{donor}->{target}"
                pf_1s: list[dict[str, dict[str, float]]] = []
                pf_2nr: list[dict[str, dict[str, float]]] = []
                for f_idx in range(len(sc_folds)):
                    rng_pair = np.random.default_rng(
                        base_seed + 7103 + k_eff * 317 + s_idx * 151 + p_idx * 37 + f_idx * 11
                    )
                    derangs = _sample_action_derangements(
                        n_actions, cfg.n_null_trials, rng_pair
                    )
                    res_p = _eval_pair_s2s_transfer_fold(
                        k_fold_states[f_idx][donor],
                        k_fold_states[f_idx][target],
                        k_fold_states[f_idx][donor],
                        sc_splits[f_idx],
                        derangs,
                        rng_pair,
                        cfg.n_null_trials,
                    )
                    if res_p["s2s_1step"] is not None:
                        pf_1s.append(res_p["s2s_1step"])
                    if res_p["s2s_2step_non_returning"] is not None:
                        pf_2nr.append(res_p["s2s_2step_non_returning"])
                if len(pf_1s) > 0:
                    avg_p1 = _average_condition_dicts(pf_1s, _TRANSFER_S2S_CONDS)
                    pair_1s_entries[pkey].append({k: v for k, v in avg_p1.items() if v is not None})
                if len(pf_2nr) > 0:
                    avg_p2 = _average_condition_dicts(pf_2nr, _TRANSFER_S2S_CONDS)
                    pair_2nr_entries[pkey].append({k: v for k, v in avg_p2.items() if v is not None})

        self_1s_avg = _average_condition_dicts(
            self_1s_scs,
            ("sheaf_orthogonal", "translation_only", "identity", "rewired_action_null"),
        )
        self_2nr_avg = _average_condition_dicts(
            self_2nr_scs,
            ("sheaf_orthogonal", "translation_only", "identity", "rewired_action_null"),
        )

        pair_1s_avg_list = [
            _average_condition_dicts(pair_1s_entries[k], _TRANSFER_S2S_CONDS)
            for k in pair_1s_entries
            if len(pair_1s_entries[k]) > 0
        ]
        pair_2nr_avg_list = [
            _average_condition_dicts(pair_2nr_entries[k], _TRANSFER_S2S_CONDS)
            for k in pair_2nr_entries
            if len(pair_2nr_entries[k]) > 0
        ]
        trf_1s_avg = (
            _average_condition_dicts(pair_1s_avg_list, _TRANSFER_S2S_CONDS)
            if len(pair_1s_avg_list) > 0
            else {}
        )
        trf_2nr_avg = (
            _average_condition_dicts(pair_2nr_avg_list, _TRANSFER_S2S_CONDS)
            if len(pair_2nr_avg_list) > 0
            else {}
        )

        def _build_step_summary(
            self_blk: Mapping[str, dict[str, float] | None],
            trf_blk: Mapping[str, dict[str, float] | None],
        ) -> dict[str, Any]:
            trf_m = trf_blk.get("transfer_sheaf")
            tself_m = trf_blk.get("target_self_sheaf")
            ret = (
                _compute_retention_vs_self(
                    float(trf_m["mean_cosine_sim"]),
                    float(tself_m["mean_cosine_sim"]),
                )
                if trf_m is not None and tself_m is not None
                else None
            )
            return {
                "sheaf_orthogonal": self_blk.get("sheaf_orthogonal"),
                "target_self_sheaf": tself_m,
                "transfer_sheaf": trf_m,
                "rewired_action_null": trf_blk.get("rewired_action_null"),
                "self_rewired_action_null": self_blk.get("rewired_action_null"),
                "shuffled_gauge_null": trf_blk.get("shuffled_gauge_null"),
                "identity": trf_blk.get("identity") or self_blk.get("identity"),
                "retention_vs_self": _clean_float(ret) if ret is not None else None,
            }

        entry = {
            "k_requested": int(k_req),
            "k_effective": int(k_eff),
            "clamped": bool(k_eff != int(k_req)),
            "max_effective_rank": int(max_eff_rank),
            "k_over_max_eff_rank": _clean_float(float(k_eff) / float(max(max_eff_rank, 1))),
            "explained_variance_ratio_mean": _clean_float(_safe_mean(evr_all)),
            "explained_variance_ratio_min": _clean_float(min(evr_all)) if evr_all else 0.0,
            "explained_variance_ratio_max": _clean_float(max(evr_all)) if evr_all else 0.0,
            "explained_variance_ratio_per_body": {
                bid: _clean_float(_safe_mean(evr_by_body[bid])) for bid in body_ids
            },
            "s2s_1step": _build_step_summary(self_1s_avg, trf_1s_avg),
            "s2s_2step_non_returning": _build_step_summary(self_2nr_avg, trf_2nr_avg),
        }
        eval_cache_by_keff[k_eff] = entry
        by_k[str(k_req)] = entry

    return {
        "available": True,
        "depth_pct": depth,
        "k_grid_requested": [int(k) for k in _RANK_ABLATION_KS],
        "pair_set_used": pair_set_used,
        "max_effective_rank": int(max_eff_rank),
        "overall_base_centered_max_rank": int(overall_base_rank),
        "by_k": by_k,
    }


def evaluate_pillar2_cross_arch_sheaf_transfer(
    scenarios: Sequence[ScenarioSpec],
    activations_by_scenario: Mapping[str, Mapping[str, Mapping[float, Any]]],
    folds_by_scenario: Mapping[str, Sequence[tuple[np.ndarray, np.ndarray]]],
    pool_by_scenario: Mapping[str, Mapping[str, Any]],
    s2s_graphs_by_scenario: Mapping[str, Mapping[str, Any]],
    *,
    depth_pcts: Sequence[float],
    body_families: Mapping[str, str] | None = None,
    config: SheafTransferConfig | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Evaluate Pillar 2: cross-architecture zero-shot gauge conjugation transfer."""
    cfg = SheafTransferConfig() if config is None else config
    base_seed = (
        cfg.seed if seed is None else _validate_int_min(seed, "seed", min_value=0)
    )
    sorted_depths = tuple(sorted(float(d) for d in depth_pcts))
    if len(sorted_depths) == 0:
        raise ValueError("depth_pcts must be non-empty.")

    primary_scenarios = [
        sc
        for sc in scenarios
        if str(pool_by_scenario[sc.scenario_id]["pool"]) == "primary_state_normal"
        and sc.is_state_tracking
        and sc.transitions is not None
        and sc.action_labels is not None
    ]
    if len(primary_scenarios) == 0:
        return {
            "analysis_depth_pct": float(cfg.analysis_depth_pct),
            "layer0_depth_pct": float(cfg.layer0_depth_pct),
            "has_cross_family_pairs": False,
            "by_depth": {},
            "at_analysis_depth": None,
            "by_pair_type": {},
            "by_algebra_class": {},
            "per_pair": {},
            "per_scenario": {},
        }

    first_bodies = tuple(
        sorted(activations_by_scenario[primary_scenarios[0].scenario_id].keys())
    )
    ordered_pairs = [
        (donor, target)
        for donor in first_bodies
        for target in first_bodies
        if donor != target
    ]
    pair_meta: dict[str, dict[str, Any]] = {}
    has_cross_family = False
    for donor, target in ordered_pairs:
        pkey = f"{donor}->{target}"
        is_cross, dir_tag = _classify_pair_tags(donor, target, body_families)
        if is_cross:
            has_cross_family = True
        pair_meta[pkey] = {
            "donor_body": donor,
            "target_body": target,
            "pair_type": "cross_family" if is_cross else "same_family",
            "direction_tag": dir_tag,
        }

    # Pre-cache Layer-0 donor states per scenario & fold & body once.
    l0_depth = float(cfg.layer0_depth_pct)
    l0_uv_cache: dict[str, list[dict[str, dict[str, Any]]]] = {}
    l0_s2s_cache: dict[str, list[dict[str, dict[str, Any]]]] = {}

    for sc in primary_scenarios:
        sc_acts = activations_by_scenario[sc.scenario_id]
        folds = folds_by_scenario[sc.scenario_id]
        n = len(sc.prompts)
        n_actions = len(sc.action_labels)  # type: ignore[arg-type]
        s2s_graph = s2s_graphs_by_scenario[sc.scenario_id]
        base_anchors = np.asarray(s2s_graph["base_anchor_indices"], dtype=np.int64)
        s2s_edges = np.asarray(s2s_graph["s2s_edges"], dtype=np.int64)

        sc_l0_uv: list[dict[str, dict[str, Any]]] = []
        sc_l0_s2s: list[dict[str, dict[str, Any]]] = []
        x_l0_by_body = {
            bid: _extract_embedding_array(
                sc_acts[bid][l0_depth],
                expected_n=n,
                anchor_ids=sc.anchor_ids,
                label=f"{sc.scenario_id}/{bid}/d{_format_depth_key(l0_depth)}",
            )
            for bid in first_bodies
        }
        for tr_idx, te_idx in folds:
            fold_uv: dict[str, dict[str, Any]] = {}
            fold_s2s: dict[str, dict[str, Any]] = {}
            for bid in first_bodies:
                fold_uv[bid] = _build_uv_fold_state(
                    sc, x_l0_by_body[bid], tr_idx, te_idx, cfg.uv_stalk_dim
                )
                fold_s2s[bid] = _build_s2s_fold_state(
                    x_l0_by_body[bid],
                    base_anchors,
                    tr_idx,
                    s2s_edges,
                    n_actions,
                    cfg.s2s_stalk_dim,
                )
            sc_l0_uv.append(fold_uv)
            sc_l0_s2s.append(fold_s2s)
        l0_uv_cache[sc.scenario_id] = sc_l0_uv
        l0_s2s_cache[sc.scenario_id] = sc_l0_s2s

    by_depth: dict[str, dict[str, Any]] = {}
    analysis_per_pair: dict[str, dict[str, Any]] = {}
    analysis_per_scenario: dict[str, dict[str, Any]] = {}
    analysis_by_pair_type: dict[str, dict[str, Any]] = {}
    analysis_by_algebra_class: dict[str, dict[str, Any]] = {}

    for d_idx, depth in enumerate(sorted_depths):
        d_key = _format_depth_key(depth)
        is_analysis_depth = math.isclose(
            depth, cfg.analysis_depth_pct, rel_tol=0.0, abs_tol=1e-9
        )
        is_l0 = math.isclose(depth, l0_depth, rel_tol=0.0, abs_tol=1e-9)

        pair_sc_entries: dict[str, list[dict[str, Any]]] = {
            f"{a}->{b}": [] for a, b in ordered_pairs
        }
        sc_entries_at_depth: dict[str, dict[str, dict[str, Any]]] = {}
        alg_entries_cross: dict[str, list[dict[str, Any]]] = {
            "commutative": [],
            "noncommutative": [],
        }
        alg_entries_all: dict[str, list[dict[str, Any]]] = {
            "commutative": [],
            "noncommutative": [],
        }

        for s_idx, sc in enumerate(primary_scenarios):
            sc_acts = activations_by_scenario[sc.scenario_id]
            folds = folds_by_scenario[sc.scenario_id]
            n = len(sc.prompts)
            n_actions = len(sc.action_labels)  # type: ignore[arg-type]
            s2s_graph = s2s_graphs_by_scenario[sc.scenario_id]
            base_anchors = np.asarray(s2s_graph["base_anchor_indices"], dtype=np.int64)
            s2s_edges = np.asarray(s2s_graph["s2s_edges"], dtype=np.int64)

            if is_l0:
                cur_uv_folds = l0_uv_cache[sc.scenario_id]
                cur_s2s_folds = l0_s2s_cache[sc.scenario_id]
            else:
                x_d_by_body = {
                    bid: _extract_embedding_array(
                        sc_acts[bid][depth],
                        expected_n=n,
                        anchor_ids=sc.anchor_ids,
                        label=f"{sc.scenario_id}/{bid}/d{d_key}",
                    )
                    for bid in first_bodies
                }
                cur_uv_folds = []
                cur_s2s_folds = []
                for tr_idx, te_idx in folds:
                    f_uv: dict[str, dict[str, Any]] = {}
                    f_s2s: dict[str, dict[str, Any]] = {}
                    for bid in first_bodies:
                        f_uv[bid] = _build_uv_fold_state(
                            sc, x_d_by_body[bid], tr_idx, te_idx, cfg.uv_stalk_dim
                        )
                        f_s2s[bid] = _build_s2s_fold_state(
                            x_d_by_body[bid],
                            base_anchors,
                            tr_idx,
                            s2s_edges,
                            n_actions,
                            cfg.s2s_stalk_dim,
                        )
                    cur_uv_folds.append(f_uv)
                    cur_s2s_folds.append(f_s2s)

            # Precompute test s2s splits per fold.
            anchor_to_local = cur_s2s_folds[0][first_bodies[0]]["anchor_to_local"]
            fold_splits = [
                _extract_test_s2s_splits(s2s_graph, te_idx, anchor_to_local)
                for _tr_idx, te_idx in folds
            ]

            sc_pair_summaries: dict[str, dict[str, Any]] = {}
            for p_idx, (donor, target) in enumerate(ordered_pairs):
                pkey = f"{donor}->{target}"
                f_uv_list: list[dict[str, dict[str, float]]] = []
                f_s1_list: list[dict[str, dict[str, float]]] = []
                f_s2nr_list: list[dict[str, dict[str, float]]] = []
                f_s2all_list: list[dict[str, dict[str, float]]] = []
                f_align_tr: list[float] = []
                f_align_te: list[float | None] = []

                for f_idx in range(len(folds)):
                    rng_pair = np.random.default_rng(
                        base_seed
                        + 3037
                        + d_idx * 1009
                        + s_idx * 151
                        + p_idx * 37
                        + f_idx * 11
                    )
                    derangs = _sample_action_derangements(
                        n_actions, cfg.n_null_trials, rng_pair
                    )
                    uv_res = _eval_pair_uv_transfer_fold(
                        cur_uv_folds[f_idx][donor],
                        cur_uv_folds[f_idx][target],
                        l0_uv_cache[sc.scenario_id][f_idx][donor],
                        derangs,
                        rng_pair,
                        cfg.n_null_trials,
                    )
                    f_uv_list.append(uv_res)

                    s2s_res = _eval_pair_s2s_transfer_fold(
                        cur_s2s_folds[f_idx][donor],
                        cur_s2s_folds[f_idx][target],
                        l0_s2s_cache[sc.scenario_id][f_idx][donor],
                        fold_splits[f_idx],
                        derangs,
                        rng_pair,
                        cfg.n_null_trials,
                    )
                    if s2s_res["s2s_1step"] is not None:
                        f_s1_list.append(s2s_res["s2s_1step"])
                    if s2s_res["s2s_2step_non_returning"] is not None:
                        f_s2nr_list.append(s2s_res["s2s_2step_non_returning"])
                    if s2s_res["s2s_2step_all"] is not None:
                        f_s2all_list.append(s2s_res["s2s_2step_all"])
                    f_align_tr.append(float(s2s_res["gauge_align_train_cos"]))
                    f_align_te.append(s2s_res["gauge_align_test_cos"])

                sc_pair_entry = {
                    "uv": _average_condition_dicts(f_uv_list, _TRANSFER_UV_CONDS),
                    "s2s_1step": (
                        _average_condition_dicts(f_s1_list, _TRANSFER_S2S_CONDS)
                        if len(f_s1_list) > 0
                        else None
                    ),
                    "s2s_2step_non_returning": (
                        _average_condition_dicts(f_s2nr_list, _TRANSFER_S2S_CONDS)
                        if len(f_s2nr_list) > 0
                        else None
                    ),
                    "s2s_2step_all": (
                        _average_condition_dicts(f_s2all_list, _TRANSFER_S2S_CONDS)
                        if len(f_s2all_list) > 0
                        else None
                    ),
                    "gauge_align_train_cos": _safe_mean(f_align_tr),
                    "gauge_align_test_cos": _safe_optional_mean(f_align_te),
                }
                pair_sc_entries[pkey].append(sc_pair_entry)
                sc_pair_summaries[pkey] = sc_pair_entry

                if sc.algebra_class in alg_entries_all:
                    alg_entries_all[sc.algebra_class].append(sc_pair_entry)
                    if pair_meta[pkey]["pair_type"] == "cross_family":
                        alg_entries_cross[sc.algebra_class].append(sc_pair_entry)

            sc_entries_at_depth[sc.scenario_id] = sc_pair_summaries

        # Aggregate per pair and by pair type at this depth.
        per_pair_depth: dict[str, dict[str, Any]] = {}
        for pkey, meta in pair_meta.items():
            summary = _summarize_transfer_block(pair_sc_entries[pkey])
            summary["donor_body"] = meta["donor_body"]
            summary["target_body"] = meta["target_body"]
            summary["pair_type"] = meta["pair_type"]
            summary["direction_tag"] = meta["direction_tag"]
            per_pair_depth[pkey] = summary

        def _group_pairs(filter_fn: Any) -> dict[str, Any]:
            matched_keys = [k for k, m in pair_meta.items() if filter_fn(m)]
            blk = _summarize_transfer_block(
                [per_pair_depth[k] for k in matched_keys]
            )
            blk["n_pairs"] = int(len(matched_keys))
            blk["pairs"] = matched_keys
            return blk

        depth_pair_types: dict[str, dict[str, Any]] = {
            "all_pairs": _group_pairs(lambda _m: True),
            "cross_family": _group_pairs(lambda m: m["pair_type"] == "cross_family"),
            "same_family": _group_pairs(lambda m: m["pair_type"] == "same_family"),
            "ssm_to_transformer": _group_pairs(
                lambda m: m["direction_tag"] == "ssm_to_transformer"
            ),
            "transformer_to_ssm": _group_pairs(
                lambda m: m["direction_tag"] == "transformer_to_ssm"
            ),
        }
        # Include any additional custom cross-family directional tags cleanly.
        for meta in pair_meta.values():
            dtag = str(meta["direction_tag"])
            if dtag not in depth_pair_types:
                depth_pair_types[dtag] = _group_pairs(
                    lambda m, tag=dtag: m["direction_tag"] == tag
                )

        by_depth[d_key] = {
            "depth_pct": float(depth),
            "by_pair_type": depth_pair_types,
            "per_pair": per_pair_depth,
        }

        if is_analysis_depth:
            analysis_per_pair = per_pair_depth
            analysis_by_pair_type = depth_pair_types
            for sc in primary_scenarios:
                pdict = sc_entries_at_depth[sc.scenario_id]
                cross_entries = [
                    pdict[k]
                    for k, m in pair_meta.items()
                    if m["pair_type"] == "cross_family"
                ]
                all_entries = [pdict[k] for k in pair_meta]
                analysis_per_scenario[sc.scenario_id] = {
                    "scenario_id": sc.scenario_id,
                    "algebra_class": sc.algebra_class,
                    "cross_family": _summarize_transfer_block(cross_entries),
                    "all_pairs": _summarize_transfer_block(all_entries),
                    "per_pair": {
                        k: _summarize_transfer_block([v]) for k, v in pdict.items()
                    },
                }
            target_alg_src = alg_entries_cross if has_cross_family else alg_entries_all
            for cls_name in ("commutative", "noncommutative"):
                analysis_by_algebra_class[cls_name] = _summarize_transfer_block(
                    target_alg_src[cls_name]
                )

    rank_ablation = _evaluate_s2s_rank_ablation(
        primary_scenarios,
        activations_by_scenario,
        folds_by_scenario,
        s2s_graphs_by_scenario,
        body_ids=first_bodies,
        ordered_pairs=ordered_pairs,
        pair_meta=pair_meta,
        has_cross_family=has_cross_family,
        cfg=cfg,
        base_seed=base_seed,
    )

    a_key = _format_depth_key(cfg.analysis_depth_pct)
    return {
        "analysis_depth_pct": float(cfg.analysis_depth_pct),
        "layer0_depth_pct": float(cfg.layer0_depth_pct),
        "has_cross_family_pairs": bool(has_cross_family),
        "pair_set_for_gates": "cross_family" if has_cross_family else "all_pairs",
        "by_depth": by_depth,
        "at_analysis_depth": by_depth.get(a_key),
        "by_pair_type": analysis_by_pair_type,
        "by_algebra_class": analysis_by_algebra_class,
        "per_pair": analysis_per_pair,
        "per_scenario": analysis_per_scenario,
        "rank_ablation": rank_ablation,
    }


# ---------------------------------------------------------------------------
# 5. Pillar 3 — End-to-End Task Answer Decoding via Pure Latent Sheaf Rollout
# ---------------------------------------------------------------------------


def _evaluate_rollout_decoding_at_depth(
    primary_scenarios: Sequence[ScenarioSpec],
    activations_by_scenario: Mapping[str, Mapping[str, Mapping[float, Any]]],
    folds_by_scenario: Mapping[str, Sequence[tuple[np.ndarray, np.ndarray]]],
    s2s_graphs_by_scenario: Mapping[str, Mapping[str, Any]],
    *,
    depth: float,
    body_ids: Sequence[str],
    candidate_correct_by_scenario: Mapping[str, Mapping[str, Any]] | None,
    body_families: Mapping[str, str] | None,
    cfg: SheafTransferConfig,
    base_seed: int,
) -> dict[str, Any]:
    d_key = _format_depth_key(depth)
    metric_keys = (
        "self_sheaf_rollout_acc",
        "cross_arch_transfer_rollout_acc",
        "all_donor_transfer_rollout_acc",
        "identity_no_rollout_acc",
        "rewired_action_null_rollout_acc",
        "oracle_direct_stalk_ridge_acc",
        "native_llm_acc",
    )

    per_target_1s_accum: dict[str, dict[str, list[float | None]]] = {
        bid: {mk: [] for mk in metric_keys} for bid in body_ids
    }
    per_target_2s_accum: dict[str, dict[str, list[float | None]]] = {
        bid: {mk: [] for mk in metric_keys} for bid in body_ids
    }
    alg_1s_accum: dict[str, dict[str, list[float | None]]] = {
        "commutative": {mk: [] for mk in metric_keys},
        "noncommutative": {mk: [] for mk in metric_keys},
    }
    alg_2s_accum: dict[str, dict[str, list[float | None]]] = {
        "commutative": {mk: [] for mk in metric_keys},
        "noncommutative": {mk: [] for mk in metric_keys},
    }
    per_scenario_out: dict[str, dict[str, Any]] = {}
    sc_1s_all: dict[str, list[float | None]] = {mk: [] for mk in metric_keys}
    sc_2s_all: dict[str, list[float | None]] = {mk: [] for mk in metric_keys}

    slice_names: tuple[str, ...] = (
        "all_s2s_edges",
        "flip_only",
        "unknown_dst_only",
        "flip_and_unknown_dst",
    )
    step_keys: tuple[str, ...] = ("s2s_1step", "s2s_2step_non_returning")

    def _new_slice_bucket() -> dict[str, Any]:
        return {
            "n_eval_edges": 0,
            "n_unique_scenario_edges": 0,
            "sums": {mk: 0.0 for mk in metric_keys},
            "counts": {mk: 0 for mk in metric_keys},
            "sc_macro_vals": {mk: [] for mk in metric_keys},
            "scenarios_with_edges": set(),
        }

    slice_overall: dict[str, dict[str, dict[str, Any]]] = {
        sn: {sk: _new_slice_bucket() for sk in step_keys} for sn in slice_names
    }
    slice_by_body: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        sn: {
            sk: {bid: _new_slice_bucket() for bid in body_ids} for sk in step_keys
        }
        for sn in slice_names
    }
    slice_by_alg: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        sn: {
            sk: {
                cls_name: _new_slice_bucket()
                for cls_name in ("commutative", "noncommutative")
            }
            for sk in step_keys
        }
        for sn in slice_names
    }

    for s_idx, sc in enumerate(primary_scenarios):
        sc_acts = activations_by_scenario[sc.scenario_id]
        folds = folds_by_scenario[sc.scenario_id]
        n = len(sc.prompts)
        n_actions = len(sc.action_labels)  # type: ignore[arg-type]
        s2s_graph = s2s_graphs_by_scenario[sc.scenario_id]
        base_anchors = np.asarray(s2s_graph["base_anchor_indices"], dtype=np.int64)
        s2s_edges = np.asarray(s2s_graph["s2s_edges"], dtype=np.int64)
        y_all, classes = _encode_targets(sc)
        n_classes = len(classes)
        y_base = y_all[base_anchors]

        x_by_body = {
            bid: _extract_embedding_array(
                sc_acts[bid][depth],
                expected_n=n,
                anchor_ids=sc.anchor_ids,
                label=f"{sc.scenario_id}/{bid}/d{d_key}",
            )
            for bid in body_ids
        }
        cc_by_body: dict[str, np.ndarray | None] = {}
        sc_cc_raw = (
            candidate_correct_by_scenario.get(sc.scenario_id)
            if candidate_correct_by_scenario is not None
            else None
        )
        for bid in body_ids:
            if sc_cc_raw is not None and bid in sc_cc_raw and sc_cc_raw[bid] is not None:
                cc_arr = _extract_candidate_correct_array(
                    sc_cc_raw[bid],
                    expected_n=n,
                    label=f"candidate_correct[{sc.scenario_id}][{bid}]",
                )
                cc_by_body[bid] = cc_arr[base_anchors]
            else:
                cc_by_body[bid] = None

        # Precompute per-fold s2s states for all bodies.
        s2s_folds: list[dict[str, dict[str, Any]]] = []
        fold_splits: list[dict[str, np.ndarray]] = []
        for tr_idx, te_idx in folds:
            f_map: dict[str, dict[str, Any]] = {}
            for bid in body_ids:
                f_map[bid] = _build_s2s_fold_state(
                    x_by_body[bid],
                    base_anchors,
                    tr_idx,
                    s2s_edges,
                    n_actions,
                    cfg.s2s_stalk_dim,
                )
            s2s_folds.append(f_map)
            a2l = f_map[body_ids[0]]["anchor_to_local"]
            fold_splits.append(_extract_test_s2s_splits(s2s_graph, te_idx, a2l))

        sc_per_body_1s: dict[str, dict[str, float | None]] = {}
        sc_per_body_2s: dict[str, dict[str, float | None]] = {}
        sc_slice_acc_sums: dict[str, dict[str, dict[str, float]]] = {
            sn: {sk: {mk: 0.0 for mk in metric_keys} for sk in step_keys}
            for sn in slice_names
        }
        sc_slice_acc_cnts: dict[str, dict[str, dict[str, int]]] = {
            sn: {sk: {mk: 0 for mk in metric_keys} for sk in step_keys}
            for sn in slice_names
        }

        for b_idx, target in enumerate(body_ids):
            all_donors = [d for d in body_ids if d != target]
            cross_donors = [
                d
                for d in all_donors
                if _classify_pair_tags(d, target, body_families)[0]
            ]
            primary_donors = cross_donors if len(cross_donors) > 0 else all_donors

            f_1s: dict[str, list[float | None]] = {mk: [] for mk in metric_keys}
            f_2s: dict[str, list[float | None]] = {mk: [] for mk in metric_keys}

            for f_idx in range(len(folds)):
                t_state = s2s_folds[f_idx][target]
                z_b = t_state["z_base"]
                tr_loc = t_state["tr_base_local"]
                tr_loc_set = set(tr_loc.tolist())
                te_loc_set = set(range(int(t_state["n_base"]))) - tr_loc_set
                q_b = t_state["operators"]
                x_tr = z_b[tr_loc]
                y_tr = y_base[tr_loc]

                # Precompute gauge-conjugated operators from every donor A -> target B.
                q_hat_by_donor: dict[str, np.ndarray] = {}
                for donor in all_donors:
                    d_state = s2s_folds[f_idx][donor]
                    r_ab = fit_orthogonal_gauge(
                        d_state["z_base"][tr_loc], z_b[tr_loc]
                    )
                    q_hat_by_donor[donor] = conjugate_sheaf_operators(
                        d_state["operators"], r_ab
                    )

                rng_dec = np.random.default_rng(
                    base_seed + 4051 + s_idx * 173 + b_idx * 43 + f_idx * 13
                )
                derangs = _sample_action_derangements(
                    n_actions, cfg.n_null_trials, rng_dec
                )

                def _decode_correct_vec(z_query: np.ndarray, y_true: np.ndarray) -> np.ndarray:
                    preds, _alpha = fit_predict_dual_ridge_fold(
                        x_tr,
                        y_tr,
                        z_query,
                        n_classes,
                        alpha=None,
                        alpha_grid=cfg.ridge_alpha_grid,
                    )
                    return (preds == y_true).astype(np.float64)

                def _record_edge_slices(
                    step_key: str,
                    masks: Mapping[str, np.ndarray],
                    corr_by_mk: Mapping[str, np.ndarray | None],
                ) -> None:
                    for sn in slice_names:
                        mask = masks[sn]
                        cnt = int(np.count_nonzero(mask))
                        if cnt == 0:
                            continue
                        ov_bkt = slice_overall[sn][step_key]
                        bd_bkt = slice_by_body[sn][step_key][target]
                        ov_bkt["n_eval_edges"] += cnt
                        bd_bkt["n_eval_edges"] += cnt
                        if b_idx == 0:
                            ov_bkt["n_unique_scenario_edges"] += cnt
                        ov_bkt["scenarios_with_edges"].add(sc.scenario_id)
                        bd_bkt["scenarios_with_edges"].add(sc.scenario_id)

                        alg_bkt = (
                            slice_by_alg[sn][step_key][sc.algebra_class]
                            if sc.algebra_class in ("commutative", "noncommutative")
                            else None
                        )
                        if alg_bkt is not None:
                            alg_bkt["n_eval_edges"] += cnt
                            if b_idx == 0:
                                alg_bkt["n_unique_scenario_edges"] += cnt
                            alg_bkt["scenarios_with_edges"].add(sc.scenario_id)

                        for mk in metric_keys:
                            vec = corr_by_mk[mk]
                            if vec is None:
                                continue
                            s_val = float(np.sum(vec[mask]))
                            ov_bkt["sums"][mk] += s_val
                            ov_bkt["counts"][mk] += cnt
                            bd_bkt["sums"][mk] += s_val
                            bd_bkt["counts"][mk] += cnt
                            sc_slice_acc_sums[sn][step_key][mk] += s_val
                            sc_slice_acc_cnts[sn][step_key][mk] += cnt
                            if alg_bkt is not None:
                                alg_bkt["sums"][mk] += s_val
                                alg_bkt["counts"][mk] += cnt

                # 1-step rollout decoding.
                t1 = fold_splits[f_idx]["test_1step"]
                if t1.shape[0] > 0:
                    u0, a, u1 = t1[:, 0], t1[:, 1], t1[:, 2]
                    zu0 = z_b[u0]
                    y_true_1 = y_base[u1]

                    z_self = np.einsum("ti,tji->tj", zu0, q_b[a])
                    vec_self = _decode_correct_vec(z_self, y_true_1)
                    f_1s["self_sheaf_rollout_acc"].append(float(np.mean(vec_self)))

                    all_donor_vecs: dict[str, np.ndarray] = {}
                    for donor in all_donors:
                        z_trf = np.einsum("ti,tji->tj", zu0, q_hat_by_donor[donor][a])
                        all_donor_vecs[donor] = _decode_correct_vec(z_trf, y_true_1)
                    vec_all_donors = np.mean(
                        np.stack([all_donor_vecs[d] for d in all_donors], axis=0),
                        axis=0,
                    )
                    vec_cross_donors = np.mean(
                        np.stack([all_donor_vecs[d] for d in primary_donors], axis=0),
                        axis=0,
                    )
                    f_1s["all_donor_transfer_rollout_acc"].append(
                        float(np.mean(vec_all_donors))
                    )
                    f_1s["cross_arch_transfer_rollout_acc"].append(
                        float(np.mean(vec_cross_donors))
                    )

                    vec_id = _decode_correct_vec(zu0, y_true_1)
                    f_1s["identity_no_rollout_acc"].append(float(np.mean(vec_id)))

                    null_vecs_1 = []
                    for perm in derangs:
                        z_null = np.einsum("ti,tji->tj", zu0, q_b[perm[a]])
                        null_vecs_1.append(_decode_correct_vec(z_null, y_true_1))
                    vec_null = np.mean(np.stack(null_vecs_1, axis=0), axis=0)
                    f_1s["rewired_action_null_rollout_acc"].append(
                        float(np.mean(vec_null))
                    )

                    vec_oracle = _decode_correct_vec(z_b[u1], y_true_1)
                    f_1s["oracle_direct_stalk_ridge_acc"].append(
                        float(np.mean(vec_oracle))
                    )
                    cc_b = cc_by_body[target]
                    vec_native = (
                        None if cc_b is None else cc_b[u1].astype(np.float64, copy=False)
                    )
                    f_1s["native_llm_acc"].append(
                        None if vec_native is None else float(np.mean(vec_native))
                    )

                    m1_all = np.ones(t1.shape[0], dtype=bool)
                    m1_flip = y_base[u1] != y_base[u0]
                    m1_unk = np.asarray(
                        [int(dst) in te_loc_set for dst in u1.tolist()], dtype=bool
                    )
                    _record_edge_slices(
                        "s2s_1step",
                        {
                            "all_s2s_edges": m1_all,
                            "flip_only": m1_flip,
                            "unknown_dst_only": m1_unk,
                            "flip_and_unknown_dst": m1_flip & m1_unk,
                        },
                        {
                            "self_sheaf_rollout_acc": vec_self,
                            "cross_arch_transfer_rollout_acc": vec_cross_donors,
                            "all_donor_transfer_rollout_acc": vec_all_donors,
                            "identity_no_rollout_acc": vec_id,
                            "rewired_action_null_rollout_acc": vec_null,
                            "oracle_direct_stalk_ridge_acc": vec_oracle,
                            "native_llm_acc": vec_native,
                        },
                    )

                # Non-returning 2-step rollout decoding.
                t2 = fold_splits[f_idx]["test_2step_nr"]
                if t2.shape[0] > 0:
                    u0, a, b, u2 = t2[:, 0], t2[:, 1], t2[:, 3], t2[:, 4]
                    zu0 = z_b[u0]
                    y_true_2 = y_base[u2]

                    z_mid = np.einsum("ti,tji->tj", zu0, q_b[a])
                    z_self2 = np.einsum("ti,tji->tj", z_mid, q_b[b])
                    vec_self2 = _decode_correct_vec(z_self2, y_true_2)
                    f_2s["self_sheaf_rollout_acc"].append(float(np.mean(vec_self2)))

                    all_donor_vecs2: dict[str, np.ndarray] = {}
                    for donor in all_donors:
                        qh = q_hat_by_donor[donor]
                        zm = np.einsum("ti,tji->tj", zu0, qh[a])
                        zt = np.einsum("ti,tji->tj", zm, qh[b])
                        all_donor_vecs2[donor] = _decode_correct_vec(zt, y_true_2)
                    vec_all_donors2 = np.mean(
                        np.stack([all_donor_vecs2[d] for d in all_donors], axis=0),
                        axis=0,
                    )
                    vec_cross_donors2 = np.mean(
                        np.stack([all_donor_vecs2[d] for d in primary_donors], axis=0),
                        axis=0,
                    )
                    f_2s["all_donor_transfer_rollout_acc"].append(
                        float(np.mean(vec_all_donors2))
                    )
                    f_2s["cross_arch_transfer_rollout_acc"].append(
                        float(np.mean(vec_cross_donors2))
                    )

                    vec_id2 = _decode_correct_vec(zu0, y_true_2)
                    f_2s["identity_no_rollout_acc"].append(float(np.mean(vec_id2)))

                    null_vecs_2 = []
                    for perm in derangs:
                        zm_n = np.einsum("ti,tji->tj", zu0, q_b[perm[a]])
                        z_n2 = np.einsum("ti,tji->tj", zm_n, q_b[perm[b]])
                        null_vecs_2.append(_decode_correct_vec(z_n2, y_true_2))
                    vec_null2 = np.mean(np.stack(null_vecs_2, axis=0), axis=0)
                    f_2s["rewired_action_null_rollout_acc"].append(
                        float(np.mean(vec_null2))
                    )

                    vec_oracle2 = _decode_correct_vec(z_b[u2], y_true_2)
                    f_2s["oracle_direct_stalk_ridge_acc"].append(
                        float(np.mean(vec_oracle2))
                    )
                    cc_b = cc_by_body[target]
                    vec_native2 = (
                        None if cc_b is None else cc_b[u2].astype(np.float64, copy=False)
                    )
                    f_2s["native_llm_acc"].append(
                        None if vec_native2 is None else float(np.mean(vec_native2))
                    )

                    m2_all = np.ones(t2.shape[0], dtype=bool)
                    m2_flip = y_base[u2] != y_base[u0]
                    m2_unk = np.asarray(
                        [int(dst) in te_loc_set for dst in u2.tolist()], dtype=bool
                    )
                    _record_edge_slices(
                        "s2s_2step_non_returning",
                        {
                            "all_s2s_edges": m2_all,
                            "flip_only": m2_flip,
                            "unknown_dst_only": m2_unk,
                            "flip_and_unknown_dst": m2_flip & m2_unk,
                        },
                        {
                            "self_sheaf_rollout_acc": vec_self2,
                            "cross_arch_transfer_rollout_acc": vec_cross_donors2,
                            "all_donor_transfer_rollout_acc": vec_all_donors2,
                            "identity_no_rollout_acc": vec_id2,
                            "rewired_action_null_rollout_acc": vec_null2,
                            "oracle_direct_stalk_ridge_acc": vec_oracle2,
                            "native_llm_acc": vec_native2,
                        },
                    )

            b_1s = {mk: _safe_optional_mean(f_1s[mk]) for mk in metric_keys}
            b_2s = {mk: _safe_optional_mean(f_2s[mk]) for mk in metric_keys}
            sc_per_body_1s[target] = b_1s
            sc_per_body_2s[target] = b_2s

            for mk in metric_keys:
                per_target_1s_accum[target][mk].append(b_1s[mk])
                per_target_2s_accum[target][mk].append(b_2s[mk])

        for sn in slice_names:
            for sk in step_keys:
                for mk in metric_keys:
                    c_sc = sc_slice_acc_cnts[sn][sk][mk]
                    if c_sc > 0:
                        slice_overall[sn][sk]["sc_macro_vals"][mk].append(
                            sc_slice_acc_sums[sn][sk][mk] / float(c_sc)
                        )

        sc_1s_summary = {
            mk: _safe_optional_mean([sc_per_body_1s[b][mk] for b in body_ids])
            for mk in metric_keys
        }
        sc_2s_summary = {
            mk: _safe_optional_mean([sc_per_body_2s[b][mk] for b in body_ids])
            for mk in metric_keys
        }
        for mk in metric_keys:
            sc_1s_all[mk].append(sc_1s_summary[mk])
            sc_2s_all[mk].append(sc_2s_summary[mk])
            if sc.algebra_class in alg_1s_accum:
                alg_1s_accum[sc.algebra_class][mk].append(sc_1s_summary[mk])
                alg_2s_accum[sc.algebra_class][mk].append(sc_2s_summary[mk])

        per_scenario_out[sc.scenario_id] = {
            "scenario_id": sc.scenario_id,
            "algebra_class": sc.algebra_class,
            "s2s_1step": sc_1s_summary,
            "s2s_2step_non_returning": sc_2s_summary,
            "per_target_body": {
                b: {
                    "s2s_1step": sc_per_body_1s[b],
                    "s2s_2step_non_returning": sc_per_body_2s[b],
                }
                for b in body_ids
            },
        }

    overall_1s = {mk: _safe_optional_mean(sc_1s_all[mk]) for mk in metric_keys}
    overall_2s = {mk: _safe_optional_mean(sc_2s_all[mk]) for mk in metric_keys}

    per_target_out = {
        bid: {
            "s2s_1step": {
                mk: _safe_optional_mean(per_target_1s_accum[bid][mk])
                for mk in metric_keys
            },
            "s2s_2step_non_returning": {
                mk: _safe_optional_mean(per_target_2s_accum[bid][mk])
                for mk in metric_keys
            },
        }
        for bid in body_ids
    }
    by_alg_out = {
        cls_name: {
            "n_scenarios": int(
                sum(1 for sc in primary_scenarios if sc.algebra_class == cls_name)
            ),
            "s2s_1step": {
                mk: _safe_optional_mean(alg_1s_accum[cls_name][mk])
                for mk in metric_keys
            },
            "s2s_2step_non_returning": {
                mk: _safe_optional_mean(alg_2s_accum[cls_name][mk])
                for mk in metric_keys
            },
        }
        for cls_name in ("commutative", "noncommutative")
    }

    def _finalize_bucket(
        bkt: Mapping[str, Any], *, include_macro: bool = False, include_unique: bool = False
    ) -> dict[str, Any]:
        out_b: dict[str, Any] = {
            "n_eval_edges": int(bkt["n_eval_edges"]),
            "n_scenarios_with_edges": int(len(bkt["scenarios_with_edges"])),
        }
        if include_unique:
            out_b["n_unique_scenario_edges"] = int(bkt["n_unique_scenario_edges"])
        for mk in metric_keys:
            cnt = int(bkt["counts"][mk])
            out_b[mk] = (
                _clean_float(float(bkt["sums"][mk]) / float(cnt)) if cnt > 0 else None
            )
        if include_macro:
            out_b["scenario_macro"] = {
                mk: _safe_optional_mean(bkt["sc_macro_vals"][mk]) for mk in metric_keys
            }
        return out_b

    strict_slices_out: dict[str, dict[str, Any]] = {}
    for sn in slice_names:
        strict_slices_out[sn] = {
            "s2s_1step": _finalize_bucket(
                slice_overall[sn]["s2s_1step"],
                include_macro=True,
                include_unique=True,
            ),
            "s2s_2step_non_returning": _finalize_bucket(
                slice_overall[sn]["s2s_2step_non_returning"],
                include_macro=True,
                include_unique=True,
            ),
            "per_target_body": {
                bid: {
                    sk: _finalize_bucket(slice_by_body[sn][sk][bid])
                    for sk in step_keys
                }
                for bid in body_ids
            },
            "by_algebra_class": {
                cls_name: {
                    sk: _finalize_bucket(
                        slice_by_alg[sn][sk][cls_name], include_unique=True
                    )
                    for sk in step_keys
                }
                for cls_name in ("commutative", "noncommutative")
            },
        }

    return {
        "depth_pct": float(depth),
        "n_scenarios": int(len(primary_scenarios)),
        "s2s_1step": overall_1s,
        "s2s_2step_non_returning": overall_2s,
        "by_algebra_class": by_alg_out,
        "per_target_body": per_target_out,
        "per_scenario": per_scenario_out,
        "strict_slices": strict_slices_out,
    }


def evaluate_pillar3_sheaf_rollout_decoding(
    scenarios: Sequence[ScenarioSpec],
    activations_by_scenario: Mapping[str, Mapping[str, Mapping[float, Any]]],
    folds_by_scenario: Mapping[str, Sequence[tuple[np.ndarray, np.ndarray]]],
    pool_by_scenario: Mapping[str, Mapping[str, Any]],
    s2s_graphs_by_scenario: Mapping[str, Mapping[str, Any]],
    *,
    candidate_correct_by_scenario: Mapping[str, Mapping[str, Any]] | None = None,
    body_families: Mapping[str, str] | None = None,
    depth_pcts: Sequence[float] | None = None,
    config: SheafTransferConfig | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Evaluate Pillar 3: end-to-end task answer decoding from latent sheaf rollout."""
    cfg = SheafTransferConfig() if config is None else config
    base_seed = (
        cfg.seed if seed is None else _validate_int_min(seed, "seed", min_value=0)
    )

    primary_scenarios = [
        sc
        for sc in scenarios
        if str(pool_by_scenario[sc.scenario_id]["pool"]) == "primary_state_normal"
        and sc.is_state_tracking
        and sc.action_labels is not None
    ]
    if len(primary_scenarios) == 0:
        return {
            "analysis_depth_pct": float(cfg.analysis_depth_pct),
            "layer0_depth_pct": float(cfg.layer0_depth_pct),
            "at_analysis_depth": None,
            "at_layer0": None,
            "by_depth": {},
            "by_algebra_class": {},
            "per_target_body": {},
            "per_scenario": {},
        }

    body_ids = tuple(
        sorted(activations_by_scenario[primary_scenarios[0].scenario_id].keys())
    )
    if depth_pcts is not None and len(depth_pcts) > 0:
        eval_depths = tuple(sorted({float(d) for d in depth_pcts}))
    else:
        eval_depths = tuple(
            sorted({float(cfg.layer0_depth_pct), float(cfg.analysis_depth_pct)})
        )

    by_depth: dict[str, dict[str, Any]] = {}
    for d_idx, depth in enumerate(eval_depths):
        d_key = _format_depth_key(depth)
        by_depth[d_key] = _evaluate_rollout_decoding_at_depth(
            primary_scenarios,
            activations_by_scenario,
            folds_by_scenario,
            s2s_graphs_by_scenario,
            depth=depth,
            body_ids=body_ids,
            candidate_correct_by_scenario=candidate_correct_by_scenario,
            body_families=body_families,
            cfg=cfg,
            base_seed=base_seed + d_idx * 1013,
        )

    a_key = _format_depth_key(cfg.analysis_depth_pct)
    l0_key = _format_depth_key(cfg.layer0_depth_pct)
    at_analysis = dict(by_depth[a_key]) if a_key in by_depth else None
    at_l0 = dict(by_depth[l0_key]) if l0_key in by_depth else None

    if at_analysis is not None and at_l0 is not None:
        s1_a = dict(at_analysis["s2s_1step"])
        s1_l0 = at_l0["s2s_1step"]
        s1_a["layer0_self_rollout_acc"] = s1_l0["self_sheaf_rollout_acc"]
        s1_a["layer0_transfer_rollout_acc"] = s1_l0["cross_arch_transfer_rollout_acc"]
        at_analysis["s2s_1step"] = s1_a

        s2_a = dict(at_analysis["s2s_2step_non_returning"])
        s2_l0 = at_l0["s2s_2step_non_returning"]
        s2_a["layer0_self_rollout_acc"] = s2_l0["self_sheaf_rollout_acc"]
        s2_a["layer0_transfer_rollout_acc"] = s2_l0["cross_arch_transfer_rollout_acc"]
        at_analysis["s2s_2step_non_returning"] = s2_a

    return {
        "analysis_depth_pct": float(cfg.analysis_depth_pct),
        "layer0_depth_pct": float(cfg.layer0_depth_pct),
        "at_analysis_depth": at_analysis,
        "at_layer0": at_l0,
        "by_depth": by_depth,
        "by_algebra_class": (
            at_analysis["by_algebra_class"] if at_analysis is not None else {}
        ),
        "per_target_body": (
            at_analysis["per_target_body"] if at_analysis is not None else {}
        ),
        "per_scenario": (
            at_analysis["per_scenario"] if at_analysis is not None else {}
        ),
        "strict_slices": (
            at_analysis.get("strict_slices", {}) if at_analysis is not None else {}
        ),
    }


# ---------------------------------------------------------------------------
# 6. Pre-Registered Gates (E17C-G1..G5) & End-to-End Entry Point
# ---------------------------------------------------------------------------


def evaluate_exp17c_gates(
    *,
    max_group_overlap_ratio: float,
    n_primary_state_normal: int,
    n_excluded_in_primary: int,
    min_train_edge_coverage_s2s: float,
    min_train_edge_coverage_uv: float,
    # G2: s2s lexical-free 1-step & non-returning 2-step
    s2s_1step_sheaf_cos: float,
    s2s_1step_identity_cos: float,
    s2s_1step_rewired_null_cos: float,
    s2s_1step_layer0_sheaf_cos: float,
    s2s_2step_sheaf_cos: float,
    s2s_2step_identity_cos: float,
    s2s_2step_rewired_null_cos: float,
    # G3: cross-arch uv transfer
    uv_transfer_cos: float,
    uv_unaligned_cos: float,
    uv_rewired_null_cos: float,
    uv_shuffled_gauge_cos: float,
    uv_layer0_donor_cos: float,
    uv_retention_vs_self: float,
    # G4: cross-arch s2s 1-step & non-returning 2-step transfer
    s2s_1step_transfer_cos: float,
    s2s_1step_unaligned_cos: float,
    s2s_1step_rewired_null_cos_transfer: float,
    s2s_1step_shuffled_gauge_cos: float,
    s2s_1step_layer0_donor_cos: float,
    s2s_2step_transfer_cos: float,
    s2s_2step_unaligned_cos: float,
    s2s_2step_rewired_null_cos_transfer: float,
    s2s_2step_shuffled_gauge_cos: float,
    # G5: sheaf rollout task decoding (1-step s2s)
    self_rollout_acc: float,
    transfer_rollout_acc: float,
    identity_no_rollout_acc: float,
    rewired_null_rollout_acc: float,
    layer0_self_rollout_acc: float,
    layer0_transfer_rollout_acc: float,
    pair_set_used: str = "cross_family",
    config: SheafTransferConfig | None = None,
) -> dict[str, Any]:
    """Evaluate pre-registered ``E17C-G1..G5`` gates honestly without relaxing thresholds."""
    cfg = SheafTransferConfig() if config is None else config
    if not isinstance(cfg, SheafTransferConfig):
        raise ValueError("config must be a SheafTransferConfig instance or None.")

    numeric_metrics: dict[str, Any] = {
        "max_group_overlap_ratio": max_group_overlap_ratio,
        "min_train_edge_coverage_s2s": min_train_edge_coverage_s2s,
        "min_train_edge_coverage_uv": min_train_edge_coverage_uv,
        "s2s_1step_sheaf_cos": s2s_1step_sheaf_cos,
        "s2s_1step_identity_cos": s2s_1step_identity_cos,
        "s2s_1step_rewired_null_cos": s2s_1step_rewired_null_cos,
        "s2s_1step_layer0_sheaf_cos": s2s_1step_layer0_sheaf_cos,
        "s2s_2step_sheaf_cos": s2s_2step_sheaf_cos,
        "s2s_2step_identity_cos": s2s_2step_identity_cos,
        "s2s_2step_rewired_null_cos": s2s_2step_rewired_null_cos,
        "uv_transfer_cos": uv_transfer_cos,
        "uv_unaligned_cos": uv_unaligned_cos,
        "uv_rewired_null_cos": uv_rewired_null_cos,
        "uv_shuffled_gauge_cos": uv_shuffled_gauge_cos,
        "uv_layer0_donor_cos": uv_layer0_donor_cos,
        "uv_retention_vs_self": uv_retention_vs_self,
        "s2s_1step_transfer_cos": s2s_1step_transfer_cos,
        "s2s_1step_unaligned_cos": s2s_1step_unaligned_cos,
        "s2s_1step_rewired_null_cos_transfer": s2s_1step_rewired_null_cos_transfer,
        "s2s_1step_shuffled_gauge_cos": s2s_1step_shuffled_gauge_cos,
        "s2s_1step_layer0_donor_cos": s2s_1step_layer0_donor_cos,
        "s2s_2step_transfer_cos": s2s_2step_transfer_cos,
        "s2s_2step_unaligned_cos": s2s_2step_unaligned_cos,
        "s2s_2step_rewired_null_cos_transfer": s2s_2step_rewired_null_cos_transfer,
        "s2s_2step_shuffled_gauge_cos": s2s_2step_shuffled_gauge_cos,
        "self_rollout_acc": self_rollout_acc,
        "transfer_rollout_acc": transfer_rollout_acc,
        "identity_no_rollout_acc": identity_no_rollout_acc,
        "rewired_null_rollout_acc": rewired_null_rollout_acc,
        "layer0_self_rollout_acc": layer0_self_rollout_acc,
        "layer0_transfer_rollout_acc": layer0_transfer_rollout_acc,
    }
    all_finite = all(_is_finite_number(v) for v in numeric_metrics.values())

    def _safe_obs(val: Any) -> float | None:
        return float(val) if _is_finite_number(val) else None

    g1_pass = bool(
        all_finite
        and float(max_group_overlap_ratio) == 0.0
        and not isinstance(n_primary_state_normal, bool)
        and int(n_primary_state_normal) > 0
        and not isinstance(n_excluded_in_primary, bool)
        and int(n_excluded_in_primary) == 0
        and float(min_train_edge_coverage_s2s) == 1.0
        and float(min_train_edge_coverage_uv) == 1.0
    )

    g2_pass = bool(
        all_finite
        and float(s2s_1step_sheaf_cos) > float(s2s_1step_identity_cos)
        and float(s2s_1step_sheaf_cos) > float(s2s_1step_rewired_null_cos)
        and float(s2s_1step_sheaf_cos) > float(s2s_1step_layer0_sheaf_cos)
        and float(s2s_2step_sheaf_cos) > float(s2s_2step_identity_cos)
        and float(s2s_2step_sheaf_cos) > float(s2s_2step_rewired_null_cos)
    )

    g3_pass = bool(
        all_finite
        and float(uv_transfer_cos) > float(uv_unaligned_cos)
        and float(uv_transfer_cos) > float(uv_rewired_null_cos)
        and float(uv_transfer_cos) > float(uv_shuffled_gauge_cos)
        and float(uv_transfer_cos) > float(uv_layer0_donor_cos)
        and float(uv_retention_vs_self) >= cfg.gate_min_uv_transfer_retention
    )

    g4_pass = bool(
        all_finite
        and float(s2s_1step_transfer_cos) > float(s2s_1step_unaligned_cos)
        and float(s2s_1step_transfer_cos) > float(s2s_1step_rewired_null_cos_transfer)
        and float(s2s_1step_transfer_cos) > float(s2s_1step_shuffled_gauge_cos)
        and float(s2s_1step_transfer_cos) > float(s2s_1step_layer0_donor_cos)
        and float(s2s_2step_transfer_cos) > float(s2s_2step_unaligned_cos)
        and float(s2s_2step_transfer_cos) > float(s2s_2step_rewired_null_cos_transfer)
        and float(s2s_2step_transfer_cos) > float(s2s_2step_shuffled_gauge_cos)
    )

    self_gain_vs_null = (
        float(self_rollout_acc) - float(rewired_null_rollout_acc)
        if _is_finite_number(self_rollout_acc)
        and _is_finite_number(rewired_null_rollout_acc)
        else None
    )
    transfer_gain_vs_null = (
        float(transfer_rollout_acc) - float(rewired_null_rollout_acc)
        if _is_finite_number(transfer_rollout_acc)
        and _is_finite_number(rewired_null_rollout_acc)
        else None
    )
    g5_pass = bool(
        all_finite
        and float(self_rollout_acc) > float(identity_no_rollout_acc)
        and float(self_rollout_acc) > float(rewired_null_rollout_acc)
        and float(self_rollout_acc) > float(layer0_self_rollout_acc)
        and float(transfer_rollout_acc) > float(identity_no_rollout_acc)
        and float(transfer_rollout_acc) > float(rewired_null_rollout_acc)
        and float(transfer_rollout_acc) > float(layer0_transfer_rollout_acc)
        and self_gain_vs_null is not None
        and self_gain_vs_null >= cfg.gate_min_rollout_decode_gain_vs_null
        and transfer_gain_vs_null is not None
        and transfer_gain_vs_null >= cfg.gate_min_rollout_decode_gain_vs_null
    )

    n_scientific_passed = int(sum([g2_pass, g3_pass, g4_pass, g5_pass]))
    if not g1_pass:
        verdict = "INVALID"
    elif n_scientific_passed >= 3 and (g2_pass or g4_pass):
        verdict = "STRONG_GO"
    elif n_scientific_passed >= 1:
        verdict = "PARTIAL_GO"
    else:
        verdict = "PIVOT"

    gates: dict[str, dict[str, Any]] = {
        "E17C-G1": {
            "name": "leakage_and_coverage_hygiene",
            "passed": g1_pass,
            "observed": {
                "max_group_overlap_ratio": _safe_obs(max_group_overlap_ratio),
                "n_primary_state_normal": int(n_primary_state_normal),
                "n_excluded_in_primary": int(n_excluded_in_primary),
                "min_train_edge_coverage_s2s": _safe_obs(min_train_edge_coverage_s2s),
                "min_train_edge_coverage_uv": _safe_obs(min_train_edge_coverage_uv),
                "all_metrics_finite": bool(all_finite),
            },
            "criterion": (
                "max_group_overlap_ratio==0.0, n_primary_state_normal>0, "
                "n_excluded_in_primary==0, min_train_edge_coverage_s2s==1.0, "
                "min_train_edge_coverage_uv==1.0, all metrics finite"
            ),
        },
        "E17C-G2": {
            "name": "s2s_lexical_free_1step_and_2step",
            "passed": g2_pass,
            "observed": {
                "s2s_1step_sheaf_cos": _safe_obs(s2s_1step_sheaf_cos),
                "s2s_1step_identity_cos": _safe_obs(s2s_1step_identity_cos),
                "s2s_1step_rewired_null_cos": _safe_obs(s2s_1step_rewired_null_cos),
                "s2s_1step_layer0_sheaf_cos": _safe_obs(s2s_1step_layer0_sheaf_cos),
                "s2s_2step_sheaf_cos": _safe_obs(s2s_2step_sheaf_cos),
                "s2s_2step_identity_cos": _safe_obs(s2s_2step_identity_cos),
                "s2s_2step_rewired_null_cos": _safe_obs(s2s_2step_rewired_null_cos),
            },
            "criterion": (
                "1-step sheaf > identity, rewired_null, layer0_sheaf; "
                "non-returning 2-step sheaf > identity, rewired_null"
            ),
        },
        "E17C-G3": {
            "name": "cross_arch_sheaf_transfer_uv",
            "passed": g3_pass,
            "pair_set_used": str(pair_set_used),
            "observed": {
                "uv_transfer_cos": _safe_obs(uv_transfer_cos),
                "uv_unaligned_cos": _safe_obs(uv_unaligned_cos),
                "uv_rewired_null_cos": _safe_obs(uv_rewired_null_cos),
                "uv_shuffled_gauge_cos": _safe_obs(uv_shuffled_gauge_cos),
                "uv_layer0_donor_cos": _safe_obs(uv_layer0_donor_cos),
                "uv_retention_vs_self": _safe_obs(uv_retention_vs_self),
            },
            "criterion": (
                "uv_transfer_cos > unaligned, rewired_null, shuffled_gauge, layer0_donor "
                f"and uv_retention_vs_self >= {cfg.gate_min_uv_transfer_retention}"
            ),
        },
        "E17C-G4": {
            "name": "cross_arch_s2s_transfer_and_2step",
            "passed": g4_pass,
            "pair_set_used": str(pair_set_used),
            "observed": {
                "s2s_1step_transfer_cos": _safe_obs(s2s_1step_transfer_cos),
                "s2s_1step_unaligned_cos": _safe_obs(s2s_1step_unaligned_cos),
                "s2s_1step_rewired_null_cos": _safe_obs(
                    s2s_1step_rewired_null_cos_transfer
                ),
                "s2s_1step_shuffled_gauge_cos": _safe_obs(s2s_1step_shuffled_gauge_cos),
                "s2s_1step_layer0_donor_cos": _safe_obs(s2s_1step_layer0_donor_cos),
                "s2s_2step_transfer_cos": _safe_obs(s2s_2step_transfer_cos),
                "s2s_2step_unaligned_cos": _safe_obs(s2s_2step_unaligned_cos),
                "s2s_2step_rewired_null_cos": _safe_obs(
                    s2s_2step_rewired_null_cos_transfer
                ),
                "s2s_2step_shuffled_gauge_cos": _safe_obs(s2s_2step_shuffled_gauge_cos),
            },
            "criterion": (
                "1-step s2s transfer > unaligned, rewired_null, shuffled_gauge, layer0_donor; "
                "non-returning 2-step transfer > unaligned, rewired_null, shuffled_gauge"
            ),
        },
        "E17C-G5": {
            "name": "sheaf_rollout_task_decoding",
            "passed": g5_pass,
            "observed": {
                "self_rollout_acc": _safe_obs(self_rollout_acc),
                "transfer_rollout_acc": _safe_obs(transfer_rollout_acc),
                "identity_no_rollout_acc": _safe_obs(identity_no_rollout_acc),
                "rewired_null_rollout_acc": _safe_obs(rewired_null_rollout_acc),
                "layer0_self_rollout_acc": _safe_obs(layer0_self_rollout_acc),
                "layer0_transfer_rollout_acc": _safe_obs(layer0_transfer_rollout_acc),
                "self_gain_vs_null": self_gain_vs_null,
                "transfer_gain_vs_null": transfer_gain_vs_null,
            },
            "criterion": (
                "self & transfer rollout acc > identity, rewired_null, layer0 equivalents, "
                f"and gain_vs_null >= {cfg.gate_min_rollout_decode_gain_vs_null}"
            ),
        },
    }

    return {
        "verdict": verdict,
        "n_scientific_gates_passed": int(n_scientific_passed),
        "gates": gates,
    }


def _nested_float(
    mapping: Mapping[str, Any] | None,
    *keys: str,
    default: float = math.nan,
) -> float:
    cur: Any = mapping
    for k in keys:
        if not isinstance(cur, Mapping) or k not in cur:
            return float(default)
        cur = cur[k]
    if cur is None or not _is_finite_number(cur):
        return float(default)
    return float(cur)


def _fit_scalar_shrinkage_alpha(
    z_pred_tr: np.ndarray,
    z_true_tr: np.ndarray,
) -> float:
    """Fit train-fold scalar shrinkage ``alpha = clip(<z_pred, z_true> / ||z_pred||^2, 0.0, 2.0)``."""
    if z_pred_tr.shape[0] == 0 or z_true_tr.shape[0] == 0:
        return 1.0
    scale = max(
        float(np.max(np.abs(z_pred_tr))),
        float(np.max(np.abs(z_true_tr))),
    )
    if not math.isfinite(scale) or scale <= _SCALE_EPS:
        return 1.0
    zp = z_pred_tr / scale
    zt = z_true_tr / scale
    denom = float(np.sum(zp * zp))
    if not math.isfinite(denom) or denom <= _SCALE_EPS:
        return 1.0
    numer = float(np.sum(zp * zt))
    alpha = numer / denom
    if not math.isfinite(alpha):
        return 1.0
    return float(np.clip(alpha, 0.0, 2.0))


def _evaluate_scalar_shrinkage_r2_audit(
    scenarios: Sequence[ScenarioSpec],
    activations_by_scenario: Mapping[str, Mapping[str, Mapping[float, Any]]],
    folds_by_scenario: Mapping[str, Sequence[tuple[np.ndarray, np.ndarray]]],
    pool_by_scenario: Mapping[str, Mapping[str, Any]],
    s2s_graphs_by_scenario: Mapping[str, Mapping[str, Any]],
    *,
    body_families: Mapping[str, str] | None,
    cfg: SheafTransferConfig,
) -> dict[str, Any]:
    """Audit ``R^2 ≈ 2*cos - 1`` identity for orthogonal ops and train-fit scalar shrinkage."""
    primary_scenarios = [
        sc
        for sc in scenarios
        if str(pool_by_scenario[sc.scenario_id]["pool"]) == "primary_state_normal"
        and sc.is_state_tracking
        and sc.action_labels is not None
    ]
    if len(primary_scenarios) == 0:
        return {"available": False}

    depth = float(cfg.analysis_depth_pct)
    d_key = _format_depth_key(depth)
    body_ids = tuple(
        sorted(activations_by_scenario[primary_scenarios[0].scenario_id].keys())
    )
    ordered_pairs = [
        (d, t) for d in body_ids for t in body_ids if d != t
    ]
    has_cross_family = any(
        _classify_pair_tags(d, t, body_families)[0] for d, t in ordered_pairs
    )
    pair_set_used = "cross_family" if has_cross_family else "all_pairs"
    active_pairs = [
        (d, t)
        for d, t in ordered_pairs
        if (not has_cross_family) or _classify_pair_tags(d, t, body_families)[0]
    ]

    def _new_rec_bucket() -> dict[str, list[float]]:
        return {
            "cos_unshrunk": [],
            "r2_unshrunk": [],
            "r2_shrunk": [],
            "alphas": [],
            "cos_diff_pos_alpha": [],
        }

    # Accumulate scenario-level (for self) and pair-level (for transfer) entries.
    self_recs: dict[str, dict[str, list[float]]] = {
        "s2s_1step": _new_rec_bucket(),
        "s2s_2step_non_returning": _new_rec_bucket(),
    }
    trf_pair_recs: dict[str, dict[str, dict[str, list[float]]]] = {
        f"{d}->{t}": {
            "s2s_1step": _new_rec_bucket(),
            "s2s_2step_non_returning": _new_rec_bucket(),
        }
        for d, t in active_pairs
    }

    for sc in primary_scenarios:
        sc_acts = activations_by_scenario[sc.scenario_id]
        folds = folds_by_scenario[sc.scenario_id]
        n = len(sc.prompts)
        n_actions = len(sc.action_labels)  # type: ignore[arg-type]
        s2s_graph = s2s_graphs_by_scenario[sc.scenario_id]
        base_anchors = np.asarray(s2s_graph["base_anchor_indices"], dtype=np.int64)
        s2s_edges = np.asarray(s2s_graph["s2s_edges"], dtype=np.int64)
        two_nr = np.asarray(s2s_graph["two_step_non_returning"], dtype=np.int64)

        x_by_body = {
            bid: _extract_embedding_array(
                sc_acts[bid][depth],
                expected_n=n,
                anchor_ids=sc.anchor_ids,
                label=f"{sc.scenario_id}/{bid}/d{d_key}",
            )
            for bid in body_ids
        }

        sc_self_1s = _new_rec_bucket()
        sc_self_2nr = _new_rec_bucket()
        sc_trf_1s: dict[str, dict[str, list[float]]] = {
            f"{d}->{t}": _new_rec_bucket() for d, t in active_pairs
        }
        sc_trf_2nr: dict[str, dict[str, list[float]]] = {
            f"{d}->{t}": _new_rec_bucket() for d, t in active_pairs
        }

        for tr_idx, te_idx in folds:
            tr_set = set(tr_idx.tolist())
            fold_states: dict[str, dict[str, Any]] = {}
            for bid in body_ids:
                fold_states[bid] = _build_s2s_fold_state(
                    x_by_body[bid],
                    base_anchors,
                    tr_idx,
                    s2s_edges,
                    n_actions,
                    cfg.s2s_stalk_dim,
                )
            a2l = fold_states[body_ids[0]]["anchor_to_local"]
            splits = _extract_test_s2s_splits(s2s_graph, te_idx, a2l)

            # Strict train-only 1-step & 2-step NR edges.
            tr1_rows = [
                (a2l[int(u0)], int(a), a2l[int(u1)])
                for u0, a, u1 in s2s_edges.tolist()
                if int(u0) in tr_set and int(u1) in tr_set
            ]
            tr1 = (
                np.asarray(tr1_rows, dtype=np.int64)
                if tr1_rows
                else np.zeros((0, 3), dtype=np.int64)
            )
            tr2_rows = [
                (a2l[int(u0)], int(a), a2l[int(u1)], int(b), a2l[int(u2)])
                for u0, a, u1, b, u2 in two_nr.tolist()
                if int(u0) in tr_set and int(u1) in tr_set and int(u2) in tr_set
            ]
            tr2 = (
                np.asarray(tr2_rows, dtype=np.int64)
                if tr2_rows
                else np.zeros((0, 5), dtype=np.int64)
            )

            def _eval_ops_shrinkage(
                z_b: np.ndarray,
                ops: np.ndarray,
                rec1: dict[str, list[float]],
                rec2: dict[str, list[float]],
            ) -> None:
                t1 = splits["test_1step"]
                alpha_1_fallback = 1.0
                if tr1.shape[0] > 0:
                    zp_tr1 = np.einsum("ti,tji->tj", z_b[tr1[:, 0]], ops[tr1[:, 1]])
                    alpha_1_fallback = _fit_scalar_shrinkage_alpha(
                        zp_tr1, z_b[tr1[:, 2]]
                    )
                if t1.shape[0] > 0:
                    u0, a, u1 = t1[:, 0], t1[:, 1], t1[:, 2]
                    zp_te1 = np.einsum("ti,tji->tj", z_b[u0], ops[a])
                    m_un = evaluate_operator_predictions(zp_te1, z_b[u1], z_b, u1)
                    m_sh = evaluate_operator_predictions(
                        alpha_1_fallback * zp_te1, z_b[u1], z_b, u1
                    )
                    rec1["cos_unshrunk"].append(float(m_un["mean_cosine_sim"]))
                    rec1["r2_unshrunk"].append(float(m_un["r2"]))
                    rec1["r2_shrunk"].append(float(m_sh["r2"]))
                    rec1["alphas"].append(float(alpha_1_fallback))
                    if alpha_1_fallback > 0.0:
                        rec1["cos_diff_pos_alpha"].append(
                            abs(float(m_sh["mean_cosine_sim"]) - float(m_un["mean_cosine_sim"]))
                        )

                t2 = splits["test_2step_nr"]
                if t2.shape[0] > 0:
                    if tr2.shape[0] > 0:
                        zm_tr2 = np.einsum("ti,tji->tj", z_b[tr2[:, 0]], ops[tr2[:, 1]])
                        zp_tr2 = np.einsum("ti,tji->tj", zm_tr2, ops[tr2[:, 3]])
                        alpha_2 = _fit_scalar_shrinkage_alpha(zp_tr2, z_b[tr2[:, 4]])
                    else:
                        alpha_2 = float(np.clip(alpha_1_fallback * alpha_1_fallback, 0.0, 2.0))
                    u0, a, b, u2 = t2[:, 0], t2[:, 1], t2[:, 3], t2[:, 4]
                    zm_te2 = np.einsum("ti,tji->tj", z_b[u0], ops[a])
                    zp_te2 = np.einsum("ti,tji->tj", zm_te2, ops[b])
                    m_un2 = evaluate_operator_predictions(zp_te2, z_b[u2], z_b, u2)
                    m_sh2 = evaluate_operator_predictions(
                        alpha_2 * zp_te2, z_b[u2], z_b, u2
                    )
                    rec2["cos_unshrunk"].append(float(m_un2["mean_cosine_sim"]))
                    rec2["r2_unshrunk"].append(float(m_un2["r2"]))
                    rec2["r2_shrunk"].append(float(m_sh2["r2"]))
                    rec2["alphas"].append(float(alpha_2))
                    if alpha_2 > 0.0:
                        rec2["cos_diff_pos_alpha"].append(
                            abs(float(m_sh2["mean_cosine_sim"]) - float(m_un2["mean_cosine_sim"]))
                        )

            for bid in body_ids:
                _eval_ops_shrinkage(
                    fold_states[bid]["z_base"],
                    fold_states[bid]["operators"],
                    sc_self_1s,
                    sc_self_2nr,
                )

            for donor, target in active_pairs:
                pkey = f"{donor}->{target}"
                d_st = fold_states[donor]
                t_st = fold_states[target]
                tr_loc = t_st["tr_base_local"]
                r_ab = fit_orthogonal_gauge(d_st["z_base"][tr_loc], t_st["z_base"][tr_loc])
                q_hat = conjugate_sheaf_operators(d_st["operators"], r_ab)
                _eval_ops_shrinkage(
                    t_st["z_base"],
                    q_hat,
                    sc_trf_1s[pkey],
                    sc_trf_2nr[pkey],
                )

        for key_bkt, src_bkt in (
            ("s2s_1step", sc_self_1s),
            ("s2s_2step_non_returning", sc_self_2nr),
        ):
            if src_bkt["cos_unshrunk"]:
                self_recs[key_bkt]["cos_unshrunk"].append(_safe_mean(src_bkt["cos_unshrunk"]))
                self_recs[key_bkt]["r2_unshrunk"].append(_safe_mean(src_bkt["r2_unshrunk"]))
                self_recs[key_bkt]["r2_shrunk"].append(_safe_mean(src_bkt["r2_shrunk"]))
                self_recs[key_bkt]["alphas"].append(_safe_mean(src_bkt["alphas"]))
                if src_bkt["cos_diff_pos_alpha"]:
                    self_recs[key_bkt]["cos_diff_pos_alpha"].append(
                        max(src_bkt["cos_diff_pos_alpha"])
                    )

        for pkey in trf_pair_recs:
            for key_bkt, src_map in (
                ("s2s_1step", sc_trf_1s[pkey]),
                ("s2s_2step_non_returning", sc_trf_2nr[pkey]),
            ):
                if src_map["cos_unshrunk"]:
                    trf_pair_recs[pkey][key_bkt]["cos_unshrunk"].append(
                        _safe_mean(src_map["cos_unshrunk"])
                    )
                    trf_pair_recs[pkey][key_bkt]["r2_unshrunk"].append(
                        _safe_mean(src_map["r2_unshrunk"])
                    )
                    trf_pair_recs[pkey][key_bkt]["r2_shrunk"].append(
                        _safe_mean(src_map["r2_shrunk"])
                    )
                    trf_pair_recs[pkey][key_bkt]["alphas"].append(
                        _safe_mean(src_map["alphas"])
                    )
                    if src_map["cos_diff_pos_alpha"]:
                        trf_pair_recs[pkey][key_bkt]["cos_diff_pos_alpha"].append(
                            max(src_map["cos_diff_pos_alpha"])
                        )

    def _summarize_rec_bucket(bkt: Mapping[str, list[float]]) -> dict[str, Any] | None:
        if not bkt["cos_unshrunk"]:
            return None
        m_cos = _safe_mean(bkt["cos_unshrunk"])
        m_r2_un = _safe_mean(bkt["r2_unshrunk"])
        m_r2_sh = _safe_mean(bkt["r2_shrunk"])
        id_2c1 = 2.0 * m_cos - 1.0
        cos_sq = m_cos * m_cos
        return {
            "mean_cosine_sim": _clean_float(m_cos),
            "unshrunk_r2": _clean_float(m_r2_un),
            "identity_2cos_minus_1": _clean_float(id_2c1),
            "unshrunk_r2_minus_2cos_minus_1": _clean_float(m_r2_un - id_2c1),
            "mean_alpha": _clean_float(_safe_mean(bkt["alphas"])),
            "min_alpha": _clean_float(min(bkt["alphas"])),
            "max_alpha": _clean_float(max(bkt["alphas"])),
            "shrunk_r2": _clean_float(m_r2_sh),
            "cos_squared_ref": _clean_float(cos_sq),
            "r2_gain_from_shrinkage": _clean_float(m_r2_sh - m_r2_un),
            "shrunk_r2_positive": bool(m_r2_sh > 0.0),
            "cosine_invariance_max_abs_diff": _clean_float(
                max(bkt["cos_diff_pos_alpha"]) if bkt["cos_diff_pos_alpha"] else 0.0
            ),
        }

    trf_agg: dict[str, dict[str, list[float]]] = {
        "s2s_1step": _new_rec_bucket(),
        "s2s_2step_non_returning": _new_rec_bucket(),
    }
    for pkey in trf_pair_recs:
        for step_k in ("s2s_1step", "s2s_2step_non_returning"):
            b = trf_pair_recs[pkey][step_k]
            if b["cos_unshrunk"]:
                trf_agg[step_k]["cos_unshrunk"].append(_safe_mean(b["cos_unshrunk"]))
                trf_agg[step_k]["r2_unshrunk"].append(_safe_mean(b["r2_unshrunk"]))
                trf_agg[step_k]["r2_shrunk"].append(_safe_mean(b["r2_shrunk"]))
                trf_agg[step_k]["alphas"].append(_safe_mean(b["alphas"]))
                if b["cos_diff_pos_alpha"]:
                    trf_agg[step_k]["cos_diff_pos_alpha"].append(
                        max(b["cos_diff_pos_alpha"])
                    )

    return {
        "available": True,
        "depth_pct": depth,
        "s2s_stalk_dim": int(cfg.s2s_stalk_dim),
        "pair_set_used": pair_set_used,
        "self": {
            "s2s_1step": _summarize_rec_bucket(self_recs["s2s_1step"]),
            "s2s_2step_non_returning": _summarize_rec_bucket(
                self_recs["s2s_2step_non_returning"]
            ),
        },
        "cross_arch_transfer": {
            "s2s_1step": _summarize_rec_bucket(trf_agg["s2s_1step"]),
            "s2s_2step_non_returning": _summarize_rec_bucket(
                trf_agg["s2s_2step_non_returning"]
            ),
        },
    }


def _evaluate_dof_support_audit(
    scenarios: Sequence[ScenarioSpec],
    folds_by_scenario: Mapping[str, Sequence[tuple[np.ndarray, np.ndarray]]],
    pool_by_scenario: Mapping[str, Mapping[str, Any]],
    s2s_graphs_by_scenario: Mapping[str, Mapping[str, Any]],
    *,
    cfg: SheafTransferConfig,
) -> dict[str, Any]:
    """Audit ``O(k)`` orthogonal DOF ``k*(k-1)//2`` vs train s2s edges per action."""
    counts_all: list[int] = []
    for sc in scenarios:
        if str(pool_by_scenario[sc.scenario_id]["pool"]) != "primary_state_normal":
            continue
        if not sc.is_state_tracking or sc.action_labels is None:
            continue
        n_act = len(sc.action_labels)
        edges = s2s_graphs_by_scenario[sc.scenario_id]["s2s_edges"]
        for tr_idx, _te_idx in folds_by_scenario.get(sc.scenario_id, ()):
            tr_set = set(tr_idx.tolist())
            act_counts = [0] * n_act
            for u0, a, u1 in edges.tolist():
                if int(u0) in tr_set and int(u1) in tr_set:
                    act_counts[int(a)] += 1
            counts_all.extend(act_counts)

    if len(counts_all) == 0:
        return {
            "available": False,
            "k_grid": [int(k) for k in _RANK_ABLATION_KS],
            "configured_s2s_stalk_dim": int(cfg.s2s_stalk_dim),
            "per_k": {},
        }

    mean_edges = _clean_float(float(np.mean(np.asarray(counts_all, dtype=np.float64))))
    min_edges = _clean_float(float(min(counts_all)))
    max_edges = _clean_float(float(max(counts_all)))
    per_k = {
        str(k): audit_orthogonal_dof_support(int(k), mean_edges)
        for k in _RANK_ABLATION_KS
    }
    at_min_edges_per_k = {
        str(k): audit_orthogonal_dof_support(int(k), min_edges)
        for k in _RANK_ABLATION_KS
    }

    return {
        "available": True,
        "k_grid": [int(k) for k in _RANK_ABLATION_KS],
        "configured_s2s_stalk_dim": int(cfg.s2s_stalk_dim),
        "n_action_fold_samples": int(len(counts_all)),
        "mean_train_s2s_edges_per_action": mean_edges,
        "min_train_s2s_edges_per_action": min_edges,
        "max_train_s2s_edges_per_action": max_edges,
        "per_k": per_k,
        "at_min_edges_per_k": at_min_edges_per_k,
        "configured_k_audit": audit_orthogonal_dof_support(
            int(cfg.s2s_stalk_dim), mean_edges
        ),
    }


def run_sheaf_transfer_pilot_analysis(
    scenarios: Sequence[ScenarioSpec],
    activations_by_scenario: Mapping[str, Mapping[str, Mapping[float, Any]]],
    *,
    candidate_correct_by_scenario: Mapping[str, Mapping[str, Any]] | None = None,
    body_families: Mapping[str, str] | None = None,
    config: SheafTransferConfig | None = None,
) -> dict[str, Any]:
    """Run all exp17c sheaf transfer & rollout pillars and pre-registered gates end-to-end."""
    cfg = SheafTransferConfig() if config is None else config
    if not isinstance(cfg, SheafTransferConfig):
        raise ValueError("config must be a SheafTransferConfig instance or None.")
    if (
        isinstance(scenarios, (str, bytes))
        or not isinstance(scenarios, Sequence)
        or len(scenarios) == 0
    ):
        raise ValueError("scenarios must be a non-empty sequence of ScenarioSpec.")
    if not isinstance(activations_by_scenario, Mapping):
        raise ValueError(
            "activations_by_scenario must be a mapping keyed by scenario_id."
        )

    # Discover and validate common body_ids & depth_pcts across all scenarios.
    ref_body_ids: tuple[str, ...] | None = None
    ref_depth_pcts: tuple[float, ...] | None = None
    normalized_acts: dict[str, dict[str, dict[float, np.ndarray]]] = {}

    for sc in scenarios:
        if not isinstance(sc, ScenarioSpec):
            raise ValueError("Every item in scenarios must be a ScenarioSpec.")
        if sc.scenario_id not in activations_by_scenario:
            raise ValueError(f"Missing activations for scenario {sc.scenario_id!r}.")
        sc_map = activations_by_scenario[sc.scenario_id]
        if not isinstance(sc_map, Mapping) or len(sc_map) < 2:
            raise ValueError(
                f"Scenario {sc.scenario_id!r} must provide activations for >= 2 bodies."
            )
        cur_bodies = tuple(sorted(str(b) for b in sc_map.keys()))
        if ref_body_ids is None:
            ref_body_ids = cur_bodies
        elif cur_bodies != ref_body_ids:
            raise ValueError(
                f"Body IDs for {sc.scenario_id!r} ({cur_bodies}) != reference ({ref_body_ids})."
            )

        sc_norm: dict[str, dict[float, np.ndarray]] = {}
        n = len(sc.prompts)
        for bid in cur_bodies:
            dmap = sc_map[bid]
            if not isinstance(dmap, Mapping) or len(dmap) == 0:
                raise ValueError(f"Empty depth map for ({sc.scenario_id!r}, {bid!r}).")
            parsed_dmap: dict[float, np.ndarray] = {}
            for d_raw, emb in dmap.items():
                d_val = _validate_finite_float(
                    d_raw,
                    f"depth[{sc.scenario_id!r}][{bid!r}]",
                    min_value=0.0,
                    max_value=100.0,
                )
                parsed_dmap[d_val] = _extract_embedding_array(
                    emb,
                    expected_n=n,
                    anchor_ids=sc.anchor_ids,
                    label=f"{sc.scenario_id}/{bid}/d{d_val:g}",
                )
            cur_depths = tuple(sorted(parsed_dmap.keys()))
            if ref_depth_pcts is None:
                ref_depth_pcts = cur_depths
            elif cur_depths != ref_depth_pcts:
                raise ValueError(
                    f"Depth percentages for ({sc.scenario_id!r}, {bid!r}) ({cur_depths}) "
                    f"!= reference ({ref_depth_pcts})."
                )
            sc_norm[bid] = parsed_dmap
        normalized_acts[sc.scenario_id] = sc_norm

    if ref_body_ids is None or ref_depth_pcts is None:
        raise ValueError("Unable to resolve body_ids or depth_pcts.")
    if (
        cfg.analysis_depth_pct not in ref_depth_pcts
        or cfg.layer0_depth_pct not in ref_depth_pcts
    ):
        raise ValueError(
            f"Configured depths (layer0={cfg.layer0_depth_pct}, "
            f"analysis={cfg.analysis_depth_pct}) must exist in available "
            f"depth_pcts {list(ref_depth_pcts)}."
        )

    resolved_families: dict[str, str] = (
        {bid: str(body_families.get(bid, "unknown")) for bid in ref_body_ids}
        if body_families is not None
        else {bid: "unknown" for bid in ref_body_ids}
    )

    # Dynamic pool classification, strict CV fold construction, and s2s graph audit.
    per_scenario_pool: dict[str, dict[str, Any]] = {}
    pool_counts: dict[str, int] = {p: 0 for p in POOL_NAMES}
    pool_scenario_ids: dict[str, list[str]] = {p: [] for p in POOL_NAMES}
    folds_by_scenario: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    s2s_graphs_by_scenario: dict[str, dict[str, Any]] = {}
    s2s_graph_audit: dict[str, dict[str, Any]] = {}
    max_group_overlap_ratio = 0.0

    for sc in scenarios:
        pinfo = classify_scenario_pool(
            sc, min_class_count_threshold=cfg.min_class_count_threshold
        )
        per_scenario_pool[sc.scenario_id] = pinfo
        pname = str(pinfo["pool"])
        pool_counts[pname] += 1
        pool_scenario_ids[pname].append(sc.scenario_id)

        s2s_g = extract_state_to_state_graph(sc)
        s2s_graphs_by_scenario[sc.scenario_id] = s2s_g

        if pname != "excluded_degenerate":
            folds, ov = build_cv_folds(
                sc, n_folds=cfg.n_cv_folds, seed=cfg.seed
            )
            folds_by_scenario[sc.scenario_id] = folds
            if ov > max_group_overlap_ratio:
                max_group_overlap_ratio = float(ov)

        if sc.is_state_tracking and sc.action_labels is not None:
            n_act = len(sc.action_labels)
            edges = s2s_g["s2s_edges"]
            min_tr_per_act: int | None = None
            if sc.scenario_id in folds_by_scenario:
                for tr_idx, _te_idx in folds_by_scenario[sc.scenario_id]:
                    tr_set = set(tr_idx.tolist())
                    counts = [0] * n_act
                    for u0, a, u1 in edges.tolist():
                        if int(u0) in tr_set and int(u1) in tr_set:
                            counts[int(a)] += 1
                    fold_min = int(min(counts)) if n_act > 0 else 0
                    if min_tr_per_act is None or fold_min < min_tr_per_act:
                        min_tr_per_act = fold_min
            s2s_graph_audit[sc.scenario_id] = {
                "pool": pname,
                "algebra_class": sc.algebra_class,
                "n_base_states": int(s2s_g["base_anchor_indices"].shape[0]),
                "n_s2s_edges": int(edges.shape[0]),
                "n_2step_all": int(s2s_g["two_step_all"].shape[0]),
                "n_2step_non_returning": int(
                    s2s_g["two_step_non_returning"].shape[0]
                ),
                "n_2step_involution": int(s2s_g["two_step_involution"].shape[0]),
                "min_train_s2s_edges_per_action": min_tr_per_act,
            }

    pool_summary = {
        "n_total_scenarios": int(len(scenarios)),
        "counts": pool_counts,
        "scenario_ids_by_pool": pool_scenario_ids,
        "max_group_overlap_ratio": float(max_group_overlap_ratio),
    }

    # Execute Pillars 1, 2, 3.
    p1 = evaluate_pillar1_s2s_and_uv_dynamics(
        scenarios,
        normalized_acts,
        folds_by_scenario,
        per_scenario_pool,
        s2s_graphs_by_scenario,
        depth_pcts=ref_depth_pcts,
        config=cfg,
        seed=cfg.seed + 1000,
    )
    p2 = evaluate_pillar2_cross_arch_sheaf_transfer(
        scenarios,
        normalized_acts,
        folds_by_scenario,
        per_scenario_pool,
        s2s_graphs_by_scenario,
        depth_pcts=ref_depth_pcts,
        body_families=body_families,
        config=cfg,
        seed=cfg.seed + 5000,
    )
    p3 = evaluate_pillar3_sheaf_rollout_decoding(
        scenarios,
        normalized_acts,
        folds_by_scenario,
        per_scenario_pool,
        s2s_graphs_by_scenario,
        candidate_correct_by_scenario=candidate_correct_by_scenario,
        body_families=body_families,
        depth_pcts=ref_depth_pcts,
        config=cfg,
        seed=cfg.seed + 9000,
    )

    # Evaluate pre-registered E17C-G1..G5 gates.
    prim_ids = pool_scenario_ids["primary_state_normal"]
    n_excluded_in_primary = sum(
        1
        for sid in prim_ids
        if per_scenario_pool[sid]["pool"] == "excluded_degenerate"
    )
    pair_set_used = str(p2.get("pair_set_for_gates", "all_pairs"))
    p2_gate_block = (
        p2["by_pair_type"].get(pair_set_used)
        if isinstance(p2.get("by_pair_type"), Mapping)
        else None
    )
    p1_an = p1.get("at_analysis_depth")
    p1_l0 = p1.get("at_layer0")
    p3_an = p3.get("at_analysis_depth")

    gates = evaluate_exp17c_gates(
        max_group_overlap_ratio=max_group_overlap_ratio,
        n_primary_state_normal=len(prim_ids),
        n_excluded_in_primary=n_excluded_in_primary,
        min_train_edge_coverage_s2s=float(p1["min_train_edge_coverage_s2s"]),
        min_train_edge_coverage_uv=float(p1["min_train_edge_coverage_uv"]),
        s2s_1step_sheaf_cos=_nested_float(
            p1_an, "s2s_1step", "sheaf_orthogonal", "mean_cosine_sim"
        ),
        s2s_1step_identity_cos=_nested_float(
            p1_an, "s2s_1step", "identity", "mean_cosine_sim"
        ),
        s2s_1step_rewired_null_cos=_nested_float(
            p1_an, "s2s_1step", "rewired_action_null", "mean_cosine_sim"
        ),
        s2s_1step_layer0_sheaf_cos=_nested_float(
            p1_l0, "s2s_1step", "sheaf_orthogonal", "mean_cosine_sim"
        ),
        s2s_2step_sheaf_cos=_nested_float(
            p1_an, "s2s_2step_non_returning", "sheaf_orthogonal", "mean_cosine_sim"
        ),
        s2s_2step_identity_cos=_nested_float(
            p1_an, "s2s_2step_non_returning", "identity", "mean_cosine_sim"
        ),
        s2s_2step_rewired_null_cos=_nested_float(
            p1_an, "s2s_2step_non_returning", "rewired_action_null", "mean_cosine_sim"
        ),
        uv_transfer_cos=_nested_float(
            p2_gate_block, "uv", "transfer_sheaf", "mean_cosine_sim"
        ),
        uv_unaligned_cos=_nested_float(
            p2_gate_block, "uv", "unaligned_donor", "mean_cosine_sim"
        ),
        uv_rewired_null_cos=_nested_float(
            p2_gate_block, "uv", "rewired_action_null", "mean_cosine_sim"
        ),
        uv_shuffled_gauge_cos=_nested_float(
            p2_gate_block, "uv", "shuffled_gauge_null", "mean_cosine_sim"
        ),
        uv_layer0_donor_cos=_nested_float(
            p2_gate_block, "uv", "layer0_donor_transfer", "mean_cosine_sim"
        ),
        uv_retention_vs_self=_nested_float(p2_gate_block, "uv_retention_vs_self"),
        s2s_1step_transfer_cos=_nested_float(
            p2_gate_block, "s2s_1step", "transfer_sheaf", "mean_cosine_sim"
        ),
        s2s_1step_unaligned_cos=_nested_float(
            p2_gate_block, "s2s_1step", "unaligned_donor", "mean_cosine_sim"
        ),
        s2s_1step_rewired_null_cos_transfer=_nested_float(
            p2_gate_block, "s2s_1step", "rewired_action_null", "mean_cosine_sim"
        ),
        s2s_1step_shuffled_gauge_cos=_nested_float(
            p2_gate_block, "s2s_1step", "shuffled_gauge_null", "mean_cosine_sim"
        ),
        s2s_1step_layer0_donor_cos=_nested_float(
            p2_gate_block, "s2s_1step", "layer0_donor_transfer", "mean_cosine_sim"
        ),
        s2s_2step_transfer_cos=_nested_float(
            p2_gate_block,
            "s2s_2step_non_returning",
            "transfer_sheaf",
            "mean_cosine_sim",
        ),
        s2s_2step_unaligned_cos=_nested_float(
            p2_gate_block,
            "s2s_2step_non_returning",
            "unaligned_donor",
            "mean_cosine_sim",
        ),
        s2s_2step_rewired_null_cos_transfer=_nested_float(
            p2_gate_block,
            "s2s_2step_non_returning",
            "rewired_action_null",
            "mean_cosine_sim",
        ),
        s2s_2step_shuffled_gauge_cos=_nested_float(
            p2_gate_block,
            "s2s_2step_non_returning",
            "shuffled_gauge_null",
            "mean_cosine_sim",
        ),
        self_rollout_acc=_nested_float(
            p3_an, "s2s_1step", "self_sheaf_rollout_acc"
        ),
        transfer_rollout_acc=_nested_float(
            p3_an, "s2s_1step", "cross_arch_transfer_rollout_acc"
        ),
        identity_no_rollout_acc=_nested_float(
            p3_an, "s2s_1step", "identity_no_rollout_acc"
        ),
        rewired_null_rollout_acc=_nested_float(
            p3_an, "s2s_1step", "rewired_action_null_rollout_acc"
        ),
        layer0_self_rollout_acc=_nested_float(
            p3_an, "s2s_1step", "layer0_self_rollout_acc"
        ),
        layer0_transfer_rollout_acc=_nested_float(
            p3_an, "s2s_1step", "layer0_transfer_rollout_acc"
        ),
        pair_set_used=pair_set_used,
        config=cfg,
    )

    shrinkage_audit = _evaluate_scalar_shrinkage_r2_audit(
        scenarios,
        normalized_acts,
        folds_by_scenario,
        per_scenario_pool,
        s2s_graphs_by_scenario,
        body_families=body_families,
        cfg=cfg,
    )
    dof_audit = _evaluate_dof_support_audit(
        scenarios,
        folds_by_scenario,
        per_scenario_pool,
        s2s_graphs_by_scenario,
        cfg=cfg,
    )
    statistical_audit = {
        "rank_ablation": p2.get("rank_ablation"),
        "scalar_shrinkage_r2_audit": shrinkage_audit,
        "dof_support_audit": dof_audit,
    }

    return {
        "analysis_version": SHEAF_TRANSFER_ANALYSIS_VERSION,
        "config": cfg.to_dict(),
        "body_ids": list(ref_body_ids),
        "body_families": resolved_families,
        "depth_pcts": [float(d) for d in ref_depth_pcts],
        "pool_summary": pool_summary,
        "s2s_graph_audit": s2s_graph_audit,
        "pillar1_s2s_and_uv_dynamics": p1,
        "pillar2_cross_arch_transfer": p2,
        "pillar3_rollout_decoding": p3,
        "statistical_audit": statistical_audit,
        "gates": gates,
    }
