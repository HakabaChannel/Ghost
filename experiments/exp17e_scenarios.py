"""Confirmatory 48-scenario suite, K=5 CV fold guard, and steering plan for exp17e.

Implements the pre-registered exp17e confirmatory scenario design:
- 48 fresh confirmatory domains (24 non-commutative across 6 algebraic families x 4
  + 24 commutative negative-control domains across 6 algebraic families x 4),
  strictly disjoint from exp17 (seed_base=18100, seed_stride=101, 0.0% prompt overlap).
- Every domain has n_base_states >= 256 (N >= 1280 anchors), 4 fixed-point-free
  bijective actions, >= 2 natural-language prompt paraphrase templates per family,
  exp17-verified single-token-safe candidate pools, and deterministic
  ``chat_template_subset`` flags on 12 scenarios (1 per algebraic family).
- Deterministic K=5 GroupKFold rejection guard guaranteeing
  ``min_fold_edges_per_action >= 140`` (O(8) ``support_ratio >= 5.0``) on every
  ``(fold, action)`` pair.
- Exact Stage 1B steering plan builder (k in {4, 8, 16}, alpha_grid, all 12
  causal controls including ``pure_zero_out`` and ``haar_random_gauge_null``).

INV-1 Strict Layer Isolation & Code Hygiene:
ZERO top-level ``torch``, ``transformers``, ``scipy``, ``sklearn``, or ``pickle`` imports.
ZERO bare ``assert`` statements.
"""

from __future__ import annotations

import itertools
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.exp17_llm_extract import (
    ModelSpec,
    _first_token_id_and_is_single,
    _standalone_space_token_ids,
)
from ghost.core.sheaf import (
    conjugate_sheaf_operators,
    fit_action_sheaf_operators,
    fit_orthogonal_gauge,
)
from ghost.eval.stats_audit import audit_orthogonal_dof_support
from ghost.probe.projection import build_cv_folds, classify_scenario_pool
from ghost.probe.scenarios import (
    LENGTH_PARITY_MAX_RATIO,
    LENGTH_PARITY_MIN_RATIO,
    N_STATE_ACTIONS,
    STATE_BLOCK_SIZE,
    ScenarioPrompt,
    ScenarioSpec,
    build_exp17_scenarios,
)
from ghost.probe.sheaf_steer import alpha_to_tag
from ghost.probe.sheaf_transfer import extract_state_to_state_graph

# ---------------------------------------------------------------------------
# Pre-Registered Confirmatory Constants & Model Specifications
# ---------------------------------------------------------------------------

EXP17E_SCENARIO_VERSION: str = "exp17e_confirmatory_v1"
EXP17E_SEED_BASE: int = 18100
EXP17E_SEED_STRIDE: int = 101
EXP17E_MIN_BASE_STATES: int = 256
EXP17E_N_CV_FOLDS: int = 5
EXP17E_MIN_FOLD_EDGES_PER_ACTION: int = 140
EXP17E_MIN_DOF_SUPPORT_RATIO: float = 5.0
EXP17E_PRIMARY_STALK_DIM: int = 8
EXP17E_STALK_DIMS: tuple[int, ...] = (4, 8, 16)
EXP17E_ALPHA_GRID: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0)
EXP17E_PRIMARY_ALPHA: float = 1.0
EXP17E_SINGLE_TOKEN_RATE_MIN: float = 0.98

EXP17E_CONTROL_CONDITIONS: tuple[str, ...] = (
    "oracle_full",
    "oracle_subspace_k8",
    "self_sheaf",
    "cross_arch_transfer",
    "pure_zero_out",
    "haar_random_gauge_null",
    "shuffled_gauge_null",
    "rewired_action_null",
    "unaligned_donor",
    "layer0_donor_transfer",
    "norm_matched_random",
    "no_intervention",
)

EXP17E_NONCOMM_FAMILIES: tuple[str, ...] = (
    "affine_modular",
    "dihedral_product",
    "symmetric_alternating",
    "bounded_deque",
    "quaternion_signed",
    "semidirect_heisenberg",
)

EXP17E_COMM_FAMILIES: tuple[str, ...] = (
    "dual_modular_counter",
    "xor_relay_bank",
    "toroidal_grid",
    "multi_register_add",
    "product_clock_rings",
    "valve_parity_abelian",
)

EXP17E_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        body_id="mamba_1p4b",
        hf_model_id="state-spaces/mamba-1.4b-hf",
        family="ssm",
    ),
    ModelSpec(
        body_id="qwen25_1p5b",
        hf_model_id="Qwen/Qwen2.5-1.5B",
        family="transformer",
    ),
    ModelSpec(
        body_id="qwen25_1p5b_instruct",
        hf_model_id="Qwen/Qwen2.5-1.5B-Instruct",
        family="transformer",
    ),
    ModelSpec(
        body_id="smollm2_1p7b",
        hf_model_id="HuggingFaceTB/SmolLM2-1.7B",
        family="transformer",
    ),
    ModelSpec(
        body_id="smollm2_1p7b_instruct",
        hf_model_id="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        family="transformer",
    ),
)

EXP17E_MODEL_ROLES: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "mamba_1p4b": MappingProxyType({"role": "donor_ssm_base", "pair_group": None}),
        "qwen25_1p5b": MappingProxyType({"role": "target_tf_base", "pair_group": "qwen25"}),
        "qwen25_1p5b_instruct": MappingProxyType(
            {"role": "target_tf_instruct", "pair_group": "qwen25"}
        ),
        "smollm2_1p7b": MappingProxyType({"role": "target_tf_base", "pair_group": "smollm2"}),
        "smollm2_1p7b_instruct": MappingProxyType(
            {"role": "target_tf_instruct", "pair_group": "smollm2"}
        ),
    }
)

EXP17E_PILOT_SCENARIO_IDS: tuple[str, ...] = (
    "e17e_nc_aff_p17_h16",
    "e17e_nc_dih_d128",
    "e17e_cm_cnt_16x16",
    "e17e_cm_xor_bank_a",
)

EXP17E_QUICK_SCENARIO_IDS: tuple[str, ...] = (
    "e17e_nc_aff_p17_h16",
    "e17e_cm_cnt_16x16",
)

_SCALE_EPS: float = 1e-15
_EXP17_PROMPT_SET_CACHE: frozenset[str] | None = None

# Verified exp17 single-token-safe candidate answer pools.
_WORDS_9: tuple[str, ...] = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
)
_WORDS_8: tuple[str, ...] = _WORDS_9[:8]
_WORDS_7: tuple[str, ...] = _WORDS_9[:7]
_WORDS_6: tuple[str, ...] = _WORDS_9[:6]
_WORDS_5: tuple[str, ...] = _WORDS_9[:5]
_WORDS_4: tuple[str, ...] = _WORDS_9[:4]
_LETTERS_8: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H")
_LETTERS_6: tuple[str, ...] = ("A", "B", "C", "D", "E", "F")
_LETTERS_4: tuple[str, ...] = ("A", "B", "C", "D")
_COMPASS_4: tuple[str, ...] = ("North", "East", "South", "West")
_COLORS_4: tuple[str, ...] = ("Red", "Blue", "Green", "Gold")
_CARDS_5: tuple[str, ...] = ("K", "Q", "J", "T", "N")
_CODES_6: tuple[str, ...] = ("P", "R", "S", "T", "W", "Z")


# ---------------------------------------------------------------------------
# Internal Validation & Numerical Helpers (Zero Bare Asserts)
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


def _get_exp17_prompt_set() -> frozenset[str]:
    global _EXP17_PROMPT_SET_CACHE
    if _EXP17_PROMPT_SET_CACHE is None:
        exp17_scs = build_exp17_scenarios(n_anchors=160, quick=False, seed=17000)
        _EXP17_PROMPT_SET_CACHE = frozenset(
            p.prompt for sc in exp17_scs for p in sc.prompts
        )
    return _EXP17_PROMPT_SET_CACHE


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


def _lift_stalk_delta(
    delta_z: np.ndarray,
    v_basis: np.ndarray,
) -> np.ndarray:
    dim = int(v_basis.shape[0])
    r_eff = int(v_basis.shape[1])
    if r_eff == 0:
        return np.zeros((dim,), dtype=np.float64)
    return (delta_z[:r_eff] @ v_basis.T).astype(np.float64, copy=False)


def _sample_haar_orthogonal(rng: np.random.Generator, dim: int) -> np.ndarray:
    if dim <= 0:
        return np.zeros((0, 0), dtype=np.float64)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    signs = np.where(np.diag(r) < 0.0, -1.0, 1.0)
    return (q * signs[None, :]).astype(np.float64, copy=False)


def _sample_single_derangement(
    n_actions: int,
    rng: np.random.Generator,
) -> np.ndarray:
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


# ---------------------------------------------------------------------------
# Role & Donor Resolution
# ---------------------------------------------------------------------------


def _resolve_role_info(
    model: ModelSpec,
    model_roles: Mapping[str, Mapping[str, Any]] | None,
) -> tuple[str, str | None]:
    roles_map = EXP17E_MODEL_ROLES if model_roles is None else model_roles
    if model.body_id in roles_map:
        entry = roles_map[model.body_id]
        role = str(entry.get("role", "")).strip()
        pg = entry.get("pair_group")
        pair_group = None if pg is None else str(pg)
        if role:
            return role, pair_group
    if model.family.lower() == "ssm":
        return "donor_ssm_base", None
    low_id = model.body_id.lower()
    if "instruct" in low_id:
        return "target_tf_instruct", low_id.replace("_instruct", "").replace("-instruct", "")
    return "target_tf_base", low_id


def classify_exp17e_donor_pair_direction(
    donor_body_id: str,
    target_body_id: str,
    models: Sequence[ModelSpec] = EXP17E_MODELS,
    model_roles: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Classify donor -> target architectural & post-training pairing direction."""
    by_id = {m.body_id: m for m in models}
    d_spec = by_id.get(donor_body_id)
    t_spec = by_id.get(target_body_id)
    if d_spec is not None and t_spec is not None:
        src_fam = d_spec.family.strip().lower()
        dst_fam = t_spec.family.strip().lower()
        pair_type = "same_family" if src_fam == dst_fam else "cross_family"
        direction = f"{src_fam}_to_{dst_fam}"
        d_role, d_pg = _resolve_role_info(d_spec, model_roles)
        t_role, t_pg = _resolve_role_info(t_spec, model_roles)
        same_pg = bool(d_pg is not None and t_pg is not None and d_pg == t_pg)
        if d_role == "donor_ssm_base":
            pairing_kind = "ssm_to_tf"
        elif t_role == "target_tf_instruct" and d_role == "target_tf_base" and same_pg:
            pairing_kind = "tf_base_to_tf_instruct"
        elif t_role == "target_tf_base" and d_role == "target_tf_base":
            pairing_kind = "tf_base_to_tf_base"
        else:
            pairing_kind = f"{d_role}_to_{t_role}"
    else:
        src_fam = "unknown"
        dst_fam = "unknown"
        pair_type = "unknown"
        direction = "unknown"
        d_role = "unknown"
        t_role = "unknown"
        same_pg = False
        pairing_kind = "unknown"

    return {
        "pair_type": pair_type,
        "direction": direction,
        "source_family": src_fam,
        "target_family": dst_fam,
        "donor_role": d_role,
        "target_role": t_role,
        "same_pair_group": same_pg,
        "pairing_kind": pairing_kind,
    }


def resolve_target_donors(
    models: Sequence[ModelSpec] = EXP17E_MODELS,
    model_roles: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Deterministically resolve donor body IDs for each confirmatory target body."""
    if isinstance(models, (str, bytes)) or not isinstance(models, Sequence) or len(models) < 2:
        raise ValueError("models must be a sequence of at least 2 ModelSpec instances.")

    role_by_id: dict[str, tuple[str, str | None]] = {
        m.body_id: _resolve_role_info(m, model_roles) for m in models
    }
    ssm_donors = [
        m.body_id for m in models if role_by_id[m.body_id][0] == "donor_ssm_base"
    ]
    tf_bases = [
        m.body_id for m in models if role_by_id[m.body_id][0] == "target_tf_base"
    ]
    targets = [
        m for m in models if role_by_id[m.body_id][0] != "donor_ssm_base"
    ]
    if len(targets) == 0:
        targets = list(models)

    out: dict[str, tuple[str, ...]] = {}
    for tgt in targets:
        t_role, t_pg = role_by_id[tgt.body_id]
        donors: list[str] = []
        for d_id in ssm_donors:
            if d_id != tgt.body_id and d_id not in donors:
                donors.append(d_id)
        if t_role == "target_tf_instruct":
            for b_id in tf_bases:
                if b_id == tgt.body_id:
                    continue
                _, b_pg = role_by_id[b_id]
                if t_pg is not None and b_pg == t_pg and b_id not in donors:
                    donors.append(b_id)
        elif t_role == "target_tf_base":
            for b_id in tf_bases:
                if b_id == tgt.body_id:
                    continue
                _, b_pg = role_by_id[b_id]
                if (t_pg is None or b_pg != t_pg) and b_id not in donors:
                    donors.append(b_id)
        # Fallback when a custom subset has no matching canonical donor.
        if len(donors) == 0:
            for other in models:
                if other.body_id != tgt.body_id and other.body_id not in donors:
                    donors.append(other.body_id)
        out[tgt.body_id] = tuple(donors)
    return out


# ---------------------------------------------------------------------------
# Algebraic Domain Definitions (24 Non-Commutative + 24 Commutative)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Exp17eDomain:
    domain_key: str
    arm: str  # "noncommutative" | "commutative"
    algebraic_family: str
    group_order: int
    chat_template_subset: bool
    title: str
    rule_summary: str
    action_labels: tuple[str, str, str, str]
    action_descriptions: tuple[str, str, str, str]
    candidate_answers: tuple[str, ...]
    all_states: Callable[[], list[Any]]
    apply_action: Callable[[Any, int], Any]
    format_state: Callable[[Any], str]
    readout: Callable[[Any], str]
    query_label: str


def _make_affine_domain(
    *,
    domain_key: str,
    chat_template_subset: bool,
    title: str,
    p: int,
    h_order: int,
    g: int,
    cands: tuple[str, ...],
) -> _Exp17eDomain:
    h_elems = [pow(g, k, p) for k in range(h_order)]
    g2 = (g * g) % p

    def _all_states() -> list[tuple[int, int]]:
        return [(x, h) for x in range(p) for h in h_elems]

    def _apply(s: tuple[int, int], a: int) -> tuple[int, int]:
        x, h = s
        if a == 0:
            return ((x + h) % p, h)
        if a == 1:
            return ((x + 2 * h) % p, h)
        if a == 2:
            return (x, (h * g) % p)
        return ((x + h) % p, (h * g2) % p)

    n_cands = len(cands)
    return _Exp17eDomain(
        domain_key=domain_key,
        arm="noncommutative",
        algebraic_family="affine_modular",
        group_order=p * h_order,
        chat_template_subset=chat_template_subset,
        title=title,
        rule_summary=(
            f"Affine pair (x mod {p}, scale h in H_{h_order}); "
            f"readout is slot x mod {n_cands}."
        ),
        action_labels=("shift_h", "double_h", "scale_g", "twist_g2"),
        action_descriptions=("x+h", "x+2h", f"h*{g}", f"x+h,h*{g2}"),
        candidate_answers=cands,
        all_states=_all_states,
        apply_action=_apply,
        format_state=lambda s: f"x={s[0]}, h={s[1]}",
        readout=lambda s: cands[s[0] % n_cands],
        query_label="Residue slot",
    )


def _make_dihedral_product_domain(
    *,
    domain_key: str,
    chat_template_subset: bool,
    title: str,
    n_rot: int,
    m_cyc: int,
    cands: tuple[str, ...],
    readout_mode: str,
) -> _Exp17eDomain:
    def _all_states() -> list[tuple[int, int, int]]:
        return [(pos, f, z) for pos in range(n_rot) for f in (0, 1) for z in range(m_cyc)]

    def _apply(s: tuple[int, int, int], a: int) -> tuple[int, int, int]:
        pos, f, z = s
        sgn = 1 if f == 0 else -1
        if a == 0:
            return ((pos + sgn) % n_rot, f, z)
        if a == 1:
            return ((pos + 5 * sgn) % n_rot, f, (z + 1) % m_cyc)
        if a == 2:
            return (pos, 1 - f, z)
        return ((pos + 2 * sgn) % n_rot, 1 - f, (z + 1) % m_cyc)

    n_cands = len(cands)

    def _readout(s: tuple[int, int, int]) -> str:
        pos, _f, z = s
        if readout_mode == "quadrant":
            return cands[(pos * n_cands) // n_rot]
        return cands[((pos // max(1, n_rot // n_cands)) + z) % n_cands]

    return _Exp17eDomain(
        domain_key=domain_key,
        arm="noncommutative",
        algebraic_family="dihedral_product",
        group_order=2 * n_rot * m_cyc,
        chat_template_subset=chat_template_subset,
        title=title,
        rule_summary=f"Dihedral tracker mod {n_rot} with cycle mod {m_cyc}.",
        action_labels=("arc_1", "arc_5_clk", "flip_orient", "skew_reflect"),
        action_descriptions=("pos+/-1", "pos+/-5,z+1", "flip CW/CCW", "pos+/-2,flip,z+1"),
        candidate_answers=cands,
        all_states=_all_states,
        apply_action=_apply,
        format_state=lambda s: f"pos={s[0]}, orient={'CW' if s[1] == 0 else 'CCW'}, z={s[2]}",
        readout=_readout,
        query_label="Sector tag",
    )


def _perm_is_even(p: tuple[int, ...]) -> bool:
    inv = 0
    n = len(p)
    for i in range(n):
        pi = p[i]
        for j in range(i + 1, n):
            if pi > p[j]:
                inv += 1
    return (inv % 2) == 0


def _make_symmetric_alternating_domains() -> list[_Exp17eDomain]:
    # 1. S_4 x Z_11 = 264
    def _s4_z11_all() -> list[tuple[tuple[int, int, int, int], int]]:
        return [
            (p, z)
            for p in itertools.permutations((0, 1, 2, 3))
            for z in range(11)
        ]

    def _s4_z11_apply(
        s: tuple[tuple[int, int, int, int], int], a: int
    ) -> tuple[tuple[int, int, int, int], int]:
        p, z = s
        if a == 0:
            return ((p[1], p[0], p[2], p[3]), z)
        if a == 1:
            return ((p[1], p[2], p[0], p[3]), (z + 1) % 11)
        if a == 2:
            return ((p[1], p[2], p[3], p[0]), z)
        return (p, (z + 3) % 11)

    d_s4_z11 = _Exp17eDomain(
        domain_key="e17e_nc_sym_s4_z11",
        arm="noncommutative",
        algebraic_family="symmetric_alternating",
        group_order=264,
        chat_template_subset=True,
        title="Four-Slot Keyring S4xZ11",
        rule_summary="Permute 4 keyring slots and advance dial mod 11; readout is slot 0 label.",
        action_labels=("swap_ab", "cycle3_dial", "rotate4", "dial_3"),
        action_descriptions=("swap(0,1)", "cyc(0,1,2),z+1", "rot4 left", "z+3"),
        candidate_answers=_LETTERS_4,
        all_states=_s4_z11_all,
        apply_action=_s4_z11_apply,
        format_state=lambda s: "ring=" + "".join(_LETTERS_4[i] for i in s[0]) + f", z={s[1]}",
        readout=lambda s: _LETTERS_4[s[0][0]],
        query_label="Lead key",
    )

    # 2. S_5 x Z_3 = 360
    def _s5_z3_all() -> list[tuple[tuple[int, int, int, int, int], int]]:
        return [
            (p, z)
            for p in itertools.permutations((0, 1, 2, 3, 4))
            for z in range(3)
        ]

    def _s5_z3_apply(
        s: tuple[tuple[int, int, int, int, int], int], a: int
    ) -> tuple[tuple[int, int, int, int, int], int]:
        p, z = s
        if a == 0:
            return ((p[1], p[0], p[2], p[3], p[4]), z)
        if a == 1:
            return ((p[1], p[2], p[3], p[4], p[0]), (z + 1) % 3)
        if a == 2:
            return ((p[0], p[2], p[1], p[3], p[4]), (z + 2) % 3)
        return ((p[0], p[1], p[3], p[4], p[2]), z)

    d_s5_z3 = _Exp17eDomain(
        domain_key="e17e_nc_sym_s5_z3",
        arm="noncommutative",
        algebraic_family="symmetric_alternating",
        group_order=360,
        chat_template_subset=False,
        title="Five-Badge Carousel S5xZ3",
        rule_summary="Permute 5 badges and step mod-3 phase; readout is front badge.",
        action_labels=("flip_01", "spin5_p1", "flip_12_p2", "cycle_234"),
        action_descriptions=("swap(0,1)", "rot5,z+1", "swap(1,2),z+2", "cyc(2,3,4)"),
        candidate_answers=_CARDS_5,
        all_states=_s5_z3_all,
        apply_action=_s5_z3_apply,
        format_state=lambda s: "badges=" + "".join(_CARDS_5[i] for i in s[0]) + f", ph={s[1]}",
        readout=lambda s: _CARDS_5[s[0][0]],
        query_label="Front badge",
    )

    # 3. A_6 subset S_6 = 360
    a6_states = [p for p in itertools.permutations((0, 1, 2, 3, 4, 5)) if _perm_is_even(p)]

    def _a6_apply(
        s: tuple[int, int, int, int, int, int], a: int
    ) -> tuple[int, int, int, int, int, int]:
        if a == 0:
            return (s[1], s[2], s[0], s[3], s[4], s[5])
        if a == 1:
            return (s[0], s[1], s[3], s[4], s[2], s[5])
        if a == 2:
            return (s[1], s[0], s[3], s[2], s[4], s[5])
        return (s[2], s[0], s[4], s[3], s[5], s[1])

    d_a6 = _Exp17eDomain(
        domain_key="e17e_nc_alt_a6",
        arm="noncommutative",
        algebraic_family="symmetric_alternating",
        group_order=360,
        chat_template_subset=False,
        title="Even Six-Glyph Loom A6",
        rule_summary="Apply even permutations to 6 glyphs; readout is glyph at index 0.",
        action_labels=("tri_012", "tri_234", "pair_01_23", "five_cycle"),
        action_descriptions=("cyc(0,1,2)", "cyc(2,3,4)", "swap(0,1)(2,3)", "5-cyc(0,2,4,5,1)"),
        candidate_answers=_LETTERS_6,
        all_states=lambda: list(a6_states),
        apply_action=_a6_apply,
        format_state=lambda s: "loom=" + "".join(_LETTERS_6[i] for i in s),
        readout=lambda s: _LETTERS_6[s[0]],
        query_label="Head glyph",
    )

    # 4. S_6 acting on ordered 4-tuples of 6 distinct symbols = 360
    tuples4 = list(itertools.permutations((0, 1, 2, 3, 4, 5), 4))

    def _s6_t4_apply(s: tuple[int, int, int, int], a: int) -> tuple[int, int, int, int]:
        if a == 0:
            return (s[1], s[2], s[3], s[0])
        if a == 1:
            return (s[1], s[0], s[3], s[2])
        if a == 2:
            return (s[2], s[1], s[0], s[3])
        return ((s[3] + 1) % 6, (s[2] + 1) % 6, (s[1] + 1) % 6, (s[0] + 1) % 6)

    d_s6_t4 = _Exp17eDomain(
        domain_key="e17e_nc_sym_s6_tuples4",
        arm="noncommutative",
        algebraic_family="symmetric_alternating",
        group_order=360,
        chat_template_subset=False,
        title="Four-Window Beacon Rack S6",
        rule_summary="Reorder 4 distinct beacons out of 6 or reverse+shift; readout is window 0.",
        action_labels=("cyc4_l", "swap_pairs", "flip_02", "rev_shift"),
        action_descriptions=("rot4 left", "swap(0,1)(2,3)", "swap(0,2)", "reverse+1 mod 6"),
        candidate_answers=_CODES_6,
        all_states=lambda: list(tuples4),
        apply_action=_s6_t4_apply,
        format_state=lambda s: "rack=" + "-".join(_CODES_6[i] for i in s),
        readout=lambda s: _CODES_6[s[0]],
        query_label="Window 0",
    )
    return [d_s4_z11, d_s5_z3, d_a6, d_s6_t4]


def _make_bounded_deque_domains() -> list[_Exp17eDomain]:
    # 1. 4^4 = 256
    def _q4_all() -> list[tuple[int, int, int, int]]:
        return [
            (a, b, c, d)
            for a in range(4)
            for b in range(4)
            for c in range(4)
            for d in range(4)
        ]

    def _q4_apply(s: tuple[int, int, int, int], a: int) -> tuple[int, int, int, int]:
        if a == 0:
            return (s[1], s[2], s[3], (s[0] + 1) % 4)
        if a == 1:
            return ((s[3] + 1) % 4, s[0], s[1], s[2])
        if a == 2:
            return (s[1], (s[0] + 1) % 4, s[3], (s[2] + 1) % 4)
        return ((s[3] + 1) % 4, s[2], s[1], (s[0] + 2) % 4)

    d_q4 = _Exp17eDomain(
        domain_key="e17e_nc_deq_q4_256",
        arm="noncommutative",
        algebraic_family="bounded_deque",
        group_order=256,
        chat_template_subset=True,
        title="Four-Cell Color Buffer",
        rule_summary="Rotate/swap 4 color cells with mod-4 tint step; readout is cell 0 color.",
        action_labels=("push_l", "push_r", "pair_step", "rev_step"),
        action_descriptions=("rotL+1", "rotR+1", "swapPairs+1", "rev+1/2"),
        candidate_answers=_COLORS_4,
        all_states=_q4_all,
        apply_action=_q4_apply,
        format_state=lambda s: "cells=" + ",".join(_COLORS_4[i] for i in s),
        readout=lambda s: _COLORS_4[s[0]],
        query_label="Cell 0 color",
    )

    # 2. 2^8 = 256
    def _b8_all() -> list[tuple[int, ...]]:
        return [tuple((m >> i) & 1 for i in range(8)) for m in range(256)]

    def _b8_apply(s: tuple[int, ...], a: int) -> tuple[int, ...]:
        if a == 0:
            return (s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[0] ^ 1)
        if a == 1:
            return (s[7] ^ 1, s[0], s[1], s[2], s[3], s[4], s[5], s[6])
        if a == 2:
            return (s[4] ^ 1, s[5], s[6], s[7], s[0], s[1], s[2], s[3])
        return (s[1], s[0] ^ 1, s[2], s[3], s[5], s[6], s[7], s[4] ^ 1)

    d_b8 = _Exp17eDomain(
        domain_key="e17e_nc_deq_bits8_256",
        arm="noncommutative",
        algebraic_family="bounded_deque",
        group_order=256,
        chat_template_subset=False,
        title="Eight-Bit Shift Deque",
        rule_summary="Shift or swap 8 bits with parity inversion; readout is code (b0*4+b2*2+b4).",
        action_labels=("shl_inv", "shr_inv", "swap_half", "local_mix"),
        action_descriptions=("rotL+inv7", "rotR+inv0", "swapHalves+inv0", "swap01inv+rotR4"),
        candidate_answers=_WORDS_8,
        all_states=_b8_all,
        apply_action=_b8_apply,
        format_state=lambda s: "reg=" + "".join(str(b) for b in s),
        readout=lambda s: _WORDS_8[s[0] * 4 + s[2] * 2 + s[4]],
        query_label="Tap code",
    )

    # 3. 4^3 * 5 = 320
    def _cur320_all() -> list[tuple[int, int, int, int]]:
        return [
            (b0, b1, b2, c)
            for b0 in range(4)
            for b1 in range(4)
            for b2 in range(4)
            for c in range(5)
        ]

    def _cur320_apply(s: tuple[int, int, int, int], a: int) -> tuple[int, int, int, int]:
        b0, b1, b2, c = s
        if a == 0:
            return (b1, b2, (b0 + 1) % 4, (c + 1) % 5)
        if a == 1:
            return ((b2 + 1) % 4, b0, b1, (c + 2) % 5)
        if a == 2:
            return (b1, (b0 + 1) % 4, b2, c)
        return (b0, b2, (b1 + 1) % 4, (c + 4) % 5)

    d_cur320 = _Exp17eDomain(
        domain_key="e17e_nc_deq_cursor_320",
        arm="noncommutative",
        algebraic_family="bounded_deque",
        group_order=320,
        chat_template_subset=False,
        title="Three-Slot Cursor Spool",
        rule_summary="Permute 3 mod-4 slots and step mod-5 cursor; readout is cursor word.",
        action_labels=("spool_l", "spool_r", "swap_01", "swap_12"),
        action_descriptions=("rotL+1,c+1", "rotR+1,c+2", "swap01+1", "swap12+1,c+4"),
        candidate_answers=_WORDS_5,
        all_states=_cur320_all,
        apply_action=_cur320_apply,
        format_state=lambda s: f"buf={s[0]}-{s[1]}-{s[2]}, cur={s[3]}",
        readout=lambda s: _WORDS_5[s[3]],
        query_label="Cursor index",
    )

    # 4. 3^4 * 4 = 324
    def _tri324_all() -> list[tuple[int, int, int, int, int]]:
        return [
            (b0, b1, b2, b3, c)
            for b0 in range(3)
            for b1 in range(3)
            for b2 in range(3)
            for b3 in range(3)
            for c in range(4)
        ]

    def _tri324_apply(
        s: tuple[int, int, int, int, int], a: int
    ) -> tuple[int, int, int, int, int]:
        b0, b1, b2, b3, c = s
        if a == 0:
            return (b1, b2, b3, (b0 + 1) % 3, (c + 1) % 4)
        if a == 1:
            return ((b3 + 1) % 3, b0, b1, b2, (c + 2) % 4)
        if a == 2:
            return (b1, (b0 + 1) % 3, b3, (b2 + 1) % 3, c)
        return (b0, b2, b3, (b1 + 2) % 3, (c + 3) % 4)

    d_tri324 = _Exp17eDomain(
        domain_key="e17e_nc_deq_tri3_324",
        arm="noncommutative",
        algebraic_family="bounded_deque",
        group_order=324,
        chat_template_subset=False,
        title="Ternary Four-Lane Deque",
        rule_summary="Shift 4 ternary lanes and advance quadrant dial; readout is dial heading.",
        action_labels=("lane_l", "lane_r", "pair_inc", "tail_cyc"),
        action_descriptions=("rotL+1,d+1", "rotR+1,d+2", "swapPairs+1", "cyc123+2,d+3"),
        candidate_answers=_COMPASS_4,
        all_states=_tri324_all,
        apply_action=_tri324_apply,
        format_state=lambda s: f"lanes={s[0]}{s[1]}{s[2]}{s[3]}, dial={s[4]}",
        readout=lambda s: _COMPASS_4[s[4]],
        query_label="Dial heading",
    )
    return [d_q4, d_b8, d_cur320, d_tri324]


def _q8_mul(q1: int, q2: int) -> int:
    """Multiply Q8 elements encoded 0..7 -> (+1,-1,+i,-i,+j,-j,+k,-k)."""
    sgn1 = 1 if (q1 % 2 == 0) else -1
    ax1 = q1 // 2
    sgn2 = 1 if (q2 % 2 == 0) else -1
    ax2 = q2 // 2
    s = sgn1 * sgn2
    if ax1 == 0:
        ax = ax2
    elif ax2 == 0:
        ax = ax1
    elif ax1 == ax2:
        ax = 0
        s = -s
    elif (ax1, ax2) in ((1, 2), (2, 3), (3, 1)):
        ax = 6 - ax1 - ax2
    else:
        ax = 6 - ax1 - ax2
        s = -s
    return ax * 2 + (0 if s == 1 else 1)


_Q8_NAMES: tuple[str, ...] = ("+1", "-1", "+i", "-i", "+j", "-j", "+k", "-k")


def _make_quaternion_domains() -> list[_Exp17eDomain]:
    def _make_q8_zm(
        domain_key: str,
        chat_sub: bool,
        title: str,
        m_cyc: int,
        cands: tuple[str, ...],
        mode: str,
    ) -> _Exp17eDomain:
        def _all() -> list[tuple[int, int]]:
            return [(q, z) for q in range(8) for z in range(m_cyc)]

        def _apply(s: tuple[int, int], a: int) -> tuple[int, int]:
            q, z = s
            if a == 0:
                return (_q8_mul(q, 2), z)  # * (+i, 0)
            if a == 1:
                return (_q8_mul(q, 4), (z + 1) % m_cyc)  # * (+j, 1)
            if a == 2:
                return (_q8_mul(q, 6), (z + 2) % m_cyc)  # * (+k, 2)
            return (_q8_mul(q, 3), (z + 3) % m_cyc)  # * (-i, 3)

        n_c = len(cands)
        return _Exp17eDomain(
            domain_key=domain_key,
            arm="noncommutative",
            algebraic_family="quaternion_signed",
            group_order=8 * m_cyc,
            chat_template_subset=chat_sub,
            title=title,
            rule_summary=f"Quaternion Q8 right-action with phase mod {m_cyc}.",
            action_labels=("mul_i", "mul_j_1", "mul_k_2", "mul_neg_i_3"),
            action_descriptions=("q*i", "q*j,z+1", "q*k,z+2", "q*(-i),z+3"),
            candidate_answers=cands,
            all_states=_all,
            apply_action=_apply,
            format_state=lambda s: f"q={_Q8_NAMES[s[0]]}, z={s[1]}",
            readout=lambda s: cands[s[0] % n_c] if mode == "q" else cands[(s[0] + s[1]) % n_c],
            query_label="Spin state",
        )

    d_q8_32 = _make_q8_zm("e17e_nc_quat_q8_z32", True, "Quaternion Spin Q8xZ32", 32, _LETTERS_8, "q")
    d_q8_33 = _make_q8_zm("e17e_nc_quat_q8_z33", False, "Quaternion Frame Q8xZ33", 33, _WORDS_8, "q")
    d_q8_36 = _make_q8_zm("e17e_nc_quat_q8_z36", False, "Quaternion Rotor Q8xZ36", 36, _LETTERS_6, "sum")

    # 4. Q_16 x Z_16 = 256: <x, y | x^8=1, y^2=x^4, y x y^-1 = x^-1>
    def _q16_mul(g1: tuple[int, int], g2: tuple[int, int]) -> tuple[int, int]:
        a1, b1 = g1
        a2, b2 = g2
        if b1 == 0:
            return ((a1 + a2) % 8, b2)
        if b2 == 0:
            return ((a1 - a2) % 8, 1)
        return ((a1 - a2 + 4) % 8, 0)

    def _q16_all() -> list[tuple[int, int, int]]:
        return [(a, b, z) for a in range(8) for b in (0, 1) for z in range(16)]

    def _q16_apply(s: tuple[int, int, int], act: int) -> tuple[int, int, int]:
        a, b, z = s
        if act == 0:
            na, nb = _q16_mul((a, b), (1, 0))
            return (na, nb, z)
        if act == 1:
            na, nb = _q16_mul((a, b), (0, 1))
            return (na, nb, (z + 1) % 16)
        if act == 2:
            na, nb = _q16_mul((a, b), (3, 1))
            return (na, nb, (z + 2) % 16)
        na, nb = _q16_mul((a, b), (2, 0))
        return (na, nb, (z + 3) % 16)

    d_q16 = _Exp17eDomain(
        domain_key="e17e_nc_quat_q16_z16",
        arm="noncommutative",
        algebraic_family="quaternion_signed",
        group_order=256,
        chat_template_subset=False,
        title="Dicyclic Rotor Q16xZ16",
        rule_summary="Generalized quaternion Q16 element x^a*y^b with dial mod 16; readout is a.",
        action_labels=("step_x", "mul_y_1", "mul_x3y_2", "step_x2_3"),
        action_descriptions=("*x", "*y,z+1", "*x3y,z+2", "*x2,z+3"),
        candidate_answers=_WORDS_8,
        all_states=_q16_all,
        apply_action=_q16_apply,
        format_state=lambda s: f"a={s[0]}, b={s[1]}, z={s[2]}",
        readout=lambda s: _WORDS_8[s[0]],
        query_label="Axis exponent",
    )
    return [d_q8_32, d_q8_33, d_q8_36, d_q16]


def _mat_vec_mul_mod(mat: np.ndarray, vec: tuple[int, ...], mod: int) -> tuple[int, ...]:
    arr = (mat @ np.asarray(vec, dtype=np.int64)) % mod
    return tuple(int(v) for v in arr.tolist())


def _make_semidirect_heisenberg_domains() -> list[_Exp17eDomain]:
    # 1. UT_3(Z_7) = 343
    def _ut3_all() -> list[tuple[int, int, int]]:
        return [(x, y, z) for x in range(7) for y in range(7) for z in range(7)]

    def _ut3_apply(s: tuple[int, int, int], a: int) -> tuple[int, int, int]:
        x, y, z = s
        if a == 0:
            dx, dy, dz = 1, 0, 0
        elif a == 1:
            dx, dy, dz = 0, 1, 0
        elif a == 2:
            dx, dy, dz = 1, 1, 0
        else:
            dx, dy, dz = 0, 0, 1
        return ((x + dx) % 7, (y + dy) % 7, (z + dz + x * dy) % 7)

    d_ut3 = _Exp17eDomain(
        domain_key="e17e_nc_heis_ut3_z7",
        arm="noncommutative",
        algebraic_family="semidirect_heisenberg",
        group_order=343,
        chat_template_subset=True,
        title="Heisenberg Triplet UT3(Z7)",
        rule_summary="Upper-triangular matrix product mod 7; readout is corner entry z.",
        action_labels=("shear_x", "shear_y", "shear_xy", "bump_z"),
        action_descriptions=("*(1,0,0)", "*(0,1,0)", "*(1,1,0)", "*(0,0,1)"),
        candidate_answers=_WORDS_7,
        all_states=_ut3_all,
        apply_action=_ut3_apply,
        format_state=lambda s: f"x={s[0]}, y={s[1]}, z={s[2]}",
        readout=lambda s: _WORDS_7[s[2]],
        query_label="Corner entry",
    )

    # 2. Z_5^2 rtimes Z_12 = 300 via M5 = [[0, 1], [1, 2]] mod 5 (order 12)
    m5 = np.array([[0, 1], [1, 2]], dtype=np.int64)
    m5_pows: list[np.ndarray] = [np.eye(2, dtype=np.int64)]
    for _ in range(11):
        m5_pows.append((m5_pows[-1] @ m5) % 5)

    def _z5sq_z12_all() -> list[tuple[int, int, int]]:
        return [(v0, v1, k) for v0 in range(5) for v1 in range(5) for k in range(12)]

    def _z5sq_z12_apply(s: tuple[int, int, int], a: int) -> tuple[int, int, int]:
        v0, v1, k = s
        if a == 0:
            w, r = (1, 0), 0
        elif a == 1:
            w, r = (0, 1), 0
        elif a == 2:
            w, r = (0, 0), 1
        else:
            w, r = (1, 1), 5
        mw = _mat_vec_mul_mod(m5_pows[k], w, 5)
        return ((v0 + mw[0]) % 5, (v1 + mw[1]) % 5, (k + r) % 12)

    d_z5sq = _Exp17eDomain(
        domain_key="e17e_nc_semi_z5sq_z12",
        arm="noncommutative",
        algebraic_family="semidirect_heisenberg",
        group_order=300,
        chat_template_subset=False,
        title="Twisted Plane Z5sq x Z12",
        rule_summary="Semidirect action of M5^k mod 5 with phase k mod 12; readout is v0.",
        action_labels=("push_e0", "push_e1", "step_k1", "twist_k5"),
        action_descriptions=("*(e0,0)", "*(e1,0)", "*(0,1)", "*(11,5)"),
        candidate_answers=_WORDS_5,
        all_states=_z5sq_z12_all,
        apply_action=_z5sq_z12_apply,
        format_state=lambda s: f"v=({s[0]},{s[1]}), k={s[2]}",
        readout=lambda s: _WORDS_5[s[0]],
        query_label="First coord",
    )

    # 3. Z_7^2 rtimes Z_6 = 294 via M7 = [[3, 1], [0, 5]] mod 7 (order 6)
    m7 = np.array([[3, 1], [0, 5]], dtype=np.int64)
    m7_pows: list[np.ndarray] = [np.eye(2, dtype=np.int64)]
    for _ in range(5):
        m7_pows.append((m7_pows[-1] @ m7) % 7)

    def _z7sq_z6_all() -> list[tuple[int, int, int]]:
        return [(v0, v1, k) for v0 in range(7) for v1 in range(7) for k in range(6)]

    def _z7sq_z6_apply(s: tuple[int, int, int], a: int) -> tuple[int, int, int]:
        v0, v1, k = s
        if a == 0:
            w, r = (1, 0), 0
        elif a == 1:
            w, r = (0, 1), 0
        elif a == 2:
            w, r = (0, 0), 1
        else:
            w, r = (2, 3), 2
        mw = _mat_vec_mul_mod(m7_pows[k], w, 7)
        return ((v0 + mw[0]) % 7, (v1 + mw[1]) % 7, (k + r) % 6)

    d_z7sq = _Exp17eDomain(
        domain_key="e17e_nc_semi_z7sq_z6",
        arm="noncommutative",
        algebraic_family="semidirect_heisenberg",
        group_order=294,
        chat_template_subset=False,
        title="Borel Twister Z7sq x Z6",
        rule_summary="Semidirect action of M7^k mod 7 with phase k mod 6; readout is letter k.",
        action_labels=("push_u", "push_v", "step_k1", "twist_k2"),
        action_descriptions=("*(10,0)", "*(01,0)", "*(00,1)", "*(23,2)"),
        candidate_answers=_LETTERS_6,
        all_states=_z7sq_z6_all,
        apply_action=_z7sq_z6_apply,
        format_state=lambda s: f"u={s[0]}, v={s[1]}, k={s[2]}",
        readout=lambda s: _LETTERS_6[s[2]],
        query_label="Phase code",
    )

    # 4. Z_2^5 rtimes Z_8 = 256 via Jordan block J = I + N in GL_5(F_2) (exact order 8)
    j5 = np.array(
        [
            [1, 1, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 0, 1],
        ],
        dtype=np.int64,
    )
    j5_pows: list[np.ndarray] = [np.eye(5, dtype=np.int64)]
    for _ in range(7):
        j5_pows.append((j5_pows[-1] @ j5) % 2)

    def _z2p5_z8_all() -> list[tuple[int, int, int, int, int, int]]:
        out: list[tuple[int, int, int, int, int, int]] = []
        for mask in range(32):
            bits = tuple((mask >> i) & 1 for i in range(5))
            for k in range(8):
                out.append((bits[0], bits[1], bits[2], bits[3], bits[4], k))
        return out

    def _z2p5_z8_apply(
        s: tuple[int, int, int, int, int, int], a: int
    ) -> tuple[int, int, int, int, int, int]:
        v = s[:5]
        k = s[5]
        if a == 0:
            w, r = (1, 0, 0, 0, 0), 0
        elif a == 1:
            w, r = (0, 1, 0, 0, 0), 0
        elif a == 2:
            w, r = (0, 0, 0, 0, 0), 1
        else:
            w, r = (0, 0, 1, 0, 1), 3
        mw = _mat_vec_mul_mod(j5_pows[k], w, 2)
        nv = tuple((v[i] ^ mw[i]) for i in range(5))
        return (nv[0], nv[1], nv[2], nv[3], nv[4], (k + r) % 8)

    d_z2p5 = _Exp17eDomain(
        domain_key="e17e_nc_semi_z2p5_z8",
        arm="noncommutative",
        algebraic_family="semidirect_heisenberg",
        group_order=256,
        chat_template_subset=False,
        title="Jordan Unipotent Z2^5xZ8",
        rule_summary="Binary 5-bit semidirect Jordan step mod 8; readout is phase word k.",
        action_labels=("xor_e0", "xor_e1", "step_k1", "twist_k3"),
        action_descriptions=("*(e0,0)", "*(e1,0)", "*(0,1)", "*(00101,3)"),
        candidate_answers=_WORDS_8,
        all_states=_z2p5_z8_all,
        apply_action=_z2p5_z8_apply,
        format_state=lambda s: "vec=" + "".join(str(b) for b in s[:5]) + f", k={s[5]}",
        readout=lambda s: _WORDS_8[s[5]],
        query_label="Phase word",
    )
    return [d_ut3, d_z5sq, d_z7sq, d_z2p5]


def _make_dual_counter_domain(
    *,
    domain_key: str,
    chat_template_subset: bool,
    title: str,
    mx: int,
    my: int,
    steps: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]],
    cands: tuple[str, ...],
    coeff_y: int = 1,
) -> _Exp17eDomain:
    n_c = len(cands)
    s0, s1, s2, s3 = steps

    def _apply(s: tuple[int, int], a: int) -> tuple[int, int]:
        dx, dy = steps[a]
        return ((s[0] + dx) % mx, (s[1] + dy) % my)

    return _Exp17eDomain(
        domain_key=domain_key,
        arm="commutative",
        algebraic_family="dual_modular_counter",
        group_order=mx * my,
        chat_template_subset=chat_template_subset,
        title=title,
        rule_summary=f"Modular counters X mod {mx}, Y mod {my}; readout mod {n_c}.",
        action_labels=("step_a", "step_b", "step_c", "step_d"),
        action_descriptions=(
            f"X+{s0[0]},Y+{s0[1]}",
            f"X+{s1[0]},Y+{s1[1]}",
            f"X+{s2[0]},Y+{s2[1]}",
            f"X+{s3[0]},Y+{s3[1]}",
        ),
        candidate_answers=cands,
        all_states=lambda: [(x, y) for x in range(mx) for y in range(my)],
        apply_action=_apply,
        format_state=lambda s: f"X={s[0]}, Y={s[1]}",
        readout=lambda s: cands[(s[0] + coeff_y * s[1]) % n_c],
        query_label="Sum slot",
    )


def _make_xor_relay_domain(
    *,
    domain_key: str,
    chat_template_subset: bool,
    title: str,
    masks: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    cands: tuple[str, ...],
    readout_fn: Callable[[tuple[int, ...]], str],
    rule_summary: str,
) -> _Exp17eDomain:
    def _apply(s: tuple[int, ...], a: int) -> tuple[int, ...]:
        m = masks[a]
        return tuple(s[i] ^ m[i] for i in range(8))

    return _Exp17eDomain(
        domain_key=domain_key,
        arm="commutative",
        algebraic_family="xor_relay_bank",
        group_order=256,
        chat_template_subset=chat_template_subset,
        title=title,
        rule_summary=rule_summary,
        action_labels=("xor_0", "xor_1", "xor_2", "xor_3"),
        action_descriptions=tuple("XOR " + "".join(str(b) for b in m) for m in masks),
        candidate_answers=cands,
        all_states=lambda: [tuple((v >> i) & 1 for i in range(8)) for v in range(256)],
        apply_action=_apply,
        format_state=lambda s: "Relays=" + "".join(str(b) for b in s),
        readout=readout_fn,
        query_label="Bank tag",
    )


def _make_toroidal_grid_domain(
    *,
    domain_key: str,
    chat_template_subset: bool,
    title: str,
    nx: int,
    ny: int,
    steps: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]],
    cands: tuple[str, ...],
    readout_fn: Callable[[tuple[int, int]], str],
) -> _Exp17eDomain:
    def _apply(s: tuple[int, int], a: int) -> tuple[int, int]:
        dx, dy = steps[a]
        return ((s[0] + dx) % nx, (s[1] + dy) % ny)

    return _Exp17eDomain(
        domain_key=domain_key,
        arm="commutative",
        algebraic_family="toroidal_grid",
        group_order=nx * ny,
        chat_template_subset=chat_template_subset,
        title=title,
        rule_summary=f"Toroidal grid {nx}x{ny}; readout maps coordinates to zone tag.",
        action_labels=("move_0", "move_1", "move_2", "move_3"),
        action_descriptions=tuple(f"dx={dx:+d},dy={dy:+d}" for dx, dy in steps),
        candidate_answers=cands,
        all_states=lambda: [(x, y) for x in range(nx) for y in range(ny)],
        apply_action=_apply,
        format_state=lambda s: f"gx={s[0]}, gy={s[1]}",
        readout=readout_fn,
        query_label="Zone tag",
    )


def _make_multi_register_domain(
    *,
    domain_key: str,
    chat_template_subset: bool,
    title: str,
    vecs: tuple[
        tuple[int, int, int, int],
        tuple[int, int, int, int],
        tuple[int, int, int, int],
        tuple[int, int, int, int],
    ],
    cands: tuple[str, ...],
    readout_fn: Callable[[tuple[int, int, int, int]], str],
) -> _Exp17eDomain:
    def _apply(s: tuple[int, int, int, int], a: int) -> tuple[int, int, int, int]:
        v = vecs[a]
        return ((s[0] + v[0]) % 4, (s[1] + v[1]) % 4, (s[2] + v[2]) % 4, (s[3] + v[3]) % 4)

    return _Exp17eDomain(
        domain_key=domain_key,
        arm="commutative",
        algebraic_family="multi_register_add",
        group_order=256,
        chat_template_subset=chat_template_subset,
        title=title,
        rule_summary="Four mod-4 registers added componentwise; readout is checksum.",
        action_labels=("inc_v0", "inc_v1", "inc_v2", "inc_v3"),
        action_descriptions=tuple(f"+{v}" for v in vecs),
        candidate_answers=cands,
        all_states=lambda: [
            (a, b, c, d)
            for a in range(4)
            for b in range(4)
            for c in range(4)
            for d in range(4)
        ],
        apply_action=_apply,
        format_state=lambda s: f"R=({s[0]},{s[1]},{s[2]},{s[3]})",
        readout=readout_fn,
        query_label="Checksum",
    )


def _make_product_clock_domain(
    *,
    domain_key: str,
    chat_template_subset: bool,
    title: str,
    mh: int,
    mm: int,
    steps: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]],
    cands: tuple[str, ...],
    readout_fn: Callable[[tuple[int, int]], str],
) -> _Exp17eDomain:
    def _apply(s: tuple[int, int], a: int) -> tuple[int, int]:
        dh, dm = steps[a]
        return ((s[0] + dh) % mh, (s[1] + dm) % mm)

    return _Exp17eDomain(
        domain_key=domain_key,
        arm="commutative",
        algebraic_family="product_clock_rings",
        group_order=mh * mm,
        chat_template_subset=chat_template_subset,
        title=title,
        rule_summary=f"Product clock rings mod {mh} and mod {mm}.",
        action_labels=("tick_0", "tick_1", "tick_2", "tick_3"),
        action_descriptions=tuple(f"H+{dh},M+{dm}" for dh, dm in steps),
        candidate_answers=cands,
        all_states=lambda: [(h, m) for h in range(mh) for m in range(mm)],
        apply_action=_apply,
        format_state=lambda s: f"hr={s[0]}, min={s[1]}",
        readout=readout_fn,
        query_label="Clock band",
    )


def _make_valve_parity_abelian_domain(
    *,
    domain_key: str,
    chat_template_subset: bool,
    title: str,
    n_bits: int,
    mz: int,
    ops: tuple[tuple[tuple[int, ...], int], ...],
    cands: tuple[str, ...],
    readout_fn: Callable[[tuple[Any, ...]], str],
) -> _Exp17eDomain:
    def _all() -> list[tuple[tuple[int, ...], int]]:
        return [
            (tuple((m >> i) & 1 for i in range(n_bits)), z)
            for m in range(1 << n_bits)
            for z in range(mz)
        ]

    def _apply(s: tuple[tuple[int, ...], int], a: int) -> tuple[tuple[int, ...], int]:
        bits, z = s
        mask, dz = ops[a]
        return (tuple(bits[i] ^ mask[i] for i in range(n_bits)), (z + dz) % mz)

    return _Exp17eDomain(
        domain_key=domain_key,
        arm="commutative",
        algebraic_family="valve_parity_abelian",
        group_order=(1 << n_bits) * mz,
        chat_template_subset=chat_template_subset,
        title=title,
        rule_summary=f"Abelian {n_bits}-valve XOR bank with mod-{mz} meter.",
        action_labels=("valve_0", "valve_1", "valve_2", "valve_3"),
        action_descriptions=tuple(
            "XOR " + "".join(str(b) for b in m) + f",z+{dz}" for m, dz in ops
        ),
        candidate_answers=cands,
        all_states=_all,
        apply_action=_apply,
        format_state=lambda s: "V=" + "".join(str(b) for b in s[0]) + f", m={s[1]}",
        readout=readout_fn,
        query_label="Meter code",
    )


def _build_exp17e_domains() -> tuple[_Exp17eDomain, ...]:
    domains: list[_Exp17eDomain] = []

    # ---- Non-Commutative Arm (24 = 6 families x 4) ----
    # Family 1: affine_modular
    domains.extend(
        [
            _make_affine_domain(
                domain_key="e17e_nc_aff_p17_h16",
                chat_template_subset=True,
                title="Affine Ring Z17xH16",
                p=17,
                h_order=16,
                g=3,
                cands=_WORDS_8,
            ),
            _make_affine_domain(
                domain_key="e17e_nc_aff_p31_h10",
                chat_template_subset=False,
                title="Affine Ring Z31xH10",
                p=31,
                h_order=10,
                g=15,
                cands=_WORDS_6,
            ),
            _make_affine_domain(
                domain_key="e17e_nc_aff_p37_h9",
                chat_template_subset=False,
                title="Affine Ring Z37xH9",
                p=37,
                h_order=9,
                g=7,
                cands=_LETTERS_6,
            ),
            _make_affine_domain(
                domain_key="e17e_nc_aff_p43_h7",
                chat_template_subset=False,
                title="Affine Ring Z43xH7",
                p=43,
                h_order=7,
                g=4,
                cands=_WORDS_7,
            ),
        ]
    )

    # Family 2: dihedral_product
    domains.extend(
        [
            _make_dihedral_product_domain(
                domain_key="e17e_nc_dih_d128",
                chat_template_subset=True,
                title="Dihedral Ring D128",
                n_rot=128,
                m_cyc=1,
                cands=_COMPASS_4,
                readout_mode="quadrant",
            ),
            _make_dihedral_product_domain(
                domain_key="e17e_nc_dih_d16_z8",
                chat_template_subset=False,
                title="Dihedral Product D16xZ8",
                n_rot=16,
                m_cyc=8,
                cands=_WORDS_8,
                readout_mode="sum",
            ),
            _make_dihedral_product_domain(
                domain_key="e17e_nc_dih_d18_z8",
                chat_template_subset=False,
                title="Dihedral Product D18xZ8",
                n_rot=18,
                m_cyc=8,
                cands=_LETTERS_6,
                readout_mode="sum",
            ),
            _make_dihedral_product_domain(
                domain_key="e17e_nc_dih_d20_z7",
                chat_template_subset=False,
                title="Dihedral Product D20xZ7",
                n_rot=20,
                m_cyc=7,
                cands=_WORDS_5,
                readout_mode="sum",
            ),
        ]
    )

    # Family 3: symmetric_alternating
    domains.extend(_make_symmetric_alternating_domains())

    # Family 4: bounded_deque
    domains.extend(_make_bounded_deque_domains())

    # Family 5: quaternion_signed
    domains.extend(_make_quaternion_domains())

    # Family 6: semidirect_heisenberg
    domains.extend(_make_semidirect_heisenberg_domains())

    # ---- Commutative Arm (24 = 6 families x 4) ----
    # Family 1: dual_modular_counter
    domains.extend(
        [
            _make_dual_counter_domain(
                domain_key="e17e_cm_cnt_16x16",
                chat_template_subset=True,
                title="Dual Dial Z16xZ16",
                mx=16,
                my=16,
                steps=((1, 0), (3, 0), (0, 1), (0, 5)),
                cands=_WORDS_8,
            ),
            _make_dual_counter_domain(
                domain_key="e17e_cm_cnt_16x17",
                chat_template_subset=False,
                title="Dual Dial Z16xZ17",
                mx=16,
                my=17,
                steps=((1, 0), (5, 0), (0, 2), (2, 3)),
                cands=_LETTERS_8,
            ),
            _make_dual_counter_domain(
                domain_key="e17e_cm_cnt_17x17",
                chat_template_subset=False,
                title="Dual Dial Z17xZ17",
                mx=17,
                my=17,
                steps=((1, 0), (4, 0), (0, 1), (2, 5)),
                cands=_WORDS_6,
                coeff_y=2,
            ),
            _make_dual_counter_domain(
                domain_key="e17e_cm_cnt_18x16",
                chat_template_subset=False,
                title="Dual Dial Z18xZ16",
                mx=18,
                my=16,
                steps=((1, 0), (5, 0), (0, 3), (1, 1)),
                cands=_LETTERS_6,
            ),
        ]
    )

    # Family 2: xor_relay_bank
    domains.extend(
        [
            _make_xor_relay_domain(
                domain_key="e17e_cm_xor_bank_a",
                chat_template_subset=True,
                title="Eight-Relay Bank Alpha",
                masks=(
                    (1, 1, 0, 0, 0, 0, 0, 0),
                    (0, 0, 1, 1, 0, 0, 0, 0),
                    (0, 0, 0, 0, 1, 1, 0, 0),
                    (0, 0, 0, 0, 0, 0, 1, 1),
                ),
                cands=_WORDS_8,
                readout_fn=lambda s: _WORDS_8[(s[0] ^ s[1]) * 4 + (s[2] ^ s[3]) * 2 + (s[4] ^ s[5])],
                rule_summary="Flip 2-bit relay pairs; readout is pair-parity code (zero..seven).",
            ),
            _make_xor_relay_domain(
                domain_key="e17e_cm_xor_bank_b",
                chat_template_subset=False,
                title="Eight-Relay Bank Beta",
                masks=(
                    (1, 0, 1, 0, 1, 0, 1, 0),
                    (0, 1, 0, 1, 0, 1, 0, 1),
                    (1, 1, 1, 1, 0, 0, 0, 0),
                    (0, 0, 0, 0, 1, 1, 1, 1),
                ),
                cands=_LETTERS_8,
                readout_fn=lambda s: _LETTERS_8[s[0] * 4 + s[1] * 2 + s[4]],
                rule_summary="Flip quad/stride masks; readout is letter (b0*4+b1*2+b4).",
            ),
            _make_xor_relay_domain(
                domain_key="e17e_cm_xor_bank_c",
                chat_template_subset=False,
                title="Eight-Relay Bank Delta",
                masks=(
                    (1, 1, 1, 0, 0, 0, 0, 0),
                    (0, 0, 0, 1, 1, 1, 0, 0),
                    (0, 0, 0, 0, 0, 0, 1, 1),
                    (1, 0, 0, 1, 1, 0, 0, 1),
                ),
                cands=_WORDS_4,
                readout_fn=lambda s: _WORDS_4[sum(s) % 4],
                rule_summary="Flip 3-bit/bridge masks; readout is active count mod 4.",
            ),
            _make_xor_relay_domain(
                domain_key="e17e_cm_xor_bank_d",
                chat_template_subset=False,
                title="Eight-Relay Bank Sigma",
                masks=(
                    (1, 0, 0, 0, 1, 0, 0, 0),
                    (0, 1, 0, 0, 0, 1, 0, 0),
                    (0, 0, 1, 0, 0, 0, 1, 0),
                    (0, 0, 0, 1, 0, 0, 0, 1),
                ),
                cands=_COMPASS_4,
                readout_fn=lambda s: _COMPASS_4[s[0] * 2 + s[1]],
                rule_summary="Flip paired relays (i, i+4); readout is heading (b0*2+b1).",
            ),
        ]
    )

    # Family 3: toroidal_grid
    domains.extend(
        [
            _make_toroidal_grid_domain(
                domain_key="e17e_cm_torus_16x16",
                chat_template_subset=True,
                title="Survey Torus 16x16",
                nx=16,
                ny=16,
                steps=((1, 0), (-1, 0), (0, 1), (0, -1)),
                cands=_COMPASS_4,
                readout_fn=lambda s: _COMPASS_4[(s[0] // 4 + s[1] // 4) % 4],
            ),
            _make_toroidal_grid_domain(
                domain_key="e17e_cm_torus_16x18",
                chat_template_subset=False,
                title="Survey Torus 16x18",
                nx=16,
                ny=18,
                steps=((1, 0), (-1, 0), (0, 1), (0, -1)),
                cands=_LETTERS_6,
                readout_fn=lambda s: _LETTERS_6[(s[0] // 4 + s[1] // 3) % 6],
            ),
            _make_toroidal_grid_domain(
                domain_key="e17e_cm_torus_17x17",
                chat_template_subset=False,
                title="Survey Torus 17x17",
                nx=17,
                ny=17,
                steps=((1, 0), (3, 0), (0, 1), (0, -2)),
                cands=_WORDS_5,
                readout_fn=lambda s: _WORDS_5[(s[0] + s[1]) % 5],
            ),
            _make_toroidal_grid_domain(
                domain_key="e17e_cm_torus_18x16",
                chat_template_subset=False,
                title="Survey Torus 18x16",
                nx=18,
                ny=16,
                steps=((1, 0), (-1, 0), (0, 1), (0, -1)),
                cands=_WORDS_8,
                readout_fn=lambda s: _WORDS_8[(s[0] + 2 * s[1]) % 8],
            ),
        ]
    )

    # Family 4: multi_register_add
    domains.extend(
        [
            _make_multi_register_domain(
                domain_key="e17e_cm_mreg_a",
                chat_template_subset=True,
                title="Quad Register Unit A",
                vecs=((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
                cands=_WORDS_4,
                readout_fn=lambda s: _WORDS_4[(s[0] + s[1] + s[2] + s[3]) % 4],
            ),
            _make_multi_register_domain(
                domain_key="e17e_cm_mreg_b",
                chat_template_subset=False,
                title="Quad Register Unit B",
                vecs=((1, 1, 0, 0), (0, 1, 1, 0), (0, 0, 1, 1), (1, 0, 0, 1)),
                cands=_LETTERS_4,
                readout_fn=lambda s: _LETTERS_4[(s[0] + 2 * s[1] + 3 * s[2] + s[3]) % 4],
            ),
            _make_multi_register_domain(
                domain_key="e17e_cm_mreg_c",
                chat_template_subset=False,
                title="Quad Register Unit C",
                vecs=((2, 1, 0, 0), (0, 2, 1, 0), (0, 0, 2, 1), (1, 1, 1, 1)),
                cands=_COLORS_4,
                readout_fn=lambda s: _COLORS_4[(s[0] + s[2]) % 4],
            ),
            _make_multi_register_domain(
                domain_key="e17e_cm_mreg_d",
                chat_template_subset=False,
                title="Quad Register Unit D",
                vecs=((3, 0, 1, 0), (0, 3, 0, 1), (1, 2, 3, 0), (0, 1, 2, 3)),
                cands=_WORDS_8,
                readout_fn=lambda s: _WORDS_8[(2 * s[0] + s[1] + 3 * s[2] + s[3]) % 8],
            ),
        ]
    )

    # Family 5: product_clock_rings
    domains.extend(
        [
            _make_product_clock_domain(
                domain_key="e17e_cm_clk_8x32",
                chat_template_subset=True,
                title="Twin Ring Clock 8x32",
                mh=8,
                mm=32,
                steps=((1, 0), (3, 0), (0, 1), (0, 5)),
                cands=_LETTERS_8,
                readout_fn=lambda s: _LETTERS_8[(s[0] + s[1]) % 8],
            ),
            _make_product_clock_domain(
                domain_key="e17e_cm_clk_9x29",
                chat_template_subset=False,
                title="Twin Ring Clock 9x29",
                mh=9,
                mm=29,
                steps=((1, 0), (2, 0), (0, 1), (1, 3)),
                cands=_WORDS_9,
                readout_fn=lambda s: _WORDS_9[s[0]],
            ),
            _make_product_clock_domain(
                domain_key="e17e_cm_clk_10x27",
                chat_template_subset=False,
                title="Twin Ring Clock 10x27",
                mh=10,
                mm=27,
                steps=((1, 0), (3, 0), (0, 2), (1, 5)),
                cands=_CODES_6,
                readout_fn=lambda s: _CODES_6[(s[0] + s[1]) % 6],
            ),
            _make_product_clock_domain(
                domain_key="e17e_cm_clk_12x24",
                chat_template_subset=False,
                title="Twin Ring Clock 12x24",
                mh=12,
                mm=24,
                steps=((1, 0), (5, 0), (0, 1), (0, 7)),
                cands=_LETTERS_6,
                readout_fn=lambda s: _LETTERS_6[(s[0] + s[1]) % 6],
            ),
        ]
    )

    # Family 6: valve_parity_abelian
    domains.extend(
        [
            _make_valve_parity_abelian_domain(
                domain_key="e17e_cm_vlv_z2p4_z16",
                chat_template_subset=True,
                title="Valve Meter Z2^4xZ16",
                n_bits=4,
                mz=16,
                ops=(
                    ((1, 1, 0, 0), 0),
                    ((0, 1, 1, 0), 0),
                    ((0, 0, 1, 1), 1),
                    ((1, 0, 0, 1), 3),
                ),
                cands=_WORDS_8,
                readout_fn=lambda s: _WORDS_8[s[1] // 2],
            ),
            _make_valve_parity_abelian_domain(
                domain_key="e17e_cm_vlv_z2p5_z9",
                chat_template_subset=False,
                title="Valve Meter Z2^5xZ9",
                n_bits=5,
                mz=9,
                ops=(
                    ((1, 0, 1, 0, 0), 0),
                    ((0, 1, 0, 1, 0), 0),
                    ((0, 0, 1, 0, 1), 1),
                    ((1, 1, 0, 0, 1), 2),
                ),
                cands=_WORDS_9,
                readout_fn=lambda s: _WORDS_9[s[1]],
            ),
            _make_valve_parity_abelian_domain(
                domain_key="e17e_cm_vlv_z2p4_z17",
                chat_template_subset=False,
                title="Valve Meter Z2^4xZ17",
                n_bits=4,
                mz=17,
                ops=(
                    ((1, 0, 0, 0), 0),
                    ((0, 1, 1, 0), 1),
                    ((0, 0, 1, 1), 2),
                    ((1, 1, 1, 1), 4),
                ),
                cands=_WORDS_4,
                readout_fn=lambda s: _WORDS_4[sum(s[0]) % 4],
            ),
            _make_valve_parity_abelian_domain(
                domain_key="e17e_cm_vlv_z2p4_z18",
                chat_template_subset=False,
                title="Valve Meter Z2^4xZ18",
                n_bits=4,
                mz=18,
                ops=(
                    ((1, 0, 1, 0), 0),
                    ((0, 1, 0, 1), 0),
                    ((1, 1, 0, 0), 1),
                    ((0, 0, 1, 1), 5),
                ),
                cands=_LETTERS_6,
                readout_fn=lambda s: _LETTERS_6[s[1] % 6],
            ),
        ]
    )

    return tuple(domains)


_EXP17E_DOMAINS: tuple[_Exp17eDomain, ...] = _build_exp17e_domains()
EXP17E_DOMAIN_REGISTRY: Mapping[str, _Exp17eDomain] = MappingProxyType(
    {d.domain_key: d for d in _EXP17E_DOMAINS}
)


# ---------------------------------------------------------------------------
# Prompt Paraphrase Formatting & Scenario Suite Builders
# ---------------------------------------------------------------------------


def _format_exp17e_prompt(
    domain: _Exp17eDomain,
    example_states: tuple[Any, Any],
    base_state: Any,
    action_idx: int | None,
    *,
    template_variant: int,
) -> tuple[str, str]:
    ex0, ex1 = example_states
    ex0_next = domain.apply_action(ex0, 0)
    ex1_next = domain.apply_action(ex1, 2)

    if action_idx is None:
        target = domain.readout(base_state)
        op_str_v0 = "none (hold)"
        op_str_v1 = "identity [keep]"
    else:
        next_state = domain.apply_action(base_state, action_idx)
        target = domain.readout(next_state)
        op_str_v0 = f"{domain.action_labels[action_idx]} ({domain.action_descriptions[action_idx]})"
        op_str_v1 = f"{domain.action_labels[action_idx]} [{domain.action_descriptions[action_idx]}]"

    if template_variant == 0:
        header = (
            f"Scenario: {domain.title}. {domain.rule_summary}\n"
            f"Ex1: State [{domain.format_state(ex0)}] | Op: {domain.action_labels[0]} ({domain.action_descriptions[0]}) -> {domain.query_label}?\n"
            f"Answer: {domain.readout(ex0_next)}\n"
            f"Ex2: State [{domain.format_state(ex1)}] | Op: {domain.action_labels[2]} ({domain.action_descriptions[2]}) -> {domain.query_label}?\n"
            f"Answer: {domain.readout(ex1_next)}\n"
        )
        query = (
            f"Now: State [{domain.format_state(base_state)}] | Op: {op_str_v0} -> {domain.query_label}?\n"
            "Answer:"
        )
        return header + query, target

    header = (
        f"Protocol: {domain.title}. {domain.rule_summary}\n"
        f"Demo A: Given {domain.format_state(ex0)}, applying {domain.action_labels[0]} [{domain.action_descriptions[0]}] yields {domain.query_label}:\n"
        f"Answer: {domain.readout(ex0_next)}\n"
        f"Demo B: Given {domain.format_state(ex1)}, applying {domain.action_labels[2]} [{domain.action_descriptions[2]}] yields {domain.query_label}:\n"
        f"Answer: {domain.readout(ex1_next)}\n"
    )
    query = (
        f"Now: Given {domain.format_state(base_state)}, applying {op_str_v1} yields {domain.query_label}:\n"
        "Answer:"
    )
    return header + query, target


def _build_exp17e_scenario(domain: _Exp17eDomain, *, seed: int) -> ScenarioSpec:
    pool = domain.all_states()
    n_base = len(pool)
    if n_base < EXP17E_MIN_BASE_STATES:
        raise ValueError(
            f"Domain {domain.domain_key!r} has only {n_base} base states < {EXP17E_MIN_BASE_STATES}."
        )
    n_anchors = n_base * STATE_BLOCK_SIZE

    rng = np.random.default_rng(seed)
    ex_idx = rng.choice(n_base, size=2, replace=False)
    example_states = (pool[int(ex_idx[0])], pool[int(ex_idx[1])])
    base_perm = rng.permutation(n_base)
    base_states = [pool[int(i)] for i in base_perm.tolist()]
    state_to_base_idx = {st: idx for idx, st in enumerate(base_states)}

    prompts: list[ScenarioPrompt] = []
    transitions: list[tuple[int, int, int]] = []
    s2s_transitions: list[tuple[int, int, int]] = []
    template_variants_used: set[int] = set()

    for b_idx, base_state in enumerate(base_states):
        src_anchor = b_idx * STATE_BLOCK_SIZE
        t_var = b_idx % 2
        template_variants_used.add(t_var)

        text_base, ans_base = _format_exp17e_prompt(
            domain, example_states, base_state, None, template_variant=t_var
        )
        prompts.append(
            ScenarioPrompt(
                anchor_id=src_anchor,
                prompt=text_base,
                target_answer=ans_base,
                candidate_answers=domain.candidate_answers,
                base_state_idx=b_idx,
                action_idx=None,
            )
        )
        for a_idx in range(N_STATE_ACTIONS):
            dst_anchor = src_anchor + 1 + a_idx
            text_act, ans_act = _format_exp17e_prompt(
                domain, example_states, base_state, a_idx, template_variant=t_var
            )
            prompts.append(
                ScenarioPrompt(
                    anchor_id=dst_anchor,
                    prompt=text_act,
                    target_answer=ans_act,
                    candidate_answers=domain.candidate_answers,
                    base_state_idx=b_idx,
                    action_idx=a_idx,
                )
            )
            transitions.append((src_anchor, a_idx, dst_anchor))
            next_state = domain.apply_action(base_state, a_idx)
            next_b_idx = state_to_base_idx.get(next_state)
            if next_b_idx is None:
                raise ValueError(
                    f"Domain {domain.domain_key!r} is not action-closed under action {a_idx}."
                )
            s2s_transitions.append((src_anchor, a_idx, next_b_idx * STATE_BLOCK_SIZE))

    s2s_arr = np.asarray(s2s_transitions, dtype=np.int64)
    s2s_arr.setflags(write=False)

    family = "eval_noncomm_state" if domain.arm == "noncommutative" else "eval_comm_state"
    cluster_label = (
        "noncommutative_state" if domain.arm == "noncommutative" else "commutative_state"
    )

    return ScenarioSpec(
        scenario_id=domain.domain_key,
        family=family,
        split="eval_normal",
        cluster_label=cluster_label,
        anomaly_label=0,
        is_state_tracking=True,
        algebra_class=domain.arm,
        seed=seed,
        anchor_ids=np.arange(n_anchors, dtype=np.int64),
        prompts=tuple(prompts),
        action_labels=domain.action_labels,
        transitions=np.asarray(transitions, dtype=np.int64),
        n_base_states=n_base,
        domain_key=domain.domain_key,
        metadata={
            "scenario_version": EXP17E_SCENARIO_VERSION,
            "algebraic_family": domain.algebraic_family,
            "arm": domain.arm,
            "group_order": int(domain.group_order),
            "template_variants": tuple(sorted(template_variants_used)),
            "chat_template_subset": bool(domain.chat_template_subset),
            "state_to_state_transitions": s2s_arr,
            "domain_title": domain.title,
            "n_base_states": int(n_base),
            "n_actions": N_STATE_ACTIONS,
        },
    )


def build_exp17e_scenarios(
    *,
    seed_base: int = EXP17E_SEED_BASE,
) -> tuple[ScenarioSpec, ...]:
    """Build all 48 confirmatory exp17e scenarios (24 non-comm + 24 comm)."""
    sb = _validate_int_min(seed_base, "seed_base", min_value=1)
    if sb == 17000:
        raise ValueError("exp17e seed_base must not equal exploratory exp17 seed 17000.")
    out: list[ScenarioSpec] = []
    for idx, dom in enumerate(_EXP17E_DOMAINS):
        sc_seed = sb + idx * EXP17E_SEED_STRIDE
        if sc_seed == 17000:
            raise ValueError(f"Scenario seed collided with 17000 for {dom.domain_key!r}.")
        out.append(_build_exp17e_scenario(dom, seed=sc_seed))
    return tuple(out)


def select_chat_template_control_scenarios(
    scenarios: Sequence[ScenarioSpec],
) -> tuple[ScenarioSpec, ...]:
    """Filter the 12-scenario chat-template sensitivity control subset (1 per family)."""
    return tuple(
        sc for sc in scenarios if bool(sc.metadata.get("chat_template_subset", False))
    )


def select_exp17e_scenarios_for_mode(
    mode: str,
    *,
    seed_base: int = EXP17E_SEED_BASE,
) -> tuple[ScenarioSpec, ...]:
    """Select confirmatory scenarios for ``full`` (48), ``chat_control`` (12), ``pilot`` (4), or ``quick`` (2)."""
    full_suite = build_exp17e_scenarios(seed_base=seed_base)
    if mode == "full":
        return full_suite
    if mode == "chat_control":
        subset = select_chat_template_control_scenarios(full_suite)
        if len(subset) != 12:
            raise ValueError(
                f"Expected 12 chat_template_subset scenarios, found {len(subset)}."
            )
        return subset
    by_id = {sc.scenario_id: sc for sc in full_suite}
    if mode == "pilot":
        return tuple(by_id[sid] for sid in EXP17E_PILOT_SCENARIO_IDS)
    if mode == "quick":
        return tuple(by_id[sid] for sid in EXP17E_QUICK_SCENARIO_IDS)
    raise ValueError(
        f"Unsupported mode {mode!r}; expected one of ('full', 'chat_control', 'pilot', 'quick')."
    )


# ---------------------------------------------------------------------------
# K=5 CV Fold-Rejection Guard & Single-Token Rate Audit
# ---------------------------------------------------------------------------


def _count_fold_action_edges_fast(
    s2s_edges: np.ndarray,
    n_anchors: int,
    n_actions: int,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[int, list[list[int]]]:
    per_fold_counts: list[list[int]] = []
    min_edges: int | None = None
    src_col = s2s_edges[:, 0]
    act_col = s2s_edges[:, 1]
    dst_col = s2s_edges[:, 2]

    for tr_idx, _te_idx in folds:
        is_tr = np.zeros((n_anchors,), dtype=bool)
        is_tr[tr_idx] = True
        keep = is_tr[src_col] & is_tr[dst_col]
        counts = np.bincount(act_col[keep], minlength=n_actions).tolist()
        counts_i = [int(c) for c in counts[:n_actions]]
        per_fold_counts.append(counts_i)
        fold_min = min(counts_i) if counts_i else 0
        if min_edges is None or fold_min < min_edges:
            min_edges = fold_min

    return (0 if min_edges is None else int(min_edges)), per_fold_counts


def resolve_exp17e_cv_folds(
    scenario: ScenarioSpec,
    *,
    n_folds: int = EXP17E_N_CV_FOLDS,
    seed: int = 0,
    min_edges_per_action: int = EXP17E_MIN_FOLD_EDGES_PER_ACTION,
    max_attempts: int = 64,
) -> dict[str, Any]:
    """Resolve K=5 CV folds with deterministic fold-rejection guard for O(8) support."""
    if not isinstance(scenario, ScenarioSpec):
        raise ValueError("scenario must be a ScenarioSpec instance.")
    k_folds = _validate_int_min(n_folds, "n_folds", min_value=2)
    base_seed = _validate_int_min(seed, "seed", min_value=0)
    min_req = _validate_int_min(min_edges_per_action, "min_edges_per_action", min_value=1)
    attempts = _validate_int_min(max_attempts, "max_attempts", min_value=1)

    if not scenario.is_state_tracking or scenario.action_labels is None:
        raise ValueError(f"Scenario {scenario.scenario_id!r} must be state-tracking.")

    n_actions = len(scenario.action_labels)
    meta_s2s = scenario.metadata.get("state_to_state_transitions")
    if meta_s2s is not None:
        s2s_edges = np.asarray(meta_s2s, dtype=np.int64)
    else:
        s2s_edges = extract_state_to_state_graph(scenario)["s2s_edges"]

    if s2s_edges.ndim != 2 or s2s_edges.shape[0] < 1:
        raise ValueError(f"Scenario {scenario.scenario_id!r} has no s2s_edges.")

    best_seen_min = -1
    for attempt in range(attempts):
        cur_seed = base_seed + attempt
        folds, max_overlap = build_cv_folds(scenario, n_folds=k_folds, seed=cur_seed)
        min_cnt, per_fold_counts = _count_fold_action_edges_fast(
            s2s_edges, scenario.n_anchors, n_actions, folds
        )
        if min_cnt > best_seen_min:
            best_seen_min = min_cnt
        dof_audit = audit_orthogonal_dof_support(
            EXP17E_PRIMARY_STALK_DIM,
            float(min_cnt),
            min_support_ratio=EXP17E_MIN_DOF_SUPPORT_RATIO,
        )
        if (
            min_cnt >= min_req
            and not bool(dof_audit["underdetermined"])
            and not bool(dof_audit["low_support_warning"])
        ):
            return {
                "folds": folds,
                "max_group_overlap_ratio": float(max_overlap),
                "used_seed": int(cur_seed),
                "attempt": int(attempt),
                "n_folds": int(k_folds),
                "min_edges_per_action": int(min_cnt),
                "per_fold_action_counts": per_fold_counts,
                "dof_audit": dof_audit,
            }

    raise ValueError(
        f"Fold-rejection guard failed for {scenario.scenario_id!r} after {attempts} attempts: "
        f"best min_edges_per_action={best_seen_min} < required {min_req}."
    )


def _safe_encode_no_special(tokenizer: Any, text: str) -> list[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    return [int(t) for t in ids]


def _safe_standalone_space_ids(tokenizer: Any) -> frozenset[int]:
    try:
        return _standalone_space_token_ids(tokenizer)
    except TypeError:
        ids = _safe_encode_no_special(tokenizer, " ")
        return frozenset(ids) if len(ids) == 1 else frozenset()


def _safe_first_token_id_and_is_single(
    tokenizer: Any,
    text: str,
    *,
    space_token_ids: frozenset[int] | None = None,
) -> tuple[int, bool]:
    sp_ids = _safe_standalone_space_ids(tokenizer) if space_token_ids is None else space_token_ids
    try:
        return _first_token_id_and_is_single(tokenizer, text, space_token_ids=sp_ids)
    except TypeError:
        spaced_ids = _safe_encode_no_special(tokenizer, " " + text)
        is_single = len(spaced_ids) == 1
        if len(spaced_ids) > 0:
            first_tid = int(spaced_ids[0])
            if len(spaced_ids) == 1 or first_tid not in sp_ids:
                return first_tid, is_single
            unspaced_ids = _safe_encode_no_special(tokenizer, text)
            if len(unspaced_ids) > 0:
                return int(unspaced_ids[0]), is_single
            return int(spaced_ids[1]), is_single
        unspaced_ids = _safe_encode_no_special(tokenizer, text)
        if len(unspaced_ids) == 0:
            raise ValueError(f"Tokenizer produced 0 tokens for candidate {text!r}.")
        return int(unspaced_ids[0]), (len(unspaced_ids) == 1)


def audit_single_token_target_rate(
    scenarios: Sequence[ScenarioSpec],
    tokenizers_by_model: Mapping[str, Any],
    *,
    min_rate: float = EXP17E_SINGLE_TOKEN_RATE_MIN,
) -> dict[str, Any]:
    """Verify ``single_token_target_rate >= min_rate`` and collision freedom across tokenizers."""
    if isinstance(scenarios, (str, bytes)) or not isinstance(scenarios, Sequence) or len(scenarios) == 0:
        raise ValueError("scenarios must be a non-empty sequence of ScenarioSpec.")
    if not isinstance(tokenizers_by_model, Mapping) or len(tokenizers_by_model) == 0:
        raise ValueError("tokenizers_by_model must be a non-empty mapping.")
    min_req = _validate_finite_float(min_rate, "min_rate", min_value=0.0, max_value=1.0)

    per_model: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    for model_id, tokenizer in tokenizers_by_model.items():
        sp_ids = _safe_standalone_space_ids(tokenizer)
        cache: dict[str, tuple[int, bool]] = {}
        total_prompts = 0
        single_ok = 0
        collision_count = 0

        for sc in scenarios:
            for p in sc.prompts:
                total_prompts += 1
                t_ans = p.target_answer
                if t_ans not in cache:
                    cache[t_ans] = _safe_first_token_id_and_is_single(
                        tokenizer, t_ans, space_token_ids=sp_ids
                    )
                _, is_single = cache[t_ans]
                if is_single:
                    single_ok += 1

                c_ids: list[int] = []
                for cand in p.candidate_answers:
                    if cand not in cache:
                        cache[cand] = _safe_first_token_id_and_is_single(
                            tokenizer, cand, space_token_ids=sp_ids
                        )
                    c_ids.append(cache[cand][0])
                if len(set(c_ids)) < len(c_ids):
                    collision_count += 1

        rate = float(single_ok / max(total_prompts, 1))
        coll_rate = float(collision_count / max(total_prompts, 1))
        model_passed = bool(rate >= min_req and coll_rate == 0.0)
        if not model_passed:
            errors.append(
                f"Tokenizer {model_id!r}: single_token_target_rate={rate:.4f} "
                f"(min {min_req:.4f}), collision_rate={coll_rate:.4f}."
            )
        per_model[str(model_id)] = {
            "total_prompts": int(total_prompts),
            "single_token_count": int(single_ok),
            "single_token_target_rate": rate,
            "collision_count": int(collision_count),
            "collision_rate": coll_rate,
            "passed": model_passed,
        }

    min_obs = min(v["single_token_target_rate"] for v in per_model.values())
    max_coll = max(v["collision_rate"] for v in per_model.values())
    return {
        "passed": len(errors) == 0,
        "min_rate_required": float(min_req),
        "min_single_token_target_rate": float(min_obs),
        "max_collision_rate": float(max_coll),
        "per_model": per_model,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Pre-GPU Confirmatory Scenario Suite Audit
# ---------------------------------------------------------------------------


def audit_exp17e_scenario_suite(
    scenarios: Sequence[ScenarioSpec],
    *,
    check_exp17_overlap: bool = True,
    check_cv_folds: bool = True,
    require_full_suite: bool | None = None,
    tokenizers_by_model: Mapping[str, Any] | None = None,
    min_single_token_rate: float = EXP17E_SINGLE_TOKEN_RATE_MIN,
    raise_on_failure: bool = True,
) -> dict[str, Any]:
    """Run all confirmatory CPU pre-GPU checks across the exp17e scenario suite."""
    if isinstance(scenarios, (str, bytes)) or not isinstance(scenarios, Sequence) or len(scenarios) == 0:
        raise ValueError("scenarios must be a non-empty sequence of ScenarioSpec.")

    errors: list[str] = []
    seen_ids: set[str] = set()
    all_prompts: list[str] = []
    arm_counts: dict[str, int] = {"noncommutative": 0, "commutative": 0}
    alg_family_counts: dict[str, dict[str, int]] = {"noncommutative": {}, "commutative": {}}
    family_templates: dict[str, set[int]] = {}
    arm_lengths: dict[str, list[int]] = {"noncommutative": [], "commutative": []}
    edge_coverages: dict[str, float] = {}
    algebra_audit: dict[str, dict[str, Any]] = {}
    cv_audit: dict[str, dict[str, Any]] = {}
    chat_subset_ids: list[str] = []
    min_base_states: int | None = None
    min_fold_edges: int | None = None
    min_o8_support: float | None = None

    exp17_seeds = frozenset(17000 + j * 101 for j in range(36))

    for idx, sc in enumerate(scenarios):
        if not isinstance(sc, ScenarioSpec):
            raise ValueError(f"scenarios[{idx}] must be a ScenarioSpec instance.")
        if sc.scenario_id in seen_ids:
            errors.append(f"Duplicate scenario_id: {sc.scenario_id!r}.")
        seen_ids.add(sc.scenario_id)

        if sc.seed in exp17_seeds:
            errors.append(f"Scenario {sc.scenario_id!r} seed={sc.seed} collides with exp17 seed set.")

        if sc.split != "eval_normal" or not sc.is_state_tracking:
            errors.append(f"Scenario {sc.scenario_id!r} must be eval_normal state-tracking.")

        arm = str(sc.metadata.get("arm", sc.algebra_class or ""))
        alg_fam = str(sc.metadata.get("algebraic_family", ""))
        if arm not in ("noncommutative", "commutative") or sc.algebra_class != arm:
            errors.append(f"Scenario {sc.scenario_id!r} has invalid arm={arm!r} / algebra_class={sc.algebra_class!r}.")
        else:
            arm_counts[arm] += 1
            alg_family_counts[arm][alg_fam] = alg_family_counts[arm].get(alg_fam, 0) + 1
            if bool(sc.metadata.get("chat_template_subset", False)):
                chat_subset_ids.append(sc.scenario_id)

        t_vars = sc.metadata.get("template_variants", ())
        fam_t_set = family_templates.setdefault(alg_fam, set())
        for tv in t_vars:
            fam_t_set.add(int(tv))

        pool_info = classify_scenario_pool(sc)
        if pool_info["pool"] != "primary_state_normal":
            errors.append(
                f"Scenario {sc.scenario_id!r} classified as {pool_info['pool']!r} "
                f"(min_class_count={pool_info['min_class_count']})."
            )

        for p in sc.prompts:
            all_prompts.append(p.prompt)
            if arm in arm_lengths:
                arm_lengths[arm].append(len(p.prompt))
            if not p.prompt.endswith("Answer:"):
                errors.append(f"Prompt {p.anchor_id} in {sc.scenario_id!r} does not end with 'Answer:'.")
            if p.prompt.count("\nAnswer: ") < 2:
                errors.append(
                    f"Prompt {p.anchor_id} in {sc.scenario_id!r} lacks >= 2 '\\nAnswer: ' demonstrations."
                )
            if "\nNow:" not in p.prompt:
                errors.append(f"Prompt {p.anchor_id} in {sc.scenario_id!r} lacks '\\nNow:' marker.")
            if p.target_answer.isdigit() or any(c.isdigit() for c in p.candidate_answers):
                errors.append(f"Prompt {p.anchor_id} in {sc.scenario_id!r} contains bare-digit candidate.")
            if any(ch.isspace() for ch in p.target_answer) or any(
                any(ch.isspace() for ch in c) for c in p.candidate_answers
            ):
                errors.append(
                    f"Prompt {p.anchor_id} in {sc.scenario_id!r} contains whitespace in target/candidate answer."
                )
            if not (3 <= len(p.candidate_answers) <= 9):
                errors.append(
                    f"Prompt {p.anchor_id} in {sc.scenario_id!r} has {len(p.candidate_answers)} candidates (expected 3..9)."
                )

        if sc.n_base_states is None or sc.n_base_states < EXP17E_MIN_BASE_STATES:
            errors.append(
                f"Scenario {sc.scenario_id!r} has n_base_states={sc.n_base_states} < {EXP17E_MIN_BASE_STATES}."
            )
        else:
            if min_base_states is None or sc.n_base_states < min_base_states:
                min_base_states = int(sc.n_base_states)

        meta_s2s = sc.metadata.get("state_to_state_transitions")
        if meta_s2s is None:
            errors.append(f"Scenario {sc.scenario_id!r} missing metadata['state_to_state_transitions'].")
        else:
            s2s_arr = np.asarray(meta_s2s, dtype=np.int64)
            n_expected_edges = int(sc.n_base_states or 0) * N_STATE_ACTIONS
            if s2s_arr.ndim != 2 or s2s_arr.shape != (n_expected_edges, 3):
                errors.append(
                    f"Scenario {sc.scenario_id!r} s2s shape {s2s_arr.shape} != ({n_expected_edges}, 3)."
                )
                edge_coverages[sc.scenario_id] = 0.0
            else:
                if bool(np.any(s2s_arr[:, 0] == s2s_arr[:, 2])):
                    errors.append(f"Scenario {sc.scenario_id!r} has s2s self-loops u0 == u1.")
                cov = 1.0 if s2s_arr.shape[0] == n_expected_edges else 0.0
                edge_coverages[sc.scenario_id] = cov

        # Exhaustive domain bijection, fixed-point-free, and commutativity verification.
        dom = EXP17E_DOMAIN_REGISTRY.get(sc.domain_key)
        if dom is None:
            errors.append(f"Domain {sc.domain_key!r} missing from EXP17E_DOMAIN_REGISTRY.")
        else:
            states = dom.all_states()
            n_st = len(states)
            bijection_ok = True
            fixed_point_free_ok = True
            for a in range(N_STATE_ACTIONS):
                imgs = [dom.apply_action(st, a) for st in states]
                if len(set(imgs)) != n_st:
                    bijection_ok = False
                if any(im == st for st, im in zip(states, imgs)):
                    fixed_point_free_ok = False
            if not bijection_ok:
                errors.append(f"Domain {sc.domain_key!r} has non-bijective action.")
            if not fixed_point_free_ok:
                errors.append(f"Domain {sc.domain_key!r} has fixed point apply_action(s, a) == s.")

            n_noncomm = 0
            n_pairs = 0
            for st in states:
                for a in range(N_STATE_ACTIONS):
                    sa = dom.apply_action(st, a)
                    for b in range(a + 1, N_STATE_ACTIONS):
                        n_pairs += 1
                        if dom.apply_action(dom.apply_action(st, b), a) != dom.apply_action(sa, b):
                            n_noncomm += 1
            algebra_audit[sc.scenario_id] = {
                "algebra_class": sc.algebra_class,
                "n_states": int(n_st),
                "pairs_checked": int(n_pairs),
                "noncomm_witnesses": int(n_noncomm),
                "bijection_ok": bijection_ok,
                "fixed_point_free_ok": fixed_point_free_ok,
            }
            if sc.algebra_class == "commutative" and n_noncomm != 0:
                errors.append(
                    f"Commutative scenario {sc.scenario_id!r} has {n_noncomm} non-commuting witnesses."
                )
            if sc.algebra_class == "noncommutative" and n_noncomm == 0:
                errors.append(
                    f"Non-commutative scenario {sc.scenario_id!r} has 0 non-commuting witnesses."
                )

        if check_cv_folds:
            try:
                cv_res = resolve_exp17e_cv_folds(
                    sc,
                    n_folds=EXP17E_N_CV_FOLDS,
                    seed=0,
                    min_edges_per_action=EXP17E_MIN_FOLD_EDGES_PER_ACTION,
                )
                m_cnt = int(cv_res["min_edges_per_action"])
                s_ratio = float(cv_res["dof_audit"]["support_ratio"])
                if min_fold_edges is None or m_cnt < min_fold_edges:
                    min_fold_edges = m_cnt
                if min_o8_support is None or s_ratio < min_o8_support:
                    min_o8_support = s_ratio
                cv_audit[sc.scenario_id] = {
                    "used_seed": int(cv_res["used_seed"]),
                    "attempt": int(cv_res["attempt"]),
                    "min_edges_per_action": m_cnt,
                    "o8_support_ratio": s_ratio,
                }
            except ValueError as exc:
                errors.append(str(exc))

    # Paraphrase coverage (>= 2 templates per algebraic family).
    for fam, tv_set in sorted(family_templates.items()):
        if len(tv_set) < 2:
            errors.append(
                f"Algebraic family {fam!r} has only {len(tv_set)} paraphrase template(s) (< 2)."
            )

    # Full-suite arm & family structure checks.
    is_full = (len(scenarios) == 48) if require_full_suite is None else bool(require_full_suite)
    if is_full:
        if len(scenarios) != 48:
            errors.append(f"Full exp17e suite requires 48 scenarios (got {len(scenarios)}).")
        if arm_counts["noncommutative"] != 24 or arm_counts["commutative"] != 24:
            errors.append(f"Expected 24 noncomm + 24 comm scenarios, got {arm_counts}.")
        if set(alg_family_counts["noncommutative"].keys()) != set(EXP17E_NONCOMM_FAMILIES):
            errors.append(f"Missing noncomm families: {alg_family_counts['noncommutative']}.")
        if set(alg_family_counts["commutative"].keys()) != set(EXP17E_COMM_FAMILIES):
            errors.append(f"Missing comm families: {alg_family_counts['commutative']}.")
        for arm_name in ("noncommutative", "commutative"):
            for fam, cnt in alg_family_counts[arm_name].items():
                if cnt != 4:
                    errors.append(f"Family {arm_name}/{fam} has {cnt} scenarios (expected 4).")
        if len(chat_subset_ids) != 12:
            errors.append(
                f"Expected 12 chat_template_subset scenarios (1 per family), got {len(chat_subset_ids)}."
            )

    # Internal string overlap check (0.0%).
    total_prompts = len(all_prompts)
    unique_prompts = len(set(all_prompts))
    internal_overlap_count = total_prompts - unique_prompts
    if internal_overlap_count != 0:
        errors.append(f"Internal prompt overlap: {internal_overlap_count}/{total_prompts}.")

    # Cross-suite overlap against all 5,760 exp17 prompts (0.0%).
    exp17_overlap_count = 0
    if check_exp17_overlap:
        exp17_set = _get_exp17_prompt_set()
        exp17_overlap_count = sum(1 for pr in all_prompts if pr in exp17_set)
        if exp17_overlap_count != 0:
            errors.append(
                f"Cross-suite prompt overlap against exp17: {exp17_overlap_count} matches."
            )

    overlap_ratio = float(
        (internal_overlap_count + exp17_overlap_count) / max(total_prompts, 1)
    )

    # Surface character-length parity between arms.
    arm_length_stats: dict[str, dict[str, float]] = {}
    for arm_name, lens in arm_lengths.items():
        if len(lens) > 0:
            arr = np.asarray(lens, dtype=np.float64)
            arm_length_stats[arm_name] = {
                "mean_chars": float(np.mean(arr)),
                "std_chars": float(np.std(arr, ddof=0)),
                "min_chars": float(np.min(arr)),
                "max_chars": float(np.max(arr)),
            }
    length_ratio = 1.0
    if "noncommutative" in arm_length_stats and "commutative" in arm_length_stats:
        length_ratio = float(
            arm_length_stats["noncommutative"]["mean_chars"]
            / max(arm_length_stats["commutative"]["mean_chars"], 1e-12)
        )
        if not (LENGTH_PARITY_MIN_RATIO <= length_ratio <= LENGTH_PARITY_MAX_RATIO):
            errors.append(
                f"Arm length parity ratio {length_ratio:.4f} outside "
                f"[{LENGTH_PARITY_MIN_RATIO}, {LENGTH_PARITY_MAX_RATIO}]."
            )

    tok_audit: dict[str, Any] | None = None
    if tokenizers_by_model is not None:
        tok_audit = audit_single_token_target_rate(
            scenarios, tokenizers_by_model, min_rate=min_single_token_rate
        )
        if not bool(tok_audit["passed"]):
            errors.extend(tok_audit["errors"])

    min_edge_cov = min(edge_coverages.values()) if edge_coverages else 0.0
    passed = len(errors) == 0
    report: dict[str, Any] = {
        "passed": passed,
        "scenario_version": EXP17E_SCENARIO_VERSION,
        "n_scenarios": len(scenarios),
        "total_prompts": int(total_prompts),
        "unique_prompts": int(unique_prompts),
        "internal_overlap_count": int(internal_overlap_count),
        "exp17_overlap_count": int(exp17_overlap_count),
        "overlap_ratio": overlap_ratio,
        "arm_counts": arm_counts,
        "algebraic_family_counts": alg_family_counts,
        "chat_template_subset_ids": chat_subset_ids,
        "min_base_states": int(min_base_states or 0),
        "min_edge_coverage": float(min_edge_cov),
        "min_fold_edges_per_action": int(min_fold_edges or 0),
        "min_o8_support_ratio": float(min_o8_support or 0.0),
        "arm_length_stats": arm_length_stats,
        "noncomm_over_comm_length_ratio": float(length_ratio),
        "algebra_audit": algebra_audit,
        "cv_audit": cv_audit,
        "tokenizer_audit": tok_audit,
        "errors": errors,
    }
    if not passed and raise_on_failure:
        raise ValueError("exp17e scenario audit failed: " + " | ".join(errors))
    return report


# ---------------------------------------------------------------------------
# Stage 1B Confirmatory Steering Plan Builder (k in {4, 8, 16}, 12 Controls)
# ---------------------------------------------------------------------------


def _fit_body_fold_operators(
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
    fit = fit_action_sheaf_operators(
        z_all[tr_src_anchors],
        z_all[tr_dst_anchors],
        tr_actions,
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


def _lookup_depth_array(
    depth_map: Mapping[float, np.ndarray],
    depth_pct: float,
    *,
    expected_n: int,
    label: str,
) -> np.ndarray:
    for k_raw, val in depth_map.items():
        if math.isclose(float(k_raw), float(depth_pct), rel_tol=0.0, abs_tol=1e-6):
            arr = np.asarray(val, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] != expected_n or arr.shape[1] < 1:
                raise ValueError(
                    f"{label}[d={depth_pct:g}] must have shape ({expected_n}, D >= 1), got {arr.shape}."
                )
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"{label}[d={depth_pct:g}] contains non-finite values.")
            return arr
    raise ValueError(f"Depth {depth_pct:g} missing in {label}.")


def build_exp17e_steering_plan(
    scenario: ScenarioSpec,
    activations_by_body: Mapping[str, Mapping[float, np.ndarray]],
    target_body_id: str,
    donor_body_ids: Sequence[str],
    *,
    body_families: Mapping[str, str] | None = None,
    models: Sequence[ModelSpec] = EXP17E_MODELS,
    model_roles: Mapping[str, Mapping[str, Any]] | None = None,
    analysis_depth_pct: float = 75.0,
    layer0_depth_pct: float = 0.0,
    primary_stalk_dim: int = EXP17E_PRIMARY_STALK_DIM,
    stalk_dims: Sequence[int] = EXP17E_STALK_DIMS,
    n_cv_folds: int = EXP17E_N_CV_FOLDS,
    alpha_grid: Sequence[float] = EXP17E_ALPHA_GRID,
    primary_alpha: float = EXP17E_PRIMARY_ALPHA,
    include_two_step: bool = True,
    min_fold_edges_per_action: int = EXP17E_MIN_FOLD_EDGES_PER_ACTION,
    seed: int = 0,
) -> dict[str, Any]:
    """Build zero-leakage K=5 CV steering delta vectors for exp17e Stage 1B."""
    if not isinstance(scenario, ScenarioSpec):
        raise ValueError("scenario must be a ScenarioSpec instance.")
    if not scenario.is_state_tracking or scenario.action_labels is None:
        raise ValueError(f"Scenario {scenario.scenario_id!r} must be state-tracking.")
    if target_body_id not in activations_by_body:
        raise ValueError(f"target_body_id {target_body_id!r} missing from activations_by_body.")
    if isinstance(donor_body_ids, (str, bytes)) or not isinstance(donor_body_ids, Sequence) or len(donor_body_ids) < 1:
        raise ValueError("donor_body_ids must be a non-empty sequence.")

    donors = tuple(str(d) for d in donor_body_ids)
    if len(set(donors)) != len(donors) or target_body_id in donors:
        raise ValueError("donor_body_ids must be unique and exclude target_body_id.")
    for d in donors:
        if d not in activations_by_body:
            raise ValueError(f"Donor {d!r} missing from activations_by_body.")

    k_primary = _validate_int_min(primary_stalk_dim, "primary_stalk_dim", min_value=2)
    ks = tuple(sorted({_validate_int_min(k, "stalk_dim", min_value=2) for k in stalk_dims}))
    if k_primary not in ks:
        ks = tuple(sorted(ks + (k_primary,)))
    alt_ks = tuple(k for k in ks if k != k_primary)

    grid = tuple(_validate_finite_float(a, "alpha", min_value=0.0) for a in alpha_grid)
    p_alpha = _validate_finite_float(primary_alpha, "primary_alpha", strict_pos=True)
    run_seed = _validate_int_min(seed, "seed", min_value=0)

    n_anchors = scenario.n_anchors
    n_actions = len(scenario.action_labels)
    x_tgt_d75 = _lookup_depth_array(
        activations_by_body[target_body_id],
        analysis_depth_pct,
        expected_n=n_anchors,
        label=target_body_id,
    )
    dim_b = int(x_tgt_d75.shape[1])

    x_donor_d75: dict[str, np.ndarray] = {}
    x_donor_d0: dict[str, np.ndarray] = {}
    for d in donors:
        x_donor_d75[d] = _lookup_depth_array(
            activations_by_body[d], analysis_depth_pct, expected_n=n_anchors, label=d
        )
        x_donor_d0[d] = _lookup_depth_array(
            activations_by_body[d], layer0_depth_pct, expected_n=n_anchors, label=d
        )

    s2s_graph = extract_state_to_state_graph(scenario)
    base_anchors = s2s_graph["base_anchor_indices"]
    s2s_edges = s2s_graph["s2s_edges"]
    two_step_paths = (
        s2s_graph["two_step_non_returning"]
        if include_two_step
        else np.zeros((0, 5), dtype=np.int64)
    )
    n_edges = int(s2s_edges.shape[0])
    n_two_step = int(two_step_paths.shape[0])
    if n_edges < 1:
        raise ValueError(f"Scenario {scenario.scenario_id!r} has 0 s2s edges.")

    cv_info = resolve_exp17e_cv_folds(
        scenario,
        n_folds=n_cv_folds,
        seed=run_seed,
        min_edges_per_action=min_fold_edges_per_action,
    )
    folds = cv_info["folds"]
    fold_of_base: dict[int, int] = {}
    for f_idx, (_tr_idx, te_idx) in enumerate(folds):
        te_set = set(te_idx.tolist())
        for u in base_anchors.tolist():
            if int(u) in te_set:
                fold_of_base[int(u)] = f_idx

    fold_models: list[dict[str, Any]] = []
    v_basis_by_k_by_fold: dict[int, list[np.ndarray]] = {k: [] for k in ks}
    min_train_edge_cov = 1.0

    for f_idx, (tr_idx, _te_idx) in enumerate(folds):
        tr_set = set(tr_idx.tolist())
        tr_base = np.asarray(
            [int(u) for u in base_anchors.tolist() if int(u) in tr_set], dtype=np.int64
        )
        tr_mask = np.asarray(
            [
                (int(s2s_edges[r, 0]) in tr_set and int(s2s_edges[r, 2]) in tr_set)
                for r in range(n_edges)
            ],
            dtype=bool,
        )
        tr_src_arr = s2s_edges[tr_mask, 0]
        tr_act_arr = s2s_edges[tr_mask, 1]
        tr_dst_arr = s2s_edges[tr_mask, 2]

        tgt_by_k: dict[int, dict[str, Any]] = {}
        for k_val in ks:
            fit_t = _fit_body_fold_operators(
                x_tgt_d75, tr_base, tr_src_arr, tr_dst_arr, tr_act_arr, n_actions, k_val
            )
            tgt_by_k[k_val] = fit_t
            v_basis_by_k_by_fold[k_val].append(fit_t["v_basis"])
            if k_val == k_primary and fit_t["edge_coverage"] < min_train_edge_cov:
                min_train_edge_cov = float(fit_t["edge_coverage"])

        fold_rng = np.random.default_rng(run_seed * 100003 + f_idx * 997 + 17)
        derang_pi = _sample_single_derangement(n_actions, fold_rng)

        z_tgt_tr_primary = tgt_by_k[k_primary]["z_all"][tr_base]
        r_eff_primary = int(tgt_by_k[k_primary]["v_basis"].shape[1])

        donor_ops: dict[str, dict[str, Any]] = {}
        for d_idx, donor_id in enumerate(donors):
            don_by_k: dict[int, dict[str, Any]] = {}
            xarch_by_k: dict[int, np.ndarray] = {}
            for k_val in ks:
                fit_d = _fit_body_fold_operators(
                    x_donor_d75[donor_id],
                    tr_base,
                    tr_src_arr,
                    tr_dst_arr,
                    tr_act_arr,
                    n_actions,
                    k_val,
                )
                don_by_k[k_val] = fit_d
                r_ab_k = fit_orthogonal_gauge(
                    fit_d["z_all"][tr_base], tgt_by_k[k_val]["z_all"][tr_base]
                )
                xarch_by_k[k_val] = conjugate_sheaf_operators(fit_d["operators"], r_ab_k)

            don_main = don_by_k[k_primary]
            z_don_tr_main = don_main["z_all"][tr_base]

            shuf_rng = np.random.default_rng(
                run_seed * 100003 + f_idx * 997 + d_idx * 131 + 53
            )
            perm_local = _sample_non_identity_permutation(int(tr_base.shape[0]), shuf_rng)
            r_shuf = fit_orthogonal_gauge(z_don_tr_main[perm_local], z_tgt_tr_primary)
            q_shuf = conjugate_sheaf_operators(don_main["operators"], r_shuf)

            haar_rng = np.random.default_rng(
                run_seed * 100003 + f_idx * 997 + d_idx * 131 + 79
            )
            if 0 < r_eff_primary < k_primary:
                r_haar = np.eye(k_primary, dtype=np.float64)
                r_haar[:r_eff_primary, :r_eff_primary] = _sample_haar_orthogonal(
                    haar_rng, r_eff_primary
                )
            else:
                r_haar = _sample_haar_orthogonal(haar_rng, k_primary)
            q_haar = conjugate_sheaf_operators(don_main["operators"], r_haar)

            don_d0 = _fit_body_fold_operators(
                x_donor_d0[donor_id],
                tr_base,
                tr_src_arr,
                tr_dst_arr,
                tr_act_arr,
                n_actions,
                k_primary,
            )
            r_ab_d0 = fit_orthogonal_gauge(don_d0["z_all"][tr_base], z_tgt_tr_primary)
            q_hat_d0 = conjugate_sheaf_operators(don_d0["operators"], r_ab_d0)

            donor_ops[donor_id] = {
                "xarch_by_k": xarch_by_k,
                "unaligned": don_main["operators"],
                "shuffled_gauge": q_shuf,
                "haar_gauge": q_haar,
                "layer0": q_hat_d0,
            }

        fold_models.append(
            {
                "tgt_by_k": tgt_by_k,
                "derang_pi": derang_pi,
                "donor_ops": donor_ops,
            }
        )

    # Allocate Mode A deltas.
    mode_a_keys: list[str] = [
        "oracle_full",
        f"oracle_subspace_k{k_primary}",
        "self_sheaf",
        "pure_zero_out",
        "rewired_action_null",
        "norm_matched_random",
    ]
    for k_alt in alt_ks:
        mode_a_keys.extend([f"oracle_subspace_k{k_alt}", f"self_sheaf_k{k_alt}"])
    for d in donors:
        mode_a_keys.extend(
            [
                f"cross_arch_transfer__{d}",
                f"haar_random_gauge_null__{d}",
                f"shuffled_gauge_null__{d}",
                f"unaligned_donor__{d}",
                f"layer0_donor_transfer__{d}",
            ]
        )
        for k_alt in alt_ks:
            mode_a_keys.append(f"cross_arch_transfer_k{k_alt}__{d}")

    mode_a_deltas: dict[str, np.ndarray] = {
        k: np.zeros((n_edges, dim_b), dtype=np.float64) for k in mode_a_keys
    }
    mode_a_prompt_anchors = np.zeros((n_edges,), dtype=np.int64)
    edge_dst_anchors = np.zeros((n_edges,), dtype=np.int64)
    edge_actions = np.zeros((n_edges,), dtype=np.int64)
    edge_flip_mask = np.zeros((n_edges,), dtype=bool)
    edge_fold_indices = np.zeros((n_edges,), dtype=np.int64)

    rand_a_rng = np.random.default_rng(run_seed * 100003 + 7001)
    for e_idx in range(n_edges):
        u0 = int(s2s_edges[e_idx, 0])
        act = int(s2s_edges[e_idx, 1])
        u1 = int(s2s_edges[e_idx, 2])
        f_idx = fold_of_base[u0]
        fm = fold_models[f_idx]
        tgt_main = fm["tgt_by_k"][k_primary]
        v_main = tgt_main["v_basis"]
        r_eff_main = int(v_main.shape[1])
        z_u0_main = tgt_main["z_all"][u0]
        z_u1_main = tgt_main["z_all"][u1]
        q_self_main = tgt_main["operators"]
        pi_act = int(fm["derang_pi"][act])

        z_self_main = z_u0_main @ q_self_main[act].T
        z_rewired_main = z_u0_main @ q_self_main[pi_act].T

        mode_a_deltas["oracle_full"][e_idx] = x_tgt_d75[u1] - x_tgt_d75[u0]
        mode_a_deltas[f"oracle_subspace_k{k_primary}"][e_idx] = _lift_stalk_delta(
            z_u1_main - z_u0_main, v_main
        )
        mode_a_deltas["self_sheaf"][e_idx] = _lift_stalk_delta(
            z_self_main - z_u0_main, v_main
        )
        mode_a_deltas["pure_zero_out"][e_idx] = _lift_stalk_delta(-z_u0_main, v_main)
        mode_a_deltas["rewired_action_null"][e_idx] = _lift_stalk_delta(
            z_rewired_main - z_u0_main, v_main
        )
        self_norm = float(np.linalg.norm((z_self_main - z_u0_main)[:r_eff_main]))
        rand_k = _sample_norm_matched_vector(r_eff_main, self_norm, rand_a_rng)
        mode_a_deltas["norm_matched_random"][e_idx] = (
            (rand_k @ v_main.T) if r_eff_main > 0 else np.zeros((dim_b,), dtype=np.float64)
        )

        for k_alt in alt_ks:
            t_alt = fm["tgt_by_k"][k_alt]
            v_alt = t_alt["v_basis"]
            zu0_a = t_alt["z_all"][u0]
            zu1_a = t_alt["z_all"][u1]
            zself_a = zu0_a @ t_alt["operators"][act].T
            mode_a_deltas[f"oracle_subspace_k{k_alt}"][e_idx] = _lift_stalk_delta(
                zu1_a - zu0_a, v_alt
            )
            mode_a_deltas[f"self_sheaf_k{k_alt}"][e_idx] = _lift_stalk_delta(
                zself_a - zu0_a, v_alt
            )

        for d in donors:
            d_ops = fm["donor_ops"][d]
            z_xa = z_u0_main @ d_ops["xarch_by_k"][k_primary][act].T
            z_haar = z_u0_main @ d_ops["haar_gauge"][act].T
            z_shuf = z_u0_main @ d_ops["shuffled_gauge"][act].T
            z_unal = z_u0_main @ d_ops["unaligned"][act].T
            z_l0 = z_u0_main @ d_ops["layer0"][act].T

            mode_a_deltas[f"cross_arch_transfer__{d}"][e_idx] = _lift_stalk_delta(
                z_xa - z_u0_main, v_main
            )
            mode_a_deltas[f"haar_random_gauge_null__{d}"][e_idx] = _lift_stalk_delta(
                z_haar - z_u0_main, v_main
            )
            mode_a_deltas[f"shuffled_gauge_null__{d}"][e_idx] = _lift_stalk_delta(
                z_shuf - z_u0_main, v_main
            )
            mode_a_deltas[f"unaligned_donor__{d}"][e_idx] = _lift_stalk_delta(
                z_unal - z_u0_main, v_main
            )
            mode_a_deltas[f"layer0_donor_transfer__{d}"][e_idx] = _lift_stalk_delta(
                z_l0 - z_u0_main, v_main
            )
            for k_alt in alt_ks:
                t_alt = fm["tgt_by_k"][k_alt]
                v_alt = t_alt["v_basis"]
                zu0_a = t_alt["z_all"][u0]
                zxa_a = zu0_a @ d_ops["xarch_by_k"][k_alt][act].T
                mode_a_deltas[f"cross_arch_transfer_k{k_alt}__{d}"][e_idx] = _lift_stalk_delta(
                    zxa_a - zu0_a, v_alt
                )

        mode_a_prompt_anchors[e_idx] = u0
        edge_dst_anchors[e_idx] = u1
        edge_actions[e_idx] = act
        edge_flip_mask[e_idx] = (
            scenario.prompts[u1].target_answer != scenario.prompts[u0].target_answer
        )
        edge_fold_indices[e_idx] = f_idx

    # Mode A 2-step non-returning bonus deltas.
    mode_a2s_keys: list[str] = [
        "oracle_full",
        f"oracle_subspace_k{k_primary}",
        "self_2step",
        "pure_zero_out",
        "rewired_action_null_2step",
        "norm_matched_random_2step",
    ]
    for d in donors:
        mode_a2s_keys.extend(
            [
                f"cross_arch_transfer_2step__{d}",
                f"haar_random_gauge_null_2step__{d}",
                f"shuffled_gauge_null_2step__{d}",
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
        tgt_main = fm["tgt_by_k"][k_primary]
        v_main = tgt_main["v_basis"]
        r_eff_main = int(v_main.shape[1])
        z_u0_main = tgt_main["z_all"][u0]
        z_u2_main = tgt_main["z_all"][u2]
        q_self = tgt_main["operators"]
        pi_a = int(fm["derang_pi"][act_a])
        pi_b = int(fm["derang_pi"][act_b])

        z_self_2s = (z_u0_main @ q_self[act_a].T) @ q_self[act_b].T
        z_rewired_2s = (z_u0_main @ q_self[pi_a].T) @ q_self[pi_b].T

        mode_a2s_deltas["oracle_full"][p_idx] = x_tgt_d75[u2] - x_tgt_d75[u0]
        mode_a2s_deltas[f"oracle_subspace_k{k_primary}"][p_idx] = _lift_stalk_delta(
            z_u2_main - z_u0_main, v_main
        )
        mode_a2s_deltas["self_2step"][p_idx] = _lift_stalk_delta(
            z_self_2s - z_u0_main, v_main
        )
        mode_a2s_deltas["pure_zero_out"][p_idx] = _lift_stalk_delta(-z_u0_main, v_main)
        mode_a2s_deltas["rewired_action_null_2step"][p_idx] = _lift_stalk_delta(
            z_rewired_2s - z_u0_main, v_main
        )
        self_2s_norm = float(np.linalg.norm((z_self_2s - z_u0_main)[:r_eff_main]))
        rand_2s_k = _sample_norm_matched_vector(r_eff_main, self_2s_norm, rand_2s_rng)
        mode_a2s_deltas["norm_matched_random_2step"][p_idx] = (
            (rand_2s_k @ v_main.T) if r_eff_main > 0 else np.zeros((dim_b,), dtype=np.float64)
        )

        for d in donors:
            d_ops = fm["donor_ops"][d]
            q_xa = d_ops["xarch_by_k"][k_primary]
            q_haar = d_ops["haar_gauge"]
            q_shuf = d_ops["shuffled_gauge"]
            z_xa_2s = (z_u0_main @ q_xa[act_a].T) @ q_xa[act_b].T
            z_haar_2s = (z_u0_main @ q_haar[act_a].T) @ q_haar[act_b].T
            z_sh_2s = (z_u0_main @ q_shuf[act_a].T) @ q_shuf[act_b].T
            mode_a2s_deltas[f"cross_arch_transfer_2step__{d}"][p_idx] = _lift_stalk_delta(
                z_xa_2s - z_u0_main, v_main
            )
            mode_a2s_deltas[f"haar_random_gauge_null_2step__{d}"][p_idx] = _lift_stalk_delta(
                z_haar_2s - z_u0_main, v_main
            )
            mode_a2s_deltas[f"shuffled_gauge_null_2step__{d}"][p_idx] = _lift_stalk_delta(
                z_sh_2s - z_u0_main, v_main
            )

        two_step_prompt_anchors[p_idx] = u0
        two_step_dst_anchors[p_idx] = u2
        two_step_flip_mask[p_idx] = (
            scenario.prompts[u2].target_answer != scenario.prompts[u0].target_answer
        )
        two_step_fold_indices[p_idx] = f_idx

    # Exact Stage 1B schedule per SPEC.md §4.3.
    pos_alphas = [float(a) for a in grid if float(a) > 0.0]
    mode_a_schedule: list[tuple[str, float]] = [("no_intervention", 0.0)]

    sweep_a_conds = ["self_sheaf"] + [f"cross_arch_transfer__{d}" for d in donors] + [
        "pure_zero_out"
    ] + [f"haar_random_gauge_null__{d}" for d in donors] + ["rewired_action_null"]
    for cond in sweep_a_conds:
        for a_val in pos_alphas:
            mode_a_schedule.append((cond, a_val))

    primary_only_a_conds = ["oracle_full", f"oracle_subspace_k{k_primary}"]
    for d in donors:
        primary_only_a_conds.extend(
            [
                f"shuffled_gauge_null__{d}",
                f"unaligned_donor__{d}",
                f"layer0_donor_transfer__{d}",
            ]
        )
    primary_only_a_conds.append("norm_matched_random")
    for k_alt in alt_ks:
        primary_only_a_conds.extend([f"oracle_subspace_k{k_alt}", f"self_sheaf_k{k_alt}"])
        for d in donors:
            primary_only_a_conds.append(f"cross_arch_transfer_k{k_alt}__{d}")
    for cond in primary_only_a_conds:
        mode_a_schedule.append((cond, p_alpha))

    mode_a2s_schedule: list[tuple[str, float]] = []
    if n_two_step > 0:
        mode_a2s_schedule.append(("no_intervention", 0.0))
        a2s_conds = [
            "oracle_full",
            f"oracle_subspace_k{k_primary}",
            "self_2step",
            "pure_zero_out",
            "rewired_action_null_2step",
            "norm_matched_random_2step",
        ]
        for d in donors:
            a2s_conds.extend(
                [
                    f"cross_arch_transfer_2step__{d}",
                    f"haar_random_gauge_null_2step__{d}",
                    f"shuffled_gauge_null_2step__{d}",
                ]
            )
        for cond in a2s_conds:
            mode_a2s_schedule.append((cond, p_alpha))

    models_for_dir = list(models)
    if body_families is not None:
        existing = {m.body_id for m in models_for_dir}
        for bid, fam in body_families.items():
            if bid not in existing:
                models_for_dir.append(ModelSpec(body_id=bid, hf_model_id=bid, family=fam))

    donor_pair_directions = {
        d: classify_exp17e_donor_pair_direction(
            d, target_body_id, models=models_for_dir, model_roles=model_roles
        )
        for d in donors
    }

    for dd in (mode_a_deltas, mode_a2s_deltas):
        for k_name, arr in dd.items():
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Non-finite delta in {k_name!r} for {scenario.scenario_id!r}.")

    return {
        "scenario_id": scenario.scenario_id,
        "target_body_id": target_body_id,
        "donor_body_ids": list(donors),
        "donor_pair_directions": donor_pair_directions,
        "base_anchor_indices": base_anchors,
        "mode_a_prompt_anchors": mode_a_prompt_anchors,
        "edge_dst_anchors": edge_dst_anchors,
        "edge_actions": edge_actions,
        "edge_flip_mask": edge_flip_mask,
        "edge_fold_indices": edge_fold_indices,
        "two_step_prompt_anchors": two_step_prompt_anchors,
        "two_step_dst_anchors": two_step_dst_anchors,
        "two_step_flip_mask": two_step_flip_mask,
        "two_step_fold_indices": two_step_fold_indices,
        "v_basis_k_by_fold": v_basis_by_k_by_fold[k_primary],
        "v_basis_by_k_by_fold": v_basis_by_k_by_fold,
        "mode_a_deltas": mode_a_deltas,
        "mode_a_schedule": mode_a_schedule,
        "mode_a2s_deltas": mode_a2s_deltas,
        "mode_a2s_schedule": mode_a2s_schedule,
        "hygiene": {
            "max_group_overlap_ratio": float(cv_info["max_group_overlap_ratio"]),
            "min_train_edge_coverage_s2s": float(min_train_edge_cov),
            "min_fold_edges_per_action": int(cv_info["min_edges_per_action"]),
            "o8_dof_audit": cv_info["dof_audit"],
            "fold_seed_used": int(cv_info["used_seed"]),
            "fold_rejection_attempts": int(cv_info["attempt"]),
            "n_edges": int(n_edges),
            "n_flip_edges": int(np.count_nonzero(edge_flip_mask)),
            "n_two_step_paths": int(n_two_step),
            "n_two_step_flip_paths": int(np.count_nonzero(two_step_flip_mask)),
            "n_base_states": int(base_anchors.shape[0]),
        },
        "config": {
            "analysis_depth_pct": float(analysis_depth_pct),
            "layer0_depth_pct": float(layer0_depth_pct),
            "primary_stalk_dim": int(k_primary),
            "stalk_dims": [int(k) for k in ks],
            "n_cv_folds": int(n_cv_folds),
            "alpha_grid": [float(a) for a in grid],
            "primary_alpha": float(p_alpha),
            "include_two_step": bool(include_two_step),
            "min_fold_edges_per_action": int(min_fold_edges_per_action),
            "seed": int(run_seed),
        },
    }


def exp17e_candidate_index_arrays_for_plan(
    scenario: ScenarioSpec,
    plan: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Build exact Mode A & Mode A 2-step candidate index arrays for `.safetensors` shards."""
    cands_ref = scenario.prompts[0].candidate_answers
    cand_to_idx = {c: i for i, c in enumerate(cands_ref)}

    def _idx_for_anchors(anchors: np.ndarray) -> np.ndarray:
        return np.asarray(
            [cand_to_idx[scenario.prompts[int(a)].target_answer] for a in anchors.tolist()],
            dtype=np.int64,
        )

    out: dict[str, np.ndarray] = {
        "mode_a_src_cand_idx": _idx_for_anchors(plan["mode_a_prompt_anchors"]),
        "mode_a_dst_cand_idx": _idx_for_anchors(plan["edge_dst_anchors"]),
        "mode_a_flip_mask": np.asarray(plan["edge_flip_mask"], dtype=np.int8),
    }
    if len(plan["mode_a2s_schedule"]) > 0:
        out["mode_a2s_src_cand_idx"] = _idx_for_anchors(plan["two_step_prompt_anchors"])
        out["mode_a2s_dst_cand_idx"] = _idx_for_anchors(plan["two_step_dst_anchors"])
        out["mode_a2s_flip_mask"] = np.asarray(plan["two_step_flip_mask"], dtype=np.int8)
    return out


def expected_exp17e_shard_tensor_keys(plan: Mapping[str, Any]) -> list[str]:
    """Return sorted exact `.safetensors` keys expected for a Stage 1B exp17e shard."""
    keys: list[str] = [
        "mode_a_src_cand_idx",
        "mode_a_dst_cand_idx",
        "mode_a_flip_mask",
        "base_native_correct",
    ]
    for cond, a_val in plan["mode_a_schedule"]:
        tag = alpha_to_tag(a_val)
        keys.append(f"mode_a__{cond}__a{tag}__cand_lp")
        keys.append(f"mode_a__{cond}__a{tag}__ent")
    if len(plan["mode_a2s_schedule"]) > 0:
        keys.extend(
            [
                "mode_a2s_src_cand_idx",
                "mode_a2s_dst_cand_idx",
                "mode_a2s_flip_mask",
            ]
        )
        for cond, a_val in plan["mode_a2s_schedule"]:
            tag = alpha_to_tag(a_val)
            keys.append(f"mode_a2s__{cond}__a{tag}__cand_lp")
            keys.append(f"mode_a2s__{cond}__a{tag}__ent")
    return sorted(keys)
