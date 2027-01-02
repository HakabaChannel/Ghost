"""Stage 1 of exp17d: Active Cross-Architecture Orthogonal Sheaf Steering Runner.

Executes causal activation steering interventions (Mode A 1-step, Mode A 2-step
bonus, and Mode B live action-prompt repair) across heterogeneous LLMs
(Transformers + Mamba SSM) using frozen ``exp17`` activation shards to construct
leakage-free CV steering vectors, then writes atomic ``.safetensors`` + ``.json``
steering shards with strict ``config_signature`` verification and ``--resume``.

Supports:
- Real Hugging Face causal LMs on GPU/CPU with tail-forward acceleration
  (``layers[L_idx:] -> norm -> lm_head``), automatic runtime bit-exactness
  verification at ``delta_h = 0``, and automatic fallback to full-model forward
  pre-hooks when needed.
- Pure-NumPy deterministic ``--mock-models`` mode (ZERO top-level ``torch`` or
  ``transformers`` imports) for fast local CPU verification, contract tests, and
  adversarial realism checks.

ZERO bare ``assert`` statements and ZERO ``pickle`` imports.

Usage:
    python experiments/exp17d_sheaf_steer_run.py --mode quick --mock-models --output-dir /tmp/exp17d_quick_smoke
    python experiments/exp17d_sheaf_steer_run.py --mode pilot --exp17-activations-dir artifacts/exp17_llm_microscope/activations --device auto --bf16 --resume --output-dir /tmp/exp17d_pilot
"""

from __future__ import annotations

import argparse
import gc
import inspect
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.exp17_llm_extract import (
    DEFAULT_MODELS,
    ModelSpec,
    _first_token_id_and_is_single,
    _resolve_torch_device_and_dtype,
    _standalone_space_token_ids,
    _target_vocab_match_ids,
    depth_label,
    depth_tensor_key,
    parse_models_arg,
    resolve_depth_layer_indices,
    select_last_nonpad_positions,
    validate_output_dir,
)
from ghost.core.sheaf import conjugate_sheaf_operators, fit_action_sheaf_operators
from ghost.probe.io import (
    EXP17_BUNDLE_SCHEMA_VERSION,
    EXP17_PREPROCESS_VERSION,
    EXP17_SCENARIO_VERSION,
    compute_exp17_config_signature,
    load_activation_bundle,
    load_json_strict,
    save_activation_bundle,
    save_json_atomic,
)
from ghost.probe.projection import build_cv_folds, classify_scenario_pool
from ghost.probe.scenarios import (
    ScenarioSpec,
    audit_scenario_suite,
    build_exp17_scenarios,
)
from ghost.probe.sheaf_steer import (
    SHEAF_STEER_ANALYSIS_VERSION,
    SHEAF_STEER_MANIFEST_SCHEMA_VERSION,
    SHEAF_STEER_SHARD_SCHEMA_VERSION,
    SheafSteerConfig,
    alpha_to_tag,
    build_scenario_steering_plan,
)
from ghost.probe.sheaf_transfer import extract_state_to_state_graph

PILOT_SCENARIO_IDS: tuple[str, ...] = (
    "eval_noncomm_affine_mod9",
    "fit_noncomm_perm5_slots",
    "fit_noncomm_dihedral_compass",
    "eval_comm_clock_rings",
)

# Two full-N=160 primary_state_normal scenarios (one non-commutative, one commutative)
# guaranteeing min_train_edge_coverage_s2s == 1.0 and 0% overlap in < 2s on mock CPU.
QUICK_SCENARIO_IDS: tuple[str, ...] = (
    "eval_noncomm_affine_mod9",
    "eval_comm_clock_rings",
)


# ---------------------------------------------------------------------------
# Scenario Selection, Config Signature, & exp17 Shard Loader
# ---------------------------------------------------------------------------


def select_steer_scenarios_for_mode(
    mode: str,
    *,
    seed: int = 17000,
) -> tuple[ScenarioSpec, ...]:
    """Select deterministic ``primary_state_normal`` scenarios for ``full``, ``pilot``, or ``quick``."""
    full_suite = build_exp17_scenarios(n_anchors=160, quick=False, seed=seed)
    primary = tuple(
        sc
        for sc in full_suite
        if classify_scenario_pool(sc)["pool"] == "primary_state_normal"
    )
    if len(primary) == 0:
        raise ValueError("No primary_state_normal scenarios found in exp17 suite.")

    if mode == "full":
        return primary

    by_id = {sc.scenario_id: sc for sc in primary}
    if mode == "pilot":
        missing = [sid for sid in PILOT_SCENARIO_IDS if sid not in by_id]
        if missing:
            raise ValueError(f"Pilot scenario IDs missing from primary pool: {missing}.")
        return tuple(by_id[sid] for sid in PILOT_SCENARIO_IDS)
    if mode == "quick":
        missing = [sid for sid in QUICK_SCENARIO_IDS if sid not in by_id]
        if missing:
            raise ValueError(f"Quick scenario IDs missing from primary pool: {missing}.")
        return tuple(by_id[sid] for sid in QUICK_SCENARIO_IDS)

    raise ValueError(
        f"Unsupported mode {mode!r}; expected one of ('full', 'pilot', 'quick')."
    )


def compute_steer_config_signature(
    *,
    models: Sequence[ModelSpec],
    scenarios: Sequence[ScenarioSpec],
    config: SheafSteerConfig,
    mode: str,
    seed: int,
    mock_models: bool,
    bf16: bool,
    force_full_hook: bool,
    exp17_config_signature: str,
    include_followup_controls: bool = True,
) -> str:
    """Compute a deterministic SHA-256 signature for Stage 1 steering shard caching."""
    return compute_exp17_config_signature(
        model_ids=[m.body_id for m in models],
        depth_pcts=[float(config.layer0_depth_pct), float(config.analysis_depth_pct)],
        n_scenarios=len(scenarios),
        n_anchors=scenarios[0].n_anchors,
        seed=int(seed),
        stalk_dim=int(config.stalk_dim),
        scenario_version=EXP17_SCENARIO_VERSION,
        bundle_schema_version=EXP17_BUNDLE_SCHEMA_VERSION,
        preprocess_version=EXP17_PREPROCESS_VERSION,
        extra={
            "steer_shard_schema": SHEAF_STEER_SHARD_SCHEMA_VERSION,
            "steer_manifest_schema": SHEAF_STEER_MANIFEST_SCHEMA_VERSION,
            "steer_analysis_version": SHEAF_STEER_ANALYSIS_VERSION,
            "mode": str(mode),
            "models": [m.to_dict() for m in models],
            "scenario_ids": [sc.scenario_id for sc in scenarios],
            "stalk_dim": int(config.stalk_dim),
            "alt_stalk_dim": int(config.alt_stalk_dim),
            "n_cv_folds": int(config.n_cv_folds),
            "alpha_grid": [round(float(a), 6) for a in config.alpha_grid],
            "primary_alpha": round(float(config.primary_alpha), 6),
            "include_two_step": bool(config.include_two_step),
            "mock_models": bool(mock_models),
            "bf16": bool(bf16),
            "force_full_hook": bool(force_full_hook),
            "exp17_config_signature": str(exp17_config_signature),
            "include_followup_controls": bool(include_followup_controls),
            "steer_runner_alignment": "auto_shard_layer_align_v3_followup",
        },
    )


def _sample_haar_orthogonal_local(rng: np.random.Generator, dim: int) -> np.ndarray:
    """Sample a Haar-uniform orthogonal matrix in O(dim) via QR with positive R diagonal."""
    if dim <= 0:
        return np.zeros((0, 0), dtype=np.float64)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    signs = np.where(np.diag(r) < 0.0, -1.0, 1.0)
    return (q * signs[None, :]).astype(np.float64, copy=False)


def _fit_train_svd_right_basis_local(
    x_train_centered: np.ndarray,
    stalk_dim: int,
) -> np.ndarray:
    """Deterministic sign-fixed economy SVD right singular vectors on train fold only."""
    dim = int(x_train_centered.shape[1])
    scale = float(np.max(np.abs(x_train_centered)))
    if not math.isfinite(scale) or scale <= 1e-15:
        return np.zeros((dim, 0), dtype=np.float64)
    _, _, vt = np.linalg.svd(x_train_centered / scale, full_matrices=False)
    r_eff = min(int(stalk_dim), int(vt.shape[0]))
    vt_r = vt[:r_eff].copy()
    max_cols = np.argmax(np.abs(vt_r), axis=1)
    pivots = vt_r[np.arange(r_eff), max_cols]
    signs = np.where(pivots < 0.0, -1.0, 1.0)
    vt_r *= signs[:, None]
    return vt_r.T.astype(np.float64, copy=False)


def _project_to_stalk_coords_local(
    x_centered: np.ndarray,
    v_basis: np.ndarray,
    stalk_dim: int,
) -> np.ndarray:
    out = np.zeros((x_centered.shape[0], stalk_dim), dtype=np.float64)
    r_eff = int(v_basis.shape[1])
    if r_eff > 0:
        out[:, :r_eff] = x_centered @ v_basis
    return out


def _lift_stalk_delta_local(
    delta_z: np.ndarray,
    v_basis: np.ndarray,
) -> np.ndarray:
    dim = int(v_basis.shape[0])
    r_eff = int(v_basis.shape[1])
    if r_eff == 0:
        return np.zeros((dim,), dtype=np.float64)
    return (delta_z[:r_eff] @ v_basis.T).astype(np.float64, copy=False)


def augment_steering_plan_with_followup_controls(
    plan: dict[str, Any],
    scenario: ScenarioSpec,
    activations_by_body: Mapping[str, Mapping[float, np.ndarray]],
    target_body_id: str,
    donor_body_ids: Sequence[str],
    *,
    config: SheafSteerConfig,
    seed: int,
) -> dict[str, Any]:
    """Augment a steering plan with ``pure_zero_out`` and ``haar_random_gauge_null`` controls.

    Recomputes per-fold SVD bases, stalk coordinates, ``mean_shift``, and donor
    action operators strictly from train folds without modifying ``sheaf_steer.py``.
    """
    if scenario.action_labels is None:
        raise ValueError(f"Scenario {scenario.scenario_id!r} missing action_labels.")

    k_main = int(config.stalk_dim)
    d_an = float(config.analysis_depth_pct)
    n_actions = len(scenario.action_labels)
    donors = tuple(str(d) for d in donor_body_ids)

    x_tgt = np.asarray(activations_by_body[target_body_id][d_an], dtype=np.float64)
    dim_b = int(x_tgt.shape[1])
    x_donors = {
        d: np.asarray(activations_by_body[d][d_an], dtype=np.float64) for d in donors
    }

    s2s_graph = extract_state_to_state_graph(scenario)
    base_anchors = s2s_graph["base_anchor_indices"]
    s2s_edges = s2s_graph["s2s_edges"]
    two_step_paths = (
        s2s_graph["two_step_non_returning"]
        if config.include_two_step
        else np.zeros((0, 5), dtype=np.int64)
    )
    n_edges = int(s2s_edges.shape[0])
    n_two_step = int(two_step_paths.shape[0])

    folds, _ = build_cv_folds(scenario, n_folds=int(config.n_cv_folds), seed=int(seed))
    fold_of_base: dict[int, int] = {}
    for f_idx, (_tr_idx, te_idx) in enumerate(folds):
        te_set = set(te_idx.tolist())
        for u in base_anchors.tolist():
            if int(u) in te_set:
                fold_of_base[int(u)] = f_idx

    fold_data: list[dict[str, Any]] = []
    for f_idx, (tr_idx, _te_idx) in enumerate(folds):
        tr_set = set(tr_idx.tolist())
        tr_base = np.asarray(
            [int(u) for u in base_anchors.tolist() if int(u) in tr_set],
            dtype=np.int64,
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

        mu_tr = np.mean(x_tgt[tr_base], axis=0, keepdims=True)
        v_main = _fit_train_svd_right_basis_local(x_tgt[tr_base] - mu_tr, k_main)
        z_tgt_all = _project_to_stalk_coords_local(x_tgt - mu_tr, v_main, k_main)
        r_eff_main = int(v_main.shape[1])

        mu_act_tr = np.zeros((n_actions, dim_b), dtype=np.float64)
        for a_idx in range(n_actions):
            act_anchors = tr_base + 1 + a_idx
            mu_act_tr[a_idx] = np.mean(x_tgt[act_anchors], axis=0)

        q_haar_by_donor: dict[str, np.ndarray] = {}
        for d_idx, donor_id in enumerate(donors):
            x_d = x_donors[donor_id]
            mu_d = np.mean(x_d[tr_base], axis=0, keepdims=True)
            v_d = _fit_train_svd_right_basis_local(x_d[tr_base] - mu_d, k_main)
            z_d_all = _project_to_stalk_coords_local(x_d - mu_d, v_d, k_main)
            fit_d = fit_action_sheaf_operators(
                z_d_all[tr_src_arr],
                z_d_all[tr_dst_arr],
                tr_act_arr,
                n_actions,
                action_center=False,
            )
            haar_rng = np.random.default_rng(
                int(seed) * 100003 + f_idx * 997 + d_idx * 131 + 79
            )
            if 0 < r_eff_main < k_main:
                r_haar = np.eye(k_main, dtype=np.float64)
                r_haar[:r_eff_main, :r_eff_main] = _sample_haar_orthogonal_local(
                    haar_rng, r_eff_main
                )
            else:
                r_haar = _sample_haar_orthogonal_local(haar_rng, k_main)
            q_haar_by_donor[donor_id] = conjugate_sheaf_operators(
                fit_d["operators"], r_haar
            )

        fold_data.append(
            {
                "mu_tr": mu_tr[0],
                "v_main": v_main,
                "z_tgt_all": z_tgt_all,
                "mu_act_tr": mu_act_tr,
                "q_haar_by_donor": q_haar_by_donor,
            }
        )

    mode_a_deltas = dict(plan["mode_a_deltas"])
    mode_a2s_deltas = dict(plan["mode_a2s_deltas"])
    mode_b_deltas = dict(plan["mode_b_deltas"])

    mode_a_deltas["pure_zero_out"] = np.zeros((n_edges, dim_b), dtype=np.float64)
    for donor_id in donors:
        mode_a_deltas[f"haar_random_gauge_null__{donor_id}"] = np.zeros(
            (n_edges, dim_b), dtype=np.float64
        )
        mode_b_deltas[f"haar_random_gauge_null_repair__{donor_id}"] = np.zeros(
            (n_edges, dim_b), dtype=np.float64
        )

    for e_idx in range(n_edges):
        u0 = int(s2s_edges[e_idx, 0])
        act = int(s2s_edges[e_idx, 1])
        act_anchor = u0 + 1 + act
        f_idx = fold_of_base[u0]
        fd = fold_data[f_idx]
        v_main = fd["v_main"]
        z_u0_main = fd["z_tgt_all"][u0]

        mode_a_deltas["pure_zero_out"][e_idx] = _lift_stalk_delta_local(
            -z_u0_main, v_main
        )

        mu_act_a = fd["mu_act_tr"][act]
        mean_shift = fd["mu_tr"] - mu_act_a
        z_act_centered = _project_to_stalk_coords_local(
            (x_tgt[act_anchor] - mu_act_a)[None, :], v_main, k_main
        )[0]

        for donor_id in donors:
            q_haar = fd["q_haar_by_donor"][donor_id]
            z_haar = z_u0_main @ q_haar[act].T
            mode_a_deltas[f"haar_random_gauge_null__{donor_id}"][
                e_idx
            ] = _lift_stalk_delta_local(z_haar - z_u0_main, v_main)
            mode_b_deltas[f"haar_random_gauge_null_repair__{donor_id}"][
                e_idx
            ] = mean_shift + _lift_stalk_delta_local(z_haar - z_act_centered, v_main)

    if n_two_step > 0 and len(plan["mode_a2s_schedule"]) > 0:
        mode_a2s_deltas["pure_zero_out"] = np.zeros((n_two_step, dim_b), dtype=np.float64)
        for donor_id in donors:
            mode_a2s_deltas[f"haar_random_gauge_null_2step__{donor_id}"] = np.zeros(
                (n_two_step, dim_b), dtype=np.float64
            )
        for p_idx in range(n_two_step):
            u0 = int(two_step_paths[p_idx, 0])
            act_a = int(two_step_paths[p_idx, 1])
            act_b = int(two_step_paths[p_idx, 3])
            f_idx = fold_of_base[u0]
            fd = fold_data[f_idx]
            v_main = fd["v_main"]
            z_u0_main = fd["z_tgt_all"][u0]

            mode_a2s_deltas["pure_zero_out"][p_idx] = _lift_stalk_delta_local(
                -z_u0_main, v_main
            )
            for donor_id in donors:
                q_haar = fd["q_haar_by_donor"][donor_id]
                z_haar_2s = (z_u0_main @ q_haar[act_a].T) @ q_haar[act_b].T
                mode_a2s_deltas[f"haar_random_gauge_null_2step__{donor_id}"][
                    p_idx
                ] = _lift_stalk_delta_local(z_haar_2s - z_u0_main, v_main)

    p_alpha = float(config.primary_alpha)
    mode_a_schedule = list(plan["mode_a_schedule"])
    for cond in ["pure_zero_out"] + [f"haar_random_gauge_null__{d}" for d in donors]:
        entry = (cond, p_alpha)
        if entry not in mode_a_schedule:
            mode_a_schedule.append(entry)

    mode_a2s_schedule = list(plan["mode_a2s_schedule"])
    if len(mode_a2s_schedule) > 0:
        for cond in ["pure_zero_out"] + [
            f"haar_random_gauge_null_2step__{d}" for d in donors
        ]:
            entry = (cond, p_alpha)
            if entry not in mode_a2s_schedule:
                mode_a2s_schedule.append(entry)

    mode_b_schedule = list(plan["mode_b_schedule"])
    for cond in [f"haar_random_gauge_null_repair__{d}" for d in donors]:
        entry = (cond, p_alpha)
        if entry not in mode_b_schedule:
            mode_b_schedule.append(entry)

    out_plan = dict(plan)
    out_plan["mode_a_deltas"] = mode_a_deltas
    out_plan["mode_a_schedule"] = mode_a_schedule
    out_plan["mode_a2s_deltas"] = mode_a2s_deltas
    out_plan["mode_a2s_schedule"] = mode_a2s_schedule
    out_plan["mode_b_deltas"] = mode_b_deltas
    out_plan["mode_b_schedule"] = mode_b_schedule
    out_plan["followup_controls_included"] = True
    return out_plan


def _is_followup_schedule_entry(cond: str, alpha_val: float) -> bool:
    if cond == "no_intervention" and abs(float(alpha_val)) <= 1e-12:
        return True
    return cond == "pure_zero_out" or cond.startswith("haar_random_gauge_null")


def _filter_schedule_for_followup_only(
    schedule: Sequence[tuple[str, float]],
) -> list[tuple[str, float]]:
    return [
        (cond, a_val)
        for cond, a_val in schedule
        if _is_followup_schedule_entry(cond, a_val)
    ]


def _resolve_base_steer_manifest_path(base_shards_dir: str | Path) -> tuple[Path, Path]:
    base = Path(base_shards_dir)
    if (base / "manifest.json").is_file():
        return base, base / "manifest.json"
    if (base / "steer_shards" / "manifest.json").is_file():
        return base / "steer_shards", base / "steer_shards" / "manifest.json"
    raise FileNotFoundError(
        f"Could not find base steer_shards manifest.json under {base} or {base / 'steer_shards'}."
    )


def _resolve_exp17_manifest_path(activations_dir: str | Path) -> tuple[Path, Path]:
    base = Path(activations_dir)
    if (base / "manifest.json").is_file():
        return base, base / "manifest.json"
    if (base / "activations" / "manifest.json").is_file():
        return base / "activations", base / "activations" / "manifest.json"
    raise FileNotFoundError(
        f"Could not find exp17 manifest.json under {base} or {base / 'activations'}."
    )


def load_exp17_activations_for_scenarios(
    activations_dir: str | Path,
    models: Sequence[ModelSpec],
    scenarios: Sequence[ScenarioSpec],
    *,
    depths: Sequence[float],
) -> tuple[dict[str, dict[str, dict[float, np.ndarray]]], str]:
    """Load frozen exp17 activations indexed by ``scenario_id -> body_id -> depth_pct -> (N, D)``."""
    act_root, manifest_path = _resolve_exp17_manifest_path(activations_dir)
    manifest = load_json_strict(manifest_path)
    exp17_sig = str(manifest.get("config_signature", "unknown"))
    files_map = manifest.get("files")
    if not isinstance(files_map, Mapping):
        raise ValueError(f"Invalid exp17 manifest at {manifest_path}: missing 'files'.")

    by_scenario: dict[str, dict[str, dict[float, np.ndarray]]] = {
        sc.scenario_id: {} for sc in scenarios
    }
    for model in models:
        m_files = files_map.get(model.body_id)
        if not isinstance(m_files, Mapping):
            raise ValueError(
                f"Body {model.body_id!r} not found in exp17 manifest {manifest_path}."
            )
        for sc in scenarios:
            entry = m_files.get(sc.scenario_id)
            if not isinstance(entry, Mapping):
                raise ValueError(
                    f"Scenario {sc.scenario_id!r} for body {model.body_id!r} missing in {manifest_path}."
                )
            st_path = act_root / str(entry["safetensors"])
            meta_path = act_root / str(entry["metadata"])
            tensors, _meta = load_activation_bundle(st_path, metadata_path=meta_path)
            depth_dict: dict[float, np.ndarray] = {}
            for d_pct in depths:
                t_key = depth_tensor_key(float(d_pct))
                if t_key not in tensors:
                    raise ValueError(
                        f"Missing tensor {t_key!r} in {st_path} for depth {d_pct}."
                    )
                depth_dict[float(d_pct)] = np.asarray(tensors[t_key], dtype=np.float64)
            by_scenario[sc.scenario_id][model.body_id] = depth_dict

    return by_scenario, exp17_sig


def _candidate_index_arrays_for_plan(
    scenario: ScenarioSpec,
    plan: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Build candidate-index arrays for Mode A, Mode A 2-step, and Mode B."""
    cands_ref = scenario.prompts[0].candidate_answers
    for idx, pr in enumerate(scenario.prompts):
        if pr.candidate_answers != cands_ref:
            raise ValueError(
                f"Scenario {scenario.scenario_id!r} prompt[{idx}] has inconsistent candidate_answers."
            )
    cand_to_idx = {c: i for i, c in enumerate(cands_ref)}

    def _idx_for_anchors(anchors: np.ndarray) -> np.ndarray:
        return np.asarray(
            [cand_to_idx[scenario.prompts[int(a)].target_answer] for a in anchors.tolist()],
            dtype=np.int64,
        )

    mode_a_src = _idx_for_anchors(plan["mode_a_prompt_anchors"])
    mode_a_dst = _idx_for_anchors(plan["edge_dst_anchors"])
    mode_a_flip = np.asarray(plan["edge_flip_mask"], dtype=np.int8)

    mode_b_src = _idx_for_anchors(plan["mode_a_prompt_anchors"])
    mode_b_dst = _idx_for_anchors(plan["edge_dst_anchors"])
    mode_b_flip = np.asarray(plan["edge_flip_mask"], dtype=np.int8)

    out: dict[str, np.ndarray] = {
        "mode_a_src_cand_idx": mode_a_src,
        "mode_a_dst_cand_idx": mode_a_dst,
        "mode_a_flip_mask": mode_a_flip,
        "mode_b_src_cand_idx": mode_b_src,
        "mode_b_dst_cand_idx": mode_b_dst,
        "mode_b_flip_mask": mode_b_flip,
    }
    if len(plan["mode_a2s_schedule"]) > 0:
        out["mode_a2s_src_cand_idx"] = _idx_for_anchors(plan["two_step_prompt_anchors"])
        out["mode_a2s_dst_cand_idx"] = _idx_for_anchors(plan["two_step_dst_anchors"])
        out["mode_a2s_flip_mask"] = np.asarray(plan["two_step_flip_mask"], dtype=np.int8)
    return out


def _expected_shard_tensor_keys(plan: Mapping[str, Any]) -> list[str]:
    keys: list[str] = [
        "mode_a_src_cand_idx",
        "mode_a_dst_cand_idx",
        "mode_a_flip_mask",
        "mode_b_src_cand_idx",
        "mode_b_dst_cand_idx",
        "mode_b_flip_mask",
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
    for cond, a_val in plan["mode_b_schedule"]:
        tag = alpha_to_tag(a_val)
        keys.append(f"mode_b__{cond}__a{tag}__cand_lp")
        keys.append(f"mode_b__{cond}__a{tag}__ent")
    return sorted(keys)


def _try_load_valid_steer_cache(
    st_path: Path,
    meta_path: Path,
    *,
    expected_config_signature: str,
    model: ModelSpec,
    scenario: ScenarioSpec,
    expected_keys: Sequence[str],
) -> dict[str, Any] | None:
    if not st_path.is_file() or not meta_path.is_file():
        return None
    try:
        tensors, meta = load_activation_bundle(
            st_path,
            metadata_path=meta_path,
            expected_config_signature=expected_config_signature,
        )
    except Exception:
        return None

    if meta.get("schema_version") != SHEAF_STEER_SHARD_SCHEMA_VERSION:
        return None
    if meta.get("body_id") != model.body_id or meta.get("scenario_id") != scenario.scenario_id:
        return None
    if meta.get("body_family") != model.family:
        return None
    for k in expected_keys:
        if k not in tensors:
            return None
        arr = tensors[k]
        if np.issubdtype(arr.dtype, np.floating) and not bool(np.all(np.isfinite(arr))):
            return None
    return meta


def _rowwise_cosine_min(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.shape != b64.shape or a64.ndim != 2 or a64.shape[0] == 0:
        raise ValueError(f"Expected matching non-empty 2D arrays, got {a64.shape} and {b64.shape}.")
    na = np.linalg.norm(a64, axis=1)
    nb = np.linalg.norm(b64, axis=1)
    denom = np.maximum(na * nb, 1e-15)
    cos = np.clip(np.sum(a64 * b64, axis=1) / denom, -1.0, 1.0)
    return float(np.min(cos))


# ---------------------------------------------------------------------------
# Architecture-Agnostic PyTorch Tail-Forward & Full-Hook Intervention Engine
# (ZERO top-level torch/transformers imports!)
# ---------------------------------------------------------------------------


def resolve_causal_lm_tail_components(model: Any) -> dict[str, Any]:
    """Resolve ``(layers, norm, lm_head)`` across Transformer and Mamba SSM CausalLM models."""
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        get_out = getattr(model, "get_output_embeddings", None)
        if callable(get_out):
            lm_head = get_out()
    if lm_head is None:
        raise ValueError(
            f"Could not resolve lm_head / output embeddings on model {type(model).__name__}."
        )

    inner_model = getattr(model, "model", None)
    if inner_model is not None and hasattr(inner_model, "layers"):
        layers = getattr(inner_model, "layers")
        norm = getattr(inner_model, "norm", None)
        if norm is None:
            norm = getattr(inner_model, "final_layernorm", None)
        return {
            "layers": layers,
            "norm": norm,
            "lm_head": lm_head,
            "arch_style": "model_layers",
        }

    backbone = getattr(model, "backbone", None)
    if backbone is not None and hasattr(backbone, "layers"):
        layers = getattr(backbone, "layers")
        norm = getattr(backbone, "norm_f", None)
        if norm is None:
            norm = getattr(backbone, "norm", None)
        return {
            "layers": layers,
            "norm": norm,
            "lm_head": lm_head,
            "arch_style": "backbone_layers",
        }

    transformer = getattr(model, "transformer", None)
    if transformer is not None and hasattr(transformer, "h"):
        layers = getattr(transformer, "h")
        norm = getattr(transformer, "ln_f", None)
        return {
            "layers": layers,
            "norm": norm,
            "lm_head": lm_head,
            "arch_style": "transformer_h",
        }

    raise ValueError(
        f"Unsupported CausalLM architecture {type(model).__name__}: expected "
        "'model.layers', 'backbone.layers', or 'transformer.h'."
    )


def _last_nonpad_indices_torch(attention_mask_2d: Any) -> tuple[Any, Any]:
    """Validate strict right-padding on a 2D torch mask and return ``(batch_idx, last_idx)``."""
    mask_bool = attention_mask_2d > 0
    lengths = mask_bool.long().sum(dim=1)
    if bool((lengths < 1).any().item()):
        raise ValueError("Every row in attention_mask_2d must have at least 1 non-pad token.")
    seq_len = int(attention_mask_2d.shape[1])
    seq_pos = lengths.new_tensor(list(range(seq_len))).unsqueeze(0)
    expected = seq_pos < lengths.unsqueeze(1)
    if not bool((mask_bool == expected).all().item()):
        raise ValueError(
            "attention_mask_2d must be strictly right-padded for bit-exact Transformer/SSM parity."
        )
    batch_idx = lengths.new_tensor(list(range(int(attention_mask_2d.shape[0]))))
    return batch_idx, lengths - 1


def run_tail_forward(
    tail_layers: Sequence[Any],
    final_norm: Any,
    lm_head: Any,
    h_in: Any,
    extra_args: tuple[Any, ...],
    extra_kwargs: Mapping[str, Any],
    *,
    attention_mask: Any,
    h_in_as_kwarg: bool = False,
) -> Any:
    """Run ``layers[L_idx:] -> final_norm -> lm_head`` and return ``(B, V)`` fp32 last-nonpad logits."""
    h = h_in
    kw = dict(extra_kwargs)
    for layer in tail_layers:
        if h_in_as_kwarg:
            out = layer(*extra_args, hidden_states=h, **kw)
        else:
            out = layer(h, *extra_args, **kw)
        h = out[0] if isinstance(out, tuple) else out

    batch_idx, last_idx = _last_nonpad_indices_torch(attention_mask)
    h_last = h[batch_idx, last_idx, :].unsqueeze(1)
    h_norm = final_norm(h_last) if final_norm is not None else h_last
    logits_last = lm_head(h_norm).squeeze(1)
    return logits_last.float()


def run_full_model_with_hook(
    model: Any,
    target_layer: Any,
    fwd_kwargs: Mapping[str, Any],
    attention_mask: Any,
    delta_h_2d: Any,
    *,
    alpha: float,
    use_amp: bool = False,
    device_type: str = "cpu",
    model_dtype: Any = None,
) -> Any:
    """Run a full forward pass injecting ``alpha * delta_h`` at ``last_nonpad`` via pre-hook."""
    import torch

    batch_idx, last_idx = _last_nonpad_indices_torch(attention_mask)

    def _inject_pre_hook(
        _module: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if len(args) >= 1:
            h_orig = args[0]
            h_mod = h_orig.clone()
            if alpha != 0.0:
                delta_t = delta_h_2d.to(device=h_mod.device, dtype=h_mod.dtype)
                h_mod[batch_idx, last_idx, :] = h_mod[batch_idx, last_idx, :] + (
                    float(alpha) * delta_t
                )
            return (h_mod,) + args[1:], kwargs
        if "hidden_states" in kwargs:
            h_orig = kwargs["hidden_states"]
            h_mod = h_orig.clone()
            if alpha != 0.0:
                delta_t = delta_h_2d.to(device=h_mod.device, dtype=h_mod.dtype)
                h_mod[batch_idx, last_idx, :] = h_mod[batch_idx, last_idx, :] + (
                    float(alpha) * delta_t
                )
            new_kw = dict(kwargs)
            new_kw["hidden_states"] = h_mod
            return args, new_kw
        raise RuntimeError("Target layer pre-hook did not receive hidden_states.")

    handle = target_layer.register_forward_pre_hook(_inject_pre_hook, with_kwargs=True)
    try:
        with torch.inference_mode():
            if use_amp and device_type == "cuda" and model_dtype in (
                torch.bfloat16,
                torch.float16,
            ):
                with torch.autocast(device_type="cuda", dtype=model_dtype):
                    outputs = model(**fwd_kwargs)
            else:
                outputs = model(**fwd_kwargs)
    finally:
        handle.remove()

    return select_last_nonpad_positions(outputs.logits, attention_mask).float()


def capture_layer_input_and_base_logits(
    model: Any,
    target_layer: Any,
    fwd_kwargs: Mapping[str, Any],
    attention_mask: Any,
    *,
    use_amp: bool = False,
    device_type: str = "cpu",
    model_dtype: Any = None,
) -> dict[str, Any]:
    """Run one unmodified forward pass capturing ``target_layer`` inputs and base fp32 logits."""
    import torch

    captured: dict[str, Any] = {}

    def _capture_pre_hook(
        _module: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        if len(args) >= 1:
            captured["h_in"] = args[0].detach()
            captured["extra_args"] = args[1:]
            captured["extra_kwargs"] = dict(kwargs)
            captured["h_in_as_kwarg"] = False
        elif "hidden_states" in kwargs:
            captured["h_in"] = kwargs["hidden_states"].detach()
            captured["extra_args"] = ()
            captured["extra_kwargs"] = {
                k: v for k, v in kwargs.items() if k != "hidden_states"
            }
            captured["h_in_as_kwarg"] = True
        else:
            raise RuntimeError("Target layer pre-hook did not receive hidden_states.")

    handle = target_layer.register_forward_pre_hook(_capture_pre_hook, with_kwargs=True)
    try:
        with torch.inference_mode():
            if use_amp and device_type == "cuda" and model_dtype in (
                torch.bfloat16,
                torch.float16,
            ):
                with torch.autocast(device_type="cuda", dtype=model_dtype):
                    outputs = model(**fwd_kwargs)
            else:
                outputs = model(**fwd_kwargs)
    finally:
        handle.remove()

    if "h_in" not in captured:
        raise RuntimeError("Failed to capture target_layer input hidden states.")

    base_logits_fp32 = select_last_nonpad_positions(outputs.logits, attention_mask).float()
    captured["base_logits_fp32"] = base_logits_fp32
    captured["outputs"] = outputs
    return captured


def _logits_to_cand_lp_and_ent_torch(
    logits_fp32: Any,
    cand_token_ids: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fp64-safe candidate log-probs ``(B, C)`` and full-vocab Shannon entropy ``(B,)``."""
    import torch

    if not bool(torch.isfinite(logits_fp32).all().item()):
        raise RuntimeError("Non-finite logits encountered during steering evaluation.")

    logits64 = logits_fp32.double()
    log_probs64 = torch.log_softmax(logits64, dim=-1)
    probs64 = torch.exp(log_probs64)
    ent_terms = torch.where(
        probs64 > 0.0, probs64 * log_probs64, torch.zeros_like(probs64)
    )
    entropies = (
        torch.clamp(-ent_terms.sum(dim=-1), min=0.0).cpu().numpy().astype(np.float32)
    )
    idx_t = torch.tensor(list(cand_token_ids), dtype=torch.long, device=log_probs64.device)
    cand_lp = log_probs64.index_select(dim=-1, index=idx_t).float().cpu().numpy().astype(
        np.float32
    )
    if not bool(np.all(np.isfinite(entropies))) or not bool(np.all(np.isfinite(cand_lp))):
        raise RuntimeError("Non-finite candidate log-probs or entropies computed.")
    return cand_lp, entropies


def resolve_aligned_injection_layer_index(
    *,
    model: Any,
    tokenizer: Any,
    tail_comp: Mapping[str, Any],
    nominal_l_idx: int,
    prompts_text: Sequence[str],
    prompt_anchors: np.ndarray,
    x_tgt_d75: np.ndarray,
    device: Any,
    model_dtype: Any,
    dtype_label: str,
    accepts_attention_mask: bool,
    accepts_use_cache: bool,
    accepts_return_dict: bool,
    min_shard_cosine_target: float = 0.999,
    max_probe_prompts: int = 8,
) -> dict[str, Any]:
    """Auto-align pre-hook layer index against frozen ``exp17`` shards.

    Different Hugging Face architectures record ``outputs.hidden_states[L]`` at
    different points (e.g., Qwen2/Llama record pre-layer input to ``layers[L]``,
    whereas Mamba records post-``mixer_block`` output of ``layers[L]``, which is
    the pre-hook input to ``layers[L + 1]``). This helper probes ``nominal_l_idx``
    first (zero extra passes when ``min_cos >= min_shard_cosine_target``), then
    ``nominal_l_idx + 1`` and ``nominal_l_idx - 1`` if needed, returning the
    exact pre-hook layer index with highest cosine parity to the frozen shard.
    """
    import torch

    layers = tail_comp["layers"]
    n_layers = len(layers)
    n_probe = min(len(prompts_text), max(1, int(max_probe_prompts)))
    probe_prompts = list(prompts_text[:n_probe])
    probe_anchors = np.asarray(prompt_anchors[:n_probe], dtype=np.int64)
    shard_ref = x_tgt_d75[probe_anchors]

    enc = tokenizer(
        probe_prompts,
        return_tensors="pt",
        padding=True,
        truncation=False,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    fwd_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "output_hidden_states": False,
    }
    if accepts_attention_mask:
        fwd_kwargs["attention_mask"] = attention_mask
    if accepts_use_cache:
        fwd_kwargs["use_cache"] = False
    if accepts_return_dict:
        fwd_kwargs["return_dict"] = True

    candidates: list[int] = []
    for offset in (0, 1, -1):
        cand_idx = int(nominal_l_idx) + offset
        if 0 <= cand_idx < n_layers and cand_idx not in candidates:
            candidates.append(cand_idx)

    best_idx = int(nominal_l_idx)
    best_cos = -2.0
    probe_scores: dict[int, float] = {}

    for cand_idx in candidates:
        use_amp = device.type == "cuda" and model_dtype in (
            torch.bfloat16,
            torch.float16,
        )
        cap = capture_layer_input_and_base_logits(
            model,
            layers[cand_idx],
            fwd_kwargs,
            attention_mask,
            use_amp=use_amp,
            device_type=device.type,
            model_dtype=model_dtype,
        )
        h_in = cap["h_in"]
        base_logits = cap["base_logits_fp32"]

        if (
            (not bool(torch.isfinite(base_logits).all().item()))
            or (not bool(torch.isfinite(h_in).all().item()))
        ) and model_dtype != torch.float32:
            print(
                f"[exp17d][WARN] Non-finite activations during layer alignment in {dtype_label}; "
                "promoting model to float32.",
                flush=True,
            )
            del cap, base_logits, h_in
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            model.float()
            model_dtype = torch.float32
            dtype_label = "float32_fallback"
            cap = capture_layer_input_and_base_logits(
                model,
                layers[cand_idx],
                fwd_kwargs,
                attention_mask,
                use_amp=False,
                device_type=device.type,
                model_dtype=model_dtype,
            )
            h_in = cap["h_in"]

        h_in_last_np = (
            select_last_nonpad_positions(h_in, attention_mask).float().cpu().numpy()
        )
        cand_cos = _rowwise_cosine_min(h_in_last_np, shard_ref)
        probe_scores[cand_idx] = float(cand_cos)
        if cand_cos > best_cos:
            best_cos = float(cand_cos)
            best_idx = int(cand_idx)
        if cand_cos >= float(min_shard_cosine_target):
            break

    return {
        "l_idx": int(best_idx),
        "nominal_l_idx": int(nominal_l_idx),
        "offset": int(best_idx - int(nominal_l_idx)),
        "min_cos": float(best_cos),
        "probe_scores": probe_scores,
        "model_dtype": model_dtype,
        "dtype_label": dtype_label,
    }


def _evaluate_hf_mode_batches(
    *,
    model: Any,
    tokenizer: Any,
    tail_comp: Mapping[str, Any],
    l_idx: int,
    prompts_text: Sequence[str],
    prompt_anchors: np.ndarray,
    x_tgt_d75: np.ndarray,
    deltas_by_cond: Mapping[str, np.ndarray],
    schedule: Sequence[tuple[str, float]],
    cand_token_ids: Sequence[int],
    batch_size: int,
    device: Any,
    model_dtype: Any,
    dtype_label: str,
    accepts_attention_mask: bool,
    accepts_use_cache: bool,
    accepts_return_dict: bool,
    hook_tol: float,
    use_fallback_hook: bool,
    verified_hook: bool,
) -> dict[str, Any]:
    """Run batched tail-forward (or fallback full-hook) interventions for one mode."""
    import torch

    n_items = len(prompts_text)
    n_cands = len(cand_token_ids)
    layers = tail_comp["layers"]
    target_layer = layers[l_idx]
    tail_layers = layers[l_idx:]
    final_norm = tail_comp["norm"]
    lm_head = tail_comp["lm_head"]

    cand_lp_out: dict[tuple[str, float], np.ndarray] = {
        (cond, a_val): np.zeros((n_items, n_cands), dtype=np.float32)
        for cond, a_val in schedule
    }
    ent_out: dict[tuple[str, float], np.ndarray] = {
        (cond, a_val): np.zeros((n_items,), dtype=np.float32)
        for cond, a_val in schedule
    }

    max_hook_diff = 0.0
    min_shard_cos = 1.0

    for start in range(0, n_items, batch_size):
        end = min(start + batch_size, n_items)
        batch_prompts = list(prompts_text[start:end])
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        fwd_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "output_hidden_states": False,
        }
        if accepts_attention_mask:
            fwd_kwargs["attention_mask"] = attention_mask
        if accepts_use_cache:
            fwd_kwargs["use_cache"] = False
        if accepts_return_dict:
            fwd_kwargs["return_dict"] = True

        use_amp = device.type == "cuda" and model_dtype in (
            torch.bfloat16,
            torch.float16,
        )
        cap = capture_layer_input_and_base_logits(
            model,
            target_layer,
            fwd_kwargs,
            attention_mask,
            use_amp=use_amp,
            device_type=device.type,
            model_dtype=model_dtype,
        )
        base_logits = cap["base_logits_fp32"]
        h_in = cap["h_in"]

        # Defensive fp16 overflow promotion to fp32 (matching exp17_llm_extract.py).
        if (
            (not bool(torch.isfinite(base_logits).all().item()))
            or (not bool(torch.isfinite(h_in).all().item()))
        ) and model_dtype != torch.float32:
            print(
                f"[exp17d][WARN] Non-finite activations in {dtype_label}; promoting model to float32.",
                flush=True,
            )
            del cap, base_logits, h_in
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            model.float()
            model_dtype = torch.float32
            dtype_label = "float32_fallback"
            use_amp = False
            cap = capture_layer_input_and_base_logits(
                model,
                target_layer,
                fwd_kwargs,
                attention_mask,
                use_amp=False,
                device_type=device.type,
                model_dtype=model_dtype,
            )
            base_logits = cap["base_logits_fp32"]
            h_in = cap["h_in"]

        # Parity check against frozen exp17 d75 shard.
        h_in_last_np = (
            select_last_nonpad_positions(h_in, attention_mask).float().cpu().numpy()
        )
        shard_ref = x_tgt_d75[prompt_anchors[start:end]]
        batch_min_cos = _rowwise_cosine_min(h_in_last_np, shard_ref)
        if batch_min_cos < min_shard_cos:
            min_shard_cos = batch_min_cos

        # Verify bit-exactness on the very first batch of a model.
        if not verified_hook:
            zeros_delta = torch.zeros(
                (end - start, int(h_in.shape[-1])),
                dtype=torch.float32,
                device=device,
            )
            if not use_fallback_hook:
                try:
                    with torch.inference_mode():
                        if use_amp:
                            with torch.autocast(device_type="cuda", dtype=model_dtype):
                                zero_logits = run_tail_forward(
                                    tail_layers,
                                    final_norm,
                                    lm_head,
                                    h_in.clone(),
                                    cap["extra_args"],
                                    cap["extra_kwargs"],
                                    attention_mask=attention_mask,
                                    h_in_as_kwarg=bool(cap["h_in_as_kwarg"]),
                                )
                        else:
                            zero_logits = run_tail_forward(
                                tail_layers,
                                final_norm,
                                lm_head,
                                h_in.clone(),
                                cap["extra_args"],
                                cap["extra_kwargs"],
                                attention_mask=attention_mask,
                                h_in_as_kwarg=bool(cap["h_in_as_kwarg"]),
                            )
                    diff = float(torch.max(torch.abs(zero_logits - base_logits)).item())
                    if (not math.isfinite(diff)) or diff > hook_tol:
                        print(
                            f"[exp17d][WARN] Tail-forward zero-delta diff={diff:.3e} > tol={hook_tol:.3e}; "
                            "switching to full-model forward pre-hook fallback.",
                            flush=True,
                        )
                        use_fallback_hook = True
                    else:
                        max_hook_diff = max(max_hook_diff, diff)
                except Exception as exc:
                    print(
                        f"[exp17d][WARN] Tail-forward raised {type(exc).__name__}: {exc}; "
                        "switching to full-model forward pre-hook fallback.",
                        flush=True,
                    )
                    use_fallback_hook = True

            if use_fallback_hook:
                zero_logits_fb = run_full_model_with_hook(
                    model,
                    target_layer,
                    fwd_kwargs,
                    attention_mask,
                    zeros_delta,
                    alpha=0.0,
                    use_amp=use_amp,
                    device_type=device.type,
                    model_dtype=model_dtype,
                )
                diff_fb = float(
                    torch.max(torch.abs(zero_logits_fb - base_logits)).item()
                )
                max_hook_diff = max(max_hook_diff, diff_fb)
            verified_hook = True

        batch_idx, last_idx = _last_nonpad_indices_torch(attention_mask)
        base_lp, base_ent = _logits_to_cand_lp_and_ent_torch(base_logits, cand_token_ids)

        for cond, a_val in schedule:
            if cond == "no_intervention" or a_val == 0.0:
                cand_lp_out[(cond, a_val)][start:end] = base_lp
                ent_out[(cond, a_val)][start:end] = base_ent
                continue

            delta_np = np.asarray(deltas_by_cond[cond][start:end], dtype=np.float32)
            delta_t = torch.from_numpy(delta_np).to(device=device)

            if use_fallback_hook:
                steered_logits = run_full_model_with_hook(
                    model,
                    target_layer,
                    fwd_kwargs,
                    attention_mask,
                    delta_t,
                    alpha=float(a_val),
                    use_amp=use_amp,
                    device_type=device.type,
                    model_dtype=model_dtype,
                )
            else:
                h_steered = h_in.clone()
                h_steered[batch_idx, last_idx, :] = h_steered[
                    batch_idx, last_idx, :
                ] + (float(a_val) * delta_t.to(dtype=h_steered.dtype))
                with torch.inference_mode():
                    if use_amp:
                        with torch.autocast(device_type="cuda", dtype=model_dtype):
                            steered_logits = run_tail_forward(
                                tail_layers,
                                final_norm,
                                lm_head,
                                h_steered,
                                cap["extra_args"],
                                cap["extra_kwargs"],
                                attention_mask=attention_mask,
                                h_in_as_kwarg=bool(cap["h_in_as_kwarg"]),
                            )
                    else:
                        steered_logits = run_tail_forward(
                            tail_layers,
                            final_norm,
                            lm_head,
                            h_steered,
                            cap["extra_args"],
                            cap["extra_kwargs"],
                            attention_mask=attention_mask,
                            h_in_as_kwarg=bool(cap["h_in_as_kwarg"]),
                        )

            c_lp, c_ent = _logits_to_cand_lp_and_ent_torch(
                steered_logits, cand_token_ids
            )
            cand_lp_out[(cond, a_val)][start:end] = c_lp
            ent_out[(cond, a_val)][start:end] = c_ent

    return {
        "cand_lp": cand_lp_out,
        "ent": ent_out,
        "max_hook_diff": float(max_hook_diff),
        "min_shard_cos": float(min_shard_cos),
        "use_fallback_hook": bool(use_fallback_hook),
        "verified_hook": bool(verified_hook),
        "model_dtype": model_dtype,
        "dtype_label": dtype_label,
    }


def _evaluate_hf_missing_base_anchors(
    *,
    model: Any,
    tokenizer: Any,
    prompts_text: Sequence[str],
    true_cand_indices: Sequence[int],
    cand_token_ids: Sequence[int],
    batch_size: int,
    device: Any,
    model_dtype: Any,
    accepts_attention_mask: bool,
    accepts_use_cache: bool,
    accepts_return_dict: bool,
) -> list[float]:
    """Evaluate unmodified native candidate accuracy on base anchors absent from s2s_edges."""
    import torch

    results: list[float] = []
    n_items = len(prompts_text)
    if n_items == 0:
        return results

    use_amp = device.type == "cuda" and model_dtype in (
        torch.bfloat16,
        torch.float16,
    )
    for start in range(0, n_items, batch_size):
        end = min(start + batch_size, n_items)
        enc = tokenizer(
            list(prompts_text[start:end]),
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        fwd_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "output_hidden_states": False,
        }
        if accepts_attention_mask:
            fwd_kwargs["attention_mask"] = attention_mask
        if accepts_use_cache:
            fwd_kwargs["use_cache"] = False
        if accepts_return_dict:
            fwd_kwargs["return_dict"] = True

        with torch.inference_mode():
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=model_dtype):
                    outputs = model(**fwd_kwargs)
            else:
                outputs = model(**fwd_kwargs)

        logits_fp32 = select_last_nonpad_positions(
            outputs.logits, attention_mask
        ).float()
        cand_lp, _ = _logits_to_cand_lp_and_ent_torch(logits_fp32, cand_token_ids)
        preds = np.argmax(cand_lp, axis=1)
        for local_i, global_i in enumerate(range(start, end)):
            results.append(
                1.0 if int(preds[local_i]) == int(true_cand_indices[global_i]) else 0.0
            )
    return results


def _run_model_hf(
    model_spec: ModelSpec,
    all_models: Sequence[ModelSpec],
    scenarios: Sequence[ScenarioSpec],
    activations_by_scenario: Mapping[str, Mapping[str, Mapping[float, np.ndarray]]],
    *,
    shards_dir: Path,
    config: SheafSteerConfig,
    config_signature: str,
    batch_size: int,
    device_arg: str,
    bf16: bool,
    resume: bool,
    seed: int,
    force_full_hook: bool,
    include_followup_controls: bool = True,
    followup_only: bool = False,
    base_shards_root: Path | None = None,
    base_config_signature: str | None = None,
) -> dict[str, Any]:
    """Run active steering interventions for one HF target model, then free VRAM."""
    t_model0 = time.perf_counter()
    model_dir = shards_dir / model_spec.body_id
    model_dir.mkdir(parents=True, exist_ok=True)
    body_families = {m.body_id: m.family for m in all_models}
    donor_ids = [m.body_id for m in all_models if m.body_id != model_spec.body_id]

    file_entries: dict[str, dict[str, str]] = {}
    plans_by_sc: dict[str, dict[str, Any]] = {}
    pending_scenarios: list[ScenarioSpec] = []
    cached_metas: dict[str, dict[str, Any]] = {}

    for sc in scenarios:
        st_path = model_dir / f"{sc.scenario_id}.safetensors"
        meta_path = model_dir / f"{sc.scenario_id}.json"
        file_entries[sc.scenario_id] = {
            "safetensors": f"{model_spec.body_id}/{sc.scenario_id}.safetensors",
            "metadata": f"{model_spec.body_id}/{sc.scenario_id}.json",
        }
        plan = build_scenario_steering_plan(
            sc,
            activations_by_scenario[sc.scenario_id],
            model_spec.body_id,
            donor_ids,
            body_families=body_families,
            config=config,
            seed=seed,
        )
        if include_followup_controls:
            plan = augment_steering_plan_with_followup_controls(
                plan,
                sc,
                activations_by_scenario[sc.scenario_id],
                model_spec.body_id,
                donor_ids,
                config=config,
                seed=seed,
            )
        plans_by_sc[sc.scenario_id] = plan
        exp_keys = _expected_shard_tensor_keys(plan)
        if resume:
            c_meta = _try_load_valid_steer_cache(
                st_path,
                meta_path,
                expected_config_signature=config_signature,
                model=model_spec,
                scenario=sc,
                expected_keys=exp_keys,
            )
            if c_meta is not None:
                cached_metas[sc.scenario_id] = c_meta
                continue
        pending_scenarios.append(sc)

    if len(pending_scenarios) == 0:
        return {
            "model_summary": {
                "body_id": model_spec.body_id,
                "hf_model_id": model_spec.hf_model_id,
                "family": model_spec.family,
                "dtype_used": "cached",
                "device_used": "cached",
                "peak_vram_mb": None,
                "elapsed_sec": float(time.perf_counter() - t_model0),
                "cache_hits": len(cached_metas),
                "executed_count": 0,
                "used_fallback_hook": any(
                    bool(m.get("hook_fidelity", {}).get("used_fallback_hook", False))
                    for m in cached_metas.values()
                ),
                "max_hook_logit_abs_diff": max(
                    (
                        float(m.get("hook_fidelity", {}).get("max_hook_logit_abs_diff", 0.0))
                        for m in cached_metas.values()
                    ),
                    default=0.0,
                ),
                "min_shard_cosine": min(
                    (
                        float(m.get("hook_fidelity", {}).get("min_shard_cosine", 1.0))
                        for m in cached_metas.values()
                    ),
                    default=1.0,
                ),
            },
            "files": file_entries,
        }

    # Lazy heavy imports strictly inside real-HF path.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device, model_dtype, dtype_label = _resolve_torch_device_and_dtype(
        torch, device_arg=device_arg, bf16=bf16
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"[exp17d] Loading {model_spec.body_id} ({model_spec.hf_model_id}, "
        f"family={model_spec.family}) on {device} dtype={dtype_label} "
        f"(pending={len(pending_scenarios)}/{len(scenarios)})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_spec.hf_model_id)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            raise ValueError(
                f"Tokenizer for {model_spec.hf_model_id!r} has no pad_token, eos_token, or unk_token."
            )

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_spec.hf_model_id,
            low_cpu_mem_usage=True,
            dtype=model_dtype,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_spec.hf_model_id,
            low_cpu_mem_usage=True,
            torch_dtype=model_dtype,
        )
    model.to(device)
    model.eval()

    tail_comp = resolve_causal_lm_tail_components(model)
    n_layers = len(tail_comp["layers"])
    nominal_l_idx = resolve_depth_layer_indices(n_layers, [config.analysis_depth_pct])[
        float(config.analysis_depth_pct)
    ]
    if nominal_l_idx < 1 or nominal_l_idx >= n_layers:
        nominal_l_idx = max(1, min(n_layers - 1, nominal_l_idx))
    l_idx = nominal_l_idx

    forward_params = inspect.signature(model.forward).parameters
    accepts_attention_mask = "attention_mask" in forward_params
    accepts_use_cache = "use_cache" in forward_params
    accepts_return_dict = "return_dict" in forward_params
    space_token_ids = _standalone_space_token_ids(tokenizer)

    use_fallback_hook = bool(force_full_hook)
    verified_hook = False
    executed_count = 0
    model_max_hook_diff = 0.0
    model_min_shard_cos = 1.0

    try:
        # Auto-align injection layer index once per model against the frozen exp17 shard
        # (handles HF architecture differences such as Mamba post-layer hidden_states).
        first_sc = pending_scenarios[0]
        first_plan = plans_by_sc[first_sc.scenario_id]
        first_ma_anchors = first_plan["mode_a_prompt_anchors"]
        first_ma_prompts = [
            first_sc.prompts[int(a)].prompt for a in first_ma_anchors[: min(batch_size, 8)].tolist()
        ]
        first_x_d75 = activations_by_scenario[first_sc.scenario_id][model_spec.body_id][
            float(config.analysis_depth_pct)
        ]
        align_res = resolve_aligned_injection_layer_index(
            model=model,
            tokenizer=tokenizer,
            tail_comp=tail_comp,
            nominal_l_idx=nominal_l_idx,
            prompts_text=first_ma_prompts,
            prompt_anchors=first_ma_anchors,
            x_tgt_d75=first_x_d75,
            device=device,
            model_dtype=model_dtype,
            dtype_label=dtype_label,
            accepts_attention_mask=accepts_attention_mask,
            accepts_use_cache=accepts_use_cache,
            accepts_return_dict=accepts_return_dict,
            min_shard_cosine_target=float(config.gate_min_shard_cosine),
            max_probe_prompts=min(batch_size, 8),
        )
        l_idx = int(align_res["l_idx"])
        model_dtype = align_res["model_dtype"]
        dtype_label = align_res["dtype_label"]
        if l_idx != nominal_l_idx:
            print(
                f"[exp17d] Auto-aligned injection layer for {model_spec.body_id}: "
                f"nominal layers[{nominal_l_idx}] -> layers[{l_idx}] "
                f"(offset={l_idx - nominal_l_idx:+d}, min_cos={align_res['min_cos']:.5f}, "
                f"probes={align_res['probe_scores']})",
                flush=True,
            )

        for sc in pending_scenarios:
            t_sc0 = time.perf_counter()
            plan = plans_by_sc[sc.scenario_id]
            x_tgt_d75 = activations_by_scenario[sc.scenario_id][model_spec.body_id][
                float(config.analysis_depth_pct)
            ]

            cands_ref = sc.prompts[0].candidate_answers
            cand_token_ids: list[int] = []
            for c_str in cands_ref:
                tid, _ = _first_token_id_and_is_single(
                    tokenizer, c_str, space_token_ids=space_token_ids
                )
                cand_token_ids.append(tid)
            # Keep _target_vocab_match_ids wired for tokenizer parity verification.
            _ = _target_vocab_match_ids(
                tokenizer, sc.prompts[0].target_answer, space_token_ids=space_token_ids
            )

            is_low_prec = model_dtype in (torch.bfloat16, torch.float16)
            hook_tol = (
                float(config.gate_max_hook_logit_diff_bf16)
                if is_low_prec
                else float(config.gate_max_hook_logit_diff_fp32)
            )

            sched_a = (
                _filter_schedule_for_followup_only(plan["mode_a_schedule"])
                if followup_only
                else plan["mode_a_schedule"]
            )
            sched_a2s = (
                _filter_schedule_for_followup_only(plan["mode_a2s_schedule"])
                if (followup_only and len(plan["mode_a2s_schedule"]) > 0)
                else plan["mode_a2s_schedule"]
            )
            sched_b = (
                _filter_schedule_for_followup_only(plan["mode_b_schedule"])
                if followup_only
                else plan["mode_b_schedule"]
            )

            # Mode A (1-step).
            ma_anchors = plan["mode_a_prompt_anchors"]
            ma_prompts = [sc.prompts[int(a)].prompt for a in ma_anchors.tolist()]
            res_a = _evaluate_hf_mode_batches(
                model=model,
                tokenizer=tokenizer,
                tail_comp=tail_comp,
                l_idx=l_idx,
                prompts_text=ma_prompts,
                prompt_anchors=ma_anchors,
                x_tgt_d75=x_tgt_d75,
                deltas_by_cond=plan["mode_a_deltas"],
                schedule=sched_a,
                cand_token_ids=cand_token_ids,
                batch_size=batch_size,
                device=device,
                model_dtype=model_dtype,
                dtype_label=dtype_label,
                accepts_attention_mask=accepts_attention_mask,
                accepts_use_cache=accepts_use_cache,
                accepts_return_dict=accepts_return_dict,
                hook_tol=hook_tol,
                use_fallback_hook=use_fallback_hook,
                verified_hook=verified_hook,
            )
            use_fallback_hook = res_a["use_fallback_hook"]
            verified_hook = res_a["verified_hook"]
            model_dtype = res_a["model_dtype"]
            dtype_label = res_a["dtype_label"]
            sc_max_hdiff = res_a["max_hook_diff"]
            sc_min_cos = res_a["min_shard_cos"]

            # Mode A 2-Step Bonus (when present).
            res_a2s: dict[str, Any] | None = None
            if len(sched_a2s) > 0:
                a2s_anchors = plan["two_step_prompt_anchors"]
                a2s_prompts = [sc.prompts[int(a)].prompt for a in a2s_anchors.tolist()]
                res_a2s = _evaluate_hf_mode_batches(
                    model=model,
                    tokenizer=tokenizer,
                    tail_comp=tail_comp,
                    l_idx=l_idx,
                    prompts_text=a2s_prompts,
                    prompt_anchors=a2s_anchors,
                    x_tgt_d75=x_tgt_d75,
                    deltas_by_cond=plan["mode_a2s_deltas"],
                    schedule=sched_a2s,
                    cand_token_ids=cand_token_ids,
                    batch_size=batch_size,
                    device=device,
                    model_dtype=model_dtype,
                    dtype_label=dtype_label,
                    accepts_attention_mask=accepts_attention_mask,
                    accepts_use_cache=accepts_use_cache,
                    accepts_return_dict=accepts_return_dict,
                    hook_tol=hook_tol,
                    use_fallback_hook=use_fallback_hook,
                    verified_hook=verified_hook,
                )
                use_fallback_hook = res_a2s["use_fallback_hook"]
                model_dtype = res_a2s["model_dtype"]
                dtype_label = res_a2s["dtype_label"]
                sc_max_hdiff = max(sc_max_hdiff, res_a2s["max_hook_diff"])
                sc_min_cos = min(sc_min_cos, res_a2s["min_shard_cos"])

            # Mode B (Live action-prompt repair).
            mb_anchors = plan["mode_b_prompt_anchors"]
            mb_prompts = [sc.prompts[int(a)].prompt for a in mb_anchors.tolist()]
            res_b = _evaluate_hf_mode_batches(
                model=model,
                tokenizer=tokenizer,
                tail_comp=tail_comp,
                l_idx=l_idx,
                prompts_text=mb_prompts,
                prompt_anchors=mb_anchors,
                x_tgt_d75=x_tgt_d75,
                deltas_by_cond=plan["mode_b_deltas"],
                schedule=sched_b,
                cand_token_ids=cand_token_ids,
                batch_size=batch_size,
                device=device,
                model_dtype=model_dtype,
                dtype_label=dtype_label,
                accepts_attention_mask=accepts_attention_mask,
                accepts_use_cache=accepts_use_cache,
                accepts_return_dict=accepts_return_dict,
                hook_tol=hook_tol,
                use_fallback_hook=use_fallback_hook,
                verified_hook=verified_hook,
            )
            use_fallback_hook = res_b["use_fallback_hook"]
            model_dtype = res_b["model_dtype"]
            dtype_label = res_b["dtype_label"]
            sc_max_hdiff = max(sc_max_hdiff, res_b["max_hook_diff"])
            sc_min_cos = min(sc_min_cos, res_b["min_shard_cos"])

            model_max_hook_diff = max(model_max_hook_diff, sc_max_hdiff)
            model_min_shard_cos = min(model_min_shard_cos, sc_min_cos)

            if followup_only:
                if base_shards_root is None:
                    raise ValueError("base_shards_root is required when followup_only=True.")
                b_st_path = base_shards_root / model_spec.body_id / f"{sc.scenario_id}.safetensors"
                b_meta_path = base_shards_root / model_spec.body_id / f"{sc.scenario_id}.json"
                base_tensors, base_meta = load_activation_bundle(
                    b_st_path,
                    metadata_path=b_meta_path,
                    expected_config_signature=base_config_signature,
                )
                zero_tag = alpha_to_tag(0.0)
                max_ni_diff = 0.0
                mean_ni_diffs: list[float] = []
                for prefix, res_m in (
                    ("mode_a", res_a),
                    ("mode_a2s", res_a2s),
                    ("mode_b", res_b),
                ):
                    if res_m is None:
                        continue
                    ni_key = f"{prefix}__no_intervention__a{zero_tag}__cand_lp"
                    if ni_key not in base_tensors:
                        raise ValueError(
                            f"Base shard {b_st_path} missing {ni_key!r} for parity verification."
                        )
                    abs_diff = np.abs(
                        res_m["cand_lp"][("no_intervention", 0.0)]
                        - np.asarray(base_tensors[ni_key], dtype=np.float32)
                    )
                    diff_ni = float(np.max(abs_diff))
                    mean_ni = float(np.mean(abs_diff))
                    max_ni_diff = max(max_ni_diff, diff_ni)
                    mean_ni_diffs.append(mean_ni)
                mean_ni_diff = float(np.mean(mean_ni_diffs)) if mean_ni_diffs else 0.0
                followup_max_tol = max(hook_tol, 0.25) if is_low_prec else hook_tol
                followup_mean_tol = max(hook_tol, 0.05) if is_low_prec else hook_tol
                if (
                    (not math.isfinite(max_ni_diff))
                    or (not math.isfinite(mean_ni_diff))
                    or max_ni_diff > followup_max_tol
                    or mean_ni_diff > followup_mean_tol
                ):
                    raise RuntimeError(
                        f"Follow-up no_intervention parity failed on ({model_spec.body_id}, {sc.scenario_id}): "
                        f"max_diff={max_ni_diff:.3e} (tol={followup_max_tol:.3e}), "
                        f"mean_diff={mean_ni_diff:.3e} (tol={followup_mean_tol:.3e})."
                    )
                if max_ni_diff > hook_tol:
                    print(
                        f"[exp17d][WARN] Cross-session {dtype_label} no_intervention drift on "
                        f"({model_spec.body_id}, {sc.scenario_id}): "
                        f"max_diff={max_ni_diff:.3e}, mean_diff={mean_ni_diff:.3e} "
                        f"(within cross-session bf16 tolerance max<={followup_max_tol:.2f}, mean<={followup_mean_tol:.2f}).",
                        flush=True,
                    )

                tensors = dict(base_tensors)
                for cond, a_val in sched_a:
                    if cond == "no_intervention":
                        continue
                    tag = alpha_to_tag(a_val)
                    tensors[f"mode_a__{cond}__a{tag}__cand_lp"] = res_a["cand_lp"][(cond, a_val)]
                    tensors[f"mode_a__{cond}__a{tag}__ent"] = res_a["ent"][(cond, a_val)]
                if res_a2s is not None:
                    for cond, a_val in sched_a2s:
                        if cond == "no_intervention":
                            continue
                        tag = alpha_to_tag(a_val)
                        tensors[f"mode_a2s__{cond}__a{tag}__cand_lp"] = res_a2s["cand_lp"][(cond, a_val)]
                        tensors[f"mode_a2s__{cond}__a{tag}__ent"] = res_a2s["ent"][(cond, a_val)]
                for cond, a_val in sched_b:
                    if cond == "no_intervention":
                        continue
                    tag = alpha_to_tag(a_val)
                    tensors[f"mode_b__{cond}__a{tag}__cand_lp"] = res_b["cand_lp"][(cond, a_val)]
                    tensors[f"mode_b__{cond}__a{tag}__ent"] = res_b["ent"][(cond, a_val)]

                meta = dict(base_meta)
                meta["config_signature"] = config_signature
                meta["followup_only_merged"] = True
                meta["base_config_signature"] = base_meta.get("config_signature")
                meta["followup_no_intervention_max_cand_lp_diff"] = float(max_ni_diff)
                meta["followup_no_intervention_mean_cand_lp_diff"] = float(mean_ni_diff)
                meta["followup_conditions_added"] = sorted(
                    c
                    for c, _ in (sched_a + sched_a2s + sched_b)
                    if c != "no_intervention"
                )
                meta["followup_elapsed_sec"] = float(time.perf_counter() - t_sc0)
            else:
                # Base native accuracy across ALL unique base states (reusing Mode A
                # no_intervention for out-degree > 0 anchors and evaluating any
                # out-degree == 0 base anchors directly so base_native_acc is unbiased).
                idx_tensors = _candidate_index_arrays_for_plan(sc, plan)
                base_lp_a = res_a["cand_lp"][("no_intervention", 0.0)]
                pred_base_a = np.argmax(base_lp_a, axis=1)
                src_cand_a = idx_tensors["mode_a_src_cand_idx"]
                base_anchors = plan["base_anchor_indices"]
                anchor_to_correct: dict[int, float] = {}
                for e_i, u0 in enumerate(ma_anchors.tolist()):
                    if int(u0) not in anchor_to_correct:
                        anchor_to_correct[int(u0)] = (
                            1.0 if int(pred_base_a[e_i]) == int(src_cand_a[e_i]) else 0.0
                        )
                missing_base_anchors = [
                    int(u) for u in base_anchors.tolist() if int(u) not in anchor_to_correct
                ]
                if len(missing_base_anchors) > 0:
                    cand_to_idx = {c: i for i, c in enumerate(cands_ref)}
                    miss_prompts = [sc.prompts[u].prompt for u in missing_base_anchors]
                    miss_true = [
                        cand_to_idx[sc.prompts[u].target_answer]
                        for u in missing_base_anchors
                    ]
                    miss_corr = _evaluate_hf_missing_base_anchors(
                        model=model,
                        tokenizer=tokenizer,
                        prompts_text=miss_prompts,
                        true_cand_indices=miss_true,
                        cand_token_ids=cand_token_ids,
                        batch_size=batch_size,
                        device=device,
                        model_dtype=model_dtype,
                        accepts_attention_mask=accepts_attention_mask,
                        accepts_use_cache=accepts_use_cache,
                        accepts_return_dict=accepts_return_dict,
                    )
                    for u_miss, c_val in zip(missing_base_anchors, miss_corr):
                        anchor_to_correct[u_miss] = float(c_val)
                base_native_correct = np.asarray(
                    [anchor_to_correct[int(u)] for u in base_anchors.tolist()],
                    dtype=np.float32,
                )

                tensors = dict(idx_tensors)
                tensors["base_native_correct"] = base_native_correct

                for cond, a_val in sched_a:
                    tag = alpha_to_tag(a_val)
                    tensors[f"mode_a__{cond}__a{tag}__cand_lp"] = res_a["cand_lp"][(cond, a_val)]
                    tensors[f"mode_a__{cond}__a{tag}__ent"] = res_a["ent"][(cond, a_val)]

                if res_a2s is not None:
                    for cond, a_val in sched_a2s:
                        tag = alpha_to_tag(a_val)
                        tensors[f"mode_a2s__{cond}__a{tag}__cand_lp"] = res_a2s["cand_lp"][
                            (cond, a_val)
                        ]
                        tensors[f"mode_a2s__{cond}__a{tag}__ent"] = res_a2s["ent"][
                            (cond, a_val)
                        ]

                for cond, a_val in sched_b:
                    tag = alpha_to_tag(a_val)
                    tensors[f"mode_b__{cond}__a{tag}__cand_lp"] = res_b["cand_lp"][(cond, a_val)]
                    tensors[f"mode_b__{cond}__a{tag}__ent"] = res_b["ent"][(cond, a_val)]

                meta = {
                    "schema_version": SHEAF_STEER_SHARD_SCHEMA_VERSION,
                    "analysis_version": SHEAF_STEER_ANALYSIS_VERSION,
                    "config_signature": config_signature,
                    "body_id": model_spec.body_id,
                    "hf_model_id": model_spec.hf_model_id,
                    "body_family": model_spec.family,
                    "donor_body_ids": donor_ids,
                    "donor_pair_directions": plan["donor_pair_directions"],
                    "scenario_id": sc.scenario_id,
                    "algebra_class": sc.algebra_class,
                    "n_layers": int(n_layers),
                    "nominal_layer_index": int(nominal_l_idx),
                    "injection_layer_index": int(l_idx),
                    "layer_index_offset": int(l_idx - nominal_l_idx),
                    "analysis_depth_pct": float(config.analysis_depth_pct),
                    "alpha_grid": [float(a) for a in config.alpha_grid],
                    "primary_alpha": float(config.primary_alpha),
                    "base_native_acc": float(np.mean(base_native_correct)),
                    "hygiene": plan["hygiene"],
                    "hook_fidelity": {
                        "max_hook_logit_abs_diff": float(sc_max_hdiff),
                        "min_shard_cosine": float(sc_min_cos),
                        "used_fallback_hook": bool(use_fallback_hook),
                        "force_full_hook": bool(force_full_hook),
                        "dtype_used": str(dtype_label),
                        "arch_style": str(tail_comp["arch_style"]),
                    },
                    "mock_model": False,
                    "elapsed_sec": float(time.perf_counter() - t_sc0),
                }
            st_path = model_dir / f"{sc.scenario_id}.safetensors"
            meta_path = model_dir / f"{sc.scenario_id}.json"
            save_activation_bundle(st_path, tensors, meta, metadata_path=meta_path)
            executed_count += 1

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
            if device.type == "cuda"
            else None
        )
    finally:
        del model
        del tokenizer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "model_summary": {
            "body_id": model_spec.body_id,
            "hf_model_id": model_spec.hf_model_id,
            "family": model_spec.family,
            "dtype_used": str(dtype_label),
            "device_used": str(device),
            "peak_vram_mb": peak_vram_mb,
            "elapsed_sec": float(time.perf_counter() - t_model0),
            "cache_hits": len(cached_metas),
            "executed_count": int(executed_count),
            "used_fallback_hook": bool(use_fallback_hook),
            "max_hook_logit_abs_diff": float(model_max_hook_diff),
            "min_shard_cosine": float(model_min_shard_cos),
        },
        "files": file_entries,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy Deterministic Mock Activations & Steering Evaluator (--mock-models)
# ---------------------------------------------------------------------------


def _mock_hidden_dim(model: ModelSpec, model_idx: int) -> int:
    return 64 + (model_idx % 4) * 16


def _build_planted_mock_activations_and_heads(
    models: Sequence[ModelSpec],
    scenarios: Sequence[ScenarioSpec],
    *,
    config: SheafSteerConfig,
    seed: int,
) -> tuple[
    dict[str, dict[str, dict[float, np.ndarray]]],
    dict[str, dict[str, dict[str, np.ndarray]]],
]:
    """Generate planted orthogonal-group activations with adversarial offsets & linear tail heads.

    Adversarial realism included:
    - Large anisotropy mean carrier (``||mu_base|| ~ 10x ||h - mu_base||``).
    - Distinct per-action lexical offsets ``mu_act[a]`` on action prompts.
    - Distinct hidden dimensions & Haar-random orthogonal gauges per model.
    - Calibrated linear + softmax tail readout head so genuine sheaf steering
      flips candidate predictions while all null controls fail cleanly.
    """
    activations_by_sc: dict[str, dict[str, dict[float, np.ndarray]]] = {}
    heads_by_sc: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    k_lat = max(int(config.stalk_dim), 8)
    d_an = float(config.analysis_depth_pct)
    d_l0 = float(config.layer0_depth_pct)

    for s_idx, sc in enumerate(scenarios):
        graph = extract_state_to_state_graph(sc)
        base_anchors = graph["base_anchor_indices"]
        s2s_edges = graph["s2s_edges"]
        n_anchors = sc.n_anchors
        n_base = int(base_anchors.shape[0])
        n_actions = len(sc.action_labels)  # type: ignore[arg-type]
        cands = sc.prompts[0].candidate_answers
        n_cands = len(cands)
        cand_to_idx = {c: i for i, c in enumerate(cands)}
        anchor_to_local = {int(u): i for i, u in enumerate(base_anchors.tolist())}

        sc_rng = np.random.default_rng(seed * 1009 + s_idx * 173 + 31)

        # Well-separated class prototypes in R^{k_lat}.
        raw_proto = sc_rng.standard_normal((n_cands, k_lat))
        if n_cands <= k_lat:
            q_p, _ = np.linalg.qr(raw_proto.T, mode="reduced")
            protos = q_p.T * 1.4
        else:
            norms = np.maximum(np.linalg.norm(raw_proto, axis=1, keepdims=True), 1e-12)
            protos = (raw_proto / norms) * 1.4

        base_cls = np.asarray(
            [cand_to_idx[sc.prompts[int(u)].target_answer] for u in base_anchors.tolist()],
            dtype=np.int64,
        )

        # Build coherent latent state vectors Z_base (n_base, k_lat) obeying orthogonal
        # action dynamics on s2s_edges while linearly encoding target_answer class!
        z_base = protos[base_cls] + sc_rng.normal(0.0, 0.35, size=(n_base, k_lat))
        e_src_loc = np.asarray(
            [anchor_to_local[int(u0)] for u0 in s2s_edges[:, 0].tolist()], dtype=np.int64
        )
        e_act = s2s_edges[:, 1].astype(np.int64)
        e_dst_loc = np.asarray(
            [anchor_to_local[int(u1)] for u1 in s2s_edges[:, 2].tolist()], dtype=np.int64
        )

        for _it in range(18):
            z_base = z_base - np.mean(z_base, axis=0, keepdims=True)
            row_rms = float(np.sqrt(np.mean(z_base * z_base)))
            if row_rms > 1e-12:
                z_base /= row_rms
            fit = fit_action_sheaf_operators(
                z_base[e_src_loc], z_base[e_dst_loc], e_act, n_actions, action_center=False
            )
            q_ops = fit["operators"]

            acc_num = np.zeros_like(z_base)
            acc_cnt = np.zeros((n_base, 1), dtype=np.float64)
            for ei in range(e_src_loc.shape[0]):
                u0_l = int(e_src_loc[ei])
                a_i = int(e_act[ei])
                u1_l = int(e_dst_loc[ei])
                acc_num[u1_l] += z_base[u0_l] @ q_ops[a_i].T
                acc_cnt[u1_l, 0] += 1.0
                acc_num[u0_l] += z_base[u1_l] @ q_ops[a_i]
                acc_cnt[u0_l, 0] += 1.0

            has_deg = acc_cnt[:, 0] > 0.0
            z_dyn = z_base.copy()
            z_dyn[has_deg] = acc_num[has_deg] / acc_cnt[has_deg]
            z_base = 0.60 * z_dyn + 0.40 * protos[base_cls]

        z_base = z_base - np.mean(z_base, axis=0, keepdims=True)
        z_base /= max(float(np.sqrt(np.mean(z_base * z_base))), 1e-12)

        # Solve ridge-calibrated readout weights W_lat (k_lat, n_cands) from Z_base -> class logits.
        y_oh = np.zeros((n_base, n_cands), dtype=np.float64)
        y_oh[np.arange(n_base), base_cls] = 1.0
        w_lat = np.linalg.solve(
            z_base.T @ z_base + 0.25 * np.eye(k_lat, dtype=np.float64),
            z_base.T @ y_oh,
        )
        # Scale logits for realistic base accuracy (~0.80) and bounded Shannon entropy (~0.8-1.5).
        w_lat *= 5.5

        activations_by_sc[sc.scenario_id] = {}
        heads_by_sc[sc.scenario_id] = {}

        # Surface distractor latent for Layer-0 (independent of state-transition dynamics).
        z_l0_surf = sc_rng.standard_normal((n_anchors, k_lat))

        for m_idx, model in enumerate(models):
            m_rng = np.random.default_rng(
                seed * 7919 + s_idx * 211 + m_idx * 997 + 13
            )
            dim = _mock_hidden_dim(model, m_idx)
            # Distinct Haar-random orthonormal embedding W_body: R^{k_lat} -> R^{dim}.
            w_body, _ = np.linalg.qr(m_rng.standard_normal((dim, k_lat)), mode="reduced")
            w_l0, _ = np.linalg.qr(m_rng.standard_normal((dim, k_lat)), mode="reduced")

            # Orthogonal complement basis for adversarial lexical offsets.
            q_full, _ = np.linalg.qr(m_rng.standard_normal((dim, dim)))
            # Project out span(w_body) from distractor vectors so lexical offsets sit cleanly
            # in the orthogonal complement + mild stalk shift.
            def _make_offset(norm_val: float) -> np.ndarray:
                v = m_rng.standard_normal(dim)
                v = v - w_body @ (w_body.T @ v)
                nrm = float(np.linalg.norm(v))
                if nrm <= 1e-12:
                    v = q_full[:, -1]
                    nrm = float(np.linalg.norm(v))
                return (v / nrm) * norm_val

            # Large anisotropy mean carrier (~10x signal RMS).
            mu_base = _make_offset(10.0 * math.sqrt(float(k_lat)))
            # Distinct per-action lexical offsets (~5x signal RMS).
            action_offsets = [
                _make_offset(5.0 * math.sqrt(float(k_lat))) for _ in range(n_actions)
            ]

            h_d75 = np.zeros((n_anchors, dim), dtype=np.float64)
            for b_l, u0 in enumerate(base_anchors.tolist()):
                h_d75[int(u0)] = (
                    mu_base
                    + (z_base[b_l] @ w_body.T)
                    + m_rng.normal(0.0, 0.04, size=(dim,))
                )
                for a_i in range(n_actions):
                    act_anc = int(u0) + 1 + a_i
                    # On unsteered action prompts, model stays partially stuck near z_base[b_l]
                    # with large lexical offset action_offsets[a_i].
                    h_d75[act_anc] = (
                        mu_base
                        + action_offsets[a_i]
                        + (0.55 * z_base[b_l] @ w_body.T)
                        + m_rng.normal(0.0, 0.08, size=(dim,))
                    )

            h_d0 = (
                mu_base[None, :] * 1.5
                + (z_l0_surf @ w_l0.T) * 0.6
                + m_rng.normal(0.0, 0.05, size=(n_anchors, dim))
            )

            # Linear readout head in ambient R^dim: W_head = w_body @ w_lat + orthogonal lexical bias
            # so unremoved action lexical offsets degrade Mode B readout (testing Formula B2 vs B1!).
            w_head = w_body @ w_lat  # (dim, n_cands)
            lex_bias_dir = np.mean(np.stack(action_offsets, axis=0), axis=0)
            lex_norm = float(np.linalg.norm(lex_bias_dir))
            if lex_norm > 1e-12:
                lex_unit = lex_bias_dir / lex_norm
                # Project orthogonal lexical shift onto a fixed distractor candidate logit.
                distractor_weights = np.zeros((n_cands,), dtype=np.float64)
                distractor_weights[0] = 0.25
                distractor_weights[1 % n_cands] = -0.25
                w_head = w_head + np.outer(lex_unit, distractor_weights)
            b_head = -(mu_base @ w_head)

            activations_by_sc[sc.scenario_id][model.body_id] = {
                d_l0: h_d0,
                d_an: h_d75,
            }
            heads_by_sc[sc.scenario_id][model.body_id] = {
                "w_head": w_head,
                "b_head": b_head,
            }

    return activations_by_sc, heads_by_sc


def _calibrate_mock_head_from_loaded_activations(
    sc: ScenarioSpec,
    x_d75: np.ndarray,
    *,
    stalk_dim: int,
) -> dict[str, np.ndarray]:
    """Fit a deterministic linear readout head from loaded d75 base states for ``--mock-models``."""
    graph = extract_state_to_state_graph(sc)
    base_anchors = graph["base_anchor_indices"]
    cands = sc.prompts[0].candidate_answers
    n_cands = len(cands)
    cand_to_idx = {c: i for i, c in enumerate(cands)}
    base_cls = np.asarray(
        [cand_to_idx[sc.prompts[int(u)].target_answer] for u in base_anchors.tolist()],
        dtype=np.int64,
    )

    x_base = x_d75[base_anchors]
    mu_base = np.mean(x_base, axis=0)
    xc = x_base - mu_base[None, :]
    scale = max(float(np.max(np.abs(xc))), 1e-12)
    _, _, vt = np.linalg.svd(xc / scale, full_matrices=False)
    r_eff = min(int(stalk_dim), int(vt.shape[0]))
    v_k = vt[:r_eff].T
    z_base = xc @ v_k
    z_rms = max(float(np.sqrt(np.mean(z_base * z_base))), 1e-12)
    z_n = z_base / z_rms

    y_oh = np.zeros((base_anchors.shape[0], n_cands), dtype=np.float64)
    y_oh[np.arange(base_anchors.shape[0]), base_cls] = 1.0
    w_lat = np.linalg.solve(
        z_n.T @ z_n + 0.5 * np.eye(r_eff, dtype=np.float64),
        z_n.T @ y_oh,
    )
    w_head = (v_k @ w_lat) * (4.5 / z_rms)
    b_head = -(mu_base @ w_head)
    return {"w_head": w_head, "b_head": b_head}


def _mock_logits_to_cand_lp_and_ent(
    h_2d: np.ndarray,
    w_head: np.ndarray,
    b_head: np.ndarray,
    *,
    vocab_pad_mass: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy linear tail readout returning finite candidate log-probs and Shannon entropy."""
    logits_c = (h_2d @ w_head) + b_head[None, :]
    # Include a small background-vocab logit bucket so candidate log-probs & full entropy behave realistically.
    bg_logit = np.mean(logits_c, axis=1, keepdims=True) + math.log(
        max(vocab_pad_mass, 1e-6)
    )
    full_logits = np.concatenate([logits_c, bg_logit], axis=1)
    max_l = np.max(full_logits, axis=1, keepdims=True)
    shifted = full_logits - max_l
    log_z = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - log_z
    probs = np.exp(log_probs)
    ent_terms = np.where(probs > 0.0, probs * log_probs, 0.0)
    entropies = np.maximum(-np.sum(ent_terms, axis=1), 0.0).astype(np.float32)
    cand_lp = log_probs[:, : logits_c.shape[1]].astype(np.float32)
    return cand_lp, entropies


def _run_model_mock(
    model_spec: ModelSpec,
    all_models: Sequence[ModelSpec],
    scenarios: Sequence[ScenarioSpec],
    activations_by_scenario: Mapping[str, Mapping[str, Mapping[float, np.ndarray]]],
    heads_by_scenario: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
    *,
    shards_dir: Path,
    config: SheafSteerConfig,
    config_signature: str,
    resume: bool,
    seed: int,
    force_full_hook: bool,
    include_followup_controls: bool = True,
    followup_only: bool = False,
    base_shards_root: Path | None = None,
    base_config_signature: str | None = None,
) -> dict[str, Any]:
    """Pure-NumPy deterministic mock steering runner (ZERO torch/transformers imports)."""
    t_model0 = time.perf_counter()
    model_dir = shards_dir / model_spec.body_id
    model_dir.mkdir(parents=True, exist_ok=True)
    body_families = {m.body_id: m.family for m in all_models}
    donor_ids = [m.body_id for m in all_models if m.body_id != model_spec.body_id]

    file_entries: dict[str, dict[str, str]] = {}
    cache_hits = 0
    executed_count = 0

    for sc in scenarios:
        t_sc0 = time.perf_counter()
        st_path = model_dir / f"{sc.scenario_id}.safetensors"
        meta_path = model_dir / f"{sc.scenario_id}.json"
        file_entries[sc.scenario_id] = {
            "safetensors": f"{model_spec.body_id}/{sc.scenario_id}.safetensors",
            "metadata": f"{model_spec.body_id}/{sc.scenario_id}.json",
        }

        plan = build_scenario_steering_plan(
            sc,
            activations_by_scenario[sc.scenario_id],
            model_spec.body_id,
            donor_ids,
            body_families=body_families,
            config=config,
            seed=seed,
        )
        if include_followup_controls:
            plan = augment_steering_plan_with_followup_controls(
                plan,
                sc,
                activations_by_scenario[sc.scenario_id],
                model_spec.body_id,
                donor_ids,
                config=config,
                seed=seed,
            )
        exp_keys = _expected_shard_tensor_keys(plan)
        if resume:
            c_meta = _try_load_valid_steer_cache(
                st_path,
                meta_path,
                expected_config_signature=config_signature,
                model=model_spec,
                scenario=sc,
                expected_keys=exp_keys,
            )
            if c_meta is not None:
                cache_hits += 1
                continue

        x_tgt_d75 = activations_by_scenario[sc.scenario_id][model_spec.body_id][
            float(config.analysis_depth_pct)
        ]
        head = heads_by_scenario[sc.scenario_id][model_spec.body_id]
        w_head = head["w_head"]
        b_head = head["b_head"]

        sched_a = (
            _filter_schedule_for_followup_only(plan["mode_a_schedule"])
            if followup_only
            else plan["mode_a_schedule"]
        )
        sched_a2s = (
            _filter_schedule_for_followup_only(plan["mode_a2s_schedule"])
            if (followup_only and len(plan["mode_a2s_schedule"]) > 0)
            else plan["mode_a2s_schedule"]
        )
        sched_b = (
            _filter_schedule_for_followup_only(plan["mode_b_schedule"])
            if followup_only
            else plan["mode_b_schedule"]
        )

        new_tensors: dict[str, np.ndarray] = {}
        # Evaluate Mode A.
        h_ma = x_tgt_d75[plan["mode_a_prompt_anchors"]]
        for cond, a_val in sched_a:
            tag = alpha_to_tag(a_val)
            h_eval = (
                h_ma
                if (cond == "no_intervention" or a_val == 0.0)
                else h_ma + float(a_val) * plan["mode_a_deltas"][cond]
            )
            c_lp, c_ent = _mock_logits_to_cand_lp_and_ent(h_eval, w_head, b_head)
            new_tensors[f"mode_a__{cond}__a{tag}__cand_lp"] = c_lp
            new_tensors[f"mode_a__{cond}__a{tag}__ent"] = c_ent

        # Evaluate Mode A 2-step bonus.
        if len(sched_a2s) > 0:
            h_a2s = x_tgt_d75[plan["two_step_prompt_anchors"]]
            for cond, a_val in sched_a2s:
                tag = alpha_to_tag(a_val)
                h_eval = (
                    h_a2s
                    if (cond == "no_intervention" or a_val == 0.0)
                    else h_a2s + float(a_val) * plan["mode_a2s_deltas"][cond]
                )
                c_lp, c_ent = _mock_logits_to_cand_lp_and_ent(h_eval, w_head, b_head)
                new_tensors[f"mode_a2s__{cond}__a{tag}__cand_lp"] = c_lp
                new_tensors[f"mode_a2s__{cond}__a{tag}__ent"] = c_ent

        # Evaluate Mode B.
        h_mb = x_tgt_d75[plan["mode_b_prompt_anchors"]]
        for cond, a_val in sched_b:
            tag = alpha_to_tag(a_val)
            h_eval = (
                h_mb
                if (cond == "no_intervention" or a_val == 0.0)
                else h_mb + float(a_val) * plan["mode_b_deltas"][cond]
            )
            c_lp, c_ent = _mock_logits_to_cand_lp_and_ent(h_eval, w_head, b_head)
            new_tensors[f"mode_b__{cond}__a{tag}__cand_lp"] = c_lp
            new_tensors[f"mode_b__{cond}__a{tag}__ent"] = c_ent

        if followup_only:
            if base_shards_root is None:
                raise ValueError("base_shards_root is required when followup_only=True.")
            b_st_path = base_shards_root / model_spec.body_id / f"{sc.scenario_id}.safetensors"
            b_meta_path = base_shards_root / model_spec.body_id / f"{sc.scenario_id}.json"
            base_tensors, base_meta = load_activation_bundle(
                b_st_path,
                metadata_path=b_meta_path,
                expected_config_signature=base_config_signature,
            )
            zero_tag = alpha_to_tag(0.0)
            hook_tol = float(config.gate_max_hook_logit_diff_fp32)
            max_ni_diff = 0.0
            mean_ni_diffs: list[float] = []
            for prefix, has_mode in (
                ("mode_a", True),
                ("mode_a2s", len(sched_a2s) > 0),
                ("mode_b", True),
            ):
                if not has_mode:
                    continue
                ni_key = f"{prefix}__no_intervention__a{zero_tag}__cand_lp"
                if ni_key not in base_tensors:
                    raise ValueError(
                        f"Base shard {b_st_path} missing {ni_key!r} for parity verification."
                    )
                abs_diff = np.abs(
                    new_tensors[ni_key]
                    - np.asarray(base_tensors[ni_key], dtype=np.float32)
                )
                diff_ni = float(np.max(abs_diff))
                max_ni_diff = max(max_ni_diff, diff_ni)
                mean_ni_diffs.append(float(np.mean(abs_diff)))
            mean_ni_diff = float(np.mean(mean_ni_diffs)) if mean_ni_diffs else 0.0
            if (not math.isfinite(max_ni_diff)) or max_ni_diff > hook_tol:
                raise RuntimeError(
                    f"Follow-up no_intervention parity failed on ({model_spec.body_id}, {sc.scenario_id}): "
                    f"diff={max_ni_diff:.3e} > tol={hook_tol:.3e}."
                )

            tensors = dict(base_tensors)
            for k_new, v_new in new_tensors.items():
                if "__no_intervention__" in k_new:
                    continue
                tensors[k_new] = v_new

            meta = dict(base_meta)
            meta["config_signature"] = config_signature
            meta["followup_only_merged"] = True
            meta["base_config_signature"] = base_meta.get("config_signature")
            meta["followup_no_intervention_max_cand_lp_diff"] = float(max_ni_diff)
            meta["followup_no_intervention_mean_cand_lp_diff"] = float(mean_ni_diff)
            meta["followup_conditions_added"] = sorted(
                c
                for c, _ in (sched_a + sched_a2s + sched_b)
                if c != "no_intervention"
            )
            meta["followup_elapsed_sec"] = float(time.perf_counter() - t_sc0)
        else:
            idx_tensors = _candidate_index_arrays_for_plan(sc, plan)
            tensors = dict(idx_tensors)
            tensors.update(new_tensors)

            # Base native accuracy on base anchors.
            base_anchors = plan["base_anchor_indices"]
            base_lp_all, _ = _mock_logits_to_cand_lp_and_ent(
                x_tgt_d75[base_anchors], w_head, b_head
            )
            cands = sc.prompts[0].candidate_answers
            cand_to_idx = {c: i for i, c in enumerate(cands)}
            base_true = np.asarray(
                [cand_to_idx[sc.prompts[int(u)].target_answer] for u in base_anchors.tolist()],
                dtype=np.int64,
            )
            base_native_correct = (np.argmax(base_lp_all, axis=1) == base_true).astype(
                np.float32
            )
            tensors["base_native_correct"] = base_native_correct

            meta = {
                "schema_version": SHEAF_STEER_SHARD_SCHEMA_VERSION,
                "analysis_version": SHEAF_STEER_ANALYSIS_VERSION,
                "config_signature": config_signature,
                "body_id": model_spec.body_id,
                "hf_model_id": model_spec.hf_model_id,
                "body_family": model_spec.family,
                "donor_body_ids": donor_ids,
                "donor_pair_directions": plan["donor_pair_directions"],
                "scenario_id": sc.scenario_id,
                "algebra_class": sc.algebra_class,
                "n_layers": 24,
                "injection_layer_index": 18,
                "analysis_depth_pct": float(config.analysis_depth_pct),
                "alpha_grid": [float(a) for a in config.alpha_grid],
                "primary_alpha": float(config.primary_alpha),
                "base_native_acc": float(np.mean(base_native_correct)),
                "hygiene": plan["hygiene"],
                "hook_fidelity": {
                    "max_hook_logit_abs_diff": 0.0,
                    "min_shard_cosine": 1.0,
                    "used_fallback_hook": bool(force_full_hook),
                    "force_full_hook": bool(force_full_hook),
                    "dtype_used": "mock_float32",
                    "arch_style": "mock_linear_tail",
                },
                "mock_model": True,
                "elapsed_sec": float(time.perf_counter() - t_sc0),
            }
        save_activation_bundle(st_path, tensors, meta, metadata_path=meta_path)
        executed_count += 1

    return {
        "model_summary": {
            "body_id": model_spec.body_id,
            "hf_model_id": model_spec.hf_model_id,
            "family": model_spec.family,
            "dtype_used": "mock_float32",
            "device_used": "cpu_mock",
            "peak_vram_mb": None,
            "elapsed_sec": float(time.perf_counter() - t_model0),
            "cache_hits": int(cache_hits),
            "executed_count": int(executed_count),
            "used_fallback_hook": bool(force_full_hook),
            "max_hook_logit_abs_diff": 0.0,
            "min_shard_cosine": 1.0,
        },
        "files": file_entries,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator & CLI
# ---------------------------------------------------------------------------


def run_sheaf_steer_stage1(
    *,
    output_dir: str | Path,
    exp17_activations_dir: str | Path | None = None,
    allow_artifacts_output: bool = False,
    mode: str = "pilot",
    models: Sequence[ModelSpec] = DEFAULT_MODELS,
    stalk_dim: int = 8,
    alt_stalk_dim: int = 16,
    primary_alpha: float = 1.0,
    alpha_grid: Sequence[float] = (0.0, 0.5, 1.0, 1.5, 2.0),
    include_two_step: bool = True,
    batch_size: int = 16,
    device: str = "auto",
    bf16: bool = False,
    resume: bool = False,
    seed: int = 17000,
    mock_models: bool = False,
    force_full_hook: bool = False,
    include_followup_controls: bool = True,
    followup_only: bool = False,
    base_shards_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Stage 1 active steering across all configured models and write manifest."""
    t0 = time.perf_counter()
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, (int, np.integer))
        or int(batch_size) < 1
    ):
        raise ValueError(f"batch_size must be an integer >= 1 (got {batch_size!r}).")
    if len(models) < 2:
        raise ValueError(f"models must specify at least 2 models (got {len(models)}).")
    if len({m.body_id for m in models}) != len(models):
        raise ValueError("models must have unique body_id values.")
    if not mock_models and exp17_activations_dir is None:
        raise ValueError(
            "--exp17-activations-dir is required unless --mock-models is enabled."
        )
    if followup_only and not include_followup_controls:
        raise ValueError("--followup-only requires follow-up controls to be enabled.")
    if followup_only and base_shards_dir is None:
        raise ValueError("--base-shards-dir is required when --followup-only is set.")

    out_path = validate_output_dir(
        output_dir, allow_artifacts_output=allow_artifacts_output
    )
    shards_dir = out_path / "steer_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    base_shards_root: Path | None = None
    base_config_sig: str | None = None
    if followup_only and base_shards_dir is not None:
        base_shards_root, base_manifest_path = _resolve_base_steer_manifest_path(
            base_shards_dir
        )
        if base_shards_root.resolve() == shards_dir.resolve():
            raise ValueError(
                "Refusing to overwrite --base-shards-dir in --followup-only mode; "
                "specify a separate --output-dir."
            )
        base_manifest = load_json_strict(base_manifest_path)
        base_config_sig = str(base_manifest.get("config_signature", ""))
        if not base_config_sig:
            raise ValueError(
                f"Base steering manifest at {base_manifest_path} is missing config_signature."
            )
        if str(base_manifest.get("mode", "")) != str(mode):
            raise ValueError(
                f"Mode mismatch between --followup-only ({mode!r}) and base manifest ({base_manifest.get('mode')!r})."
            )

    cfg = SheafSteerConfig(
        stalk_dim=int(stalk_dim),
        alt_stalk_dim=int(alt_stalk_dim),
        alpha_grid=tuple(float(a) for a in alpha_grid),
        primary_alpha=float(primary_alpha),
        include_two_step=bool(include_two_step),
        seed=int(seed),
    )

    scenarios = select_steer_scenarios_for_mode(mode, seed=int(seed))
    audit_report = audit_scenario_suite(
        scenarios,
        expected_n_anchors=scenarios[0].n_anchors,
        raise_on_failure=True,
    )

    required_depths = (float(cfg.layer0_depth_pct), float(cfg.analysis_depth_pct))
    heads_by_sc: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    if exp17_activations_dir is not None:
        activations_by_sc, exp17_sig = load_exp17_activations_for_scenarios(
            exp17_activations_dir,
            models,
            scenarios,
            depths=required_depths,
        )
        if mock_models:
            for sc in scenarios:
                heads_by_sc[sc.scenario_id] = {}
                for model in models:
                    heads_by_sc[sc.scenario_id][model.body_id] = (
                        _calibrate_mock_head_from_loaded_activations(
                            sc,
                            activations_by_sc[sc.scenario_id][model.body_id][
                                float(cfg.analysis_depth_pct)
                            ],
                            stalk_dim=int(cfg.stalk_dim),
                        )
                    )
    else:
        activations_by_sc, heads_by_sc = _build_planted_mock_activations_and_heads(
            models, scenarios, config=cfg, seed=int(seed)
        )
        exp17_sig = "mock_in_memory_v1"

    config_signature = compute_steer_config_signature(
        models=models,
        scenarios=scenarios,
        config=cfg,
        mode=mode,
        seed=int(seed),
        mock_models=bool(mock_models),
        bf16=bool(bf16),
        force_full_hook=bool(force_full_hook),
        exp17_config_signature=exp17_sig,
        include_followup_controls=bool(include_followup_controls),
    )

    print(
        f"[exp17d_sheaf_steer_run] mode={mode} scenarios={len(scenarios)} "
        f"models={[m.body_id for m in models]} k={cfg.stalk_dim}/{cfg.alt_stalk_dim} "
        f"alpha={cfg.primary_alpha} two_step={cfg.include_two_step} "
        f"followup={include_followup_controls} followup_only={followup_only} "
        f"mock={mock_models} resume={resume} sig={config_signature[:12]}",
        flush=True,
    )

    model_summaries: list[dict[str, Any]] = []
    files_map: dict[str, dict[str, dict[str, str]]] = {}

    for model in models:
        if mock_models:
            res = _run_model_mock(
                model,
                models,
                scenarios,
                activations_by_sc,
                heads_by_sc,
                shards_dir=shards_dir,
                config=cfg,
                config_signature=config_signature,
                resume=bool(resume),
                seed=int(seed),
                force_full_hook=bool(force_full_hook),
                include_followup_controls=bool(include_followup_controls),
                followup_only=bool(followup_only),
                base_shards_root=base_shards_root,
                base_config_signature=base_config_sig,
            )
        else:
            res = _run_model_hf(
                model,
                models,
                scenarios,
                activations_by_sc,
                shards_dir=shards_dir,
                config=cfg,
                config_signature=config_signature,
                batch_size=int(batch_size),
                device_arg=device,
                bf16=bool(bf16),
                resume=bool(resume),
                seed=int(seed),
                force_full_hook=bool(force_full_hook),
                include_followup_controls=bool(include_followup_controls),
                followup_only=bool(followup_only),
                base_shards_root=base_shards_root,
                base_config_signature=base_config_sig,
            )
        ms = res["model_summary"]
        model_summaries.append(ms)
        files_map[model.body_id] = res["files"]
        print(
            f"  -> {model.body_id:14s} ({model.family:11s}) | "
            f"hits={ms['cache_hits']} run={ms['executed_count']} | "
            f"hdiff={ms['max_hook_logit_abs_diff']:.2e} cos={ms['min_shard_cosine']:.4f} | "
            f"fallback={ms['used_fallback_hook']} t={ms['elapsed_sec']:.1f}s",
            flush=True,
        )

    manifest: dict[str, Any] = {
        "schema_version": SHEAF_STEER_MANIFEST_SCHEMA_VERSION,
        "shard_schema_version": SHEAF_STEER_SHARD_SCHEMA_VERSION,
        "analysis_version": SHEAF_STEER_ANALYSIS_VERSION,
        "config_signature": config_signature,
        "exp17_config_signature": exp17_sig,
        "mode": str(mode),
        "seed": int(seed),
        "mock_models": bool(mock_models),
        "bf16_requested": bool(bf16),
        "force_full_hook": bool(force_full_hook),
        "include_followup_controls": bool(include_followup_controls),
        "followup_only": bool(followup_only),
        "base_shards_dir": None if base_shards_root is None else str(base_shards_root),
        "config": cfg.to_dict(),
        "models": model_summaries,
        "scenarios": [
            {
                "scenario_id": sc.scenario_id,
                "family": sc.family,
                "split": sc.split,
                "algebra_class": sc.algebra_class,
                "n_anchors": int(sc.n_anchors),
            }
            for sc in scenarios
        ],
        "files": files_map,
        "scenario_audit": audit_report,
        "aggregate_stats": {
            "total_elapsed_sec": float(time.perf_counter() - t0),
            "total_cache_hits": int(sum(int(m["cache_hits"]) for m in model_summaries)),
            "total_executed": int(sum(int(m["executed_count"]) for m in model_summaries)),
            "max_hook_logit_abs_diff": max(
                (float(m["max_hook_logit_abs_diff"]) for m in model_summaries),
                default=0.0,
            ),
            "min_shard_cosine": min(
                (float(m["min_shard_cosine"]) for m in model_summaries),
                default=1.0,
            ),
        },
    }
    manifest_path = save_json_atomic(shards_dir / "manifest.json", manifest)
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 1 of exp17d: Active Cross-Architecture Orthogonal Sheaf Steering Runner."
    )
    parser.add_argument(
        "--exp17-activations-dir",
        type=str,
        default=None,
        help="Path to frozen exp17 activations directory containing manifest.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/exp17d_sheaf_steer",
        help="Output directory for steer_shards/ and manifest.json.",
    )
    parser.add_argument(
        "--allow-artifacts-output",
        action="store_true",
        help="Explicitly allow writing under an 'artifacts' path segment.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("full", "pilot", "quick"),
        default="pilot",
        help="Scenario subset: full (16 primary), pilot (4), or quick (2).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated body_id=hf_repo_id:family overrides.",
    )
    parser.add_argument("--stalk-dim", type=int, default=8)
    parser.add_argument("--alt-stalk-dim", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=17000)
    parser.add_argument("--mock-models", action="store_true")
    parser.add_argument("--no-two-step", action="store_true")
    parser.add_argument("--force-full-hook", action="store_true")
    parser.add_argument(
        "--no-followup-controls",
        dest="include_followup_controls",
        action="store_false",
        default=True,
        help="Disable pure_zero_out and haar_random_gauge_null follow-up controls.",
    )
    parser.add_argument(
        "--followup-only",
        action="store_true",
        help="Evaluate only follow-up controls + no_intervention parity and merge with --base-shards-dir.",
    )
    parser.add_argument(
        "--base-shards-dir",
        type=str,
        default=None,
        help="Read-only base steer_shards directory to merge with in --followup-only mode.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    models = parse_models_arg(args.models)
    run_sheaf_steer_stage1(
        output_dir=args.output_dir,
        exp17_activations_dir=args.exp17_activations_dir,
        allow_artifacts_output=bool(args.allow_artifacts_output),
        mode=args.mode,
        models=models,
        stalk_dim=int(args.stalk_dim),
        alt_stalk_dim=int(args.alt_stalk_dim),
        include_two_step=not bool(args.no_two_step),
        batch_size=int(args.batch_size),
        device=args.device,
        bf16=bool(args.bf16),
        resume=bool(args.resume),
        seed=int(args.seed),
        mock_models=bool(args.mock_models),
        force_full_hook=bool(args.force_full_hook),
        include_followup_controls=bool(args.include_followup_controls),
        followup_only=bool(args.followup_only),
        base_shards_dir=args.base_shards_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
