"""Stage 2 pure-NumPy confirmatory analyzer CLI for ``exp17e``.

Loads frozen read-only Stage 1A activation shards and Stage 1B steering shards
(plus optional separated 12-scenario chat-template control shards), evaluates
passive ``d75%`` / ``d0%`` dual-kernel Ridge probes, passive ``s2s`` rollout
slices, causal steering metrics (``TRUE_PUSH``, ``margin_flip``, ``ddof=1``
alongside ``ddof=0``, ``pair_weighted`` and ``target_shard`` aggregations),
``ghost.eval.stats_audit`` rigor checks, pre-registered gates ``E17E-G1..G5``,
and Double Dissociation Branch ``A``-``E`` / ``INDETERMINATE`` classification.

Writes strict atomic ``summary.json`` (``allow_nan=False``) and renders 4 P-6
300-DPI PNG figures + standalone ``report.html`` (or preserves ``summary.json``
byte-for-byte under ``--render-only``).

Hard invariants (INV-1 / Local CPU Isolation):
- ZERO imports of ``torch``, ``transformers``, ``scipy``, ``sklearn``, or ``pickle``.
- ZERO bare ``assert`` statements (raises explicit ``ValueError`` / ``FileNotFoundError``).
- ZERO hardcoded model IDs, scenario IDs, or threshold overrides.
- Refuses to write under any ``artifacts`` path segment unless
  ``--allow-artifacts-output`` is passed explicitly.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.exp17e_scenarios import (
    EXP17E_CONTROL_CONDITIONS,
    EXP17E_MIN_BASE_STATES,
    EXP17E_MIN_DOF_SUPPORT_RATIO,
    EXP17E_MIN_FOLD_EDGES_PER_ACTION,
    EXP17E_N_CV_FOLDS,
    EXP17E_PRIMARY_ALPHA,
    EXP17E_PRIMARY_STALK_DIM,
    EXP17E_SEED_BASE,
    EXP17E_STALK_DIMS,
    build_exp17e_scenarios,
    resolve_exp17e_cv_folds,
)
from ghost.core.sheaf import (
    conjugate_sheaf_operators,
    fit_action_sheaf_operators,
    fit_orthogonal_gauge,
)
from ghost.eval.stats_audit import (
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
from ghost.probe.io import load_activation_bundle, load_json_strict, save_json_atomic
from ghost.probe.projection import fit_predict_dual_ridge_fold
from ghost.probe.scenarios import ScenarioSpec
from ghost.probe.sheaf_steer import alpha_to_tag, compute_steer_condition_metrics
from ghost.probe.sheaf_transfer import (
    evaluate_operator_predictions,
    extract_state_to_state_graph,
)
from ghost.viz import render_all_exp17e_confirmatory_artifacts

EXP17E_SUMMARY_SCHEMA_VERSION: str = "exp17e_confirmatory_summary_v1"
EXP17E_ANALYSIS_VERSION: str = "exp17e_confirmatory_v1"
EXP17E_EXTRACT_MANIFEST_SCHEMA_VERSION: str = "exp17e_extract_manifest_v1"
EXP17E_STEER_MANIFEST_SCHEMA_VERSION: str = "exp17e_steer_manifest_v1"

_EPS: float = 1e-12
_SCALE_EPS: float = 1e-15

_STEER_METRIC_KEYS: tuple[str, ...] = (
    "true_push",
    "true_push_all",
    "margin_flip",
    "margin_flip_all",
    "softmax_spillover",
    "softmax_spillover_all",
    "target_logprob_gain",
    "target_logprob_mean",
    "flip_target_cand_acc",
    "target_cand_acc",
    "flip_base_cand_acc",
    "base_cand_acc",
    "mean_entropy",
    "entropy_shift_abs",
    "mean_cand_kl_vs_base",
)

_SYMMETRIC_CONTROLS_5: tuple[str, ...] = (
    "pure_zero_out",
    "haar_random_gauge_null",
    "rewired_action_null",
    "unaligned_donor",
    "layer0_donor_transfer",
)


# ---------------------------------------------------------------------------
# Output Guard & Basic Clean Numeric Helpers
# ---------------------------------------------------------------------------


def validate_output_dir(
    output_dir: str | Path,
    *,
    allow_artifacts_output: bool = False,
) -> Path:
    """Reject writing under any ``artifacts`` path segment unless explicitly allowed."""
    out_path = Path(output_dir)
    if any(part.lower() == "artifacts" for part in out_path.parts) and not allow_artifacts_output:
        raise ValueError(
            f"Refusing to write outputs under 'artifacts' ({out_path}) without "
            "--allow-artifacts-output. Use a temporary directory or pass "
            "--allow-artifacts-output explicitly."
        )
    return out_path


def _clean_float(val: float) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Expected finite float, got {val!r}.")
    return 0.0 if fval == 0.0 else fval


def _mean_ddof0_ddof1(values: Sequence[float]) -> dict[str, Any]:
    if len(values) == 0:
        return {
            "n": 0,
            "mean": 0.0,
            "std_ddof0": 0.0,
            "sample_std_unbiased": 0.0,
        }
    arr = np.asarray(values, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Cannot summarize non-finite numeric values.")
    return {
        "n": int(arr.shape[0]),
        "mean": _clean_float(float(np.mean(arr))),
        "std_ddof0": _clean_float(float(np.std(arr, ddof=0))),
        "sample_std_unbiased": _clean_float(sample_std_unbiased(arr)),
    }


def _safe_mean(values: Sequence[float]) -> float:
    if len(values) == 0:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Non-finite values in _safe_mean.")
    return _clean_float(float(np.mean(arr)))


def _resolve_existing_path(raw_path: str | Path, manifest_dir: Path) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p
    cand = manifest_dir / p
    if cand.is_file():
        return cand
    cand_name = manifest_dir / p.name
    if cand_name.is_file():
        return cand_name
    raise FileNotFoundError(f"Could not locate shard file {raw_path!r} relative to {manifest_dir}.")


def _resolve_stage1a_dir(
    *,
    run_dir: str | Path | None,
    stage1a_dir: str | Path | None,
) -> Path:
    if stage1a_dir is not None:
        base = Path(stage1a_dir)
        if (base / "manifest.json").is_file():
            return base
        if (base / "stage1a_activations" / "manifest.json").is_file():
            return base / "stage1a_activations"
        raise FileNotFoundError(f"Stage 1A manifest.json not found under {base}.")
    if run_dir is not None:
        base = Path(run_dir)
        if (base / "stage1a_activations" / "manifest.json").is_file():
            return base / "stage1a_activations"
        if (base / "manifest.json").is_file():
            return base
        raise FileNotFoundError(
            f"Stage 1A manifest.json not found under {base / 'stage1a_activations'} or {base}."
        )
    raise ValueError("Either --stage1a-dir or --run-dir must be provided unless --render-only is set.")


def _resolve_stage1b_dir(
    *,
    run_dir: str | Path | None,
    stage1b_dir: str | Path | None,
) -> Path:
    if stage1b_dir is not None:
        base = Path(stage1b_dir)
        if (base / "manifest.json").is_file():
            return base
        if (base / "stage1b_steer_shards" / "manifest.json").is_file():
            return base / "stage1b_steer_shards"
        raise FileNotFoundError(f"Stage 1B manifest.json not found under {base}.")
    if run_dir is not None:
        base = Path(run_dir)
        if (base / "stage1b_steer_shards" / "manifest.json").is_file():
            return base / "stage1b_steer_shards"
        raise FileNotFoundError(
            f"Stage 1B manifest.json not found under {base / 'stage1b_steer_shards'}."
        )
    raise ValueError("Either --stage1b-dir or --run-dir must be provided unless --render-only is set.")


def _resolve_optional_subdir(
    explicit_dir: str | Path | None,
    run_dir: str | Path | None,
    default_name: str,
) -> Path | None:
    if explicit_dir is not None:
        p = Path(explicit_dir)
        if (p / "manifest.json").is_file():
            return p
        if (p / default_name / "manifest.json").is_file():
            return p / default_name
        raise FileNotFoundError(f"Expected manifest.json under {p} (or {p / default_name}).")
    if run_dir is not None:
        cand = Path(run_dir) / default_name
        if (cand / "manifest.json").is_file():
            return cand
    return None


# ---------------------------------------------------------------------------
# Dynamic Model Role Resolution & Scenario Reconstruction
# ---------------------------------------------------------------------------


def resolve_model_roles_from_manifest(
    models_list: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Dynamically resolve SSM donor, TF-Base, TF-Instruct, and Base-Instruct pairs."""
    if isinstance(models_list, (str, bytes)) or not isinstance(models_list, Sequence) or len(models_list) < 2:
        raise ValueError("manifest['models'] must contain at least 2 model entries.")

    entries: list[dict[str, Any]] = []
    body_families: dict[str, str] = {}
    role_by_body: dict[str, str] = {}
    pair_group_by_body: dict[str, str | None] = {}
    hf_id_by_body: dict[str, str] = {}

    for idx, raw in enumerate(models_list):
        if not isinstance(raw, Mapping) or "body_id" not in raw:
            raise ValueError(f"manifest['models'][{idx}] missing 'body_id'.")
        bid = str(raw["body_id"])
        fam = str(raw.get("family", "")).strip().lower()
        role_raw = raw.get("role")
        pg_raw = raw.get("pair_group")
        hf_id = str(raw.get("hf_model_id", bid))

        if role_raw and str(role_raw).strip():
            role = str(role_raw).strip()
        elif fam == "ssm":
            role = "donor_ssm_base"
        elif "instruct" in bid.lower() or "instruct" in hf_id.lower():
            role = "target_tf_instruct"
        else:
            role = "target_tf_base"

        if not fam:
            fam = "ssm" if role == "donor_ssm_base" else "transformer"

        if pg_raw is not None and str(pg_raw).strip():
            pg: str | None = str(pg_raw).strip()
        elif role != "donor_ssm_base":
            pg = bid.lower().replace("_instruct", "").replace("-instruct", "")
        else:
            pg = None

        entry = {
            "body_id": bid,
            "hf_model_id": hf_id,
            "family": fam,
            "role": role,
            "pair_group": pg,
        }
        entries.append(entry)
        body_families[bid] = fam
        role_by_body[bid] = role
        pair_group_by_body[bid] = pg
        hf_id_by_body[bid] = hf_id

    ssm_donors = [e["body_id"] for e in entries if e["role"] == "donor_ssm_base"]
    tf_bases = [e["body_id"] for e in entries if e["role"] == "target_tf_base"]
    tf_instructs = [e["body_id"] for e in entries if e["role"] == "target_tf_instruct"]

    # Match Base <-> Instruct pairs by pair_group first, falling back to positional order.
    pairs: list[dict[str, str]] = []
    used_inst: set[str] = set()
    for b_id in tf_bases:
        b_pg = pair_group_by_body[b_id]
        matched_inst: str | None = None
        if b_pg is not None:
            for i_id in tf_instructs:
                if i_id not in used_inst and pair_group_by_body[i_id] == b_pg:
                    matched_inst = i_id
                    break
        if matched_inst is not None:
            used_inst.add(matched_inst)
            pairs.append(
                {
                    "pair_group": str(b_pg),
                    "base_body_id": b_id,
                    "instruct_body_id": matched_inst,
                }
            )

    remaining_bases = [b for b in tf_bases if all(p["base_body_id"] != b for p in pairs)]
    remaining_insts = [i for i in tf_instructs if i not in used_inst]
    for idx, (b_id, i_id) in enumerate(zip(remaining_bases, remaining_insts)):
        pairs.append(
            {
                "pair_group": str(pair_group_by_body[b_id] or f"pair_{idx}"),
                "base_body_id": b_id,
                "instruct_body_id": i_id,
            }
        )

    return {
        "all": entries,
        "body_ids": [e["body_id"] for e in entries],
        "body_families": body_families,
        "role_by_body": role_by_body,
        "pair_group_by_body": pair_group_by_body,
        "hf_id_by_body": hf_id_by_body,
        "ssm_donors": ssm_donors,
        "tf_bases": tf_bases,
        "tf_instructs": tf_instructs,
        "base_instruct_pairs": pairs,
    }


def _reconstruct_scenarios_from_manifest(
    manifest: Mapping[str, Any],
) -> tuple[ScenarioSpec, ...]:
    seed_raw = manifest.get("seed_base", manifest.get("seed", EXP17E_SEED_BASE))
    if isinstance(seed_raw, bool) or not isinstance(seed_raw, int):
        raise ValueError(f"manifest 'seed' must be an int (got {seed_raw!r}).")
    sc_entries = manifest.get("scenarios")
    if not isinstance(sc_entries, list) or len(sc_entries) == 0:
        raise ValueError("manifest.json is missing a non-empty 'scenarios' list.")

    suite = build_exp17e_scenarios(seed_base=seed_raw)
    by_id = {sc.scenario_id: sc for sc in suite}
    out: list[ScenarioSpec] = []
    for idx, entry in enumerate(sc_entries):
        if not isinstance(entry, Mapping) or "scenario_id" not in entry:
            raise ValueError(f"manifest['scenarios'][{idx}] missing 'scenario_id'.")
        sid = str(entry["scenario_id"])
        if sid not in by_id:
            raise ValueError(
                f"Scenario {sid!r} in manifest not found in build_exp17e_scenarios(seed_base={seed_raw})."
            )
        sc = by_id[sid]
        if "n_anchors" in entry and int(entry["n_anchors"]) != sc.n_anchors:
            raise ValueError(
                f"Scenario {sid!r} n_anchors mismatch ({entry['n_anchors']} != {sc.n_anchors})."
            )
        out.append(sc)
    return tuple(out)


# ---------------------------------------------------------------------------
# Stage 1A & Stage 1B Manifest + Shard Loaders
# ---------------------------------------------------------------------------


def load_stage1a_manifest_and_shards(
    stage1a_dir: str | Path,
) -> dict[str, Any]:
    """Load read-only Stage 1A activation manifest and shards."""
    root = Path(stage1a_dir)
    manifest_path = root / "manifest.json"
    manifest = load_json_strict(manifest_path)

    schema_ver = manifest.get("schema_version")
    if schema_ver != EXP17E_EXTRACT_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported Stage 1A manifest schema_version {schema_ver!r}; "
            f"expected {EXP17E_EXTRACT_MANIFEST_SCHEMA_VERSION!r}."
        )
    expected_sig = manifest.get("config_signature")
    expected_sig_str = str(expected_sig) if isinstance(expected_sig, str) and expected_sig else None

    models_raw = manifest.get("models")
    if not isinstance(models_raw, list) or len(models_raw) < 1:
        raise ValueError("Stage 1A manifest.json must list at least 1 model.")

    scenarios = _reconstruct_scenarios_from_manifest(manifest)
    shards_by_body_sc: dict[str, dict[str, dict[str, Any]]] = {}
    l0_diag_rows: list[dict[str, Any]] = []

    shards_raw = manifest.get("shards")
    files_raw = manifest.get("files")

    def _register_1a_shard(
        bid: str,
        sid: str,
        st_rel: str | Path,
        meta_rel: str | Path,
        entry: Mapping[str, Any],
    ) -> None:
        st_path = _resolve_existing_path(st_rel, root)
        meta_path = _resolve_existing_path(meta_rel, root)
        tensors, meta = load_activation_bundle(
            st_path,
            metadata_path=meta_path,
            expected_config_signature=expected_sig_str,
        )
        shards_by_body_sc.setdefault(bid, {})[sid] = {
            "tensors": tensors,
            "metadata": meta,
            "manifest_entry": dict(entry),
        }
        l0_cos = entry.get("l0_vs_hidden_states0_min_cos", meta.get("l0_vs_hidden_states0_min_cos"))
        l0_diff = entry.get("l0_vs_hidden_states0_max_abs_diff", meta.get("l0_vs_hidden_states0_max_abs_diff"))
        if l0_cos is not None or l0_diff is not None:
            l0_diag_rows.append(
                {
                    "body_id": bid,
                    "scenario_id": sid,
                    "l0_vs_hidden_states0_min_cos": float(l0_cos) if l0_cos is not None else None,
                    "l0_vs_hidden_states0_max_abs_diff": float(l0_diff) if l0_diff is not None else None,
                }
            )

    if isinstance(shards_raw, list) and len(shards_raw) > 0:
        for idx, entry in enumerate(shards_raw):
            if not isinstance(entry, Mapping):
                raise ValueError(f"Stage 1A manifest shards[{idx}] must be a mapping.")
            _register_1a_shard(
                str(entry["body_id"]),
                str(entry["scenario_id"]),
                entry["safetensors_path"],
                entry["json_path"],
                entry,
            )
    elif isinstance(files_raw, Mapping) and len(files_raw) > 0:
        for bid, sc_map in sorted(files_raw.items()):
            if not isinstance(sc_map, Mapping):
                continue
            for sid, entry in sorted(sc_map.items()):
                if not isinstance(entry, Mapping):
                    continue
                st_rel = entry.get("safetensors", entry.get("safetensors_path"))
                meta_rel = entry.get("metadata", entry.get("json_path"))
                if not st_rel or not meta_rel:
                    raise ValueError(
                        f"Stage 1A manifest files[{bid!r}][{sid!r}] missing safetensors/metadata path."
                    )
                _register_1a_shard(str(bid), str(sid), st_rel, meta_rel, entry)
    else:
        raise ValueError(
            "Stage 1A manifest.json must contain a non-empty 'shards' list or 'files' mapping."
        )

    return {
        "root": root,
        "manifest": manifest,
        "scenarios": scenarios,
        "shards_by_body_sc": shards_by_body_sc,
        "l0_diagnostics": l0_diag_rows,
    }


def load_stage1b_manifest_and_shards(
    stage1b_dir: str | Path,
) -> dict[str, Any]:
    """Load read-only Stage 1B steering manifest and shards."""
    root = Path(stage1b_dir)
    manifest_path = root / "manifest.json"
    manifest = load_json_strict(manifest_path)

    schema_ver = manifest.get("schema_version")
    if schema_ver != EXP17E_STEER_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported Stage 1B manifest schema_version {schema_ver!r}; "
            f"expected {EXP17E_STEER_MANIFEST_SCHEMA_VERSION!r}."
        )
    expected_sig = manifest.get("config_signature")
    expected_sig_str = str(expected_sig) if isinstance(expected_sig, str) and expected_sig else None

    models_raw = manifest.get("models")
    if not isinstance(models_raw, list) or len(models_raw) < 2:
        raise ValueError("Stage 1B manifest.json must list at least 2 models.")

    scenarios = _reconstruct_scenarios_from_manifest(manifest)
    shards_by_target_sc: dict[str, dict[str, dict[str, Any]]] = {}
    shards_raw = manifest.get("shards")
    files_raw = manifest.get("files")

    def _register_1b_shard(
        tid: str,
        sid: str,
        st_rel: str | Path,
        meta_rel: str | Path,
        entry: Mapping[str, Any],
    ) -> None:
        st_path = _resolve_existing_path(st_rel, root)
        meta_path = _resolve_existing_path(meta_rel, root)
        tensors, meta = load_activation_bundle(
            st_path,
            metadata_path=meta_path,
            expected_config_signature=expected_sig_str,
        )
        shards_by_target_sc.setdefault(tid, {})[sid] = {
            "tensors": tensors,
            "metadata": meta,
            "manifest_entry": dict(entry),
        }

    if isinstance(shards_raw, list) and len(shards_raw) > 0:
        for idx, entry in enumerate(shards_raw):
            if not isinstance(entry, Mapping):
                raise ValueError(f"Stage 1B manifest shards[{idx}] must be a mapping.")
            tid = str(entry.get("target_body_id", entry.get("body_id", "")))
            sid = str(entry["scenario_id"])
            if not tid or not sid:
                raise ValueError(f"Stage 1B manifest shards[{idx}] missing target_body_id or scenario_id.")
            _register_1b_shard(tid, sid, entry["safetensors_path"], entry["json_path"], entry)
    elif isinstance(files_raw, Mapping) and len(files_raw) > 0:
        for tid, sc_map in sorted(files_raw.items()):
            if not isinstance(sc_map, Mapping):
                continue
            for sid, entry in sorted(sc_map.items()):
                if not isinstance(entry, Mapping):
                    continue
                st_rel = entry.get("safetensors", entry.get("safetensors_path"))
                meta_rel = entry.get("metadata", entry.get("json_path"))
                if not st_rel or not meta_rel:
                    raise ValueError(
                        f"Stage 1B manifest files[{tid!r}][{sid!r}] missing safetensors/metadata path."
                    )
                _register_1b_shard(str(tid), str(sid), st_rel, meta_rel, entry)
    else:
        raise ValueError(
            "Stage 1B manifest.json must contain a non-empty 'shards' list or 'files' mapping."
        )

    return {
        "root": root,
        "manifest": manifest,
        "scenarios": scenarios,
        "shards_by_target_sc": shards_by_target_sc,
    }


# ---------------------------------------------------------------------------
# Stage 1A Passive Probes, Static Gauge Cosine, & Passive s2s Rollout Slices
# ---------------------------------------------------------------------------


def _encode_targets(scenario: ScenarioSpec) -> tuple[np.ndarray, int]:
    classes = tuple(sorted({p.target_answer for p in scenario.prompts}))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.asarray([cls_to_idx[p.target_answer] for p in scenario.prompts], dtype=np.int64)
    return y_idx, len(classes)


def _fit_train_svd_right_basis(x_train_centered: np.ndarray, stalk_dim: int) -> np.ndarray:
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


def _mean_rowwise_cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape[0] == 0:
        return 0.0
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    valid = (na > _SCALE_EPS) & (nb > _SCALE_EPS)
    cos = np.zeros((a.shape[0],), dtype=np.float64)
    if bool(np.any(valid)):
        dots = np.sum(a[valid] * b[valid], axis=1)
        cos[valid] = np.clip(dots / np.maximum(na[valid] * nb[valid], _SCALE_EPS), -1.0, 1.0)
    return _clean_float(float(np.mean(cos)))


def _resolve_folds_safe(
    scenario: ScenarioSpec,
    *,
    n_folds: int = EXP17E_N_CV_FOLDS,
    seed: int = 0,
) -> tuple[dict[str, Any], bool]:
    try:
        res = resolve_exp17e_cv_folds(
            scenario,
            n_folds=n_folds,
            seed=seed,
            min_edges_per_action=EXP17E_MIN_FOLD_EDGES_PER_ACTION,
        )
        return res, True
    except ValueError:
        res = resolve_exp17e_cv_folds(
            scenario,
            n_folds=n_folds,
            seed=seed,
            min_edges_per_action=1,
        )
        return res, False


def _evaluate_ridge_probe_cv(
    x: np.ndarray,
    y_idx: np.ndarray,
    n_classes: int,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
) -> float:
    preds_all = np.full(int(y_idx.shape[0]), -1, dtype=np.int64)
    for tr_idx, te_idx in folds:
        preds, _ = fit_predict_dual_ridge_fold(
            x[tr_idx],
            y_idx[tr_idx],
            x[te_idx],
            n_classes,
        )
        preds_all[te_idx] = preds
    return _clean_float(float(np.mean(preds_all == y_idx)))


def _build_s2s_fold_state(
    x_raw: np.ndarray,
    base_anchors: np.ndarray,
    tr_idx: np.ndarray,
    s2s_edges: np.ndarray,
    n_actions: int,
    stalk_dim: int,
) -> dict[str, Any]:
    tr_set = set(tr_idx.tolist())
    a2l = {int(a): i for i, a in enumerate(base_anchors.tolist())}
    tr_base_anchors = np.asarray(
        [int(a) for a in base_anchors.tolist() if int(a) in tr_set], dtype=np.int64
    )
    tr_base_loc = np.asarray([a2l[int(a)] for a in tr_base_anchors.tolist()], dtype=np.int64)

    mu_tr = np.mean(x_raw[tr_base_anchors], axis=0, keepdims=True)
    v_basis = _fit_train_svd_right_basis(x_raw[tr_base_anchors] - mu_tr, stalk_dim)
    z_base = _project_to_stalk_coords(x_raw[base_anchors] - mu_tr, v_basis, stalk_dim)
    s_tr = float(np.max(np.abs(z_base[tr_base_loc])))
    if math.isfinite(s_tr) and s_tr > _SCALE_EPS:
        z_base = z_base / s_tr

    tr_u, tr_a, tr_v = [], [], []
    for r in range(s2s_edges.shape[0]):
        u0, act, u1 = int(s2s_edges[r, 0]), int(s2s_edges[r, 1]), int(s2s_edges[r, 2])
        if u0 in tr_set and u1 in tr_set:
            tr_u.append(a2l[u0])
            tr_a.append(act)
            tr_v.append(a2l[u1])

    fit = fit_action_sheaf_operators(
        z_base[np.asarray(tr_u, dtype=np.int64)],
        z_base[np.asarray(tr_v, dtype=np.int64)],
        np.asarray(tr_a, dtype=np.int64),
        n_actions,
        action_center=False,
    )
    return {
        "z_base": z_base,
        "tr_base_loc": tr_base_loc,
        "anchor_to_local": a2l,
        "n_base": int(base_anchors.shape[0]),
        "operators": fit["operators"],
    }


def _evaluate_stage1a_probes_and_rollout(
    scenarios: Sequence[ScenarioSpec],
    shards_by_body_sc: Mapping[str, Mapping[str, Mapping[str, Any]]],
    roles_info: Mapping[str, Any],
    *,
    stalk_dim: int = EXP17E_PRIMARY_STALK_DIM,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute Stage 1A CV Ridge probes, passive s2s rollout slices, and Procrustes gauge cosines."""
    body_ids: list[str] = list(roles_info["body_ids"])
    ssm_donors: list[str] = list(roles_info["ssm_donors"])
    tf_bases: list[str] = list(roles_info["tf_bases"])
    tf_instructs: list[str] = list(roles_info["tf_instructs"])
    pairs: list[dict[str, str]] = list(roles_info["base_instruct_pairs"])

    slice_names = ("all_s2s_edges", "flip_only", "unknown_dst_only", "flip_and_unknown_dst")
    step_names = ("s2s_1step", "s2s_2step_non_returning")
    rollout_conds = ("self_sheaf", "cross_arch_transfer", "rewired_action_null", "identity")

    per_body_sc_probes: dict[str, dict[str, dict[str, float]]] = {bid: {} for bid in body_ids}
    per_sc_rollout: dict[str, dict[str, Any]] = {}
    fold_audit_rows: list[dict[str, Any]] = []
    min_fold_edges_seen: int | None = None
    min_support_seen: float | None = None
    all_folds_strict_ok = True

    # Accumulators for passive rollout slice summaries across (arm, body_or_pair)
    def _new_rollout_accum() -> dict[str, dict[str, dict[str, list[float]]]]:
        return {
            st: {
                sl: {
                    f"{c}__{m}": []
                    for c in rollout_conds
                    for m in ("cosine", "nn_acc", "decode_acc")
                }
                for sl in slice_names
            }
            for st in step_names
        }

    rollout_by_arm_body: dict[str, dict[str, dict[str, Any]]] = {
        arm: {bid: _new_rollout_accum() for bid in body_ids}
        for arm in ("all", "noncommutative", "commutative")
    }
    gauge_cos_by_kind_arm: dict[str, dict[str, dict[str, list[float]]]] = {
        kind: {
            arm: {"train_cos": [], "test_cos": []}
            for arm in ("all", "noncommutative", "commutative")
        }
        for kind in ("ssm_base_to_base", "ssm_base_to_instruct", "tf_base_to_tf_instruct")
    }

    for s_idx, sc in enumerate(scenarios):
        sid = sc.scenario_id
        arm = str(sc.algebra_class or sc.metadata.get("arm", "unknown"))
        if arm not in ("noncommutative", "commutative"):
            arm = "noncommutative"
        y_all, n_classes = _encode_targets(sc)
        cv_res, strict_ok = _resolve_folds_safe(sc, n_folds=EXP17E_N_CV_FOLDS, seed=seed)
        if not strict_ok:
            all_folds_strict_ok = False
        folds = cv_res["folds"]
        m_cnt = int(cv_res["min_edges_per_action"])
        dof_info = audit_orthogonal_dof_support(
            stalk_dim, float(m_cnt), min_support_ratio=EXP17E_MIN_DOF_SUPPORT_RATIO
        )
        s_rat = float(dof_info["support_ratio"])
        if min_fold_edges_seen is None or m_cnt < min_fold_edges_seen:
            min_fold_edges_seen = m_cnt
        if min_support_seen is None or s_rat < min_support_seen:
            min_support_seen = s_rat
        fold_audit_rows.append(
            {
                "scenario_id": sid,
                "arm": arm,
                "min_edges_per_action": m_cnt,
                "o8_support_ratio": s_rat,
                "underdetermined": bool(dof_info["underdetermined"]),
                "low_support_warning": bool(dof_info["low_support_warning"]),
                "strict_fold_guard_ok": bool(strict_ok),
            }
        )

        # Available bodies for this scenario
        avail_bodies = [bid for bid in body_ids if sid in shards_by_body_sc.get(bid, {})]
        if len(avail_bodies) == 0:
            continue

        # 1. Ridge probes per body (d75 & d0 via fit_predict_dual_ridge_fold)
        x_d75_by_body: dict[str, np.ndarray] = {}
        for bid in avail_bodies:
            tensors = shards_by_body_sc[bid][sid]["tensors"]
            probe_rec: dict[str, float] = {}
            for key_name, out_name in (
                ("emb__d75", "d75_ridge_probe_acc"),
                ("emb__d0", "d0_ridge_probe_acc"),
            ):
                if key_name in tensors:
                    arr = np.asarray(tensors[key_name], dtype=np.float64)
                    probe_rec[out_name] = _evaluate_ridge_probe_cv(arr, y_all, n_classes, folds)
                    if key_name == "emb__d75":
                        x_d75_by_body[bid] = arr
            if "candidate_correct" in tensors:
                probe_rec["native_acc_all_anchors"] = _clean_float(
                    float(np.mean(np.asarray(tensors["candidate_correct"], dtype=np.float64)))
                )
            per_body_sc_probes[bid][sid] = probe_rec

        # 2. Passive s2s rollout slices & Procrustes gauge cosine at d75
        if len(x_d75_by_body) == 0 or not sc.is_state_tracking or sc.action_labels is None:
            continue
        n_actions = len(sc.action_labels)
        s2s_graph = extract_state_to_state_graph(sc)
        base_anchors = np.asarray(s2s_graph["base_anchor_indices"], dtype=np.int64)
        s2s_edges = np.asarray(s2s_graph["s2s_edges"], dtype=np.int64)
        two_nr = np.asarray(s2s_graph["two_step_non_returning"], dtype=np.int64)
        y_base = y_all[base_anchors]

        # Build fold states per body
        fold_states: list[dict[str, dict[str, Any]]] = []
        for tr_idx, _te_idx in folds:
            f_map: dict[str, dict[str, Any]] = {}
            for bid in x_d75_by_body:
                f_map[bid] = _build_s2s_fold_state(
                    x_d75_by_body[bid],
                    base_anchors,
                    tr_idx,
                    s2s_edges,
                    n_actions,
                    stalk_dim,
                )
            fold_states.append(f_map)

        a2l = fold_states[0][next(iter(x_d75_by_body.keys()))]["anchor_to_local"]

        # Static Procrustes gauge cosines for SSM->Base, SSM->Inst, TFBase->TFInst
        for d_id in ssm_donors:
            if d_id not in x_d75_by_body:
                continue
            for t_id in tf_bases + tf_instructs:
                if t_id not in x_d75_by_body:
                    continue
                kind = "ssm_base_to_base" if t_id in tf_bases else "ssm_base_to_instruct"
                tr_cs, te_cs = [], []
                for f_idx, (_tr_idx, te_idx) in enumerate(folds):
                    d_st = fold_states[f_idx][d_id]
                    t_st = fold_states[f_idx][t_id]
                    tr_loc = d_st["tr_base_loc"]
                    te_set = set(te_idx.tolist())
                    te_loc = np.asarray(
                        [a2l[int(a)] for a in base_anchors.tolist() if int(a) in te_set],
                        dtype=np.int64,
                    )
                    r_ab = fit_orthogonal_gauge(d_st["z_base"][tr_loc], t_st["z_base"][tr_loc])
                    tr_cs.append(_mean_rowwise_cosine(d_st["z_base"][tr_loc] @ r_ab.T, t_st["z_base"][tr_loc]))
                    if te_loc.size > 0:
                        te_cs.append(_mean_rowwise_cosine(d_st["z_base"][te_loc] @ r_ab.T, t_st["z_base"][te_loc]))
                for arm_k in ("all", arm):
                    gauge_cos_by_kind_arm[kind][arm_k]["train_cos"].append(_safe_mean(tr_cs))
                    if te_cs:
                        gauge_cos_by_kind_arm[kind][arm_k]["test_cos"].append(_safe_mean(te_cs))

        for pair in pairs:
            b_id, i_id = pair["base_body_id"], pair["instruct_body_id"]
            if b_id not in x_d75_by_body or i_id not in x_d75_by_body:
                continue
            tr_cs, te_cs = [], []
            for f_idx, (_tr_idx, te_idx) in enumerate(folds):
                b_st = fold_states[f_idx][b_id]
                i_st = fold_states[f_idx][i_id]
                tr_loc = b_st["tr_base_loc"]
                te_set = set(te_idx.tolist())
                te_loc = np.asarray(
                    [a2l[int(a)] for a in base_anchors.tolist() if int(a) in te_set],
                    dtype=np.int64,
                )
                r_ab = fit_orthogonal_gauge(b_st["z_base"][tr_loc], i_st["z_base"][tr_loc])
                tr_cs.append(_mean_rowwise_cosine(b_st["z_base"][tr_loc] @ r_ab.T, i_st["z_base"][tr_loc]))
                if te_loc.size > 0:
                    te_cs.append(_mean_rowwise_cosine(b_st["z_base"][te_loc] @ r_ab.T, i_st["z_base"][te_loc]))
            for arm_k in ("all", arm):
                gauge_cos_by_kind_arm["tf_base_to_tf_instruct"][arm_k]["train_cos"].append(_safe_mean(tr_cs))
                if te_cs:
                    gauge_cos_by_kind_arm["tf_base_to_tf_instruct"][arm_k]["test_cos"].append(_safe_mean(te_cs))

        # Rollout evaluation per target body across slices
        sc_roll_by_body: dict[str, Any] = {}
        for b_idx, target in enumerate(avail_bodies):
            if target not in x_d75_by_body:
                continue
            donors_for_tgt = [d for d in ssm_donors if d != target and d in x_d75_by_body]
            if not donors_for_tgt:
                donors_for_tgt = [d for d in x_d75_by_body if d != target]

            fold_accum = _new_rollout_accum()
            for f_idx, (_tr_idx, te_idx) in enumerate(folds):
                te_set = set(te_idx.tolist())
                t_st = fold_states[f_idx][target]
                z_b = t_st["z_base"]
                tr_loc = t_st["tr_base_loc"]
                te_loc_set = set(range(int(t_st["n_base"]))) - set(tr_loc.tolist())
                q_b = t_st["operators"]
                x_tr = z_b[tr_loc]
                y_tr = y_base[tr_loc]

                q_hat_list: list[np.ndarray] = []
                for d_id in donors_for_tgt:
                    d_st = fold_states[f_idx][d_id]
                    r_ab = fit_orthogonal_gauge(d_st["z_base"][tr_loc], z_b[tr_loc])
                    q_hat_list.append(conjugate_sheaf_operators(d_st["operators"], r_ab))

                rng_f = np.random.default_rng(seed + 4100 + s_idx * 97 + b_idx * 31 + f_idx)
                perm_rew = np.roll(np.arange(n_actions, dtype=np.int64), 1 + int(rng_f.integers(0, max(1, n_actions - 1))))

                def _eval_step_table(
                    step_key: str,
                    u0_arr: np.ndarray,
                    act_a_arr: np.ndarray,
                    act_b_arr: np.ndarray | None,
                    dst_arr: np.ndarray,
                ) -> None:
                    if u0_arr.shape[0] == 0:
                        return
                    zu0 = z_b[u0_arr]
                    zdst = z_b[dst_arr]
                    y_true = y_base[dst_arr]

                    if act_b_arr is None:
                        z_self = np.einsum("ti,tji->tj", zu0, q_b[act_a_arr])
                        z_rew = np.einsum("ti,tji->tj", zu0, q_b[perm_rew[act_a_arr]])
                        z_xarch_list = [
                            np.einsum("ti,tji->tj", zu0, qh[act_a_arr]) for qh in q_hat_list
                        ]
                    else:
                        z_mid_s = np.einsum("ti,tji->tj", zu0, q_b[act_a_arr])
                        z_self = np.einsum("ti,tji->tj", z_mid_s, q_b[act_b_arr])
                        z_mid_r = np.einsum("ti,tji->tj", zu0, q_b[perm_rew[act_a_arr]])
                        z_rew = np.einsum("ti,tji->tj", z_mid_r, q_b[perm_rew[act_b_arr]])
                        z_xarch_list = []
                        for qh in q_hat_list:
                            zm = np.einsum("ti,tji->tj", zu0, qh[act_a_arr])
                            z_xarch_list.append(np.einsum("ti,tji->tj", zm, qh[act_b_arr]))

                    m_all = np.ones((u0_arr.shape[0],), dtype=bool)
                    m_flip = y_base[dst_arr] != y_base[u0_arr]
                    m_unk = np.asarray([int(d) in te_loc_set for d in dst_arr.tolist()], dtype=bool)
                    slice_masks = {
                        "all_s2s_edges": m_all,
                        "flip_only": m_flip,
                        "unknown_dst_only": m_unk,
                        "flip_and_unknown_dst": m_flip & m_unk,
                    }

                    preds_map: dict[str, list[np.ndarray]] = {
                        "self_sheaf": [z_self],
                        "rewired_action_null": [z_rew],
                        "identity": [zu0],
                        "cross_arch_transfer": z_xarch_list if z_xarch_list else [z_self],
                    }

                    # Batch all candidate prediction arrays in one fit_predict_dual_ridge_fold call
                    all_z_list: list[np.ndarray] = []
                    for cond_c in rollout_conds:
                        all_z_list.extend(preds_map[cond_c])
                    n_e = int(u0_arr.shape[0])
                    stacked_z = np.vstack(all_z_list)
                    stacked_preds, _ = fit_predict_dual_ridge_fold(
                        x_tr, y_tr, stacked_z, n_classes
                    )
                    preds_by_cond: dict[str, list[np.ndarray]] = {}
                    cursor = 0
                    for cond_c in rollout_conds:
                        c_preds: list[np.ndarray] = []
                        for _ in preds_map[cond_c]:
                            c_preds.append(stacked_preds[cursor : cursor + n_e])
                            cursor += n_e
                        preds_by_cond[cond_c] = c_preds

                    for cond_c in rollout_conds:
                        preds_by_cond_z = preds_map[cond_c]
                        p_lbl_list = preds_by_cond[cond_c]
                        for sl_name, sl_mask in slice_masks.items():
                            if not bool(np.any(sl_mask)):
                                continue
                            cos_v, nn_v, dec_v = [], [], []
                            for zp, pr_lbls in zip(preds_by_cond_z, p_lbl_list):
                                op_m = evaluate_operator_predictions(
                                    zp[sl_mask], zdst[sl_mask], z_b, dst_arr[sl_mask]
                                )
                                cos_v.append(float(op_m["mean_cosine_sim"]))
                                nn_v.append(float(op_m["nn_top1_acc"]))
                                dec_v.append(float(np.mean(pr_lbls[sl_mask] == y_true[sl_mask])))
                            fold_accum[step_key][sl_name][f"{cond_c}__cosine"].append(_safe_mean(cos_v))
                            fold_accum[step_key][sl_name][f"{cond_c}__nn_acc"].append(_safe_mean(nn_v))
                            fold_accum[step_key][sl_name][f"{cond_c}__decode_acc"].append(_safe_mean(dec_v))

                t1_rows = [
                    (a2l[int(u0)], int(a), a2l[int(u1)])
                    for u0, a, u1 in s2s_edges.tolist()
                    if int(u0) in te_set
                ]
                if t1_rows:
                    t1_arr = np.asarray(t1_rows, dtype=np.int64)
                    _eval_step_table("s2s_1step", t1_arr[:, 0], t1_arr[:, 1], None, t1_arr[:, 2])

                t2_rows = [
                    (a2l[int(u0)], int(a), int(b), a2l[int(u2)])
                    for u0, a, _u1, b, u2 in two_nr.tolist()
                    if int(u0) in te_set
                ]
                if t2_rows:
                    t2_arr = np.asarray(t2_rows, dtype=np.int64)
                    _eval_step_table("s2s_2step_non_returning", t2_arr[:, 0], t2_arr[:, 1], t2_arr[:, 2], t2_arr[:, 3])

            body_sc_summary: dict[str, Any] = {}
            for st_key in step_names:
                body_sc_summary[st_key] = {}
                for sl_name in slice_names:
                    sl_dict: dict[str, float] = {}
                    for k_metric, vals in fold_accum[st_key][sl_name].items():
                        if vals:
                            m_val = _safe_mean(vals)
                            sl_dict[k_metric] = m_val
                            for arm_k in ("all", arm):
                                rollout_by_arm_body[arm_k][target][st_key][sl_name][k_metric].append(m_val)
                    body_sc_summary[st_key][sl_name] = sl_dict
            sc_roll_by_body[target] = body_sc_summary

        per_sc_rollout[sid] = sc_roll_by_body

    # Summarize rollout slices across scenarios per arm & role
    rollout_summary: dict[str, Any] = {}
    for arm_k in ("all", "noncommutative", "commutative"):
        arm_blk: dict[str, Any] = {}
        for bid in body_ids:
            b_blk: dict[str, Any] = {}
            for st_key in step_names:
                b_blk[st_key] = {}
                for sl_name in slice_names:
                    b_blk[st_key][sl_name] = {
                        km: _mean_ddof0_ddof1(vals)
                        for km, vals in rollout_by_arm_body[arm_k][bid][st_key][sl_name].items()
                        if vals
                    }
            arm_blk[bid] = b_blk
        rollout_summary[arm_k] = arm_blk

    # Aggregate rollout slices across all TF targets and across Instruct / Base roles
    role_rollout_summary: dict[str, Any] = {}
    for arm_k in ("all", "noncommutative", "commutative"):
        role_rollout_summary[arm_k] = {}
        for role_lbl, r_bodies in (
            ("tf_base", tf_bases),
            ("tf_instruct", tf_instructs),
            ("ssm_donor", ssm_donors),
            ("all_targets", tf_bases + tf_instructs),
        ):
            if not r_bodies:
                continue
            r_blk: dict[str, Any] = {}
            for st_key in step_names:
                r_blk[st_key] = {}
                for sl_name in slice_names:
                    merged: dict[str, list[float]] = {}
                    for bid in r_bodies:
                        for km, vals in rollout_by_arm_body[arm_k][bid][st_key][sl_name].items():
                            merged.setdefault(km, []).extend(vals)
                    r_blk[st_key][sl_name] = {
                        km: _mean_ddof0_ddof1(vals) for km, vals in merged.items() if vals
                    }
            role_rollout_summary[arm_k][role_lbl] = r_blk

    # Summarize probe accuracies by body & role & Instruct - Base delta
    probe_summary_by_body: dict[str, Any] = {}
    for arm_k in ("all", "noncommutative", "commutative"):
        probe_summary_by_body[arm_k] = {}
        for bid in body_ids:
            sc_map = per_body_sc_probes.get(bid, {})
            matched_sids = [
                sc.scenario_id
                for sc in scenarios
                if sc.scenario_id in sc_map
                and (arm_k == "all" or str(sc.algebra_class) == arm_k)
            ]
            b_probes: dict[str, Any] = {}
            for pk in (
                "d75_ridge_probe_acc",
                "d0_ridge_probe_acc",
                "d50_ridge_probe_acc",
                "d0_query_clause_ridge_probe_acc",
                "native_acc_all_anchors",
            ):
                vals = [sc_map[sid][pk] for sid in matched_sids if pk in sc_map[sid]]
                if vals:
                    b_probes[pk] = _mean_ddof0_ddof1(vals)
            probe_summary_by_body[arm_k][bid] = b_probes

    # Static Procrustes gauge cosine summary
    gauge_summary: dict[str, Any] = {}
    for kind, arm_dict in gauge_cos_by_kind_arm.items():
        gauge_summary[kind] = {
            arm_k: {
                "train_cos": _mean_ddof0_ddof1(d["train_cos"]),
                "test_cos": _mean_ddof0_ddof1(d["test_cos"]),
            }
            for arm_k, d in arm_dict.items()
        }

    return {
        "per_body_scenario_probes": per_body_sc_probes,
        "probe_summary_by_arm_and_body": probe_summary_by_body,
        "per_scenario_rollout": per_sc_rollout,
        "rollout_summary_by_arm_and_body": rollout_summary,
        "rollout_summary_by_arm_and_role": role_rollout_summary,
        "static_gauge_alignment_cosine": gauge_summary,
        "fold_dof_audit_rows": fold_audit_rows,
        "min_fold_edges_per_action": int(min_fold_edges_seen or 0),
        "min_o8_support_ratio": _clean_float(min_support_seen or 0.0),
        "all_folds_strict_guard_ok": bool(all_folds_strict_ok),
    }


# ---------------------------------------------------------------------------
# Stage 1B Causal Steering Extraction & Pair-Weighted / Target-Shard Aggregation
# ---------------------------------------------------------------------------


def _split_donor_cond(cond_name: str) -> tuple[str, str | None]:
    if "__" in cond_name:
        base, donor = cond_name.split("__", 1)
        return base, donor
    return cond_name, None


def _parse_schedule_keys_from_tensors(
    tensors: Mapping[str, np.ndarray],
    prefix: str,
) -> list[tuple[str, str, str, str]]:
    out: list[tuple[str, str, str, str]] = []
    head = f"{prefix}__"
    for key in sorted(tensors.keys()):
        if not key.startswith(head) or not key.endswith("__cand_lp"):
            continue
        mid = key[len(head) : -len("__cand_lp")]
        if "__a" not in mid:
            continue
        cond_name, tag_part = mid.rsplit("__a", 1)
        ent_key = f"{head}{cond_name}__a{tag_part}__ent"
        if ent_key in tensors:
            out.append((cond_name, tag_part, key, ent_key))
    return out


def _evaluate_stage1b_shards(
    scenarios: Sequence[ScenarioSpec],
    shards_by_target_sc: Mapping[str, Mapping[str, Mapping[str, Any]]],
    roles_info: Mapping[str, Any],
    *,
    primary_alpha: float = EXP17E_PRIMARY_ALPHA,
) -> dict[str, Any]:
    """Compute per-shard causal steering metrics for mode_a and mode_a2s."""
    primary_tag = alpha_to_tag(primary_alpha)
    zero_tag = alpha_to_tag(0.0)
    sc_by_id = {sc.scenario_id: sc for sc in scenarios}
    role_by_body = roles_info["role_by_body"]
    pg_by_body = roles_info["pair_group_by_body"]

    shard_records: list[dict[str, Any]] = []
    per_target_sc_metrics: dict[str, dict[str, Any]] = {}
    max_hook_diff_seen = 0.0
    min_shard_cos_seen = 1.0
    all_hook_parity_ok = True
    max_entropy_shift_seen = 0.0

    for tid, sc_map in sorted(shards_by_target_sc.items()):
        per_target_sc_metrics[tid] = {}
        t_role = str(role_by_body.get(tid, "target_tf_base"))
        t_pg = pg_by_body.get(tid)

        for sid, shard_obj in sorted(sc_map.items()):
            sc = sc_by_id.get(sid)
            if sc is None:
                continue
            arm = str(sc.algebra_class or sc.metadata.get("arm", "unknown"))
            tensors = shard_obj["tensors"]
            meta = shard_obj["metadata"]
            mentry = shard_obj["manifest_entry"]

            hf_meta = meta.get("hook_fidelity") if isinstance(meta.get("hook_fidelity"), Mapping) else {}
            dtype_raw = meta.get("dtype_used")
            if dtype_raw is None:
                dtype_raw = hf_meta.get("dtype_used")
            if dtype_raw is None:
                dtype_raw = mentry.get("dtype_used", "float32")
            dtype_used = str(dtype_raw).lower()

            default_tol = 1e-2 if ("bf16" in dtype_used or "16" in dtype_used) else 1e-4
            hook_tol_raw = meta.get("hook_logit_tol")
            if hook_tol_raw is None:
                hook_tol_raw = hf_meta.get("hook_logit_tol")
            if hook_tol_raw is None:
                hook_tol_raw = mentry.get("hook_logit_tol", default_tol)
            hook_tol = float(hook_tol_raw)

            hook_diff_raw = meta.get("max_hook_logit_abs_diff")
            if hook_diff_raw is None:
                hook_diff_raw = hf_meta.get("max_hook_logit_abs_diff")
            if hook_diff_raw is None:
                hook_diff_raw = mentry.get("max_hook_logit_abs_diff", 0.0)
            hook_diff = float(hook_diff_raw)

            shard_cos_raw = meta.get("min_shard_cosine")
            if shard_cos_raw is None:
                shard_cos_raw = hf_meta.get("min_shard_cosine")
            if shard_cos_raw is None:
                shard_cos_raw = mentry.get("min_shard_cosine", 1.0)
            shard_cos = float(shard_cos_raw)

            hook_mode_raw = meta.get("hook_mode")
            if hook_mode_raw is None:
                hook_mode_raw = hf_meta.get("hook_mode")
            if hook_mode_raw is None:
                hook_mode_raw = mentry.get("hook_mode")
            if hook_mode_raw is None:
                used_fb = hf_meta.get("used_fallback_hook", meta.get("used_fallback_hook", False))
                hook_mode = (
                    "full_hook_fallback"
                    if bool(used_fb)
                    else str(hf_meta.get("arch_style", "tail_forward"))
                )
            else:
                hook_mode = str(hook_mode_raw)

            if hook_diff > max_hook_diff_seen:
                max_hook_diff_seen = hook_diff
            if shard_cos < min_shard_cos_seen:
                min_shard_cos_seen = shard_cos
            if hook_diff > hook_tol or shard_cos < 0.999:
                all_hook_parity_ok = False

            if "base_native_correct" in tensors:
                base_native_acc = _clean_float(
                    float(np.mean(np.asarray(tensors["base_native_correct"], dtype=np.float64)))
                )
            else:
                base_native_acc = _clean_float(
                    float(meta.get("base_native_acc", mentry.get("base_native_acc", 0.0)))
                )

            donor_pair_dirs = dict(meta.get("donor_pair_directions", {}))
            hygiene_meta = dict(meta.get("hygiene", {}))

            def _eval_mode(prefix: str) -> dict[tuple[str, str], dict[str, Any]]:
                entries = _parse_schedule_keys_from_tensors(tensors, prefix)
                if not entries:
                    return {}
                base_lp_key = f"{prefix}__no_intervention__a{zero_tag}__cand_lp"
                base_ent_key = f"{prefix}__no_intervention__a{zero_tag}__ent"
                if base_lp_key not in tensors or base_ent_key not in tensors:
                    return {}
                src_key = f"{prefix}_src_cand_idx"
                dst_key = f"{prefix}_dst_cand_idx"
                flip_key = f"{prefix}_flip_mask"
                if src_key not in tensors or dst_key not in tensors or flip_key not in tensors:
                    return {}

                base_lp = np.asarray(tensors[base_lp_key], dtype=np.float64)
                base_ent = np.asarray(tensors[base_ent_key], dtype=np.float64)
                src_idx = np.asarray(tensors[src_key], dtype=np.int64)
                dst_idx = np.asarray(tensors[dst_key], dtype=np.int64)
                flip_mask = np.asarray(tensors[flip_key], dtype=bool)
                n_edges = int(base_lp.shape[0])
                n_flip_edges = int(np.count_nonzero(flip_mask))

                res_map: dict[tuple[str, str], dict[str, Any]] = {}
                for cond_name, a_tag, lp_key, ent_key in entries:
                    m_dict = compute_steer_condition_metrics(
                        tensors[lp_key],
                        base_lp,
                        tensors[ent_key],
                        base_ent,
                        src_idx,
                        dst_idx,
                        flip_mask,
                    )
                    m_dict["n_edges"] = float(n_edges)
                    m_dict["n_flip_edges"] = float(n_flip_edges)
                    res_map[(cond_name, a_tag)] = m_dict
                return res_map

            mode_a_map = _eval_mode("mode_a")
            mode_a2s_map = _eval_mode("mode_a2s")
            for m_map in (mode_a_map, mode_a2s_map):
                for m_vals in m_map.values():
                    es = float(m_vals["entropy_shift_abs"])
                    if es > max_entropy_shift_seen:
                        max_entropy_shift_seen = es

            # Classify donors for this target
            donor_roles: dict[str, str] = {}
            for d_id in meta.get("donor_body_ids", list(donor_pair_dirs.keys())):
                d_str = str(d_id)
                d_role = str(role_by_body.get(d_str, ""))
                if not d_role:
                    d_role = str(donor_pair_dirs.get(d_str, {}).get("donor_role", "unknown"))
                donor_roles[d_str] = d_role

            rec = {
                "target_body_id": tid,
                "target_role": t_role,
                "target_pair_group": t_pg,
                "scenario_id": sid,
                "arm": arm,
                "base_native_acc": base_native_acc,
                "donor_roles": donor_roles,
                "donor_pair_directions": donor_pair_dirs,
                "hygiene": hygiene_meta,
                "hook_diff": hook_diff,
                "hook_tol": hook_tol,
                "shard_cos": shard_cos,
                "dtype_used": dtype_used,
                "hook_mode": hook_mode,
                "mode_a": mode_a_map,
                "mode_a2s": mode_a2s_map,
            }
            shard_records.append(rec)
            per_target_sc_metrics[tid][sid] = rec

    n_readout_capable = sum(1 for r in shard_records if float(r["base_native_acc"]) >= 0.50)

    return {
        "shard_records": shard_records,
        "per_target_sc_metrics": per_target_sc_metrics,
        "primary_alpha_tag": primary_tag,
        "zero_alpha_tag": zero_tag,
        "max_hook_logit_abs_diff": _clean_float(max_hook_diff_seen),
        "min_shard_cosine": _clean_float(min_shard_cos_seen),
        "all_hook_parity_ok": bool(all_hook_parity_ok),
        "max_entropy_shift_abs": _clean_float(max_entropy_shift_seen),
        "n_readout_capable": int(n_readout_capable),
        "n_shards": int(len(shard_records)),
    }


def _summarize_condition_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(rows) == 0:
        return {}
    out: dict[str, Any] = {"n_items": int(len(rows))}
    std_ddof0_map: dict[str, float] = {}
    std_ddof1_map: dict[str, float] = {}
    for mk in _STEER_METRIC_KEYS:
        vals = [float(r[mk]) for r in rows if mk in r]
        if not vals:
            continue
        stats = _mean_ddof0_ddof1(vals)
        out[mk] = stats["mean"]
        std_ddof0_map[mk] = stats["std_ddof0"]
        std_ddof1_map[mk] = stats["sample_std_unbiased"]
    if any("n_flip_edges" in r for r in rows):
        nf_vals = [float(r["n_flip_edges"]) for r in rows if "n_flip_edges" in r]
        out["n_flip_edges"] = _clean_float(float(np.sum(nf_vals)))
        out["mean_n_flip_edges"] = _safe_mean(nf_vals)
    out["std_ddof0"] = std_ddof0_map
    out["sample_std_unbiased"] = std_ddof1_map
    return out


def _aggregate_records_pair_and_shard(
    records: Sequence[Mapping[str, Any]],
    *,
    mode_key: str,
    primary_tag: str,
    zero_tag: str,
    donor_filter: Callable[[str, Mapping[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    """Aggregate shard records under BOTH ``pair_weighted`` and ``target_shard``."""
    pair_rows: dict[str, list[Mapping[str, Any]]] = {}
    shard_rows: dict[str, list[Mapping[str, Any]]] = {}

    for rec in records:
        mmap: Mapping[tuple[str, str], Mapping[str, Any]] = rec[mode_key]
        if not mmap:
            continue
        per_shard_donor: dict[str, list[Mapping[str, Any]]] = {}
        for (cond_name, a_tag), m_dict in mmap.items():
            base_cond, donor_id = _split_donor_cond(cond_name)
            is_primary = (base_cond == "no_intervention" and a_tag == zero_tag) or (
                base_cond != "no_intervention" and a_tag == primary_tag
            )
            if not is_primary:
                continue
            if donor_id is None:
                pair_rows.setdefault(base_cond, []).append(m_dict)
                shard_rows.setdefault(base_cond, []).append(m_dict)
            else:
                if donor_filter is not None and not donor_filter(donor_id, rec):
                    continue
                pair_rows.setdefault(base_cond, []).append(m_dict)
                per_shard_donor.setdefault(base_cond, []).append(m_dict)

        for base_cond, d_rows in per_shard_donor.items():
            # Average across matching donors within shard first for target_shard weighting
            shard_avg: dict[str, float] = {}
            for mk in list(_STEER_METRIC_KEYS) + ["n_flip_edges"]:
                vals = [float(r[mk]) for r in d_rows if mk in r]
                if vals:
                    shard_avg[mk] = _safe_mean(vals)
            shard_rows.setdefault(base_cond, []).append(shard_avg)

    return {
        "n_shards": int(len(records)),
        "pair_weighted": {c: _summarize_condition_rows(r) for c, r in sorted(pair_rows.items())},
        "target_shard": {c: _summarize_condition_rows(r) for c, r in sorted(shard_rows.items())},
    }


def _aggregate_alpha_sweep(
    records: Sequence[Mapping[str, Any]],
    *,
    donor_filter: Callable[[str, Mapping[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    """Aggregate alpha-sweep conditions across alpha tags under both weightings."""
    pair_buckets: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    shard_buckets: dict[str, dict[str, list[Mapping[str, Any]]]] = {}

    for rec in records:
        mmap: Mapping[tuple[str, str], Mapping[str, Any]] = rec["mode_a"]
        per_shard_donor: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
        for (cond_name, a_tag), m_dict in mmap.items():
            base_cond, donor_id = _split_donor_cond(cond_name)
            if donor_id is None:
                pair_buckets.setdefault(base_cond, {}).setdefault(a_tag, []).append(m_dict)
                shard_buckets.setdefault(base_cond, {}).setdefault(a_tag, []).append(m_dict)
            else:
                if donor_filter is not None and not donor_filter(donor_id, rec):
                    continue
                pair_buckets.setdefault(base_cond, {}).setdefault(a_tag, []).append(m_dict)
                per_shard_donor.setdefault((base_cond, a_tag), []).append(m_dict)
        for (base_cond, a_tag), d_rows in per_shard_donor.items():
            s_avg = {
                mk: _safe_mean([float(r[mk]) for r in d_rows if mk in r])
                for mk in list(_STEER_METRIC_KEYS) + ["n_flip_edges"]
                if any(mk in r for r in d_rows)
            }
            shard_buckets.setdefault(base_cond, {}).setdefault(a_tag, []).append(s_avg)

    return {
        "pair_weighted": {
            cond: {tag: _summarize_condition_rows(rows) for tag, rows in sorted(tmap.items())}
            for cond, tmap in sorted(pair_buckets.items())
        },
        "target_shard": {
            cond: {tag: _summarize_condition_rows(rows) for tag, rows in sorted(tmap.items())}
            for cond, tmap in sorted(shard_buckets.items())
        },
    }


def _build_steered_metrics_summary(
    stage1b_eval: Mapping[str, Any],
    roles_info: Mapping[str, Any],
) -> dict[str, Any]:
    records: list[dict[str, Any]] = list(stage1b_eval["shard_records"])
    p_tag = str(stage1b_eval["primary_alpha_tag"])
    z_tag = str(stage1b_eval["zero_alpha_tag"])
    ssm_set = set(roles_info["ssm_donors"])
    tf_base_set = set(roles_info["tf_bases"])

    def _is_ssm_donor(donor_id: str, _rec: Mapping[str, Any]) -> bool:
        return donor_id in ssm_set

    def _is_tf_base_donor(donor_id: str, _rec: Mapping[str, Any]) -> bool:
        return donor_id in tf_base_set

    arms: dict[str, list[dict[str, Any]]] = {
        "all": records,
        "noncommutative": [r for r in records if r["arm"] == "noncommutative"],
        "commutative": [r for r in records if r["arm"] == "commutative"],
    }
    target_subsets: dict[str, Callable[[Mapping[str, Any]], bool]] = {
        "all_targets": lambda _r: True,
        "tf_base": lambda r: r["target_role"] == "target_tf_base",
        "tf_instruct": lambda r: r["target_role"] == "target_tf_instruct",
    }
    donor_filters: dict[str, Callable[[str, Mapping[str, Any]], bool] | None] = {
        "all_donors": None,
        "ssm_base": _is_ssm_donor,
        "tf_base": _is_tf_base_donor,
    }

    mode_a_summary: dict[str, Any] = {}
    mode_a2s_summary: dict[str, Any] = {}
    for arm_name, arm_recs in arms.items():
        mode_a_summary[arm_name] = {}
        mode_a2s_summary[arm_name] = {}
        for t_lbl, t_pred in target_subsets.items():
            sub_recs = [r for r in arm_recs if t_pred(r)]
            mode_a_summary[arm_name][t_lbl] = {}
            mode_a2s_summary[arm_name][t_lbl] = {}
            for d_lbl, d_filt in donor_filters.items():
                mode_a_summary[arm_name][t_lbl][d_lbl] = _aggregate_records_pair_and_shard(
                    sub_recs,
                    mode_key="mode_a",
                    primary_tag=p_tag,
                    zero_tag=z_tag,
                    donor_filter=d_filt,
                )
                mode_a2s_summary[arm_name][t_lbl][d_lbl] = _aggregate_records_pair_and_shard(
                    sub_recs,
                    mode_key="mode_a2s",
                    primary_tag=p_tag,
                    zero_tag=z_tag,
                    donor_filter=d_filt,
                )

    # Alpha sweep on Non-Comm & All (SSM donor -> Instruct, TF-Base donor -> Instruct, Self)
    alpha_sweep: dict[str, Any] = {}
    for arm_name, arm_recs in arms.items():
        alpha_sweep[arm_name] = {
            "all_targets_all_donors": _aggregate_alpha_sweep(arm_recs, donor_filter=None),
            "tf_instruct_ssm_donor": _aggregate_alpha_sweep(
                [r for r in arm_recs if r["target_role"] == "target_tf_instruct"],
                donor_filter=_is_ssm_donor,
            ),
            "tf_base_ssm_donor": _aggregate_alpha_sweep(
                [r for r in arm_recs if r["target_role"] == "target_tf_base"],
                donor_filter=_is_ssm_donor,
            ),
        }

    # Per directed donor -> target pair on Non-Comm & Comm
    by_pair: dict[str, Any] = {}
    for arm_name, arm_recs in arms.items():
        pair_buckets: dict[str, list[Mapping[str, Any]]] = {}
        pair_meta_map: dict[str, dict[str, Any]] = {}
        for rec in arm_recs:
            tid = str(rec["target_body_id"])
            mmap = rec["mode_a"]
            for d_id, pinfo in rec["donor_pair_directions"].items():
                pkey = f"{d_id}->{tid}"
                pair_meta_map[pkey] = dict(pinfo)
                row_for_pair: dict[str, Mapping[str, Any]] = {}
                for (cond_name, a_tag), m_dict in mmap.items():
                    base_c, c_donor = _split_donor_cond(cond_name)
                    is_p = (base_c == "no_intervention" and a_tag == z_tag) or (
                        base_c != "no_intervention" and a_tag == p_tag
                    )
                    if not is_p:
                        continue
                    if c_donor is None or c_donor == d_id:
                        row_for_pair[base_c] = m_dict
                pair_buckets.setdefault(pkey, []).append(row_for_pair)

        arm_pair_out: dict[str, Any] = {}
        for pkey, row_list in sorted(pair_buckets.items()):
            cond_names = sorted({ck for row in row_list for ck in row.keys()})
            cond_sums = {
                ck: _summarize_condition_rows([row[ck] for row in row_list if ck in row])
                for ck in cond_names
            }
            arm_pair_out[pkey] = {
                "meta": pair_meta_map[pkey],
                "conditions": cond_sums,
            }
        by_pair[arm_name] = arm_pair_out

    # Readout-capable shards (base_native_acc >= 0.50) summary for E17E-G1(5)
    rc_recs = [r for r in records if float(r["base_native_acc"]) >= 0.50]
    readout_capable_summary = _aggregate_records_pair_and_shard(
        rc_recs,
        mode_key="mode_a",
        primary_tag=p_tag,
        zero_tag=z_tag,
        donor_filter=None,
    )

    # k in {4, 8, 16} DOF ablation table
    k_ablation: dict[str, Any] = {}
    for arm_name in ("all", "noncommutative"):
        k_ablation[arm_name] = {}
        for t_lbl in ("tf_instruct", "tf_base", "all_targets"):
            ts_all = mode_a_summary[arm_name][t_lbl]["all_donors"]["target_shard"]
            ts_ssm = mode_a_summary[arm_name][t_lbl]["ssm_base"]["target_shard"]
            ts_tf = mode_a_summary[arm_name][t_lbl]["tf_base"]["target_shard"]
            by_k: dict[str, Any] = {}
            for k_val in EXP17E_STALK_DIMS:
                orc_k = f"oracle_subspace_k{k_val}"
                self_k = "self_sheaf" if k_val == EXP17E_PRIMARY_STALK_DIM else f"self_sheaf_k{k_val}"
                xa_k = "cross_arch_transfer" if k_val == EXP17E_PRIMARY_STALK_DIM else f"cross_arch_transfer_k{k_val}"
                by_k[str(k_val)] = {
                    "oracle_subspace": ts_all.get(orc_k, {}),
                    "self_sheaf": ts_all.get(self_k, {}),
                    "ssm_xarch": ts_ssm.get(xa_k, {}),
                    "tf_xarch": ts_tf.get(xa_k, {}),
                }
            k_ablation[arm_name][t_lbl] = by_k

    return {
        "mode_a": mode_a_summary,
        "mode_a2s": mode_a2s_summary,
        "k_ablation": k_ablation,
        "alpha_sweep": alpha_sweep,
        "by_pair": by_pair,
        "readout_capable_mode_a": readout_capable_summary,
        "base_native_acc_by_arm_role": {
            arm_name: {
                role_lbl: _mean_ddof0_ddof1(
                    [float(r["base_native_acc"]) for r in arm_recs if r["target_role"] == role_lbl]
                )
                for role_lbl in ("target_tf_base", "target_tf_instruct")
            }
            for arm_name, arm_recs in arms.items()
        },
    }


# ---------------------------------------------------------------------------
# Statistical Audit: Bootstrap CIs, Exact MW-U, Paired Diffs, LOSO, Perm Floor
# ---------------------------------------------------------------------------


def _paired_bootstrap_mean_ci(
    diffs: Sequence[float],
    *,
    n_boot: int,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    if len(diffs) == 0:
        return {
            "available": False,
            "n": 0,
            "point_estimate": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "std_ddof0": 0.0,
            "sample_std_unbiased": 0.0,
            "boot_std_ddof1": 0.0,
            "n_boot": int(n_boot),
            "alpha": float(alpha),
        }
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.shape[0])
    point_est = _clean_float(float(np.mean(arr)))
    std0 = _clean_float(float(np.std(arr, ddof=0)))
    std1 = _clean_float(sample_std_unbiased(arr))

    if n == 1:
        return {
            "available": True,
            "n": 1,
            "point_estimate": point_est,
            "ci_low": point_est,
            "ci_high": point_est,
            "std_ddof0": std0,
            "sample_std_unbiased": std1,
            "boot_std_ddof1": 0.0,
            "n_boot": int(n_boot),
            "alpha": float(alpha),
        }

    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(n_boot), dtype=np.float64)
    batch_size = max(1, min(int(n_boot), 200_000 // max(n, 1)))
    for start in range(0, int(n_boot), batch_size):
        cur_b = min(batch_size, int(n_boot) - start)
        idx = rng.integers(0, n, size=(cur_b, n))
        boot_means[start : start + cur_b] = np.mean(arr[idx], axis=1)

    ci_lo, ci_hi = np.quantile(boot_means, [0.5 * alpha, 1.0 - 0.5 * alpha])
    return {
        "available": True,
        "n": n,
        "point_estimate": point_est,
        "ci_low": _clean_float(float(ci_lo)),
        "ci_high": _clean_float(float(ci_hi)),
        "std_ddof0": std0,
        "sample_std_unbiased": std1,
        "boot_std_ddof1": _clean_float(float(np.std(boot_means, ddof=1))) if n_boot >= 2 else 0.0,
        "n_boot": int(n_boot),
        "alpha": float(alpha),
    }


def _paired_sign_flip_permutation_p(
    diffs: Sequence[float],
    *,
    n_permutations: int,
    seed: int,
) -> float:
    """One-sided paired sign-flip permutation p-value ``(1 + n_ge) / (n_perm + 1) > 0``."""
    if len(diffs) == 0:
        return 1.0
    arr = np.asarray(diffs, dtype=np.float64)
    obs = float(np.mean(arr))
    n = int(arr.shape[0])
    rng = np.random.default_rng(int(seed))
    n_ge = 0
    batch_size = max(1, min(int(n_permutations), 200_000 // max(n, 1)))
    for start in range(0, int(n_permutations), batch_size):
        cur_b = min(batch_size, int(n_permutations) - start)
        signs = rng.choice((-1.0, 1.0), size=(cur_b, n))
        perm_means = np.mean(signs * arr[None, :], axis=1)
        n_ge += int(np.count_nonzero(perm_means >= obs - 1e-12))
    return _clean_float(float(1 + n_ge) / float(int(n_permutations) + 1))


def _extract_shard_donor_avg_metric(
    rec: Mapping[str, Any],
    base_cond: str,
    metric: str,
    *,
    donor_ids: Sequence[str] | None,
    primary_tag: str,
    zero_tag: str,
) -> float | None:
    mmap: Mapping[tuple[str, str], Mapping[str, Any]] = rec["mode_a"]
    tag = zero_tag if base_cond == "no_intervention" else primary_tag
    if (base_cond, tag) in mmap and metric in mmap[(base_cond, tag)]:
        return float(mmap[(base_cond, tag)][metric])
    vals: list[float] = []
    search_donors = list(donor_ids) if donor_ids is not None else sorted(rec["donor_roles"].keys())
    for d_id in search_donors:
        key = (f"{base_cond}__{d_id}", tag)
        if key in mmap and metric in mmap[key]:
            vals.append(float(mmap[key][metric]))
    if vals:
        return _safe_mean(vals)
    return None


def _build_paired_scenario_arrays(
    scenarios: Sequence[ScenarioSpec],
    stage1b_eval: Mapping[str, Any],
    stage1a_eval: Mapping[str, Any],
    roles_info: Mapping[str, Any],
    *,
    arm_filter: str = "noncommutative",
) -> dict[str, Any]:
    """Compute matched scenario-level Base vs Instruct paired differences."""
    per_tgt_sc = stage1b_eval["per_target_sc_metrics"]
    per_probe_sc = stage1a_eval["per_body_scenario_probes"]
    p_tag = str(stage1b_eval["primary_alpha_tag"])
    z_tag = str(stage1b_eval["zero_alpha_tag"])
    ssm_donors: list[str] = list(roles_info["ssm_donors"])
    tf_bases: list[str] = list(roles_info["tf_bases"])
    pairs: list[dict[str, str]] = list(roles_info["base_instruct_pairs"])

    target_scenarios = [
        sc for sc in scenarios if arm_filter == "all" or str(sc.algebra_class) == arm_filter
    ]

    # Scenario-level paired (Instruct - Base) averages across Base-Instruct pairs
    sc_ids: list[str] = []
    diff_maps: dict[str, list[float]] = {
        "base_native_acc": [],
        "d75_ridge_probe_acc": [],
        "oracle_subspace_k8_tp": [],
        "self_sheaf_tp": [],
        "self_sheaf_mf": [],
        "ssm_xarch_tp": [],
        "ssm_xarch_mf": [],
        "tf_xarch_tp": [],
        "tf_xarch_mf": [],
    }
    inst_vs_null_tp: dict[str, list[float]] = {nc: [] for nc in _SYMMETRIC_CONTROLS_5}
    inst_vs_null_mf: dict[str, list[float]] = {nc: [] for nc in _SYMMETRIC_CONTROLS_5}
    inst_ssm_tp_by_sc: list[tuple[str, float]] = []
    inst_ssm_mf_by_sc: list[tuple[str, float]] = []
    tf_inst_xarch_tp_by_sc: list[tuple[str, float]] = []

    for sc in target_scenarios:
        sid = sc.scenario_id
        pair_native, pair_probe, pair_orc, pair_self_tp, pair_self_mf = [], [], [], [], []
        pair_ssm_tp, pair_ssm_mf, pair_tf_tp, pair_tf_mf = [], [], [], []
        inst_ssm_tp_vals, inst_ssm_mf_vals, inst_tf_tp_vals = [], [], []
        inst_null_tp_vals: dict[str, list[float]] = {nc: [] for nc in _SYMMETRIC_CONTROLS_5}
        inst_null_mf_vals: dict[str, list[float]] = {nc: [] for nc in _SYMMETRIC_CONTROLS_5}

        for pair in pairs:
            b_id, i_id = pair["base_body_id"], pair["instruct_body_id"]
            b_rec = per_tgt_sc.get(b_id, {}).get(sid)
            i_rec = per_tgt_sc.get(i_id, {}).get(sid)
            if b_rec is None or i_rec is None:
                continue
            pair_native.append(float(i_rec["base_native_acc"]) - float(b_rec["base_native_acc"]))

            b_pr = per_probe_sc.get(b_id, {}).get(sid, {}).get("d75_ridge_probe_acc")
            i_pr = per_probe_sc.get(i_id, {}).get(sid, {}).get("d75_ridge_probe_acc")
            if b_pr is not None and i_pr is not None:
                pair_probe.append(float(i_pr) - float(b_pr))

            b_orc = _extract_shard_donor_avg_metric(
                b_rec, "oracle_subspace_k8", "true_push", donor_ids=None, primary_tag=p_tag, zero_tag=z_tag
            )
            i_orc = _extract_shard_donor_avg_metric(
                i_rec, "oracle_subspace_k8", "true_push", donor_ids=None, primary_tag=p_tag, zero_tag=z_tag
            )
            if b_orc is not None and i_orc is not None:
                pair_orc.append(i_orc - b_orc)

            b_stp = _extract_shard_donor_avg_metric(
                b_rec, "self_sheaf", "true_push", donor_ids=None, primary_tag=p_tag, zero_tag=z_tag
            )
            i_stp = _extract_shard_donor_avg_metric(
                i_rec, "self_sheaf", "true_push", donor_ids=None, primary_tag=p_tag, zero_tag=z_tag
            )
            if b_stp is not None and i_stp is not None:
                pair_self_tp.append(i_stp - b_stp)

            b_smf = _extract_shard_donor_avg_metric(
                b_rec, "self_sheaf", "margin_flip", donor_ids=None, primary_tag=p_tag, zero_tag=z_tag
            )
            i_smf = _extract_shard_donor_avg_metric(
                i_rec, "self_sheaf", "margin_flip", donor_ids=None, primary_tag=p_tag, zero_tag=z_tag
            )
            if b_smf is not None and i_smf is not None:
                pair_self_mf.append(i_smf - b_smf)

            b_ssm_tp = _extract_shard_donor_avg_metric(
                b_rec, "cross_arch_transfer", "true_push", donor_ids=ssm_donors, primary_tag=p_tag, zero_tag=z_tag
            )
            i_ssm_tp = _extract_shard_donor_avg_metric(
                i_rec, "cross_arch_transfer", "true_push", donor_ids=ssm_donors, primary_tag=p_tag, zero_tag=z_tag
            )
            if b_ssm_tp is not None and i_ssm_tp is not None:
                pair_ssm_tp.append(i_ssm_tp - b_ssm_tp)
            if i_ssm_tp is not None:
                inst_ssm_tp_vals.append(i_ssm_tp)

            b_ssm_mf = _extract_shard_donor_avg_metric(
                b_rec, "cross_arch_transfer", "margin_flip", donor_ids=ssm_donors, primary_tag=p_tag, zero_tag=z_tag
            )
            i_ssm_mf = _extract_shard_donor_avg_metric(
                i_rec, "cross_arch_transfer", "margin_flip", donor_ids=ssm_donors, primary_tag=p_tag, zero_tag=z_tag
            )
            if b_ssm_mf is not None and i_ssm_mf is not None:
                pair_ssm_mf.append(i_ssm_mf - b_ssm_mf)
            if i_ssm_mf is not None:
                inst_ssm_mf_vals.append(i_ssm_mf)

            # TF-Base -> Instruct vs TF-Base -> TF-Base
            b_tf_tp = _extract_shard_donor_avg_metric(
                b_rec, "cross_arch_transfer", "true_push", donor_ids=tf_bases, primary_tag=p_tag, zero_tag=z_tag
            )
            i_tf_tp = _extract_shard_donor_avg_metric(
                i_rec, "cross_arch_transfer", "true_push", donor_ids=[b_id], primary_tag=p_tag, zero_tag=z_tag
            )
            if b_tf_tp is not None and i_tf_tp is not None:
                pair_tf_tp.append(i_tf_tp - b_tf_tp)
            if i_tf_tp is not None:
                inst_tf_tp_vals.append(i_tf_tp)

            b_tf_mf = _extract_shard_donor_avg_metric(
                b_rec, "cross_arch_transfer", "margin_flip", donor_ids=tf_bases, primary_tag=p_tag, zero_tag=z_tag
            )
            i_tf_mf = _extract_shard_donor_avg_metric(
                i_rec, "cross_arch_transfer", "margin_flip", donor_ids=[b_id], primary_tag=p_tag, zero_tag=z_tag
            )
            if b_tf_mf is not None and i_tf_mf is not None:
                pair_tf_mf.append(i_tf_mf - b_tf_mf)

            if i_ssm_tp is not None and i_ssm_mf is not None:
                for nc in _SYMMETRIC_CONTROLS_5:
                    d_list = None if nc in ("pure_zero_out", "rewired_action_null") else ssm_donors
                    n_tp = _extract_shard_donor_avg_metric(
                        i_rec, nc, "true_push", donor_ids=d_list, primary_tag=p_tag, zero_tag=z_tag
                    )
                    n_mf = _extract_shard_donor_avg_metric(
                        i_rec, nc, "margin_flip", donor_ids=d_list, primary_tag=p_tag, zero_tag=z_tag
                    )
                    if n_tp is not None:
                        inst_null_tp_vals[nc].append(i_ssm_tp - n_tp)
                    if n_mf is not None:
                        inst_null_mf_vals[nc].append(i_ssm_mf - n_mf)

        if not pair_native:
            continue
        sc_ids.append(sid)
        diff_maps["base_native_acc"].append(_safe_mean(pair_native))
        if pair_probe:
            diff_maps["d75_ridge_probe_acc"].append(_safe_mean(pair_probe))
        if pair_orc:
            diff_maps["oracle_subspace_k8_tp"].append(_safe_mean(pair_orc))
        if pair_self_tp:
            diff_maps["self_sheaf_tp"].append(_safe_mean(pair_self_tp))
        if pair_self_mf:
            diff_maps["self_sheaf_mf"].append(_safe_mean(pair_self_mf))
        if pair_ssm_tp:
            diff_maps["ssm_xarch_tp"].append(_safe_mean(pair_ssm_tp))
        if pair_ssm_mf:
            diff_maps["ssm_xarch_mf"].append(_safe_mean(pair_ssm_mf))
        if pair_tf_tp:
            diff_maps["tf_xarch_tp"].append(_safe_mean(pair_tf_tp))
        if pair_tf_mf:
            diff_maps["tf_xarch_mf"].append(_safe_mean(pair_tf_mf))
        if inst_ssm_tp_vals:
            inst_ssm_tp_by_sc.append((sid, _safe_mean(inst_ssm_tp_vals)))
        if inst_ssm_mf_vals:
            inst_ssm_mf_by_sc.append((sid, _safe_mean(inst_ssm_mf_vals)))
        if inst_tf_tp_vals:
            tf_inst_xarch_tp_by_sc.append((sid, _safe_mean(inst_tf_tp_vals)))
        for nc in _SYMMETRIC_CONTROLS_5:
            if inst_null_tp_vals[nc]:
                inst_vs_null_tp[nc].append(_safe_mean(inst_null_tp_vals[nc]))
            if inst_null_mf_vals[nc]:
                inst_vs_null_mf[nc].append(_safe_mean(inst_null_mf_vals[nc]))

    return {
        "scenario_ids": sc_ids,
        "inst_minus_base": diff_maps,
        "inst_ssm_vs_null_tp": inst_vs_null_tp,
        "inst_ssm_vs_null_mf": inst_vs_null_mf,
        "inst_ssm_tp_by_sc": inst_ssm_tp_by_sc,
        "inst_ssm_mf_by_sc": inst_ssm_mf_by_sc,
        "tf_inst_xarch_tp_by_sc": tf_inst_xarch_tp_by_sc,
    }


def _build_stats_audit(
    scenarios: Sequence[ScenarioSpec],
    stage1a_eval: Mapping[str, Any],
    stage1b_eval: Mapping[str, Any],
    roles_info: Mapping[str, Any],
    *,
    n_boot: int,
    n_permutations: int,
    dominance_threshold: float,
    seed: int = 0,
) -> dict[str, Any]:
    """Run all mandatory ``ghost.eval.stats_audit`` checks across confirmatory shards."""
    per_tgt_sc = stage1b_eval["per_target_sc_metrics"]
    per_probe_sc = stage1a_eval["per_body_scenario_probes"]
    p_tag = str(stage1b_eval["primary_alpha_tag"])
    z_tag = str(stage1b_eval["zero_alpha_tag"])
    ssm_donors: list[str] = list(roles_info["ssm_donors"])
    tf_instructs: list[str] = list(roles_info["tf_instructs"])
    tf_targets = list(roles_info["tf_bases"]) + tf_instructs

    nc_scenarios = [sc for sc in scenarios if str(sc.algebra_class) == "noncommutative"]
    cm_scenarios = [sc for sc in scenarios if str(sc.algebra_class) == "commutative"]

    # 1. Power estimate for Non-Comm vs Comm
    power_est: dict[str, Any]
    if len(nc_scenarios) >= 1 and len(cm_scenarios) >= 1:
        power_est = mc_auroc_power_estimate(
            len(nc_scenarios),
            len(cm_scenarios),
            0.75,
            alpha=0.05,
            n_mc=2000,
            seed=seed + 101,
            alternative="greater",
        )
    else:
        power_est = {"available": False, "underpowered_warning": True}

    # 2. Orthogonal O(8) DOF support audit across all scenarios
    fold_rows = stage1a_eval["fold_dof_audit_rows"]
    min_fe = int(stage1a_eval["min_fold_edges_per_action"])
    dof_support_summary = audit_orthogonal_dof_support(
        EXP17E_PRIMARY_STALK_DIM,
        float(min_fe),
        min_support_ratio=EXP17E_MIN_DOF_SUPPORT_RATIO,
    )
    dof_support_summary["n_scenarios_audited"] = int(len(fold_rows))
    dof_support_summary["any_underdetermined"] = any(bool(r["underdetermined"]) for r in fold_rows)
    dof_support_summary["any_low_support_warning"] = any(bool(r["low_support_warning"]) for r in fold_rows)

    # 3. Non-Comm vs Comm 1-directional AUROC + Stratified Bootstrap CIs + Paired Detector Diff CIs
    def _scenario_arm_scores(sc_list: Sequence[ScenarioSpec], extractor: Callable[[ScenarioSpec], float | None]) -> np.ndarray:
        vals = [extractor(sc) for sc in sc_list]
        clean = [float(v) for v in vals if v is not None]
        return np.asarray(clean, dtype=np.float64)

    def _xarch_tp_sc(sc: ScenarioSpec) -> float | None:
        eval_tgts = tf_instructs if tf_instructs else tf_targets
        vals = []
        for tid in eval_tgts:
            rec = per_tgt_sc.get(tid, {}).get(sc.scenario_id)
            if rec is None:
                continue
            v = _extract_shard_donor_avg_metric(
                rec, "cross_arch_transfer", "true_push", donor_ids=ssm_donors or None, primary_tag=p_tag, zero_tag=z_tag
            )
            if v is not None:
                vals.append(v)
        return _safe_mean(vals) if vals else None

    def _self_tp_sc(sc: ScenarioSpec) -> float | None:
        eval_tgts = tf_instructs if tf_instructs else tf_targets
        vals = []
        for tid in eval_tgts:
            rec = per_tgt_sc.get(tid, {}).get(sc.scenario_id)
            if rec is None:
                continue
            v = _extract_shard_donor_avg_metric(
                rec, "self_sheaf", "true_push", donor_ids=None, primary_tag=p_tag, zero_tag=z_tag
            )
            if v is not None:
                vals.append(v)
        return _safe_mean(vals) if vals else None

    def _haar_tp_sc(sc: ScenarioSpec) -> float | None:
        eval_tgts = tf_instructs if tf_instructs else tf_targets
        vals = []
        for tid in eval_tgts:
            rec = per_tgt_sc.get(tid, {}).get(sc.scenario_id)
            if rec is None:
                continue
            v = _extract_shard_donor_avg_metric(
                rec, "haar_random_gauge_null", "true_push", donor_ids=ssm_donors or None, primary_tag=p_tag, zero_tag=z_tag
            )
            if v is not None:
                vals.append(v)
        return _safe_mean(vals) if vals else None

    def _d75_probe_sc(sc: ScenarioSpec) -> float | None:
        eval_tgts = tf_instructs if tf_instructs else tf_targets
        vals = []
        for tid in eval_tgts:
            v = per_probe_sc.get(tid, {}).get(sc.scenario_id, {}).get("d75_ridge_probe_acc")
            if v is not None:
                vals.append(float(v))
        return _safe_mean(vals) if vals else None

    auroc_audits: dict[str, Any] = {}
    paired_detector_diffs: dict[str, Any] = {}
    detector_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for det_name, fn in (
        ("xarch_true_push", _xarch_tp_sc),
        ("self_true_push", _self_tp_sc),
        ("haar_null_true_push", _haar_tp_sc),
        ("d75_ridge_probe_acc", _d75_probe_sc),
    ):
        pos_arr = _scenario_arm_scores(nc_scenarios, fn)
        neg_arr = _scenario_arm_scores(cm_scenarios, fn)
        detector_scores[det_name] = (pos_arr, neg_arr)
        if pos_arr.size >= 1 and neg_arr.size >= 1:
            mw = exact_mann_whitney_auroc(
                pos_arr,
                neg_arr,
                alternative="greater",
                direction_label="noncomm_higher",
            )
            ci = stratified_bootstrap_auroc_ci(
                pos_arr,
                neg_arr,
                n_boot=n_boot,
                alpha=0.05,
                seed=seed + 202 + len(auroc_audits),
            )
            auroc_audits[det_name] = {
                "available": True,
                "mann_whitney": mw,
                "bootstrap_ci": ci,
            }
        else:
            auroc_audits[det_name] = {"available": False}

    for cmp_name, det_a, det_b in (
        ("xarch_tp_vs_haar_null_tp", "xarch_true_push", "haar_null_true_push"),
        ("xarch_tp_vs_d75_probe", "xarch_true_push", "d75_ridge_probe_acc"),
        ("self_tp_vs_haar_null_tp", "self_true_push", "haar_null_true_push"),
    ):
        pa, na = detector_scores[det_a]
        pb, nb = detector_scores[det_b]
        if pa.size >= 1 and na.size >= 1 and pa.size == pb.size and na.size == nb.size:
            paired_detector_diffs[cmp_name] = paired_auroc_diff_ci(
                pa, na, pb, nb, n_boot=n_boot, alpha=0.05, seed=seed + 303 + len(paired_detector_diffs)
            )
        else:
            paired_detector_diffs[cmp_name] = {"available": False}

    # 4. Paired Instruct - Base continuous CIs & Instruct vs 5 Symmetric Null CIs on Non-Comm
    paired_nc = _build_paired_scenario_arrays(
        scenarios, stage1b_eval, stage1a_eval, roles_info, arm_filter="noncommutative"
    )
    paired_all = _build_paired_scenario_arrays(
        scenarios, stage1b_eval, stage1a_eval, roles_info, arm_filter="all"
    )

    paired_inst_minus_base_cis: dict[str, Any] = {}
    for idx_k, (m_key, vec) in enumerate(paired_nc["inst_minus_base"].items()):
        paired_inst_minus_base_cis[m_key] = _paired_bootstrap_mean_ci(
            vec, n_boot=n_boot, alpha=0.05, seed=seed + 501 + idx_k
        )

    paired_inst_minus_base_all_cis: dict[str, Any] = {}
    for idx_k, (m_key, vec) in enumerate(paired_all["inst_minus_base"].items()):
        paired_inst_minus_base_all_cis[m_key] = _paired_bootstrap_mean_ci(
            vec, n_boot=n_boot, alpha=0.05, seed=seed + 601 + idx_k
        )

    inst_ssm_vs_nulls_cis: dict[str, Any] = {}
    for idx_k, nc in enumerate(_SYMMETRIC_CONTROLS_5):
        inst_ssm_vs_nulls_cis[nc] = {
            "true_push": _paired_bootstrap_mean_ci(
                paired_nc["inst_ssm_vs_null_tp"][nc], n_boot=n_boot, alpha=0.05, seed=seed + 701 + idx_k
            ),
            "margin_flip": _paired_bootstrap_mean_ci(
                paired_nc["inst_ssm_vs_null_mf"][nc], n_boot=n_boot, alpha=0.05, seed=seed + 801 + idx_k
            ),
        }

    # 5. Leave-One-Scenario-Out (LOSO) sensitivity across Non-Comm scenarios
    loso_results: dict[str, Any] = {}
    nc_sids = paired_nc["scenario_ids"]

    def _run_loso_vec(sids_in: Sequence[str], vals_in: Sequence[float]) -> dict[str, Any]:
        if len(sids_in) < 2 or len(sids_in) != len(vals_in):
            return {"available": False, "n_items": int(len(vals_in)), "dominance_warning": True, "any_sign_flip": False}
        items = [(str(sid), float(v)) for sid, v in zip(sids_in, vals_in)]
        res = leave_one_out_sensitivity(
            items,
            lambda sub: _safe_mean([float(v) for _, v in sub]),
            dominance_threshold=dominance_threshold,
        )
        res["available"] = True
        return res

    loso_results["inst_minus_base_ssm_xarch_true_push"] = _run_loso_vec(
        nc_sids, paired_nc["inst_minus_base"]["ssm_xarch_tp"]
    )
    loso_results["inst_minus_base_ssm_xarch_margin_flip"] = _run_loso_vec(
        nc_sids, paired_nc["inst_minus_base"]["ssm_xarch_mf"]
    )
    loso_results["inst_minus_base_self_sheaf_true_push"] = _run_loso_vec(
        nc_sids, paired_nc["inst_minus_base"]["self_sheaf_tp"]
    )
    loso_results["inst_minus_base_tf_xarch_true_push"] = _run_loso_vec(
        nc_sids, paired_nc["inst_minus_base"]["tf_xarch_tp"]
    )
    loso_results["inst_minus_base_native_acc"] = _run_loso_vec(
        nc_sids, paired_nc["inst_minus_base"]["base_native_acc"]
    )
    loso_results["inst_minus_base_oracle_k8_true_push"] = _run_loso_vec(
        nc_sids, paired_nc["inst_minus_base"]["oracle_subspace_k8_tp"]
    )
    loso_results["inst_ssm_xarch_true_push"] = _run_loso_vec(
        [x[0] for x in paired_nc["inst_ssm_tp_by_sc"]],
        [x[1] for x in paired_nc["inst_ssm_tp_by_sc"]],
    )
    loso_results["inst_ssm_xarch_margin_flip"] = _run_loso_vec(
        [x[0] for x in paired_nc["inst_ssm_mf_by_sc"]],
        [x[1] for x in paired_nc["inst_ssm_mf_by_sc"]],
    )

    # 6. Permutation-Floor Safe Multiplicity Audit (Holm-Bonferroni & BH-FDR)
    perm_p_map: dict[str, float] = {}
    perm_tests_spec: list[tuple[str, Sequence[float]]] = [
        ("inst_minus_base_native_acc", paired_nc["inst_minus_base"]["base_native_acc"]),
        ("inst_minus_base_oracle_k8_tp", paired_nc["inst_minus_base"]["oracle_subspace_k8_tp"]),
        ("inst_minus_base_self_sheaf_tp", paired_nc["inst_minus_base"]["self_sheaf_tp"]),
        ("inst_minus_base_ssm_xarch_tp", paired_nc["inst_minus_base"]["ssm_xarch_tp"]),
        ("inst_minus_base_tf_xarch_tp", paired_nc["inst_minus_base"]["tf_xarch_tp"]),
    ]
    for nc in _SYMMETRIC_CONTROLS_5:
        perm_tests_spec.append((f"inst_ssm_gt_{nc}_tp", paired_nc["inst_ssm_vs_null_tp"][nc]))

    for t_idx, (t_name, t_vec) in enumerate(perm_tests_spec):
        if len(t_vec) > 0:
            perm_p_map[t_name] = _paired_sign_flip_permutation_p(
                t_vec, n_permutations=n_permutations, seed=seed + 901 + t_idx
            )
        else:
            perm_p_map[t_name] = 1.0

    # Include Non-Comm vs Comm MW-U floor-clamped test in multiplicity audit if available
    if auroc_audits.get("xarch_true_push", {}).get("available"):
        raw_mw_p = float(auroc_audits["xarch_true_push"]["mann_whitney"]["p_value"])
        floor_v = 1.0 / float(n_permutations + 1)
        perm_p_map["noncomm_gt_comm_xarch_tp_mwu"] = _clean_float(max(raw_mw_p, floor_v))

    perm_floor_audit = audit_permutation_floor(
        perm_p_map,
        n_permutations=n_permutations,
        alpha=0.05,
    )

    return {
        "n_boot": int(n_boot),
        "n_permutations": int(n_permutations),
        "dominance_threshold": float(dominance_threshold),
        "power_estimate_noncomm_vs_comm": power_est,
        "orthogonal_dof_support": dof_support_summary,
        "noncomm_vs_comm_auroc": auroc_audits,
        "paired_auroc_diff_cis": paired_detector_diffs,
        "paired_inst_minus_base_noncomm": paired_inst_minus_base_cis,
        "paired_inst_minus_base_all": paired_inst_minus_base_all_cis,
        "inst_ssm_vs_symmetric_nulls_noncomm": inst_ssm_vs_nulls_cis,
        "loso_sensitivity_noncomm": loso_results,
        "permutation_floor_multiplicity": perm_floor_audit,
    }


# ---------------------------------------------------------------------------
# Separated 12-Scenario Chat-Template Control Evaluation
# ---------------------------------------------------------------------------


def _evaluate_chat_template_control(
    *,
    chat_stage1a_dir: Path | None,
    chat_shards_dir: Path | None,
    raw_stage1a_eval: Mapping[str, Any],
    raw_stage1b_eval: Mapping[str, Any],
    roles_info: Mapping[str, Any],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    if chat_stage1a_dir is None and chat_shards_dir is None:
        return {"available": False, "reason": "no_chat_template_control_dirs"}

    pairs = list(roles_info["base_instruct_pairs"])
    tf_instructs = list(roles_info["tf_instructs"])
    ssm_donors = list(roles_info["ssm_donors"])

    chat_1a_probes: dict[str, Any] = {}
    if chat_stage1a_dir is not None:
        c1a_loaded = load_stage1a_manifest_and_shards(chat_stage1a_dir)
        c1a_eval = _evaluate_stage1a_probes_and_rollout(
            c1a_loaded["scenarios"],
            c1a_loaded["shards_by_body_sc"],
            roles_info,
            seed=seed + 50,
        )
        chat_1a_probes = c1a_eval["per_body_scenario_probes"]

    chat_1b_eval: dict[str, Any] | None = None
    if chat_shards_dir is not None:
        c1b_loaded = load_stage1b_manifest_and_shards(chat_shards_dir)
        chat_1b_eval = _evaluate_stage1b_shards(
            c1b_loaded["scenarios"],
            c1b_loaded["shards_by_target_sc"],
            roles_info,
        )

    raw_1b_sc = raw_stage1b_eval["per_target_sc_metrics"]
    raw_1a_sc = raw_stage1a_eval["per_body_scenario_probes"]

    chat_native_gains: list[float] = []
    chat_oracle_gains: list[float] = []
    chat_ssm_tp_gains: list[float] = []
    chat_probe_deltas: list[float] = []
    chat_native_vals: list[float] = []
    raw_base_native_vals: list[float] = []
    chat_oracle_tp_vals: list[float] = []
    raw_base_oracle_tp_vals: list[float] = []
    chat_ssm_tp_vals: list[float] = []

    p_tag = str(raw_stage1b_eval["primary_alpha_tag"])
    z_tag = str(raw_stage1b_eval["zero_alpha_tag"])

    if chat_1b_eval is not None:
        c1b_sc = chat_1b_eval["per_target_sc_metrics"]
        for pair in pairs:
            b_id, i_id = pair["base_body_id"], pair["instruct_body_id"]
            for sid, i_chat_rec in c1b_sc.get(i_id, {}).items():
                b_raw_rec = raw_1b_sc.get(b_id, {}).get(sid)
                if b_raw_rec is None:
                    continue
                c_nat = float(i_chat_rec["base_native_acc"])
                b_nat = float(b_raw_rec["base_native_acc"])
                chat_native_vals.append(c_nat)
                raw_base_native_vals.append(b_nat)
                chat_native_gains.append(c_nat - b_nat)

                c_orc = _extract_shard_donor_avg_metric(
                    i_chat_rec, "oracle_subspace_k8", "true_push", donor_ids=None, primary_tag=p_tag, zero_tag=z_tag
                )
                b_orc = _extract_shard_donor_avg_metric(
                    b_raw_rec, "oracle_subspace_k8", "true_push", donor_ids=None, primary_tag=p_tag, zero_tag=z_tag
                )
                if c_orc is not None and b_orc is not None:
                    chat_oracle_tp_vals.append(c_orc)
                    raw_base_oracle_tp_vals.append(b_orc)
                    chat_oracle_gains.append(c_orc - b_orc)

                c_ssm = _extract_shard_donor_avg_metric(
                    i_chat_rec, "cross_arch_transfer", "true_push", donor_ids=ssm_donors or None, primary_tag=p_tag, zero_tag=z_tag
                )
                b_ssm = _extract_shard_donor_avg_metric(
                    b_raw_rec, "cross_arch_transfer", "true_push", donor_ids=ssm_donors or None, primary_tag=p_tag, zero_tag=z_tag
                )
                if c_ssm is not None and b_ssm is not None:
                    chat_ssm_tp_vals.append(c_ssm)
                    chat_ssm_tp_gains.append(c_ssm - b_ssm)

                if i_id in chat_1a_probes and sid in chat_1a_probes[i_id]:
                    c_pr = chat_1a_probes[i_id][sid].get("d75_ridge_probe_acc")
                    b_pr = raw_1a_sc.get(b_id, {}).get(sid, {}).get("d75_ridge_probe_acc")
                    if c_pr is not None and b_pr is not None:
                        chat_probe_deltas.append(float(c_pr) - float(b_pr))
    elif chat_1a_probes:
        for pair in pairs:
            b_id, i_id = pair["base_body_id"], pair["instruct_body_id"]
            for sid, i_map in chat_1a_probes.get(i_id, {}).items():
                c_pr = i_map.get("d75_ridge_probe_acc")
                b_pr = raw_1a_sc.get(b_id, {}).get(sid, {}).get("d75_ridge_probe_acc")
                if c_pr is not None and b_pr is not None:
                    chat_probe_deltas.append(float(c_pr) - float(b_pr))

    ci_nat = _paired_bootstrap_mean_ci(chat_native_gains, n_boot=n_boot, alpha=0.05, seed=seed + 1201)
    ci_orc = _paired_bootstrap_mean_ci(chat_oracle_gains, n_boot=n_boot, alpha=0.05, seed=seed + 1202)
    ci_ssm = _paired_bootstrap_mean_ci(chat_ssm_tp_gains, n_boot=n_boot, alpha=0.05, seed=seed + 1203)
    ci_prb = _paired_bootstrap_mean_ci(chat_probe_deltas, n_boot=n_boot, alpha=0.05, seed=seed + 1204)

    positive_instruct_gain = bool(
        (ci_nat["available"] and ci_nat["ci_low"] > 0.0)
        or (ci_orc["available"] and ci_orc["ci_low"] > 0.0)
    )

    return {
        "available": True,
        "has_stage1a_chat": bool(chat_stage1a_dir is not None),
        "has_stage1b_chat": bool(chat_shards_dir is not None),
        "n_paired_shards": int(len(chat_native_gains)),
        "instruct_bodies": tf_instructs,
        "chat_instruct_native_acc": _mean_ddof0_ddof1(chat_native_vals),
        "raw_base_native_acc": _mean_ddof0_ddof1(raw_base_native_vals),
        "chat_instruct_oracle_k8_tp": _mean_ddof0_ddof1(chat_oracle_tp_vals),
        "raw_base_oracle_k8_tp": _mean_ddof0_ddof1(raw_base_oracle_tp_vals),
        "chat_instruct_ssm_xarch_tp": _mean_ddof0_ddof1(chat_ssm_tp_vals),
        "paired_chat_instruct_minus_raw_base_native_acc": ci_nat,
        "paired_chat_instruct_minus_raw_base_oracle_tp": ci_orc,
        "paired_chat_instruct_minus_raw_base_ssm_xarch_tp": ci_ssm,
        "paired_chat_instruct_minus_raw_base_d75_probe": ci_prb,
        "positive_instruct_gain": positive_instruct_gain,
        "min_shard_cosine": None if chat_1b_eval is None else chat_1b_eval["min_shard_cosine"],
        "max_hook_logit_abs_diff": None if chat_1b_eval is None else chat_1b_eval["max_hook_logit_abs_diff"],
        "all_hook_parity_ok": None if chat_1b_eval is None else bool(chat_1b_eval["all_hook_parity_ok"]),
    }


# ---------------------------------------------------------------------------
# Pre-Registered Gates E17E-G1..G5, Branch A..E + INDETERMINATE, & Verdict
# ---------------------------------------------------------------------------


def _evaluate_gates_and_branch(
    *,
    scenarios: Sequence[ScenarioSpec],
    stage1a_manifest: Mapping[str, Any],
    stage1b_manifest: Mapping[str, Any],
    stage1a_eval: Mapping[str, Any],
    stage1b_eval: Mapping[str, Any],
    steered_metrics: Mapping[str, Any],
    stats_audit: Mapping[str, Any],
    chat_control: Mapping[str, Any],
    roles_info: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Evaluate E17E-G1..G5, Double Dissociation Branch A..E/INDETERMINATE, and verdict."""
    # --- E17E-G1: Confirmatory hygiene, DOF & hook parity ---
    exp17_seeds = frozenset(17000 + j * 101 for j in range(36))
    seed_1a = int(stage1a_manifest.get("seed_base", stage1a_manifest.get("seed", EXP17E_SEED_BASE)))
    seed_1b = int(stage1b_manifest.get("seed", EXP17E_SEED_BASE))
    seed_not_17000 = (
        seed_1a != 17000
        and seed_1b != 17000
        and all(sc.seed not in exp17_seeds for sc in scenarios)
    )

    hyg_1b = [r["hygiene"] for r in stage1b_eval["shard_records"]]
    overlap_vals = [float(h.get("max_group_overlap_ratio", 0.0)) for h in hyg_1b]
    cov_vals = [float(h.get("min_train_edge_coverage_s2s", 1.0)) for h in hyg_1b]
    base_state_vals = [int(sc.n_base_states or 0) for sc in scenarios]

    overlap_ratio = max(overlap_vals) if overlap_vals else 0.0
    min_edge_cov = min(cov_vals) if cov_vals else 0.0
    min_base_states = min(base_state_vals) if base_state_vals else 0
    dof_audit = stats_audit["orthogonal_dof_support"]

    rc_pw = steered_metrics["readout_capable_mode_a"]["pair_weighted"]
    rc_oracle_tp = float(rc_pw.get("oracle_subspace_k8", {}).get("true_push", 0.0))
    n_rc = int(stage1b_eval["n_readout_capable"])

    g1_checks = {
        "seed_not_17000": bool(seed_not_17000),
        "zero_group_overlap": bool(overlap_ratio == 0.0),
        "min_edge_coverage_eq_1": bool(min_edge_cov >= 1.0 - 1e-12),
        "min_base_states_ge_256": bool(min_base_states >= EXP17E_MIN_BASE_STATES),
        "o8_dof_support_ge_5x": bool(
            int(dof_audit["n_train_edges_per_action"]) >= EXP17E_MIN_FOLD_EDGES_PER_ACTION
            and float(dof_audit["support_ratio"]) >= EXP17E_MIN_DOF_SUPPORT_RATIO
            and not bool(dof_audit["underdetermined"])
            and bool(stage1a_eval["all_folds_strict_guard_ok"])
        ),
        "hook_parity_and_cosine_ge_0p999": bool(stage1b_eval["all_hook_parity_ok"]),
        "readout_capable_ge_1_and_oracle_tp_gt_0": bool(n_rc >= 1 and rc_oracle_tp > 0.0),
    }
    g1_passed = all(g1_checks.values())

    # --- Shared Branch & Gate Observables (Non-Comm) ---
    nc_cis = stats_audit["paired_inst_minus_base_noncomm"]
    native_ci = nc_cis.get("base_native_acc", {})
    oracle_ci = nc_cis.get("oracle_subspace_k8_tp", {})
    probe_ci = nc_cis.get("d75_ridge_probe_acc", {})
    self_tp_ci = nc_cis.get("self_sheaf_tp", {})
    ssm_tp_ci = nc_cis.get("ssm_xarch_tp", {})
    tf_tp_ci = nc_cis.get("tf_xarch_tp", {})

    native_gain_ok = bool(native_ci.get("available") and float(native_ci.get("ci_low", -1.0)) > 0.0)
    oracle_gain_ok = bool(oracle_ci.get("available") and float(oracle_ci.get("ci_low", -1.0)) > 0.0)
    self_gain_ok = bool(self_tp_ci.get("available") and float(self_tp_ci.get("ci_low", -1.0)) > 0.0)
    delta_probe = float(probe_ci.get("point_estimate", 0.0)) if probe_ci.get("available") else 0.0

    # Non-Comm vs Comm 1-dir AUROC
    xarch_auroc_blk = stats_audit["noncomm_vs_comm_auroc"].get("xarch_true_push", {})
    self_auroc_blk = stats_audit["noncomm_vs_comm_auroc"].get("self_true_push", {})
    xarch_auc_ci_lo = float(xarch_auroc_blk.get("bootstrap_ci", {}).get("ci_low", 0.0)) if xarch_auroc_blk.get("available") else 0.0
    self_auc_ci_lo = float(self_auroc_blk.get("bootstrap_ci", {}).get("ci_low", 0.0)) if self_auroc_blk.get("available") else 0.0
    xarch_auc_pt = float(xarch_auroc_blk.get("mann_whitney", {}).get("auroc", 0.5)) if xarch_auroc_blk.get("available") else 0.5

    # E17E-G2
    g2_checks = {
        "noncomm_inst_gt_base_native_acc_ci": native_gain_ok,
        "noncomm_inst_gt_base_oracle_k8_tp_ci": oracle_gain_ok,
        "noncomm_delta_probe_le_pos_0p05": bool(delta_probe <= 0.05),
        "noncomm_gt_comm_auroc_ci_gt_0p50": bool(xarch_auc_ci_lo > 0.50 or self_auc_ci_lo > 0.50),
    }
    g2_passed = all(g2_checks.values())

    # E17E-G3: SSM-Base -> Instruct causal steering on Non-Comm
    nc_inst_ssm = steered_metrics["mode_a"]["noncommutative"]["tf_instruct"]["ssm_base"]
    ssm_pw_xa = nc_inst_ssm["pair_weighted"].get("cross_arch_transfer", {})
    ssm_ts_xa = nc_inst_ssm["target_shard"].get("cross_arch_transfer", {})
    ssm_pw_tp = float(ssm_pw_xa.get("true_push", 0.0))
    ssm_ts_tp = float(ssm_ts_xa.get("true_push", 0.0))
    ssm_pw_mf = float(ssm_pw_xa.get("margin_flip", 0.0))
    ssm_ts_mf = float(ssm_ts_xa.get("margin_flip", 0.0))

    beats_5_nulls_pw = True
    beats_5_nulls_ts = True
    for nc in _SYMMETRIC_CONTROLS_5:
        n_pw_tp = float(nc_inst_ssm["pair_weighted"].get(nc, {}).get("true_push", 0.0))
        n_ts_tp = float(nc_inst_ssm["target_shard"].get(nc, {}).get("true_push", 0.0))
        if ssm_pw_tp <= n_pw_tp:
            beats_5_nulls_pw = False
        if ssm_ts_tp <= n_ts_tp:
            beats_5_nulls_ts = False

    ssm_inst_gt_base_ci = bool(ssm_tp_ci.get("available") and float(ssm_tp_ci.get("ci_low", -1.0)) > 0.0)
    g3_checks = {
        "ssm_to_inst_true_push_gt_0_both_aggs": bool(ssm_pw_tp > 0.0 and ssm_ts_tp > 0.0),
        "ssm_to_inst_margin_flip_gt_0_both_aggs": bool(ssm_pw_mf > 0.0 and ssm_ts_mf > 0.0),
        "ssm_to_inst_beats_all_5_nulls_pair_weighted": bool(beats_5_nulls_pw),
        "ssm_to_inst_beats_all_5_nulls_target_shard": bool(beats_5_nulls_ts),
        "ssm_to_inst_gt_base_ci_gt_0": ssm_inst_gt_base_ci,
    }
    g3_passed = all(g3_checks.values())

    # TF-Base -> Instruct causal steering check (symmetric to G3)
    nc_inst_tf = steered_metrics["mode_a"]["noncommutative"]["tf_instruct"]["tf_base"]
    tf_pw_xa = nc_inst_tf["pair_weighted"].get("cross_arch_transfer", {})
    tf_ts_xa = nc_inst_tf["target_shard"].get("cross_arch_transfer", {})
    tf_pw_tp = float(tf_pw_xa.get("true_push", 0.0))
    tf_ts_tp = float(tf_ts_xa.get("true_push", 0.0))
    tf_pw_mf = float(tf_pw_xa.get("margin_flip", 0.0))
    tf_ts_mf = float(tf_ts_xa.get("margin_flip", 0.0))

    tf_beats_5_nulls = True
    for nc in _SYMMETRIC_CONTROLS_5:
        n_pw_tp = float(nc_inst_tf["pair_weighted"].get(nc, {}).get("true_push", 0.0))
        n_ts_tp = float(nc_inst_tf["target_shard"].get(nc, {}).get("true_push", 0.0))
        if tf_pw_tp <= n_pw_tp or tf_ts_tp <= n_ts_tp:
            tf_beats_5_nulls = False

    tf_inst_gt_base_ci = bool(tf_tp_ci.get("available") and float(tf_tp_ci.get("ci_low", -1.0)) > 0.0)
    tf_to_inst_ok = bool(
        tf_pw_tp > 0.0
        and tf_ts_tp > 0.0
        and tf_pw_mf > 0.0
        and tf_ts_mf > 0.0
        and tf_beats_5_nulls
        and tf_inst_gt_base_ci
    )

    # Commutative negative control comparison
    cm_inst_ssm = steered_metrics["mode_a"]["commutative"]["tf_instruct"]["ssm_base"]
    cm_ssm_tp = float(cm_inst_ssm["target_shard"].get("cross_arch_transfer", {}).get("true_push", 0.0))
    comm_below_noncomm = bool(xarch_auc_pt > 0.50 and ssm_ts_tp > cm_ssm_tp)

    # --- Branch Classification (A..E + INDETERMINATE) per SPEC.md §6.1 ---
    chat_avail = bool(chat_control.get("available", False))
    chat_pos = bool(chat_control.get("positive_instruct_gain", False))

    probe_shift_diag = {
        "delta_probe_inst_minus_base": _clean_float(delta_probe),
        "abs_delta_probe": _clean_float(abs(delta_probe)),
        "pure_readout_opening_band_abs_le_0p05": bool(abs(delta_probe) <= 0.05),
        "positive_upgrade_gt_0p05": bool(delta_probe > 0.05),
        "negative_drop_lt_neg_0p05": bool(delta_probe < -0.05),
    }

    if (not native_gain_ok) and (not oracle_gain_ok) and chat_avail and chat_pos:
        branch = "E"
        branch_label = "Branch E: Chat-Template Format Artifact"
        rationale = (
            "Matched raw-completion Instruct-minus-Base native & oracle steering gains are null "
            "(ci_low <= 0), while separated chat-template control shows positive Instruct gain."
        )
    elif delta_probe > 0.05 and (native_gain_ok or oracle_gain_ok or self_gain_ok):
        branch = "D"
        branch_label = "Branch D: Internal Representation Upgrade"
        rationale = (
            "Non-commutative d75% Ridge probe accuracy increases by > +0.05 from Base to Instruct "
            "alongside positive Instruct native/steering gain."
        )
    elif (
        g2_passed
        and g3_passed
        and tf_to_inst_ok
        and (self_gain_ok or oracle_gain_ok)
        and abs(delta_probe) <= 0.05
        and comm_below_noncomm
    ):
        branch = "A"
        branch_label = "Branch A: Pure H1 (Readout Opening + Universal Linear Sheaf)"
        rationale = (
            "E17E-G2 and E17E-G3 hold: SSM-Base->Instruct and TF-Base->Instruct both achieve "
            "positive TRUE_PUSH exceeding Base and all 5 symmetric nulls with |delta_probe| <= 0.05 "
            "and Comm arm below Non-Comm."
        )
    elif tf_to_inst_ok and (not g3_passed) and abs(delta_probe) <= 0.05:
        branch = "C"
        branch_label = "Branch C: Family-Asymmetric Coordination (TF-Base->Inst only)"
        rationale = (
            "TF-Base->Instruct achieves positive TRUE_PUSH exceeding Base and all 5 nulls with "
            "|delta_probe| <= 0.05, while SSM-Base->Instruct fails."
        )
    elif (native_gain_ok or self_gain_ok) and (not g3_passed) and (not tf_to_inst_ok) and delta_probe <= 0.05:
        branch = "B"
        branch_label = "Branch B: Pure H2 (Instruct-Private / Zhou Coordination)"
        rationale = (
            "Instruct native/self-sheaf readout opens over Base while both cross-model donors "
            "(SSM-Base->Inst and TF-Base->Inst) fail; delta_probe <= +0.05."
        )
    else:
        branch = "INDETERMINATE"
        branch_label = "INDETERMINATE: No Definitive Branch A-E Pattern"
        rationale = (
            "Neither raw completion nor chat-template control satisfies any pre-registered "
            "Branch A-E double-dissociation pattern."
        )

    # --- E17E-G4: Double dissociation H1 vs H2 ---
    nc_inst_self_tp = float(
        steered_metrics["mode_a"]["noncommutative"]["tf_instruct"]["all_donors"]["target_shard"]
        .get("self_sheaf", {})
        .get("true_push", 0.0)
    )
    g4_checks = {
        "definitive_branch_classified": bool(branch in ("A", "B", "C", "D", "E")),
        "three_way_donor_contrast_evaluated": bool(
            roles_info["ssm_donors"] and roles_info["tf_bases"] and roles_info["tf_instructs"]
        ),
        "probe_invariance_audited": bool(probe_ci.get("available", False)),
    }
    g4_passed = all(g4_checks.values())

    # --- E17E-G5: LOSO non-dominance, multiplicity & fluency ---
    loso_blk = stats_audit["loso_sensitivity_noncomm"]
    loso_tp = loso_blk.get("inst_minus_base_ssm_xarch_true_push", {})
    loso_mf = loso_blk.get("inst_minus_base_ssm_xarch_margin_flip", {})
    loso_self = loso_blk.get("inst_minus_base_self_sheaf_true_push", {})
    loso_tf_tp = loso_blk.get("inst_minus_base_tf_xarch_true_push", {})
    loso_nat = loso_blk.get("inst_minus_base_native_acc", {})

    # Check LOSO non-dominance on the primary branch-relevant gains
    if branch == "A":
        loso_targets = [loso_tp, loso_mf]
    elif branch == "C":
        loso_targets = [loso_tf_tp]
    elif branch in ("B", "D"):
        loso_targets = [loso_self if loso_self.get("available") else loso_nat]
    elif branch == "E":
        loso_targets = []
    else:
        loso_targets = [loso_tp, loso_mf]

    if branch == "E":
        loso_ok = bool(chat_pos)
    else:
        loso_ok = len(loso_targets) > 0 and all(
            bool(lt.get("available"))
            and not bool(lt.get("dominance_warning", True))
            and not bool(lt.get("any_sign_flip", True))
            for lt in loso_targets
        )

    perm_aud = stats_audit["permutation_floor_multiplicity"]
    p_holm = perm_aud.get("p_holm", {})
    p_bh = perm_aud.get("p_bh_fdr", {})

    if branch == "A":
        req_mult_keys = [
            "inst_minus_base_native_acc",
            "inst_minus_base_ssm_xarch_tp",
            "inst_ssm_gt_pure_zero_out_tp",
            "inst_ssm_gt_haar_random_gauge_null_tp",
            "inst_ssm_gt_rewired_action_null_tp",
        ]
    elif branch == "C":
        req_mult_keys = ["inst_minus_base_tf_xarch_tp"] + (
            ["inst_minus_base_native_acc"] if native_gain_ok else []
        )
    elif branch in ("B", "D"):
        req_mult_keys = [
            "inst_minus_base_native_acc" if native_gain_ok else "inst_minus_base_self_sheaf_tp"
        ]
    elif branch == "E":
        req_mult_keys = []
    else:
        req_mult_keys = ["inst_minus_base_native_acc"]

    if branch == "E":
        mult_ok = bool(chat_pos)
    else:
        mult_ok = len(req_mult_keys) > 0 and all(
            float(p_holm.get(k, 1.0)) <= 0.05 and float(p_bh.get(k, 1.0)) <= 0.05
            for k in req_mult_keys
        )

    max_ent_shift = float(stage1b_eval["max_entropy_shift_abs"])
    g5_checks = {
        "loso_non_dominant_and_no_sign_flip": bool(loso_ok),
        "permutation_floor_holm_and_bh_fdr_le_0p05": bool(mult_ok),
        "ddof1_unbiased_std_reported": True,
        "fluency_max_entropy_shift_le_1p50": bool(max_ent_shift <= 1.50),
    }
    g5_passed = all(g5_checks.values())

    # --- Overall Verdict Rule ---
    if not g1_passed:
        verdict = "INVALID"
    elif branch == "INDETERMINATE":
        verdict = "INDETERMINATE"
    elif not g5_passed:
        verdict = f"UNCONFIRMED_G5_BRANCH_{branch}"
    else:
        verdict = f"CONFIRMED_BRANCH_{branch}"

    gates_dict = {
        "E17E-G1": {
            "name": "confirmatory_hygiene_dof_and_hook_parity",
            "passed": bool(g1_passed),
            "checks": g1_checks,
            "observed": {
                "seed_1b": seed_1b,
                "max_group_overlap_ratio": _clean_float(overlap_ratio),
                "min_train_edge_coverage_s2s": _clean_float(min_edge_cov),
                "min_base_states": int(min_base_states),
                "min_fold_edges_per_action": int(dof_audit["n_train_edges_per_action"]),
                "min_o8_support_ratio": _clean_float(float(dof_audit["support_ratio"])),
                "max_hook_logit_abs_diff": float(stage1b_eval["max_hook_logit_abs_diff"]),
                "min_shard_cosine": float(stage1b_eval["min_shard_cosine"]),
                "n_readout_capable": n_rc,
                "readout_capable_oracle_k8_tp": _clean_float(rc_oracle_tp),
            },
        },
        "E17E-G2": {
            "name": "base_to_instruct_readout_opening_and_algebra_stratification",
            "passed": bool(g2_passed),
            "checks": g2_checks,
            "observed": {
                "delta_native_acc_ci_low": float(native_ci.get("ci_low", 0.0)),
                "delta_oracle_k8_tp_ci_low": float(oracle_ci.get("ci_low", 0.0)),
                "delta_probe_d75": _clean_float(delta_probe),
                "xarch_noncomm_vs_comm_auroc_ci_low": _clean_float(xarch_auc_ci_lo),
            },
        },
        "E17E-G3": {
            "name": "ssm_base_to_instruct_causal_steering",
            "passed": bool(g3_passed),
            "checks": g3_checks,
            "observed": {
                "ssm_to_inst_tp_pair_weighted": _clean_float(ssm_pw_tp),
                "ssm_to_inst_tp_target_shard": _clean_float(ssm_ts_tp),
                "ssm_to_inst_mf_pair_weighted": _clean_float(ssm_pw_mf),
                "ssm_to_inst_mf_target_shard": _clean_float(ssm_ts_mf),
                "ssm_inst_gt_base_ci_low": float(ssm_tp_ci.get("ci_low", 0.0)),
            },
        },
        "E17E-G4": {
            "name": "double_dissociation_h1_vs_h2",
            "passed": bool(g4_passed),
            "checks": g4_checks,
            "observed": {
                "branch": branch,
                "ssm_to_inst_tp": _clean_float(ssm_ts_tp),
                "tf_to_inst_tp": _clean_float(tf_ts_tp),
                "instruct_self_tp": _clean_float(nc_inst_self_tp),
                "delta_probe_d75": _clean_float(delta_probe),
            },
        },
        "E17E-G5": {
            "name": "loso_non_dominance_multiplicity_and_fluency",
            "passed": bool(g5_passed),
            "checks": g5_checks,
            "observed": {
                "loso_tp_max_rel_delta": loso_tp.get("max_rel_delta"),
                "loso_tp_dominance_warning": loso_tp.get("dominance_warning"),
                "n_sig_holm": int(perm_aud.get("n_sig_holm", 0)),
                "n_sig_bh_fdr": int(perm_aud.get("n_sig_bh_fdr", 0)),
                "max_entropy_shift_abs": _clean_float(max_ent_shift),
            },
        },
    }

    n_passed = sum(1 for g in gates_dict.values() if g["passed"])
    gates_root = {
        "gates": gates_dict,
        "verdict": verdict,
        "branch": branch,
        "n_passed": int(n_passed),
        "n_total": len(gates_dict),
    }

    branch_classification = {
        "branch": branch,
        "label": branch_label,
        "rationale": rationale,
        "evidence": {
            "native_gain_ci_gt_0": native_gain_ok,
            "oracle_gain_ci_gt_0": oracle_gain_ok,
            "self_gain_ci_gt_0": self_gain_ok,
            "ssm_to_inst_ok": bool(g3_passed),
            "tf_to_inst_ok": bool(tf_to_inst_ok),
            "comm_below_noncomm": bool(comm_below_noncomm),
            "chat_template_available": chat_avail,
            "chat_template_positive_gain": chat_pos,
            "ssm_to_inst_tp_target_shard": _clean_float(ssm_ts_tp),
            "tf_to_inst_tp_target_shard": _clean_float(tf_ts_tp),
            "instruct_self_tp_target_shard": _clean_float(nc_inst_self_tp),
        },
        "probe_shift_diagnostic": probe_shift_diag,
    }

    return gates_root, branch_classification, verdict


# ---------------------------------------------------------------------------
# Stage 2 Orchestrator & Console Summary
# ---------------------------------------------------------------------------


def _build_warnings(
    stage1a_eval: Mapping[str, Any],
    stage1b_eval: Mapping[str, Any],
    stats_audit: Mapping[str, Any],
    branch_cls: Mapping[str, Any],
    chat_ctrl: Mapping[str, Any],
) -> list[str]:
    warnings: list[str] = []
    if not bool(stage1a_eval["all_folds_strict_guard_ok"]):
        warnings.append(
            f"Strict K=5 fold guard (>= {EXP17E_MIN_FOLD_EDGES_PER_ACTION} edges/action) failed on one or more scenarios."
        )
    if not bool(stage1b_eval["all_hook_parity_ok"]):
        warnings.append("One or more Stage 1B shards violated hook parity tolerance or min_shard_cosine >= 0.999.")
    if bool(stats_audit["power_estimate_noncomm_vs_comm"].get("underpowered_warning", False)):
        warnings.append("Non-Comm vs Comm AUROC power estimate is < 0.80 (small scenario subset).")
    if bool(stats_audit["permutation_floor_multiplicity"].get("low_permutation_budget_warning", False)):
        warnings.append("Permutation budget warning triggered in audit_permutation_floor.")
    loso_tp = stats_audit["loso_sensitivity_noncomm"].get("inst_minus_base_ssm_xarch_true_push", {})
    if bool(loso_tp.get("dominance_warning", False)):
        warnings.append(
            f"LOSO dominance warning on inst_minus_base_ssm_xarch_true_push (max_rel_delta={loso_tp.get('max_rel_delta')})."
        )
    if bool(branch_cls["probe_shift_diagnostic"].get("negative_drop_lt_neg_0p05", False)):
        warnings.append(
            f"Negative d75 probe shift observed (delta_probe={branch_cls['probe_shift_diagnostic']['delta_probe_inst_minus_base']:.4f})."
        )
    if not bool(chat_ctrl.get("available", False)):
        warnings.append("Separated 12-scenario chat-template control shards were not provided.")
    return warnings


def _print_one_line_summary(summary: Mapping[str, Any]) -> None:
    verdict = str(summary.get("verdict", "N/A"))
    branch = str(summary.get("branch_classification", {}).get("branch", "N/A"))
    gates_map = summary.get("gates", {}).get("gates", {})
    n_pass = sum(1 for g in gates_map.values() if isinstance(g, Mapping) and g.get("passed"))
    n_tot = len(gates_map)
    rt = float(summary.get("runtime_sec", 0.0))
    nc_ssm = (
        summary.get("steered_metrics", {})
        .get("mode_a", {})
        .get("noncommutative", {})
        .get("tf_instruct", {})
        .get("ssm_base", {})
        .get("target_shard", {})
        .get("cross_arch_transfer", {})
    )
    tp = float(nc_ssm.get("true_push", 0.0))
    mf = float(nc_ssm.get("margin_flip", 0.0))
    print(
        f"[exp17e_analyze] verdict={verdict} branch={branch} gates={n_pass}/{n_tot} | "
        f"NonComm SSM->Inst TRUE_PUSH={tp:+.4f} MF={mf:+.4f} | runtime={rt:.2f}s",
        flush=True,
    )


def run_exp17e_stage2(
    *,
    output_dir: str | Path,
    run_dir: str | Path | None = None,
    stage1a_dir: str | Path | None = None,
    stage1b_dir: str | Path | None = None,
    chat_stage1a_dir: str | Path | None = None,
    chat_shards_dir: str | Path | None = None,
    allow_artifacts_output: bool = False,
    render_only: bool = False,
    no_render: bool = False,
    n_boot: int = 10000,
    n_permutations: int = 2000,
    dominance_threshold: float = 0.25,
) -> dict[str, Any]:
    """Run Stage 2 pure-NumPy confirmatory audit + P-6 rendering (or ``--render-only``)."""
    out_dir = validate_output_dir(output_dir, allow_artifacts_output=bool(allow_artifacts_output))

    if render_only:
        summary_path = out_dir / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(
                f"--render-only requires an existing summary.json at {summary_path}."
            )
        summary = load_json_strict(summary_path)
        if not no_render:
            render_all_exp17e_confirmatory_artifacts(summary, out_dir)
        _print_one_line_summary(summary)
        return summary

    t0 = time.perf_counter()
    s1a_path = _resolve_stage1a_dir(run_dir=run_dir, stage1a_dir=stage1a_dir)
    s1b_path = _resolve_stage1b_dir(run_dir=run_dir, stage1b_dir=stage1b_dir)
    c1a_path = _resolve_optional_subdir(chat_stage1a_dir, run_dir, "stage1a_chat_template_activations")
    c1b_path = _resolve_optional_subdir(chat_shards_dir, run_dir, "stage1b_chat_template_shards")

    s1a_loaded = load_stage1a_manifest_and_shards(s1a_path)
    s1b_loaded = load_stage1b_manifest_and_shards(s1b_path)

    roles_info = resolve_model_roles_from_manifest(s1b_loaded["manifest"]["models"])
    scenarios = s1b_loaded["scenarios"]

    stage1a_eval = _evaluate_stage1a_probes_and_rollout(
        s1a_loaded["scenarios"],
        s1a_loaded["shards_by_body_sc"],
        roles_info,
        seed=int(s1b_loaded["manifest"].get("seed", EXP17E_SEED_BASE)),
    )
    p_alpha_raw = s1b_loaded["manifest"].get(
        "primary_alpha",
        s1b_loaded["manifest"].get("config", {}).get("primary_alpha", EXP17E_PRIMARY_ALPHA),
    )
    stage1b_eval = _evaluate_stage1b_shards(
        scenarios,
        s1b_loaded["shards_by_target_sc"],
        roles_info,
        primary_alpha=float(p_alpha_raw),
    )

    steered_metrics = _build_steered_metrics_summary(stage1b_eval, roles_info)
    stats_audit = _build_stats_audit(
        scenarios,
        stage1a_eval,
        stage1b_eval,
        roles_info,
        n_boot=int(n_boot),
        n_permutations=int(n_permutations),
        dominance_threshold=float(dominance_threshold),
        seed=int(s1b_loaded["manifest"].get("seed", EXP17E_SEED_BASE)),
    )
    chat_control = _evaluate_chat_template_control(
        chat_stage1a_dir=c1a_path,
        chat_shards_dir=c1b_path,
        raw_stage1a_eval=stage1a_eval,
        raw_stage1b_eval=stage1b_eval,
        roles_info=roles_info,
        n_boot=int(n_boot),
        seed=int(s1b_loaded["manifest"].get("seed", EXP17E_SEED_BASE)),
    )

    gates_root, branch_cls, verdict = _evaluate_gates_and_branch(
        scenarios=scenarios,
        stage1a_manifest=s1a_loaded["manifest"],
        stage1b_manifest=s1b_loaded["manifest"],
        stage1a_eval=stage1a_eval,
        stage1b_eval=stage1b_eval,
        steered_metrics=steered_metrics,
        stats_audit=stats_audit,
        chat_control=chat_control,
        roles_info=roles_info,
    )

    warnings = _build_warnings(stage1a_eval, stage1b_eval, stats_audit, branch_cls, chat_control)
    hygiene = {
        "n_scenarios": int(len(scenarios)),
        "n_noncommutative": int(sum(1 for s in scenarios if s.algebra_class == "noncommutative")),
        "n_commutative": int(sum(1 for s in scenarios if s.algebra_class == "commutative")),
        "n_shards": int(stage1b_eval["n_shards"]),
        "n_readout_capable": int(stage1b_eval["n_readout_capable"]),
        "min_base_states": int(min(int(sc.n_base_states or 0) for sc in scenarios)),
        "min_fold_edges_per_action": int(stage1a_eval["min_fold_edges_per_action"]),
        "min_o8_support_ratio": float(stage1a_eval["min_o8_support_ratio"]),
        "all_folds_strict_guard_ok": bool(stage1a_eval["all_folds_strict_guard_ok"]),
        "max_hook_logit_abs_diff": float(stage1b_eval["max_hook_logit_abs_diff"]),
        "min_shard_cosine": float(stage1b_eval["min_shard_cosine"]),
        "all_hook_parity_ok": bool(stage1b_eval["all_hook_parity_ok"]),
        "max_entropy_shift_abs": float(stage1b_eval["max_entropy_shift_abs"]),
        "l0_diagnostics_count": int(len(s1a_loaded["l0_diagnostics"])),
        "l0_vs_hidden_states0_min_cos_min": (
            min(float(r["l0_vs_hidden_states0_min_cos"]) for r in s1a_loaded["l0_diagnostics"] if r["l0_vs_hidden_states0_min_cos"] is not None)
            if any(r["l0_vs_hidden_states0_min_cos"] is not None for r in s1a_loaded["l0_diagnostics"])
            else None
        ),
        "l0_vs_hidden_states0_max_abs_diff_max": (
            max(float(r["l0_vs_hidden_states0_max_abs_diff"]) for r in s1a_loaded["l0_diagnostics"] if r["l0_vs_hidden_states0_max_abs_diff"] is not None)
            if any(r["l0_vs_hidden_states0_max_abs_diff"] is not None for r in s1a_loaded["l0_diagnostics"])
            else None
        ),
        "stage1a_config_signature": str(s1a_loaded["manifest"].get("config_signature", "")),
        "stage1b_config_signature": str(s1b_loaded["manifest"].get("config_signature", "")),
    }

    probe_and_rollout = {
        "probe_summary_by_arm_and_body": stage1a_eval["probe_summary_by_arm_and_body"],
        "rollout_summary_by_arm_and_body": stage1a_eval["rollout_summary_by_arm_and_body"],
        "rollout_summary_by_arm_and_role": stage1a_eval["rollout_summary_by_arm_and_role"],
        "static_gauge_alignment_cosine": stage1a_eval["static_gauge_alignment_cosine"],
        "fold_dof_audit_rows": stage1a_eval["fold_dof_audit_rows"],
    }

    summary: dict[str, Any] = {
        "schema_version": EXP17E_SUMMARY_SCHEMA_VERSION,
        "analysis_version": EXP17E_ANALYSIS_VERSION,
        "mode": str(s1b_loaded["manifest"].get("mode", "unknown")),
        "mock_models": bool(s1b_loaded["manifest"].get("mock_models", False)),
        "runtime_sec": _clean_float(float(time.perf_counter() - t0)),
        "config": {
            "primary_stalk_dim": EXP17E_PRIMARY_STALK_DIM,
            "stalk_dims": list(EXP17E_STALK_DIMS),
            "n_cv_folds": EXP17E_N_CV_FOLDS,
            "n_boot": int(n_boot),
            "n_permutations": int(n_permutations),
            "dominance_threshold": float(dominance_threshold),
            "control_conditions": list(EXP17E_CONTROL_CONDITIONS),
            "stage1b_config": dict(s1b_loaded["manifest"].get("config", {})),
        },
        "models": roles_info,
        "hygiene": hygiene,
        "gates": gates_root,
        "branch_classification": branch_cls,
        "verdict": verdict,
        "steered_metrics": steered_metrics,
        "probe_and_rollout": probe_and_rollout,
        "stats_audit": stats_audit,
        "chat_template_control": chat_control,
        "warnings": warnings,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    save_json_atomic(out_dir / "summary.json", summary)

    if not no_render:
        render_all_exp17e_confirmatory_artifacts(summary, out_dir)

    _print_one_line_summary(summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 2 pure-NumPy confirmatory analyzer & P-6 viewer CLI for exp17e."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Root directory containing stage1a_activations/ and stage1b_steer_shards/.",
    )
    parser.add_argument(
        "--stage1a-dir",
        type=Path,
        default=None,
        help="Path to Stage 1A stage1a_activations/ directory.",
    )
    parser.add_argument(
        "--stage1b-dir",
        type=Path,
        default=None,
        help="Path to Stage 1B stage1b_steer_shards/ directory.",
    )
    parser.add_argument(
        "--chat-stage1a-dir",
        type=Path,
        default=None,
        help="Optional path to separated Stage 1A chat-template activations directory.",
    )
    parser.add_argument(
        "--chat-shards-dir",
        type=Path,
        default=None,
        help="Optional path to separated Stage 1B chat-template steering shards directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for summary.json, 4 PNG figures, and report.html.",
    )
    parser.add_argument(
        "--allow-artifacts-output",
        action="store_true",
        help="Explicitly allow writing outputs under an 'artifacts' path segment.",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Read existing <output-dir>/summary.json strictly read-only and render PNGs + report.html.",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Skip rendering PNG figures and report.html (write summary.json only).",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=10000,
        help="Bootstrap resamples for stratified AUROC and paired CIs (default: 10000).",
    )
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=2000,
        help="Permutation count for multiplicity floor audit (default: 2000).",
    )
    parser.add_argument(
        "--dominance-threshold",
        type=float,
        default=0.25,
        help="LOSO dominance relative delta threshold (default: 0.25).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Stage 2 ``exp17e_confirmatory_analyze``."""
    args = build_arg_parser().parse_args(argv)
    run_exp17e_stage2(
        output_dir=args.output_dir,
        run_dir=args.run_dir,
        stage1a_dir=args.stage1a_dir,
        stage1b_dir=args.stage1b_dir,
        chat_stage1a_dir=args.chat_stage1a_dir,
        chat_shards_dir=args.chat_shards_dir,
        allow_artifacts_output=bool(args.allow_artifacts_output),
        render_only=bool(args.render_only),
        no_render=bool(args.no_render),
        n_boot=int(args.n_boot),
        n_permutations=int(args.n_permutations),
        dominance_threshold=float(args.dominance_threshold),
    )
    return 0


__all__ = [
    "EXP17E_ANALYSIS_VERSION",
    "EXP17E_EXTRACT_MANIFEST_SCHEMA_VERSION",
    "EXP17E_STEER_MANIFEST_SCHEMA_VERSION",
    "EXP17E_SUMMARY_SCHEMA_VERSION",
    "build_arg_parser",
    "load_stage1a_manifest_and_shards",
    "load_stage1b_manifest_and_shards",
    "main",
    "resolve_model_roles_from_manifest",
    "run_exp17e_stage2",
    "validate_output_dir",
]


if __name__ == "__main__":
    raise SystemExit(main())
