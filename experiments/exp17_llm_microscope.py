"""Stage 2 of exp17 (R-6a): Pure-NumPy Local CPU LLM Representation Microscope CLI.

Loads Stage 1 ``.safetensors`` + ``.json`` activation bundles from
``--activations-dir`` (containing ``manifest.json``) and runs ``ghost.probe``
Layer-0 surface-token control, multi-body consensus, Axis-2 intrinsic topology,
Self-Atlas OOD anomaly detection, cellular sheaf commutator probing, optional
6W Atlas auxiliary profiling, and optional OFAT preprocessing / Layer-0 mask
comparisons.

INV-1 / Local CPU Isolation:
ZERO ``torch``, ZERO ``transformers``, ZERO ``pickle`` imports, and ZERO bare
``assert`` statements.

Usage:
    python experiments/exp17_llm_microscope.py --activations-dir /tmp/exp17_mock_pilot/activations --run-ofat-preprocess --output-dir /tmp/exp17_mock_pilot
    python experiments/exp17_llm_microscope.py --activations-dir /tmp/exp17_llm_extract/activations --output-dir /tmp/exp17_llm_microscope
"""

from __future__ import annotations

import argparse
import json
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

from ghost.core.types import EmbeddingBundle
from ghost.genesis.ood_detector import TwoAxisOODConfig, TwoAxisOODDetector
from ghost.probe import (
    EXP17_BUNDLE_SCHEMA_VERSION,
    EXP17_PREPROCESS_VERSION,
    EXP17_SCENARIO_VERSION,
    PREPROCESS_METHODS,
    ZERO_ROW_POLICIES,
    MicroscopeConfig,
    analyze_depth_layer_control,
    audit_scenario_suite,
    build_exp17_scenarios,
    evaluate_sheaf_commutator,
    load_activation_bundle,
    load_json_strict,
    preprocess_embeddings,
    run_microscope_analysis,
    save_json_atomic,
)
from ghost.probe.scenarios import ScenarioSpec

MICROSCOPE_SUMMARY_SCHEMA_VERSION: str = "exp17_microscope_summary_v1"
DEFAULT_ATLAS_6W_PATH: Path = (
    _REPO_ROOT / "artifacts" / "ghost-atlas-v1" / "track4_ood" / "ood_detector_6world.json"
)
PILOT_SCENARIO_IDS: tuple[str, ...] = (
    "fit_comm_dual_counter",
    "fit_noncomm_perm5_slots",
    "eval_comm_clock_rings",
    "eval_noncomm_cards_perm",
    "eval_qa_arith_diffmod",
    "anom_halluc_fictional_geo",
)
_DEGENERATE_ABS_TOL: float = 1e-15
_ZERO_ROW_REL_TOL: float = 1e-12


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
            "--allow-artifacts-output. Use /tmp/exp17_llm_microscope or pass "
            "--allow-artifacts-output explicitly."
        )
    return out_path


def _depth_label(pct: float) -> str:
    fval = float(pct)
    if abs(fval - round(fval)) < 1e-9:
        return str(int(round(fval)))
    return f"{fval:g}"


def _depth_tensor_key(pct: float) -> str:
    return f"emb__d{_depth_label(pct)}"


def _safe_mean(values: Sequence[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64))) if len(values) > 0 else 0.0


def _reconstruct_scenarios_from_manifest(manifest: Mapping[str, Any]) -> tuple[ScenarioSpec, ...]:
    """Reconstruct exact deterministic ``ScenarioSpec``s matching Stage 1 ``manifest.json``."""
    mode = str(manifest.get("mode", "full"))
    seed = int(manifest.get("seed", 17000))
    n_anchors = int(manifest.get("n_anchors", 160))
    manifest_sc_list = manifest.get("scenarios")
    if not isinstance(manifest_sc_list, list) or len(manifest_sc_list) == 0:
        raise ValueError("manifest.json is missing a non-empty 'scenarios' list.")

    manifest_ids = [str(entry["scenario_id"]) for entry in manifest_sc_list]

    if mode == "quick":
        base_suite = build_exp17_scenarios(n_anchors=n_anchors, quick=True, seed=seed)
    else:
        base_suite = build_exp17_scenarios(n_anchors=n_anchors, quick=False, seed=seed)

    by_id = {sc.scenario_id: sc for sc in base_suite}
    missing = [sid for sid in manifest_ids if sid not in by_id]
    if missing:
        raise ValueError(
            f"Manifest references scenario IDs not found in exp17 suite (mode={mode!r}): {missing}."
        )
    return tuple(by_id[sid] for sid in manifest_ids)


def _count_near_zero_rows_after_preprocess(
    embeddings: np.ndarray,
    method: str,
) -> int:
    """Count rows that trigger ``zero_row_policy='stabilize'`` for exact diagnostic logging."""
    x = np.asarray(embeddings, dtype=np.float64)
    if method == "raw":
        proc = x
    elif method == "mean_center":
        proc = x - np.mean(x, axis=0, keepdims=True)
    elif method == "abtt_r1":
        xc = x - np.mean(x, axis=0, keepdims=True)
        scale = float(np.max(np.abs(xc)))
        if not math.isfinite(scale) or scale <= _DEGENERATE_ABS_TOL or xc.shape[1] < 2:
            return int(x.shape[0])
        _, _, vt = np.linalg.svd(xc / scale, full_matrices=False)
        v1 = vt[0]
        proc = xc - (xc @ v1)[:, None] * v1[None, :]
    else:
        raise ValueError(f"Unsupported preprocess_method {method!r}.")

    norms = np.linalg.norm(proc, axis=1)
    max_norm = float(np.max(norms)) if norms.size > 0 else 0.0
    if not math.isfinite(max_norm) or max_norm <= _DEGENERATE_ABS_TOL:
        return int(x.shape[0])
    row_tol = max(_ZERO_ROW_REL_TOL * max_norm, _DEGENERATE_ABS_TOL)
    return int(np.count_nonzero(norms <= row_tol))


def _load_stage1_activations(
    activations_dir: Path,
    *,
    layer0_tensor_key: str = "emb__d0",
) -> tuple[
    dict[str, Any],
    tuple[ScenarioSpec, ...],
    dict[str, dict[str, dict[float, np.ndarray]]],
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, str],
    dict[str, Any],
]:
    """Load and validate Stage 1 manifest and every ``(body_id, scenario_id)`` shard."""
    if not isinstance(layer0_tensor_key, str) or not layer0_tensor_key.strip():
        raise ValueError(
            f"layer0_tensor_key must be a non-empty string (got {layer0_tensor_key!r})."
        )
    layer0_key_norm = str(layer0_tensor_key).strip()

    manifest_path = activations_dir / "manifest.json"
    manifest = load_json_strict(manifest_path)

    expected_sig = str(manifest["config_signature"])
    depth_pcts = [float(d) for d in manifest["depth_pcts"]]
    if layer0_key_norm != "emb__d0" and 0.0 not in depth_pcts:
        raise ValueError(
            f"layer0_tensor_key={layer0_key_norm!r} requires depth 0.0 in manifest "
            f"(got depth_pcts={depth_pcts})."
        )
    models_list = manifest.get("models")
    if not isinstance(models_list, list) or len(models_list) < 2:
        raise ValueError("manifest.json must list at least 2 models.")

    scenarios = _reconstruct_scenarios_from_manifest(manifest)
    body_families: dict[str, str] = {
        str(m["body_id"]): str(m["family"]) for m in models_list
    }
    body_ids = [str(m["body_id"]) for m in models_list]

    activations: dict[str, dict[str, dict[float, np.ndarray]]] = {
        sc.scenario_id: {} for sc in scenarios
    }
    entropies: dict[str, dict[str, np.ndarray]] = {sc.scenario_id: {} for sc in scenarios}
    cand_accuracies: dict[str, dict[str, float]] = {sc.scenario_id: {} for sc in scenarios}
    vocab_accuracies: dict[str, dict[str, float]] = {sc.scenario_id: {} for sc in scenarios}
    single_tok_rates_by_body: dict[str, list[float]] = {bid: [] for bid in body_ids}
    collision_rates_by_body: dict[str, list[float]] = {bid: [] for bid in body_ids}
    all_finite_by_body: dict[str, bool] = {bid: True for bid in body_ids}

    files_map = manifest.get("files", {})
    for bid in body_ids:
        for sc in scenarios:
            rel_entry = files_map.get(bid, {}).get(sc.scenario_id)
            if isinstance(rel_entry, Mapping):
                st_path = activations_dir / str(rel_entry["safetensors"])
                meta_path = activations_dir / str(rel_entry["metadata"])
            else:
                st_path = activations_dir / bid / f"{sc.scenario_id}.safetensors"
                meta_path = st_path.with_suffix(".json")
                if not meta_path.is_file():
                    meta_path = st_path.with_suffix(".meta.json")

            tensors, meta = load_activation_bundle(
                st_path,
                metadata_path=meta_path,
                expected_config_signature=expected_sig,
            )

            if meta.get("body_id") != bid:
                raise ValueError(
                    f"Shard body_id mismatch in {meta_path}: expected {bid!r}, got {meta.get('body_id')!r}."
                )
            if meta.get("scenario_id") != sc.scenario_id:
                raise ValueError(
                    f"Shard scenario_id mismatch in {meta_path}: expected {sc.scenario_id!r}, "
                    f"got {meta.get('scenario_id')!r}."
                )
            if int(meta.get("n_anchors", -1)) != sc.n_anchors:
                raise ValueError(
                    f"Shard n_anchors mismatch in {meta_path}: expected {sc.n_anchors}, "
                    f"got {meta.get('n_anchors')!r}."
                )

            depth_map: dict[float, np.ndarray] = {}
            tensor_keys_meta = meta.get("depth_tensor_keys", {})
            for d_pct in depth_pcts:
                if d_pct == 0.0 and layer0_key_norm != "emb__d0":
                    t_key = layer0_key_norm
                else:
                    t_key = str(
                        tensor_keys_meta.get(_depth_label(d_pct), _depth_tensor_key(d_pct))
                    )
                if t_key not in tensors:
                    raise ValueError(
                        f"Missing depth tensor {t_key!r} in {st_path} for ({bid}, {sc.scenario_id})."
                    )
                arr64 = np.asarray(tensors[t_key], dtype=np.float64)
                if arr64.ndim != 2 or arr64.shape[0] != sc.n_anchors:
                    raise ValueError(
                        f"Invalid embedding shape {arr64.shape} in {st_path}; "
                        f"expected ({sc.n_anchors}, D)."
                    )
                if not bool(np.all(np.isfinite(arr64))):
                    all_finite_by_body[bid] = False
                    raise ValueError(f"Non-finite embedding values in {st_path} ({t_key}).")
                depth_map[d_pct] = arr64

            ent = np.asarray(tensors["entropies"], dtype=np.float64)
            if ent.ndim != 1 or ent.shape[0] != sc.n_anchors or not bool(np.all(np.isfinite(ent))):
                all_finite_by_body[bid] = False
                raise ValueError(f"Invalid or non-finite 'entropies' tensor in {st_path}.")

            activations[sc.scenario_id][bid] = depth_map
            entropies[sc.scenario_id][bid] = ent
            cand_accuracies[sc.scenario_id][bid] = float(
                meta.get("candidate_top1_acc", meta.get("accuracy", 0.0))
            )
            vocab_accuracies[sc.scenario_id][bid] = float(meta.get("vocab_top1_acc", 0.0))
            single_tok_rates_by_body[bid].append(float(meta.get("single_token_target_rate", 1.0)))
            collision_rates_by_body[bid].append(
                float(meta.get("candidate_first_token_collision_rate", 0.0))
            )

    extraction_metadata: dict[str, Any] = {
        "config_signature": expected_sig,
        "mode": str(manifest.get("mode", "full")),
        "mock_models": bool(manifest.get("mock_models", False)),
        "seed": int(manifest.get("seed", 17000)),
        "n_anchors": int(manifest.get("n_anchors", scenarios[0].n_anchors)),
        "layer0_extraction_mode": manifest.get("layer0_extraction_mode"),
        "layer0_tensor_key": layer0_key_norm,
        "storage_dtype_requested": manifest.get("storage_dtype_requested"),
        "depth_pcts": depth_pcts,
        "models": models_list,
        "per_model_accuracy": {
            bid: _safe_mean([cand_accuracies[sc.scenario_id][bid] for sc in scenarios])
            for bid in body_ids
        },
        "per_model_vocab_accuracy": {
            bid: _safe_mean([vocab_accuracies[sc.scenario_id][bid] for sc in scenarios])
            for bid in body_ids
        },
        "per_model_entropy": {
            bid: _safe_mean([float(np.mean(entropies[sc.scenario_id][bid])) for sc in scenarios])
            for bid in body_ids
        },
        "single_token_target_rates": {
            bid: _safe_mean(single_tok_rates_by_body[bid]) for bid in body_ids
        },
        "candidate_collision_rates": {
            bid: _safe_mean(collision_rates_by_body[bid]) for bid in body_ids
        },
        "all_finite_by_body": all_finite_by_body,
    }
    return (
        manifest,
        scenarios,
        activations,
        entropies,
        cand_accuracies,
        vocab_accuracies,
        body_families,
        extraction_metadata,
    )


def _compute_zero_row_diagnostics(
    scenarios: Sequence[ScenarioSpec],
    activations: Mapping[str, Mapping[str, Mapping[float, np.ndarray]]],
    *,
    preprocess_method: str,
    zero_row_policy: str,
) -> dict[str, Any]:
    total_zero_rows = 0
    per_body: dict[str, int] = {}
    affected_shards: list[dict[str, Any]] = []
    for sc in scenarios:
        for bid, dmap in activations[sc.scenario_id].items():
            per_body.setdefault(bid, 0)
            for d_pct, arr in dmap.items():
                cnt = _count_near_zero_rows_after_preprocess(arr, preprocess_method)
                if cnt > 0:
                    total_zero_rows += cnt
                    per_body[bid] += cnt
                    affected_shards.append(
                        {
                            "scenario_id": sc.scenario_id,
                            "body_id": bid,
                            "depth_pct": float(d_pct),
                            "zero_row_count": int(cnt),
                        }
                    )
    return {
        "policy": zero_row_policy,
        "preprocess_method": preprocess_method,
        "total_zero_rows_detected": int(total_zero_rows),
        "total_zero_rows_stabilized": (
            int(total_zero_rows) if zero_row_policy == "stabilize" else 0
        ),
        "per_body_zero_rows": per_body,
        "affected_shards_count": len(affected_shards),
        "affected_shards": affected_shards[:25],
    }


def _select_ofat_scenarios(scenarios: Sequence[ScenarioSpec]) -> tuple[ScenarioSpec, ...]:
    if len(scenarios) <= 6:
        return tuple(scenarios)
    by_id = {sc.scenario_id: sc for sc in scenarios}
    if all(sid in by_id for sid in PILOT_SCENARIO_IDS):
        return tuple(by_id[sid] for sid in PILOT_SCENARIO_IDS)
    # Fallback: up to 2 per split.
    picked: list[ScenarioSpec] = []
    for split_name in ("fit_normal", "eval_normal", "eval_anomaly"):
        picked.extend([sc for sc in scenarios if sc.split == split_name][:2])
    return tuple(picked) if picked else tuple(scenarios[:6])


def _run_ofat_preprocess_comparison(
    scenarios: Sequence[ScenarioSpec],
    activations: Mapping[str, Mapping[str, Mapping[float, np.ndarray]]],
    *,
    body_families: Mapping[str, str],
    selected_depth_pct: float,
    knn_k: int,
    n_permutations: int,
    zero_row_policy: str,
    seed: int,
    has_layer0: bool = True,
) -> dict[str, Any]:
    """Compare ``mean_center`` vs ``raw`` vs ``abtt_r1`` and Layer-0 mask ON vs OFF."""
    subset = _select_ofat_scenarios(scenarios)
    if has_layer0:
        configs: tuple[tuple[str, str, bool], ...] = (
            ("mean_center__mask_on", "mean_center", True),
            ("raw__mask_on", "raw", True),
            ("abtt_r1__mask_on", "abtt_r1", True),
            ("mean_center__mask_off", "mean_center", False),
        )
    else:
        configs = (
            ("mean_center__mask_off", "mean_center", False),
            ("raw__mask_off", "raw", False),
            ("abtt_r1__mask_off", "abtt_r1", False),
        )

    conditions_out: dict[str, Any] = {}
    for cond_name, method, apply_mask in configs:
        per_sc: dict[str, dict[str, Any]] = {}
        raw_cals: list[float] = []
        ctrl_cals: list[float] = []
        retentions: list[float] = []
        p_vals: list[float] = []
        ckas: list[float] = []

        for s_idx, sc in enumerate(subset):
            bundles = {
                bid: {
                    float(d_pct): EmbeddingBundle(
                        body_id=bid,
                        layer_name=f"depth_{float(d_pct):g}pct",
                        anchor_ids=sc.anchor_ids,
                        embeddings=emb,
                    )
                    for d_pct, emb in dmap.items()
                }
                for bid, dmap in activations[sc.scenario_id].items()
            }
            rep = analyze_depth_layer_control(
                bundles,
                k=knn_k,
                min_agreement=0.60,
                n_permutations=n_permutations,
                seed=seed + s_idx * 37,
                preprocess_method=method,
                apply_layer0_mask=apply_mask,
                world_id=sc.scenario_id,
                body_families=body_families,
                zero_row_policy=zero_row_policy,
            )
            st = rep.steps[selected_depth_pct]
            per_sc[sc.scenario_id] = {
                "raw_cal": float(st.raw_cal),
                "surface_controlled_cal": float(st.surface_controlled_cal),
                "delta_vs_layer0": (
                    None if st.delta_vs_layer0 is None else float(st.delta_vs_layer0)
                ),
                "novel_edge_retention_ratio": float(st.novel_edge_retention_ratio),
                "mean_controlled_p_value": float(st.mean_controlled_p_value),
                "mean_linear_cka": float(st.mean_linear_cka),
            }
            raw_cals.append(float(st.raw_cal))
            ctrl_cals.append(float(st.surface_controlled_cal))
            retentions.append(float(st.novel_edge_retention_ratio))
            p_vals.append(float(st.mean_controlled_p_value))
            ckas.append(float(st.mean_linear_cka))

        conditions_out[cond_name] = {
            "preprocess_method": method,
            "apply_layer0_mask": bool(apply_mask),
            "mean_raw_cal": _safe_mean(raw_cals),
            "mean_surface_controlled_cal": _safe_mean(ctrl_cals),
            "mean_novel_edge_retention_ratio": _safe_mean(retentions),
            "mean_controlled_p_value": _safe_mean(p_vals),
            "mean_linear_cka": _safe_mean(ckas),
            "per_scenario": per_sc,
        }

    if has_layer0:
        deltas: dict[str, float | None] = {
            "mean_center_minus_raw_ctrl_cal": float(
                conditions_out["mean_center__mask_on"]["mean_surface_controlled_cal"]
                - conditions_out["raw__mask_on"]["mean_surface_controlled_cal"]
            ),
            "abtt_r1_minus_mean_center_ctrl_cal": float(
                conditions_out["abtt_r1__mask_on"]["mean_surface_controlled_cal"]
                - conditions_out["mean_center__mask_on"]["mean_surface_controlled_cal"]
            ),
            "layer0_mask_on_minus_off_ctrl_cal": float(
                conditions_out["mean_center__mask_on"]["mean_surface_controlled_cal"]
                - conditions_out["mean_center__mask_off"]["mean_surface_controlled_cal"]
            ),
        }
    else:
        deltas = {
            "mean_center_minus_raw_ctrl_cal": float(
                conditions_out["mean_center__mask_off"]["mean_surface_controlled_cal"]
                - conditions_out["raw__mask_off"]["mean_surface_controlled_cal"]
            ),
            "abtt_r1_minus_mean_center_ctrl_cal": float(
                conditions_out["abtt_r1__mask_off"]["mean_surface_controlled_cal"]
                - conditions_out["mean_center__mask_off"]["mean_surface_controlled_cal"]
            ),
            "layer0_mask_on_minus_off_ctrl_cal": None,
        }

    return {
        "selected_depth_pct": float(selected_depth_pct),
        "has_layer0": bool(has_layer0),
        "scenario_ids": [sc.scenario_id for sc in subset],
        "conditions": conditions_out,
        "deltas": deltas,
    }


def _run_pilot_diagnostics(
    scenarios: Sequence[ScenarioSpec],
    activations: Mapping[str, Mapping[str, Mapping[float, np.ndarray]]],
    *,
    entropies: Mapping[str, Mapping[str, np.ndarray]],
    accuracies: Mapping[str, Mapping[str, float]],
    body_families: Mapping[str, str],
    cfg: MicroscopeConfig,
    strict_scenario_audit: bool,
) -> dict[str, Any]:
    """Run clean 6-scenario diagnostic analysis (depth, Layer-0, Axis-2, commutator)."""
    audit_report = audit_scenario_suite(
        scenarios,
        expected_n_anchors=scenarios[0].n_anchors,
        raise_on_failure=strict_scenario_audit,
    )
    body_ids = tuple(sorted(body_families.keys()))
    depth_pcts = tuple(sorted(float(d) for d in activations[scenarios[0].scenario_id][body_ids[0]].keys()))

    depth_reports = {}
    for s_idx, sc in enumerate(scenarios):
        bundles = {
            bid: {
                float(d_pct): EmbeddingBundle(
                    body_id=bid,
                    layer_name=f"depth_{float(d_pct):g}pct",
                    anchor_ids=sc.anchor_ids,
                    embeddings=activations[sc.scenario_id][bid][d_pct],
                )
                for d_pct in depth_pcts
            }
            for bid in body_ids
        }
        depth_reports[sc.scenario_id] = analyze_depth_layer_control(
            bundles,
            k=cfg.knn_k,
            min_agreement=cfg.min_agreement,
            n_permutations=cfg.n_permutations,
            seed=cfg.seed + s_idx * 37,
            preprocess_method=cfg.preprocess_method,
            apply_layer0_mask=cfg.apply_layer0_mask,
            world_id=sc.scenario_id,
            body_families=body_families,
            zero_row_policy=cfg.zero_row_policy,
        )

    # Select depth strictly on fit_normal scenarios (fallback to all scenarios if none).
    fit_scs = [sc for sc in scenarios if sc.split == "fit_normal"] or list(scenarios)
    cand_depths = [d for d in depth_pcts if d >= cfg.gate_min_depth_pct] or [
        d for d in depth_pcts if d > 0.0
    ] or list(depth_pcts)
    selected_depth = max(
        cand_depths,
        key=lambda d: _safe_mean(
            [depth_reports[sc.scenario_id].steps[d].surface_controlled_cal for sc in fit_scs]
        ),
    )

    axis2_scorer = TwoAxisOODDetector(
        config=TwoAxisOODConfig(
            k_neighbors=1,
            n_null_rewires=cfg.ood_n_null_rewires,
            seed=cfg.seed,
        )
    )

    per_scenario: dict[str, dict[str, Any]] = {}
    for s_idx, sc in enumerate(scenarios):
        rep = depth_reports[sc.scenario_id]
        st = rep.steps[selected_depth]
        ghost = st.controlled_ghost if cfg.apply_layer0_mask else st.raw_ghost
        if ghost is not None:
            a2 = axis2_scorer.score_axis2(ghost, seed=cfg.seed + 1000 + s_idx * 53)
            struct_z = float(a2.struct_z_score)
            struct_p = float(a2.struct_empirical_p)
        else:
            struct_z = 0.0
            struct_p = 1.0

        comm_payload: dict[str, Any] | None = None
        if sc.is_state_tracking and sc.transitions is not None and sc.action_labels is not None:
            expected_src = [idx for idx, p in enumerate(sc.prompts) if p.action_idx is None]
            per_body_comm: dict[str, dict[str, Any]] = {}
            norms: list[float] = []
            z_vals: list[float] = []
            ratios: list[float] = []
            for b_idx, bid in enumerate(body_ids):
                proc_emb = preprocess_embeddings(
                    activations[sc.scenario_id][bid][selected_depth],
                    method=cfg.preprocess_method,
                    zero_row_policy=cfg.zero_row_policy,
                )
                cres = evaluate_sheaf_commutator(
                    world_id=f"{sc.scenario_id}__{bid}",
                    anchor_ids=sc.anchor_ids,
                    transitions=sc.transitions,
                    action_labels=sc.action_labels,
                    state_features=proc_emb,
                    stalk_dim=cfg.stalk_dim,
                    n_action_nulls=cfg.n_action_nulls,
                    seed=cfg.seed + 5000 + s_idx * 31 + b_idx,
                    expected_src_indices=expected_src,
                    center_per_action=cfg.center_per_action,
                )
                per_body_comm[bid] = cres.to_dict()
                norms.append(cres.commutator_norm)
                z_vals.append(cres.commutator_z)
                ratios.append(cres.commutator_ratio)
            comm_payload = {
                "mean_commutator_norm": _safe_mean(norms),
                "mean_commutator_z": _safe_mean(z_vals),
                "mean_commutator_ratio": _safe_mean(ratios),
                "per_body": per_body_comm,
            }

        per_scenario[sc.scenario_id] = {
            "scenario_id": sc.scenario_id,
            "family": sc.family,
            "split": sc.split,
            "anomaly_label": int(sc.anomaly_label),
            "algebra_class": sc.algebra_class,
            "selected_depth_pct": float(selected_depth),
            "ghost_collapsed": bool(ghost is None),
            "raw_cal": float(st.raw_cal),
            "surface_controlled_cal": float(st.surface_controlled_cal),
            "delta_vs_layer0": None if st.delta_vs_layer0 is None else float(st.delta_vs_layer0),
            "novel_edge_retention_ratio": float(st.novel_edge_retention_ratio),
            "mean_controlled_p_value": float(st.mean_controlled_p_value),
            "mean_linear_cka": float(st.mean_linear_cka),
            "axis2_struct_z": struct_z,
            "axis2_struct_p": struct_p,
            "mean_output_entropy": _safe_mean(
                [float(np.mean(entropies[sc.scenario_id][bid])) for bid in body_ids]
            ),
            "accuracies": {bid: float(accuracies[sc.scenario_id][bid]) for bid in body_ids},
            "commutator": comm_payload,
            "depth_trajectory": rep.to_dict(),
        }

    # Aggregate depth trajectory across normal scenarios in the pilot.
    normal_scs = [sc for sc in scenarios if sc.anomaly_label == 0] or list(scenarios)
    depth_summary: dict[str, dict[str, Any]] = {}
    for d in depth_pcts:
        steps_d = [depth_reports[sc.scenario_id].steps[d] for sc in normal_scs]
        same_vals: list[float] = []
        cross_vals: list[float] = []
        for st in steps_d:
            for p_entry in st.pairwise_controlled.values():
                if p_entry.get("pair_architecture_type") == "same_family":
                    same_vals.append(float(p_entry["calibrated_score"]))
                elif p_entry.get("pair_architecture_type") == "cross_family":
                    cross_vals.append(float(p_entry["calibrated_score"]))
        delta_vals = [st.delta_vs_layer0 for st in steps_d if st.delta_vs_layer0 is not None]
        depth_summary[_depth_label(d)] = {
            "depth_pct": float(d),
            "mean_raw_cal": _safe_mean([st.raw_cal for st in steps_d]),
            "mean_surface_controlled_cal": _safe_mean([st.surface_controlled_cal for st in steps_d]),
            "mean_delta_vs_layer0": _safe_mean(delta_vals) if delta_vals else None,
            "mean_novel_edge_retention_ratio": _safe_mean(
                [st.novel_edge_retention_ratio for st in steps_d]
            ),
            "mean_controlled_p_value": _safe_mean([st.mean_controlled_p_value for st in steps_d]),
            "mean_linear_cka": _safe_mean([st.mean_linear_cka for st in steps_d]),
            "same_family_surface_controlled_cal": _safe_mean(same_vals) if same_vals else None,
            "cross_family_surface_controlled_cal": _safe_mean(cross_vals) if cross_vals else None,
        }

    # Commutator contrast across pilot noncomm vs comm scenarios.
    nc_recs = [
        per_scenario[sc.scenario_id]
        for sc in scenarios
        if sc.algebra_class == "noncommutative" and per_scenario[sc.scenario_id]["commutator"] is not None
    ]
    c_recs = [
        per_scenario[sc.scenario_id]
        for sc in scenarios
        if sc.algebra_class == "commutative" and per_scenario[sc.scenario_id]["commutator"] is not None
    ]
    comm_contrast: dict[str, Any] = {}
    if nc_recs and c_recs:
        nc_norms = [float(r["commutator"]["mean_commutator_norm"]) for r in nc_recs]
        c_norms = [float(r["commutator"]["mean_commutator_norm"]) for r in c_recs]
        nc_z = [float(r["commutator"]["mean_commutator_z"]) for r in nc_recs]
        c_z = [float(r["commutator"]["mean_commutator_z"]) for r in c_recs]
        comm_contrast = {
            "n_noncomm": len(nc_recs),
            "n_comm": len(c_recs),
            "mean_noncomm_norm": _safe_mean(nc_norms),
            "mean_comm_norm": _safe_mean(c_norms),
            "norm_delta_noncomm_minus_comm": float(_safe_mean(nc_norms) - _safe_mean(c_norms)),
            "mean_noncomm_z": _safe_mean(nc_z),
            "mean_comm_z": _safe_mean(c_z),
            "commutator_norm_auroc": float(TwoAxisOODDetector.compute_auroc(nc_norms, c_norms)),
        }

    return {
        "versions": {
            "scenario_version": EXP17_SCENARIO_VERSION,
            "bundle_schema_version": EXP17_BUNDLE_SCHEMA_VERSION,
            "preprocess_version": EXP17_PREPROCESS_VERSION,
        },
        "config": cfg.to_dict(),
        "body_ids": list(body_ids),
        "body_families": dict(body_families),
        "depth_pcts": [float(d) for d in depth_pcts],
        "selected_depth_pct": float(selected_depth),
        "scenario_audit": audit_report,
        "depth_summary_normal": depth_summary,
        "commutator_contrast": comm_contrast,
        "per_scenario": per_scenario,
    }


# ---------------------------------------------------------------------------
# Console Reporting
# ---------------------------------------------------------------------------


def _print_console_report(summary: Mapping[str, Any]) -> None:
    mode = str(summary["mode"])
    ext = summary["extraction_metadata"]
    print(
        f"\n=== exp17 LLM Microscope Report (mode={mode}, mock={ext['mock_models']}, "
        f"layer0={ext.get('layer0_extraction_mode')}, storage={ext.get('storage_dtype_requested')}, "
        f"runtime={summary['runtime_sec']:.1f}s) ===",
        flush=True,
    )
    print(
        f"{'Body ID':16s} | {'Family':11s} | {'CandAcc':>7s} | {'VocabAcc':>8s} | {'Entropy':>7s} | {'1TokRate':>8s} | {'Finite':>6s}"
    )
    print("-" * 78)
    for m in ext["models"]:
        bid = str(m["body_id"])
        print(
            f"{bid:16s} | {str(m['family']):11s} | "
            f"{ext['per_model_accuracy'][bid]:7.4f} | "
            f"{ext['per_model_vocab_accuracy'][bid]:8.4f} | "
            f"{ext['per_model_entropy'][bid]:7.4f} | "
            f"{ext['single_token_target_rates'][bid]:8.4f} | "
            f"{'OK' if ext['all_finite_by_body'][bid] else 'FAIL':>6s}"
        )

    zr = summary["zero_row_diagnostics"]
    print(
        f"\nZero-row diagnostics (policy={zr['policy']}, method={zr['preprocess_method']}): "
        f"total_zero_rows={zr['total_zero_rows_detected']} "
        f"(affected_shards={zr['affected_shards_count']})",
        flush=True,
    )

    if mode == "pilot":
        pd = summary["pilot_diagnostics"]
        print(f"\n--- Pilot Depth Trajectory (normal scenarios, selected={pd['selected_depth_pct']:g}%) ---")
        print(f"{'Depth%':>6s} | {'RawCAL':>8s} | {'CtrlCAL':>8s} | {'Ret':>6s} | {'CKA':>7s} | {'SameFam':>8s} | {'CrossFam':>8s}")
        print("-" * 68)
        for d in pd["depth_pcts"]:
            row = pd["depth_summary_normal"][_depth_label(d)]
            sf = row["same_family_surface_controlled_cal"]
            cf = row["cross_family_surface_controlled_cal"]
            sf_s = f"{sf:8.4f}" if sf is not None else "     n/a"
            cf_s = f"{cf:8.4f}" if cf is not None else "     n/a"
            print(
                f"{d:6.1f} | {row['mean_raw_cal']:8.4f} | {row['mean_surface_controlled_cal']:8.4f} | "
                f"{row['mean_novel_edge_retention_ratio']:6.3f} | {row['mean_linear_cka']:7.4f} | "
                f"{sf_s} | {cf_s}"
            )
        cc = pd.get("commutator_contrast", {})
        if cc:
            print(
                f"\n--- Pilot Commutator Contrast (noncomm vs comm) ---\n"
                f"  mean_noncomm_norm={cc['mean_noncomm_norm']:.4f} | "
                f"mean_comm_norm={cc['mean_comm_norm']:.4f} | "
                f"delta={cc['norm_delta_noncomm_minus_comm']:+.4f} | "
                f"AUROC={cc['commutator_norm_auroc']:.4f}"
            )
    else:
        print(f"\n--- Depth Trajectory (eval_normal, selected={summary['selected_depth_pct']:g}%) ---")
        print(f"{'Depth%':>6s} | {'RawCAL':>8s} | {'CtrlCAL':>8s} | {'Ret':>6s} | {'CKA':>7s} | {'Ctrl_p':>7s} | {'CrossFam':>8s}")
        print("-" * 68)
        for d in summary["depth_pcts"]:
            row = summary["depth_summary_eval_normal"][_depth_label(d)]
            cf = row["cross_family_surface_controlled_cal"]
            cf_s = f"{cf:8.4f}" if cf is not None else "     n/a"
            print(
                f"{d:6.1f} | {row['mean_raw_cal']:8.4f} | {row['mean_surface_controlled_cal']:8.4f} | "
                f"{row['mean_novel_edge_retention_ratio']:6.3f} | {row['mean_linear_cka']:7.4f} | "
                f"{row['mean_controlled_p_value']:7.4f} | {cf_s}"
            )

        ge = summary["gate_evaluation"]
        print(
            f"\n--- Pre-Registered Gates (E17-G1..G5): verdict={ge['verdict']} "
            f"({ge['gates_passed_count']}/{ge['gates_total_count']}) ---"
        )
        for gkey, gval in ge["gates"].items():
            status = "PASS" if gval["passed"] else "FAIL"
            print(f"  {gkey} [{status}] {gval['name']} | observed={gval['observed']}")

        anom = summary.get("anomaly_summary", {})
        comm = summary.get("commutator_summary", {})
        if anom:
            ent_b = anom["baseline_bidir_output_entropy_auroc"]
            ent_b_s = f"{float(ent_b):.4f}" if ent_b is not None else "n/a"
            print(
                f"\n--- Anomaly Separation AUROC (Ghost vs Baselines) ---\n"
                f"  Self-Atlas={anom['self_atlas_ood_ratio_auroc']:.4f} | "
                f"Axis2(-Z)={anom['axis2_neg_struct_z_auroc']:.4f} | "
                f"BestGhost={anom['best_ghost_anomaly_auroc']:.4f} | "
                f"CKA(bidir)={anom['baseline_bidir_linear_cka_auroc']:.4f} | "
                f"Entropy(bidir)={ent_b_s}"
            )
        if comm and comm.get("commutator_norm_auroc") is not None:
            print(
                f"\n--- Commutator Separation AUROC (NonComm vs Comm) ---\n"
                f"  CommNorm={comm['commutator_norm_auroc']:.4f} "
                f"(noncomm={comm['mean_noncomm_norm']:.4f} vs comm={comm['mean_comm_norm']:.4f}) | "
                f"BestBaseline={comm['best_baseline_auroc']:.4f}"
            )

    ofat = summary.get("ofat_preprocess_comparison")
    if isinstance(ofat, Mapping):
        print(f"\n--- OFAT Preprocessing & Layer-0 Mask Comparison (depth={ofat['selected_depth_pct']:g}%) ---")
        print(f"{'Condition':24s} | {'RawCAL':>8s} | {'CtrlCAL':>8s} | {'Ret':>6s} | {'Ctrl_p':>7s} | {'CKA':>7s}")
        print("-" * 74)
        for cname, cval in ofat["conditions"].items():
            print(
                f"{cname:24s} | {cval['mean_raw_cal']:8.4f} | "
                f"{cval['mean_surface_controlled_cal']:8.4f} | "
                f"{cval['mean_novel_edge_retention_ratio']:6.3f} | "
                f"{cval['mean_controlled_p_value']:7.4f} | "
                f"{cval['mean_linear_cka']:7.4f}"
            )

    sa_audit = summary.get("statistical_audit")
    if isinstance(sa_audit, Mapping):
        a_od = sa_audit.get("anomaly_one_directional", {})
        ov = a_od.get("overall_12v12", {}) if isinstance(a_od, Mapping) else {}
        sa_det = ov.get("self_atlas_ood_ratio") if isinstance(ov, Mapping) else None
        if isinstance(sa_det, Mapping):
            print(
                f"\n--- Statistical Audit (One-Directional, n_boot={sa_det['n_boot']}) ---\n"
                f"  Self-Atlas AUROC={sa_det['auroc']:.4f} "
                f"[{sa_det['ci_low']:.4f}, {sa_det['ci_high']:.4f}], "
                f"MW-U p_greater={sa_det['p_greater']:.4f} ({sa_det['method']})"
            )


# ---------------------------------------------------------------------------
# Main Runner & CLI
# ---------------------------------------------------------------------------


def run_microscope_cli(
    *,
    activations_dir: str | Path,
    output_dir: str | Path,
    allow_artifacts_output: bool = False,
    atlas_6w_json: str | Path | None = None,
    preprocess_method: str = "mean_center",
    zero_row_policy: str = "stabilize",
    knn_k: int = 15,
    n_permutations: int = 200,
    n_action_nulls: int = 25,
    ood_n_null_rewires: int = 25,
    stalk_dim: int | None = None,
    seed: int | None = None,
    apply_layer0_mask: bool = True,
    center_per_action: bool = True,
    run_ofat_preprocess: bool = False,
    strict_scenario_audit: bool | None = None,
    layer0_tensor_key: str = "emb__d0",
) -> dict[str, Any]:
    """Load Stage 1 activations, run Stage 2 pure-NumPy microscope, and save ``summary.json``."""
    t0 = time.perf_counter()
    act_dir = Path(activations_dir)
    if not act_dir.is_dir():
        raise FileNotFoundError(f"Activations directory not found: {act_dir}")

    out_path = validate_output_dir(output_dir, allow_artifacts_output=allow_artifacts_output)
    out_path.mkdir(parents=True, exist_ok=True)

    (
        manifest,
        scenarios,
        activations,
        entropies,
        cand_accuracies,
        _vocab_accuracies,
        body_families,
        extraction_metadata,
    ) = _load_stage1_activations(act_dir, layer0_tensor_key=layer0_tensor_key)

    mode = str(manifest.get("mode", "full"))
    n_anchors = scenarios[0].n_anchors
    if knn_k < 1 or knn_k >= n_anchors:
        raise ValueError(f"--knn-k must satisfy 1 <= knn_k < n_anchors ({n_anchors}), got {knn_k}.")

    effective_seed = int(manifest.get("seed", 17000)) if seed is None else int(seed)
    n_base_min = min(
        (sc.n_base_states for sc in scenarios if sc.n_base_states is not None),
        default=16,
    )
    effective_stalk_dim = (
        int(stalk_dim)
        if stalk_dim is not None
        else (16 if n_base_min >= 16 else max(2, min(16, n_base_min - 2)))
    )

    fit_count = sum(1 for sc in scenarios if sc.split == "fit_normal")
    effective_ood_k = 3 if fit_count >= 9 else max(1, min(2, fit_count - 1))

    is_pilot = mode == "pilot" or len(scenarios) < 12
    effective_strict_audit = (
        (not is_pilot) if strict_scenario_audit is None else bool(strict_scenario_audit)
    )

    depth_pcts_loaded = [float(d) for d in extraction_metadata["depth_pcts"]]
    has_layer0 = 0.0 in depth_pcts_loaded
    if apply_layer0_mask and not has_layer0:
        raise ValueError(
            f"Layer-0 masking requires depth 0.0 in activations manifest (got depth_pcts={depth_pcts_loaded}). "
            "Re-extract Stage 1 including depth 0, or pass --no-layer0-mask explicitly for unmasked diagnostics."
        )

    zero_row_diag = _compute_zero_row_diagnostics(
        scenarios,
        activations,
        preprocess_method=preprocess_method,
        zero_row_policy=zero_row_policy,
    )

    cfg = MicroscopeConfig(
        knn_k=int(knn_k),
        min_agreement=0.60,
        n_permutations=int(n_permutations),
        preprocess_method=str(preprocess_method),
        apply_layer0_mask=bool(apply_layer0_mask),
        zero_row_policy=str(zero_row_policy),
        stalk_dim=int(effective_stalk_dim),
        n_action_nulls=int(n_action_nulls),
        center_per_action=bool(center_per_action),
        ood_k_neighbors=int(effective_ood_k),
        ood_n_null_rewires=int(ood_n_null_rewires),
        ood_scaling_mode="cluster_independent",
        seed=effective_seed,
    )

    atlas_path: Path | None = None
    if atlas_6w_json is not None:
        raw_str = str(atlas_6w_json).strip()
        if raw_str and raw_str.lower() != "none":
            cand = Path(raw_str)
            if not cand.is_file():
                raise FileNotFoundError(
                    f"--atlas-6w-json file not found: {cand} (pass 'none' to disable 6W auxiliary profiling)."
                )
            atlas_path = cand

    summary: dict[str, Any]
    if is_pilot:
        pilot_diag = _run_pilot_diagnostics(
            scenarios,
            activations,
            entropies=entropies,
            accuracies=cand_accuracies,
            body_families=body_families,
            cfg=cfg,
            strict_scenario_audit=effective_strict_audit,
        )
        selected_depth = float(pilot_diag["selected_depth_pct"])
        summary = {
            "schema_version": MICROSCOPE_SUMMARY_SCHEMA_VERSION,
            "mode": "pilot",
            "activations_dir": str(act_dir),
            "extraction_metadata": extraction_metadata,
            "zero_row_diagnostics": zero_row_diag,
            "pilot_diagnostics": pilot_diag,
        }
    else:
        analysis = run_microscope_analysis(
            scenarios,
            activations,
            output_entropies_by_scenario=entropies,
            accuracies_by_scenario=cand_accuracies,
            body_families=body_families,
            atlas_6w_json_path=atlas_path,
            config=cfg,
            strict_scenario_audit=effective_strict_audit,
        )
        selected_depth = float(analysis["selected_depth_pct"])
        summary = dict(analysis)
        summary["schema_version"] = MICROSCOPE_SUMMARY_SCHEMA_VERSION
        summary["mode"] = mode
        summary["activations_dir"] = str(act_dir)
        summary["extraction_metadata"] = extraction_metadata
        summary["zero_row_diagnostics"] = zero_row_diag

    if run_ofat_preprocess:
        summary["ofat_preprocess_comparison"] = _run_ofat_preprocess_comparison(
            scenarios,
            activations,
            body_families=body_families,
            selected_depth_pct=selected_depth,
            knn_k=int(knn_k),
            n_permutations=int(n_permutations),
            zero_row_policy=str(zero_row_policy),
            seed=effective_seed,
            has_layer0=has_layer0,
        )
    else:
        summary["ofat_preprocess_comparison"] = None

    summary["runtime_sec"] = float(time.perf_counter() - t0)

    # Strict finite JSON check & atomic write.
    json.dumps(summary, sort_keys=True, allow_nan=False)
    summary_path = save_json_atomic(out_path / "summary.json", summary)
    _print_console_report(summary)
    print(f"\n[exp17_llm_microscope] Saved summary -> {summary_path}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 2 of exp17 (R-6a): Pure-NumPy local CPU LLM microscope CLI."
    )
    parser.add_argument(
        "--activations-dir",
        type=str,
        required=True,
        help="Path to Stage 1 activations directory containing manifest.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/exp17_llm_microscope",
        help="Output directory for summary.json.",
    )
    parser.add_argument(
        "--allow-artifacts-output",
        action="store_true",
        help="Required when --output-dir contains an 'artifacts' path segment.",
    )
    parser.add_argument(
        "--atlas-6w-json",
        type=str,
        default=str(DEFAULT_ATLAS_6W_PATH) if DEFAULT_ATLAS_6W_PATH.is_file() else None,
        help="Optional read-only 6W Atlas OOD detector JSON path (pass 'none' to disable).",
    )
    parser.add_argument(
        "--preprocess-method",
        type=str,
        choices=PREPROCESS_METHODS,
        default="mean_center",
        help="Representation preprocessing method.",
    )
    parser.add_argument(
        "--zero-row-policy",
        type=str,
        choices=ZERO_ROW_POLICIES,
        default="stabilize",
        help="Policy for isolated zero-norm rows after preprocessing.",
    )
    parser.add_argument(
        "--knn-k",
        type=int,
        default=15,
        help="kNN neighborhood size for local charts.",
    )
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=2000,
        help="Number of null permutations for consensus calibration.",
    )
    parser.add_argument(
        "--layer0-tensor-key",
        type=str,
        default="emb__d0",
        help="Tensor key to load for depth 0.0 (e.g., 'emb__d0', 'emb__d0_query_clause', 'emb__d0_pre_answer').",
    )
    parser.add_argument(
        "--n-action-nulls",
        type=int,
        default=25,
        help="Number of action-label permutations for commutator calibration.",
    )
    parser.add_argument(
        "--ood-n-null-rewires",
        type=int,
        default=25,
        help="Number of rewired nulls for Axis-2 intrinsic topology z-score.",
    )
    parser.add_argument(
        "--stalk-dim",
        type=int,
        default=None,
        help="Optional cellular sheaf stalk dimension (auto: 16 for full/pilot, 6 for quick).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed override (defaults to manifest seed).",
    )
    parser.add_argument(
        "--no-layer0-mask",
        dest="apply_layer0_mask",
        action="store_false",
        default=True,
        help="Disable Layer-0 surface-token edge masking (required only if depth 0 was omitted).",
    )
    parser.add_argument(
        "--no-center-per-action",
        dest="center_per_action",
        action="store_false",
        default=True,
        help="Disable per-action group mean centering in the cellular sheaf commutator probe.",
    )
    parser.add_argument(
        "--run-ofat-preprocess",
        action="store_true",
        help="Run mean_center vs raw vs abtt_r1 and Layer-0 mask ON vs OFF comparison.",
    )
    parser.add_argument(
        "--strict-scenario-audit",
        dest="strict_scenario_audit",
        action="store_true",
        default=None,
        help="Enforce strict scenario suite feasibility audit.",
    )
    parser.add_argument(
        "--no-strict-scenario-audit",
        dest="strict_scenario_audit",
        action="store_false",
        help="Record scenario audit without raising on failure.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_microscope_cli(
        activations_dir=args.activations_dir,
        output_dir=args.output_dir,
        allow_artifacts_output=bool(args.allow_artifacts_output),
        atlas_6w_json=args.atlas_6w_json,
        preprocess_method=str(args.preprocess_method),
        zero_row_policy=str(args.zero_row_policy),
        knn_k=int(args.knn_k),
        n_permutations=int(args.n_permutations),
        n_action_nulls=int(args.n_action_nulls),
        ood_n_null_rewires=int(args.ood_n_null_rewires),
        stalk_dim=args.stalk_dim,
        seed=args.seed,
        apply_layer0_mask=bool(args.apply_layer0_mask),
        center_per_action=bool(args.center_per_action),
        run_ofat_preprocess=bool(args.run_ofat_preprocess),
        strict_scenario_audit=args.strict_scenario_audit,
        layer0_tensor_key=str(args.layer0_tensor_key),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
