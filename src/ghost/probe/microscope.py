"""Domain-agnostic pure-NumPy LLM microscope runner and pre-registered gate evaluator (exp17).

Accepts arbitrary ``body_ids``, arbitrary ``depth_pcts``, and arbitrary ``(N, D)``
activation arrays with ZERO hardcoded model names, layer indices, or run numbers.

INV-1 Strict Layer Isolation:
Only Python standard library, ``numpy``, ``ghost.core``, ``ghost.eval``,
``ghost.genesis.ood_detector``, and ``ghost.probe`` are imported here.
ZERO bare ``assert`` statements.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ghost.core.types import EmbeddingBundle, GhostGraph
from ghost.eval.stats_audit import (
    audit_permutation_floor,
    exact_mann_whitney_auroc,
    leave_one_out_sensitivity,
    mc_auroc_power_estimate,
    paired_auroc_diff_ci,
    sample_std_unbiased,
    stratified_bootstrap_auroc_ci,
)
from ghost.genesis.ood_detector import TwoAxisOODConfig, TwoAxisOODDetector
from ghost.probe.commutator import CommutatorResult, evaluate_sheaf_commutator
from ghost.probe.io import (
    EXP17_BUNDLE_SCHEMA_VERSION,
    EXP17_PREPROCESS_VERSION,
    EXP17_SCENARIO_VERSION,
    compute_exp17_config_signature,
)
from ghost.probe.layer_control import (
    DepthLayerControlReport,
    analyze_depth_layer_control,
)
from ghost.probe.preprocess import PREPROCESS_METHODS, ZERO_ROW_POLICIES, preprocess_embeddings
from ghost.probe.scenarios import ScenarioSpec, audit_scenario_suite

_COLLAPSED_GHOST_OOD_FALLBACK: float = 10.0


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
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number (got {value!r}).")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r}).")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {fval}).")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {fval}).")
    return fval


@dataclass(frozen=True)
class MicroscopeConfig:
    """Frozen hyperparameter & pre-registered gate configuration for ``ghost-probe``."""

    knn_k: int = 15
    min_agreement: float = 0.60
    n_permutations: int = 200
    preprocess_method: str = "mean_center"
    apply_layer0_mask: bool = True
    zero_row_policy: str = "raise"
    stalk_dim: int = 16
    n_action_nulls: int = 25
    center_per_action: bool = True
    ood_k_neighbors: int = 3
    ood_n_null_rewires: int = 25
    ood_scaling_mode: str = "cluster_independent"
    analysis_depth_pct: float | None = None
    seed: int = 0
    # Pre-registered gate thresholds (honest evaluation; never relaxed).
    gate_min_depth_pct: float = 50.0
    gate_min_surface_controlled_cal: float = 0.05
    gate_max_controlled_p_value: float = 0.05
    gate_min_struct_z: float = 3.0
    gate_min_auroc: float = 0.75

    def __post_init__(self) -> None:
        object.__setattr__(self, "knn_k", _validate_int_min(self.knn_k, "knn_k", min_value=1))
        object.__setattr__(
            self,
            "min_agreement",
            _validate_finite_float(
                self.min_agreement, "min_agreement", min_value=1e-6, max_value=1.0
            ),
        )
        object.__setattr__(
            self,
            "n_permutations",
            _validate_int_min(self.n_permutations, "n_permutations", min_value=1),
        )
        if self.preprocess_method not in PREPROCESS_METHODS:
            raise ValueError(
                f"preprocess_method must be one of {PREPROCESS_METHODS} (got {self.preprocess_method!r})."
            )
        if not isinstance(self.apply_layer0_mask, bool):
            raise ValueError("apply_layer0_mask must be a boolean.")
        if self.zero_row_policy not in ZERO_ROW_POLICIES:
            raise ValueError(
                f"zero_row_policy must be one of {ZERO_ROW_POLICIES} (got {self.zero_row_policy!r})."
            )
        object.__setattr__(
            self, "stalk_dim", _validate_int_min(self.stalk_dim, "stalk_dim", min_value=2)
        )
        object.__setattr__(
            self,
            "n_action_nulls",
            _validate_int_min(self.n_action_nulls, "n_action_nulls", min_value=1),
        )
        if not isinstance(self.center_per_action, bool):
            raise ValueError("center_per_action must be a boolean.")
        object.__setattr__(
            self,
            "ood_k_neighbors",
            _validate_int_min(self.ood_k_neighbors, "ood_k_neighbors", min_value=1),
        )
        object.__setattr__(
            self,
            "ood_n_null_rewires",
            _validate_int_min(self.ood_n_null_rewires, "ood_n_null_rewires", min_value=3),
        )
        if self.ood_scaling_mode not in ("cluster_independent", "global"):
            raise ValueError(
                f"ood_scaling_mode must be 'cluster_independent' or 'global' (got {self.ood_scaling_mode!r})."
            )
        if self.analysis_depth_pct is not None:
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
        object.__setattr__(self, "seed", _validate_int_min(self.seed, "seed", min_value=0))
        object.__setattr__(
            self,
            "gate_min_depth_pct",
            _validate_finite_float(
                self.gate_min_depth_pct, "gate_min_depth_pct", min_value=0.0, max_value=100.0
            ),
        )
        object.__setattr__(
            self,
            "gate_min_surface_controlled_cal",
            _validate_finite_float(
                self.gate_min_surface_controlled_cal,
                "gate_min_surface_controlled_cal",
                min_value=0.0,
                max_value=1.0,
            ),
        )
        object.__setattr__(
            self,
            "gate_max_controlled_p_value",
            _validate_finite_float(
                self.gate_max_controlled_p_value,
                "gate_max_controlled_p_value",
                min_value=0.0,
                max_value=1.0,
            ),
        )
        object.__setattr__(
            self,
            "gate_min_struct_z",
            _validate_finite_float(self.gate_min_struct_z, "gate_min_struct_z", min_value=0.0),
        )
        object.__setattr__(
            self,
            "gate_min_auroc",
            _validate_finite_float(
                self.gate_min_auroc, "gate_min_auroc", min_value=0.5, max_value=1.0
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "knn_k": int(self.knn_k),
            "min_agreement": float(self.min_agreement),
            "n_permutations": int(self.n_permutations),
            "preprocess_method": self.preprocess_method,
            "apply_layer0_mask": bool(self.apply_layer0_mask),
            "zero_row_policy": self.zero_row_policy,
            "stalk_dim": int(self.stalk_dim),
            "n_action_nulls": int(self.n_action_nulls),
            "center_per_action": bool(self.center_per_action),
            "ood_k_neighbors": int(self.ood_k_neighbors),
            "ood_n_null_rewires": int(self.ood_n_null_rewires),
            "ood_scaling_mode": self.ood_scaling_mode,
            "analysis_depth_pct": (
                None if self.analysis_depth_pct is None else float(self.analysis_depth_pct)
            ),
            "seed": int(self.seed),
            "gate_min_depth_pct": float(self.gate_min_depth_pct),
            "gate_min_surface_controlled_cal": float(self.gate_min_surface_controlled_cal),
            "gate_max_controlled_p_value": float(self.gate_max_controlled_p_value),
            "gate_min_struct_z": float(self.gate_min_struct_z),
            "gate_min_auroc": float(self.gate_min_auroc),
        }


def _safe_mean(values: Sequence[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64))) if len(values) > 0 else 0.0


def _safe_std(values: Sequence[float]) -> float:
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=0)) if len(values) > 0 else 0.0


def _pick_unsupervised_analysis_depth(
    fit_reports: Sequence[DepthLayerControlReport],
    depth_pcts: Sequence[float],
    cfg: MicroscopeConfig,
) -> float:
    """Select one common analysis depth strictly from ``fit_normal`` without label leakage."""
    if cfg.analysis_depth_pct is not None:
        if cfg.analysis_depth_pct not in depth_pcts:
            raise ValueError(
                f"Configured analysis_depth_pct={cfg.analysis_depth_pct} not in available depths {list(depth_pcts)}."
            )
        return float(cfg.analysis_depth_pct)

    candidates = [float(d) for d in depth_pcts if float(d) >= cfg.gate_min_depth_pct]
    if not candidates:
        candidates = [float(d) for d in depth_pcts if float(d) > 0.0]
    if not candidates:
        candidates = [float(d) for d in depth_pcts]

    best_depth = candidates[0]
    best_score = -math.inf
    for d in candidates:
        score = _safe_mean([rep.steps[d].surface_controlled_cal for rep in fit_reports])
        if score > best_score:
            best_score = score
            best_depth = d
    return float(best_depth)


def _select_scenario_ghost(
    rep: DepthLayerControlReport,
    depth_pct: float,
    *,
    prefer_controlled: bool,
) -> tuple[GhostGraph | None, str]:
    """Select the scenario Ghost strictly respecting Layer-0 masking (zero silent fallback).

    When ``prefer_controlled=True`` (``apply_layer0_mask=True``), ONLY the
    Layer-0-surface-controlled Ghost is eligible; if it collapsed (``None``),
    returns ``(None, "collapsed")`` rather than silently substituting an
    uncontrolled Layer-0-contaminated ``raw_ghost``.
    """
    step = rep.steps[depth_pct]
    if prefer_controlled:
        if step.controlled_ghost is not None:
            return step.controlled_ghost, "controlled"
        return None, "collapsed"
    if step.raw_ghost is not None:
        return step.raw_ghost, "raw"
    return None, "collapsed"


def _extract_scenario_entropy(
    entropy_map: Mapping[str, Any] | None,
    body_ids: Sequence[str],
) -> float | None:
    if entropy_map is None:
        return None
    vals: list[float] = []
    for bid in body_ids:
        if bid not in entropy_map:
            continue
        raw = entropy_map[bid]
        arr = np.asarray(raw, dtype=np.float64)
        if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite or empty entropy values for body {bid!r}.")
        vals.append(float(np.mean(arr)))
    if not vals:
        return None
    return _safe_mean(vals)


def evaluate_exp17_gates(
    *,
    audit_report: Mapping[str, Any],
    selected_depth_pct: float,
    fit_normal_valid_ghost_ratio: float,
    mean_eval_normal_surface_controlled_cal: float,
    mean_eval_normal_controlled_p_value: float,
    mean_eval_normal_retention_ratio: float,
    mean_eval_normal_struct_z: float,
    comm_metrics: Mapping[str, Any],
    anomaly_metrics: Mapping[str, Any],
    cfg: MicroscopeConfig,
) -> dict[str, Any]:
    """Evaluate pre-registered ``E17-G1..G5`` gates honestly without threshold relaxation."""
    layer0_mask_effective = (
        True
        if not cfg.apply_layer0_mask
        else (0.0 < float(mean_eval_normal_retention_ratio) < 1.0)
    )
    g1_pass = bool(
        audit_report.get("passed", False)
        and float(audit_report.get("overlap_ratio", 1.0)) == 0.0
        and float(audit_report.get("min_edge_coverage", 0.0)) == 1.0
        and float(fit_normal_valid_ghost_ratio) == 1.0
        and layer0_mask_effective
    )

    g2_pass = bool(
        float(selected_depth_pct) >= cfg.gate_min_depth_pct
        and float(mean_eval_normal_surface_controlled_cal) >= cfg.gate_min_surface_controlled_cal
        and float(mean_eval_normal_controlled_p_value) < cfg.gate_max_controlled_p_value
    )

    g3_pass = bool(float(mean_eval_normal_struct_z) >= cfg.gate_min_struct_z)

    comm_auc = comm_metrics.get("commutator_norm_auroc")
    comm_base_auc = comm_metrics.get("best_baseline_auroc")
    mean_noncomm = comm_metrics.get("mean_noncomm_norm")
    mean_comm = comm_metrics.get("mean_comm_norm")
    g4_pass = bool(
        comm_auc is not None
        and comm_base_auc is not None
        and mean_noncomm is not None
        and mean_comm is not None
        and float(comm_auc) >= cfg.gate_min_auroc
        and float(mean_noncomm) > float(mean_comm)
        and float(comm_auc) > float(comm_base_auc)
    )

    ghost_anom_auc = anomaly_metrics.get("best_ghost_anomaly_auroc")
    base_anom_auc = anomaly_metrics.get("best_baseline_anomaly_auroc")
    g5_pass = bool(
        ghost_anom_auc is not None
        and base_anom_auc is not None
        and float(ghost_anom_auc) >= cfg.gate_min_auroc
        and float(ghost_anom_auc) > float(base_anom_auc)
    )

    gates: dict[str, dict[str, Any]] = {
        "E17-G1": {
            "name": "protocol_feasibility_and_layer0_mask_integrity",
            "passed": g1_pass,
            "observed": {
                "audit_passed": bool(audit_report.get("passed", False)),
                "overlap_ratio": float(audit_report.get("overlap_ratio", 1.0)),
                "min_edge_coverage": float(audit_report.get("min_edge_coverage", 0.0)),
                "fit_normal_valid_ghost_ratio": float(fit_normal_valid_ghost_ratio),
                "mean_eval_normal_retention_ratio": float(mean_eval_normal_retention_ratio),
            },
            "criterion": (
                "audit_passed==True, overlap_ratio==0.0, min_edge_coverage==1.0, "
                "fit_normal_valid_ghost_ratio==1.0, and 0 < retention_ratio < 1 when Layer-0 mask enabled"
            ),
        },
        "E17-G2": {
            "name": "surface_controlled_consensus_depth_ge_50",
            "passed": g2_pass,
            "observed": {
                "selected_depth_pct": float(selected_depth_pct),
                "mean_eval_normal_surface_controlled_cal": float(
                    mean_eval_normal_surface_controlled_cal
                ),
                "mean_eval_normal_controlled_p_value": float(mean_eval_normal_controlled_p_value),
            },
            "criterion": (
                f"selected_depth_pct >= {cfg.gate_min_depth_pct}, "
                f"surface_controlled_cal >= {cfg.gate_min_surface_controlled_cal}, "
                f"p_value < {cfg.gate_max_controlled_p_value}"
            ),
        },
        "E17-G3": {
            "name": "axis2_intrinsic_structural_significance",
            "passed": g3_pass,
            "observed": {
                "mean_eval_normal_struct_z": float(mean_eval_normal_struct_z),
            },
            "criterion": f"mean_eval_normal_struct_z >= {cfg.gate_min_struct_z}",
        },
        "E17-G4": {
            "name": "sheaf_commutator_noncomm_vs_comm_separation",
            "passed": g4_pass,
            "observed": {
                "commutator_norm_auroc": comm_auc,
                "best_baseline_auroc": comm_base_auc,
                "mean_noncomm_norm": mean_noncomm,
                "mean_comm_norm": mean_comm,
                "eval_only_commutator_norm_auroc": comm_metrics.get("eval_commutator_norm_auroc"),
            },
            "criterion": (
                f"commutator_norm_auroc >= {cfg.gate_min_auroc}, "
                "noncomm > comm, and strictly > baseline AUROC (0-grad per-scenario, zero leakage)"
            ),
        },
        "E17-G5": {
            "name": "ghost_anomaly_separation_over_baselines",
            "passed": g5_pass,
            "observed": {
                "best_ghost_anomaly_auroc": ghost_anom_auc,
                "best_baseline_anomaly_auroc": base_anom_auc,
            },
            "criterion": (
                f"best_ghost_anomaly_auroc >= {cfg.gate_min_auroc} "
                "and strictly > best_baseline_anomaly_auroc"
            ),
        },
    }

    passed_count = sum(1 for g in gates.values() if g["passed"])
    all_passed = passed_count == len(gates)
    go_met = bool(g1_pass and g2_pass and g3_pass and (g4_pass or g5_pass))
    return {
        "verdict": "GO" if go_met else "NO_GO",
        "all_gates_passed": all_passed,
        "gates_passed_count": int(passed_count),
        "gates_total_count": len(gates),
        "gates": gates,
    }


def run_microscope_analysis(
    scenarios: Sequence[ScenarioSpec],
    activations_by_scenario: Mapping[str, Mapping[str, Mapping[float, np.ndarray]]],
    *,
    output_entropies_by_scenario: Mapping[str, Mapping[str, Any]] | None = None,
    accuracies_by_scenario: Mapping[str, Mapping[str, float]] | None = None,
    body_families: Mapping[str, str] | None = None,
    atlas_6w_json_path: str | Path | None = None,
    config: MicroscopeConfig | None = None,
    strict_scenario_audit: bool = True,
) -> dict[str, Any]:
    """Run the full domain-agnostic ``ghost-probe`` microscope pipeline on arbitrary activations."""
    cfg = MicroscopeConfig() if config is None else config
    if not isinstance(cfg, MicroscopeConfig):
        raise ValueError("config must be a MicroscopeConfig instance or None.")
    if isinstance(scenarios, (str, bytes)) or not isinstance(scenarios, Sequence) or len(scenarios) == 0:
        raise ValueError("scenarios must be a non-empty sequence of ScenarioSpec.")

    audit_report = audit_scenario_suite(
        scenarios,
        expected_n_anchors=scenarios[0].n_anchors,
        raise_on_failure=strict_scenario_audit,
    )

    if not isinstance(activations_by_scenario, Mapping):
        raise ValueError("activations_by_scenario must be a mapping keyed by scenario_id.")

    # Discover and validate common body_ids & depth_pcts across all scenarios.
    ref_body_ids: tuple[str, ...] | None = None
    ref_depth_pcts: tuple[float, ...] | None = None

    depth_reports: dict[str, DepthLayerControlReport] = {}
    for s_idx, sc in enumerate(scenarios):
        if sc.scenario_id not in activations_by_scenario:
            raise ValueError(f"Missing activations for scenario {sc.scenario_id!r}.")
        sc_acts = activations_by_scenario[sc.scenario_id]
        if not isinstance(sc_acts, Mapping) or len(sc_acts) < 2:
            raise ValueError(
                f"Scenario {sc.scenario_id!r} must provide activations for >= 2 bodies."
            )
        cur_bodies = tuple(sorted(str(b) for b in sc_acts.keys()))
        if ref_body_ids is None:
            ref_body_ids = cur_bodies
        elif cur_bodies != ref_body_ids:
            raise ValueError(
                f"Body IDs for {sc.scenario_id!r} ({cur_bodies}) != reference ({ref_body_ids})."
            )

        bundles_by_body: dict[str, dict[float, EmbeddingBundle]] = {}
        for bid in cur_bodies:
            dmap = sc_acts[bid]
            if not isinstance(dmap, Mapping) or len(dmap) == 0:
                raise ValueError(f"Empty depth map for ({sc.scenario_id!r}, {bid!r}).")
            cur_depths = tuple(sorted(float(d) for d in dmap.keys()))
            if ref_depth_pcts is None:
                ref_depth_pcts = cur_depths
            elif cur_depths != ref_depth_pcts:
                raise ValueError(
                    f"Depth percentages for ({sc.scenario_id!r}, {bid!r}) ({cur_depths}) "
                    f"!= reference ({ref_depth_pcts})."
                )
            bundles_by_body[bid] = {}
            for d_raw, emb in dmap.items():
                d_val = float(d_raw)
                arr = np.asarray(emb, dtype=np.float64)
                bundles_by_body[bid][d_val] = EmbeddingBundle(
                    body_id=bid,
                    layer_name=f"depth_{d_val:g}pct",
                    anchor_ids=sc.anchor_ids,
                    embeddings=arr,
                )

        depth_reports[sc.scenario_id] = analyze_depth_layer_control(
            bundles_by_body,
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

    if ref_body_ids is None or ref_depth_pcts is None:
        raise ValueError("Unable to resolve body_ids or depth_pcts.")

    fit_scenarios = [sc for sc in scenarios if sc.split == "fit_normal"]
    eval_normal_scenarios = [sc for sc in scenarios if sc.split == "eval_normal"]
    eval_anomaly_scenarios = [sc for sc in scenarios if sc.split == "eval_anomaly"]

    if len(fit_scenarios) < 2:
        raise ValueError(
            f"Self-Atlas fitting requires at least 2 'fit_normal' scenarios (got {len(fit_scenarios)})."
        )

    selected_depth = _pick_unsupervised_analysis_depth(
        [depth_reports[sc.scenario_id] for sc in fit_scenarios],
        ref_depth_pcts,
        cfg,
    )

    # Fit Self-Atlas TwoAxisOODDetector STRICTLY on fit_normal scenarios (zero leakage).
    ood_cfg = TwoAxisOODConfig(
        k_neighbors=cfg.ood_k_neighbors,
        n_null_rewires=cfg.ood_n_null_rewires,
        scaling_mode=cfg.ood_scaling_mode,
        threshold_mode="cluster_robust",
        seed=cfg.seed,
    )
    self_atlas = TwoAxisOODDetector(config=ood_cfg)

    fit_graphs: list[GhostGraph] = []
    fit_clusters: list[str] = []
    for sc in fit_scenarios:
        g, _ = _select_scenario_ghost(
            depth_reports[sc.scenario_id],
            selected_depth,
            prefer_controlled=cfg.apply_layer0_mask,
        )
        if g is not None:
            fit_graphs.append(g)
            fit_clusters.append(sc.cluster_label)

    fit_normal_valid_ghost_ratio = float(len(fit_graphs) / len(fit_scenarios))
    self_atlas_fitted = False
    if len(fit_graphs) >= 2:
        self_atlas.fit(fit_graphs, cluster_labels=fit_clusters)
        self_atlas_fitted = True

    # Optional read-only 6W Atlas auxiliary profile (never alters primary gates).
    atlas_6w_detector: TwoAxisOODDetector | None = None
    atlas_6w_info: dict[str, Any] = {"loaded": False, "path": None}
    if atlas_6w_json_path is not None:
        p6w = Path(atlas_6w_json_path)
        if p6w.is_file():
            atlas_6w_detector = TwoAxisOODDetector.from_json(p6w.read_text(encoding="utf-8"))
            atlas_6w_info = {
                "loaded": True,
                "path": str(p6w),
                "atlas_size": int(atlas_6w_detector.atlas_size),
                "feature_dim": int(atlas_6w_detector.feature_dim),
                "clusters": sorted(atlas_6w_detector.per_cluster_thresholds.keys()),
            }

    # Score every scenario: Axis-2 struct_z, Self-Atlas Axis-1, Commutator, Baselines, 6W Aux.
    per_scenario_results: dict[str, dict[str, Any]] = {}
    axis2_scorer = TwoAxisOODDetector(config=ood_cfg)
    noncollapsed_ood_ratios: list[float] = []

    for s_idx, sc in enumerate(scenarios):
        rep = depth_reports[sc.scenario_id]
        step = rep.steps[selected_depth]
        ghost, ghost_source = _select_scenario_ghost(
            rep, selected_depth, prefer_controlled=cfg.apply_layer0_mask
        )

        if ghost is not None:
            a2 = axis2_scorer.score_axis2(ghost, seed=cfg.seed + 1000 + s_idx * 53)
            struct_z = float(a2.struct_z_score)
            struct_p = float(a2.struct_empirical_p)
            is_structured = bool(a2.is_structured)
            a2_dict: dict[str, Any] | None = a2.to_dict()
        else:
            struct_z = 0.0
            struct_p = 1.0
            is_structured = False
            a2_dict = None

        if self_atlas_fitted and ghost is not None:
            a1 = self_atlas.score_axis1(ghost)
            ood_ratio = float(a1.atlas_ood_ratio)
            is_ood_atlas = bool(a1.is_ood_atlas)
            closest_cluster = a1.closest_cluster
            a1_dict: dict[str, Any] | None = a1.to_dict()
            noncollapsed_ood_ratios.append(ood_ratio)
        else:
            ood_ratio = _COLLAPSED_GHOST_OOD_FALLBACK if ghost is None else 0.0
            is_ood_atlas = bool(ghost is None)
            closest_cluster = None
            a1_dict = None

        aux_6w_dict: dict[str, Any] | None = None
        if atlas_6w_detector is not None and ghost is not None:
            aux_res = atlas_6w_detector.score_axis1(ghost)
            aux_6w_dict = {
                "atlas_ood_ratio": float(aux_res.atlas_ood_ratio),
                "closest_cluster": aux_res.closest_cluster,
                "dominant_atlas_block": aux_res.dominant_atlas_block,
                "is_ood_atlas": bool(aux_res.is_ood_atlas),
            }

        # Commutator probe on all state-tracking scenarios with explicit base-state coverage.
        comm_payload: dict[str, Any] | None = None
        if sc.is_state_tracking and sc.transitions is not None and sc.action_labels is not None:
            expected_src_indices = [
                idx for idx, p in enumerate(sc.prompts) if p.action_idx is None
            ]
            per_body_comm: dict[str, dict[str, Any]] = {}
            norms: list[float] = []
            z_scores: list[float] = []
            ratios: list[float] = []
            p_vals: list[float] = []
            for b_idx, bid in enumerate(ref_body_ids):
                raw_emb = np.asarray(
                    activations_by_scenario[sc.scenario_id][bid][selected_depth],
                    dtype=np.float64,
                )
                proc_emb = preprocess_embeddings(
                    raw_emb,
                    method=cfg.preprocess_method,
                    zero_row_policy=cfg.zero_row_policy,
                )
                cres: CommutatorResult = evaluate_sheaf_commutator(
                    world_id=f"{sc.scenario_id}__{bid}",
                    anchor_ids=sc.anchor_ids,
                    transitions=sc.transitions,
                    action_labels=sc.action_labels,
                    state_features=proc_emb,
                    stalk_dim=cfg.stalk_dim,
                    n_action_nulls=cfg.n_action_nulls,
                    seed=cfg.seed + 5000 + s_idx * 31 + b_idx,
                    expected_src_indices=expected_src_indices,
                    center_per_action=cfg.center_per_action,
                )
                per_body_comm[bid] = cres.to_dict()
                norms.append(cres.commutator_norm)
                z_scores.append(cres.commutator_z)
                ratios.append(cres.commutator_ratio)
                p_vals.append(cres.empirical_p)
            comm_payload = {
                "mean_commutator_norm": _safe_mean(norms),
                "std_commutator_norm": _safe_std(norms),
                "mean_commutator_z": _safe_mean(z_scores),
                "mean_commutator_ratio": _safe_mean(ratios),
                "mean_empirical_p": _safe_mean(p_vals),
                "per_body": per_body_comm,
            }

        ent_val = (
            _extract_scenario_entropy(output_entropies_by_scenario.get(sc.scenario_id), ref_body_ids)
            if output_entropies_by_scenario is not None
            else None
        )
        acc_map = (
            {
                str(bid): float(accuracies_by_scenario[sc.scenario_id][bid])
                for bid in ref_body_ids
                if bid in accuracies_by_scenario.get(sc.scenario_id, {})
            }
            if accuracies_by_scenario is not None and sc.scenario_id in accuracies_by_scenario
            else None
        )

        per_scenario_results[sc.scenario_id] = {
            "scenario_id": sc.scenario_id,
            "family": sc.family,
            "split": sc.split,
            "cluster_label": sc.cluster_label,
            "anomaly_label": int(sc.anomaly_label),
            "is_state_tracking": bool(sc.is_state_tracking),
            "algebra_class": sc.algebra_class,
            "selected_depth_pct": float(selected_depth),
            "ghost_source": ghost_source,
            "ghost_collapsed": bool(ghost is None),
            "raw_ghost_available": bool(step.raw_ghost is not None),
            "controlled_ghost_collapsed": bool(step.controlled_ghost is None),
            "raw_cal": float(step.raw_cal),
            "surface_controlled_cal": float(step.surface_controlled_cal),
            "delta_vs_layer0": (
                None if step.delta_vs_layer0 is None else float(step.delta_vs_layer0)
            ),
            "novel_edge_retention_ratio": float(step.novel_edge_retention_ratio),
            "mean_controlled_p_value": float(step.mean_controlled_p_value),
            "mean_linear_cka": float(step.mean_linear_cka),
            "mean_output_entropy": ent_val,
            "accuracies": acc_map,
            "axis2_struct_z": struct_z,
            "axis2_struct_p": struct_p,
            "axis2_is_structured": is_structured,
            "axis2_detail": a2_dict,
            "self_atlas_ood_ratio": ood_ratio,
            "self_atlas_is_ood": is_ood_atlas,
            "self_atlas_closest_cluster": closest_cluster,
            "self_atlas_detail": a1_dict,
            "auxiliary_6w_atlas": aux_6w_dict,
            "commutator": comm_payload,
            "depth_trajectory": rep.to_dict(),
        }

    # Ensure collapsed-ghost sentinel strictly dominates every non-collapsed finite OOD ratio.
    collapsed_sentinel = _COLLAPSED_GHOST_OOD_FALLBACK
    if noncollapsed_ood_ratios:
        collapsed_sentinel = max(
            _COLLAPSED_GHOST_OOD_FALLBACK,
            2.0 * max(noncollapsed_ood_ratios) + 1.0,
        )
    for rec in per_scenario_results.values():
        if rec["ghost_collapsed"]:
            rec["self_atlas_ood_ratio"] = float(collapsed_sentinel)

    # Aggregate depth trajectory across eval_normal scenarios.
    depth_summary_eval_normal: dict[str, dict[str, Any]] = {}
    for d in ref_depth_pcts:
        eval_steps = [depth_reports[sc.scenario_id].steps[d] for sc in eval_normal_scenarios]
        same_fam_vals: list[float] = []
        cross_fam_vals: list[float] = []
        for st in eval_steps:
            for p_entry in st.pairwise_controlled.values():
                ptype = p_entry.get("pair_architecture_type")
                if ptype == "same_family":
                    same_fam_vals.append(float(p_entry["calibrated_score"]))
                elif ptype == "cross_family":
                    cross_fam_vals.append(float(p_entry["calibrated_score"]))
        delta_vals = [st.delta_vs_layer0 for st in eval_steps if st.delta_vs_layer0 is not None]
        depth_summary_eval_normal[f"{float(d):g}"] = {
            "depth_pct": float(d),
            "mean_raw_cal": _safe_mean([st.raw_cal for st in eval_steps]),
            "mean_surface_controlled_cal": _safe_mean(
                [st.surface_controlled_cal for st in eval_steps]
            ),
            "mean_delta_vs_layer0": _safe_mean(delta_vals) if delta_vals else None,
            "mean_novel_edge_retention_ratio": _safe_mean(
                [st.novel_edge_retention_ratio for st in eval_steps]
            ),
            "mean_controlled_p_value": (
                _safe_mean([st.mean_controlled_p_value for st in eval_steps])
                if eval_steps
                else 1.0
            ),
            "mean_linear_cka": _safe_mean([st.mean_linear_cka for st in eval_steps]),
            "same_family_surface_controlled_cal": (
                _safe_mean(same_fam_vals) if same_fam_vals else None
            ),
            "cross_family_surface_controlled_cal": (
                _safe_mean(cross_fam_vals) if cross_fam_vals else None
            ),
        }

    # Anomaly separation metrics: eval_anomaly (pos) vs eval_normal (neg).
    anomaly_metrics: dict[str, Any] = {}
    if len(eval_anomaly_scenarios) > 0 and len(eval_normal_scenarios) > 0:
        anom_recs = [per_scenario_results[sc.scenario_id] for sc in eval_anomaly_scenarios]
        norm_recs = [per_scenario_results[sc.scenario_id] for sc in eval_normal_scenarios]

        self_atlas_auroc = TwoAxisOODDetector.compute_auroc(
            [r["self_atlas_ood_ratio"] for r in anom_recs],
            [r["self_atlas_ood_ratio"] for r in norm_recs],
        )
        axis2_neg_z_auroc = TwoAxisOODDetector.compute_auroc(
            [-r["axis2_struct_z"] for r in anom_recs],
            [-r["axis2_struct_z"] for r in norm_recs],
        )
        cka_neg_auroc = TwoAxisOODDetector.compute_auroc(
            [-r["mean_linear_cka"] for r in anom_recs],
            [-r["mean_linear_cka"] for r in norm_recs],
        )
        # Also compute bidirectional baseline CKA AUROC to prevent sign-convention bias.
        cka_bidir_auroc = max(cka_neg_auroc, 1.0 - cka_neg_auroc)

        ent_auroc: float | None = None
        ent_bidir_auroc: float | None = None
        if all(r["mean_output_entropy"] is not None for r in anom_recs + norm_recs):
            raw_ent_auc = TwoAxisOODDetector.compute_auroc(
                [float(r["mean_output_entropy"]) for r in anom_recs],
                [float(r["mean_output_entropy"]) for r in norm_recs],
            )
            ent_auroc = float(raw_ent_auc)
            ent_bidir_auroc = float(max(raw_ent_auc, 1.0 - raw_ent_auc))

        best_ghost = max(self_atlas_auroc, axis2_neg_z_auroc)
        baseline_candidates = [cka_neg_auroc, cka_bidir_auroc]
        if ent_bidir_auroc is not None:
            baseline_candidates.append(ent_bidir_auroc)
        best_baseline = max(baseline_candidates)

        anomaly_metrics = {
            "n_eval_anomaly": len(anom_recs),
            "n_eval_normal": len(norm_recs),
            "self_atlas_ood_ratio_auroc": float(self_atlas_auroc),
            "axis2_neg_struct_z_auroc": float(axis2_neg_z_auroc),
            "baseline_neg_linear_cka_auroc": float(cka_neg_auroc),
            "baseline_bidir_linear_cka_auroc": float(cka_bidir_auroc),
            "baseline_output_entropy_auroc": ent_auroc,
            "baseline_bidir_output_entropy_auroc": ent_bidir_auroc,
            "best_ghost_anomaly_auroc": float(best_ghost),
            "best_baseline_anomaly_auroc": float(best_baseline),
            "mean_eval_normal_ood_ratio": _safe_mean([r["self_atlas_ood_ratio"] for r in norm_recs]),
            "mean_eval_anomaly_ood_ratio": _safe_mean([r["self_atlas_ood_ratio"] for r in anom_recs]),
            "mean_eval_normal_struct_z": _safe_mean([r["axis2_struct_z"] for r in norm_recs]),
            "mean_eval_anomaly_struct_z": _safe_mean([r["axis2_struct_z"] for r in anom_recs]),
        }

    # Commutativity separation metrics: eval_noncomm_state (pos) vs eval_comm_state (neg) + all state.
    def _comm_separation(noncomm_sc: list[ScenarioSpec], comm_sc: list[ScenarioSpec]) -> dict[str, Any]:
        if not noncomm_sc or not comm_sc:
            return {}
        nc_recs = [per_scenario_results[sc.scenario_id] for sc in noncomm_sc]
        c_recs = [per_scenario_results[sc.scenario_id] for sc in comm_sc]
        nc_norms = [float(r["commutator"]["mean_commutator_norm"]) for r in nc_recs]
        c_norms = [float(r["commutator"]["mean_commutator_norm"]) for r in c_recs]
        nc_z = [float(r["commutator"]["mean_commutator_z"]) for r in nc_recs]
        c_z = [float(r["commutator"]["mean_commutator_z"]) for r in c_recs]
        nc_ratio = [float(r["commutator"]["mean_commutator_ratio"]) for r in nc_recs]
        c_ratio = [float(r["commutator"]["mean_commutator_ratio"]) for r in c_recs]

        cka_raw = TwoAxisOODDetector.compute_auroc(
            [float(r["mean_linear_cka"]) for r in nc_recs],
            [float(r["mean_linear_cka"]) for r in c_recs],
        )
        cka_best = max(cka_raw, 1.0 - cka_raw)
        base_cands = [cka_best]
        ent_best: float | None = None
        if all(r["mean_output_entropy"] is not None for r in nc_recs + c_recs):
            ent_raw = TwoAxisOODDetector.compute_auroc(
                [float(r["mean_output_entropy"]) for r in nc_recs],
                [float(r["mean_output_entropy"]) for r in c_recs],
            )
            ent_best = max(ent_raw, 1.0 - ent_raw)
            base_cands.append(ent_best)

        return {
            "n_noncomm": len(nc_recs),
            "n_comm": len(c_recs),
            "commutator_norm_auroc": float(TwoAxisOODDetector.compute_auroc(nc_norms, c_norms)),
            "commutator_z_auroc": float(TwoAxisOODDetector.compute_auroc(nc_z, c_z)),
            "commutator_ratio_auroc": float(TwoAxisOODDetector.compute_auroc(nc_ratio, c_ratio)),
            "mean_noncomm_norm": _safe_mean(nc_norms),
            "mean_comm_norm": _safe_mean(c_norms),
            "mean_noncomm_z": _safe_mean(nc_z),
            "mean_comm_z": _safe_mean(c_z),
            "baseline_linear_cka_auroc": float(cka_best),
            "baseline_output_entropy_auroc": ent_best,
            "best_baseline_auroc": float(max(base_cands)),
        }

    eval_noncomm_sc = [sc for sc in eval_normal_scenarios if sc.algebra_class == "noncommutative"]
    eval_comm_sc = [sc for sc in eval_normal_scenarios if sc.algebra_class == "commutative"]
    all_noncomm_sc = [sc for sc in scenarios if sc.algebra_class == "noncommutative"]
    all_comm_sc = [sc for sc in scenarios if sc.algebra_class == "commutative"]

    eval_comm_sep = _comm_separation(eval_noncomm_sc, eval_comm_sc)
    all_comm_sep = _comm_separation(all_noncomm_sc, all_comm_sc)
    comm_metrics = {
        "eval_split": eval_comm_sep,
        "all_state_split": all_comm_sep,
        "commutator_norm_auroc": all_comm_sep.get("commutator_norm_auroc"),
        "commutator_z_auroc": all_comm_sep.get("commutator_z_auroc"),
        "commutator_ratio_auroc": all_comm_sep.get("commutator_ratio_auroc"),
        "mean_noncomm_norm": all_comm_sep.get("mean_noncomm_norm"),
        "mean_comm_norm": all_comm_sep.get("mean_comm_norm"),
        "best_baseline_auroc": all_comm_sep.get("best_baseline_auroc"),
        "eval_commutator_norm_auroc": eval_comm_sep.get("commutator_norm_auroc"),
        "eval_commutator_z_auroc": eval_comm_sep.get("commutator_z_auroc"),
        "eval_commutator_ratio_auroc": eval_comm_sep.get("commutator_ratio_auroc"),
        "eval_mean_noncomm_norm": eval_comm_sep.get("mean_noncomm_norm"),
        "eval_mean_comm_norm": eval_comm_sep.get("mean_comm_norm"),
        "eval_best_baseline_auroc": eval_comm_sep.get("best_baseline_auroc"),
    }

    eval_norm_recs = [per_scenario_results[sc.scenario_id] for sc in eval_normal_scenarios]
    mean_eval_ctrl_cal = _safe_mean([r["surface_controlled_cal"] for r in eval_norm_recs])
    mean_eval_ctrl_p = (
        _safe_mean([r["mean_controlled_p_value"] for r in eval_norm_recs])
        if eval_norm_recs
        else 1.0
    )
    mean_eval_ret = _safe_mean([r["novel_edge_retention_ratio"] for r in eval_norm_recs])
    mean_eval_struct_z = _safe_mean([r["axis2_struct_z"] for r in eval_norm_recs])

    gate_eval = evaluate_exp17_gates(
        audit_report=audit_report,
        selected_depth_pct=selected_depth,
        fit_normal_valid_ghost_ratio=fit_normal_valid_ghost_ratio,
        mean_eval_normal_surface_controlled_cal=mean_eval_ctrl_cal,
        mean_eval_normal_controlled_p_value=mean_eval_ctrl_p,
        mean_eval_normal_retention_ratio=mean_eval_ret,
        mean_eval_normal_struct_z=mean_eval_struct_z,
        comm_metrics=comm_metrics,
        anomaly_metrics=anomaly_metrics,
        cfg=cfg,
    )

    # Summarize optional 6W Atlas auxiliary profile.
    aux_6w_summary: dict[str, Any] = dict(atlas_6w_info)
    if atlas_6w_detector is not None:
        by_split: dict[str, list[float]] = {}
        closest_counts: dict[str, int] = {}
        for rec in per_scenario_results.values():
            aux = rec["auxiliary_6w_atlas"]
            if aux is not None:
                by_split.setdefault(rec["split"], []).append(float(aux["atlas_ood_ratio"]))
                cc = str(aux["closest_cluster"])
                closest_counts[cc] = closest_counts.get(cc, 0) + 1
        aux_6w_summary["mean_ood_ratio_by_split"] = {
            k: _safe_mean(v) for k, v in sorted(by_split.items())
        }
        aux_6w_summary["closest_cluster_counts"] = closest_counts

    config_signature = compute_exp17_config_signature(
        model_ids=ref_body_ids,
        depth_pcts=ref_depth_pcts,
        n_scenarios=len(scenarios),
        n_anchors=scenarios[0].n_anchors,
        seed=cfg.seed,
        knn_k=cfg.knn_k,
        min_agreement=cfg.min_agreement,
        n_permutations=cfg.n_permutations,
        preprocess_method=cfg.preprocess_method,
        apply_layer0_mask=cfg.apply_layer0_mask,
        stalk_dim=cfg.stalk_dim,
        n_action_nulls=cfg.n_action_nulls,
        center_per_action=cfg.center_per_action,
    )

    # ------------------------------------------------------------------
    # Phase 1 / M1C Statistical Rigor Audit (strictly one-directional)
    # ------------------------------------------------------------------
    def _audit_one_dir_detector(
        pos_vals: Sequence[float],
        neg_vals: Sequence[float],
        *,
        direction_label: str,
        boot_seed: int,
    ) -> dict[str, Any]:
        mw = exact_mann_whitney_auroc(
            pos_vals,
            neg_vals,
            alternative="greater",
            direction_label=direction_label,
        )
        ci = stratified_bootstrap_auroc_ci(
            pos_vals,
            neg_vals,
            n_boot=10000,
            alpha=0.05,
            seed=boot_seed,
        )
        return {
            **mw,
            "ci_low": float(ci["ci_low"]),
            "ci_high": float(ci["ci_high"]),
            "boot_mean": float(ci["boot_mean"]),
            "boot_std_ddof1": float(ci["boot_std_ddof1"]),
            "n_boot": int(ci["n_boot"]),
            "alpha": float(ci["alpha"]),
            "pos_mean": _safe_mean(pos_vals),
            "pos_std_ddof1": sample_std_unbiased(pos_vals),
            "pos_std_ddof0": _safe_std(pos_vals),
            "neg_mean": _safe_mean(neg_vals),
            "neg_std_ddof1": sample_std_unbiased(neg_vals),
            "neg_std_ddof0": _safe_std(neg_vals),
        }

    def _audit_anomaly_slice(
        pos_recs: Sequence[Mapping[str, Any]],
        neg_recs: Sequence[Mapping[str, Any]],
        *,
        seed_offset: int,
    ) -> dict[str, Any]:
        sa_pos = [float(r["self_atlas_ood_ratio"]) for r in pos_recs]
        sa_neg = [float(r["self_atlas_ood_ratio"]) for r in neg_recs]
        cka_pos = [-float(r["mean_linear_cka"]) for r in pos_recs]
        cka_neg = [-float(r["mean_linear_cka"]) for r in neg_recs]
        a2_pos = [-float(r["axis2_struct_z"]) for r in pos_recs]
        a2_neg = [-float(r["axis2_struct_z"]) for r in neg_recs]

        has_ent = all(r["mean_output_entropy"] is not None for r in list(pos_recs) + list(neg_recs))
        pos_ent_res: dict[str, Any] | None = None
        neg_ent_res: dict[str, Any] | None = None
        if has_ent:
            ent_pos = [float(r["mean_output_entropy"]) for r in pos_recs]
            ent_neg = [float(r["mean_output_entropy"]) for r in neg_recs]
            pos_ent_res = _audit_one_dir_detector(
                ent_pos,
                ent_neg,
                direction_label="higher_entropy_is_anomaly",
                boot_seed=cfg.seed + seed_offset + 2,
            )
            neg_ent_res = _audit_one_dir_detector(
                [-v for v in ent_pos],
                [-v for v in ent_neg],
                direction_label="lower_entropy_is_anomaly",
                boot_seed=cfg.seed + seed_offset + 3,
            )

        return {
            "n_pos": len(pos_recs),
            "n_neg": len(neg_recs),
            "self_atlas_ood_ratio": _audit_one_dir_detector(
                sa_pos,
                sa_neg,
                direction_label="higher_ood_ratio_is_anomaly",
                boot_seed=cfg.seed + seed_offset,
            ),
            "neg_linear_cka": _audit_one_dir_detector(
                cka_pos,
                cka_neg,
                direction_label="lower_cka_is_anomaly",
                boot_seed=cfg.seed + seed_offset + 1,
            ),
            "pos_output_entropy": pos_ent_res,
            "neg_output_entropy": neg_ent_res,
            "axis2_neg_struct_z": _audit_one_dir_detector(
                a2_pos,
                a2_neg,
                direction_label="lower_struct_z_is_anomaly",
                boot_seed=cfg.seed + seed_offset + 4,
            ),
        }

    anomaly_one_directional: dict[str, Any] = {}
    if len(eval_anomaly_scenarios) > 0 and len(eval_normal_scenarios) > 0:
        anom_recs = [per_scenario_results[sc.scenario_id] for sc in eval_anomaly_scenarios]
        norm_recs = [per_scenario_results[sc.scenario_id] for sc in eval_normal_scenarios]

        overall_anom_audit = _audit_anomaly_slice(anom_recs, norm_recs, seed_offset=100)
        subfamily_names = ("anom_hallucination", "anom_counterfactual", "anom_logic_corrupt")
        subfamilies_audit: dict[str, Any] = {}
        for fam_idx, fam_name in enumerate(subfamily_names):
            sub_recs = [r for r in anom_recs if r["family"] == fam_name]
            if sub_recs:
                subfamilies_audit[fam_name] = _audit_anomaly_slice(
                    sub_recs, norm_recs, seed_offset=200 + fam_idx * 20
                )
            else:
                subfamilies_audit[fam_name] = None

        sa_pos_all = [float(r["self_atlas_ood_ratio"]) for r in anom_recs]
        sa_neg_all = [float(r["self_atlas_ood_ratio"]) for r in norm_recs]
        cka_pos_all = [-float(r["mean_linear_cka"]) for r in anom_recs]
        cka_neg_all = [-float(r["mean_linear_cka"]) for r in norm_recs]

        paired_vs_cka = paired_auroc_diff_ci(
            sa_pos_all,
            sa_neg_all,
            cka_pos_all,
            cka_neg_all,
            n_boot=10000,
            alpha=0.05,
            seed=cfg.seed + 300,
        )
        paired_vs_ent: dict[str, Any] | None = None
        if all(r["mean_output_entropy"] is not None for r in anom_recs + norm_recs):
            ent_pos_all = [float(r["mean_output_entropy"]) for r in anom_recs]
            ent_neg_all = [float(r["mean_output_entropy"]) for r in norm_recs]
            paired_vs_ent = paired_auroc_diff_ci(
                sa_pos_all,
                sa_neg_all,
                ent_pos_all,
                ent_neg_all,
                n_boot=10000,
                alpha=0.05,
                seed=cfg.seed + 301,
            )

        anomaly_one_directional = {
            "overall_12v12": overall_anom_audit,
            "subfamilies": subfamilies_audit,
            "paired_auroc_diff_ci": {
                "self_atlas_vs_neg_cka": paired_vs_cka,
                "self_atlas_vs_pos_entropy": paired_vs_ent,
            },
        }

    def _audit_comm_split(
        noncomm_sc: Sequence[ScenarioSpec],
        comm_sc: Sequence[ScenarioSpec],
        *,
        seed_offset: int,
    ) -> dict[str, Any]:
        nc_recs = [
            per_scenario_results[sc.scenario_id]
            for sc in noncomm_sc
            if per_scenario_results[sc.scenario_id].get("commutator") is not None
        ]
        c_recs = [
            per_scenario_results[sc.scenario_id]
            for sc in comm_sc
            if per_scenario_results[sc.scenario_id].get("commutator") is not None
        ]
        if not nc_recs or not c_recs:
            return {}

        nc_norms = [float(r["commutator"]["mean_commutator_norm"]) for r in nc_recs]
        c_norms = [float(r["commutator"]["mean_commutator_norm"]) for r in c_recs]
        nc_z = [float(r["commutator"]["mean_commutator_z"]) for r in nc_recs]
        c_z = [float(r["commutator"]["mean_commutator_z"]) for r in c_recs]
        nc_ratio = [float(r["commutator"]["mean_commutator_ratio"]) for r in nc_recs]
        c_ratio = [float(r["commutator"]["mean_commutator_ratio"]) for r in c_recs]
        nc_neg_cka = [-float(r["mean_linear_cka"]) for r in nc_recs]
        c_neg_cka = [-float(r["mean_linear_cka"]) for r in c_recs]

        has_ent = all(r["mean_output_entropy"] is not None for r in nc_recs + c_recs)
        pos_ent_comm: dict[str, Any] | None = None
        neg_ent_comm: dict[str, Any] | None = None
        if has_ent:
            nc_ent = [float(r["mean_output_entropy"]) for r in nc_recs]
            c_ent = [float(r["mean_output_entropy"]) for r in c_recs]
            pos_ent_comm = _audit_one_dir_detector(
                nc_ent,
                c_ent,
                direction_label="higher_entropy_is_noncomm",
                boot_seed=cfg.seed + seed_offset + 4,
            )
            neg_ent_comm = _audit_one_dir_detector(
                [-v for v in nc_ent],
                [-v for v in c_ent],
                direction_label="lower_entropy_is_noncomm",
                boot_seed=cfg.seed + seed_offset + 5,
            )

        return {
            "n_noncomm": len(nc_recs),
            "n_comm": len(c_recs),
            "commutator_norm": _audit_one_dir_detector(
                nc_norms,
                c_norms,
                direction_label="higher_commutator_norm_is_noncomm",
                boot_seed=cfg.seed + seed_offset,
            ),
            "commutator_z": _audit_one_dir_detector(
                nc_z,
                c_z,
                direction_label="higher_commutator_z_is_noncomm",
                boot_seed=cfg.seed + seed_offset + 1,
            ),
            "commutator_ratio": _audit_one_dir_detector(
                nc_ratio,
                c_ratio,
                direction_label="higher_commutator_ratio_is_noncomm",
                boot_seed=cfg.seed + seed_offset + 2,
            ),
            "neg_linear_cka": _audit_one_dir_detector(
                nc_neg_cka,
                c_neg_cka,
                direction_label="lower_cka_is_noncomm",
                boot_seed=cfg.seed + seed_offset + 3,
            ),
            "pos_output_entropy": pos_ent_comm,
            "neg_output_entropy": neg_ent_comm,
        }

    commutator_audit = {
        "all_state_split": _audit_comm_split(all_noncomm_sc, all_comm_sc, seed_offset=400),
        "eval_split": _audit_comm_split(eval_noncomm_sc, eval_comm_sc, seed_offset=420),
    }

    power_analysis: dict[str, Any] = {
        "n12_v_n12_auc075": mc_auroc_power_estimate(
            12, 12, 0.75, alpha=0.05, n_mc=2000, seed=cfg.seed + 500, alternative="two-sided"
        ),
        "n12_v_n12_auc085": mc_auroc_power_estimate(
            12, 12, 0.85, alpha=0.05, n_mc=2000, seed=cfg.seed + 501, alternative="two-sided"
        ),
        "n4_v_n12_auc075": mc_auroc_power_estimate(
            4, 12, 0.75, alpha=0.05, n_mc=2000, seed=cfg.seed + 502, alternative="two-sided"
        ),
        "n4_v_n12_auc085": mc_auroc_power_estimate(
            4, 12, 0.85, alpha=0.05, n_mc=2000, seed=cfg.seed + 503, alternative="two-sided"
        ),
        "one_sided_greater": {
            "n12_v_n12_auc075": mc_auroc_power_estimate(
                12, 12, 0.75, alpha=0.05, n_mc=2000, seed=cfg.seed + 504, alternative="greater"
            ),
            "n12_v_n12_auc085": mc_auroc_power_estimate(
                12, 12, 0.85, alpha=0.05, n_mc=2000, seed=cfg.seed + 505, alternative="greater"
            ),
            "n4_v_n12_auc075": mc_auroc_power_estimate(
                4, 12, 0.75, alpha=0.05, n_mc=2000, seed=cfg.seed + 506, alternative="greater"
            ),
            "n4_v_n12_auc085": mc_auroc_power_estimate(
                4, 12, 0.85, alpha=0.05, n_mc=2000, seed=cfg.seed + 507, alternative="greater"
            ),
        },
    }

    loso_sensitivity: dict[str, Any] | None = None
    if len(eval_anomaly_scenarios) >= 1 and len(eval_normal_scenarios) >= 2:
        loso_items = [
            (sc.scenario_id, float(per_scenario_results[sc.scenario_id]["self_atlas_ood_ratio"]))
            for sc in eval_normal_scenarios
        ]
        loso_pos = [
            float(per_scenario_results[sc.scenario_id]["self_atlas_ood_ratio"])
            for sc in eval_anomaly_scenarios
        ]
        loso_res = leave_one_out_sensitivity(
            loso_items,
            lambda sub: float(
                exact_mann_whitney_auroc(
                    loso_pos, [val for _, val in sub], alternative="greater"
                )["auroc"]
            ),
            dominance_threshold=0.25,
        )

        def _build_exclusion_detail(target_id: str) -> dict[str, Any]:
            sub_neg = [val for sid, val in loso_items if sid != target_id]
            mw_ex = exact_mann_whitney_auroc(
                loso_pos,
                sub_neg,
                alternative="greater",
                direction_label="higher_ood_ratio_is_anomaly",
            )
            ci_ex = stratified_bootstrap_auroc_ci(
                loso_pos,
                sub_neg,
                n_boot=10000,
                alpha=0.05,
                seed=cfg.seed + 600,
            )
            return {
                "excluded_scenario_id": target_id,
                "baseline_auroc": float(loso_res["baseline"]),
                "excluded_auroc": float(mw_ex["auroc"]),
                "delta_auroc": float(mw_ex["auroc"] - loso_res["baseline"]),
                "p_greater": float(mw_ex["p_greater"]),
                "p_two_sided": float(mw_ex["p_two_sided"]),
                "ci_low": float(ci_ex["ci_low"]),
                "ci_high": float(ci_ex["ci_high"]),
            }

        loso_sensitivity = dict(loso_res)
        loso_sensitivity["most_influential_detail"] = _build_exclusion_detail(
            str(loso_res["most_influential_id"])
        )
        if "eval_noncomm_turntable_d24" in loso_res["per_item"]:
            loso_sensitivity["eval_noncomm_turntable_d24"] = _build_exclusion_detail(
                "eval_noncomm_turntable_d24"
            )
        else:
            loso_sensitivity["eval_noncomm_turntable_d24"] = None

    permutation_floor_and_fdr: dict[str, Any] = {
        "eval_normal_depth_steps": None,
        "eval_normal_scenarios_selected_depth": None,
    }
    if len(eval_normal_scenarios) > 0:
        depth_p_map = {
            f"depth_{float(d):g}": float(
                depth_summary_eval_normal[f"{float(d):g}"]["mean_controlled_p_value"]
            )
            for d in ref_depth_pcts
        }
        scenario_p_map = {
            sc.scenario_id: float(per_scenario_results[sc.scenario_id]["mean_controlled_p_value"])
            for sc in eval_normal_scenarios
        }
        permutation_floor_and_fdr = {
            "eval_normal_depth_steps": audit_permutation_floor(
                depth_p_map, n_permutations=cfg.n_permutations, alpha=0.05
            ),
            "eval_normal_scenarios_selected_depth": audit_permutation_floor(
                scenario_p_map, n_permutations=cfg.n_permutations, alpha=0.05
            ),
        }

    def _group_stds(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not recs:
            return {"n": 0}
        metrics_map: dict[str, list[float]] = {
            "self_atlas_ood_ratio": [float(r["self_atlas_ood_ratio"]) for r in recs],
            "axis2_struct_z": [float(r["axis2_struct_z"]) for r in recs],
            "surface_controlled_cal": [float(r["surface_controlled_cal"]) for r in recs],
            "mean_linear_cka": [float(r["mean_linear_cka"]) for r in recs],
        }
        if all(r["mean_output_entropy"] is not None for r in recs):
            metrics_map["mean_output_entropy"] = [
                float(r["mean_output_entropy"]) for r in recs
            ]
        out: dict[str, Any] = {"n": len(recs)}
        for mname, vals in metrics_map.items():
            out[mname] = {
                "mean": _safe_mean(vals),
                "std_ddof1": sample_std_unbiased(vals),
                "std_ddof0": _safe_std(vals),
            }
        return out

    subfamily_groups: dict[str, list[Mapping[str, Any]]] = {}
    for sc in scenarios:
        subfamily_groups.setdefault(sc.family, []).append(per_scenario_results[sc.scenario_id])

    ddof1_family_stds: dict[str, Any] = {
        "eval_normal": _group_stds(eval_norm_recs),
        "eval_anomaly": _group_stds(
            [per_scenario_results[sc.scenario_id] for sc in eval_anomaly_scenarios]
        ),
        "fit_normal": _group_stds(
            [per_scenario_results[sc.scenario_id] for sc in fit_scenarios]
        ),
        "subfamilies": {
            fam: _group_stds(recs) for fam, recs in sorted(subfamily_groups.items())
        },
    }

    statistical_audit: dict[str, Any] = {
        "anomaly_one_directional": anomaly_one_directional,
        "commutator_audit": commutator_audit,
        "power_analysis": power_analysis,
        "loso_sensitivity": loso_sensitivity,
        "permutation_floor_and_fdr": permutation_floor_and_fdr,
        "ddof1_family_stds": ddof1_family_stds,
    }

    result: dict[str, Any] = {
        "versions": {
            "scenario_version": EXP17_SCENARIO_VERSION,
            "bundle_schema_version": EXP17_BUNDLE_SCHEMA_VERSION,
            "preprocess_version": EXP17_PREPROCESS_VERSION,
        },
        "config_signature": config_signature,
        "config": cfg.to_dict(),
        "body_ids": list(ref_body_ids),
        "body_families": None if body_families is None else dict(body_families),
        "depth_pcts": [float(d) for d in ref_depth_pcts],
        "selected_depth_pct": float(selected_depth),
        "scenario_audit": audit_report,
        "self_atlas": {
            "fitted": self_atlas_fitted,
            "fit_normal_count": len(fit_scenarios),
            "fit_normal_valid_ghost_ratio": fit_normal_valid_ghost_ratio,
            "fit_scenario_ids": [sc.scenario_id for sc in fit_scenarios],
            "per_cluster_thresholds": (
                {k: float(v) for k, v in self_atlas.per_cluster_thresholds.items()}
                if self_atlas_fitted
                else {}
            ),
        },
        "depth_summary_eval_normal": depth_summary_eval_normal,
        "commutator_summary": comm_metrics,
        "anomaly_summary": anomaly_metrics,
        "statistical_audit": statistical_audit,
        "auxiliary_6w_atlas": aux_6w_summary,
        "gate_evaluation": gate_eval,
        "per_scenario": per_scenario_results,
    }

    # Enforce strict finite JSON serializability before returning.
    json.dumps(result, sort_keys=True, allow_nan=False)
    return result
