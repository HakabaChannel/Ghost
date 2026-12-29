"""Layer-0 surface-token control and depth-trajectory consensus analysis for ``ghost.probe``.

INV-1 Strict Layer Isolation:
Only Python standard library, ``numpy``, ``ghost.core``, ``ghost.eval``, and
``ghost.probe`` are imported here. ZERO bare ``assert`` statements.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from ghost.core.consensus import ConsensusResult, extract_consensus_ghost
from ghost.core.knn import build_local_chart, chart_to_adjacency_mask
from ghost.core.types import (
    EmbeddingBundle,
    GhostGraph,
    LocalChart,
    assert_anchor_alignment,
)
from ghost.eval.metrics import GhostFingerprint, compute_ghost_fingerprint, linear_cka
from ghost.probe.preprocess import compute_effective_rank, preprocess_embeddings


def _validate_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string (got {value!r}).")
    return value


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer (got {value!r}).")
    ival = int(value)
    if ival <= 0:
        raise ValueError(f"{name} must be > 0 (got {ival}).")
    return ival


def _validate_seed(value: Any, name: str = "seed") -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (got {value!r}).")
    return int(value)


def _validate_depth_float(value: Any, name: str = "depth_pct") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number (got {value!r}).")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0 or fval > 100.0:
        raise ValueError(f"{name} must be finite and in [0.0, 100.0] (got {fval!r}).")
    return fval


def mask_layer0_edges(
    chart_depth: LocalChart,
    chart_layer0: LocalChart,
) -> tuple[LocalChart, float]:
    """Build ``chart_novel = chart_d \\ chart_0`` by zeroing Layer-0 active edges.

    Preserves the frozen ``LocalChart`` ``(N, k)`` contract: ``neighbors`` is kept
    intact while any entry ``(i, r)`` whose directed edge ``(i, neighbors[i, r])``
    is active in ``chart_layer0`` receives ``weight = 0.0``.

    Returns ``(novel_chart, novel_edge_retention_ratio)``.
    """
    if not isinstance(chart_depth, LocalChart) or not isinstance(chart_layer0, LocalChart):
        raise ValueError("chart_depth and chart_layer0 must both be LocalChart instances.")
    assert_anchor_alignment(chart_depth, chart_layer0)

    mask_0 = chart_to_adjacency_mask(chart_layer0, min_weight=0.0)
    n_anchors = chart_depth.n_anchors
    row_idx = np.arange(n_anchors, dtype=np.int64)[:, None]
    in_layer0 = mask_0[row_idx, chart_depth.neighbors]

    active_before = chart_depth.weights > 0.0
    new_weights = np.where(in_layer0, 0.0, chart_depth.weights).astype(np.float64, copy=False)
    active_after = new_weights > 0.0

    n_before = int(np.count_nonzero(active_before))
    n_after = int(np.count_nonzero(active_after))
    retention = float(n_after / n_before) if n_before > 0 else 0.0

    novel_chart = LocalChart(
        source_id=chart_depth.source_id,
        layer_name=f"{chart_depth.layer_name}_novel_vs_{chart_layer0.layer_name}",
        anchor_ids=chart_depth.anchor_ids,
        k=chart_depth.k,
        neighbors=chart_depth.neighbors,
        weights=new_weights,
    )
    return novel_chart, retention


@dataclass(frozen=True)
class DepthStepMetrics:
    """Frozen per-depth raw and Layer-0-surface-controlled consensus diagnostics."""

    depth_pct: float
    raw_cal: float
    surface_controlled_cal: float
    delta_vs_layer0: float | None
    controlled_delta_vs_layer0: float | None
    novel_edge_retention_ratio: float
    mean_raw_p_value: float
    mean_controlled_p_value: float
    mean_linear_cka: float
    per_body_effective_rank: Mapping[str, float]
    per_body_retention_ratio: Mapping[str, float]
    pairwise_raw: Mapping[str, Mapping[str, Any]]
    pairwise_controlled: Mapping[str, Mapping[str, Any]]
    raw_ghost: GhostGraph | None
    controlled_ghost: GhostGraph | None
    raw_fingerprint: GhostFingerprint
    controlled_fingerprint: GhostFingerprint

    def to_dict(self) -> dict[str, Any]:
        return {
            "depth_pct": float(self.depth_pct),
            "raw_cal": float(self.raw_cal),
            "surface_controlled_cal": float(self.surface_controlled_cal),
            "delta_vs_layer0": (
                None if self.delta_vs_layer0 is None else float(self.delta_vs_layer0)
            ),
            "controlled_delta_vs_layer0": (
                None
                if self.controlled_delta_vs_layer0 is None
                else float(self.controlled_delta_vs_layer0)
            ),
            "novel_edge_retention_ratio": float(self.novel_edge_retention_ratio),
            "mean_raw_p_value": float(self.mean_raw_p_value),
            "mean_controlled_p_value": float(self.mean_controlled_p_value),
            "mean_linear_cka": float(self.mean_linear_cka),
            "per_body_effective_rank": {
                str(k): float(v) for k, v in self.per_body_effective_rank.items()
            },
            "per_body_retention_ratio": {
                str(k): float(v) for k, v in self.per_body_retention_ratio.items()
            },
            "pairwise_raw": {
                str(k): dict(v) for k, v in self.pairwise_raw.items()
            },
            "pairwise_controlled": {
                str(k): dict(v) for k, v in self.pairwise_controlled.items()
            },
            "raw_ghost_n_edges": 0 if self.raw_ghost is None else int(self.raw_ghost.n_edges),
            "controlled_ghost_n_edges": (
                0 if self.controlled_ghost is None else int(self.controlled_ghost.n_edges)
            ),
            "raw_fingerprint": self.raw_fingerprint.to_dict(),
            "controlled_fingerprint": self.controlled_fingerprint.to_dict(),
        }


@dataclass(frozen=True)
class DepthLayerControlReport:
    """Frozen multi-depth Layer-0 control report across arbitrary bodies."""

    world_id: str
    body_ids: tuple[str, ...]
    depth_pcts: tuple[float, ...]
    preprocess_method: str
    apply_layer0_mask: bool
    layer0_depth_pct: float | None
    layer0_mean_cal: float | None
    steps: Mapping[float, DepthStepMetrics]

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "body_ids": list(self.body_ids),
            "depth_pcts": [float(d) for d in self.depth_pcts],
            "preprocess_method": self.preprocess_method,
            "apply_layer0_mask": bool(self.apply_layer0_mask),
            "layer0_depth_pct": (
                None if self.layer0_depth_pct is None else float(self.layer0_depth_pct)
            ),
            "layer0_mean_cal": (
                None if self.layer0_mean_cal is None else float(self.layer0_mean_cal)
            ),
            "steps": {
                f"{float(d):g}": self.steps[d].to_dict() for d in self.depth_pcts
            },
        }


def _pair_key(body_a: str, body_b: str) -> str:
    return f"{body_a}__vs__{body_b}"


def _format_pairwise_dict(
    cons: ConsensusResult,
    *,
    layer0_pair_cal: Mapping[tuple[str, str], float] | None,
    body_families: Mapping[str, str] | None,
) -> dict[str, Mapping[str, Any]]:
    out: dict[str, Mapping[str, Any]] = {}
    for (ba, bb), calib in cons.pairwise_calibrations.items():
        delta_l0 = (
            None
            if layer0_pair_cal is None
            else float(calib.calibrated_score - float(layer0_pair_cal[(ba, bb)]))
        )
        entry: dict[str, Any] = {
            "body_a": ba,
            "body_b": bb,
            "raw_score": float(calib.raw_score),
            "null_mean": float(calib.null_mean),
            "null_std": float(calib.null_std),
            "calibrated_score": float(calib.calibrated_score),
            "z_score": float(calib.z_score),
            "p_value": float(calib.p_value),
            "delta_vs_layer0": delta_l0,
        }
        if body_families is not None:
            fam_a = str(body_families.get(ba, "unknown"))
            fam_b = str(body_families.get(bb, "unknown"))
            entry["family_a"] = fam_a
            entry["family_b"] = fam_b
            entry["pair_architecture_type"] = (
                "same_family" if fam_a == fam_b else "cross_family"
            )
        out[_pair_key(ba, bb)] = MappingProxyType(entry)
    return out


def analyze_depth_layer_control(
    bundles_by_body_and_depth: Mapping[str, Mapping[float, EmbeddingBundle]],
    *,
    k: int = 15,
    min_agreement: float = 0.60,
    n_permutations: int = 200,
    seed: int = 0,
    preprocess_method: str = "mean_center",
    apply_layer0_mask: bool = True,
    world_id: str = "probe_scenario",
    body_families: Mapping[str, str] | None = None,
    zero_row_policy: str = "raise",
) -> DepthLayerControlReport:
    """Compute raw and Layer-0-surface-controlled multi-body consensus across arbitrary depths."""
    wid = _validate_non_empty_str(world_id, "world_id")
    k_val = _validate_positive_int(k, "k")
    n_perm = _validate_positive_int(n_permutations, "n_permutations")
    seed_val = _validate_seed(seed, "seed")
    if not isinstance(apply_layer0_mask, bool):
        raise ValueError("apply_layer0_mask must be a boolean.")
    if isinstance(min_agreement, bool) or not isinstance(
        min_agreement, (int, float, np.integer, np.floating)
    ):
        raise ValueError("min_agreement must be a finite float in (0.0, 1.0].")
    min_agree = float(min_agreement)
    if not math.isfinite(min_agree) or min_agree <= 0.0 or min_agree > 1.0:
        raise ValueError(f"min_agreement must be in (0.0, 1.0] (got {min_agreement!r}).")

    if not isinstance(bundles_by_body_and_depth, Mapping) or len(bundles_by_body_and_depth) < 2:
        raise ValueError(
            "bundles_by_body_and_depth must contain at least 2 bodies."
        )

    body_ids = tuple(
        _validate_non_empty_str(b, "body_id") for b in sorted(bundles_by_body_and_depth.keys())
    )
    normalized_bundles: dict[str, dict[float, EmbeddingBundle]] = {}
    ref_depths: tuple[float, ...] | None = None
    all_bundles: list[EmbeddingBundle] = []

    for bid in body_ids:
        dmap = bundles_by_body_and_depth[bid]
        if not isinstance(dmap, Mapping) or len(dmap) == 0:
            raise ValueError(f"Body {bid!r} must have a non-empty depth -> EmbeddingBundle map.")
        parsed_dmap: dict[float, EmbeddingBundle] = {}
        for d_raw, bundle in dmap.items():
            d_val = _validate_depth_float(d_raw, f"depth_pct[{bid!r}]")
            if not isinstance(bundle, EmbeddingBundle):
                raise ValueError(
                    f"bundles[{bid!r}][{d_raw!r}] must be an EmbeddingBundle instance."
                )
            if bundle.body_id != bid:
                raise ValueError(
                    f"EmbeddingBundle.body_id ({bundle.body_id!r}) does not match key {bid!r}."
                )
            parsed_dmap[d_val] = bundle
            all_bundles.append(bundle)
        sorted_d = tuple(sorted(parsed_dmap.keys()))
        if ref_depths is None:
            ref_depths = sorted_d
        elif sorted_d != ref_depths:
            raise ValueError(
                f"Depth keys for body {bid!r} ({sorted_d}) do not match reference ({ref_depths})."
            )
        normalized_bundles[bid] = parsed_dmap

    if ref_depths is None or len(ref_depths) == 0:
        raise ValueError("No depth steps found.")

    assert_anchor_alignment(*all_bundles)

    # Identify Layer-0 depth (exact 0.0 if present).
    layer0_depth: float | None = 0.0 if 0.0 in ref_depths else None
    if apply_layer0_mask and layer0_depth is None:
        raise ValueError(
            "apply_layer0_mask=True requires depth 0.0 (Layer-0 reference) in depth_pcts."
        )

    # Preprocess embeddings and construct per-(body, depth) LocalCharts.
    proc_emb: dict[str, dict[float, np.ndarray]] = {bid: {} for bid in body_ids}
    eff_ranks: dict[str, dict[float, float]] = {bid: {} for bid in body_ids}
    raw_charts: dict[str, dict[float, LocalChart]] = {bid: {} for bid in body_ids}

    for bid in body_ids:
        for d_val in ref_depths:
            bundle = normalized_bundles[bid][d_val]
            cleaned = preprocess_embeddings(
                bundle.embeddings,
                method=preprocess_method,
                zero_row_policy=zero_row_policy,
            )
            proc_emb[bid][d_val] = cleaned
            eff_ranks[bid][d_val] = compute_effective_rank(cleaned)
            proc_bundle = EmbeddingBundle(
                body_id=bundle.body_id,
                layer_name=bundle.layer_name,
                anchor_ids=bundle.anchor_ids,
                embeddings=cleaned,
            )
            raw_charts[bid][d_val] = build_local_chart(
                proc_bundle,
                k=k_val,
                metric="cosine",
                mutual_only=False,
            )

    # Deterministic depth seeds derived from base seed.
    seed_rng = np.random.default_rng(seed_val)
    raw_seeds = {d_val: int(seed_rng.integers(0, 2**31 - 1)) for d_val in ref_depths}
    ctrl_seeds = {d_val: int(seed_rng.integers(0, 2**31 - 1)) for d_val in ref_depths}

    # Evaluate Layer-0 baseline first when present.
    layer0_mean_cal: float | None = None
    layer0_pair_cal: dict[tuple[str, str], float] | None = None
    layer0_cons: ConsensusResult | None = None
    if layer0_depth is not None:
        l0_charts = [raw_charts[bid][layer0_depth] for bid in body_ids]
        layer0_cons = extract_consensus_ghost(
            world_id=f"{wid}_d0_raw",
            charts=l0_charts,
            min_agreement=min_agree,
            mutual=True,
            n_permutations=n_perm,
            seed=raw_seeds[layer0_depth],
            mode="jaccard",
        )
        layer0_mean_cal = float(layer0_cons.mean_calibrated_alignment)
        layer0_pair_cal = {
            pair: float(cal.calibrated_score)
            for pair, cal in layer0_cons.pairwise_calibrations.items()
        }

    steps: dict[float, DepthStepMetrics] = {}
    for d_val in ref_depths:
        d_tag = int(round(d_val))
        charts_d = [raw_charts[bid][d_val] for bid in body_ids]
        if layer0_depth is not None and d_val == layer0_depth and layer0_cons is not None:
            raw_cons = layer0_cons
        else:
            raw_cons = extract_consensus_ghost(
                world_id=f"{wid}_d{d_tag}_raw",
                charts=charts_d,
                min_agreement=min_agree,
                mutual=True,
                n_permutations=n_perm,
                seed=raw_seeds[d_val],
                mode="jaccard",
            )

        raw_cal = float(raw_cons.mean_calibrated_alignment)
        mean_raw_p = float(
            np.mean([c.p_value for c in raw_cons.pairwise_calibrations.values()])
        )
        pairwise_raw = _format_pairwise_dict(
            raw_cons,
            layer0_pair_cal=layer0_pair_cal,
            body_families=body_families,
        )

        # Pairwise raw Linear CKA baseline at depth d_val on raw un-preprocessed activations
        # (invariant to Ghost's preprocess_method such as abtt_r1).
        cka_vals: list[float] = []
        for i in range(len(body_ids)):
            for j in range(i + 1, len(body_ids)):
                cka_vals.append(
                    linear_cka(
                        normalized_bundles[body_ids[i]][d_val].embeddings,
                        normalized_bundles[body_ids[j]][d_val].embeddings,
                    )
                )
        mean_cka = float(np.mean(cka_vals))

        # Surface-controlled consensus.
        per_body_ret: dict[str, float] = {}
        if apply_layer0_mask and layer0_depth is not None:
            if d_val == layer0_depth:
                # Masking Layer-0 against itself removes 100% of edges by definition.
                for bid in body_ids:
                    _, ret = mask_layer0_edges(
                        raw_charts[bid][d_val], raw_charts[bid][layer0_depth]
                    )
                    per_body_ret[bid] = float(ret)
                surface_controlled_cal = 0.0
                mean_ctrl_p = 1.0
                ctrl_ghost: GhostGraph | None = None
                pairwise_ctrl: dict[str, Mapping[str, Any]] = {}
                for i in range(len(body_ids)):
                    for j in range(i + 1, len(body_ids)):
                        ba, bb = body_ids[i], body_ids[j]
                        l0_v = (
                            0.0
                            if layer0_pair_cal is None
                            else float(layer0_pair_cal.get((ba, bb), 0.0))
                        )
                        entry: dict[str, Any] = {
                            "body_a": ba,
                            "body_b": bb,
                            "raw_score": 0.0,
                            "null_mean": 0.0,
                            "null_std": 0.0,
                            "calibrated_score": 0.0,
                            "z_score": 0.0,
                            "p_value": 1.0,
                            "delta_vs_layer0": -l0_v,
                        }
                        if body_families is not None:
                            fam_a = str(body_families.get(ba, "unknown"))
                            fam_b = str(body_families.get(bb, "unknown"))
                            entry["family_a"] = fam_a
                            entry["family_b"] = fam_b
                            entry["pair_architecture_type"] = (
                                "same_family" if fam_a == fam_b else "cross_family"
                            )
                        pairwise_ctrl[_pair_key(ba, bb)] = MappingProxyType(entry)
            else:
                novel_charts: list[LocalChart] = []
                for bid in body_ids:
                    n_chart, ret = mask_layer0_edges(
                        raw_charts[bid][d_val], raw_charts[bid][layer0_depth]
                    )
                    novel_charts.append(n_chart)
                    per_body_ret[bid] = float(ret)
                ctrl_cons = extract_consensus_ghost(
                    world_id=f"{wid}_d{d_tag}_ctrl",
                    charts=novel_charts,
                    min_agreement=min_agree,
                    mutual=True,
                    n_permutations=n_perm,
                    seed=ctrl_seeds[d_val],
                    mode="jaccard",
                )
                surface_controlled_cal = float(ctrl_cons.mean_calibrated_alignment)
                mean_ctrl_p = float(
                    np.mean([c.p_value for c in ctrl_cons.pairwise_calibrations.values()])
                )
                ctrl_ghost = ctrl_cons.ghost
                pairwise_ctrl = _format_pairwise_dict(
                    ctrl_cons,
                    layer0_pair_cal=layer0_pair_cal,
                    body_families=body_families,
                )
        else:
            for bid in body_ids:
                per_body_ret[bid] = 1.0
            surface_controlled_cal = raw_cal
            mean_ctrl_p = mean_raw_p
            ctrl_ghost = raw_cons.ghost
            pairwise_ctrl = pairwise_raw

        mean_ret = float(np.mean(list(per_body_ret.values())))
        delta_l0 = None if layer0_mean_cal is None else float(raw_cal - layer0_mean_cal)
        ctrl_delta_l0 = (
            None
            if layer0_mean_cal is None
            else float(surface_controlled_cal - layer0_mean_cal)
        )
        steps[d_val] = DepthStepMetrics(
            depth_pct=d_val,
            raw_cal=raw_cal,
            surface_controlled_cal=surface_controlled_cal,
            delta_vs_layer0=delta_l0,
            controlled_delta_vs_layer0=ctrl_delta_l0,
            novel_edge_retention_ratio=mean_ret,
            mean_raw_p_value=mean_raw_p,
            mean_controlled_p_value=mean_ctrl_p,
            mean_linear_cka=mean_cka,
            per_body_effective_rank=MappingProxyType(
                {bid: float(eff_ranks[bid][d_val]) for bid in body_ids}
            ),
            per_body_retention_ratio=MappingProxyType(per_body_ret),
            pairwise_raw=MappingProxyType(pairwise_raw),
            pairwise_controlled=MappingProxyType(pairwise_ctrl),
            raw_ghost=raw_cons.ghost,
            controlled_ghost=ctrl_ghost,
            raw_fingerprint=compute_ghost_fingerprint(raw_cons.ghost, n_eigenvalues=8),
            controlled_fingerprint=compute_ghost_fingerprint(ctrl_ghost, n_eigenvalues=8),
        )

    return DepthLayerControlReport(
        world_id=wid,
        body_ids=body_ids,
        depth_pcts=ref_depths,
        preprocess_method=preprocess_method,
        apply_layer0_mask=apply_layer0_mask,
        layer0_depth_pct=layer0_depth,
        layer0_mean_cal=layer0_mean_cal,
        steps=MappingProxyType(steps),
    )
