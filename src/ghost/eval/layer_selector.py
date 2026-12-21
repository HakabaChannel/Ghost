"""Unsupervised cross-body best-layer selection & reliability weighting (M6.5, R6.5-2).

This module MUST remain strictly domain-agnostic (no imports from ``ghost.worlds``)
and strictly non-leaking (ZERO access to ground-truth charts or prediction MSE).
Only the Python standard library, ``numpy``, and ``ghost.core`` are permitted here.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ghost.core.null_calibration import calibrate_pair
from ghost.core.types import LocalChart, assert_anchor_alignment

_EPS = 1e-12


def _pair_key_str(pair: tuple[str, str]) -> str:
    return f"{pair[0]}__vs__{pair[1]}"


@dataclass(frozen=True)
class LayerSelectionResult:
    """Frozen result of unsupervised multi-body best-layer selection."""

    selected_layers: dict[str, str]
    mean_calibrated_alignment: float
    pairwise_scores: dict[tuple[str, str], float]
    baseline_final_layers: dict[str, str]
    baseline_mean_calibrated_alignment: float
    alignment_gain: float
    body_reliability_weights: dict[str, float]

    def __post_init__(self) -> None:
        if not isinstance(self.selected_layers, Mapping) or len(self.selected_layers) < 2:
            raise ValueError("selected_layers must be a mapping with at least 2 bodies.")
        sel_copy: dict[str, str] = {}
        for bid, lname in self.selected_layers.items():
            if not isinstance(bid, str) or not bid.strip():
                raise ValueError(f"selected_layers body_id must be a non-empty string (got {bid!r}).")
            if not isinstance(lname, str) or not lname.strip():
                raise ValueError(f"selected_layers[{bid!r}] must be a non-empty string (got {lname!r}).")
            sel_copy[bid] = lname
        object.__setattr__(self, "selected_layers", sel_copy)

        if not isinstance(self.baseline_final_layers, Mapping) or set(
            self.baseline_final_layers.keys()
        ) != set(sel_copy.keys()):
            raise ValueError("baseline_final_layers must have the same body keys as selected_layers.")
        base_copy: dict[str, str] = {}
        for bid, lname in self.baseline_final_layers.items():
            if not isinstance(lname, str) or not lname.strip():
                raise ValueError(
                    f"baseline_final_layers[{bid!r}] must be a non-empty string (got {lname!r})."
                )
            base_copy[bid] = lname
        object.__setattr__(self, "baseline_final_layers", base_copy)

        for flt_name in (
            "mean_calibrated_alignment",
            "baseline_mean_calibrated_alignment",
            "alignment_gain",
        ):
            val = getattr(self, flt_name)
            if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
                raise ValueError(f"{flt_name} must be a finite float (got {val!r}).")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"{flt_name} must be finite (got {val!r}).")
            object.__setattr__(self, flt_name, fval)

        if not isinstance(self.pairwise_scores, Mapping) or len(self.pairwise_scores) == 0:
            raise ValueError("pairwise_scores must be a non-empty mapping.")
        pw_copy: dict[tuple[str, str], float] = {}
        for pair_key, score in self.pairwise_scores.items():
            if (
                not isinstance(pair_key, tuple)
                or len(pair_key) != 2
                or not isinstance(pair_key[0], str)
                or not isinstance(pair_key[1], str)
            ):
                raise ValueError(f"pairwise_scores key must be a (str, str) tuple (got {pair_key!r}).")
            if isinstance(score, bool) or not isinstance(score, (int, float, np.integer, np.floating)):
                raise ValueError(f"pairwise_scores[{pair_key!r}] must be a finite float.")
            fscore = float(score)
            if not math.isfinite(fscore):
                raise ValueError(f"pairwise_scores[{pair_key!r}] must be finite (got {score!r}).")
            pw_copy[pair_key] = fscore
        object.__setattr__(self, "pairwise_scores", pw_copy)

        if not isinstance(self.body_reliability_weights, Mapping) or set(
            self.body_reliability_weights.keys()
        ) != set(sel_copy.keys()):
            raise ValueError("body_reliability_weights must have the same body keys as selected_layers.")
        w_copy: dict[str, float] = {}
        for bid, w in self.body_reliability_weights.items():
            if isinstance(w, bool) or not isinstance(w, (int, float, np.integer, np.floating)):
                raise ValueError(f"body_reliability_weights[{bid!r}] must be a finite float.")
            fw = float(w)
            if not math.isfinite(fw) or fw < 0.0:
                raise ValueError(
                    f"body_reliability_weights[{bid!r}] must be finite and >= 0.0 (got {w!r})."
                )
            w_copy[bid] = fw
        w_sum = sum(w_copy.values())
        if not math.isclose(w_sum, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"body_reliability_weights must sum to 1.0 (got {w_sum:.8f})."
            )
        object.__setattr__(self, "body_reliability_weights", w_copy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_layers": dict(self.selected_layers),
            "mean_calibrated_alignment": self.mean_calibrated_alignment,
            "pairwise_scores": {
                _pair_key_str(pair): float(score)
                for pair, score in self.pairwise_scores.items()
            },
            "baseline_final_layers": dict(self.baseline_final_layers),
            "baseline_mean_calibrated_alignment": self.baseline_mean_calibrated_alignment,
            "alignment_gain": self.alignment_gain,
            "body_reliability_weights": dict(self.body_reliability_weights),
        }


def _compute_reliability_weights(
    body_ids: list[str],
    pairwise_scores: Mapping[tuple[str, str], float],
) -> dict[str, float]:
    """Compute non-negative normalized reliability weights from pairwise calibrated alignments."""
    clipped: dict[str, float] = {}
    for bid in body_ids:
        incident = [
            score
            for (a, b), score in pairwise_scores.items()
            if a == bid or b == bid
        ]
        mean_other = float(np.mean(incident)) if incident else 0.0
        clipped[bid] = max(0.0, mean_other)

    total = float(sum(clipped.values()))
    if total > _EPS:
        return {bid: float(clipped[bid] / total) for bid in body_ids}
    uniform = 1.0 / float(len(body_ids))
    return {bid: uniform for bid in body_ids}


def select_best_ghost_layers(
    bodies_layer_charts: Mapping[str, Mapping[str, LocalChart]],
    n_permutations: int = 100,
    seed: int = 0,
    mode: str = "jaccard",
) -> LayerSelectionResult:
    """Select the layer tuple ``(l_1, ..., l_M)`` maximizing mean pairwise calibrated alignment.

    Strictly unsupervised: never accepts or inspects any ground-truth chart or
    task-prediction metric. Caches every pairwise layer-pair calibration once
    and performs an exact exhaustive search over the Cartesian product of layers.
    """
    if not isinstance(bodies_layer_charts, Mapping) or len(bodies_layer_charts) < 2:
        raise ValueError(
            "bodies_layer_charts must be a mapping with at least 2 bodies."
        )
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, (int, np.integer)):
        raise ValueError("n_permutations must be a positive integer.")
    n_perm = int(n_permutations)
    if n_perm < 1:
        raise ValueError(f"n_permutations must be >= 1 (got {n_perm}).")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer.")

    body_ids: list[str] = []
    layer_names_by_body: dict[str, tuple[str, ...]] = {}
    charts_by_body: dict[str, dict[str, LocalChart]] = {}
    all_charts: list[LocalChart] = []

    for body_id, layer_map in bodies_layer_charts.items():
        if not isinstance(body_id, str) or not body_id.strip():
            raise ValueError(f"Body ID must be a non-empty string (got {body_id!r}).")
        if not isinstance(layer_map, Mapping) or len(layer_map) == 0:
            raise ValueError(f"Layer mapping for body {body_id!r} must be non-empty.")
        body_ids.append(body_id)
        layer_names: list[str] = []
        body_chart_dict: dict[str, LocalChart] = {}
        for layer_name, chart in layer_map.items():
            if not isinstance(layer_name, str) or not layer_name.strip():
                raise ValueError(
                    f"Layer name for body {body_id!r} must be a non-empty string (got {layer_name!r})."
                )
            if not isinstance(chart, LocalChart):
                raise ValueError(
                    f"bodies_layer_charts[{body_id!r}][{layer_name!r}] must be a LocalChart instance."
                )
            layer_names.append(layer_name)
            body_chart_dict[layer_name] = chart
            all_charts.append(chart)
        layer_names_by_body[body_id] = tuple(layer_names)
        charts_by_body[body_id] = body_chart_dict

    assert_anchor_alignment(*all_charts)

    # 1. Cache pairwise calibrated alignment for every (body_a, body_b) x (layer_a, layer_b) once.
    rng = np.random.default_rng(int(seed))
    pair_keys: list[tuple[str, str]] = []
    pair_cache: dict[tuple[str, str], dict[tuple[str, str], float]] = {}

    for i in range(len(body_ids)):
        for j in range(i + 1, len(body_ids)):
            id_a, id_b = body_ids[i], body_ids[j]
            pair_key = (id_a, id_b)
            pair_keys.append(pair_key)
            cell_scores: dict[tuple[str, str], float] = {}
            for la in layer_names_by_body[id_a]:
                ch_a = charts_by_body[id_a][la]
                for lb in layer_names_by_body[id_b]:
                    ch_b = charts_by_body[id_b][lb]
                    cell_seed = int(rng.integers(0, 2**31 - 1))
                    calib = calibrate_pair(
                        ch_a,
                        ch_b,
                        n_permutations=n_perm,
                        seed=cell_seed,
                        mode=mode,
                    )
                    cell_scores[(la, lb)] = float(calib.calibrated_score)
            pair_cache[pair_key] = cell_scores

    # 2. Exact exhaustive search over Cartesian product of all bodies' layers.
    best_mean = -math.inf
    best_combo: tuple[str, ...] | None = None
    best_pairwise: dict[tuple[str, str], float] = {}

    layer_lists = [layer_names_by_body[bid] for bid in body_ids]
    body_index = {bid: idx for idx, bid in enumerate(body_ids)}

    for combo in itertools.product(*layer_lists):
        combo_pairwise: dict[tuple[str, str], float] = {}
        score_sum = 0.0
        for pair_key in pair_keys:
            id_a, id_b = pair_key
            la = combo[body_index[id_a]]
            lb = combo[body_index[id_b]]
            sc = pair_cache[pair_key][(la, lb)]
            combo_pairwise[pair_key] = sc
            score_sum += sc
        mean_sc = score_sum / float(len(pair_keys))
        if mean_sc > best_mean:
            best_mean = mean_sc
            best_combo = combo
            best_pairwise = combo_pairwise

    assert best_combo is not None
    selected_layers = {bid: best_combo[idx] for idx, bid in enumerate(body_ids)}

    # 3. Baseline final layers ("latent" if present, otherwise each body's last listed layer).
    baseline_final_layers = {
        bid: ("latent" if "latent" in layer_names_by_body[bid] else layer_names_by_body[bid][-1])
        for bid in body_ids
    }
    baseline_scores = [
        pair_cache[(id_a, id_b)][(baseline_final_layers[id_a], baseline_final_layers[id_b])]
        for id_a, id_b in pair_keys
    ]
    baseline_mean = float(np.mean(baseline_scores))
    alignment_gain = float(best_mean - baseline_mean)

    # 4. Unsupervised reliability weights from selected-layer pairwise calibrated alignments.
    reliability_weights = _compute_reliability_weights(body_ids, best_pairwise)

    return LayerSelectionResult(
        selected_layers=selected_layers,
        mean_calibrated_alignment=float(best_mean),
        pairwise_scores=best_pairwise,
        baseline_final_layers=baseline_final_layers,
        baseline_mean_calibrated_alignment=baseline_mean,
        alignment_gain=alignment_gain,
        body_reliability_weights=reliability_weights,
    )
