"""Consensus Ghost graph extraction across multiple LocalCharts.

Builds a null-calibrated consensus ``GhostGraph`` retaining only edges agreed upon
by at least ``min_agreement`` fraction of participating bodies. When zero edges
meet the consensus threshold, returns ``ghost=None`` without fabricating dummy
edges or violating the frozen ``GhostGraph`` ``E >= 1`` contract.

This module MUST remain strictly independent of ``ghost.worlds``, ``ghost.bodies``,
``ghost.eval``, ``ghost.viz``, ``ghost.genesis``, and third-party ML/SciPy frameworks.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from ghost.core.knn import chart_to_adjacency_mask
from ghost.core.null_calibration import CalibrationResult, calibrate_pair
from ghost.core.types import GhostGraph, LocalChart, assert_anchor_alignment


@dataclass(frozen=True)
class ConsensusResult:
    """Frozen output of multi-body consensus Ghost extraction."""

    ghost: GhostGraph | None
    pairwise_calibrations: Mapping[tuple[str, str], CalibrationResult]
    mean_calibrated_alignment: float
    edge_agreement_ratios: np.ndarray

    def __post_init__(self) -> None:
        if self.ghost is not None and not isinstance(self.ghost, GhostGraph):
            raise ValueError("ghost must be a GhostGraph instance or None.")

        if not isinstance(self.pairwise_calibrations, Mapping) or len(
            self.pairwise_calibrations
        ) == 0:
            raise ValueError(
                "pairwise_calibrations must be a non-empty mapping of (source_a, source_b) -> CalibrationResult."
            )
        copied_pairs: dict[tuple[str, str], CalibrationResult] = {}
        for pair_key, calib in self.pairwise_calibrations.items():
            if (
                not isinstance(pair_key, tuple)
                or len(pair_key) != 2
                or not isinstance(pair_key[0], str)
                or not isinstance(pair_key[1], str)
            ):
                raise ValueError(
                    f"pairwise_calibrations key must be a (str, str) tuple (got {pair_key!r})."
                )
            if not isinstance(calib, CalibrationResult):
                raise ValueError(
                    f"pairwise_calibrations[{pair_key!r}] must be a CalibrationResult."
                )
            copied_pairs[pair_key] = calib
        object.__setattr__(
            self, "pairwise_calibrations", MappingProxyType(copied_pairs)
        )

        if isinstance(self.mean_calibrated_alignment, bool) or not isinstance(
            self.mean_calibrated_alignment, (int, float, np.integer, np.floating)
        ):
            raise ValueError("mean_calibrated_alignment must be a finite float.")
        mean_val = float(self.mean_calibrated_alignment)
        if not math.isfinite(mean_val):
            raise ValueError(
                f"mean_calibrated_alignment must be finite (got {self.mean_calibrated_alignment!r})."
            )
        object.__setattr__(self, "mean_calibrated_alignment", mean_val)

        if not isinstance(self.edge_agreement_ratios, np.ndarray):
            raise ValueError("edge_agreement_ratios must be a numpy.ndarray.")
        if self.edge_agreement_ratios.ndim != 1:
            raise ValueError("edge_agreement_ratios must be 1-dimensional.")
        if not bool(np.all(np.isfinite(self.edge_agreement_ratios))):
            raise ValueError("edge_agreement_ratios must contain only finite values.")
        if self.ghost is None:
            if self.edge_agreement_ratios.shape[0] != 0:
                raise ValueError(
                    "edge_agreement_ratios must be empty when ghost is None."
                )
        else:
            if self.edge_agreement_ratios.shape[0] != self.ghost.n_edges:
                raise ValueError(
                    "edge_agreement_ratios length must match ghost.n_edges."
                )
        frozen_ratios = np.array(
            self.edge_agreement_ratios, dtype=np.float64, copy=True
        )
        frozen_ratios.setflags(write=False)
        object.__setattr__(self, "edge_agreement_ratios", frozen_ratios)


def extract_consensus_ghost(
    world_id: str,
    charts: Sequence[LocalChart],
    min_agreement: float = 0.67,
    mutual: bool = True,
    n_permutations: int = 200,
    seed: int = 0,
    mode: str = "jaccard",
) -> ConsensusResult:
    """Extract a null-calibrated consensus ``GhostGraph`` from ``M >= 2`` LocalCharts.

    Parameters
    ----------
    world_id:
        Non-empty identifier of the underlying world.
    charts:
        Sequence of at least two ``LocalChart`` instances with unique
        ``source_id`` values and identical ``anchor_ids``.
    min_agreement:
        Minimum fraction of charts in ``(0.0, 1.0]`` that must agree on an edge
        for it to be included in the consensus graph.
    mutual:
        If ``True``, a chart is counted as supporting edge ``(i, j)`` only when
        both ``(i, j)`` and ``(j, i)`` are active (``weight > 0.0``) in that chart.
        If ``False``, directed support ``(i, j)`` is counted.
    n_permutations:
        Number of anchor permutations for each pairwise calibration.
    seed:
        Base RNG seed for deterministic pairwise calibration.
    mode:
        Overlap mode passed to ``calibrate_pair`` (``"jaccard"`` or ``"recall"``).

    Returns
    -------
    ConsensusResult
        Contains ``ghost=None`` if zero edges meet ``min_agreement``; otherwise a
        valid frozen ``GhostGraph`` whose ``edge_weights`` equal the per-edge
        agreement ratios (strictly positive in ``[min_agreement, 1.0]``).
    """
    if not isinstance(world_id, str) or not world_id.strip():
        raise ValueError("world_id must be a non-empty string.")
    if not isinstance(charts, Sequence) or isinstance(charts, (str, bytes)):
        raise ValueError("charts must be a sequence of LocalChart instances.")
    if len(charts) < 2:
        raise ValueError(
            f"extract_consensus_ghost requires at least 2 charts (got {len(charts)})."
        )
    for idx, ch in enumerate(charts):
        if not isinstance(ch, LocalChart):
            raise ValueError(f"charts[{idx}] must be a LocalChart instance.")

    source_ids = tuple(ch.source_id for ch in charts)
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("charts must have unique source_id values without duplicates.")

    if isinstance(min_agreement, bool) or not isinstance(
        min_agreement, (int, float, np.integer, np.floating)
    ):
        raise ValueError("min_agreement must be a finite float in (0.0, 1.0].")
    min_agree = float(min_agreement)
    if not math.isfinite(min_agree) or min_agree <= 0.0 or min_agree > 1.0:
        raise ValueError(
            f"min_agreement must be in (0.0, 1.0] (got {min_agreement!r})."
        )
    if not isinstance(mutual, bool):
        raise ValueError("mutual must be a boolean.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer.")

    anchor_ids = assert_anchor_alignment(*charts)
    n_anchors = int(anchor_ids.shape[0])
    n_charts = len(charts)

    # Deterministic per-pair seeds derived from base seed.
    seed_rng = np.random.default_rng(int(seed))
    pairwise_calibrations: dict[tuple[str, str], CalibrationResult] = {}
    for i in range(n_charts):
        for j in range(i + 1, n_charts):
            pair_seed = int(seed_rng.integers(0, 2**31 - 1))
            calib = calibrate_pair(
                charts[i],
                charts[j],
                n_permutations=n_permutations,
                seed=pair_seed,
                mode=mode,
            )
            pairwise_calibrations[(source_ids[i], source_ids[j])] = calib

    calibs = list(pairwise_calibrations.values())
    mean_calibrated_alignment = float(
        np.mean([c.calibrated_score for c in calibs])
    )
    mean_null_mean = float(np.mean([c.null_mean for c in calibs]))
    mean_null_std = float(np.mean([c.null_std for c in calibs]))

    agreement_counts = np.zeros((n_anchors, n_anchors), dtype=np.int64)
    for ch in charts:
        mask = chart_to_adjacency_mask(ch, min_weight=0.0)
        if mutual:
            mask = mask & mask.T
        agreement_counts += mask.astype(np.int64)

    np.fill_diagonal(agreement_counts, 0)
    agreement_ratios = agreement_counts.astype(np.float64) / float(n_charts)

    keep = agreement_ratios >= min_agree
    src_idx, dst_idx = np.nonzero(keep)

    if src_idx.size == 0:
        return ConsensusResult(
            ghost=None,
            pairwise_calibrations=pairwise_calibrations,
            mean_calibrated_alignment=mean_calibrated_alignment,
            edge_agreement_ratios=np.empty((0,), dtype=np.float64),
        )

    adjacency_indices = np.column_stack((src_idx, dst_idx)).astype(np.int64)
    edge_ratios = agreement_ratios[src_idx, dst_idx].astype(np.float64)

    ghost = GhostGraph(
        world_id=world_id,
        anchor_ids=anchor_ids,
        source_ids=source_ids,
        adjacency_indices=adjacency_indices,
        edge_weights=edge_ratios,
        null_baseline_mean=mean_null_mean,
        null_baseline_std=mean_null_std,
        calibrated_alignment_score=mean_calibrated_alignment,
    )

    return ConsensusResult(
        ghost=ghost,
        pairwise_calibrations=pairwise_calibrations,
        mean_calibrated_alignment=mean_calibrated_alignment,
        edge_agreement_ratios=edge_ratios,
    )
