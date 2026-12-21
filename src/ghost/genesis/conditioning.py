"""Domain-agnostic, node-permutation-invariant GhostGraph conditioning (M7C-1, R7C1-1).

Extracts a fixed-length finite ``float32`` feature vector purely from the
topological, spectral, edge-weight, and null-calibration statistics of a
``GhostGraph``.

Invariants
----------
- Strictly independent of ``world_id``, ``anchor_ids``, and ``source_ids``.
- Invariant under arbitrary node-index permutations of isomorphic graphs.
- ZERO imports from ``ghost.worlds`` or ``scipy``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ghost.core.types import GhostGraph
from ghost.eval.metrics import compute_ghost_fingerprint

_QUANTILES: tuple[float, ...] = (25.0, 50.0, 75.0, 90.0)


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer (got {value!r}).")
    ival = int(value)
    if ival <= 0:
        raise ValueError(f"{name} must be > 0 (got {ival}).")
    return ival


def _validate_positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a positive finite float (got {value!r}).")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and > 0 (got {value!r}).")
    return fval


@dataclass(frozen=True)
class GhostConditionConfig:
    """Frozen configuration for ``GhostGraph`` structural feature extraction."""

    n_eigs: int = 8
    include_lcc_spectrum: bool = True
    eps: float = 1e-6

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_eigs", _validate_positive_int(self.n_eigs, "n_eigs"))
        if not isinstance(self.include_lcc_spectrum, bool):
            raise ValueError(
                f"include_lcc_spectrum must be a bool (got {self.include_lcc_spectrum!r})."
            )
        object.__setattr__(self, "eps", _validate_positive_float(self.eps, "eps"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_eigs": self.n_eigs,
            "include_lcc_spectrum": self.include_lcc_spectrum,
            "eps": self.eps,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> GhostConditionConfig:
        if not isinstance(payload, Mapping):
            raise ValueError("GhostConditionConfig payload must be a mapping.")
        return cls(
            n_eigs=int(payload.get("n_eigs", 8)),
            include_lcc_spectrum=bool(payload.get("include_lcc_spectrum", True)),
            eps=float(payload.get("eps", 1e-6)),
        )


def _pad_spectrum(values: tuple[float, ...], target_len: int) -> np.ndarray:
    out = np.zeros(target_len, dtype=np.float64)
    k = min(len(values), target_len)
    if k > 0:
        out[:k] = np.asarray(values[:k], dtype=np.float64)
    return out


def _undirected_degrees(ghost_graph: GhostGraph) -> np.ndarray:
    """Compute undirected simple-graph node degrees from ``ghost_graph``."""
    n_nodes = ghost_graph.n_anchors
    adj_bin = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    adj = ghost_graph.adjacency_indices
    u = adj[:, 0]
    v = adj[:, 1]
    mask = u != v
    u_valid = u[mask]
    v_valid = v[mask]
    adj_bin[u_valid, v_valid] = 1.0
    adj_bin[v_valid, u_valid] = 1.0
    return np.sum(adj_bin, axis=1)


def extract_ghost_condition_vector(
    ghost_graph: GhostGraph,
    config: GhostConditionConfig | None = None,
) -> np.ndarray:
    """Extract a fixed-length, node-permutation-invariant ``float32`` vector from ``GhostGraph``.

    Features (all strictly independent of ``world_id``, ``anchor_ids``, and ``source_ids``):
    1. Normalized Laplacian spectrum (first ``n_eigs`` eigenvalues, zero-padded if shorter).
    2. Optional LCC non-zero Laplacian spectrum (first ``n_eigs`` eigenvalues) + Fiedler value.
    3. Global topology scalars: density, mean clustering coefficient, largest component ratio,
       normalized component count ratio.
    4. Degree distribution: mean, std, and quantiles (25/50/75/90%).
    5. Edge-weight distribution: mean, std, and quantiles (25/50/75/90%).
    6. Null-calibration scores: ``calibrated_alignment_score``, ``null_baseline_mean``,
       ``null_baseline_std``.
    """
    if not isinstance(ghost_graph, GhostGraph):
        raise ValueError("ghost_graph must be a GhostGraph instance.")
    cfg = GhostConditionConfig() if config is None else config
    if not isinstance(cfg, GhostConditionConfig):
        raise ValueError("config must be a GhostConditionConfig instance or None.")

    fp = compute_ghost_fingerprint(ghost_graph, n_eigenvalues=cfg.n_eigs)

    lap_spec = _pad_spectrum(fp.laplacian_spectrum, cfg.n_eigs)
    parts: list[np.ndarray] = [lap_spec]

    if cfg.include_lcc_spectrum:
        lcc_spec = _pad_spectrum(fp.lcc_nonzero_laplacian_spectrum, cfg.n_eigs)
        parts.append(lcc_spec)
        parts.append(np.array([fp.lcc_fiedler_value], dtype=np.float64))

    comp_ratio = float(fp.n_connected_components) / float(max(fp.n_nodes, 1))
    topo_scalars = np.array(
        [
            fp.density,
            fp.mean_clustering_coeff,
            fp.largest_component_ratio,
            comp_ratio,
        ],
        dtype=np.float64,
    )
    parts.append(topo_scalars)

    degrees = _undirected_degrees(ghost_graph)
    deg_mean = float(np.mean(degrees)) if degrees.size > 0 else 0.0
    deg_std = float(np.std(degrees, ddof=0)) if degrees.size > 0 else 0.0
    deg_q = (
        np.percentile(degrees, _QUANTILES).astype(np.float64)
        if degrees.size > 0
        else np.zeros(len(_QUANTILES), dtype=np.float64)
    )
    parts.append(np.array([deg_mean, deg_std], dtype=np.float64))
    parts.append(deg_q)

    edge_weights = np.asarray(ghost_graph.edge_weights, dtype=np.float64)
    ew_mean = float(np.mean(edge_weights)) if edge_weights.size > 0 else 0.0
    ew_std = float(np.std(edge_weights, ddof=0)) if edge_weights.size > 0 else 0.0
    ew_q = (
        np.percentile(edge_weights, _QUANTILES).astype(np.float64)
        if edge_weights.size > 0
        else np.zeros(len(_QUANTILES), dtype=np.float64)
    )
    parts.append(np.array([ew_mean, ew_std], dtype=np.float64))
    parts.append(ew_q)

    cal_scores = np.array(
        [
            float(ghost_graph.calibrated_alignment_score),
            float(ghost_graph.null_baseline_mean),
            float(ghost_graph.null_baseline_std),
        ],
        dtype=np.float64,
    )
    parts.append(cal_scores)

    vec = np.concatenate(parts, axis=0).astype(np.float32)
    if not bool(np.all(np.isfinite(vec))):
        raise ValueError("Extracted Ghost condition vector contains non-finite values.")
    return vec


class GhostConditioner:
    """Standardizing batch transformer mapping ``GhostGraph`` objects to condition vectors."""

    def __init__(self, config: GhostConditionConfig | None = None) -> None:
        if config is not None and not isinstance(config, GhostConditionConfig):
            raise ValueError("config must be a GhostConditionConfig instance or None.")
        self._config: GhostConditionConfig = (
            GhostConditionConfig() if config is None else config
        )
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    @property
    def config(self) -> GhostConditionConfig:
        return self._config

    @property
    def is_fitted(self) -> bool:
        return self._mean is not None and self._std is not None

    @property
    def feature_dim(self) -> int:
        if not self.is_fitted:
            raise RuntimeError("GhostConditioner has not been fitted yet.")
        assert self._mean is not None
        return int(self._mean.shape[0])

    def _extract_batch(self, graphs: Sequence[GhostGraph]) -> np.ndarray:
        if not isinstance(graphs, Sequence) or len(graphs) == 0:
            raise ValueError("graphs must be a non-empty sequence of GhostGraph instances.")
        rows = [extract_ghost_condition_vector(g, self._config) for g in graphs]
        return np.stack(rows, axis=0).astype(np.float64)

    def fit(self, graphs: Sequence[GhostGraph]) -> GhostConditioner:
        """Fit per-feature standardization statistics across a collection of ``GhostGraph``s."""
        raw = self._extract_batch(graphs)
        mean = np.mean(raw, axis=0)
        std = np.std(raw, axis=0, ddof=0)
        safe_std = np.where(std < self._config.eps, 1.0, std)
        self._mean = mean.astype(np.float32)
        self._std = safe_std.astype(np.float32)
        return self

    def transform(self, graph: GhostGraph) -> np.ndarray:
        """Transform a single ``GhostGraph`` into a standardized 1D ``float32`` vector."""
        if not self.is_fitted:
            raise RuntimeError("GhostConditioner must be fitted before calling transform().")
        assert self._mean is not None and self._std is not None
        raw = extract_ghost_condition_vector(graph, self._config)
        out = ((raw - self._mean) / self._std).astype(np.float32)
        if not bool(np.all(np.isfinite(out))):
            raise ValueError("Standardized Ghost condition vector contains non-finite values.")
        return out

    def transform_batch(self, graphs: Sequence[GhostGraph]) -> np.ndarray:
        """Transform a sequence of ``GhostGraph``s into a 2D ``(N, C)`` ``float32`` matrix."""
        if not self.is_fitted:
            raise RuntimeError(
                "GhostConditioner must be fitted before calling transform_batch()."
            )
        assert self._mean is not None and self._std is not None
        raw = self._extract_batch(graphs).astype(np.float32)
        out = ((raw - self._mean[None, :]) / self._std[None, :]).astype(np.float32)
        if not bool(np.all(np.isfinite(out))):
            raise ValueError("Standardized Ghost condition matrix contains non-finite values.")
        return out

    def fit_transform(self, graphs: Sequence[GhostGraph]) -> np.ndarray:
        """Fit standardization statistics and return standardized ``(N, C)`` ``float32`` vectors."""
        raw = self._extract_batch(graphs)
        mean = np.mean(raw, axis=0)
        std = np.std(raw, axis=0, ddof=0)
        safe_std = np.where(std < self._config.eps, 1.0, std)
        self._mean = mean.astype(np.float32)
        self._std = safe_std.astype(np.float32)
        out = ((raw.astype(np.float32) - self._mean[None, :]) / self._std[None, :]).astype(
            np.float32
        )
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self._config.to_dict(),
            "is_fitted": self.is_fitted,
            "mean": None if self._mean is None else [float(v) for v in self._mean],
            "std": None if self._std is None else [float(v) for v in self._std],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> GhostConditioner:
        if not isinstance(payload, Mapping):
            raise ValueError("GhostConditioner payload must be a mapping.")
        cfg_raw = payload.get("config")
        cfg = (
            GhostConditionConfig.from_dict(cfg_raw)
            if isinstance(cfg_raw, Mapping)
            else GhostConditionConfig()
        )
        cond = cls(config=cfg)
        if payload.get("is_fitted", False):
            mean_raw = payload.get("mean")
            std_raw = payload.get("std")
            if not isinstance(mean_raw, list) or not isinstance(std_raw, list):
                raise ValueError("Fitted GhostConditioner payload must include mean and std lists.")
            mean_arr = np.asarray(mean_raw, dtype=np.float32)
            std_arr = np.asarray(std_raw, dtype=np.float32)
            if mean_arr.ndim != 1 or std_arr.ndim != 1 or mean_arr.shape != std_arr.shape:
                raise ValueError("GhostConditioner mean and std must be 1D arrays of equal length.")
            if not bool(np.all(np.isfinite(mean_arr))) or not bool(np.all(np.isfinite(std_arr))):
                raise ValueError("GhostConditioner mean and std must contain only finite values.")
            if bool(np.any(std_arr <= 0.0)):
                raise ValueError("GhostConditioner std values must be strictly positive.")
            cond._mean = mean_arr
            cond._std = std_arr
        return cond
