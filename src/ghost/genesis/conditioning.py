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
from ghost.eval.metrics import HEAT_KERNEL_TIMES, compute_ghost_fingerprint

_QUANTILES: tuple[float, ...] = (25.0, 50.0, 75.0, 90.0)
_ANCHOR_QUANTILES: tuple[float, ...] = (25.0, 50.0, 75.0)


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
    include_all_nonzero_spectrum: bool = True
    include_multicomponent_topology: bool = True
    include_anchor_relative_features: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_eigs", _validate_positive_int(self.n_eigs, "n_eigs"))
        for flag_name in (
            "include_lcc_spectrum",
            "include_all_nonzero_spectrum",
            "include_multicomponent_topology",
            "include_anchor_relative_features",
        ):
            flag_val = getattr(self, flag_name)
            if not isinstance(flag_val, bool):
                raise ValueError(f"{flag_name} must be a bool (got {flag_val!r}).")
        object.__setattr__(self, "eps", _validate_positive_float(self.eps, "eps"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_eigs": self.n_eigs,
            "include_lcc_spectrum": self.include_lcc_spectrum,
            "eps": self.eps,
            "include_all_nonzero_spectrum": self.include_all_nonzero_spectrum,
            "include_multicomponent_topology": self.include_multicomponent_topology,
            "include_anchor_relative_features": self.include_anchor_relative_features,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> GhostConditionConfig:
        if not isinstance(payload, Mapping):
            raise ValueError("GhostConditionConfig payload must be a mapping.")
        return cls(
            n_eigs=payload.get("n_eigs", 8),
            include_lcc_spectrum=payload.get("include_lcc_spectrum", True),
            eps=payload.get("eps", 1e-6),
            # Backward compatibility: pre-U1 checkpoints lack these keys and were trained without them.
            include_all_nonzero_spectrum=payload.get("include_all_nonzero_spectrum", False),
            include_multicomponent_topology=payload.get("include_multicomponent_topology", False),
            include_anchor_relative_features=payload.get("include_anchor_relative_features", False),
        )


def _pad_spectrum(values: tuple[float, ...], target_len: int) -> np.ndarray:
    out = np.zeros(target_len, dtype=np.float64)
    k = min(len(values), target_len)
    if k > 0:
        out[:k] = np.asarray(values[:k], dtype=np.float64)
    return out


def _undirected_binary_adjacency(ghost_graph: GhostGraph) -> np.ndarray:
    """Build symmetric binary adjacency matrix without self-loops."""
    n_nodes = ghost_graph.n_anchors
    adj_bin = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for u_raw, v_raw in ghost_graph.adjacency_indices:
        u, v = int(u_raw), int(v_raw)
        if u == v:
            continue
        adj_bin[u, v] = 1.0
        adj_bin[v, u] = 1.0
    return adj_bin


def _summarize_anchor_profile(values: np.ndarray) -> np.ndarray:
    """Return ``[mean, std, q25, q50, q75]`` for a 1D array (zeros when empty)."""
    if values.size == 0:
        return np.zeros(5, dtype=np.float64)
    mean_v = float(np.mean(values))
    std_v = float(np.std(values, ddof=0))
    q_v = np.percentile(values, _ANCHOR_QUANTILES).astype(np.float64)
    return np.array([mean_v, std_v, q_v[0], q_v[1], q_v[2]], dtype=np.float64)


def _extract_anchor_relative_features(adj_bin: np.ndarray) -> np.ndarray:
    """Compute node-permutation-invariant local & multi-hop anchor-relative topology features (16 dims)."""
    n_nodes = adj_bin.shape[0]
    if n_nodes == 0:
        return np.zeros(16, dtype=np.float64)

    degrees = np.sum(adj_bin, axis=1)
    active = degrees > 0.0

    # (a) Random-walk self-return probabilities diag(P^k) for k in {2, 3, 4} (6 dims).
    p_mat = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    if bool(np.any(active)):
        p_mat[active] = adj_bin[active] / degrees[active, None]
    isolated = ~active
    if bool(np.any(isolated)):
        p_mat[isolated, isolated] = 1.0

    p2 = p_mat @ p_mat
    p3 = p2 @ p_mat
    p4 = p3 @ p_mat
    rw_stats: list[float] = []
    for pk in (p2, p3, p4):
        diag_k = np.clip(np.diag(pk), 0.0, 1.0)
        rw_stats.append(float(np.mean(diag_k)))
        rw_stats.append(float(np.std(diag_k, ddof=0)))
    rw_arr = np.asarray(rw_stats, dtype=np.float64)

    if not bool(np.any(active)):
        zeros5 = np.zeros(5, dtype=np.float64)
        return np.concatenate([rw_arr, zeros5, zeros5], axis=0)

    active_deg = degrees[active]

    # (b) Anchor relative neighbor degree ratio: d_i / mean_{j in N(i)} d_j (5 dims).
    nb_deg_sum = adj_bin[active] @ degrees
    nb_deg_mean = nb_deg_sum / active_deg
    rel_deg_ratio = active_deg / nb_deg_mean
    deg_ratio_stats = _summarize_anchor_profile(rel_deg_ratio)

    # (c) Anchor 2-hop neighborhood expansion ratio: |N_{<=2}(i)| / |N_1(i)| (5 dims).
    a2_bin = adj_bin @ adj_bin
    two_hop = (adj_bin > 0.5) | (a2_bin > 0.5)
    np.fill_diagonal(two_hop, False)
    two_hop_counts = np.sum(two_hop[active], axis=1).astype(np.float64)
    hop2_expansion = two_hop_counts / active_deg
    hop2_stats = _summarize_anchor_profile(hop2_expansion)

    return np.concatenate([rw_arr, deg_ratio_stats, hop2_stats], axis=0)


def extract_ghost_condition_vector(
    ghost_graph: GhostGraph,
    config: GhostConditionConfig | None = None,
) -> np.ndarray:
    """Extract a fixed-length, node-permutation-invariant ``float32`` vector from ``GhostGraph``.

    Features (all strictly independent of ``world_id``, ``anchor_ids``, and ``source_ids``):
    1. Normalized Laplacian spectrum (first ``n_eigs`` eigenvalues, zero-padded if shorter).
    2. Optional LCC non-zero Laplacian spectrum (first ``n_eigs`` eigenvalues) + Fiedler value.
    3. Optional full-graph non-zero Laplacian spectrum (first ``n_eigs`` eigenvalues).
    4. Global topology scalars: density, mean clustering coefficient, largest component ratio,
       normalized component count ratio.
    5. Optional multicomponent & higher-order topology features: heat-kernel trace (5),
       component-size quantiles (4), component-size entropy, isolated-node ratio, transitivity,
       degree assortativity, cycle-rank ratio, and triangle-edge ratio.
    6. Degree distribution: mean, std, and quantiles (25/50/75/90%).
    7. Edge-weight distribution: mean, std, and quantiles (25/50/75/90%).
    8. Optional anchor-relative local & multi-hop topology features (16 dims):
       random-walk return probabilities (P^2, P^3, P^4 mean/std), relative neighbor degree ratio,
       and 2-hop neighborhood expansion ratio.
    9. Null-calibration scores: ``calibrated_alignment_score``, ``null_baseline_mean``,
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

    if cfg.include_all_nonzero_spectrum:
        all_nz_spec = _pad_spectrum(fp.all_nonzero_laplacian_spectrum, cfg.n_eigs)
        parts.append(all_nz_spec)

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

    if cfg.include_multicomponent_topology:
        parts.append(_pad_spectrum(fp.heat_kernel_trace, len(HEAT_KERNEL_TIMES)))
        parts.append(_pad_spectrum(fp.component_size_quantiles, 4))
        parts.append(
            np.array(
                [
                    fp.component_size_entropy,
                    fp.isolated_node_ratio,
                    fp.transitivity,
                    fp.degree_assortativity,
                    fp.cycle_rank_ratio,
                    fp.triangle_edge_ratio,
                ],
                dtype=np.float64,
            )
        )

    adj_bin = _undirected_binary_adjacency(ghost_graph)
    degrees = np.sum(adj_bin, axis=1)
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

    if cfg.include_anchor_relative_features:
        parts.append(_extract_anchor_relative_features(adj_bin))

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
