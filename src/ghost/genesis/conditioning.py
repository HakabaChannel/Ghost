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
from collections import deque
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
    include_geodesic_features: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_eigs", _validate_positive_int(self.n_eigs, "n_eigs"))
        for flag_name in (
            "include_lcc_spectrum",
            "include_all_nonzero_spectrum",
            "include_multicomponent_topology",
            "include_anchor_relative_features",
            "include_geodesic_features",
        ):
            flag_val = getattr(self, flag_name)
            if not isinstance(flag_val, bool):
                raise ValueError(f"{flag_name} must be a bool (got {flag_val!r}).")
        object.__setattr__(self, "eps", _validate_positive_float(self.eps, "eps"))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "n_eigs": self.n_eigs,
            "include_lcc_spectrum": self.include_lcc_spectrum,
            "eps": self.eps,
            "include_all_nonzero_spectrum": self.include_all_nonzero_spectrum,
            "include_multicomponent_topology": self.include_multicomponent_topology,
            "include_anchor_relative_features": self.include_anchor_relative_features,
        }
        if self.include_geodesic_features:
            payload["include_geodesic_features"] = True
        return payload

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
            include_geodesic_features=payload.get("include_geodesic_features", False),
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

    if cfg.include_geodesic_features:
        parts.append(extract_ghost_geodesic_vector(ghost_graph).astype(np.float64))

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
        if not self.is_fitted or self._mean is None:
            raise RuntimeError("GhostConditioner has not been fitted yet.")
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
        if not self.is_fitted or self._mean is None or self._std is None:
            raise RuntimeError("GhostConditioner must be fitted before calling transform().")
        raw = extract_ghost_condition_vector(graph, self._config)
        out = ((raw - self._mean) / self._std).astype(np.float32)
        if not bool(np.all(np.isfinite(out))):
            raise ValueError("Standardized Ghost condition vector contains non-finite values.")
        return out

    def transform_batch(self, graphs: Sequence[GhostGraph]) -> np.ndarray:
        """Transform a sequence of ``GhostGraph``s into a 2D ``(N, C)`` ``float32`` matrix."""
        if not self.is_fitted or self._mean is None or self._std is None:
            raise RuntimeError(
                "GhostConditioner must be fitted before calling transform_batch()."
            )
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


def ghost_condition_feature_names(
    config: GhostConditionConfig | None = None,
    *,
    include_calibration: bool = True,
    include_edge_weights: bool = True,
) -> tuple[str, ...]:
    """Return ordered feature names strictly aligned with ``extract_ghost_condition_vector``."""
    cfg = GhostConditionConfig() if config is None else config
    if not isinstance(cfg, GhostConditionConfig):
        raise ValueError("config must be a GhostConditionConfig instance or None.")
    if not isinstance(include_calibration, bool):
        raise ValueError(f"include_calibration must be a bool (got {include_calibration!r}).")
    if not isinstance(include_edge_weights, bool):
        raise ValueError(f"include_edge_weights must be a bool (got {include_edge_weights!r}).")

    names: list[str] = [f"lap_eig_{i}" for i in range(cfg.n_eigs)]

    if cfg.include_lcc_spectrum:
        names.extend(f"lcc_nz_eig_{i}" for i in range(cfg.n_eigs))
        names.append("lcc_fiedler")

    if cfg.include_all_nonzero_spectrum:
        names.extend(f"all_nz_eig_{i}" for i in range(cfg.n_eigs))

    names.extend(
        [
            "density",
            "mean_clustering_coeff",
            "largest_component_ratio",
            "component_count_ratio",
        ]
    )

    if cfg.include_multicomponent_topology:
        names.extend(f"heat_kernel_t_{t:g}" for t in HEAT_KERNEL_TIMES)
        names.extend(
            [
                "comp_size_q25",
                "comp_size_q50",
                "comp_size_q75",
                "comp_size_q90",
                "comp_size_entropy",
                "isolated_node_ratio",
                "transitivity",
                "degree_assortativity",
                "cycle_rank_ratio",
                "triangle_edge_ratio",
            ]
        )

    names.extend(["deg_mean", "deg_std", "deg_q25", "deg_q50", "deg_q75", "deg_q90"])
    if include_edge_weights:
        names.extend(["ew_mean", "ew_std", "ew_q25", "ew_q50", "ew_q75", "ew_q90"])

    if cfg.include_anchor_relative_features:
        names.extend(
            [
                "rw_p2_mean",
                "rw_p2_std",
                "rw_p3_mean",
                "rw_p3_std",
                "rw_p4_mean",
                "rw_p4_std",
                "rel_deg_ratio_mean",
                "rel_deg_ratio_std",
                "rel_deg_ratio_q25",
                "rel_deg_ratio_q50",
                "rel_deg_ratio_q75",
                "hop2_expansion_mean",
                "hop2_expansion_std",
                "hop2_expansion_q25",
                "hop2_expansion_q50",
                "hop2_expansion_q75",
            ]
        )

    if cfg.include_geodesic_features:
        names.extend(ghost_geodesic_feature_names())

    if include_calibration:
        names.extend(
            [
                "calibrated_alignment_score",
                "null_baseline_mean",
                "null_baseline_std",
            ]
        )

    return tuple(names)


def _edge_weight_slice_bounds(cfg: GhostConditionConfig) -> tuple[int, int]:
    """Return exact ``(start, stop)`` slice indices of the 6 ``ew_*`` features in ``extract_ghost_condition_vector``."""
    offset = cfg.n_eigs
    if cfg.include_lcc_spectrum:
        offset += cfg.n_eigs + 1
    if cfg.include_all_nonzero_spectrum:
        offset += cfg.n_eigs
    offset += 4  # density, mean_clustering_coeff, largest_component_ratio, component_count_ratio
    if cfg.include_multicomponent_topology:
        offset += len(HEAT_KERNEL_TIMES) + 4 + 6
    offset += 2 + len(_QUANTILES)  # deg_mean, deg_std, deg_q*
    ew_len = 2 + len(_QUANTILES)  # ew_mean, ew_std, ew_q*
    return offset, offset + ew_len


def extract_ghost_topology_vector(
    ghost_graph: GhostGraph,
    config: GhostConditionConfig | None = None,
    *,
    include_edge_weights: bool = True,
) -> np.ndarray:
    """Extract pure topology features from ``GhostGraph``, excluding the trailing 3 calibration dims.

    When ``include_edge_weights=False``, the 6 edge-weight statistics (``ew_*``) are also
    omitted so the output depends strictly on the binary undirected topology.
    """
    if not isinstance(include_edge_weights, bool):
        raise ValueError(f"include_edge_weights must be a bool (got {include_edge_weights!r}).")
    cfg = GhostConditionConfig() if config is None else config
    full_vec = extract_ghost_condition_vector(ghost_graph, cfg)
    topo_vec = full_vec[:-3]
    if include_edge_weights:
        out = np.array(topo_vec, dtype=np.float32, copy=True)
    else:
        ew_start, ew_stop = _edge_weight_slice_bounds(cfg)
        out = np.concatenate([topo_vec[:ew_start], topo_vec[ew_stop:]], axis=0).astype(
            np.float32, copy=True
        )
    expected_len = len(
        ghost_condition_feature_names(
            cfg, include_calibration=False, include_edge_weights=include_edge_weights
        )
    )
    if int(out.shape[0]) != expected_len:
        raise RuntimeError(
            f"Topology vector length ({out.shape[0]}) does not match feature name count ({expected_len})."
        )
    return out


_GEODESIC_FEATURE_NAMES: tuple[str, ...] = (
    "geo_diam_norm",
    "geo_mean_norm",
    "geo_std_norm",
    "geo_q50_norm",
    "geo_q90_norm",
    "geo_diam_mean_ratio",
    "geo_dist_skewness",
    "geo_far_pair_ratio",
    "geo_rad_diam_ratio",
    "geo_ecc_mean_ratio",
    "geo_ecc_std_ratio",
    "geo_ball_r2_r1",
    "geo_ball_r3_r2",
    "geo_eff_dim_1_3",
    "geo_gromov_center_mean",
)


def ghost_geodesic_feature_names() -> tuple[str, ...]:
    """Return ordered feature names for ``extract_ghost_geodesic_vector`` (15 dims)."""
    return _GEODESIC_FEATURE_NAMES


def _compute_component_geodesic_features(local_adj: list[list[int]]) -> np.ndarray:
    """Compute the 15D deterministic global geodesic feature vector for one connected component (m >= 2)."""
    m_c = len(local_adj)
    dist_int = np.full((m_c, m_c), -1, dtype=np.int32)
    for src in range(m_c):
        row = dist_int[src]
        row[src] = 0
        q: deque[int] = deque([src])
        while q:
            u = q.popleft()
            next_d = int(row[u]) + 1
            for v in local_adj[u]:
                if row[v] < 0:
                    row[v] = next_d
                    q.append(v)

    dist = dist_int.astype(np.float64)
    log_m = math.log(float(m_c))
    iu = np.triu_indices(m_c, k=1)
    pair_d = dist[iu]

    diam = float(np.max(pair_d))
    mean_d = float(np.mean(pair_d))
    std_d = float(np.std(pair_d, ddof=0))
    q50_d = float(np.percentile(pair_d, 50.0))
    q90_d = float(np.percentile(pair_d, 90.0))

    geo_diam_norm = diam / log_m
    geo_mean_norm = mean_d / log_m
    geo_std_norm = std_d / log_m
    geo_q50_norm = q50_d / log_m
    geo_q90_norm = q90_d / log_m
    geo_diam_mean_ratio = diam / max(mean_d, 1.0)
    if std_d > 1e-12:
        geo_dist_skewness = float(np.mean(((pair_d - mean_d) / std_d) ** 3))
    else:
        geo_dist_skewness = 0.0
    geo_far_pair_ratio = float(np.mean(pair_d >= 0.75 * diam))

    ecc_int = np.max(dist_int, axis=1)
    ecc = ecc_int.astype(np.float64)
    rad_int = int(np.min(ecc_int))
    denom_diam = max(diam, 1.0)
    geo_rad_diam_ratio = float(rad_int) / denom_diam
    geo_ecc_mean_ratio = float(np.mean(ecc)) / denom_diam
    geo_ecc_std_ratio = float(np.std(ecc, ddof=0)) / denom_diam

    b1 = float(np.mean(np.sum(dist_int <= 1, axis=1)))
    b2 = float(np.mean(np.sum(dist_int <= 2, axis=1)))
    b3 = float(np.mean(np.sum(dist_int <= 3, axis=1)))
    geo_ball_r2_r1 = b2 / max(b1, 1.0)
    geo_ball_r3_r2 = b3 / max(b2, 1.0)
    geo_eff_dim_1_3 = math.log(max(b3, 1.0) / max(b1, 1.0)) / math.log(3.0)

    center_mask = ecc_int == rad_int
    d_c = np.mean(dist[center_mask, :], axis=0)
    g_f32 = (0.5 * (d_c[:, None] + d_c[None, :] - dist)).astype(np.float32)

    chunk = 32
    h_sum = 0.0
    for start in range(0, m_c, chunk):
        end = min(start + chunk, m_c)
        g_chunk = g_f32[start:end]  # (C, m_c)
        min_xy_yz = np.minimum(g_chunk[:, :, None], g_f32[None, :, :])
        max_over_y = np.max(min_xy_yz, axis=1)
        dev = np.maximum(np.float32(0.0), max_over_y - g_chunk)
        h_sum += float(np.sum(dev, dtype=np.float64))
    geo_gromov_center_mean = (h_sum / float(m_c * m_c)) / denom_diam

    return np.array(
        [
            geo_diam_norm,
            geo_mean_norm,
            geo_std_norm,
            geo_q50_norm,
            geo_q90_norm,
            geo_diam_mean_ratio,
            geo_dist_skewness,
            geo_far_pair_ratio,
            geo_rad_diam_ratio,
            geo_ecc_mean_ratio,
            geo_ecc_std_ratio,
            geo_ball_r2_r1,
            geo_ball_r3_r2,
            geo_eff_dim_1_3,
            geo_gromov_center_mean,
        ],
        dtype=np.float64,
    )


def extract_ghost_geodesic_vector(ghost_graph: GhostGraph) -> np.ndarray:
    """Extract deterministic, strictly node-permutation-invariant 15D global geodesic features.

    Operates on the undirected simple binary graph of ``ghost_graph`` (ignoring edge weights,
    self-loops, duplicate edges, ``world_id``, ``anchor_ids``, and ``source_ids``). When multiple
    connected components tie for the maximum size, features are averaged across all tied maximal
    components to guarantee exact node-permutation invariance.
    """
    if not isinstance(ghost_graph, GhostGraph):
        raise ValueError("ghost_graph must be a GhostGraph instance.")

    n_nodes = ghost_graph.n_anchors
    if n_nodes <= 1:
        return np.zeros(len(_GEODESIC_FEATURE_NAMES), dtype=np.float32)

    adj_sets: list[set[int]] = [set() for _ in range(n_nodes)]
    for u_raw, v_raw in ghost_graph.adjacency_indices:
        u, v = int(u_raw), int(v_raw)
        if u == v:
            continue
        adj_sets[u].add(v)
        adj_sets[v].add(u)
    adj_list = [sorted(s) for s in adj_sets]

    visited = [False] * n_nodes
    components: list[list[int]] = []
    for start in range(n_nodes):
        if visited[start]:
            continue
        visited[start] = True
        comp: list[int] = []
        q: deque[int] = deque([start])
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj_list[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        components.append(comp)

    max_reach = max((len(c) for c in components), default=0)
    if max_reach <= 1:
        return np.zeros(len(_GEODESIC_FEATURE_NAMES), dtype=np.float32)

    max_components = [c for c in components if len(c) == max_reach]
    comp_vecs: list[np.ndarray] = []
    for comp in max_components:
        node_to_local = {node: idx for idx, node in enumerate(comp)}
        local_adj = [[node_to_local[v] for v in adj_list[node]] for node in comp]
        comp_vecs.append(_compute_component_geodesic_features(local_adj))

    vec = np.mean(np.stack(comp_vecs, axis=0), axis=0).astype(np.float32)
    if not bool(np.all(np.isfinite(vec))):
        raise ValueError("Extracted Ghost geodesic vector contains non-finite values.")
    return vec
