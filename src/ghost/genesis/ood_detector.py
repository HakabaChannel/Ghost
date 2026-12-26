"""Two-Axis OOD Fault Detector for GhostGraph topology (R-2 / U-2.5).

Separates GhostGraphs into four quadrants along two orthogonal, domain-agnostic axes:
1. **Axis 1 (Atlas Distance)**: Nearest-k RMS distance in standardized pure-topology
   space relative to a fitted known Atlas, with a data-driven LOO threshold and optional
   zero-drift cluster-independent scaling for incremental Atlas expansion.
2. **Axis 2 (Intrinsic Structural Significance)**: Standardized deviation of the graph's
   rewiring-sensitive topology features from its own degree-preserving Rewired Null
   ensemble, separating genuine unknown frontier worlds from broken noise.

Invariants
----------
- Pure Python standard library + ``numpy`` + ``ghost.core`` + ``ghost.genesis``
  (``conditioning``, ``null_graphs``) ONLY.
- ZERO imports from ``ghost.worlds``, ``scipy``, ``torch``, or ``pickle``.
- ZERO hardcoded domain names or fixed feature dimensions.
- ZERO bare ``assert`` statements (all validation raises explicit exceptions).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ghost.core.types import GhostGraph
from ghost.genesis.conditioning import (
    GhostConditionConfig,
    extract_ghost_geodesic_vector,
    extract_ghost_topology_vector,
    ghost_condition_feature_names,
    ghost_geodesic_feature_names,
)
from ghost.genesis.null_graphs import make_rewired_null_ghost

_TOP_K_DRIVERS: int = 5
_ALLOWED_THRESHOLD_MODES: tuple[str, ...] = (
    "cluster_robust",
    "global_robust",
    "global_legacy",
)
_ALLOWED_BLOCK_AGGREGATIONS: tuple[str, ...] = (
    "max_block",
    "concat_rms",
)
_ALLOWED_SCALING_MODES: tuple[str, ...] = (
    "cluster_independent",
    "global",
)


def _cauchy_effective_z(z_vec: np.ndarray, cauchy_scale: float | None) -> np.ndarray:
    """Return element-wise non-negative effective standardized deviations.

    When ``cauchy_scale is None``, returns ``|z|`` (exact legacy L2 RMS).
    When ``cauchy_scale = s > 0``, returns ``s * sqrt(log1p((z / s)^2))``,
    matching ``|z|`` to second order for ``|z| << s`` while smoothly damping
    quantization spikes via a redescending Cauchy/Lorentzian influence function.
    """
    abs_z = np.abs(z_vec)
    if cauchy_scale is None:
        return abs_z
    s = float(cauchy_scale)
    scaled = abs_z / s
    return s * np.sqrt(np.log1p(scaled * scaled))


def _axis2_robust_rms(z_vec: np.ndarray, cauchy_scale: float | None) -> float:
    """Compute RMS under legacy L2 (``None``) or Cauchy/Lorentzian loss (``s > 0``)."""
    if cauchy_scale is None:
        return float(math.sqrt(float(np.mean(z_vec * z_vec))))
    s = float(cauchy_scale)
    scaled = z_vec / s
    return float(math.sqrt(float(np.mean((s * s) * np.log1p(scaled * scaled)))))


def _compute_robust_threshold(
    loo_dists: np.ndarray,
    *,
    sigma: float,
    max_ratio: float,
    rel_scale_floor: float,
    scale_floor: float,
) -> float:
    """Compute outlier-resistant LOO threshold from median, MAD, and 75th percentile."""
    med = float(np.median(loo_dists))
    mad = float(np.median(np.abs(loo_dists - med)))
    rob_std = max(1.4826 * mad, rel_scale_floor * med, scale_floor)
    q75 = float(np.percentile(loo_dists, 75.0))
    return float(max(med + sigma * rob_std, q75 * max_ratio))


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed.")


def _validate_int_min(value: Any, name: str, *, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {min_value} (got {value!r}).")
    ival = int(value)
    if ival < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {ival}).")
    return ival


def _validate_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    strict_pos: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float (got {value!r}).")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r}).")
    if strict_pos and fval <= 0.0:
        raise ValueError(f"{name} must be > 0.0 (got {fval}).")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {fval}).")
    return fval


def _validate_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string (got {value!r}).")
    return value


def _validate_finite_1d_scores(values: Sequence[float], name: str) -> np.ndarray:
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not isinstance(
        values, (Sequence, np.ndarray)
    ):
        raise ValueError(f"{name} must be a non-empty 1D sequence of finite numbers.")
    if isinstance(values, np.ndarray):
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"{name} must be a non-empty 1D array (got shape {values.shape}).")
        if np.issubdtype(values.dtype, np.bool_):
            raise ValueError(f"{name} must not have boolean dtype.")
        arr = values.astype(np.float64, copy=False)
    else:
        if len(values) == 0:
            raise ValueError(f"{name} must not be empty.")
        parsed: list[float] = []
        for idx, item in enumerate(values):
            parsed.append(_validate_float(item, f"{name}[{idx}]"))
        arr = np.asarray(parsed, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


@dataclass(frozen=True)
class TwoAxisOODConfig:
    """Frozen hyperparameter configuration for ``TwoAxisOODDetector``."""

    k_neighbors: int = 3
    n_null_rewires: int = 25
    rewire_swaps_factor: int = 10
    atlas_threshold_sigma: float = 3.0
    atlas_threshold_max_ratio: float = 1.05
    threshold_mode: str = "cluster_robust"
    rel_scale_floor: float = 0.15
    struct_threshold_z: float = 3.0
    var_eps: float = 1e-5
    scale_floor: float = 1e-3
    seed: int = 0
    include_edge_weights: bool = False
    include_geodesic_block: bool = True
    block_aggregation: str = "max_block"
    scaling_mode: str = "cluster_independent"
    cluster_scale_rel_floor: float = 0.15
    cluster_scale_abs_floor: float = 0.05
    axis2_cauchy_scale: float | None = 1.5
    condition_config: GhostConditionConfig = field(default_factory=GhostConditionConfig)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "k_neighbors", _validate_int_min(self.k_neighbors, "k_neighbors", min_value=1)
        )
        object.__setattr__(
            self,
            "n_null_rewires",
            _validate_int_min(self.n_null_rewires, "n_null_rewires", min_value=3),
        )
        object.__setattr__(
            self,
            "rewire_swaps_factor",
            _validate_int_min(self.rewire_swaps_factor, "rewire_swaps_factor", min_value=1),
        )
        object.__setattr__(
            self,
            "atlas_threshold_sigma",
            _validate_float(self.atlas_threshold_sigma, "atlas_threshold_sigma", min_value=0.0),
        )
        object.__setattr__(
            self,
            "atlas_threshold_max_ratio",
            _validate_float(
                self.atlas_threshold_max_ratio, "atlas_threshold_max_ratio", strict_pos=True
            ),
        )
        if not isinstance(self.threshold_mode, str) or self.threshold_mode not in _ALLOWED_THRESHOLD_MODES:
            raise ValueError(
                f"threshold_mode must be one of {_ALLOWED_THRESHOLD_MODES} (got {self.threshold_mode!r})."
            )
        object.__setattr__(
            self,
            "rel_scale_floor",
            _validate_float(self.rel_scale_floor, "rel_scale_floor", strict_pos=True),
        )
        object.__setattr__(
            self,
            "struct_threshold_z",
            _validate_float(self.struct_threshold_z, "struct_threshold_z", min_value=0.0),
        )
        object.__setattr__(
            self, "var_eps", _validate_float(self.var_eps, "var_eps", strict_pos=True)
        )
        object.__setattr__(
            self, "scale_floor", _validate_float(self.scale_floor, "scale_floor", strict_pos=True)
        )
        object.__setattr__(self, "seed", _validate_int_min(self.seed, "seed", min_value=0))
        if not isinstance(self.include_edge_weights, bool):
            raise ValueError(
                f"include_edge_weights must be a bool (got {self.include_edge_weights!r})."
            )
        if not isinstance(self.include_geodesic_block, bool):
            raise ValueError(
                f"include_geodesic_block must be a bool (got {self.include_geodesic_block!r})."
            )
        if (
            not isinstance(self.block_aggregation, str)
            or self.block_aggregation not in _ALLOWED_BLOCK_AGGREGATIONS
        ):
            raise ValueError(
                f"block_aggregation must be one of {_ALLOWED_BLOCK_AGGREGATIONS} "
                f"(got {self.block_aggregation!r})."
            )
        if (
            not isinstance(self.scaling_mode, str)
            or self.scaling_mode not in _ALLOWED_SCALING_MODES
        ):
            raise ValueError(
                f"scaling_mode must be one of {_ALLOWED_SCALING_MODES} "
                f"(got {self.scaling_mode!r})."
            )
        object.__setattr__(
            self,
            "cluster_scale_rel_floor",
            _validate_float(
                self.cluster_scale_rel_floor, "cluster_scale_rel_floor", min_value=0.0
            ),
        )
        object.__setattr__(
            self,
            "cluster_scale_abs_floor",
            _validate_float(
                self.cluster_scale_abs_floor, "cluster_scale_abs_floor", strict_pos=True
            ),
        )
        if self.axis2_cauchy_scale is not None:
            object.__setattr__(
                self,
                "axis2_cauchy_scale",
                _validate_float(self.axis2_cauchy_scale, "axis2_cauchy_scale", strict_pos=True),
            )
        if not isinstance(self.condition_config, GhostConditionConfig):
            raise ValueError("condition_config must be a GhostConditionConfig instance.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "k_neighbors": self.k_neighbors,
            "n_null_rewires": self.n_null_rewires,
            "rewire_swaps_factor": self.rewire_swaps_factor,
            "atlas_threshold_sigma": self.atlas_threshold_sigma,
            "atlas_threshold_max_ratio": self.atlas_threshold_max_ratio,
            "threshold_mode": self.threshold_mode,
            "rel_scale_floor": self.rel_scale_floor,
            "struct_threshold_z": self.struct_threshold_z,
            "var_eps": self.var_eps,
            "scale_floor": self.scale_floor,
            "seed": self.seed,
            "include_edge_weights": self.include_edge_weights,
            "include_geodesic_block": self.include_geodesic_block,
            "block_aggregation": self.block_aggregation,
            "scaling_mode": self.scaling_mode,
            "cluster_scale_rel_floor": self.cluster_scale_rel_floor,
            "cluster_scale_abs_floor": self.cluster_scale_abs_floor,
            "axis2_cauchy_scale": self.axis2_cauchy_scale,
            "condition_config": self.condition_config.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TwoAxisOODConfig:
        if not isinstance(payload, Mapping):
            raise ValueError("TwoAxisOODConfig payload must be a mapping.")
        cond_raw = payload.get("condition_config")
        cond_cfg = (
            GhostConditionConfig.from_dict(cond_raw)
            if isinstance(cond_raw, Mapping)
            else GhostConditionConfig()
        )
        return cls(
            k_neighbors=payload.get("k_neighbors", 3),
            n_null_rewires=payload.get("n_null_rewires", 25),
            rewire_swaps_factor=payload.get("rewire_swaps_factor", 10),
            atlas_threshold_sigma=payload.get("atlas_threshold_sigma", 3.0),
            atlas_threshold_max_ratio=payload.get("atlas_threshold_max_ratio", 1.05),
            threshold_mode=payload.get("threshold_mode", "cluster_robust"),
            rel_scale_floor=payload.get("rel_scale_floor", 0.15),
            struct_threshold_z=payload.get("struct_threshold_z", 3.0),
            var_eps=payload.get("var_eps", 1e-5),
            scale_floor=payload.get("scale_floor", 1e-3),
            seed=payload.get("seed", 0),
            # Backward compatibility: legacy R2-A / R2-A.2 payloads lacked these keys
            # and used 72D local features with edge weights and no geodesic block.
            include_edge_weights=payload.get("include_edge_weights", True),
            include_geodesic_block=payload.get("include_geodesic_block", False),
            block_aggregation=payload.get("block_aggregation", "concat_rms"),
            # Backward compatibility: legacy pre-U2.5 payloads lacked scaling_mode
            # and used global standardization across the entire Atlas.
            scaling_mode=payload.get("scaling_mode", "global"),
            cluster_scale_rel_floor=payload.get("cluster_scale_rel_floor", 0.15),
            cluster_scale_abs_floor=payload.get("cluster_scale_abs_floor", 0.05),
            # Backward compatibility: legacy payloads lacked axis2_cauchy_scale
            # and used exact L2 RMS (None).
            axis2_cauchy_scale=payload.get("axis2_cauchy_scale", None),
            condition_config=cond_cfg,
        )


@dataclass(frozen=True)
class Axis1OODResult:
    """Frozen Axis 1 (Atlas distance) detection and interpretability report."""

    atlas_nearest_k_rms_dist: float
    atlas_global_rms_norm: float
    atlas_threshold: float
    atlas_ood_ratio: float
    is_ood_atlas: bool
    per_cluster_min_dist: Mapping[str, float]
    per_cluster_nearest_k_dist: Mapping[str, float]
    per_cluster_ood_ratio: Mapping[str, float]
    closest_cluster: str | None
    top_atlas_drivers: tuple[tuple[str, float], ...]
    local_block_ood_ratio: float
    geodesic_block_ood_ratio: float | None
    dominant_atlas_block: str
    axis1_latency_ms: float = 0.0

    def __post_init__(self) -> None:
        for attr in (
            "per_cluster_min_dist",
            "per_cluster_nearest_k_dist",
            "per_cluster_ood_ratio",
        ):
            val = getattr(self, attr)
            if not isinstance(val, MappingProxyType):
                copied = {str(k): float(v) for k, v in val.items()}
                object.__setattr__(self, attr, MappingProxyType(copied))

    def to_dict(self, *, include_timing: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "atlas_nearest_k_rms_dist": float(self.atlas_nearest_k_rms_dist),
            "atlas_global_rms_norm": float(self.atlas_global_rms_norm),
            "atlas_threshold": float(self.atlas_threshold),
            "atlas_ood_ratio": float(self.atlas_ood_ratio),
            "is_ood_atlas": bool(self.is_ood_atlas),
            "local_block_ood_ratio": float(self.local_block_ood_ratio),
            "geodesic_block_ood_ratio": None
            if self.geodesic_block_ood_ratio is None
            else float(self.geodesic_block_ood_ratio),
            "dominant_atlas_block": str(self.dominant_atlas_block),
            "per_cluster_min_dist": {k: float(v) for k, v in self.per_cluster_min_dist.items()},
            "per_cluster_nearest_k_dist": {
                k: float(v) for k, v in self.per_cluster_nearest_k_dist.items()
            },
            "per_cluster_ood_ratio": {k: float(v) for k, v in self.per_cluster_ood_ratio.items()},
            "closest_cluster": self.closest_cluster,
            "top_atlas_drivers": [[name, float(val)] for name, val in self.top_atlas_drivers],
        }
        if include_timing:
            payload["axis1_latency_ms"] = float(self.axis1_latency_ms)
        return payload


@dataclass(frozen=True)
class Axis2StructResult:
    """Frozen Axis 2 (Intrinsic Structural Significance vs Rewired Null) report."""

    struct_null_rms_dist: float
    struct_null_loo_mean: float
    struct_null_loo_std: float
    struct_z_score: float
    struct_empirical_p: float
    n_active_topo_dims: int
    struct_threshold: float
    is_structured: bool
    top_struct_drivers: tuple[tuple[str, float], ...]
    axis2_latency_ms: float = 0.0

    def to_dict(self, *, include_timing: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "struct_null_rms_dist": float(self.struct_null_rms_dist),
            "struct_null_loo_mean": float(self.struct_null_loo_mean),
            "struct_null_loo_std": float(self.struct_null_loo_std),
            "struct_z_score": float(self.struct_z_score),
            "struct_empirical_p": float(self.struct_empirical_p),
            "n_active_topo_dims": int(self.n_active_topo_dims),
            "struct_threshold": float(self.struct_threshold),
            "is_structured": bool(self.is_structured),
            "top_struct_drivers": [[name, float(val)] for name, val in self.top_struct_drivers],
        }
        if include_timing:
            payload["axis2_latency_ms"] = float(self.axis2_latency_ms)
        return payload


@dataclass(frozen=True)
class TwoAxisOODResult:
    """Frozen 2-axis OOD detection and interpretability report for a single ``GhostGraph``."""

    atlas_nearest_k_rms_dist: float
    atlas_global_rms_norm: float
    atlas_threshold: float
    atlas_ood_ratio: float
    is_ood_atlas: bool
    per_cluster_min_dist: Mapping[str, float]
    per_cluster_nearest_k_dist: Mapping[str, float]
    per_cluster_ood_ratio: Mapping[str, float]
    closest_cluster: str | None
    struct_null_rms_dist: float
    struct_null_loo_mean: float
    struct_null_loo_std: float
    struct_z_score: float
    struct_empirical_p: float
    n_active_topo_dims: int
    struct_threshold: float
    is_structured: bool
    quadrant: str
    top_atlas_drivers: tuple[tuple[str, float], ...]
    top_struct_drivers: tuple[tuple[str, float], ...]
    local_block_ood_ratio: float
    geodesic_block_ood_ratio: float | None
    dominant_atlas_block: str
    axis1_latency_ms: float = 0.0
    axis2_latency_ms: float = 0.0
    total_latency_ms: float = 0.0

    def __post_init__(self) -> None:
        for attr in (
            "per_cluster_min_dist",
            "per_cluster_nearest_k_dist",
            "per_cluster_ood_ratio",
        ):
            val = getattr(self, attr)
            if not isinstance(val, MappingProxyType):
                copied = {str(k): float(v) for k, v in val.items()}
                object.__setattr__(self, attr, MappingProxyType(copied))

    def to_dict(self, *, include_timing: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "atlas_nearest_k_rms_dist": float(self.atlas_nearest_k_rms_dist),
            "atlas_global_rms_norm": float(self.atlas_global_rms_norm),
            "atlas_threshold": float(self.atlas_threshold),
            "atlas_ood_ratio": float(self.atlas_ood_ratio),
            "is_ood_atlas": bool(self.is_ood_atlas),
            "local_block_ood_ratio": float(self.local_block_ood_ratio),
            "geodesic_block_ood_ratio": None
            if self.geodesic_block_ood_ratio is None
            else float(self.geodesic_block_ood_ratio),
            "dominant_atlas_block": str(self.dominant_atlas_block),
            "per_cluster_min_dist": {k: float(v) for k, v in self.per_cluster_min_dist.items()},
            "per_cluster_nearest_k_dist": {
                k: float(v) for k, v in self.per_cluster_nearest_k_dist.items()
            },
            "per_cluster_ood_ratio": {k: float(v) for k, v in self.per_cluster_ood_ratio.items()},
            "closest_cluster": self.closest_cluster,
            "struct_null_rms_dist": float(self.struct_null_rms_dist),
            "struct_null_loo_mean": float(self.struct_null_loo_mean),
            "struct_null_loo_std": float(self.struct_null_loo_std),
            "struct_z_score": float(self.struct_z_score),
            "struct_empirical_p": float(self.struct_empirical_p),
            "n_active_topo_dims": int(self.n_active_topo_dims),
            "struct_threshold": float(self.struct_threshold),
            "is_structured": bool(self.is_structured),
            "quadrant": str(self.quadrant),
            "top_atlas_drivers": [[name, float(val)] for name, val in self.top_atlas_drivers],
            "top_struct_drivers": [[name, float(val)] for name, val in self.top_struct_drivers],
        }
        if include_timing:
            payload["axis1_latency_ms"] = float(self.axis1_latency_ms)
            payload["axis2_latency_ms"] = float(self.axis2_latency_ms)
            payload["total_latency_ms"] = float(self.total_latency_ms)
        return payload


def _classify_quadrant(*, is_ood_atlas: bool, is_structured: bool) -> str:
    if not is_ood_atlas and is_structured:
        return "known_in_atlas"
    if is_ood_atlas and is_structured:
        return "unknown_frontier"
    if is_ood_atlas and not is_structured:
        return "broken_noise"
    return "degenerate_in_range"


def _top_drivers(
    names: Sequence[str],
    contributions: np.ndarray,
    top_k: int = _TOP_K_DRIVERS,
) -> tuple[tuple[str, float], ...]:
    if len(names) == 0 or contributions.size == 0:
        return ()
    k = min(top_k, len(names))
    # Stable descending sort by contribution, breaking ties by feature index.
    order = np.argsort(-contributions, kind="mergesort")[:k]
    return tuple((str(names[int(idx)]), float(contributions[int(idx)])) for idx in order)


def _serialize_cluster_scalers(
    scalers: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for cname in sorted(scalers.keys()):
        st = scalers[cname]
        out[str(cname)] = {
            "mean": [float(v) for v in st["mean"]],
            "std": [float(v) for v in st["std"]],
            "z_atlas": [[float(v) for v in row] for row in st["z_atlas"]],
            "threshold": float(st["threshold"]),
        }
    return out


def _deserialize_cluster_scalers(
    raw_scalers: Any,
    *,
    expected_dim: int,
    field_name: str,
) -> dict[str, dict[str, Any]]:
    if not isinstance(raw_scalers, Mapping) or len(raw_scalers) == 0:
        raise ValueError(f"{field_name} must be a non-empty mapping.")
    parsed: dict[str, dict[str, Any]] = {}
    for k_raw, st_raw in raw_scalers.items():
        cname = _validate_non_empty_str(k_raw, f"{field_name} key")
        if not isinstance(st_raw, Mapping):
            raise ValueError(f"{field_name}[{cname!r}] must be a mapping.")
        mu_raw = st_raw.get("mean")
        sd_raw = st_raw.get("std")
        zc_raw = st_raw.get("z_atlas")
        if (
            not isinstance(mu_raw, list)
            or not isinstance(sd_raw, list)
            or not isinstance(zc_raw, list)
        ):
            raise ValueError(
                f"{field_name}[{cname!r}] requires mean, std, and z_atlas lists."
            )
        mu_arr = np.asarray(mu_raw, dtype=np.float64)
        sd_arr = np.asarray(sd_raw, dtype=np.float64)
        zc_arr = np.asarray(zc_raw, dtype=np.float64)
        if mu_arr.ndim != 1 or sd_arr.ndim != 1 or mu_arr.shape != (expected_dim,) or sd_arr.shape != (expected_dim,):
            raise ValueError(
                f"{field_name}[{cname!r}] mean/std must have shape ({expected_dim},)."
            )
        if zc_arr.ndim != 2 or zc_arr.shape[0] < 1 or zc_arr.shape[1] != expected_dim:
            raise ValueError(
                f"{field_name}[{cname!r}] z_atlas must have shape (m_c >= 1, {expected_dim})."
            )
        if (
            not bool(np.all(np.isfinite(mu_arr)))
            or not bool(np.all(np.isfinite(sd_arr)))
            or not bool(np.all(np.isfinite(zc_arr)))
        ):
            raise ValueError(f"{field_name}[{cname!r}] contains non-finite values.")
        if bool(np.any(sd_arr <= 0.0)):
            raise ValueError(f"{field_name}[{cname!r}] std values must be strictly positive.")
        thresh = _validate_float(
            st_raw.get("threshold"),
            f"{field_name}[{cname!r}].threshold",
            min_value=0.0,
        )
        parsed[cname] = {
            "mean": mu_arr,
            "std": sd_arr,
            "z_atlas": zc_arr,
            "threshold": thresh,
        }
    return parsed


class TwoAxisOODDetector:
    """Domain-agnostic 2-axis OOD detector operating purely on ``GhostGraph`` topology."""

    def __init__(self, config: TwoAxisOODConfig | None = None) -> None:
        if config is not None and not isinstance(config, TwoAxisOODConfig):
            raise ValueError("config must be a TwoAxisOODConfig instance or None.")
        self._config: TwoAxisOODConfig = TwoAxisOODConfig() if config is None else config
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._z_atlas: np.ndarray | None = None
        self._cluster_labels: tuple[str, ...] | None = None
        local_names = ghost_condition_feature_names(
            self._config.condition_config,
            include_calibration=False,
            include_edge_weights=self._config.include_edge_weights,
        )
        geo_names = ghost_geodesic_feature_names() if self._config.include_geodesic_block else ()
        if self._is_two_block:
            self._feature_names: tuple[str, ...] = local_names
            self._geo_feature_names: tuple[str, ...] = geo_names
        else:
            self._feature_names = local_names + geo_names
            self._geo_feature_names = ()
        self._loo_mean: float = 0.0
        self._loo_std: float = 0.0
        self._loo_max: float = 0.0
        self._loo_median: float = 0.0
        self._loo_mad_std: float = 0.0
        self._atlas_threshold: float = 0.0
        self._per_cluster_thresholds: dict[str, float] = {}
        self._cluster_scalers: dict[str, dict[str, Any]] = {}

        # Optional Block 2 (global geodesic) state when two-block max_block mode is active.
        self._geo_mean: np.ndarray | None = None
        self._geo_std: np.ndarray | None = None
        self._geo_z_atlas: np.ndarray | None = None
        self._geo_loo_mean: float = 0.0
        self._geo_loo_std: float = 0.0
        self._geo_loo_max: float = 0.0
        self._geo_loo_median: float = 0.0
        self._geo_loo_mad_std: float = 0.0
        self._geo_atlas_threshold: float = 0.0
        self._geo_per_cluster_thresholds: dict[str, float] = {}
        self._geo_cluster_scalers: dict[str, dict[str, Any]] = {}

    @property
    def _is_two_block(self) -> bool:
        return bool(
            self._config.include_geodesic_block and self._config.block_aggregation == "max_block"
        )

    @property
    def _uses_cluster_independent_scaling(self) -> bool:
        return bool(
            self._config.scaling_mode == "cluster_independent"
            and self._config.threshold_mode == "cluster_robust"
            and self._cluster_labels is not None
        )

    @property
    def config(self) -> TwoAxisOODConfig:
        return self._config

    @property
    def is_fitted(self) -> bool:
        base_ok = (
            self._mean is not None
            and self._std is not None
            and self._z_atlas is not None
        )
        if not base_ok:
            return False
        if self._uses_cluster_independent_scaling and len(self._cluster_scalers) == 0:
            return False
        if self._is_two_block:
            geo_ok = (
                self._geo_mean is not None
                and self._geo_std is not None
                and self._geo_z_atlas is not None
            )
            if not geo_ok:
                return False
            if self._uses_cluster_independent_scaling and len(self._geo_cluster_scalers) == 0:
                return False
        return True

    @property
    def atlas_size(self) -> int:
        if not self.is_fitted or self._z_atlas is None:
            raise RuntimeError("TwoAxisOODDetector has not been fitted yet.")
        if self._uses_cluster_independent_scaling:
            return int(sum(int(st["z_atlas"].shape[0]) for st in self._cluster_scalers.values()))
        return int(self._z_atlas.shape[0])

    @property
    def feature_dim(self) -> int:
        if not self.is_fitted or self._mean is None:
            raise RuntimeError("TwoAxisOODDetector has not been fitted yet.")
        if self._is_two_block:
            if self._geo_mean is None:
                raise RuntimeError("Geodesic block has not been fitted yet.")
            return int(self._mean.shape[0]) + int(self._geo_mean.shape[0])
        return int(self._mean.shape[0])

    @property
    def atlas_threshold(self) -> float:
        if not self.is_fitted:
            raise RuntimeError("TwoAxisOODDetector has not been fitted yet.")
        return float(self._atlas_threshold)

    @property
    def per_cluster_thresholds(self) -> Mapping[str, float]:
        if not self.is_fitted:
            raise RuntimeError("TwoAxisOODDetector has not been fitted yet.")
        return MappingProxyType(dict(self._per_cluster_thresholds))

    @property
    def loo_stats(self) -> dict[str, float]:
        if not self.is_fitted:
            raise RuntimeError("TwoAxisOODDetector has not been fitted yet.")
        return {
            "loo_mean": float(self._loo_mean),
            "loo_std": float(self._loo_std),
            "loo_max": float(self._loo_max),
            "loo_median": float(self._loo_median),
            "loo_mad_std": float(self._loo_mad_std),
            "atlas_threshold": float(self._atlas_threshold),
        }

    @property
    def geo_loo_stats(self) -> dict[str, float] | None:
        if not self.is_fitted:
            raise RuntimeError("TwoAxisOODDetector has not been fitted yet.")
        if not self._is_two_block:
            return None
        return {
            "loo_mean": float(self._geo_loo_mean),
            "loo_std": float(self._geo_loo_std),
            "loo_max": float(self._geo_loo_max),
            "loo_median": float(self._geo_loo_median),
            "loo_mad_std": float(self._geo_loo_mad_std),
            "atlas_threshold": float(self._geo_atlas_threshold),
        }

    @property
    def geo_per_cluster_thresholds(self) -> Mapping[str, float] | None:
        if not self.is_fitted:
            raise RuntimeError("TwoAxisOODDetector has not been fitted yet.")
        if not self._is_two_block:
            return None
        return MappingProxyType(dict(self._geo_per_cluster_thresholds))

    def _extract_local_vector(self, ghost_graph: GhostGraph) -> np.ndarray:
        return extract_ghost_topology_vector(
            ghost_graph,
            self._config.condition_config,
            include_edge_weights=self._config.include_edge_weights,
        ).astype(np.float64)

    def _extract_axis2_vector(self, ghost_graph: GhostGraph) -> np.ndarray:
        local_vec = self._extract_local_vector(ghost_graph)
        if self._config.include_geodesic_block:
            geo_vec = extract_ghost_geodesic_vector(ghost_graph).astype(np.float64)
            return np.concatenate([local_vec, geo_vec], axis=0)
        return local_vec

    def _fit_single_cluster_scaler(
        self,
        raw_c: np.ndarray,
        *,
        fallback_threshold: float,
    ) -> dict[str, Any]:
        """Compute frozen per-cluster scaler (mu_c, sd_c, z_c) and intra-cluster LOO threshold."""
        mu_c = np.mean(raw_c, axis=0)
        sd_raw_c = np.std(raw_c, axis=0, ddof=0)
        rel_floor = self._config.cluster_scale_rel_floor * np.abs(mu_c)
        sd_c = np.maximum(
            sd_raw_c,
            np.maximum(rel_floor, self._config.cluster_scale_abs_floor),
        )
        z_c = (raw_c - mu_c[None, :]) / sd_c[None, :]
        m_c = int(z_c.shape[0])
        if m_c >= 2:
            k_c = min(self._config.k_neighbors, m_c - 1)
            d_loo_c = np.empty(m_c, dtype=np.float64)
            for j in range(m_c):
                diffs_c = z_c - z_c[j : j + 1, :]
                rms_c = np.sqrt(np.mean(diffs_c * diffs_c, axis=1))
                rms_c[j] = np.inf
                nearest_c = np.partition(rms_c, k_c - 1)[:k_c]
                d_loo_c[j] = float(np.mean(nearest_c))
            tau_c = _compute_robust_threshold(
                d_loo_c,
                sigma=self._config.atlas_threshold_sigma,
                max_ratio=self._config.atlas_threshold_max_ratio,
                rel_scale_floor=self._config.rel_scale_floor,
                scale_floor=self._config.scale_floor,
            )
        else:
            tau_c = float(fallback_threshold)
        return {
            "mean": mu_c.astype(np.float64, copy=True),
            "std": sd_c.astype(np.float64, copy=True),
            "z_atlas": z_c.astype(np.float64, copy=True),
            "threshold": float(tau_c),
        }

    def _fit_single_block(
        self,
        raw: np.ndarray,
        validated_labels: tuple[str, ...] | None,
    ) -> dict[str, Any]:
        mean = np.mean(raw, axis=0)
        std_raw = np.std(raw, axis=0, ddof=0)
        safe_std = np.where(std_raw < self._config.condition_config.eps, 1.0, std_raw)
        z_atlas = (raw - mean[None, :]) / safe_std[None, :]

        m = int(z_atlas.shape[0])
        k_loo = min(self._config.k_neighbors, m - 1)
        loo_dists = np.empty(m, dtype=np.float64)
        for i in range(m):
            diffs = z_atlas - z_atlas[i : i + 1, :]
            rms = np.sqrt(np.mean(diffs * diffs, axis=1))
            rms[i] = np.inf
            nearest = np.partition(rms, k_loo - 1)[:k_loo]
            loo_dists[i] = float(np.mean(nearest))

        loo_mean = float(np.mean(loo_dists))
        loo_std = float(np.std(loo_dists, ddof=0))
        loo_max = float(np.max(loo_dists))
        loo_median = float(np.median(loo_dists))
        loo_mad_std = float(1.4826 * np.median(np.abs(loo_dists - loo_median)))

        if self._config.threshold_mode == "global_legacy":
            sigma_thresh = loo_mean + self._config.atlas_threshold_sigma * loo_std
            max_thresh = loo_max * self._config.atlas_threshold_max_ratio
            global_thresh = float(max(sigma_thresh, max_thresh))
        else:
            global_thresh = _compute_robust_threshold(
                loo_dists,
                sigma=self._config.atlas_threshold_sigma,
                max_ratio=self._config.atlas_threshold_max_ratio,
                rel_scale_floor=self._config.rel_scale_floor,
                scale_floor=self._config.scale_floor,
            )

        use_ci = bool(
            self._config.scaling_mode == "cluster_independent"
            and self._config.threshold_mode == "cluster_robust"
            and validated_labels is not None
        )
        per_cluster_thresholds: dict[str, float] = {}
        cluster_scalers: dict[str, dict[str, Any]] = {}
        if validated_labels is not None:
            for cname in sorted(set(validated_labels)):
                idxs = [i for i, lbl in enumerate(validated_labels) if lbl == cname]
                if use_ci:
                    st = self._fit_single_cluster_scaler(
                        raw[idxs], fallback_threshold=global_thresh
                    )
                    cluster_scalers[cname] = st
                    per_cluster_thresholds[cname] = float(st["threshold"])
                else:
                    m_c = len(idxs)
                    if m_c >= 2:
                        z_c = z_atlas[idxs]
                        k_c = min(self._config.k_neighbors, m_c - 1)
                        d_loo_c = np.empty(m_c, dtype=np.float64)
                        for j in range(m_c):
                            diffs_c = z_c - z_c[j : j + 1, :]
                            rms_c = np.sqrt(np.mean(diffs_c * diffs_c, axis=1))
                            rms_c[j] = np.inf
                            nearest_c = np.partition(rms_c, k_c - 1)[:k_c]
                            d_loo_c[j] = float(np.mean(nearest_c))
                        per_cluster_thresholds[cname] = _compute_robust_threshold(
                            d_loo_c,
                            sigma=self._config.atlas_threshold_sigma,
                            max_ratio=self._config.atlas_threshold_max_ratio,
                            rel_scale_floor=self._config.rel_scale_floor,
                            scale_floor=self._config.scale_floor,
                        )
                    else:
                        per_cluster_thresholds[cname] = float(global_thresh)

        return {
            "mean": mean.astype(np.float64, copy=True),
            "std": safe_std.astype(np.float64, copy=True),
            "z_atlas": z_atlas.astype(np.float64, copy=True),
            "loo_mean": loo_mean,
            "loo_std": loo_std,
            "loo_max": loo_max,
            "loo_median": loo_median,
            "loo_mad_std": loo_mad_std,
            "atlas_threshold": global_thresh,
            "per_cluster_thresholds": per_cluster_thresholds,
            "cluster_scalers": cluster_scalers,
        }

    def _refresh_global_summary_from_scalers(
        self,
        scalers: Mapping[str, Mapping[str, Any]],
        labels: tuple[str, ...],
    ) -> dict[str, Any]:
        """Recompute global summary fields (mean/std/z_atlas/LOO) without touching cluster scalers."""
        cursors: dict[str, int] = {cname: 0 for cname in scalers}
        rows: list[np.ndarray] = []
        for lbl in labels:
            st = scalers[lbl]
            idx = cursors[lbl]
            rows.append(st["z_atlas"][idx] * st["std"] + st["mean"])
            cursors[lbl] = idx + 1
        raw_all = np.stack(rows, axis=0)

        mean = np.mean(raw_all, axis=0)
        std_raw = np.std(raw_all, axis=0, ddof=0)
        safe_std = np.where(std_raw < self._config.condition_config.eps, 1.0, std_raw)
        z_atlas = (raw_all - mean[None, :]) / safe_std[None, :]

        m = int(z_atlas.shape[0])
        k_loo = min(self._config.k_neighbors, m - 1)
        loo_dists = np.empty(m, dtype=np.float64)
        for i in range(m):
            diffs = z_atlas - z_atlas[i : i + 1, :]
            rms = np.sqrt(np.mean(diffs * diffs, axis=1))
            rms[i] = np.inf
            nearest = np.partition(rms, k_loo - 1)[:k_loo]
            loo_dists[i] = float(np.mean(nearest))

        loo_mean = float(np.mean(loo_dists))
        loo_std = float(np.std(loo_dists, ddof=0))
        loo_max = float(np.max(loo_dists))
        loo_median = float(np.median(loo_dists))
        loo_mad_std = float(1.4826 * np.median(np.abs(loo_dists - loo_median)))
        global_thresh = _compute_robust_threshold(
            loo_dists,
            sigma=self._config.atlas_threshold_sigma,
            max_ratio=self._config.atlas_threshold_max_ratio,
            rel_scale_floor=self._config.rel_scale_floor,
            scale_floor=self._config.scale_floor,
        )
        return {
            "mean": mean.astype(np.float64, copy=True),
            "std": safe_std.astype(np.float64, copy=True),
            "z_atlas": z_atlas.astype(np.float64, copy=True),
            "loo_mean": loo_mean,
            "loo_std": loo_std,
            "loo_max": loo_max,
            "loo_median": loo_median,
            "loo_mad_std": loo_mad_std,
            "atlas_threshold": global_thresh,
        }

    def fit(
        self,
        atlas_graphs: Sequence[GhostGraph],
        cluster_labels: Sequence[str] | None = None,
    ) -> TwoAxisOODDetector:
        """Fit standardized pure-topology Atlas statistics and LOO distance threshold."""
        if (
            isinstance(atlas_graphs, (str, bytes, bytearray, Mapping))
            or not isinstance(atlas_graphs, Sequence)
            or len(atlas_graphs) < 2
        ):
            raise ValueError("atlas_graphs must be a sequence of at least 2 GhostGraph instances.")

        local_rows: list[np.ndarray] = []
        geo_rows: list[np.ndarray] = []
        for idx, g in enumerate(atlas_graphs):
            if not isinstance(g, GhostGraph):
                raise ValueError(
                    f"atlas_graphs[{idx}] must be a GhostGraph instance (got {type(g).__name__})."
                )
            local_rows.append(self._extract_local_vector(g))
            if self._config.include_geodesic_block:
                geo_rows.append(extract_ghost_geodesic_vector(g).astype(np.float64))

        validated_labels: tuple[str, ...] | None = None
        if cluster_labels is not None:
            if (
                isinstance(cluster_labels, (str, bytes, bytearray, Mapping))
                or not isinstance(cluster_labels, Sequence)
                or len(cluster_labels) != len(atlas_graphs)
            ):
                raise ValueError(
                    "cluster_labels must be a sequence of non-empty strings matching len(atlas_graphs)."
                )
            validated_labels = tuple(
                _validate_non_empty_str(lbl, f"cluster_labels[{idx}]")
                for idx, lbl in enumerate(cluster_labels)
            )

        local_names = ghost_condition_feature_names(
            self._config.condition_config,
            include_calibration=False,
            include_edge_weights=self._config.include_edge_weights,
        )
        geo_names = ghost_geodesic_feature_names() if self._config.include_geodesic_block else ()
        raw_local = np.stack(local_rows, axis=0)

        if self._is_two_block:
            raw_geo = np.stack(geo_rows, axis=0)
            if len(local_names) != int(raw_local.shape[1]):
                raise RuntimeError(
                    f"Local feature name count ({len(local_names)}) does not match dim ({raw_local.shape[1]})."
                )
            if len(geo_names) != int(raw_geo.shape[1]):
                raise RuntimeError(
                    f"Geodesic feature name count ({len(geo_names)}) does not match dim ({raw_geo.shape[1]})."
                )
            b1 = self._fit_single_block(raw_local, validated_labels)
            b2 = self._fit_single_block(raw_geo, validated_labels)

            self._mean = b1["mean"]
            self._std = b1["std"]
            self._z_atlas = b1["z_atlas"]
            self._feature_names = local_names
            self._loo_mean = b1["loo_mean"]
            self._loo_std = b1["loo_std"]
            self._loo_max = b1["loo_max"]
            self._loo_median = b1["loo_median"]
            self._loo_mad_std = b1["loo_mad_std"]
            self._atlas_threshold = b1["atlas_threshold"]
            self._per_cluster_thresholds = b1["per_cluster_thresholds"]
            self._cluster_scalers = b1["cluster_scalers"]

            self._geo_mean = b2["mean"]
            self._geo_std = b2["std"]
            self._geo_z_atlas = b2["z_atlas"]
            self._geo_feature_names = geo_names
            self._geo_loo_mean = b2["loo_mean"]
            self._geo_loo_std = b2["loo_std"]
            self._geo_loo_max = b2["loo_max"]
            self._geo_loo_median = b2["loo_median"]
            self._geo_loo_mad_std = b2["loo_mad_std"]
            self._geo_atlas_threshold = b2["atlas_threshold"]
            self._geo_per_cluster_thresholds = b2["per_cluster_thresholds"]
            self._geo_cluster_scalers = b2["cluster_scalers"]
        else:
            if self._config.include_geodesic_block:
                raw_geo = np.stack(geo_rows, axis=0)
                raw = np.concatenate([raw_local, raw_geo], axis=1)
                feat_names = local_names + geo_names
            else:
                raw = raw_local
                feat_names = local_names
            if len(feat_names) != int(raw.shape[1]):
                raise RuntimeError(
                    f"Feature name count ({len(feat_names)}) does not match topology vector dim ({raw.shape[1]})."
                )
            b1 = self._fit_single_block(raw, validated_labels)
            self._mean = b1["mean"]
            self._std = b1["std"]
            self._z_atlas = b1["z_atlas"]
            self._feature_names = feat_names
            self._loo_mean = b1["loo_mean"]
            self._loo_std = b1["loo_std"]
            self._loo_max = b1["loo_max"]
            self._loo_median = b1["loo_median"]
            self._loo_mad_std = b1["loo_mad_std"]
            self._atlas_threshold = b1["atlas_threshold"]
            self._per_cluster_thresholds = b1["per_cluster_thresholds"]
            self._cluster_scalers = b1["cluster_scalers"]

            self._geo_mean = None
            self._geo_std = None
            self._geo_z_atlas = None
            self._geo_feature_names = ()
            self._geo_loo_mean = 0.0
            self._geo_loo_std = 0.0
            self._geo_loo_max = 0.0
            self._geo_loo_median = 0.0
            self._geo_loo_mad_std = 0.0
            self._geo_atlas_threshold = 0.0
            self._geo_per_cluster_thresholds = {}
            self._geo_cluster_scalers = {}

        self._cluster_labels = validated_labels
        return self

    def add_cluster(
        self,
        cluster_label: str,
        graphs: Sequence[GhostGraph],
    ) -> TwoAxisOODDetector:
        """Incrementally absorb a new cluster without altering any existing cluster's frozen state."""
        if not self.is_fitted:
            raise RuntimeError("TwoAxisOODDetector must be fitted before calling add_cluster().")
        if self._config.scaling_mode != "cluster_independent":
            raise ValueError(
                "add_cluster() requires scaling_mode='cluster_independent' "
                f"(got {self._config.scaling_mode!r})."
            )
        if self._config.threshold_mode != "cluster_robust":
            raise ValueError(
                "add_cluster() requires threshold_mode='cluster_robust' "
                f"(got {self._config.threshold_mode!r})."
            )
        if self._cluster_labels is None:
            raise RuntimeError(
                "add_cluster() requires the detector to have been fitted with cluster_labels."
            )

        label = _validate_non_empty_str(cluster_label, "cluster_label")
        if label in self._cluster_scalers:
            raise ValueError(f"Cluster label {label!r} already exists in the fitted Atlas.")
        if (
            isinstance(graphs, (str, bytes, bytearray, Mapping))
            or not isinstance(graphs, Sequence)
            or len(graphs) < 2
        ):
            raise ValueError("graphs must be a sequence of at least 2 GhostGraph instances.")

        local_rows: list[np.ndarray] = []
        geo_rows: list[np.ndarray] = []
        for idx, g in enumerate(graphs):
            if not isinstance(g, GhostGraph):
                raise ValueError(
                    f"graphs[{idx}] must be a GhostGraph instance (got {type(g).__name__})."
                )
            local_rows.append(self._extract_local_vector(g))
            if self._config.include_geodesic_block:
                geo_rows.append(extract_ghost_geodesic_vector(g).astype(np.float64))

        raw_local = np.stack(local_rows, axis=0)
        new_labels = self._cluster_labels + (label,) * len(graphs)

        if self._is_two_block:
            raw_geo = np.stack(geo_rows, axis=0)
            if int(raw_local.shape[1]) != len(self._feature_names):
                raise ValueError(
                    f"Extracted local feature dim ({raw_local.shape[1]}) does not match fitted dim ({len(self._feature_names)})."
                )
            if int(raw_geo.shape[1]) != len(self._geo_feature_names):
                raise ValueError(
                    f"Extracted geodesic feature dim ({raw_geo.shape[1]}) does not match fitted dim ({len(self._geo_feature_names)})."
                )
            st1 = self._fit_single_cluster_scaler(
                raw_local, fallback_threshold=self._atlas_threshold
            )
            st2 = self._fit_single_cluster_scaler(
                raw_geo, fallback_threshold=self._geo_atlas_threshold
            )
            self._cluster_scalers[label] = st1
            self._per_cluster_thresholds[label] = float(st1["threshold"])
            self._geo_cluster_scalers[label] = st2
            self._geo_per_cluster_thresholds[label] = float(st2["threshold"])

            g1 = self._refresh_global_summary_from_scalers(self._cluster_scalers, new_labels)
            g2 = self._refresh_global_summary_from_scalers(self._geo_cluster_scalers, new_labels)
            self._mean = g1["mean"]
            self._std = g1["std"]
            self._z_atlas = g1["z_atlas"]
            self._loo_mean = g1["loo_mean"]
            self._loo_std = g1["loo_std"]
            self._loo_max = g1["loo_max"]
            self._loo_median = g1["loo_median"]
            self._loo_mad_std = g1["loo_mad_std"]
            self._atlas_threshold = g1["atlas_threshold"]

            self._geo_mean = g2["mean"]
            self._geo_std = g2["std"]
            self._geo_z_atlas = g2["z_atlas"]
            self._geo_loo_mean = g2["loo_mean"]
            self._geo_loo_std = g2["loo_std"]
            self._geo_loo_max = g2["loo_max"]
            self._geo_loo_median = g2["loo_median"]
            self._geo_loo_mad_std = g2["loo_mad_std"]
            self._geo_atlas_threshold = g2["atlas_threshold"]
        else:
            if self._config.include_geodesic_block:
                raw_geo = np.stack(geo_rows, axis=0)
                raw = np.concatenate([raw_local, raw_geo], axis=1)
            else:
                raw = raw_local
            if int(raw.shape[1]) != len(self._feature_names):
                raise ValueError(
                    f"Extracted feature dim ({raw.shape[1]}) does not match fitted dim ({len(self._feature_names)})."
                )
            st1 = self._fit_single_cluster_scaler(
                raw, fallback_threshold=self._atlas_threshold
            )
            self._cluster_scalers[label] = st1
            self._per_cluster_thresholds[label] = float(st1["threshold"])

            g1 = self._refresh_global_summary_from_scalers(self._cluster_scalers, new_labels)
            self._mean = g1["mean"]
            self._std = g1["std"]
            self._z_atlas = g1["z_atlas"]
            self._loo_mean = g1["loo_mean"]
            self._loo_std = g1["loo_std"]
            self._loo_max = g1["loo_max"]
            self._loo_median = g1["loo_median"]
            self._loo_mad_std = g1["loo_mad_std"]
            self._atlas_threshold = g1["atlas_threshold"]

        self._cluster_labels = new_labels
        return self

    def score_axis1(self, ghost_graph: GhostGraph) -> Axis1OODResult:
        """Evaluate Axis 1 (Atlas distance) only on ``ghost_graph`` (fast path without rewired nulls)."""
        if not self.is_fitted or self._mean is None or self._std is None or self._z_atlas is None:
            raise RuntimeError("TwoAxisOODDetector must be fitted before calling score_axis1().")
        if not isinstance(ghost_graph, GhostGraph):
            raise ValueError("ghost_graph must be a GhostGraph instance.")

        t0 = time.perf_counter()
        per_cluster_min: dict[str, float] = {}
        per_cluster_nearest_k: dict[str, float] = {}
        per_cluster_ratio: dict[str, float] = {}

        if self._uses_cluster_independent_scaling:
            unique_clusters = sorted(self._cluster_scalers.keys())
            if len(unique_clusters) == 0:
                raise RuntimeError("No frozen cluster scalers available.")

            if self._is_two_block:
                phi_1 = self._extract_local_vector(ghost_graph)
                phi_2 = extract_ghost_geodesic_vector(ghost_graph).astype(np.float64)

                best_ratio = math.inf
                closest_cluster: str | None = None
                ci_two_block_info: dict[
                    str,
                    tuple[
                        float,
                        float,
                        float,
                        float,
                        float,
                        float,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                    ],
                ] = {}

                for cname in unique_clusters:
                    st1 = self._cluster_scalers[cname]
                    st2 = self._geo_cluster_scalers[cname]
                    z_q_1 = (phi_1 - st1["mean"]) / st1["std"]
                    diffs_1 = st1["z_atlas"] - z_q_1[None, :]
                    c_dists_1 = np.sqrt(np.mean(diffs_1 * diffs_1, axis=1))
                    m_c = int(st1["z_atlas"].shape[0])
                    k_c = min(self._config.k_neighbors, m_c - 1) if m_c >= 2 else 1
                    c_order_1 = np.argsort(c_dists_1, kind="mergesort")[:k_c]
                    d_c_1 = float(np.mean(c_dists_1[c_order_1]))
                    tau_c_1 = float(st1["threshold"])
                    r_c_1 = float(d_c_1 / max(tau_c_1, 1e-12))

                    z_q_2 = (phi_2 - st2["mean"]) / st2["std"]
                    diffs_2 = st2["z_atlas"] - z_q_2[None, :]
                    c_dists_2 = np.sqrt(np.mean(diffs_2 * diffs_2, axis=1))
                    c_order_2 = np.argsort(c_dists_2, kind="mergesort")[:k_c]
                    d_c_2 = float(np.mean(c_dists_2[c_order_2]))
                    tau_c_2 = float(st2["threshold"])
                    r_c_2 = float(d_c_2 / max(tau_c_2, 1e-12))

                    r_c = max(r_c_1, r_c_2)
                    geo_dom = r_c_2 > r_c_1
                    per_cluster_ratio[cname] = r_c
                    per_cluster_nearest_k[cname] = d_c_2 if geo_dom else d_c_1
                    per_cluster_min[cname] = (
                        float(np.min(c_dists_2)) if geo_dom else float(np.min(c_dists_1))
                    )
                    ci_two_block_info[cname] = (
                        r_c_1,
                        r_c_2,
                        d_c_1,
                        d_c_2,
                        tau_c_1,
                        tau_c_2,
                        z_q_1,
                        z_q_2,
                        diffs_1[c_order_1],
                        diffs_2[c_order_2],
                    )
                    if r_c < best_ratio:
                        best_ratio = r_c
                        closest_cluster = cname

                if closest_cluster is None:
                    raise RuntimeError("No clusters available despite cluster_labels being set.")

                (
                    r_1,
                    r_2,
                    d_1,
                    d_2,
                    tau_1,
                    tau_2,
                    z_q_1_best,
                    z_q_2_best,
                    driver_diffs_1,
                    driver_diffs_2,
                ) = ci_two_block_info[closest_cluster]
                z_joint = np.concatenate([z_q_1_best, z_q_2_best], axis=0)
                global_rms_norm = float(math.sqrt(float(np.mean(z_joint * z_joint))))
                local_block_ood_ratio = r_1
                geodesic_block_ood_ratio: float | None = r_2
                atlas_ood_ratio = max(r_1, r_2)
                if r_2 > r_1:
                    dominant_atlas_block = "global_geodesic"
                    nearest_k_rms = d_2
                    eff_atlas_threshold = tau_2
                    driver_diffs = driver_diffs_2
                    driver_names = self._geo_feature_names
                else:
                    dominant_atlas_block = "local_spectral"
                    nearest_k_rms = d_1
                    eff_atlas_threshold = tau_1
                    driver_diffs = driver_diffs_1
                    driver_names = self._feature_names
                is_ood_atlas = bool(atlas_ood_ratio > 1.0)
                atlas_contrib = np.sqrt(np.mean(driver_diffs * driver_diffs, axis=0))
                top_atlas = _top_drivers(driver_names, atlas_contrib)
            else:
                phi = self._extract_axis2_vector(ghost_graph)

                best_ratio = math.inf
                closest_cluster = None
                ci_single_info: dict[
                    str, tuple[float, float, float, np.ndarray, np.ndarray]
                ] = {}

                for cname in unique_clusters:
                    st1 = self._cluster_scalers[cname]
                    z_q = (phi - st1["mean"]) / st1["std"]
                    diffs = st1["z_atlas"] - z_q[None, :]
                    c_dists = np.sqrt(np.mean(diffs * diffs, axis=1))
                    m_c = int(st1["z_atlas"].shape[0])
                    k_c = min(self._config.k_neighbors, m_c - 1) if m_c >= 2 else 1
                    c_order = np.argsort(c_dists, kind="mergesort")[:k_c]
                    d_c = float(np.mean(c_dists[c_order]))
                    tau_c = float(st1["threshold"])
                    r_c = float(d_c / max(tau_c, 1e-12))

                    per_cluster_min[cname] = float(np.min(c_dists))
                    per_cluster_nearest_k[cname] = d_c
                    per_cluster_ratio[cname] = r_c
                    ci_single_info[cname] = (r_c, d_c, tau_c, z_q, diffs[c_order])
                    if r_c < best_ratio:
                        best_ratio = r_c
                        closest_cluster = cname

                if closest_cluster is None:
                    raise RuntimeError("No clusters available despite cluster_labels being set.")

                r_best, d_best, tau_best, z_q_best, driver_diffs = ci_single_info[closest_cluster]
                global_rms_norm = float(math.sqrt(float(np.mean(z_q_best * z_q_best))))
                nearest_k_rms = d_best
                eff_atlas_threshold = tau_best
                atlas_ood_ratio = r_best
                is_ood_atlas = bool(atlas_ood_ratio > 1.0)
                atlas_contrib = np.sqrt(np.mean(driver_diffs * driver_diffs, axis=0))
                top_atlas = _top_drivers(self._feature_names, atlas_contrib)
                local_block_ood_ratio = float(atlas_ood_ratio)
                geodesic_block_ood_ratio = None
                dominant_atlas_block = (
                    "concat_all" if self._config.include_geodesic_block else "local_spectral"
                )
        elif self._is_two_block:
            if self._geo_mean is None or self._geo_std is None or self._geo_z_atlas is None:
                raise RuntimeError("Two-block detector is missing fitted geodesic statistics.")

            phi_1 = self._extract_local_vector(ghost_graph)
            phi_2 = extract_ghost_geodesic_vector(ghost_graph).astype(np.float64)

            z_1 = (phi_1 - self._mean) / self._std
            z_2 = (phi_2 - self._geo_mean) / self._geo_std
            z_joint = np.concatenate([z_1, z_2], axis=0)
            global_rms_norm = float(math.sqrt(float(np.mean(z_joint * z_joint))))

            diffs_1 = self._z_atlas - z_1[None, :]
            dists_1 = np.sqrt(np.mean(diffs_1 * diffs_1, axis=1))
            diffs_2 = self._geo_z_atlas - z_2[None, :]
            dists_2 = np.sqrt(np.mean(diffs_2 * diffs_2, axis=1))

            k_score = min(self._config.k_neighbors, int(self._z_atlas.shape[0]))
            nearest_idx_1 = np.argsort(dists_1, kind="mergesort")[:k_score]
            nearest_idx_2 = np.argsort(dists_2, kind="mergesort")[:k_score]
            d_global_1 = float(np.mean(dists_1[nearest_idx_1]))
            d_global_2 = float(np.mean(dists_2[nearest_idx_2]))

            per_cluster_block_info: dict[
                str, tuple[float, float, float, float, np.ndarray, np.ndarray]
            ] = {}
            closest_cluster_by_ratio: str | None = None
            if self._cluster_labels is not None:
                unique_clusters = sorted(set(self._cluster_labels))
                best_ratio = math.inf
                for cname in unique_clusters:
                    idxs = np.asarray(
                        [i for i, lbl in enumerate(self._cluster_labels) if lbl == cname],
                        dtype=np.int64,
                    )
                    m_c = int(idxs.size)
                    k_c = min(self._config.k_neighbors, m_c - 1) if m_c >= 2 else 1

                    c_dists_1 = dists_1[idxs]
                    c_order_1 = np.argsort(c_dists_1, kind="mergesort")[:k_c]
                    d_c_1 = float(np.mean(c_dists_1[c_order_1]))
                    tau_c_1 = float(self._per_cluster_thresholds.get(cname, self._atlas_threshold))
                    r_c_1 = float(d_c_1 / max(tau_c_1, 1e-12))

                    c_dists_2 = dists_2[idxs]
                    c_order_2 = np.argsort(c_dists_2, kind="mergesort")[:k_c]
                    d_c_2 = float(np.mean(c_dists_2[c_order_2]))
                    tau_c_2 = float(
                        self._geo_per_cluster_thresholds.get(cname, self._geo_atlas_threshold)
                    )
                    r_c_2 = float(d_c_2 / max(tau_c_2, 1e-12))

                    r_c = max(r_c_1, r_c_2)
                    geo_dom = r_c_2 > r_c_1
                    per_cluster_ratio[cname] = r_c
                    per_cluster_nearest_k[cname] = d_c_2 if geo_dom else d_c_1
                    per_cluster_min[cname] = (
                        float(np.min(c_dists_2)) if geo_dom else float(np.min(c_dists_1))
                    )
                    per_cluster_block_info[cname] = (
                        r_c_1,
                        r_c_2,
                        d_c_1,
                        d_c_2,
                        idxs[c_order_1],
                        idxs[c_order_2],
                    )
                    if r_c < best_ratio:
                        best_ratio = r_c
                        closest_cluster_by_ratio = cname

            if self._config.threshold_mode == "cluster_robust" and self._cluster_labels is not None:
                closest_cluster = closest_cluster_by_ratio
                if closest_cluster is None:
                    raise RuntimeError("No clusters available despite cluster_labels being set.")
                r_1, r_2, d_1, d_2, c_idxs_1, c_idxs_2 = per_cluster_block_info[closest_cluster]
                local_block_ood_ratio = r_1
                geodesic_block_ood_ratio = r_2
                atlas_ood_ratio = max(r_1, r_2)
                if r_2 > r_1:
                    dominant_atlas_block = "global_geodesic"
                    nearest_k_rms = d_2
                    eff_atlas_threshold = float(
                        self._geo_per_cluster_thresholds.get(
                            closest_cluster, self._geo_atlas_threshold
                        )
                    )
                    driver_diffs = diffs_2[c_idxs_2]
                    driver_names = self._geo_feature_names
                else:
                    dominant_atlas_block = "local_spectral"
                    nearest_k_rms = d_1
                    eff_atlas_threshold = float(
                        self._per_cluster_thresholds.get(closest_cluster, self._atlas_threshold)
                    )
                    driver_diffs = diffs_1[c_idxs_1]
                    driver_names = self._feature_names
                is_ood_atlas = bool(atlas_ood_ratio > 1.0)
                atlas_contrib = np.sqrt(np.mean(driver_diffs * driver_diffs, axis=0))
                top_atlas = _top_drivers(driver_names, atlas_contrib)
            else:
                closest_cluster = closest_cluster_by_ratio
                r_1 = float(d_global_1 / max(self._atlas_threshold, 1e-12))
                r_2 = float(d_global_2 / max(self._geo_atlas_threshold, 1e-12))
                local_block_ood_ratio = r_1
                geodesic_block_ood_ratio = r_2
                atlas_ood_ratio = max(r_1, r_2)
                if r_2 > r_1:
                    dominant_atlas_block = "global_geodesic"
                    nearest_k_rms = d_global_2
                    eff_atlas_threshold = float(self._geo_atlas_threshold)
                    driver_diffs = diffs_2[nearest_idx_2]
                    driver_names = self._geo_feature_names
                else:
                    dominant_atlas_block = "local_spectral"
                    nearest_k_rms = d_global_1
                    eff_atlas_threshold = float(self._atlas_threshold)
                    driver_diffs = diffs_1[nearest_idx_1]
                    driver_names = self._feature_names
                is_ood_atlas = bool(atlas_ood_ratio > 1.0)
                atlas_contrib = np.sqrt(np.mean(driver_diffs * driver_diffs, axis=0))
                top_atlas = _top_drivers(driver_names, atlas_contrib)
        else:
            phi = self._extract_axis2_vector(ghost_graph)

            z = (phi - self._mean) / self._std
            global_rms_norm = float(math.sqrt(float(np.mean(z * z))))

            diffs = self._z_atlas - z[None, :]
            dists = np.sqrt(np.mean(diffs * diffs, axis=1))  # (M,)
            k_score = min(self._config.k_neighbors, int(self._z_atlas.shape[0]))
            nearest_idx = np.argsort(dists, kind="mergesort")[:k_score]
            nearest_k_rms = float(np.mean(dists[nearest_idx]))

            per_cluster_nearest_idxs: dict[str, np.ndarray] = {}
            closest_cluster_by_min: str | None = None
            closest_cluster_by_ratio = None
            if self._cluster_labels is not None:
                unique_clusters = sorted(set(self._cluster_labels))
                best_min_dist = math.inf
                best_ratio = math.inf
                for cname in unique_clusters:
                    idxs = np.asarray(
                        [i for i, lbl in enumerate(self._cluster_labels) if lbl == cname],
                        dtype=np.int64,
                    )
                    c_dists = dists[idxs]
                    c_min = float(np.min(c_dists))
                    per_cluster_min[cname] = c_min
                    if c_min < best_min_dist:
                        best_min_dist = c_min
                        closest_cluster_by_min = cname

                    m_c = int(idxs.size)
                    k_c = min(self._config.k_neighbors, m_c - 1) if m_c >= 2 else 1
                    c_order = np.argsort(c_dists, kind="mergesort")[:k_c]
                    c_nk = float(np.mean(c_dists[c_order]))
                    tau_c = float(self._per_cluster_thresholds.get(cname, self._atlas_threshold))
                    r_c = float(c_nk / max(tau_c, 1e-12))
                    per_cluster_nearest_k[cname] = c_nk
                    per_cluster_ratio[cname] = r_c
                    per_cluster_nearest_idxs[cname] = idxs[c_order]
                    if r_c < best_ratio:
                        best_ratio = r_c
                        closest_cluster_by_ratio = cname

            if self._config.threshold_mode == "cluster_robust" and self._cluster_labels is not None:
                closest_cluster = closest_cluster_by_ratio
                if closest_cluster is None:
                    raise RuntimeError("No clusters available despite cluster_labels being set.")
                atlas_ood_ratio = float(per_cluster_ratio[closest_cluster])
                eff_atlas_threshold = float(
                    self._per_cluster_thresholds.get(closest_cluster, self._atlas_threshold)
                )
                is_ood_atlas = bool(atlas_ood_ratio > 1.0)
                driver_diffs = diffs[per_cluster_nearest_idxs[closest_cluster]]
                atlas_contrib = np.sqrt(np.mean(driver_diffs * driver_diffs, axis=0))
                top_atlas = _top_drivers(self._feature_names, atlas_contrib)
            else:
                closest_cluster = closest_cluster_by_min
                eff_atlas_threshold = float(self._atlas_threshold)
                atlas_ood_ratio = float(nearest_k_rms / max(eff_atlas_threshold, 1e-12))
                is_ood_atlas = bool(atlas_ood_ratio > 1.0)
                nearest_diffs = diffs[nearest_idx]  # (k_score, D)
                atlas_contrib = np.sqrt(np.mean(nearest_diffs * nearest_diffs, axis=0))
                top_atlas = _top_drivers(self._feature_names, atlas_contrib)

            local_block_ood_ratio = float(atlas_ood_ratio)
            geodesic_block_ood_ratio = None
            dominant_atlas_block = (
                "concat_all" if self._config.include_geodesic_block else "local_spectral"
            )

        axis1_latency_ms = float((time.perf_counter() - t0) * 1000.0)
        return Axis1OODResult(
            atlas_nearest_k_rms_dist=nearest_k_rms,
            atlas_global_rms_norm=global_rms_norm,
            atlas_threshold=eff_atlas_threshold,
            atlas_ood_ratio=atlas_ood_ratio,
            is_ood_atlas=is_ood_atlas,
            per_cluster_min_dist=MappingProxyType(per_cluster_min),
            per_cluster_nearest_k_dist=MappingProxyType(per_cluster_nearest_k),
            per_cluster_ood_ratio=MappingProxyType(per_cluster_ratio),
            closest_cluster=closest_cluster,
            top_atlas_drivers=top_atlas,
            local_block_ood_ratio=local_block_ood_ratio,
            geodesic_block_ood_ratio=geodesic_block_ood_ratio,
            dominant_atlas_block=dominant_atlas_block,
            axis1_latency_ms=axis1_latency_ms,
        )

    def score_axis1_batch(
        self,
        ghost_graphs: Sequence[GhostGraph],
    ) -> list[Axis1OODResult]:
        """Score Axis 1 only on a non-empty sequence of ``GhostGraph`` instances."""
        if (
            isinstance(ghost_graphs, (str, bytes, bytearray, Mapping))
            or not isinstance(ghost_graphs, Sequence)
            or len(ghost_graphs) == 0
        ):
            raise ValueError("ghost_graphs must be a non-empty sequence of GhostGraph instances.")
        return [self.score_axis1(g) for g in ghost_graphs]

    def score_axis2(
        self,
        ghost_graph: GhostGraph,
        *,
        seed: int | None = None,
    ) -> Axis2StructResult:
        """Evaluate Axis 2 (Rewired-Null structural significance) independently of Atlas fit state."""
        if not isinstance(ghost_graph, GhostGraph):
            raise ValueError("ghost_graph must be a GhostGraph instance.")
        base_seed = (
            self._config.seed
            if seed is None
            else _validate_int_min(seed, "seed", min_value=0)
        )

        t0 = time.perf_counter()
        phi_axis2 = self._extract_axis2_vector(ghost_graph)
        axis2_names = (
            self._feature_names + self._geo_feature_names
            if self._is_two_block
            else self._feature_names
        )

        n_null = self._config.n_null_rewires
        null_rows: list[np.ndarray] = []
        for b in range(n_null):
            null_g = make_rewired_null_ghost(
                ghost_graph,
                seed=base_seed + b,
                mode="degree_preserving",
                n_swaps_factor=self._config.rewire_swaps_factor,
            )
            null_rows.append(self._extract_axis2_vector(null_g))
        null_mat = np.stack(null_rows, axis=0)  # (B, D)
        null_mean = np.mean(null_mat, axis=0)
        null_std = np.std(null_mat, axis=0, ddof=1)

        active_mask = null_std >= self._config.var_eps
        n_active = int(np.count_nonzero(active_mask))

        if n_active == 0:
            struct_rms = 0.0
            struct_loo_mean = 0.0
            struct_loo_std = 0.0
            struct_z = 0.0
            struct_p = 1.0
            is_structured = False
            top_struct: tuple[tuple[str, float], ...] = ()
        else:
            phi_a = phi_axis2[active_mask]
            null_a = null_mat[:, active_mask]  # (B, D_act)
            mu_a = null_mean[active_mask]
            sd_a = null_std[active_mask]
            active_names = [
                axis2_names[i] for i in range(len(axis2_names)) if bool(active_mask[i])
            ]

            z_g = (phi_a - mu_a) / sd_a
            struct_rms = _axis2_robust_rms(z_g, self._config.axis2_cauchy_scale)

            # Strict out-of-sample LOO distances for each null realization R_b against the
            # remaining B - 1 nulls using unbiased std (ddof=1).
            sd_floor = np.maximum(0.25 * sd_a, self._config.var_eps)
            d_loo = np.empty(n_null, dtype=np.float64)
            for b in range(n_null):
                others = np.delete(null_a, b, axis=0)
                mu_loo = np.mean(others, axis=0)
                sd_loo_raw = np.std(others, axis=0, ddof=1)
                sd_loo = np.maximum(sd_loo_raw, sd_floor)
                z_b = (null_a[b] - mu_loo) / sd_loo
                d_loo[b] = _axis2_robust_rms(z_b, self._config.axis2_cauchy_scale)

            struct_loo_mean = float(np.mean(d_loo))
            loo_sd_unbiased = float(np.std(d_loo, ddof=1))
            loo_mad_sd = float(1.4826 * np.median(np.abs(d_loo - np.median(d_loo))))
            struct_loo_std = max(loo_sd_unbiased, loo_mad_sd)
            denom = max(struct_loo_std, self._config.scale_floor)
            struct_z = float((struct_rms - struct_loo_mean) / denom)
            n_ge = int(np.count_nonzero(d_loo >= struct_rms))
            struct_p = float((1 + n_ge) / (n_null + 1))
            is_structured = bool(struct_z >= self._config.struct_threshold_z)
            eff_z = _cauchy_effective_z(z_g, self._config.axis2_cauchy_scale)
            top_struct = _top_drivers(active_names, eff_z)

        axis2_latency_ms = float((time.perf_counter() - t0) * 1000.0)
        return Axis2StructResult(
            struct_null_rms_dist=struct_rms,
            struct_null_loo_mean=struct_loo_mean,
            struct_null_loo_std=struct_loo_std,
            struct_z_score=struct_z,
            struct_empirical_p=struct_p,
            n_active_topo_dims=n_active,
            struct_threshold=float(self._config.struct_threshold_z),
            is_structured=is_structured,
            top_struct_drivers=top_struct,
            axis2_latency_ms=axis2_latency_ms,
        )

    def score(
        self,
        ghost_graph: GhostGraph,
        *,
        seed: int | None = None,
    ) -> TwoAxisOODResult:
        """Evaluate Axis 1 (Atlas distance) and Axis 2 (Rewired-Null significance) on ``ghost_graph``."""
        if not self.is_fitted:
            raise RuntimeError("TwoAxisOODDetector must be fitted before calling score().")
        t0 = time.perf_counter()
        a1 = self.score_axis1(ghost_graph)
        a2 = self.score_axis2(ghost_graph, seed=seed)
        quadrant = _classify_quadrant(
            is_ood_atlas=a1.is_ood_atlas,
            is_structured=a2.is_structured,
        )
        total_latency_ms = float((time.perf_counter() - t0) * 1000.0)

        return TwoAxisOODResult(
            atlas_nearest_k_rms_dist=a1.atlas_nearest_k_rms_dist,
            atlas_global_rms_norm=a1.atlas_global_rms_norm,
            atlas_threshold=a1.atlas_threshold,
            atlas_ood_ratio=a1.atlas_ood_ratio,
            is_ood_atlas=a1.is_ood_atlas,
            per_cluster_min_dist=a1.per_cluster_min_dist,
            per_cluster_nearest_k_dist=a1.per_cluster_nearest_k_dist,
            per_cluster_ood_ratio=a1.per_cluster_ood_ratio,
            closest_cluster=a1.closest_cluster,
            struct_null_rms_dist=a2.struct_null_rms_dist,
            struct_null_loo_mean=a2.struct_null_loo_mean,
            struct_null_loo_std=a2.struct_null_loo_std,
            struct_z_score=a2.struct_z_score,
            struct_empirical_p=a2.struct_empirical_p,
            n_active_topo_dims=a2.n_active_topo_dims,
            struct_threshold=a2.struct_threshold,
            is_structured=a2.is_structured,
            quadrant=quadrant,
            top_atlas_drivers=a1.top_atlas_drivers,
            top_struct_drivers=a2.top_struct_drivers,
            local_block_ood_ratio=a1.local_block_ood_ratio,
            geodesic_block_ood_ratio=a1.geodesic_block_ood_ratio,
            dominant_atlas_block=a1.dominant_atlas_block,
            axis1_latency_ms=a1.axis1_latency_ms,
            axis2_latency_ms=a2.axis2_latency_ms,
            total_latency_ms=total_latency_ms,
        )

    def score_batch(
        self,
        ghost_graphs: Sequence[GhostGraph],
        *,
        seed_offset: int = 0,
    ) -> list[TwoAxisOODResult]:
        """Score a sequence of ``GhostGraph`` instances with deterministic per-item seeds."""
        if (
            isinstance(ghost_graphs, (str, bytes, bytearray, Mapping))
            or not isinstance(ghost_graphs, Sequence)
            or len(ghost_graphs) == 0
        ):
            raise ValueError("ghost_graphs must be a non-empty sequence of GhostGraph instances.")
        offset = _validate_int_min(seed_offset, "seed_offset", min_value=0)
        stride = self._config.n_null_rewires + 1
        return [
            self.score(g, seed=self._config.seed + offset + idx * stride)
            for idx, g in enumerate(ghost_graphs)
        ]

    @staticmethod
    def compute_auroc(
        positive_scores: Sequence[float],
        negative_scores: Sequence[float],
    ) -> float:
        """Compute exact AUROC with midrank tie handling (pure NumPy)."""
        pos = _validate_finite_1d_scores(positive_scores, "positive_scores")
        neg = _validate_finite_1d_scores(negative_scores, "negative_scores")

        n_pos = int(pos.size)
        n_neg = int(neg.size)
        combined = np.concatenate([pos, neg], axis=0)
        is_pos = np.concatenate(
            [np.ones(n_pos, dtype=bool), np.zeros(n_neg, dtype=bool)],
            axis=0,
        )

        order = np.argsort(combined, kind="mergesort")
        sorted_vals = combined[order]
        sorted_pos = is_pos[order]

        # Assign 1-based average ranks across tie groups.
        n_total = int(sorted_vals.size)
        ranks = np.empty(n_total, dtype=np.float64)
        i = 0
        while i < n_total:
            j = i + 1
            while j < n_total and sorted_vals[j] == sorted_vals[i]:
                j += 1
            avg_rank = 0.5 * (float(i + 1) + float(j))
            ranks[i:j] = avg_rank
            i = j

        rank_sum_pos = float(np.sum(ranks[sorted_pos]))
        u_stat = rank_sum_pos - 0.5 * float(n_pos * (n_pos + 1))
        auroc = u_stat / float(n_pos * n_neg)
        return float(np.clip(auroc, 0.0, 1.0))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "config": self._config.to_dict(),
            "is_fitted": self.is_fitted,
            "feature_names": list(self._feature_names),
            "mean": None if self._mean is None else [float(v) for v in self._mean],
            "std": None if self._std is None else [float(v) for v in self._std],
            "z_atlas": None
            if self._z_atlas is None
            else [[float(v) for v in row] for row in self._z_atlas],
            "cluster_labels": None
            if self._cluster_labels is None
            else list(self._cluster_labels),
            "loo_mean": float(self._loo_mean),
            "loo_std": float(self._loo_std),
            "loo_max": float(self._loo_max),
            "loo_median": float(self._loo_median),
            "loo_mad_std": float(self._loo_mad_std),
            "atlas_threshold": float(self._atlas_threshold),
            "per_cluster_thresholds": {
                str(k): float(v) for k, v in sorted(self._per_cluster_thresholds.items())
            },
            "cluster_scalers": _serialize_cluster_scalers(self._cluster_scalers),
            "geo_feature_names": list(self._geo_feature_names),
            "geo_mean": None if self._geo_mean is None else [float(v) for v in self._geo_mean],
            "geo_std": None if self._geo_std is None else [float(v) for v in self._geo_std],
            "geo_z_atlas": None
            if self._geo_z_atlas is None
            else [[float(v) for v in row] for row in self._geo_z_atlas],
            "geo_loo_mean": float(self._geo_loo_mean),
            "geo_loo_std": float(self._geo_loo_std),
            "geo_loo_max": float(self._geo_loo_max),
            "geo_loo_median": float(self._geo_loo_median),
            "geo_loo_mad_std": float(self._geo_loo_mad_std),
            "geo_atlas_threshold": float(self._geo_atlas_threshold),
            "geo_per_cluster_thresholds": {
                str(k): float(v) for k, v in sorted(self._geo_per_cluster_thresholds.items())
            },
            "geo_cluster_scalers": _serialize_cluster_scalers(self._geo_cluster_scalers),
        }
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TwoAxisOODDetector:
        if not isinstance(payload, Mapping):
            raise ValueError("TwoAxisOODDetector payload must be a mapping.")
        cfg_raw = payload.get("config")
        cfg = (
            TwoAxisOODConfig.from_dict(cfg_raw)
            if isinstance(cfg_raw, Mapping)
            else TwoAxisOODConfig()
        )
        detector = cls(config=cfg)

        if payload.get("is_fitted", False):
            mean_raw = payload.get("mean")
            std_raw = payload.get("std")
            z_raw = payload.get("z_atlas")
            if not isinstance(mean_raw, list) or not isinstance(std_raw, list) or not isinstance(z_raw, list):
                raise ValueError("Fitted TwoAxisOODDetector payload requires mean, std, and z_atlas lists.")
            mean_arr = np.asarray(mean_raw, dtype=np.float64)
            std_arr = np.asarray(std_raw, dtype=np.float64)
            z_arr = np.asarray(z_raw, dtype=np.float64)
            if mean_arr.ndim != 1 or std_arr.ndim != 1 or mean_arr.shape != std_arr.shape:
                raise ValueError("mean and std must be 1D arrays of equal length.")
            if z_arr.ndim != 2 or z_arr.shape[0] < 2 or z_arr.shape[1] != mean_arr.shape[0]:
                raise ValueError("z_atlas must have shape (M >= 2, D) matching mean/std length.")
            if (
                not bool(np.all(np.isfinite(mean_arr)))
                or not bool(np.all(np.isfinite(std_arr)))
                or not bool(np.all(np.isfinite(z_arr)))
            ):
                raise ValueError("mean, std, and z_atlas must contain only finite values.")
            if bool(np.any(std_arr <= 0.0)):
                raise ValueError("std values must be strictly positive.")

            local_names_expected = ghost_condition_feature_names(
                cfg.condition_config,
                include_calibration=False,
                include_edge_weights=cfg.include_edge_weights,
            )
            geo_names_expected = (
                ghost_geodesic_feature_names() if cfg.include_geodesic_block else ()
            )
            names_raw = payload.get("feature_names")
            if isinstance(names_raw, list) and len(names_raw) == int(mean_arr.shape[0]):
                feat_names = tuple(_validate_non_empty_str(n, "feature_names") for n in names_raw)
            else:
                feat_names = (
                    local_names_expected
                    if detector._is_two_block
                    else (local_names_expected + geo_names_expected)
                )
                if len(feat_names) != int(mean_arr.shape[0]):
                    raise ValueError("feature_names length does not match mean dimension.")

            labels_raw = payload.get("cluster_labels")
            labels: tuple[str, ...] | None = None
            if labels_raw is not None:
                if not isinstance(labels_raw, list) or len(labels_raw) != int(z_arr.shape[0]):
                    raise ValueError("cluster_labels must match z_atlas row count.")
                labels = tuple(
                    _validate_non_empty_str(lbl, f"cluster_labels[{idx}]")
                    for idx, lbl in enumerate(labels_raw)
                )

            detector._mean = mean_arr
            detector._std = std_arr
            detector._z_atlas = z_arr
            detector._feature_names = feat_names
            detector._cluster_labels = labels
            detector._loo_mean = _validate_float(payload.get("loo_mean", 0.0), "loo_mean", min_value=0.0)
            detector._loo_std = _validate_float(payload.get("loo_std", 0.0), "loo_std", min_value=0.0)
            detector._loo_max = _validate_float(payload.get("loo_max", 0.0), "loo_max", min_value=0.0)
            detector._loo_median = _validate_float(
                payload.get("loo_median", 0.0), "loo_median", min_value=0.0
            )
            detector._loo_mad_std = _validate_float(
                payload.get("loo_mad_std", 0.0), "loo_mad_std", min_value=0.0
            )
            detector._atlas_threshold = _validate_float(
                payload.get("atlas_threshold", 0.0), "atlas_threshold", min_value=0.0
            )

            use_ci = detector._uses_cluster_independent_scaling
            cs_raw = payload.get("cluster_scalers")
            if use_ci:
                detector._cluster_scalers = _deserialize_cluster_scalers(
                    cs_raw,
                    expected_dim=int(mean_arr.shape[0]),
                    field_name="cluster_scalers",
                )
                expected_clusters = set(labels or ())
                if set(detector._cluster_scalers.keys()) != expected_clusters:
                    raise ValueError(
                        "cluster_scalers keys must match the unique cluster_labels."
                    )
                for cname, st in detector._cluster_scalers.items():
                    expected_rows = sum(1 for lbl in (labels or ()) if lbl == cname)
                    if int(st["z_atlas"].shape[0]) != expected_rows:
                        raise ValueError(
                            f"cluster_scalers[{cname!r}].z_atlas row count "
                            f"({int(st['z_atlas'].shape[0])}) does not match "
                            f"cluster_labels count ({expected_rows})."
                        )
            else:
                detector._cluster_scalers = {}

            pct_raw = payload.get("per_cluster_thresholds")
            if pct_raw is None:
                detector._per_cluster_thresholds = (
                    {k: float(st["threshold"]) for k, st in detector._cluster_scalers.items()}
                    if use_ci
                    else {}
                )
            elif isinstance(pct_raw, Mapping):
                detector._per_cluster_thresholds = {
                    _validate_non_empty_str(k, "per_cluster_thresholds key"): _validate_float(
                        v, f"per_cluster_thresholds[{k!r}]", min_value=0.0
                    )
                    for k, v in pct_raw.items()
                }
                if use_ci:
                    if set(detector._per_cluster_thresholds.keys()) != set(
                        detector._cluster_scalers.keys()
                    ):
                        raise ValueError(
                            "per_cluster_thresholds keys must match cluster_scalers keys."
                        )
                    for cname, thr in detector._per_cluster_thresholds.items():
                        st_thr = float(detector._cluster_scalers[cname]["threshold"])
                        if not math.isclose(thr, st_thr, rel_tol=1e-9, abs_tol=1e-12):
                            raise ValueError(
                                f"per_cluster_thresholds[{cname!r}] ({thr}) does not match "
                                f"cluster_scalers[{cname!r}].threshold ({st_thr})."
                            )
            else:
                raise ValueError("per_cluster_thresholds must be a mapping or None.")

            if detector._is_two_block:
                g_mean_raw = payload.get("geo_mean")
                g_std_raw = payload.get("geo_std")
                g_z_raw = payload.get("geo_z_atlas")
                if (
                    not isinstance(g_mean_raw, list)
                    or not isinstance(g_std_raw, list)
                    or not isinstance(g_z_raw, list)
                ):
                    raise ValueError(
                        "Two-block fitted TwoAxisOODDetector payload requires geo_mean, geo_std, and geo_z_atlas lists."
                    )
                g_mean_arr = np.asarray(g_mean_raw, dtype=np.float64)
                g_std_arr = np.asarray(g_std_raw, dtype=np.float64)
                g_z_arr = np.asarray(g_z_raw, dtype=np.float64)
                if g_mean_arr.ndim != 1 or g_std_arr.ndim != 1 or g_mean_arr.shape != g_std_arr.shape:
                    raise ValueError("geo_mean and geo_std must be 1D arrays of equal length.")
                if (
                    g_z_arr.ndim != 2
                    or g_z_arr.shape[0] != z_arr.shape[0]
                    or g_z_arr.shape[1] != g_mean_arr.shape[0]
                ):
                    raise ValueError(
                        "geo_z_atlas must have shape (M, D_geo) matching z_atlas rows and geo_mean length."
                    )
                if (
                    not bool(np.all(np.isfinite(g_mean_arr)))
                    or not bool(np.all(np.isfinite(g_std_arr)))
                    or not bool(np.all(np.isfinite(g_z_arr)))
                ):
                    raise ValueError("geo_mean, geo_std, and geo_z_atlas must contain only finite values.")
                if bool(np.any(g_std_arr <= 0.0)):
                    raise ValueError("geo_std values must be strictly positive.")

                g_names_raw = payload.get("geo_feature_names")
                if isinstance(g_names_raw, list) and len(g_names_raw) == int(g_mean_arr.shape[0]):
                    g_feat_names = tuple(
                        _validate_non_empty_str(n, "geo_feature_names") for n in g_names_raw
                    )
                else:
                    g_feat_names = geo_names_expected
                    if len(g_feat_names) != int(g_mean_arr.shape[0]):
                        raise ValueError("geo_feature_names length does not match geo_mean dimension.")

                detector._geo_mean = g_mean_arr
                detector._geo_std = g_std_arr
                detector._geo_z_atlas = g_z_arr
                detector._geo_feature_names = g_feat_names
                detector._geo_loo_mean = _validate_float(
                    payload.get("geo_loo_mean", 0.0), "geo_loo_mean", min_value=0.0
                )
                detector._geo_loo_std = _validate_float(
                    payload.get("geo_loo_std", 0.0), "geo_loo_std", min_value=0.0
                )
                detector._geo_loo_max = _validate_float(
                    payload.get("geo_loo_max", 0.0), "geo_loo_max", min_value=0.0
                )
                detector._geo_loo_median = _validate_float(
                    payload.get("geo_loo_median", 0.0), "geo_loo_median", min_value=0.0
                )
                detector._geo_loo_mad_std = _validate_float(
                    payload.get("geo_loo_mad_std", 0.0), "geo_loo_mad_std", min_value=0.0
                )
                detector._geo_atlas_threshold = _validate_float(
                    payload.get("geo_atlas_threshold", 0.0), "geo_atlas_threshold", min_value=0.0
                )

                g_cs_raw = payload.get("geo_cluster_scalers")
                if use_ci:
                    detector._geo_cluster_scalers = _deserialize_cluster_scalers(
                        g_cs_raw,
                        expected_dim=int(g_mean_arr.shape[0]),
                        field_name="geo_cluster_scalers",
                    )
                    if set(detector._geo_cluster_scalers.keys()) != set(labels or ()):
                        raise ValueError(
                            "geo_cluster_scalers keys must match the unique cluster_labels."
                        )
                    for cname, st in detector._geo_cluster_scalers.items():
                        expected_rows = sum(1 for lbl in (labels or ()) if lbl == cname)
                        if int(st["z_atlas"].shape[0]) != expected_rows:
                            raise ValueError(
                                f"geo_cluster_scalers[{cname!r}].z_atlas row count "
                                f"({int(st['z_atlas'].shape[0])}) does not match "
                                f"cluster_labels count ({expected_rows})."
                            )
                else:
                    detector._geo_cluster_scalers = {}

                g_pct_raw = payload.get("geo_per_cluster_thresholds")
                if g_pct_raw is None:
                    detector._geo_per_cluster_thresholds = (
                        {
                            k: float(st["threshold"])
                            for k, st in detector._geo_cluster_scalers.items()
                        }
                        if use_ci
                        else {}
                    )
                elif isinstance(g_pct_raw, Mapping):
                    detector._geo_per_cluster_thresholds = {
                        _validate_non_empty_str(
                            k, "geo_per_cluster_thresholds key"
                        ): _validate_float(
                            v, f"geo_per_cluster_thresholds[{k!r}]", min_value=0.0
                        )
                        for k, v in g_pct_raw.items()
                    }
                    if use_ci:
                        if set(detector._geo_per_cluster_thresholds.keys()) != set(
                            detector._geo_cluster_scalers.keys()
                        ):
                            raise ValueError(
                                "geo_per_cluster_thresholds keys must match geo_cluster_scalers keys."
                            )
                        for cname, thr in detector._geo_per_cluster_thresholds.items():
                            st_thr = float(detector._geo_cluster_scalers[cname]["threshold"])
                            if not math.isclose(thr, st_thr, rel_tol=1e-9, abs_tol=1e-12):
                                raise ValueError(
                                    f"geo_per_cluster_thresholds[{cname!r}] ({thr}) does not match "
                                    f"geo_cluster_scalers[{cname!r}].threshold ({st_thr})."
                                )
                else:
                    raise ValueError("geo_per_cluster_thresholds must be a mapping or None.")
        return detector

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw_json: str) -> TwoAxisOODDetector:
        if not isinstance(raw_json, str):
            raise ValueError("raw_json must be a JSON string.")
        parsed = json.loads(raw_json, parse_constant=_reject_json_constant)
        return cls.from_dict(parsed)
