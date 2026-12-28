"""Continuous and graph Anchor-Dual Sheaf-Hopfield Direct-on-Ghost substrate (Phase G-0).

Implements vectorized Gauge-RoPE cellular sheaf diffusion coupled with
input-dependent liquid time constants (LTC/CfC exponential Euler) and Modern
Hopfield associative retrieval directly on an ``ActionTypedGhostSheaf``.

Invariants
----------
- Zero bare ``assert`` statements (all checks raise explicit ``ValueError`` / ``RuntimeError``).
- Zero per-node, per-edge, or per-sample Python loops inside ``forward()``.
- ``fp32`` geometric transport and Ridge solves preserved even under ``bf16`` autocast.
- Extreme-scale (``+-1e2 .. +-1e4``) numerical stability with zero NaN/Inf.
- Exact ``safetensors`` roundtrip serialization (``max_abs_diff == 0.0``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file as safetensors_save_file
from torch import nn

from ghost.core.sheaf import ActionTypedGhostSheaf
from ghost.runtime.device import fp32_guard_context

_ALLOWED_TRANSPORT_MODES: frozenset[str] = frozenset({"gauge_rope", "scalar", "identity"})
_DENSE_KERNEL_MAX_NODES: int = 1024
_SUBSTRATE_SAFETENSORS_FORMAT: str = "ghost_sheaf_hopfield_substrate_safetensors_v1"
_EPS: float = 1e-6
_LOGIT_CLAMP: float = 50.0


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer (got {value!r}).")
    ival = int(value)
    if ival <= 0:
        raise ValueError(f"{name} must be > 0 (got {ival}).")
    return ival


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number (got {value!r}).")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r}).")
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{name} must be > 0.0 (got {fval}).")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {fval}).")
    return fval


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool (got {value!r}).")
    return value


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed.")


def _parse_json_object(raw_json: Any, label: str) -> dict[str, Any]:
    if not isinstance(raw_json, str):
        raise ValueError(f"{label} must be a JSON string (got {type(raw_json).__name__}).")
    try:
        parsed = json.loads(raw_json, parse_constant=_reject_json_constant)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid JSON in {label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must decode to a JSON object.")
    return parsed


def _as_finite_2d_tensor(
    data: np.ndarray | torch.Tensor,
    name: str,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if isinstance(data, torch.Tensor):
        if data.dtype == torch.bool or data.is_complex():
            raise ValueError(f"{name} must have real numeric dtype (got {data.dtype}).")
        tensor = data.to(dtype=dtype)
        if device is not None:
            tensor = tensor.to(device=device)
    else:
        arr = np.asarray(data)
        if arr.dtype == np.bool_ or np.iscomplexobj(arr) or not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"{name} must have real numeric dtype (got {arr.dtype}).")
        arr_f64 = np.asarray(arr, dtype=np.float64)
        if not bool(np.all(np.isfinite(arr_f64))):
            raise ValueError(f"{name} must contain only finite values.")
        arr_cast = np.array(arr_f64, dtype=np.float32 if dtype == torch.float32 else np.float64, copy=True)
        tensor = torch.from_numpy(arr_cast)
        if device is not None:
            tensor = tensor.to(device=device)
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be 2-dimensional, got shape {tuple(tensor.shape)}.")
    if tensor.shape[0] < 1 or tensor.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty, got shape {tuple(tensor.shape)}.")
    if not bool(torch.all(torch.isfinite(tensor)).item()):
        raise ValueError(f"{name} must contain only finite values (no NaN/Inf).")
    return tensor.contiguous()


def _safe_rms_norm(x: torch.Tensor, eps: float = _EPS, *, fast: bool = False) -> torch.Tensor:
    """Compute overflow-free, differentiable per-row RMS norm (smooth at zero)."""
    if fast:
        return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + (eps * eps))
    d = max(int(x.shape[-1]), 1)
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    x_scaled = x / scale
    eps_scaled = eps / scale
    rms_scaled = torch.sqrt(
        torch.sum(x_scaled * x_scaled, dim=-1, keepdim=True) / float(d) + eps_scaled * eps_scaled
    )
    return scale * rms_scaled


def _safe_l2_normalize(x: torch.Tensor, eps: float = _EPS, *, fast: bool = False) -> torch.Tensor:
    """Compute overflow-free, differentiable row-wise L2 normalization (smooth at zero)."""
    if fast:
        return x * torch.rsqrt(torch.sum(x * x, dim=-1, keepdim=True) + (eps * eps))
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    x_scaled = x / scale
    eps_scaled = eps / scale
    norm_scaled = torch.sqrt(
        torch.sum(x_scaled * x_scaled, dim=-1, keepdim=True) + eps_scaled * eps_scaled
    )
    return x_scaled / norm_scaled


def _safe_normalize_affinities(affinities: torch.Tensor) -> torch.Tensor:
    """Normalize boundary attachment weights onto the probability simplex safely."""
    aff_pos = torch.clamp(affinities, min=0.0)
    row_max = aff_pos.amax(dim=-1, keepdim=True)
    has_pos = row_max > 0.0
    safe_denom = torch.where(has_pos, row_max, torch.ones_like(row_max)).clamp_min(1e-12)
    scaled = torch.where(has_pos, aff_pos / safe_denom, torch.ones_like(aff_pos))
    row_sum = scaled.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return scaled / row_sum


def _compute_median_bandwidth(d_aa: torch.Tensor) -> float:
    """Compute standard median heuristic RBF bandwidth from strictly positive pairwise distances."""
    m = int(d_aa.shape[0])
    if m <= 1:
        return 1.0
    eye_mask = ~torch.eye(m, dtype=torch.bool, device=d_aa.device)
    off_diag = d_aa[eye_mask]
    positive = off_diag[off_diag > 1e-8]
    if positive.numel() == 0:
        return 1.0
    med = float(torch.median(positive).item())
    if not math.isfinite(med) or med <= 1e-3:
        return max(med if math.isfinite(med) else 1.0, 1e-3)
    return med


def _safe_cdist_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute overflow-safe pairwise Euclidean distances using scale-guarded cdist."""
    max_a = float(a.abs().max().item()) if a.numel() > 0 else 1.0
    max_b = float(b.abs().max().item()) if b.numel() > 0 else 1.0
    scale = max(max_a, max_b, 1.0)
    a_s = a / scale
    b_s = b / scale
    dists_s = torch.cdist(a_s, b_s, p=2.0).clamp_min(0.0)
    return dists_s * scale


def _solve_kernel_ridge_fp64(
    k_aa: torch.Tensor,
    k_qa: torch.Tensor,
    anchor_targets: torch.Tensor,
    ridge_lambda: float,
) -> torch.Tensor:
    """Solve centered closed-form Kernel Ridge Regression in float64."""
    device = k_aa.device
    k_aa_64 = k_aa.detach().to(device="cpu", dtype=torch.float64)
    k_qa_64 = k_qa.detach().to(device="cpu", dtype=torch.float64)
    y_64 = anchor_targets.detach().to(device="cpu", dtype=torch.float64)

    y_mean = y_64.mean(dim=0, keepdim=True)
    y_centered = y_64 - y_mean

    m = int(k_aa_64.shape[0])
    reg = k_aa_64 + float(ridge_lambda) * torch.eye(m, dtype=torch.float64)
    try:
        alpha = torch.linalg.solve(reg, y_centered)
    except RuntimeError:
        alpha = torch.linalg.lstsq(reg, y_centered).solution

    pred_64 = k_qa_64 @ alpha + y_mean
    if not bool(torch.all(torch.isfinite(pred_64)).item()):
        raise RuntimeError("Kernel ridge solve produced non-finite predictions.")
    return pred_64.to(device=device, dtype=torch.float32)


def _build_spectral_anchor_states(
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_weights: np.ndarray,
    n_nodes: int,
    stalk_dim: int,
    seed: int,
) -> np.ndarray:
    """Build deterministic gauge-fixed spectral anchor states purely from the Ghost graph."""
    rng = np.random.default_rng(seed)
    if n_nodes <= _DENSE_KERNEL_MAX_NODES:
        adj = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        np.add.at(adj, (edge_src, edge_dst), edge_weights)
        adj_sym = 0.5 * (adj + adj.T)
        deg = np.sum(adj_sym, axis=1)
        inv_sqrt_deg = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
        norm_adj = (inv_sqrt_deg[:, None] * adj_sym) * inv_sqrt_deg[None, :]
        eigvals, eigvecs = np.linalg.eigh(norm_adj)
        order = np.argsort(eigvals)[::-1]
        eigvecs = eigvecs[:, order]
        eigvals = eigvals[order]

        # Skip the trivial constant eigenvector (index 0) when enough non-trivial modes exist.
        start = 1 if n_nodes > stalk_dim else 0
        avail = max(0, n_nodes - start)
        take = min(avail, stalk_dim)
        coords = np.zeros((n_nodes, stalk_dim), dtype=np.float64)
        if take > 0:
            selected = eigvecs[:, start : start + take].copy()
            # Deterministic sign convention: largest-magnitude entry in each column is positive.
            max_idx = np.argmax(np.abs(selected), axis=0)
            col_signs = np.where(selected[max_idx, np.arange(take)] >= 0.0, 1.0, -1.0)
            selected *= col_signs[None, :]
            # Weight by mild heat-kernel decay exp(-0.5 * (1 - lambda)) so smooth modes dominate.
            mode_weights = np.exp(-0.5 * np.maximum(1.0 - eigvals[start : start + take], 0.0))
            coords[:, :take] = selected * mode_weights[None, :]
        if take < stalk_dim:
            pad_cols = rng.standard_normal((n_nodes, stalk_dim - take)).astype(np.float64)
            coords[:, take:] = 0.1 * pad_cols
    else:
        # Large-graph fallback: diffused seeded orthogonal features without dense eigendecomposition.
        deg = np.zeros(n_nodes, dtype=np.float64)
        np.add.at(deg, edge_src, edge_weights)
        norm_w = edge_weights / np.maximum(deg[edge_src], 1e-12)
        coords = rng.standard_normal((n_nodes, stalk_dim)).astype(np.float64)
        for _ in range(4):
            nxt = np.zeros_like(coords)
            np.add.at(nxt, edge_src, norm_w[:, None] * coords[edge_dst])
            isolated = deg <= 1e-12
            if bool(np.any(isolated)):
                nxt[isolated] = coords[isolated]
            coords = 0.5 * coords + 0.5 * nxt

    # Standardize to unit RMS per entry across the anchor set.
    coords = coords - np.mean(coords, axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(coords * coords)))
    if rms > 1e-12:
        coords = coords / rms
    return np.ascontiguousarray(coords, dtype=np.float32)


def _project_anchor_coords_to_stalk(
    anchor_coords: np.ndarray,
    stalk_dim: int,
    seed: int,
) -> np.ndarray:
    """Deterministically project external anchor coordinates (M, d_state) into (M, stalk_dim)."""
    x = np.asarray(anchor_coords, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError(f"anchor_coords must have shape (M >= 1, d_state >= 1), got {x.shape}.")
    if not bool(np.all(np.isfinite(x))):
        raise ValueError("anchor_coords must contain only finite values.")

    n_nodes, d_state = x.shape
    mean = np.mean(x, axis=0, keepdims=True)
    std = np.std(x, axis=0, keepdims=True)
    safe_std = np.where(std > _EPS, std, 1.0)
    x_std = (x - mean) / safe_std

    if d_state == stalk_dim:
        projected = x_std.copy()
    elif d_state < stalk_dim:
        rng = np.random.default_rng(seed)
        g = rng.standard_normal((stalk_dim, d_state)).astype(np.float64)
        q, r = np.linalg.qr(g, mode="reduced")
        signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
        proj = (q * signs[None, :]).T  # (d_state, stalk_dim), rows orthonormal
        projected = x_std @ proj
    else:
        u, s, _ = np.linalg.svd(x_std, full_matrices=False)
        take = min(stalk_dim, u.shape[1])
        u_take = u[:, :take].copy()
        max_idx = np.argmax(np.abs(u_take), axis=0)
        col_signs = np.where(u_take[max_idx, np.arange(take)] >= 0.0, 1.0, -1.0)
        u_take *= col_signs[None, :]
        projected = np.zeros((n_nodes, stalk_dim), dtype=np.float64)
        projected[:, :take] = u_take * s[:take][None, :]

    rms = float(np.sqrt(np.mean(projected * projected)))
    if rms > 1e-12:
        projected = projected / rms
    return np.ascontiguousarray(projected, dtype=np.float32)


@dataclass(frozen=True)
class SheafHopfieldConfig:
    """Frozen configuration for ``SheafHopfieldSubstrate``."""

    n_steps: int = 6
    dt: float = 0.25
    sheaf_weight: float = 1.0
    hopfield_beta: float = 4.0
    hopfield_weight: float = 0.5
    liquid_alpha: float = 0.5
    transport_mode: str = "gauge_rope"
    use_dense_kernel: bool = True
    cache_anchor_trajectory: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_steps", _validate_positive_int(self.n_steps, "n_steps"))
        object.__setattr__(self, "dt", _validate_finite_float(self.dt, "dt", strictly_positive=True))
        object.__setattr__(
            self,
            "sheaf_weight",
            _validate_finite_float(self.sheaf_weight, "sheaf_weight", min_value=0.0),
        )
        object.__setattr__(
            self,
            "hopfield_beta",
            _validate_finite_float(self.hopfield_beta, "hopfield_beta", strictly_positive=True),
        )
        object.__setattr__(
            self,
            "hopfield_weight",
            _validate_finite_float(self.hopfield_weight, "hopfield_weight", min_value=0.0),
        )
        object.__setattr__(
            self,
            "liquid_alpha",
            _validate_finite_float(self.liquid_alpha, "liquid_alpha", min_value=0.0),
        )
        if not isinstance(self.transport_mode, str) or self.transport_mode not in _ALLOWED_TRANSPORT_MODES:
            raise ValueError(
                f"transport_mode must be one of {sorted(_ALLOWED_TRANSPORT_MODES)} "
                f"(got {self.transport_mode!r})."
            )
        object.__setattr__(
            self,
            "use_dense_kernel",
            _validate_bool(self.use_dense_kernel, "use_dense_kernel"),
        )
        object.__setattr__(
            self,
            "cache_anchor_trajectory",
            _validate_bool(self.cache_anchor_trajectory, "cache_anchor_trajectory"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_steps": self.n_steps,
            "dt": self.dt,
            "sheaf_weight": self.sheaf_weight,
            "hopfield_beta": self.hopfield_beta,
            "hopfield_weight": self.hopfield_weight,
            "liquid_alpha": self.liquid_alpha,
            "transport_mode": self.transport_mode,
            "use_dense_kernel": self.use_dense_kernel,
            "cache_anchor_trajectory": self.cache_anchor_trajectory,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SheafHopfieldConfig:
        if not isinstance(payload, Mapping):
            raise ValueError("SheafHopfieldConfig payload must be a mapping.")
        required = (
            "n_steps",
            "dt",
            "sheaf_weight",
            "hopfield_beta",
            "hopfield_weight",
            "liquid_alpha",
            "transport_mode",
            "use_dense_kernel",
        )
        for key in required:
            if key not in payload:
                raise ValueError(f"Missing required SheafHopfieldConfig field: {key!r}.")
        return cls(
            n_steps=payload["n_steps"],
            dt=payload["dt"],
            sheaf_weight=payload["sheaf_weight"],
            hopfield_beta=payload["hopfield_beta"],
            hopfield_weight=payload["hopfield_weight"],
            liquid_alpha=payload["liquid_alpha"],
            transport_mode=payload["transport_mode"],
            use_dense_kernel=payload["use_dense_kernel"],
            cache_anchor_trajectory=payload.get("cache_anchor_trajectory", True),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw_json: str) -> SheafHopfieldConfig:
        return cls.from_dict(_parse_json_object(raw_json, "SheafHopfieldConfig"))


@dataclass(frozen=True)
class Mode1ExecutionResult:
    """Outputs of pure 0-backprop Mode 1 execution on ``SheafHopfieldSubstrate``."""

    predictions: torch.Tensor
    query_states: torch.Tensor
    anchor_states: torch.Tensor
    query_beliefs: torch.Tensor
    sigma: float
    ridge_lambda: float

    def to_numpy(self) -> dict[str, Any]:
        return {
            "predictions": self.predictions.detach().cpu().to(dtype=torch.float32).numpy(),
            "query_states": self.query_states.detach().cpu().to(dtype=torch.float32).numpy(),
            "anchor_states": self.anchor_states.detach().cpu().to(dtype=torch.float32).numpy(),
            "query_beliefs": self.query_beliefs.detach().cpu().to(dtype=torch.float32).numpy(),
            "sigma": self.sigma,
            "ridge_lambda": self.ridge_lambda,
        }


@dataclass(frozen=True)
class RawKernelBaselineResult:
    """Outputs of the Trap-1 fair raw-input kernel Ridge baseline."""

    predictions: torch.Tensor
    sigma: float
    ridge_lambda: float

    def to_numpy(self) -> dict[str, Any]:
        return {
            "predictions": self.predictions.detach().cpu().to(dtype=torch.float32).numpy(),
            "sigma": self.sigma,
            "ridge_lambda": self.ridge_lambda,
        }


class SheafHopfieldSubstrate(nn.Module):
    """Anchor-Dual Direct-on-Ghost Sheaf + Liquid + Modern Hopfield substrate."""

    def __init__(
        self,
        sheaf: ActionTypedGhostSheaf,
        anchor_coords: np.ndarray | torch.Tensor | None = None,
        *,
        anchor_targets: np.ndarray | torch.Tensor | None = None,
        config: SheafHopfieldConfig | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if not isinstance(sheaf, ActionTypedGhostSheaf):
            raise ValueError(
                f"sheaf must be an ActionTypedGhostSheaf instance (got {type(sheaf).__name__})."
            )
        if config is not None and not isinstance(config, SheafHopfieldConfig):
            raise ValueError(
                f"config must be a SheafHopfieldConfig instance or None (got {type(config).__name__})."
            )
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError(f"seed must be an integer (got {seed!r}).")

        self._config = SheafHopfieldConfig() if config is None else config
        self._world_id: str = sheaf.world_id
        self._n_nodes: int = int(sheaf.n_nodes)
        self._n_edges: int = int(sheaf.n_edges)
        self._stalk_dim: int = int(sheaf.stalk_dim)
        self._seed: int = int(seed)
        self._use_dense: bool = bool(
            self._config.use_dense_kernel and self._n_nodes <= _DENSE_KERNEL_MAX_NODES
        )

        if self._config.transport_mode == "gauge_rope" and (self._stalk_dim % 2 != 0):
            raise ValueError(
                f"stalk_dim ({self._stalk_dim}) must be even when transport_mode='gauge_rope'."
            )
        d_pairs = self._stalk_dim // 2

        edge_src_np = np.asarray(sheaf.edge_src, dtype=np.int64)
        edge_dst_np = np.asarray(sheaf.edge_dst, dtype=np.int64)
        edge_w_np = np.asarray(sheaf.edge_weights, dtype=np.float64)

        deg = np.zeros(self._n_nodes, dtype=np.float64)
        np.add.at(deg, edge_src_np, edge_w_np)
        isolated_np = (deg <= 1e-12).astype(np.float32)
        norm_w_np = (edge_w_np / np.maximum(deg[edge_src_np], 1e-12)).astype(np.float32)

        if sheaf.edge_angles is not None:
            angles_np = np.asarray(sheaf.edge_angles, dtype=np.float64)
            if angles_np.shape != (self._n_edges, d_pairs):
                raise ValueError(
                    f"sheaf.edge_angles shape {angles_np.shape} does not match "
                    f"({self._n_edges}, {d_pairs})."
                )
        else:
            angles_np = np.zeros((self._n_edges, d_pairs), dtype=np.float64)

        cos_np = np.cos(angles_np).astype(np.float32)
        sin_np = np.sin(angles_np).astype(np.float32)

        if sheaf.node_tau is not None:
            tau_np = np.clip(np.asarray(sheaf.node_tau, dtype=np.float64), 1e-3, 1e3).astype(np.float32)
        else:
            tau_np = np.ones(self._n_nodes, dtype=np.float32)

        if anchor_coords is not None:
            coords_arr = (
                anchor_coords.detach().cpu().to(dtype=torch.float64).numpy()
                if isinstance(anchor_coords, torch.Tensor)
                else np.asarray(anchor_coords, dtype=np.float64)
            )
            if coords_arr.ndim != 2 or coords_arr.shape[0] != self._n_nodes:
                raise ValueError(
                    f"anchor_coords must have shape ({self._n_nodes}, d_state), got {coords_arr.shape}."
                )
            anchor_states_np = _project_anchor_coords_to_stalk(coords_arr, self._stalk_dim, self._seed)
        else:
            anchor_states_np = _build_spectral_anchor_states(
                edge_src_np,
                edge_dst_np,
                edge_w_np,
                self._n_nodes,
                self._stalk_dim,
                self._seed,
            )

        if anchor_targets is not None:
            t_tensor = _as_finite_2d_tensor(anchor_targets, "anchor_targets", dtype=torch.float32)
            if int(t_tensor.shape[0]) != self._n_nodes:
                raise ValueError(
                    f"anchor_targets rows ({t_tensor.shape[0]}) must match n_nodes ({self._n_nodes})."
                )
            self._has_anchor_targets = True
            anchor_targets_t = t_tensor.cpu().contiguous()
        else:
            self._has_anchor_targets = False
            anchor_targets_t = torch.empty((0, 0), dtype=torch.float32)

        self.register_buffer("edge_src", torch.from_numpy(edge_src_np.copy()))
        self.register_buffer("edge_dst", torch.from_numpy(edge_dst_np.copy()))
        self.register_buffer("edge_weights", torch.from_numpy(edge_w_np.astype(np.float32)))
        self.register_buffer("norm_edge_weights", torch.from_numpy(norm_w_np))
        self.register_buffer("isolated_mask", torch.from_numpy(isolated_np))
        self.register_buffer("edge_angles", torch.from_numpy(angles_np.astype(np.float32)))
        self.register_buffer("edge_cos", torch.from_numpy(cos_np))
        self.register_buffer("edge_sin", torch.from_numpy(sin_np))
        self.register_buffer("node_tau", torch.from_numpy(tau_np))
        self.register_buffer("anchor_states", torch.from_numpy(anchor_states_np))
        self.register_buffer("anchor_targets", anchor_targets_t)

        # Precompute dense M x M operators when M <= 1024 and use_dense_kernel=True.
        if self._use_dense:
            dense_adj = np.zeros((self._n_nodes, self._n_nodes), dtype=np.float64)
            np.add.at(dense_adj, (edge_src_np, edge_dst_np), norm_w_np.astype(np.float64))
            iso_idx = np.flatnonzero(isolated_np > 0.5)
            if iso_idx.size > 0:
                dense_adj[iso_idx, iso_idx] = 1.0

            dense_cos = np.zeros((d_pairs, self._n_nodes, self._n_nodes), dtype=np.float64)
            dense_sin = np.zeros((d_pairs, self._n_nodes, self._n_nodes), dtype=np.float64)
            w_cos = (norm_w_np[:, None].astype(np.float64) * np.cos(angles_np)).T  # (d_pairs, E)
            w_sin = (norm_w_np[:, None].astype(np.float64) * np.sin(angles_np)).T  # (d_pairs, E)
            for k in range(d_pairs):
                np.add.at(dense_cos[k], (edge_src_np, edge_dst_np), w_cos[k])
                np.add.at(dense_sin[k], (edge_src_np, edge_dst_np), w_sin[k])
                if iso_idx.size > 0:
                    dense_cos[k, iso_idx, iso_idx] = 1.0

            self.register_buffer("dense_adj", torch.from_numpy(dense_adj.astype(np.float32)))
            self.register_buffer("dense_rope_cos", torch.from_numpy(dense_cos.astype(np.float32)))
            self.register_buffer("dense_rope_sin", torch.from_numpy(dense_sin.astype(np.float32)))
        else:
            self.register_buffer("dense_adj", torch.empty((0, 0), dtype=torch.float32))
            self.register_buffer("dense_rope_cos", torch.empty((0, 0, 0), dtype=torch.float32))
            self.register_buffer("dense_rope_sin", torch.empty((0, 0, 0), dtype=torch.float32))

        self._register_anchor_trajectory_cache()

    @classmethod
    def _from_serialized_buffers(
        cls,
        *,
        world_id: str,
        n_nodes: int,
        n_edges: int,
        stalk_dim: int,
        seed: int,
        has_anchor_targets: bool,
        config: SheafHopfieldConfig,
        tensors: Mapping[str, torch.Tensor],
    ) -> SheafHopfieldSubstrate:
        inst = cls.__new__(cls)
        nn.Module.__init__(inst)
        inst._config = config
        inst._world_id = world_id
        inst._n_nodes = n_nodes
        inst._n_edges = n_edges
        inst._stalk_dim = stalk_dim
        inst._seed = seed
        inst._has_anchor_targets = has_anchor_targets
        inst._use_dense = bool(config.use_dense_kernel and n_nodes <= _DENSE_KERNEL_MAX_NODES)

        expected_keys = (
            "edge_src",
            "edge_dst",
            "edge_weights",
            "norm_edge_weights",
            "isolated_mask",
            "edge_angles",
            "edge_cos",
            "edge_sin",
            "node_tau",
            "anchor_states",
            "anchor_targets",
            "dense_adj",
            "dense_rope_cos",
            "dense_rope_sin",
        )
        for key in expected_keys:
            if key not in tensors:
                raise ValueError(f"Serialized SheafHopfieldSubstrate is missing tensor {key!r}.")
            inst.register_buffer(key, tensors[key].detach().cpu().contiguous().clone())
        inst._register_anchor_trajectory_cache()
        return inst

    @torch.no_grad()
    def _register_anchor_trajectory_cache(self) -> None:
        """Precompute batch-independent anchor sheaf trajectory ``(t_h, h_next, h_next_unit)``.

        Because the anchor manifold evolution depends strictly on the frozen Ghost
        graph and ``anchor_states`` (zero dependence on query batch inputs),
        precomputing it eliminates all ``(d/2, M, M)`` 3D ``bmm`` calls from
        ``forward_states_with_beliefs`` with exact mathematical equivalence.
        Registered as ``persistent=False`` buffers to preserve exact v1
        ``safetensors`` schema compatibility.
        """
        if not self._config.cache_anchor_trajectory:
            self.register_buffer(
                "cached_t_h", torch.empty((0, 0, 0), dtype=torch.float32), persistent=False
            )
            self.register_buffer(
                "cached_h_next", torch.empty((0, 0, 0), dtype=torch.float32), persistent=False
            )
            self.register_buffer(
                "cached_h_next_unit_t", torch.empty((0, 0, 0), dtype=torch.float32), persistent=False
            )
            return

        h = self.anchor_states.detach().to(dtype=torch.float32)
        tau0 = self.node_tau.detach().to(dtype=torch.float32)
        w_sheaf = float(self._config.sheaf_weight)
        dt = float(self._config.dt)
        alpha = float(self._config.liquid_alpha)

        t_h_steps: list[torch.Tensor] = []
        h_next_steps: list[torch.Tensor] = []
        h_unit_t_steps: list[torch.Tensor] = []

        for _ in range(self._config.n_steps):
            t_h = self._apply_sheaf_operator(h)
            if w_sheaf > 0.0 and self._config.transport_mode != "identity":
                h_energy = torch.log1p(_safe_rms_norm(t_h - h).squeeze(-1))
                tau_h = tau0 / (1.0 + alpha * torch.sigmoid(h_energy))
                gamma_h = (
                    1.0 - torch.exp((-dt * w_sheaf / tau_h).clamp(min=-50.0, max=0.0))
                ).unsqueeze(-1)
                h_next = (1.0 - gamma_h) * h + gamma_h * t_h
            else:
                h_next = h
            t_h_steps.append(t_h.contiguous())
            h_next_steps.append(h_next.contiguous())
            h_unit_t_steps.append(_safe_l2_normalize(h_next).transpose(0, 1).contiguous())
            h = h_next

        self.register_buffer("cached_t_h", torch.stack(t_h_steps, dim=0), persistent=False)
        self.register_buffer("cached_h_next", torch.stack(h_next_steps, dim=0), persistent=False)
        self.register_buffer(
            "cached_h_next_unit_t", torch.stack(h_unit_t_steps, dim=0), persistent=False
        )

    @property
    def config(self) -> SheafHopfieldConfig:
        return self._config

    @property
    def world_id(self) -> str:
        return self._world_id

    @property
    def n_nodes(self) -> int:
        return self._n_nodes

    @property
    def n_edges(self) -> int:
        return self._n_edges

    @property
    def stalk_dim(self) -> int:
        return self._stalk_dim

    def _apply_sheaf_operator(self, h: torch.Tensor) -> torch.Tensor:
        """Apply one vectorized sheaf neighbor aggregation operator to ``h`` of shape ``(M, d)``."""
        mode = self._config.transport_mode
        if mode == "identity":
            return h

        if mode == "scalar":
            if self._use_dense and self.dense_adj.numel() > 0:
                return self.dense_adj @ h
            h_dst = h.index_select(0, self.edge_dst)
            weighted = h_dst * self.norm_edge_weights.unsqueeze(-1)
            out = torch.zeros_like(h)
            out.index_add_(0, self.edge_src, weighted)
            return out + self.isolated_mask.unsqueeze(-1) * h

        # mode == "gauge_rope": O(Ed) paired 2x2 rotations or dense (d/2, M, M) batched GEMM.
        if self._use_dense and self.dense_rope_cos.numel() > 0:
            h0 = h[:, 0::2].transpose(0, 1).unsqueeze(-1)  # (d/2, M, 1)
            h1 = h[:, 1::2].transpose(0, 1).unsqueeze(-1)  # (d/2, M, 1)
            rot0 = torch.bmm(self.dense_rope_cos, h0) - torch.bmm(self.dense_rope_sin, h1)
            rot1 = torch.bmm(self.dense_rope_sin, h0) + torch.bmm(self.dense_rope_cos, h1)
            rot0 = rot0.squeeze(-1).transpose(0, 1)  # (M, d/2)
            rot1 = rot1.squeeze(-1).transpose(0, 1)  # (M, d/2)
            return torch.stack((rot0, rot1), dim=-1).reshape(h.shape)

        h_dst = h.index_select(0, self.edge_dst)
        h0 = h_dst[:, 0::2]
        h1 = h_dst[:, 1::2]
        rot0 = self.edge_cos * h0 - self.edge_sin * h1
        rot1 = self.edge_sin * h0 + self.edge_cos * h1
        rot = torch.stack((rot0, rot1), dim=-1).reshape(h_dst.shape)
        rot = rot * self.norm_edge_weights.unsqueeze(-1)
        out = torch.zeros_like(h)
        out.index_add_(0, self.edge_src, rot)
        return out + self.isolated_mask.unsqueeze(-1) * h

    def _diffuse_beliefs(self, p: torch.Tensor) -> torch.Tensor:
        """Diffuse batch beliefs ``p`` of shape ``(B, M)`` one step along the Ghost graph."""
        if self._config.transport_mode == "identity":
            return p
        if self._use_dense and self.dense_adj.numel() > 0:
            return p @ self.dense_adj
        contrib = p.index_select(1, self.edge_src) * self.norm_edge_weights.unsqueeze(0)
        out = torch.zeros_like(p)
        out.index_add_(1, self.edge_dst, contrib)
        return out + p * self.isolated_mask.unsqueeze(0)

    def _apply_scalar_graph_op(self, node_signal: torch.Tensor) -> torch.Tensor:
        """Apply one row-normalized scalar Ghost graph averaging step ``P @ X`` for ``(M, D)``."""
        if self._config.transport_mode == "identity":
            return node_signal
        if self._use_dense and self.dense_adj.numel() > 0:
            return self.dense_adj @ node_signal
        x_dst = node_signal.index_select(0, self.edge_dst)
        weighted = x_dst * self.norm_edge_weights.unsqueeze(-1)
        out = torch.zeros_like(node_signal)
        out.index_add_(0, self.edge_src, weighted)
        return out + self.isolated_mask.unsqueeze(-1) * node_signal

    def _hopfield_retrieve(
        self,
        queries: torch.Tensor,
        memories: torch.Tensor,
        *,
        memories_unit_t: torch.Tensor | None = None,
        fast_norm: bool = False,
    ) -> torch.Tensor:
        """Modern Hopfield softmax retrieval with overflow-free cosine-scaled logits."""
        q_norm = _safe_l2_normalize(queries, fast=fast_norm)
        m_norm_t = (
            memories_unit_t
            if memories_unit_t is not None
            else _safe_l2_normalize(memories, fast=fast_norm).transpose(0, 1)
        )
        logits = (self._config.hopfield_beta * (q_norm @ m_norm_t)).clamp(
            min=-_LOGIT_CLAMP,
            max=_LOGIT_CLAMP,
        )
        attn = F.softmax(logits, dim=-1)
        return attn @ memories

    def forward_states_with_beliefs(
        self,
        query_states: torch.Tensor,
        query_affinities: torch.Tensor,
        *,
        compute_final_beliefs: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run ``n_steps`` of coupled Sheaf + Liquid + Hopfield relaxation, returning ``(states, beliefs)``."""
        if not isinstance(query_states, torch.Tensor):
            raise ValueError(f"query_states must be a torch.Tensor (got {type(query_states).__name__}).")
        if not isinstance(query_affinities, torch.Tensor):
            raise ValueError(
                f"query_affinities must be a torch.Tensor (got {type(query_affinities).__name__})."
            )
        if query_states.ndim != 2 or int(query_states.shape[1]) != self._stalk_dim:
            raise ValueError(
                f"query_states must have shape (B, {self._stalk_dim}), got {tuple(query_states.shape)}."
            )
        if query_affinities.ndim != 2 or int(query_affinities.shape[1]) != self._n_nodes:
            raise ValueError(
                f"query_affinities must have shape (B, {self._n_nodes}), "
                f"got {tuple(query_affinities.shape)}."
            )
        if int(query_states.shape[0]) != int(query_affinities.shape[0]):
            raise ValueError(
                f"Batch size mismatch: query_states has {query_states.shape[0]}, "
                f"query_affinities has {query_affinities.shape[0]}."
            )
        if int(query_states.shape[0]) < 1:
            raise ValueError("Batch size must be >= 1.")

        dev_type = query_states.device.type if query_states.device.type in ("cpu", "cuda", "mps") else "cpu"
        with fp32_guard_context(dev_type):
            x = query_states.to(dtype=torch.float32)
            p = _safe_normalize_affinities(query_affinities.to(dtype=torch.float32))
            tau0 = self.node_tau.to(device=x.device, dtype=torch.float32)

            w_sheaf = float(self._config.sheaf_weight)
            w_hop = float(self._config.hopfield_weight)
            w_total = w_sheaf + w_hop
            dt = float(self._config.dt)
            alpha = float(self._config.liquid_alpha)
            n_steps = self._config.n_steps
            diffuse_beliefs = bool(w_sheaf > 0.0 and self._config.transport_mode != "identity")
            neg_dt_wt = -dt * w_total
            neg_dt_ws = -dt * w_sheaf
            inv_wt = (1.0 / w_total) if w_total > 0.0 else 0.0
            c_sheaf = w_sheaf * inv_wt
            c_hop = w_hop * inv_wt

            use_cache = bool(
                self._config.cache_anchor_trajectory
                and self.cached_t_h.numel() > 0
                and int(self.cached_t_h.shape[0]) == n_steps
            )
            h = None if use_cache else self.anchor_states.to(device=x.device, dtype=torch.float32)
            # Single entry-point range check (convex relaxation keeps |x| bounded across steps).
            fast_norm = bool((x.detach().abs().max() <= 1e10).item())

            for step_idx in range(n_steps):
                # 1. Anchor manifold Sheaf-Hopfield step on H (M, d)
                if use_cache:
                    t_h = self.cached_t_h[step_idx]
                    h_next = self.cached_h_next[step_idx]
                    h_next_unit_t = self.cached_h_next_unit_t[step_idx]
                else:
                    if h is None:
                        raise RuntimeError("Uncached anchor trajectory state is unexpectedly None.")
                    t_h = self._apply_sheaf_operator(h)
                    if diffuse_beliefs:
                        h_energy = torch.log1p(_safe_rms_norm(t_h - h).squeeze(-1))
                        tau_h = tau0 / (1.0 + alpha * torch.sigmoid(h_energy))
                        gamma_h = (
                            1.0 - torch.exp((neg_dt_ws / tau_h).clamp(min=-50.0, max=0.0))
                        ).unsqueeze(-1)
                        h_next = (1.0 - gamma_h) * h + gamma_h * t_h
                    else:
                        h_next = h
                    h_next_unit_t = None
                    h = h_next

                # 2. Query-Ghost coupling: sheaf target + Modern Hopfield attractor
                s_sheaf = p @ t_h
                s_hop = self._hopfield_retrieve(
                    x, h_next, memories_unit_t=h_next_unit_t, fast_norm=fast_norm
                )

                # Liquid time-constant modulation tau_q(x, u) = tau0_q / (1 + alpha * sigmoid(energy))
                tau0_q = (p @ tau0).unsqueeze(-1).clamp_min(1e-3)
                q_energy = torch.log1p(_safe_rms_norm(x - s_sheaf, fast=fast_norm))
                inv_tau_q = (1.0 + alpha * torch.sigmoid(q_energy)) / tau0_q

                if w_total > 0.0:
                    x_eq = c_sheaf * s_sheaf + c_hop * s_hop
                    decay = torch.exp((neg_dt_wt * inv_tau_q).clamp(min=-50.0, max=0.0))
                    x = decay * x + (1.0 - decay) * x_eq

                # Skip belief diffusion on the very last step when caller does not need final beliefs
                # (exact bit-identical query state x; eliminates 1/n_steps of belief matmuls).
                if diffuse_beliefs and (compute_final_beliefs or step_idx + 1 < n_steps):
                    p_diff = self._diffuse_beliefs(p)
                    eta_p = 1.0 - torch.exp((neg_dt_ws * inv_tau_q).clamp(min=-50.0, max=0.0))
                    p = (1.0 - eta_p) * p + eta_p * p_diff
                    # p is already a convex combination of simplex rows; fast L1 renormalization suffices.
                    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)

            return x, p

    def forward_states(
        self,
        query_states: torch.Tensor,
        query_affinities: torch.Tensor,
    ) -> torch.Tensor:
        """Run ``n_steps`` of coupled Sheaf-Hopfield relaxation and return final query states ``(B, d)``."""
        states, _ = self.forward_states_with_beliefs(
            query_states, query_affinities, compute_final_beliefs=False
        )
        return states

    def forward(
        self,
        query_states: torch.Tensor,
        query_affinities: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_states(query_states, query_affinities)

    def _standardize_pair(
        self,
        anchor_inputs: np.ndarray | torch.Tensor,
        query_inputs: np.ndarray | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.anchor_states.device
        u_anc = _as_finite_2d_tensor(anchor_inputs, "anchor_inputs", device=device, dtype=torch.float32)
        u_qry = _as_finite_2d_tensor(query_inputs, "query_inputs", device=device, dtype=torch.float32)
        if int(u_anc.shape[0]) != self._n_nodes:
            raise ValueError(
                f"anchor_inputs rows ({u_anc.shape[0]}) must match substrate n_nodes ({self._n_nodes})."
            )
        if int(u_anc.shape[1]) != int(u_qry.shape[1]):
            raise ValueError(
                f"Feature dim mismatch: anchor_inputs has {u_anc.shape[1]}, "
                f"query_inputs has {u_qry.shape[1]}."
            )
        # Strictly compute statistics from anchor_inputs only (zero query leakage).
        mean = u_anc.mean(dim=0, keepdim=True)
        std = u_anc.std(dim=0, unbiased=False, keepdim=True)
        safe_std = torch.where(std > _EPS, std, torch.ones_like(std))
        return (u_anc - mean) / safe_std, (u_qry - mean) / safe_std

    @torch.no_grad()
    def evaluate_raw_input_kernel_baseline(
        self,
        anchor_inputs: np.ndarray | torch.Tensor,
        anchor_targets: np.ndarray | torch.Tensor | None,
        query_inputs: np.ndarray | torch.Tensor,
        *,
        sigma: float | None = None,
        ridge_lambda: float = 1e-3,
    ) -> RawKernelBaselineResult:
        """Trap-1 fair control: exact RBF Kernel Ridge directly on raw inputs without Ghost propagation."""
        ridge_val = _validate_finite_float(ridge_lambda, "ridge_lambda", strictly_positive=True)
        if sigma is not None:
            sigma_val = _validate_finite_float(sigma, "sigma", strictly_positive=True)
        else:
            sigma_val = None

        device = self.anchor_states.device
        targets_src = self.anchor_targets if anchor_targets is None else anchor_targets
        if targets_src is None or (isinstance(targets_src, torch.Tensor) and targets_src.numel() == 0):
            raise ValueError("anchor_targets must be provided (or set during initialization).")
        y_anc = _as_finite_2d_tensor(targets_src, "anchor_targets", device=device, dtype=torch.float32)
        if int(y_anc.shape[0]) != self._n_nodes:
            raise ValueError(
                f"anchor_targets rows ({y_anc.shape[0]}) must match n_nodes ({self._n_nodes})."
            )

        dev_type = device.type if device.type in ("cpu", "cuda", "mps") else "cpu"
        with fp32_guard_context(dev_type):
            u_anc, u_qry = self._standardize_pair(anchor_inputs, query_inputs)
            d_aa = _safe_cdist_fp32(u_anc, u_anc)
            d_qa = _safe_cdist_fp32(u_qry, u_anc)
            resolved_sigma = _compute_median_bandwidth(d_aa) if sigma_val is None else sigma_val
            inv_2s2 = 0.5 / (resolved_sigma * resolved_sigma)
            k_aa = torch.exp((-inv_2s2 * (d_aa * d_aa)).clamp(min=-_LOGIT_CLAMP, max=0.0))
            k_qa = torch.exp((-inv_2s2 * (d_qa * d_qa)).clamp(min=-_LOGIT_CLAMP, max=0.0))
            preds = _solve_kernel_ridge_fp64(k_aa, k_qa, y_anc, ridge_val)

        return RawKernelBaselineResult(
            predictions=preds,
            sigma=float(resolved_sigma),
            ridge_lambda=float(ridge_val),
        )

    @torch.no_grad()
    def execute_mode1_zero_grad(
        self,
        anchor_inputs: np.ndarray | torch.Tensor,
        anchor_targets: np.ndarray | torch.Tensor | None,
        query_inputs: np.ndarray | torch.Tensor,
        *,
        sigma: float | None = None,
        ridge_lambda: float = 1e-3,
    ) -> Mode1ExecutionResult:
        """Pure 0-backprop Mode 1 execution directly on the Ghost manifold."""
        ridge_val = _validate_finite_float(ridge_lambda, "ridge_lambda", strictly_positive=True)
        if sigma is not None:
            sigma_val = _validate_finite_float(sigma, "sigma", strictly_positive=True)
        else:
            sigma_val = None

        device = self.anchor_states.device
        targets_src = self.anchor_targets if anchor_targets is None else anchor_targets
        if targets_src is None or (isinstance(targets_src, torch.Tensor) and targets_src.numel() == 0):
            raise ValueError("anchor_targets must be provided (or set during initialization).")
        y_anc = _as_finite_2d_tensor(targets_src, "anchor_targets", device=device, dtype=torch.float32)
        if int(y_anc.shape[0]) != self._n_nodes:
            raise ValueError(
                f"anchor_targets rows ({y_anc.shape[0]}) must match n_nodes ({self._n_nodes})."
            )

        dev_type = device.type if device.type in ("cpu", "cuda", "mps") else "cpu"
        with fp32_guard_context(dev_type):
            u_anc, u_qry = self._standardize_pair(anchor_inputs, query_inputs)

            # 0-grad Ghost Dirichlet smoothness screening & manifold anchor denoising
            # (strictly uses anchor_inputs + Ghost graph; zero label or query leakage).
            if self._config.transport_mode != "identity" and self._config.sheaf_weight > 0.0:
                p_u_anc = self._apply_scalar_graph_op(u_anc)
                signal_var = torch.mean(u_anc * u_anc, dim=0).clamp_min(_EPS)
                dirichlet = (torch.mean((u_anc - p_u_anc) ** 2, dim=0) / signal_var).clamp(
                    min=0.0, max=20.0
                )
                feat_weights = torch.exp(-2.0 * dirichlet).clamp(min=0.05, max=1.0)
                u_anc_smooth = u_anc
                for _ in range(2):
                    u_anc_smooth = 0.5 * u_anc_smooth + 0.5 * self._apply_scalar_graph_op(u_anc_smooth)
                u_anc_eff = u_anc_smooth * feat_weights.unsqueeze(0)
                u_qry_eff = u_qry * feat_weights.unsqueeze(0)
            else:
                u_anc_eff = u_anc
                u_qry_eff = u_qry

            d_aa = _safe_cdist_fp32(u_anc_eff, u_anc_eff)
            d_qa = _safe_cdist_fp32(u_qry_eff, u_anc_eff)
            resolved_sigma = _compute_median_bandwidth(d_aa) if sigma_val is None else sigma_val
            inv_2s2 = 0.5 / (resolved_sigma * resolved_sigma)

            # Non-learned boundary RBF affinities onto Ghost anchors.
            k_aa_raw = torch.exp((-inv_2s2 * (d_aa * d_aa)).clamp(min=-_LOGIT_CLAMP, max=0.0))
            k_qa_raw = torch.exp((-inv_2s2 * (d_qa * d_qa)).clamp(min=-_LOGIT_CLAMP, max=0.0))
            p_anc_0 = _safe_normalize_affinities(k_aa_raw)
            p_qry_0 = _safe_normalize_affinities(k_qa_raw)

            # Project attachments onto Ghost stalk states and relax directly on the Ghost.
            a_states = self.anchor_states.to(dtype=torch.float32)
            x_anc_0 = p_anc_0 @ a_states
            x_qry_0 = p_qry_0 @ a_states
            z_anc, p_anc_k = self.forward_states_with_beliefs(x_anc_0, p_anc_0)
            z_qry, p_qry_k = self.forward_states_with_beliefs(x_qry_0, p_qry_0)

            # Ghost-propagated manifold kernel combining relaxed stalk RBF and diffused belief overlap.
            dz_aa = _safe_cdist_fp32(z_anc, z_anc)
            dz_qa = _safe_cdist_fp32(z_qry, z_anc)
            sigma_z = _compute_median_bandwidth(dz_aa)
            inv_2sz2 = 0.5 / (sigma_z * sigma_z)
            kz_aa = torch.exp((-inv_2sz2 * (dz_aa * dz_aa)).clamp(min=-_LOGIT_CLAMP, max=0.0))
            kz_qa = torch.exp((-inv_2sz2 * (dz_qa * dz_qa)).clamp(min=-_LOGIT_CLAMP, max=0.0))

            p_anc_unit = _safe_l2_normalize(p_anc_k)
            p_qry_unit = _safe_l2_normalize(p_qry_k)
            kp_aa = (p_anc_unit @ p_anc_unit.transpose(0, 1)).clamp(min=0.0, max=1.0)
            kp_qa = (p_qry_unit @ p_anc_unit.transpose(0, 1)).clamp(min=0.0, max=1.0)

            k_ghost_aa = 0.5 * kz_aa + 0.5 * kp_aa
            k_ghost_qa = 0.5 * kz_qa + 0.5 * kp_qa
            preds = _solve_kernel_ridge_fp64(k_ghost_aa, k_ghost_qa, y_anc, ridge_val)

        return Mode1ExecutionResult(
            predictions=preds,
            query_states=z_qry,
            anchor_states=z_anc,
            query_beliefs=p_qry_k,
            sigma=float(resolved_sigma),
            ridge_lambda=float(ridge_val),
        )

    def save_substrate_safetensors(self, path: str | Path) -> Path:
        """Serialize substrate buffers and config atomically to ``safetensors``."""
        return save_substrate_safetensors(self, path)

    @classmethod
    def load_substrate_safetensors(cls, path: str | Path) -> SheafHopfieldSubstrate:
        """Load a ``SheafHopfieldSubstrate`` from ``safetensors`` with exact roundtrip fidelity."""
        return load_substrate_safetensors(path)


def save_substrate_safetensors(
    substrate: SheafHopfieldSubstrate,
    path: str | Path,
) -> Path:
    """Save a ``SheafHopfieldSubstrate`` strictly via ``safetensors``."""
    if not isinstance(substrate, SheafHopfieldSubstrate):
        raise ValueError(
            f"substrate must be a SheafHopfieldSubstrate instance (got {type(substrate).__name__})."
        )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {}
    for key, val in substrate.state_dict().items():
        tensor = val.detach().cpu().contiguous().clone()
        if tensor.is_floating_point() and tensor.numel() > 0:
            if not bool(torch.all(torch.isfinite(tensor)).item()):
                raise ValueError(f"Buffer {key!r} contains non-finite values.")
        tensors[key] = tensor

    metadata = {
        "format": _SUBSTRATE_SAFETENSORS_FORMAT,
        "world_id": substrate.world_id,
        "n_nodes": str(substrate.n_nodes),
        "n_edges": str(substrate.n_edges),
        "stalk_dim": str(substrate.stalk_dim),
        "seed": str(substrate._seed),
        "has_anchor_targets": "1" if substrate._has_anchor_targets else "0",
        "config_json": substrate.config.to_json(),
    }
    safetensors_save_file(tensors, str(out_path), metadata=metadata)
    return out_path


def load_substrate_safetensors(path: str | Path) -> SheafHopfieldSubstrate:
    """Load a ``SheafHopfieldSubstrate`` from ``safetensors`` with strict validation."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Substrate safetensors file not found: {in_path}")

    try:
        with safe_open(str(in_path), framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
            if meta.get("format") != _SUBSTRATE_SAFETENSORS_FORMAT:
                raise ValueError(
                    f"Unexpected safetensors format {meta.get('format')!r} "
                    f"(expected {_SUBSTRATE_SAFETENSORS_FORMAT!r})."
                )
            config = SheafHopfieldConfig.from_json(meta.get("config_json", ""))
            world_id = str(meta.get("world_id", ""))
            if not world_id.strip():
                raise ValueError("Serialized substrate metadata has empty world_id.")
            n_nodes = _validate_positive_int(int(meta["n_nodes"]), "n_nodes")
            n_edges = _validate_positive_int(int(meta["n_edges"]), "n_edges")
            stalk_dim = _validate_positive_int(int(meta["stalk_dim"]), "stalk_dim")
            seed = int(meta["seed"])
            has_targets = meta.get("has_anchor_targets") == "1"

            tensors: dict[str, torch.Tensor] = {}
            for key in handle.keys():
                t = handle.get_tensor(key)
                if t.is_floating_point() and t.numel() > 0:
                    if not bool(torch.all(torch.isfinite(t)).item()):
                        raise ValueError(f"Loaded tensor {key!r} contains non-finite values.")
                tensors[key] = t
    except SafetensorError as exc:
        raise ValueError(f"Failed to read safetensors file {in_path}: {exc}") from exc

    return SheafHopfieldSubstrate._from_serialized_buffers(
        world_id=world_id,
        n_nodes=n_nodes,
        n_edges=n_edges,
        stalk_dim=stalk_dim,
        seed=seed,
        has_anchor_targets=has_targets,
        config=config,
        tensors=tensors,
    )
