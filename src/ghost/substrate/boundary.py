"""Mode 2 Frozen-Ghost Trunk Replacement boundary adapters (Phase G-0, Phase U-3.5 compatible).

Quarantines modality/task distortion strictly in thin trainable boundary slices
while keeping the Ghost manifold interior (``SheafHopfieldSubstrate`` or
``ActionTypedSheafExecutor``) and optional harmonic anchored ``OutputHead``
completely frozen.

Invariants
----------
- Zero bare ``assert`` statements (all checks raise ``ValueError`` / ``RuntimeError``).
- Strictly verifies ``all(not p.requires_grad for p in model.substrate.parameters())``
  when ``freeze_substrate=True``.
- Reuses ``build_frozen_anchored_output_head(..., basis="harmonic")`` from
  ``ghost.genesis.canonical_corpus`` for apples-to-apples Phase U-3.5 ``direct_metric``.
- Extreme-scale (``+-1e2 .. +-1e4``) forward & backward numerical stability.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ghost.genesis.canonical_corpus import build_frozen_anchored_output_head
from ghost.genesis.weight_codec import OutputHead
from ghost.runtime.device import fp32_guard_context
from ghost.substrate.action_transport import ActionTypedSheafExecutor
from ghost.substrate.sheaf_hopfield import SheafHopfieldSubstrate

_ALLOWED_TASK_TYPES: frozenset[str] = frozenset({"regression", "classification"})
_ALLOWED_BOUNDARY_MODES: frozenset[str] = frozenset({"mlp", "geometric"})
_ATTACH_LOGIT_CLAMP: float = 30.0
_HOPFIELD_LOGIT_CLAMP: float = 50.0
_INPUT_SCALE_CLAMP: float = 1e4
_EPS: float = 1e-6


def _validate_positive_int(value: Any, name: str, *, min_value: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {min_value} (got {value!r}).")
    ival = int(value)
    if ival < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {ival}).")
    return ival


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool (got {value!r}).")
    return value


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


@dataclass(frozen=True)
class GhostSubstrateTrunkConfig:
    """Frozen configuration for ``GhostSubstrateTrunkModel``."""

    input_dim: int
    stalk_dim: int = 32
    output_dim: int = 1
    hidden_dim: int = 64
    task_type: str = "regression"
    use_anchored_harmonic_head: bool = True
    freeze_substrate: bool = True
    output_head_seed: int = 0
    output_head_scale: float | None = None
    use_input_norm: bool = True
    use_target_norm: bool = False
    residual_scale: float = 0.25
    boundary_mode: str = "mlp"
    use_input_boundary: bool = True
    use_hopfield_readout: bool = False
    hopfield_readout_beta: float = 8.0
    geometric_smooth_steps: int = 2
    dirichlet_reg_weight: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_dim", _validate_positive_int(self.input_dim, "input_dim"))
        object.__setattr__(
            self, "stalk_dim", _validate_positive_int(self.stalk_dim, "stalk_dim", min_value=2)
        )
        object.__setattr__(self, "output_dim", _validate_positive_int(self.output_dim, "output_dim"))
        object.__setattr__(self, "hidden_dim", _validate_positive_int(self.hidden_dim, "hidden_dim"))
        if not isinstance(self.task_type, str) or self.task_type not in _ALLOWED_TASK_TYPES:
            raise ValueError(
                f"task_type must be one of {sorted(_ALLOWED_TASK_TYPES)} (got {self.task_type!r})."
            )
        object.__setattr__(
            self,
            "use_anchored_harmonic_head",
            _validate_bool(self.use_anchored_harmonic_head, "use_anchored_harmonic_head"),
        )
        object.__setattr__(
            self, "freeze_substrate", _validate_bool(self.freeze_substrate, "freeze_substrate")
        )
        if isinstance(self.output_head_seed, bool) or not isinstance(
            self.output_head_seed, (int, np.integer)
        ):
            raise ValueError(f"output_head_seed must be an integer (got {self.output_head_seed!r}).")
        object.__setattr__(self, "output_head_seed", int(self.output_head_seed))
        if self.output_head_scale is not None:
            object.__setattr__(
                self,
                "output_head_scale",
                _validate_finite_float(
                    self.output_head_scale, "output_head_scale", strictly_positive=True
                ),
            )
        object.__setattr__(
            self, "use_input_norm", _validate_bool(self.use_input_norm, "use_input_norm")
        )
        object.__setattr__(
            self, "use_target_norm", _validate_bool(self.use_target_norm, "use_target_norm")
        )
        if self.task_type == "classification" and self.use_target_norm:
            raise ValueError("use_target_norm=True is forbidden when task_type='classification'.")
        object.__setattr__(
            self,
            "residual_scale",
            _validate_finite_float(self.residual_scale, "residual_scale", min_value=0.0),
        )
        if (
            not isinstance(self.boundary_mode, str)
            or self.boundary_mode not in _ALLOWED_BOUNDARY_MODES
        ):
            raise ValueError(
                f"boundary_mode must be one of {sorted(_ALLOWED_BOUNDARY_MODES)} "
                f"(got {self.boundary_mode!r})."
            )
        object.__setattr__(
            self,
            "use_input_boundary",
            _validate_bool(self.use_input_boundary, "use_input_boundary"),
        )
        object.__setattr__(
            self,
            "use_hopfield_readout",
            _validate_bool(self.use_hopfield_readout, "use_hopfield_readout"),
        )
        object.__setattr__(
            self,
            "hopfield_readout_beta",
            _validate_finite_float(
                self.hopfield_readout_beta, "hopfield_readout_beta", strictly_positive=True
            ),
        )
        object.__setattr__(
            self,
            "geometric_smooth_steps",
            _validate_positive_int(
                self.geometric_smooth_steps, "geometric_smooth_steps", min_value=0
            ),
        )
        object.__setattr__(
            self,
            "dirichlet_reg_weight",
            _validate_finite_float(
                self.dirichlet_reg_weight, "dirichlet_reg_weight", min_value=0.0
            ),
        )

    @property
    def resolved_output_head_scale(self) -> float:
        if self.output_head_scale is not None:
            return float(self.output_head_scale)
        return 2.0 if self.output_dim > self.stalk_dim else 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "stalk_dim": self.stalk_dim,
            "output_dim": self.output_dim,
            "hidden_dim": self.hidden_dim,
            "task_type": self.task_type,
            "use_anchored_harmonic_head": self.use_anchored_harmonic_head,
            "freeze_substrate": self.freeze_substrate,
            "output_head_seed": self.output_head_seed,
            "output_head_scale": self.output_head_scale,
            "use_input_norm": self.use_input_norm,
            "use_target_norm": self.use_target_norm,
            "residual_scale": self.residual_scale,
            "boundary_mode": self.boundary_mode,
            "use_input_boundary": self.use_input_boundary,
            "use_hopfield_readout": self.use_hopfield_readout,
            "hopfield_readout_beta": self.hopfield_readout_beta,
            "geometric_smooth_steps": self.geometric_smooth_steps,
            "dirichlet_reg_weight": self.dirichlet_reg_weight,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> GhostSubstrateTrunkConfig:
        if not isinstance(payload, Mapping):
            raise ValueError("GhostSubstrateTrunkConfig payload must be a mapping.")
        required = ("input_dim", "stalk_dim", "output_dim", "hidden_dim", "task_type")
        for key in required:
            if key not in payload:
                raise ValueError(f"Missing required GhostSubstrateTrunkConfig field: {key!r}.")
        return cls(
            input_dim=payload["input_dim"],
            stalk_dim=payload["stalk_dim"],
            output_dim=payload["output_dim"],
            hidden_dim=payload["hidden_dim"],
            task_type=payload["task_type"],
            use_anchored_harmonic_head=payload.get("use_anchored_harmonic_head", True),
            freeze_substrate=payload.get("freeze_substrate", True),
            output_head_seed=payload.get("output_head_seed", 0),
            output_head_scale=payload.get("output_head_scale", None),
            use_input_norm=payload.get("use_input_norm", True),
            use_target_norm=payload.get("use_target_norm", False),
            residual_scale=payload.get("residual_scale", 0.25),
            boundary_mode=payload.get("boundary_mode", "mlp"),
            use_input_boundary=payload.get("use_input_boundary", True),
            use_hopfield_readout=payload.get("use_hopfield_readout", False),
            hopfield_readout_beta=payload.get("hopfield_readout_beta", 8.0),
            geometric_smooth_steps=payload.get("geometric_smooth_steps", 2),
            dirichlet_reg_weight=payload.get("dirichlet_reg_weight", 0.0),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw_json: str) -> GhostSubstrateTrunkConfig:
        return cls.from_dict(_parse_json_object(raw_json, "GhostSubstrateTrunkConfig"))


class InputBoundaryAdapter(nn.Module):
    """Thin boundary encoder projecting raw/distorted inputs into Ghost state + attachment logits."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        stalk_dim: int,
        n_attach: int,
        *,
        use_input_norm: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = _validate_positive_int(input_dim, "input_dim")
        self.hidden_dim = _validate_positive_int(hidden_dim, "hidden_dim")
        self.stalk_dim = _validate_positive_int(stalk_dim, "stalk_dim", min_value=2)
        self.n_attach = _validate_positive_int(n_attach, "n_attach")
        self.use_input_norm = _validate_bool(use_input_norm, "use_input_norm")

        self.fc1 = nn.Linear(self.input_dim, self.hidden_dim)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.state_head = nn.Linear(self.hidden_dim, self.stalk_dim)
        self.attach_head = nn.Linear(self.hidden_dim, self.n_attach)

        if self.use_input_norm:
            self.register_buffer("input_mean", torch.zeros(self.input_dim, dtype=torch.float32))
            self.register_buffer("input_std", torch.ones(self.input_dim, dtype=torch.float32))

    def set_input_stats(
        self,
        mean: np.ndarray | torch.Tensor,
        std: np.ndarray | torch.Tensor,
    ) -> None:
        """Set per-feature standardization statistics strictly from training inputs."""
        if not self.use_input_norm:
            raise ValueError("Cannot set input stats when use_input_norm=False.")
        mean_arr = (
            mean.detach().cpu().to(dtype=torch.float64).numpy()
            if isinstance(mean, torch.Tensor)
            else np.asarray(mean, dtype=np.float64)
        )
        std_arr = (
            std.detach().cpu().to(dtype=torch.float64).numpy()
            if isinstance(std, torch.Tensor)
            else np.asarray(std, dtype=np.float64)
        )
        if mean_arr.shape != (self.input_dim,) or std_arr.shape != (self.input_dim,):
            raise ValueError(
                f"mean and std must have shape ({self.input_dim},), "
                f"got {mean_arr.shape} and {std_arr.shape}."
            )
        if not (bool(np.all(np.isfinite(mean_arr))) and bool(np.all(np.isfinite(std_arr)))):
            raise ValueError("mean and std must contain only finite values.")
        safe_std = np.where(std_arr > _EPS, std_arr, 1.0)
        with torch.no_grad():
            self.input_mean.copy_(
                torch.from_numpy(mean_arr.astype(np.float32)).to(
                    device=self.input_mean.device, dtype=self.input_mean.dtype
                )
            )
            self.input_std.copy_(
                torch.from_numpy(safe_std.astype(np.float32)).to(
                    device=self.input_std.device, dtype=self.input_std.dtype
                )
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(x, torch.Tensor):
            raise ValueError(f"x must be a torch.Tensor (got {type(x).__name__}).")
        if x.ndim == 3:
            # Sequence pooling adapter: mean across sequence axis.
            x_in = x.mean(dim=1)
        elif x.ndim == 2:
            x_in = x
        else:
            raise ValueError(f"Expected 2D (B, D) or 3D (B, T, D) input, got shape {tuple(x.shape)}.")
        if int(x_in.shape[-1]) != self.input_dim:
            raise ValueError(
                f"Expected last dimension {self.input_dim}, got shape {tuple(x_in.shape)}."
            )

        h = x_in.to(dtype=self.fc1.weight.dtype)
        if self.use_input_norm:
            h = (h - self.input_mean.to(dtype=h.dtype)) / self.input_std.to(dtype=h.dtype).clamp_min(_EPS)
        h = torch.clamp(h, min=-_INPUT_SCALE_CLAMP, max=_INPUT_SCALE_CLAMP)
        h = self.norm(self.act(self.fc1(h)))
        state_delta = torch.tanh(self.state_head(h))
        attach_logits = self.attach_head(h).clamp(min=-_ATTACH_LOGIT_CLAMP, max=_ATTACH_LOGIT_CLAMP)
        return state_delta, attach_logits


class GeometricAttachmentBoundary(nn.Module):
    """Bypass-proof geometric boundary adapter using a thin learned diagonal metric + anchor RBF kernel.

    Replaces the unconstrained ``Linear(hidden, M)`` MLP attachment head with
    strictly ``input_dim + 1`` trainable parameters (per-feature metric weights
    and RBF bandwidth), anchoring query attachments strictly to Ghost anchor
    geometry smoothed over the frozen Ghost graph.
    """

    def __init__(
        self,
        input_dim: int,
        n_attach: int,
        *,
        use_input_norm: bool = True,
        smooth_steps: int = 2,
    ) -> None:
        super().__init__()
        self.input_dim = _validate_positive_int(input_dim, "input_dim")
        self.n_attach = _validate_positive_int(n_attach, "n_attach")
        self.use_input_norm = _validate_bool(use_input_norm, "use_input_norm")
        self.smooth_steps = _validate_positive_int(smooth_steps, "smooth_steps", min_value=0)

        # Strictly thin trainable metric: input_dim feature gates + 1 scalar bandwidth.
        self.raw_feature_weights = nn.Parameter(torch.zeros(self.input_dim, dtype=torch.float32))
        self.raw_bandwidth = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        self.register_buffer("input_mean", torch.zeros(self.input_dim, dtype=torch.float32))
        self.register_buffer("input_std", torch.ones(self.input_dim, dtype=torch.float32))
        self.register_buffer(
            "anchor_inputs_raw", torch.zeros((self.n_attach, self.input_dim), dtype=torch.float32)
        )
        self.register_buffer(
            "anchor_inputs_smooth",
            torch.zeros((self.n_attach, self.input_dim), dtype=torch.float32),
        )
        self._anchors_initialized: bool = False

    def set_input_stats(
        self,
        mean: np.ndarray | torch.Tensor,
        std: np.ndarray | torch.Tensor,
    ) -> None:
        """Set per-feature standardization statistics strictly from training/anchor inputs."""
        mean_arr = (
            mean.detach().cpu().to(dtype=torch.float64).numpy()
            if isinstance(mean, torch.Tensor)
            else np.asarray(mean, dtype=np.float64)
        )
        std_arr = (
            std.detach().cpu().to(dtype=torch.float64).numpy()
            if isinstance(std, torch.Tensor)
            else np.asarray(std, dtype=np.float64)
        )
        if mean_arr.shape != (self.input_dim,) or std_arr.shape != (self.input_dim,):
            raise ValueError(
                f"mean and std must have shape ({self.input_dim},), "
                f"got {mean_arr.shape} and {std_arr.shape}."
            )
        if not (bool(np.all(np.isfinite(mean_arr))) and bool(np.all(np.isfinite(std_arr)))):
            raise ValueError("mean and std must contain only finite values.")
        safe_std = np.where(std_arr > _EPS, std_arr, 1.0)
        with torch.no_grad():
            self.input_mean.copy_(
                torch.from_numpy(mean_arr.astype(np.float32)).to(
                    device=self.input_mean.device, dtype=self.input_mean.dtype
                )
            )
            self.input_std.copy_(
                torch.from_numpy(safe_std.astype(np.float32)).to(
                    device=self.input_std.device, dtype=self.input_std.dtype
                )
            )

    @torch.no_grad()
    def set_geometric_anchors(
        self,
        anchor_inputs: np.ndarray | torch.Tensor,
        substrate: SheafHopfieldSubstrate,
    ) -> None:
        """Bind unlabeled Ghost anchor inputs and smooth them strictly along the frozen Ghost graph."""
        if not isinstance(substrate, SheafHopfieldSubstrate):
            raise ValueError("substrate must be a SheafHopfieldSubstrate for geometric attachment.")
        arr = (
            anchor_inputs.detach().cpu().to(dtype=torch.float64).numpy()
            if isinstance(anchor_inputs, torch.Tensor)
            else np.asarray(anchor_inputs, dtype=np.float64)
        )
        if arr.ndim != 2 or arr.shape != (self.n_attach, self.input_dim):
            raise ValueError(
                f"anchor_inputs must have shape ({self.n_attach}, {self.input_dim}), got {arr.shape}."
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("anchor_inputs must contain only finite values.")

        dev = self.anchor_inputs_raw.device
        u_raw = torch.from_numpy(arr.astype(np.float32)).to(device=dev, dtype=torch.float32)
        if self.use_input_norm:
            u_std = (u_raw - self.input_mean.to(device=dev)) / self.input_std.to(device=dev).clamp_min(_EPS)
        else:
            u_std = u_raw
        u_std = torch.clamp(u_std, min=-_INPUT_SCALE_CLAMP, max=_INPUT_SCALE_CLAMP)

        # Graph-denoised anchor features: coherent on matched Ghost, scrambled on rewired/swapped nulls.
        u_smooth = u_std
        for _ in range(self.smooth_steps):
            u_smooth = 0.5 * u_smooth + 0.5 * substrate._apply_scalar_graph_op(u_smooth)

        self.anchor_inputs_raw.copy_(u_std)
        self.anchor_inputs_smooth.copy_(u_smooth)
        self._anchors_initialized = True

        # Initialize feature weights from unlabeled Ghost Dirichlet smoothness (symmetric across nulls).
        p_u = substrate._apply_scalar_graph_op(u_std)
        sig_var = torch.mean(u_std * u_std, dim=0).clamp_min(_EPS)
        dirichlet = (torch.mean((u_std - p_u) ** 2, dim=0) / sig_var).clamp(min=0.0, max=20.0)
        init_w = torch.exp(-2.0 * dirichlet).clamp(min=0.05, max=0.95)
        # Invert sigmoid so sigmoid(raw_feature_weights) == init_w.
        self.raw_feature_weights.copy_(torch.log(init_w / (1.0 - init_w)))

        # Initialize bandwidth from median pairwise distance of weighted smoothed anchors (matches Mode 1).
        u_eff = u_smooth * init_w.unsqueeze(0)
        dists = torch.cdist(u_eff, u_eff, p=2.0)
        eye_mask = ~torch.eye(self.n_attach, dtype=torch.bool, device=dev)
        pos = dists[eye_mask]
        pos = pos[pos > 1e-6]
        med = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
        med = max(min(med, 50.0), 0.25)
        # Invert softplus: log(exp(med) - 1)
        inv_sp = med if med > 20.0 else math.log(max(math.expm1(med), 1e-6))
        self.raw_bandwidth.fill_(inv_sp)

    def feature_weights(self) -> torch.Tensor:
        """Return bounded per-feature metric weights in ``(0, 1)``."""
        return torch.sigmoid(self.raw_feature_weights)

    def bandwidth(self) -> torch.Tensor:
        """Return strictly positive RBF kernel bandwidth."""
        return F.softplus(self.raw_bandwidth).clamp(min=0.1, max=100.0)

    def dirichlet_smoothness_loss(self, substrate: SheafHopfieldSubstrate) -> torch.Tensor:
        """Normalized Ghost-graph Dirichlet energy of metric-weighted unlabeled anchor inputs."""
        if not self._anchors_initialized:
            return torch.zeros((), dtype=torch.float32, device=self.raw_feature_weights.device)
        w = self.feature_weights().to(dtype=torch.float32)
        u_w = self.anchor_inputs_raw.to(dtype=torch.float32) * w.unsqueeze(0)
        p_u_w = substrate._apply_scalar_graph_op(u_w)
        num = torch.mean((u_w - p_u_w) ** 2)
        den = torch.mean(u_w * u_w).clamp_min(_EPS)
        return num / den

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute geometric RBF attachment logits ``(B, M)`` onto Ghost anchors."""
        if not isinstance(x, torch.Tensor):
            raise ValueError(f"x must be a torch.Tensor (got {type(x).__name__}).")
        if x.ndim == 3:
            x_in = x.mean(dim=1)
        elif x.ndim == 2:
            x_in = x
        else:
            raise ValueError(f"Expected 2D (B, D) or 3D (B, T, D) input, got shape {tuple(x.shape)}.")
        if int(x_in.shape[-1]) != self.input_dim:
            raise ValueError(
                f"Expected last dimension {self.input_dim}, got shape {tuple(x_in.shape)}."
            )
        if not self._anchors_initialized:
            raise RuntimeError(
                "GeometricAttachmentBoundary requires set_geometric_anchors() before forward()."
            )

        h = x_in.to(dtype=torch.float32)
        if self.use_input_norm:
            h = (h - self.input_mean.to(dtype=torch.float32)) / self.input_std.to(
                dtype=torch.float32
            ).clamp_min(_EPS)
        h = torch.clamp(h, min=-_INPUT_SCALE_CLAMP, max=_INPUT_SCALE_CLAMP)

        w = self.feature_weights().to(dtype=torch.float32)
        u_q = h * w.unsqueeze(0)
        u_a = self.anchor_inputs_smooth.to(dtype=torch.float32) * w.unsqueeze(0)

        # Fast scale-guarded squared Euclidean distance via a single SGEMM.
        u_q_sq = torch.sum(u_q * u_q, dim=-1, keepdim=True)
        u_a_sq = torch.sum(u_a * u_a, dim=-1).unsqueeze(0)
        d2 = (u_q_sq + u_a_sq - 2.0 * (u_q @ u_a.transpose(0, 1))).clamp_min(0.0)

        bw = self.bandwidth().to(dtype=torch.float32)
        logits = (-0.5 * d2 / (bw * bw)).clamp(min=-_ATTACH_LOGIT_CLAMP, max=0.0)
        return logits


class GhostSubstrateTrunkModel(nn.Module):
    """Mode 2 Frozen-Ghost Trunk Replacement model compatible with Phase U-3.5 evaluation."""

    def __init__(
        self,
        substrate: SheafHopfieldSubstrate | ActionTypedSheafExecutor,
        config: GhostSubstrateTrunkConfig,
    ) -> None:
        super().__init__()
        if not isinstance(substrate, (SheafHopfieldSubstrate, ActionTypedSheafExecutor)):
            raise ValueError(
                "substrate must be a SheafHopfieldSubstrate or ActionTypedSheafExecutor "
                f"(got {type(substrate).__name__})."
            )
        if not isinstance(config, GhostSubstrateTrunkConfig):
            raise ValueError(
                f"config must be a GhostSubstrateTrunkConfig (got {type(config).__name__})."
            )
        if int(substrate.stalk_dim) != config.stalk_dim:
            raise ValueError(
                f"config.stalk_dim ({config.stalk_dim}) must match "
                f"substrate.stalk_dim ({substrate.stalk_dim})."
            )

        self._config = config
        self._is_action_substrate = isinstance(substrate, ActionTypedSheafExecutor)
        n_attach = int(substrate.n_nodes)

        self.input_boundary: InputBoundaryAdapter | None = None
        self.geometric_boundary: GeometricAttachmentBoundary | None = None
        if config.use_input_boundary:
            if config.boundary_mode == "geometric":
                if self._is_action_substrate:
                    raise ValueError(
                        "boundary_mode='geometric' requires SheafHopfieldSubstrate."
                    )
                self.geometric_boundary = GeometricAttachmentBoundary(
                    input_dim=config.input_dim,
                    n_attach=n_attach,
                    use_input_norm=config.use_input_norm,
                    smooth_steps=config.geometric_smooth_steps,
                )
            else:
                self.input_boundary = InputBoundaryAdapter(
                    input_dim=config.input_dim,
                    hidden_dim=config.hidden_dim,
                    stalk_dim=config.stalk_dim,
                    n_attach=n_attach,
                    use_input_norm=config.use_input_norm,
                )

        self.substrate: SheafHopfieldSubstrate | ActionTypedSheafExecutor = substrate

        # 0-parameter frozen per-eigenmode stalk standardization for SheafHopfieldSubstrate
        # (equalizes ~100x scale spread across spectral modes without adding parameters or batch stats).
        if not self._is_action_substrate and config.boundary_mode == "geometric":
            ref_h = (
                substrate.cached_h_next[-1].detach().to(dtype=torch.float32)
                if hasattr(substrate, "cached_h_next") and substrate.cached_h_next.numel() > 0
                else substrate.anchor_states.detach().to(dtype=torch.float32)
            )
            h_mean = ref_h.mean(dim=0, keepdim=True)
            h_std = ref_h.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-2)
            self.register_buffer("stalk_norm_mean", h_mean.contiguous(), persistent=False)
            self.register_buffer("stalk_norm_inv_std", (1.0 / h_std).contiguous(), persistent=False)
            self._use_stalk_whiten = True
        else:
            self.register_buffer(
                "stalk_norm_mean", torch.empty((0, 0), dtype=torch.float32), persistent=False
            )
            self.register_buffer(
                "stalk_norm_inv_std", torch.empty((0, 0), dtype=torch.float32), persistent=False
            )
            self._use_stalk_whiten = False

        # Thin linear gauge slice aligning intrinsic Ghost stalk frame to canonical OutputHead frame.
        self.gauge_align = nn.Linear(config.stalk_dim, config.stalk_dim)

        # Optional 0-parameter frozen Modern Hopfield associative readout residual branch.
        self.hopfield_align: nn.Linear | None = None
        if config.use_hopfield_readout:
            anc = substrate.anchor_states.detach().to(dtype=torch.float32)
            anc_unit_t = (
                anc * torch.rsqrt(torch.sum(anc * anc, dim=-1, keepdim=True) + (_EPS * _EPS))
            ).transpose(0, 1).contiguous()
            self.register_buffer("hopfield_anchor_unit_t", anc_unit_t, persistent=False)
            self.hopfield_align = nn.Linear(n_attach, config.stalk_dim, bias=False)
            nn.init.normal_(self.hopfield_align.weight, mean=0.0, std=0.02)
        else:
            self.register_buffer(
                "hopfield_anchor_unit_t", torch.empty((0, 0), dtype=torch.float32), persistent=False
            )

        if config.use_anchored_harmonic_head:
            self.output_head: OutputHead = build_frozen_anchored_output_head(
                latent_dim=config.stalk_dim,
                output_dim=config.output_dim,
                seed=config.output_head_seed,
                task_type=config.task_type,
                use_target_norm=config.use_target_norm,
                scale=config.resolved_output_head_scale,
                basis="harmonic",
            )
        else:
            self.output_head = OutputHead(
                latent_dim=config.stalk_dim,
                output_dim=config.output_dim,
                task_type=config.task_type,
                use_target_norm=config.use_target_norm,
            )

        if config.freeze_substrate:
            for param in self.substrate.parameters():
                param.requires_grad_(False)
            self.substrate.eval()
            self.verify_frozen_substrate_contract()

    @property
    def config(self) -> GhostSubstrateTrunkConfig:
        return self._config

    def train(self, mode: bool = True) -> GhostSubstrateTrunkModel:
        super().train(mode)
        if self._config.freeze_substrate:
            self.substrate.eval()
        if self._config.use_anchored_harmonic_head:
            self.output_head.eval()
        return self

    def verify_frozen_substrate_contract(self) -> None:
        """Raise ``RuntimeError`` if ``freeze_substrate=True`` and any substrate parameter is trainable."""
        if not self._config.freeze_substrate:
            return
        trainable = [
            name for name, p in self.substrate.named_parameters() if p.requires_grad
        ]
        if trainable:
            raise RuntimeError(
                f"Frozen-substrate contract violated: trainable parameters found inside substrate: {trainable}."
            )

    def trainable_boundary_parameters(self) -> list[nn.Parameter]:
        """Return trainable boundary parameters while enforcing the frozen-substrate contract."""
        self.verify_frozen_substrate_contract()
        sub_param_ids = {id(p) for p in self.substrate.parameters()}
        params: list[nn.Parameter] = []
        for param in self.parameters():
            if not param.requires_grad:
                continue
            if self._config.freeze_substrate and id(param) in sub_param_ids:
                raise RuntimeError("Substrate parameter unexpectedly marked requires_grad=True.")
            params.append(param)
        return params

    def parameter_count_summary(self) -> dict[str, int]:
        """Return exact parameter & buffer counts for Mode 2 hardware/boundary telemetry."""
        self.verify_frozen_substrate_contract()
        trainable_boundary = sum(p.numel() for p in self.trainable_boundary_parameters())
        frozen_substrate_params = sum(
            p.numel() for p in self.substrate.parameters() if not p.requires_grad
        )
        frozen_substrate_buffers = sum(b.numel() for b in self.substrate.buffers())
        frozen_head_params = sum(
            p.numel() for p in self.output_head.parameters() if not p.requires_grad
        )
        total_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "trainable_boundary_params": int(trainable_boundary),
            "frozen_substrate_params": int(frozen_substrate_params),
            "frozen_substrate_buffers": int(frozen_substrate_buffers),
            "frozen_head_params": int(frozen_head_params),
            "total_trainable_params": int(total_trainable),
        }

    def set_input_stats(
        self,
        mean: np.ndarray | torch.Tensor,
        std: np.ndarray | torch.Tensor,
    ) -> None:
        if self.geometric_boundary is not None:
            self.geometric_boundary.set_input_stats(mean, std)
        elif self.input_boundary is not None:
            self.input_boundary.set_input_stats(mean, std)
        else:
            raise ValueError("Cannot set input stats when use_input_boundary=False.")

    def set_geometric_anchors(self, anchor_inputs: np.ndarray | torch.Tensor) -> None:
        """Bind unlabeled Ghost anchor inputs for ``boundary_mode='geometric'``."""
        if self.geometric_boundary is None:
            raise ValueError("set_geometric_anchors() requires boundary_mode='geometric'.")
        if not isinstance(self.substrate, SheafHopfieldSubstrate):
            raise ValueError("set_geometric_anchors() requires SheafHopfieldSubstrate.")
        self.geometric_boundary.set_geometric_anchors(anchor_inputs, self.substrate)

    def boundary_regularization_loss(self) -> torch.Tensor:
        """Compute Ghost-graph Dirichlet smoothness penalty on geometric boundary metric."""
        dev = self.gauge_align.weight.device
        reg_w = float(self._config.dirichlet_reg_weight)
        if (
            reg_w <= 0.0
            or self.geometric_boundary is None
            or not isinstance(self.substrate, SheafHopfieldSubstrate)
        ):
            return torch.zeros((), dtype=torch.float32, device=dev)
        return reg_w * self.geometric_boundary.dirichlet_smoothness_loss(self.substrate)

    def _apply_hopfield_associative_readout(self, z_ghost: torch.Tensor) -> torch.Tensor:
        """0-parameter frozen Modern Hopfield associative readout onto Ghost anchors ``(B, M)``."""
        z_f32 = z_ghost.to(dtype=torch.float32)
        z_unit = z_f32 * torch.rsqrt(
            torch.sum(z_f32 * z_f32, dim=-1, keepdim=True) + (_EPS * _EPS)
        )
        logits = (
            float(self._config.hopfield_readout_beta) * (z_unit @ self.hopfield_anchor_unit_t)
        ).clamp(min=-_HOPFIELD_LOGIT_CLAMP, max=_HOPFIELD_LOGIT_CLAMP)
        return F.softmax(logits, dim=-1)

    def forward_with_features(
        self,
        x: torch.Tensor | None,
        *,
        action_sequences: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass returning ``(output, {"ghost_latent": z_ghost, "latent": z_canonical})``."""
        self.verify_frozen_substrate_contract()

        if not self._is_action_substrate:
            if x is None:
                raise ValueError("x must not be None when using SheafHopfieldSubstrate.")
            anchors = self.substrate.anchor_states.to(device=x.device, dtype=torch.float32)
            if self.geometric_boundary is not None:
                attach_logits = self.geometric_boundary(x)
                affinities = F.softmax(attach_logits.to(dtype=torch.float32), dim=-1)
                query_states = affinities @ anchors
            elif self.input_boundary is not None:
                state_delta, attach_logits = self.input_boundary(x)
                affinities = F.softmax(attach_logits.to(dtype=torch.float32), dim=-1)
                base_state = affinities @ anchors
                query_states = base_state + float(self._config.residual_scale) * state_delta.to(
                    dtype=torch.float32
                )
            else:
                raise ValueError(
                    "SheafHopfieldSubstrate Mode 2 requires use_input_boundary=True."
                )
            z_ghost = self.substrate.forward_states(query_states, affinities)
        else:
            # ActionTypedSheafExecutor Mode 2 path
            anchors = self.substrate.anchor_states
            if action_sequences is None and x is not None and not x.is_floating_point() and x.ndim == 2:
                # Direct discrete action-sequence call: model(action_sequences)
                action_sequences = x
                x = None

            if action_sequences is not None:
                batch_size = int(action_sequences.shape[0])
                dev = action_sequences.device
                if x is None:
                    init_states = anchors[0:1].to(device=dev, dtype=torch.float32).expand(
                        batch_size, -1
                    )
                elif x.ndim == 1 and not x.is_floating_point():
                    idx = x.to(device=dev, dtype=torch.long)
                    init_states = anchors.to(device=dev, dtype=torch.float32).index_select(0, idx)
                else:
                    if self.input_boundary is None:
                        raise ValueError(
                            "Floating-point init x requires use_input_boundary=True."
                        )
                    state_delta, attach_logits = self.input_boundary(x)
                    init_aff = F.softmax(attach_logits.to(dtype=torch.float32), dim=-1)
                    base_init = init_aff @ anchors.to(device=state_delta.device, dtype=torch.float32)
                    init_states = base_init + float(self._config.residual_scale) * state_delta.to(
                        dtype=torch.float32
                    )
                z_ghost = self.substrate.rollout_sequence(
                    init_states, action_sequences, valid_mask=valid_mask
                )
            else:
                if x is None:
                    raise ValueError(
                        "Either x or action_sequences must be provided for ActionTypedSheafExecutor."
                    )
                if self.input_boundary is None:
                    raise ValueError("Floating-point x without action_sequences requires use_input_boundary=True.")
                state_delta, attach_logits = self.input_boundary(x)
                dev_type = (
                    state_delta.device.type
                    if state_delta.device.type in ("cpu", "cuda", "mps")
                    else "cpu"
                )
                with fp32_guard_context(dev_type):
                    init_aff = F.softmax(attach_logits.to(dtype=torch.float32), dim=-1)
                    base_init = init_aff @ anchors.to(device=state_delta.device, dtype=torch.float32)
                    x0 = base_init + float(self._config.residual_scale) * state_delta.to(
                        dtype=torch.float32
                    )
                    zero_actions = torch.zeros(
                        (int(x0.shape[0]), 1), dtype=torch.long, device=x0.device
                    )
                    z_ghost = self.substrate.rollout_sequence(x0, zero_actions)

        if self._use_stalk_whiten:
            z_in = (z_ghost.to(dtype=torch.float32) - self.stalk_norm_mean) * self.stalk_norm_inv_std
        else:
            z_in = z_ghost

        z_canonical = self.gauge_align(z_in.to(dtype=self.gauge_align.weight.dtype))
        if self._config.use_hopfield_readout and self.hopfield_align is not None:
            p_hop = self._apply_hopfield_associative_readout(z_ghost)
            z_canonical = z_canonical + self.hopfield_align(
                p_hop.to(dtype=self.hopfield_align.weight.dtype)
            )
        out = self.output_head(z_canonical)
        return out, {"ghost_latent": z_ghost, "latent": z_canonical}

    def forward(
        self,
        x: torch.Tensor | None,
        *,
        action_sequences: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out, _ = self.forward_with_features(
            x, action_sequences=action_sequences, valid_mask=valid_mask
        )
        return out
