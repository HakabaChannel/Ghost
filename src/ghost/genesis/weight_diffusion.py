"""Conditional Weight Diffusion core engine via Rectified Flow / Flow Matching (M7C-1, R7C1-3, U3-A).

Generates neural network parameter vectors directly from a ``GhostGraph`` with
ZERO inference-time gradient steps (pure Gaussian noise -> multi-step ODE reverse
flow under ``@torch.no_grad()``).

Mathematical Formulation (Rectified Flow / Conditional Flow Matching)
---------------------------------------------------------------------
Given standardized, truncated-SVD latent weight codes ``z_1 in R^d`` and
standardized ``GhostGraph`` condition vectors ``c in R^C``:

- Forward interpolation path (``t in [0, 1]``, ``eps ~ N(0, I)``):
      ``z_t = (1 - t) * eps + t * z_1``
- Exact target velocity field:
      ``v*(z_t, t) = z_1 - eps``
- Training objective (with Classifier-Free Guidance condition dropout ``p = cfg_dropout``):
      ``L(phi) = E_{t, eps, (z_1, c)} [ || v_phi(z_t, t, c_drop) - (z_1 - eps) ||_2^2 ]``
- Inference (``@torch.no_grad()``, 0 gradient steps):
      Start from ``z_0 ~ N(0, I)`` and integrate ``dz/dt = v_cfg(z, t, c)`` from
      ``t = 0`` to ``t = 1`` via Heun (2nd-order Runge-Kutta) steps using (optionally
      norm-clamped) CFG:
      ``v_cfg(z, t, c) = v_phi(z, t, 0) + w * clip(v_phi(z, t, c) - v_phi(z, t, 0))``
      then map ``z_1`` back to full weight space ``R^D`` via inverse SVD & unstandardization.

Phase U-3 Extensions
--------------------
- Layer-group normalization modes: ``"coord_zscore"`` (legacy), ``"layer_group_rms"``,
  and ``"norm_decoupled_group"`` (joint diffusion of unit-RMS directions and per-group
  log-scales without domain labels).
- Variance-threshold automatic SVD rank selection (removing the fixed ``latent_dim=16`` cap).
- Block-level ``cond_mlp`` LayerNorm (``cond_norm_mode="block"``) for extreme-scale stability.
- Clamped CFG (``cfg_delta_norm_clip``, ``cfg_velocity_norm_clip``).
- 1–4 step Reflow distillation (``generate_reflow_pairs`` + ``distill_reflow``).
- ``RuntimePrecisionConfig`` integration keeping SVD/stats/decoding strictly in fp32/fp64.
- Backward-compatible ``v2`` / ``v3`` safetensors serialization.

Strict Anti-Shortcut Invariants
-------------------------------
- ZERO raw training ``weight_vectors`` or ``ghost_graphs`` are stored on the instance.
- ZERO gradient computation or optimizer calls inside ``sample_weights``.
- ZERO imports from ``ghost.worlds``, ``scipy``, or ``pickle``.
- ZERO bare ``assert`` statements.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file as safetensors_save_file
from torch import nn

from ghost.core.types import GhostGraph
from ghost.genesis.conditioning import GhostConditionConfig, GhostConditioner
from ghost.runtime.device import RuntimePrecisionConfig, autocast_context, resolve_runtime

_EPS = 1e-6
_CHECKPOINT_FORMAT_V2 = "ghost_conditional_weight_diffusion_safetensors_v2"
_CHECKPOINT_FORMAT_V3 = "ghost_conditional_weight_diffusion_safetensors_v3"
_CHECKPOINT_FORMAT = _CHECKPOINT_FORMAT_V2
_METADATA_KEYS_V2 = frozenset(
    {
        "format",
        "config_json",
        "conditioner_json",
        "raw_weight_dim",
        "effective_latent_dim",
    }
)
_METADATA_KEYS_V3 = _METADATA_KEYS_V2 | frozenset(
    {
        "dir_latent_dim",
        "layer_groups_json",
        "reflow_generation",
    }
)
_ALLOWED_NORMALIZATION_MODES = frozenset(
    {"coord_zscore", "layer_group_rms", "norm_decoupled_group"}
)
_ALLOWED_COND_NORM_MODES = frozenset({"none", "output", "block"})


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


def _parse_json_list(raw_json: Any, label: str) -> list[Any]:
    if not isinstance(raw_json, str):
        raise ValueError(f"{label} must be a JSON string (got {type(raw_json).__name__}).")
    try:
        parsed = json.loads(raw_json, parse_constant=_reject_json_constant)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid JSON in {label}: {exc}") from exc
    if not isinstance(parsed, list):
        raise ValueError(f"{label} must decode to a JSON array.")
    return parsed


def _parse_positive_int_str(raw_val: Any, name: str) -> int:
    if not isinstance(raw_val, str) or not raw_val.isascii() or not raw_val.isdigit():
        raise ValueError(f"{name} must be a positive base-10 integer string (got {raw_val!r}).")
    ival = int(raw_val)
    if ival <= 0:
        raise ValueError(f"{name} must be > 0 (got {ival}).")
    return ival


def _parse_nonneg_int_str(raw_val: Any, name: str) -> int:
    if not isinstance(raw_val, str) or not raw_val.isascii() or not raw_val.isdigit():
        raise ValueError(
            f"{name} must be a non-negative base-10 integer string (got {raw_val!r})."
        )
    return int(raw_val)


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer (got {value!r}).")
    ival = int(value)
    if ival <= 0:
        raise ValueError(f"{name} must be > 0 (got {ival}).")
    return ival


def _validate_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (got {value!r}).")
    return int(value)


def _validate_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool (got {value!r}).")
    return value


def _validate_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    max_exclusive: float | None = None,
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
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {fval}).")
    if max_exclusive is not None and fval >= max_exclusive:
        raise ValueError(f"{name} must be < {max_exclusive} (got {fval}).")
    return fval


def _validate_layer_groups(
    layer_groups: Sequence[tuple[int, int]] | None,
    raw_dim: int,
) -> tuple[tuple[int, int], ...]:
    dim = _validate_positive_int(raw_dim, "raw_dim")
    if layer_groups is None:
        return ((0, dim),)
    if isinstance(layer_groups, (str, bytes, bytearray, Mapping)) or not isinstance(
        layer_groups, Sequence
    ):
        raise ValueError("layer_groups must be a non-empty sequence of (start, stop) pairs or None.")
    if len(layer_groups) == 0:
        raise ValueError("layer_groups must not be empty.")

    groups: list[tuple[int, int]] = []
    cursor = 0
    for idx, item in enumerate(layer_groups):
        if isinstance(item, (str, bytes, bytearray, Mapping)) or not isinstance(item, Sequence):
            raise ValueError(f"layer_groups[{idx}] must be a (start, stop) pair.")
        if len(item) != 2:
            raise ValueError(f"layer_groups[{idx}] must have length 2 (got {len(item)}).")
        start = _validate_int(item[0], f"layer_groups[{idx}][0]")
        stop = _validate_int(item[1], f"layer_groups[{idx}][1]")
        if start != cursor or stop <= start:
            raise ValueError(
                f"layer_groups[{idx}]=({start}, {stop}) must contiguously start at {cursor} "
                f"with stop > start."
            )
        groups.append((start, stop))
        cursor = stop

    if cursor != dim:
        raise ValueError(
            f"layer_groups must partition [0, {dim}) exactly, ended at {cursor}."
        )
    return tuple(groups)


def _resolve_effective_cond_norm_mode(
    *,
    cond_norm_mode: str,
    use_cond_layernorm: bool,
) -> str:
    if cond_norm_mode == "block":
        return "block"
    if cond_norm_mode == "output" or use_cond_layernorm:
        return "output"
    return "none"


@dataclass(frozen=True)
class WeightDiffusionConfig:
    """Frozen hyperparameter configuration for ``ConditionalWeightDiffusion``."""

    latent_dim: int = 16
    hidden_dim: int = 128
    n_blocks: int = 3
    diffusion_steps: int = 40
    epochs: int = 300
    batch_size: int = 16
    lr: float = 2e-3
    weight_decay: float = 1e-4
    cfg_dropout: float = 0.15
    guidance_scale: float = 1.2
    grad_clip_norm: float = 5.0
    seed: int = 0
    condition_config: GhostConditionConfig = field(default_factory=GhostConditionConfig)
    cond_z_clip: float | None = None
    use_cond_layernorm: bool = False
    cond_ood_decay_scale: float | None = None
    cond_ood_decay_threshold: float = 2.5
    # Phase U-3 extensions (all default to exact legacy v2 behavior):
    normalization_mode: str = "coord_zscore"
    norm_eps: float = 1e-6
    scale_latent_weight: float = 1.0
    renormalize_decoded_direction: bool = True
    log_scale_clip_margin: float = 1.0
    svd_variance_threshold: float | None = None
    min_latent_dim: int = 1
    max_latent_dim: int | None = None
    cond_norm_mode: str = "none"
    cfg_delta_norm_clip: float | None = None
    cfg_velocity_norm_clip: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "latent_dim", _validate_positive_int(self.latent_dim, "latent_dim"))
        object.__setattr__(self, "hidden_dim", _validate_positive_int(self.hidden_dim, "hidden_dim"))
        object.__setattr__(self, "n_blocks", _validate_positive_int(self.n_blocks, "n_blocks"))
        object.__setattr__(
            self, "diffusion_steps", _validate_positive_int(self.diffusion_steps, "diffusion_steps")
        )
        object.__setattr__(self, "epochs", _validate_positive_int(self.epochs, "epochs"))
        object.__setattr__(self, "batch_size", _validate_positive_int(self.batch_size, "batch_size"))
        object.__setattr__(self, "lr", _validate_float(self.lr, "lr", strict_pos=True))
        object.__setattr__(
            self, "weight_decay", _validate_float(self.weight_decay, "weight_decay", min_value=0.0)
        )
        object.__setattr__(
            self,
            "cfg_dropout",
            _validate_float(self.cfg_dropout, "cfg_dropout", min_value=0.0, max_exclusive=1.0),
        )
        object.__setattr__(
            self,
            "guidance_scale",
            _validate_float(self.guidance_scale, "guidance_scale", min_value=0.0),
        )
        object.__setattr__(
            self,
            "grad_clip_norm",
            _validate_float(self.grad_clip_norm, "grad_clip_norm", min_value=0.0),
        )
        object.__setattr__(self, "seed", _validate_int(self.seed, "seed"))
        if not isinstance(self.condition_config, GhostConditionConfig):
            raise ValueError("condition_config must be a GhostConditionConfig instance.")
        if self.cond_z_clip is not None:
            object.__setattr__(
                self, "cond_z_clip", _validate_float(self.cond_z_clip, "cond_z_clip", strict_pos=True)
            )
        object.__setattr__(
            self,
            "use_cond_layernorm",
            _validate_strict_bool(self.use_cond_layernorm, "use_cond_layernorm"),
        )
        if self.cond_ood_decay_scale is not None:
            object.__setattr__(
                self,
                "cond_ood_decay_scale",
                _validate_float(self.cond_ood_decay_scale, "cond_ood_decay_scale", strict_pos=True),
            )
        object.__setattr__(
            self,
            "cond_ood_decay_threshold",
            _validate_float(
                self.cond_ood_decay_threshold, "cond_ood_decay_threshold", min_value=0.0
            ),
        )

        if (
            not isinstance(self.normalization_mode, str)
            or self.normalization_mode not in _ALLOWED_NORMALIZATION_MODES
        ):
            raise ValueError(
                f"normalization_mode must be one of {sorted(_ALLOWED_NORMALIZATION_MODES)} "
                f"(got {self.normalization_mode!r})."
            )
        object.__setattr__(
            self, "norm_eps", _validate_float(self.norm_eps, "norm_eps", strict_pos=True)
        )
        object.__setattr__(
            self,
            "scale_latent_weight",
            _validate_float(self.scale_latent_weight, "scale_latent_weight", strict_pos=True),
        )
        object.__setattr__(
            self,
            "renormalize_decoded_direction",
            _validate_strict_bool(
                self.renormalize_decoded_direction, "renormalize_decoded_direction"
            ),
        )
        object.__setattr__(
            self,
            "log_scale_clip_margin",
            _validate_float(self.log_scale_clip_margin, "log_scale_clip_margin", min_value=0.0),
        )
        if self.svd_variance_threshold is not None:
            object.__setattr__(
                self,
                "svd_variance_threshold",
                _validate_float(
                    self.svd_variance_threshold,
                    "svd_variance_threshold",
                    strict_pos=True,
                    max_value=1.0,
                ),
            )
        min_ld = _validate_positive_int(self.min_latent_dim, "min_latent_dim")
        object.__setattr__(self, "min_latent_dim", min_ld)
        if self.max_latent_dim is not None:
            max_ld = _validate_positive_int(self.max_latent_dim, "max_latent_dim")
            if max_ld < min_ld:
                raise ValueError(
                    f"max_latent_dim ({max_ld}) must be >= min_latent_dim ({min_ld})."
                )
            object.__setattr__(self, "max_latent_dim", max_ld)

        if (
            not isinstance(self.cond_norm_mode, str)
            or self.cond_norm_mode not in _ALLOWED_COND_NORM_MODES
        ):
            raise ValueError(
                f"cond_norm_mode must be one of {sorted(_ALLOWED_COND_NORM_MODES)} "
                f"(got {self.cond_norm_mode!r})."
            )
        if self.cfg_delta_norm_clip is not None:
            object.__setattr__(
                self,
                "cfg_delta_norm_clip",
                _validate_float(
                    self.cfg_delta_norm_clip, "cfg_delta_norm_clip", strict_pos=True
                ),
            )
        if self.cfg_velocity_norm_clip is not None:
            object.__setattr__(
                self,
                "cfg_velocity_norm_clip",
                _validate_float(
                    self.cfg_velocity_norm_clip, "cfg_velocity_norm_clip", strict_pos=True
                ),
            )

    @classmethod
    def u3_preset(cls, **overrides: Any) -> WeightDiffusionConfig:
        """Recommended Phase U-3 preset with norm-decoupled groups, auto-SVD, block LN, and clamped CFG."""
        defaults: dict[str, Any] = {
            "latent_dim": 64,
            "hidden_dim": 128,
            "n_blocks": 3,
            "diffusion_steps": 40,
            "epochs": 300,
            "batch_size": 16,
            "lr": 2e-3,
            "weight_decay": 1e-4,
            "cfg_dropout": 0.15,
            "guidance_scale": 1.2,
            "grad_clip_norm": 5.0,
            "seed": 0,
            "condition_config": GhostConditionConfig(include_geodesic_features=True),
            "cond_z_clip": 10.0,
            "use_cond_layernorm": False,
            "cond_ood_decay_scale": 1.5,
            "cond_ood_decay_threshold": 2.5,
            "normalization_mode": "norm_decoupled_group",
            "norm_eps": 1e-6,
            "scale_latent_weight": 1.0,
            "renormalize_decoded_direction": True,
            "log_scale_clip_margin": 1.0,
            "svd_variance_threshold": 0.95,
            "min_latent_dim": 1,
            "max_latent_dim": 64,
            "cond_norm_mode": "block",
            "cfg_delta_norm_clip": 3.0,
            "cfg_velocity_norm_clip": None,
        }
        defaults.update(overrides)
        return cls(**defaults)

    def to_dict(self) -> dict[str, Any]:
        return {
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "n_blocks": self.n_blocks,
            "diffusion_steps": self.diffusion_steps,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "cfg_dropout": self.cfg_dropout,
            "guidance_scale": self.guidance_scale,
            "grad_clip_norm": self.grad_clip_norm,
            "seed": self.seed,
            "condition_config": self.condition_config.to_dict(),
            "cond_z_clip": self.cond_z_clip,
            "use_cond_layernorm": self.use_cond_layernorm,
            "cond_ood_decay_scale": self.cond_ood_decay_scale,
            "cond_ood_decay_threshold": self.cond_ood_decay_threshold,
            "normalization_mode": self.normalization_mode,
            "norm_eps": self.norm_eps,
            "scale_latent_weight": self.scale_latent_weight,
            "renormalize_decoded_direction": self.renormalize_decoded_direction,
            "log_scale_clip_margin": self.log_scale_clip_margin,
            "svd_variance_threshold": self.svd_variance_threshold,
            "min_latent_dim": self.min_latent_dim,
            "max_latent_dim": self.max_latent_dim,
            "cond_norm_mode": self.cond_norm_mode,
            "cfg_delta_norm_clip": self.cfg_delta_norm_clip,
            "cfg_velocity_norm_clip": self.cfg_velocity_norm_clip,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> WeightDiffusionConfig:
        if not isinstance(payload, Mapping):
            raise ValueError("WeightDiffusionConfig payload must be a mapping.")
        cond_raw = payload.get("condition_config")
        cond_cfg = (
            GhostConditionConfig.from_dict(cond_raw)
            if isinstance(cond_raw, Mapping)
            else GhostConditionConfig()
        )
        return cls(
            latent_dim=int(payload.get("latent_dim", 16)),
            hidden_dim=int(payload.get("hidden_dim", 128)),
            n_blocks=int(payload.get("n_blocks", 3)),
            diffusion_steps=int(payload.get("diffusion_steps", 40)),
            epochs=int(payload.get("epochs", 300)),
            batch_size=int(payload.get("batch_size", 16)),
            lr=float(payload.get("lr", 2e-3)),
            weight_decay=float(payload.get("weight_decay", 1e-4)),
            cfg_dropout=float(payload.get("cfg_dropout", 0.15)),
            guidance_scale=float(payload.get("guidance_scale", 1.2)),
            grad_clip_norm=float(payload.get("grad_clip_norm", 5.0)),
            seed=int(payload.get("seed", 0)),
            condition_config=cond_cfg,
            # Backward compatibility: pre-R1-A.2 / pre-R1-B / pre-U3 checkpoints omit these keys.
            cond_z_clip=payload.get("cond_z_clip", None),
            use_cond_layernorm=payload.get("use_cond_layernorm", False),
            cond_ood_decay_scale=payload.get("cond_ood_decay_scale", None),
            cond_ood_decay_threshold=payload.get("cond_ood_decay_threshold", 2.5),
            normalization_mode=payload.get("normalization_mode", "coord_zscore"),
            norm_eps=payload.get("norm_eps", 1e-6),
            scale_latent_weight=payload.get("scale_latent_weight", 1.0),
            renormalize_decoded_direction=payload.get("renormalize_decoded_direction", True),
            log_scale_clip_margin=payload.get("log_scale_clip_margin", 1.0),
            svd_variance_threshold=payload.get("svd_variance_threshold", None),
            min_latent_dim=payload.get("min_latent_dim", 1),
            max_latent_dim=payload.get("max_latent_dim", None),
            cond_norm_mode=payload.get("cond_norm_mode", "none"),
            cfg_delta_norm_clip=payload.get("cfg_delta_norm_clip", None),
            cfg_velocity_norm_clip=payload.get("cfg_velocity_norm_clip", None),
        )


@dataclass(frozen=True)
class WeightDiffusionTrainResult:
    """Frozen training summary for ``ConditionalWeightDiffusion.fit``."""

    n_samples: int
    raw_weight_dim: int
    latent_dim: int
    explained_variance_ratio: float
    initial_loss: float
    final_loss: float
    loss_history: tuple[float, ...]
    dir_latent_dim: int | None = None
    scale_latent_dim: int = 0
    normalization_mode: str = "coord_zscore"

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "raw_weight_dim": self.raw_weight_dim,
            "latent_dim": self.latent_dim,
            "dir_latent_dim": (
                self.latent_dim if self.dir_latent_dim is None else self.dir_latent_dim
            ),
            "scale_latent_dim": self.scale_latent_dim,
            "normalization_mode": self.normalization_mode,
            "explained_variance_ratio": self.explained_variance_ratio,
            "initial_loss": self.initial_loss,
            "final_loss": self.final_loss,
            "loss_history": list(self.loss_history),
        }


@dataclass(frozen=True)
class ReflowPairDataset:
    """Frozen paired ``(z0, z1, cond)`` dataset generated by a teacher for Rectified Flow distillation."""

    z0: np.ndarray
    z1: np.ndarray
    cond: np.ndarray
    teacher_steps: int
    guidance_scale: float

    def __post_init__(self) -> None:
        z0_arr = np.array(self.z0, dtype=np.float32, copy=True)
        z1_arr = np.array(self.z1, dtype=np.float32, copy=True)
        cond_arr = np.array(self.cond, dtype=np.float32, copy=True)
        if z0_arr.ndim != 2 or z1_arr.ndim != 2 or cond_arr.ndim != 2:
            raise ValueError(
                f"ReflowPairDataset arrays must be 2D (got z0={z0_arr.shape}, "
                f"z1={z1_arr.shape}, cond={cond_arr.shape})."
            )
        if z0_arr.shape != z1_arr.shape or z0_arr.shape[0] < 1 or z0_arr.shape[1] < 1:
            raise ValueError(
                f"z0 and z1 must share shape (N>=1, d>=1); got z0={z0_arr.shape}, z1={z1_arr.shape}."
            )
        if cond_arr.shape[0] != z0_arr.shape[0] or cond_arr.shape[1] < 1:
            raise ValueError(
                f"cond must have shape ({z0_arr.shape[0]}, C>=1); got {cond_arr.shape}."
            )
        if (
            not bool(np.all(np.isfinite(z0_arr)))
            or not bool(np.all(np.isfinite(z1_arr)))
            or not bool(np.all(np.isfinite(cond_arr)))
        ):
            raise ValueError("ReflowPairDataset arrays must contain only finite values.")

        z0_arr.setflags(write=False)
        z1_arr.setflags(write=False)
        cond_arr.setflags(write=False)
        object.__setattr__(self, "z0", z0_arr)
        object.__setattr__(self, "z1", z1_arr)
        object.__setattr__(self, "cond", cond_arr)
        object.__setattr__(
            self, "teacher_steps", _validate_positive_int(self.teacher_steps, "teacher_steps")
        )
        object.__setattr__(
            self,
            "guidance_scale",
            _validate_float(self.guidance_scale, "guidance_scale", min_value=0.0),
        )

    @property
    def n_pairs(self) -> int:
        return int(self.z0.shape[0])


@dataclass(frozen=True)
class ReflowDistillResult:
    """Frozen distillation telemetry returned by ``ConditionalWeightDiffusion.distill_reflow``."""

    n_pairs: int
    latent_dim: int
    teacher_steps: int
    student_steps: int
    reflow_generation: int
    initial_loss: float
    final_loss: float
    loss_history: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_pairs": self.n_pairs,
            "latent_dim": self.latent_dim,
            "teacher_steps": self.teacher_steps,
            "student_steps": self.student_steps,
            "reflow_generation": self.reflow_generation,
            "initial_loss": self.initial_loss,
            "final_loss": self.final_loss,
            "loss_history": list(self.loss_history),
        }


class _SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal Fourier embedding for continuous flow time ``t in [0, 1]``."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        if half == 0:
            return t.unsqueeze(-1)
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, dtype=t.dtype, device=t.device)
            / float(max(half - 1, 1))
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb


class _FiLMResBlock(nn.Module):
    """Residual MLP block modulated by FiLM (scale & shift) from time + Ghost context."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.film = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.SiLU()

    def forward(self, h: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(ctx).chunk(2, dim=-1)
        mod = self.norm(h) * (1.0 + scale) + shift
        delta = self.fc2(self.act(self.fc1(mod)))
        return h + delta


class _ConditionalVelocityNet(nn.Module):
    """Conditional velocity-field network ``v_phi(z_t, t, c)`` for Rectified Flow."""

    def __init__(
        self,
        latent_dim: int,
        cond_dim: int,
        hidden_dim: int,
        n_blocks: int,
        *,
        cond_z_clip: float | None = None,
        use_cond_layernorm: bool = False,
        cond_ood_decay_scale: float | None = None,
        cond_ood_decay_threshold: float = 2.5,
        cond_norm_mode: str = "none",
    ) -> None:
        super().__init__()
        if not isinstance(cond_norm_mode, str) or cond_norm_mode not in _ALLOWED_COND_NORM_MODES:
            raise ValueError(
                f"cond_norm_mode must be one of {sorted(_ALLOWED_COND_NORM_MODES)} "
                f"(got {cond_norm_mode!r})."
            )
        self.cond_z_clip: float | None = (
            None if cond_z_clip is None else float(cond_z_clip)
        )
        self.use_cond_layernorm: bool = bool(use_cond_layernorm)
        self.cond_norm_mode: str = cond_norm_mode
        self.effective_cond_norm_mode: str = _resolve_effective_cond_norm_mode(
            cond_norm_mode=cond_norm_mode,
            use_cond_layernorm=self.use_cond_layernorm,
        )
        self.cond_ood_decay_scale: float | None = (
            None if cond_ood_decay_scale is None else float(cond_ood_decay_scale)
        )
        self.cond_ood_decay_threshold: float = float(cond_ood_decay_threshold)
        self.time_embed = _SinusoidalTimeEmbedding(hidden_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        if self.effective_cond_norm_mode == "block":
            self.cond_mlp = nn.Sequential(
                nn.Linear(cond_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            self.cond_norm: nn.LayerNorm | None = None
        else:
            self.cond_mlp = nn.Sequential(
                nn.Linear(cond_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            # Keep state_dict keys strictly identical when effective_cond_norm_mode is "none" / "output".
            self.cond_norm = (
                nn.LayerNorm(hidden_dim) if self.effective_cond_norm_mode == "output" else None
            )
        self.in_proj = nn.Linear(latent_dim, hidden_dim)
        self.blocks = nn.ModuleList([_FiLMResBlock(hidden_dim) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, latent_dim)

    def forward(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self.time_mlp(self.time_embed(t))
        if self.cond_ood_decay_scale is not None:
            cond_rms = torch.sqrt(torch.mean(cond * cond, dim=-1, keepdim=True) + 1e-12)
            excess = torch.clamp(cond_rms - self.cond_ood_decay_threshold, min=0.0)
            ood_gate: torch.Tensor | None = torch.exp(-((excess / self.cond_ood_decay_scale) ** 2))
        else:
            ood_gate = None
        if self.cond_z_clip is not None:
            cond_in = self.cond_z_clip * torch.tanh(cond / self.cond_z_clip)
        else:
            cond_in = cond
        if ood_gate is not None:
            cond_in = ood_gate * cond_in
        c_emb = self.cond_mlp(cond_in)
        if self.cond_norm is not None:
            c_emb = self.cond_norm(c_emb)
        ctx = t_emb + c_emb
        h = self.in_proj(z)
        for block in self.blocks:
            h = block(h, ctx)
        return self.out_proj(self.out_norm(h))


class ConditionalWeightDiffusion:
    """Conditional Rectified-Flow Weight Diffusion model over a truncated-SVD weight subspace.

    Stores ONLY:
    - Weight normalization statistics (``mean``, ``std``, optional per-group log-scale stats)
    - Truncated-SVD basis matrix (``(d_dir, D)``) and latent standardization stats (``(d_dir,)``)
    - Fitted ``GhostConditioner``
    - Velocity-field denoiser neural network weights

    Never retains training ``weight_vectors`` or ``ghost_graphs``.
    """

    def __init__(self, config: WeightDiffusionConfig | None = None) -> None:
        if config is not None and not isinstance(config, WeightDiffusionConfig):
            raise ValueError("config must be a WeightDiffusionConfig instance or None.")
        self._config: WeightDiffusionConfig = (
            WeightDiffusionConfig() if config is None else config
        )
        self._conditioner = GhostConditioner(self._config.condition_config)
        self._net: _ConditionalVelocityNet | None = None

        self._raw_weight_dim: int = 0
        self._dir_latent_dim: int = 0
        self._effective_latent_dim: int = 0
        self._layer_groups: tuple[tuple[int, int], ...] = ()
        self._reflow_generation: int = 0
        self._weight_mean: np.ndarray | None = None
        self._weight_std: np.ndarray | None = None
        self._svd_components: np.ndarray | None = None  # shape (d_dir, D)
        self._latent_mean: np.ndarray | None = None  # shape (d_dir,)
        self._latent_std: np.ndarray | None = None  # shape (d_dir,)
        self._log_scale_mean: np.ndarray | None = None  # shape (G,) for norm_decoupled_group
        self._log_scale_std: np.ndarray | None = None  # shape (G,)
        self._log_scale_min: np.ndarray | None = None  # shape (G,)
        self._log_scale_max: np.ndarray | None = None  # shape (G,)

    @property
    def config(self) -> WeightDiffusionConfig:
        return self._config

    @property
    def is_fitted(self) -> bool:
        base_ok = (
            self._net is not None
            and self._conditioner.is_fitted
            and self._svd_components is not None
            and self._weight_mean is not None
            and self._weight_std is not None
            and self._latent_mean is not None
            and self._latent_std is not None
            and len(self._layer_groups) > 0
        )
        if not base_ok:
            return False
        if self._config.normalization_mode == "norm_decoupled_group":
            return (
                self._log_scale_mean is not None
                and self._log_scale_std is not None
                and self._log_scale_min is not None
                and self._log_scale_max is not None
            )
        return True

    @property
    def raw_weight_dim(self) -> int:
        if not self.is_fitted:
            raise RuntimeError("ConditionalWeightDiffusion has not been fitted yet.")
        return self._raw_weight_dim

    @property
    def latent_dim(self) -> int:
        if not self.is_fitted:
            raise RuntimeError("ConditionalWeightDiffusion has not been fitted yet.")
        return self._effective_latent_dim

    @property
    def dir_latent_dim(self) -> int:
        if not self.is_fitted:
            raise RuntimeError("ConditionalWeightDiffusion has not been fitted yet.")
        return self._dir_latent_dim

    @property
    def layer_groups(self) -> tuple[tuple[int, int], ...]:
        if not self.is_fitted:
            raise RuntimeError("ConditionalWeightDiffusion has not been fitted yet.")
        return self._layer_groups

    @property
    def reflow_generation(self) -> int:
        return self._reflow_generation

    def _select_svd_rank(
        self,
        singular_values: np.ndarray,
        n_samples: int,
        raw_dim: int,
    ) -> tuple[int, float]:
        max_possible = max(1, min(n_samples - 1, raw_dim, int(singular_values.shape[0])))
        energy = singular_values.astype(np.float64) ** 2
        total_energy = float(np.sum(energy))

        if self._config.svd_variance_threshold is not None:
            cap = (
                max_possible
                if self._config.max_latent_dim is None
                else min(self._config.max_latent_dim, max_possible)
            )
            cap = max(cap, 1)
            floor = min(self._config.min_latent_dim, cap)
            if total_energy <= 1e-12:
                eff_dim = floor
            else:
                cum_var = np.cumsum(energy[:cap]) / total_energy
                eff_dim = cap
                for cand in range(floor, cap + 1):
                    if float(cum_var[cand - 1]) >= self._config.svd_variance_threshold:
                        eff_dim = cand
                        break
        else:
            eff_dim = max(1, min(self._config.latent_dim, max_possible))

        kept_energy = float(np.sum(energy[:eff_dim]))
        explained_var = float(kept_energy / total_energy) if total_energy > 1e-12 else 1.0
        return int(eff_dim), float(np.clip(explained_var, 0.0, 1.0))

    def _fit_subspace(
        self,
        weight_vectors: np.ndarray,
        layer_groups: Sequence[tuple[int, int]] | None = None,
    ) -> tuple[np.ndarray, float]:
        """Standardize weights and compute truncated-SVD latent codes in fp64 without retaining raw weights."""
        w = np.asarray(weight_vectors, dtype=np.float64)
        if w.ndim != 2 or w.shape[0] < 2 or w.shape[1] < 1:
            raise ValueError(
                f"weight_vectors must have shape (M >= 2, D >= 1), got {w.shape}."
            )
        if not bool(np.all(np.isfinite(w))):
            raise ValueError("weight_vectors must contain only finite values.")

        n_samples, raw_dim = int(w.shape[0]), int(w.shape[1])
        groups = _validate_layer_groups(layer_groups, raw_dim)
        mode = self._config.normalization_mode
        eps = self._config.norm_eps

        log_scale_mean: np.ndarray | None = None
        log_scale_std: np.ndarray | None = None
        log_scale_min: np.ndarray | None = None
        log_scale_max: np.ndarray | None = None
        z_scale_norm: np.ndarray | None = None

        if mode == "coord_zscore":
            w_mean = np.mean(w, axis=0)
            w_std_raw = np.std(w, axis=0, ddof=0)
            w_std = np.where(w_std_raw < eps, 1.0, w_std_raw)
            w_norm = (w - w_mean[None, :]) / w_std[None, :]
        elif mode == "layer_group_rms":
            w_mean = np.mean(w, axis=0)
            w_centered = w - w_mean[None, :]
            w_std = np.ones(raw_dim, dtype=np.float64)
            for start, stop in groups:
                g_rms = float(np.sqrt(np.mean(w_centered[:, start:stop] ** 2)))
                w_std[start:stop] = g_rms if g_rms >= eps else 1.0
            w_norm = w_centered / w_std[None, :]
        else:
            # mode == "norm_decoupled_group"
            n_groups = len(groups)
            w_dir = np.empty_like(w)
            log_scales = np.empty((n_samples, n_groups), dtype=np.float64)
            eps_sq = eps * eps
            for g_idx, (start, stop) in enumerate(groups):
                block = w[:, start:stop]
                s_g = np.sqrt(np.mean(block * block, axis=1) + eps_sq)
                w_dir[:, start:stop] = block / s_g[:, None]
                log_scales[:, g_idx] = np.log(s_g)

            w_mean = np.mean(w_dir, axis=0)
            w_std = np.ones(raw_dim, dtype=np.float64)
            w_norm = w_dir - w_mean[None, :]

            ls_mean = np.mean(log_scales, axis=0)
            ls_std_raw = np.std(log_scales, axis=0, ddof=0)
            ls_std = np.where(ls_std_raw < eps, 1.0, ls_std_raw)
            ls_min = np.min(log_scales, axis=0)
            ls_max = np.max(log_scales, axis=0)
            z_scale_norm = (
                (log_scales - ls_mean[None, :]) / ls_std[None, :]
            ) * self._config.scale_latent_weight

            log_scale_mean = ls_mean.astype(np.float32)
            log_scale_std = ls_std.astype(np.float32)
            log_scale_min = ls_min.astype(np.float32)
            log_scale_max = ls_max.astype(np.float32)

        _, singular_values, vt = np.linalg.svd(w_norm, full_matrices=False)
        dir_dim, explained_var = self._select_svd_rank(singular_values, n_samples, raw_dim)

        components = vt[:dir_dim, :]  # (d_dir, D)
        z_raw = w_norm @ components.T  # (M, d_dir)
        z_mean = np.mean(z_raw, axis=0)
        z_centered = z_raw - z_mean[None, :]
        # Isotropic scalar RMS scaling preserves Parseval energy weighting across SVD modes.
        rms = float(np.sqrt(np.mean(z_centered ** 2)))
        scale_val = rms if rms >= eps else 1.0
        z_std = np.full(dir_dim, scale_val, dtype=np.float64)
        z_dir_norm = z_centered / scale_val

        if mode == "norm_decoupled_group":
            if z_scale_norm is None:
                raise RuntimeError("Missing log-scale latent coordinates for norm_decoupled_group.")
            z_full = np.concatenate([z_dir_norm, z_scale_norm], axis=1).astype(np.float32)
            eff_latent_dim = dir_dim + len(groups)
        else:
            z_full = z_dir_norm.astype(np.float32)
            eff_latent_dim = dir_dim

        self._raw_weight_dim = raw_dim
        self._dir_latent_dim = dir_dim
        self._effective_latent_dim = int(eff_latent_dim)
        self._layer_groups = groups
        self._weight_mean = w_mean.astype(np.float32)
        self._weight_std = w_std.astype(np.float32)
        self._svd_components = components.astype(np.float32)
        self._latent_mean = z_mean.astype(np.float32)
        self._latent_std = z_std.astype(np.float32)
        self._log_scale_mean = log_scale_mean
        self._log_scale_std = log_scale_std
        self._log_scale_min = log_scale_min
        self._log_scale_max = log_scale_max

        return z_full, explained_var

    def encode_subspace_weights(self, weight_vectors: np.ndarray) -> np.ndarray:
        """Project ``(B, D)`` weight vectors into the fitted standardized latent space ``(B, d)``."""
        if (
            self._weight_mean is None
            or self._weight_std is None
            or self._svd_components is None
            or self._latent_mean is None
            or self._latent_std is None
            or len(self._layer_groups) == 0
        ):
            raise RuntimeError("Subspace statistics must be fitted before encoding weights.")

        w = np.asarray(weight_vectors, dtype=np.float64)
        if w.ndim != 2 or int(w.shape[1]) != self._raw_weight_dim:
            raise ValueError(
                f"Expected weight_vectors shape (B, {self._raw_weight_dim}), got {w.shape}."
            )
        if not bool(np.all(np.isfinite(w))):
            raise ValueError("weight_vectors must contain only finite values.")

        mode = self._config.normalization_mode
        w_mean64 = self._weight_mean.astype(np.float64)
        w_std64 = self._weight_std.astype(np.float64)
        comp64 = self._svd_components.astype(np.float64)
        z_mean64 = self._latent_mean.astype(np.float64)
        z_std64 = self._latent_std.astype(np.float64)

        if mode == "norm_decoupled_group":
            if self._log_scale_mean is None or self._log_scale_std is None:
                raise RuntimeError("Missing log-scale statistics for norm_decoupled_group.")
            eps_sq = self._config.norm_eps ** 2
            n_groups = len(self._layer_groups)
            w_dir = np.empty_like(w)
            log_scales = np.empty((w.shape[0], n_groups), dtype=np.float64)
            for g_idx, (start, stop) in enumerate(self._layer_groups):
                block = w[:, start:stop]
                s_g = np.sqrt(np.mean(block * block, axis=1) + eps_sq)
                w_dir[:, start:stop] = block / s_g[:, None]
                log_scales[:, g_idx] = np.log(s_g)
            w_norm = w_dir - w_mean64[None, :]
            z_dir_raw = w_norm @ comp64.T
            z_dir_norm = (z_dir_raw - z_mean64[None, :]) / z_std64[None, :]
            z_scale_norm = (
                (log_scales - self._log_scale_mean.astype(np.float64)[None, :])
                / self._log_scale_std.astype(np.float64)[None, :]
            ) * self._config.scale_latent_weight
            return np.concatenate([z_dir_norm, z_scale_norm], axis=1).astype(np.float32)

        w_norm = (w - w_mean64[None, :]) / w_std64[None, :]
        z_raw = w_norm @ comp64.T
        z_norm = (z_raw - z_mean64[None, :]) / z_std64[None, :]
        return z_norm.astype(np.float32)

    def _decode_latent(self, z_norm: np.ndarray) -> np.ndarray:
        """Map standardized latent vectors ``(B, d)`` back to raw weight space ``(B, D)`` in fp64."""
        if (
            self._latent_mean is None
            or self._latent_std is None
            or self._svd_components is None
            or self._weight_mean is None
            or self._weight_std is None
            or len(self._layer_groups) == 0
        ):
            raise RuntimeError("Subspace statistics are not initialized for decoding.")

        z64 = np.asarray(z_norm, dtype=np.float64)
        if z64.ndim != 2 or int(z64.shape[1]) != self._effective_latent_dim:
            raise ValueError(
                f"Expected z_norm shape (B, {self._effective_latent_dim}), got {z64.shape}."
            )

        mode = self._config.normalization_mode
        if mode == "norm_decoupled_group":
            if (
                self._log_scale_mean is None
                or self._log_scale_std is None
                or self._log_scale_min is None
                or self._log_scale_max is None
            ):
                raise RuntimeError("Log-scale statistics are not initialized for decoding.")
            z_dir_norm = z64[:, : self._dir_latent_dim]
            z_scale_norm = z64[:, self._dir_latent_dim :]

            z_dir_raw = z_dir_norm * self._latent_std[None, :].astype(np.float64) + (
                self._latent_mean[None, :].astype(np.float64)
            )
            w_dir_hat = z_dir_raw @ self._svd_components.astype(np.float64) + (
                self._weight_mean[None, :].astype(np.float64)
            )

            log_s_hat = (
                (z_scale_norm / self._config.scale_latent_weight)
                * self._log_scale_std[None, :].astype(np.float64)
                + self._log_scale_mean[None, :].astype(np.float64)
            )
            margin = self._config.log_scale_clip_margin
            low = self._log_scale_min[None, :].astype(np.float64) - margin
            high = self._log_scale_max[None, :].astype(np.float64) + margin
            log_s_hat = np.clip(log_s_hat, low, high)
            s_hat = np.exp(log_s_hat)

            w_hat = np.empty_like(w_dir_hat)
            eps_sq = self._config.norm_eps ** 2
            for g_idx, (start, stop) in enumerate(self._layer_groups):
                dir_slice = w_dir_hat[:, start:stop]
                if self._config.renormalize_decoded_direction:
                    dir_rms = np.sqrt(np.mean(dir_slice * dir_slice, axis=1, keepdims=True) + eps_sq)
                    dir_slice = dir_slice / dir_rms
                w_hat[:, start:stop] = dir_slice * s_hat[:, g_idx : g_idx + 1]
            return w_hat.astype(np.float32)

        z_raw = z64 * self._latent_std[None, :].astype(np.float64) + (
            self._latent_mean[None, :].astype(np.float64)
        )
        w_norm = z_raw @ self._svd_components.astype(np.float64)
        w_hat = w_norm * self._weight_std[None, :].astype(np.float64) + (
            self._weight_mean[None, :].astype(np.float64)
        )
        return w_hat.astype(np.float32)

    def decode_subspace_weights(self, z_norm: np.ndarray) -> np.ndarray:
        """Public fp32/fp64 wrapper decoding latent codes ``(B, d)`` to weight space ``(B, D)``."""
        return self._decode_latent(z_norm)

    def reconstruct_weights(self, weight_vectors: np.ndarray) -> np.ndarray:
        """Encode and decode ``weight_vectors`` through the fitted normalizer and SVD subspace."""
        return self._decode_latent(self.encode_subspace_weights(weight_vectors))

    def _build_velocity_net(self, cond_dim: int) -> _ConditionalVelocityNet:
        return _ConditionalVelocityNet(
            latent_dim=self._effective_latent_dim,
            cond_dim=cond_dim,
            hidden_dim=self._config.hidden_dim,
            n_blocks=self._config.n_blocks,
            cond_z_clip=self._config.cond_z_clip,
            use_cond_layernorm=self._config.use_cond_layernorm,
            cond_ood_decay_scale=self._config.cond_ood_decay_scale,
            cond_ood_decay_threshold=self._config.cond_ood_decay_threshold,
            cond_norm_mode=self._config.cond_norm_mode,
        )

    def fit(
        self,
        weight_vectors: np.ndarray,
        ghost_graphs: Sequence[GhostGraph],
        *,
        layer_groups: Sequence[tuple[int, int]] | None = None,
        runtime_config: RuntimePrecisionConfig | None = None,
    ) -> WeightDiffusionTrainResult:
        """Fit the SVD weight subspace, ``GhostConditioner``, and Rectified Flow velocity network."""
        if not isinstance(ghost_graphs, Sequence) or len(ghost_graphs) < 2:
            raise ValueError("ghost_graphs must be a sequence of at least 2 GhostGraph instances.")

        w_arr = np.asarray(weight_vectors, dtype=np.float32)
        if w_arr.ndim != 2 or w_arr.shape[0] != len(ghost_graphs):
            raise ValueError(
                f"weight_vectors leading axis ({w_arr.shape[0] if w_arr.ndim == 2 else 'N/A'}) "
                f"must match len(ghost_graphs) ({len(ghost_graphs)})."
            )

        # Subspace SVD and conditioner statistics always run in fp64/fp32 on CPU.
        z_data, explained_var = self._fit_subspace(w_arr, layer_groups=layer_groups)
        cond_data = self._conditioner.fit_transform(ghost_graphs)

        n_samples = int(z_data.shape[0])
        cond_dim = int(cond_data.shape[1])

        resolved = None if runtime_config is None else resolve_runtime(runtime_config)
        train_device = torch.device("cpu") if resolved is None else resolved.device

        torch.manual_seed(self._config.seed)
        gen = torch.Generator(device="cpu").manual_seed(self._config.seed)

        net = self._build_velocity_net(cond_dim).to(device=train_device)
        optimizer = torch.optim.AdamW(
            net.parameters(),
            lr=self._config.lr,
            weight_decay=self._config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(self._config.epochs, 1),
            eta_min=self._config.lr * 0.05,
        )

        z_tensor = torch.from_numpy(np.array(z_data, dtype=np.float32, copy=True)).to(
            device=train_device
        )
        c_tensor = torch.from_numpy(np.array(cond_data, dtype=np.float32, copy=True)).to(
            device=train_device
        )
        batch_size = min(self._config.batch_size, n_samples)

        net.train()
        loss_history: list[float] = []
        for _ in range(self._config.epochs):
            perm = torch.randperm(n_samples, generator=gen).to(device=train_device)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                z1 = z_tensor.index_select(0, idx)
                c = c_tensor.index_select(0, idx)
                bsz = int(z1.shape[0])

                eps = torch.randn(z1.shape, dtype=torch.float32, generator=gen).to(
                    device=train_device
                )
                t = torch.rand((bsz,), dtype=torch.float32, generator=gen).to(device=train_device)
                t_col = t.unsqueeze(-1)
                z_t = (1.0 - t_col) * eps + t_col * z1
                target_v = z1 - eps

                if self._config.cfg_dropout > 0.0:
                    drop_mask = (
                        torch.rand((bsz, 1), dtype=torch.float32, generator=gen)
                        < self._config.cfg_dropout
                    ).to(device=train_device)
                    c_in = torch.where(drop_mask, torch.zeros_like(c), c)
                else:
                    c_in = c

                if resolved is not None:
                    with autocast_context(resolved, phase="train"):
                        pred_v = net(z_t, t, c_in)
                    with autocast_context(resolved, phase="loss"):
                        loss = torch.mean((pred_v.float() - target_v.float()) ** 2)
                else:
                    pred_v = net(z_t, t, c_in)
                    loss = torch.mean((pred_v - target_v) ** 2)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self._config.grad_clip_norm > 0.0:
                    nn.utils.clip_grad_norm_(net.parameters(), self._config.grad_clip_norm)
                optimizer.step()

                epoch_loss += float(loss.detach().cpu().item())
                n_batches += 1

            scheduler.step()
            loss_history.append(epoch_loss / float(max(n_batches, 1)))

        net = net.to(device="cpu")
        net.eval()
        self._net = net
        self._reflow_generation = 0

        scale_dim = self._effective_latent_dim - self._dir_latent_dim
        return WeightDiffusionTrainResult(
            n_samples=n_samples,
            raw_weight_dim=self._raw_weight_dim,
            latent_dim=self._effective_latent_dim,
            explained_variance_ratio=explained_var,
            initial_loss=float(loss_history[0]),
            final_loss=float(loss_history[-1]),
            loss_history=tuple(loss_history),
            dir_latent_dim=self._dir_latent_dim,
            scale_latent_dim=int(scale_dim),
            normalization_mode=self._config.normalization_mode,
        )

    def compute_condition_ood_diagnostics(self, ghost_graph: GhostGraph) -> dict[str, Any]:
        """Compute domain-agnostic OOD distance and gate attenuation diagnostics for ``ghost_graph``."""
        if not self.is_fitted:
            raise RuntimeError(
                "ConditionalWeightDiffusion must be fitted before computing OOD diagnostics."
            )
        cond_vec = self._conditioner.transform(ghost_graph).astype(np.float64)
        raw_rms_norm = float(math.sqrt(float(np.mean(cond_vec * cond_vec)) + 1e-12))
        raw_l2_norm = float(np.linalg.norm(cond_vec))
        raw_max_abs_z = float(np.max(np.abs(cond_vec)))
        clip_val = self._config.cond_z_clip
        if clip_val is not None:
            clipped_vec = clip_val * np.tanh(cond_vec / clip_val)
        else:
            clipped_vec = cond_vec
        clipped_max_abs_z = float(np.max(np.abs(clipped_vec)))
        decay_scale = self._config.cond_ood_decay_scale
        if decay_scale is None:
            ood_gate = 1.0
        else:
            excess = max(raw_rms_norm - self._config.cond_ood_decay_threshold, 0.0)
            ratio = excess / decay_scale
            ood_gate = float(math.exp(-(ratio * ratio)))
        return {
            "raw_rms_norm": raw_rms_norm,
            "raw_l2_norm": raw_l2_norm,
            "raw_max_abs_z": raw_max_abs_z,
            "clipped_max_abs_z": clipped_max_abs_z,
            "ood_gate": ood_gate,
            "is_ood_attenuated": bool(ood_gate < 0.999),
        }

    @torch.no_grad()
    def _integrate_ode(
        self,
        z0: torch.Tensor,
        cond: torch.Tensor,
        *,
        steps: int,
        guidance_scale: float,
    ) -> torch.Tensor:
        net = self._net
        if net is None:
            raise RuntimeError("Velocity network is not initialized.")
        net.eval()

        n_gen = int(z0.shape[0])
        uncond = torch.zeros_like(cond)
        dt = 1.0 / float(steps)
        delta_clip = self._config.cfg_delta_norm_clip
        vel_clip = self._config.cfg_velocity_norm_clip

        def _velocity(z_curr: torch.Tensor, t_scalar: float) -> torch.Tensor:
            t_vec = torch.full((n_gen,), t_scalar, dtype=torch.float32, device=z_curr.device)
            v_cond = net(z_curr, t_vec, cond)
            if guidance_scale == 1.0 or self._config.cfg_dropout == 0.0:
                v_out = v_cond
            else:
                v_uncond = net(z_curr, t_vec, uncond)
                if guidance_scale < 1.0:
                    # Convex interpolation between v_uncond and v_cond cannot overshoot.
                    v_out = (1.0 - guidance_scale) * v_uncond + guidance_scale * v_cond
                else:
                    # Clamp only the CFG extrapolation excess (w - 1) * (v_cond - v_uncond)
                    # by dimension-invariant RMS norm so w -> 1.0 is continuous and v_cond
                    # is never degraded in high-dimensional latent spaces.
                    delta = v_cond - v_uncond
                    if delta_clip is not None:
                        d_rms = torch.sqrt(torch.mean(delta * delta, dim=-1, keepdim=True) + 1e-12)
                        d_scale = torch.clamp(delta_clip / (d_rms + 1e-12), max=1.0)
                        delta = delta * d_scale
                    v_out = v_cond + (guidance_scale - 1.0) * delta
            if vel_clip is not None:
                v_rms = torch.sqrt(torch.mean(v_out * v_out, dim=-1, keepdim=True) + 1e-12)
                v_scale = torch.clamp(vel_clip / (v_rms + 1e-12), max=1.0)
                v_out = v_out * v_scale
            return v_out

        z = z0
        for step_idx in range(steps):
            t0 = float(step_idx) * dt
            t1 = min(1.0, float(step_idx + 1) * dt)
            v0 = _velocity(z, t0)
            z_pred = z + dt * v0
            if step_idx < steps - 1:
                v1 = _velocity(z_pred, t1)
                z = z + 0.5 * dt * (v0 + v1)
            else:
                z = z_pred
        return z

    @torch.no_grad()
    def sample_weights(
        self,
        ghost_graph: GhostGraph,
        *,
        seed: int,
        n_samples: int = 1,
        guidance_scale: float | None = None,
        steps: int | None = None,
    ) -> np.ndarray:
        """Generate weight vectors from pure Gaussian noise via reverse Rectified Flow ODE.

        Executes strictly under ``@torch.no_grad()`` with ZERO gradient steps.

        Returns
        -------
        np.ndarray
            Shape ``(D,)`` when ``n_samples == 1``, or ``(n_samples, D)`` when ``n_samples > 1``.
        """
        if not self.is_fitted or self._net is None:
            raise RuntimeError("ConditionalWeightDiffusion must be fitted before sampling.")

        seed_val = _validate_int(seed, "seed")
        n_gen = _validate_positive_int(n_samples, "n_samples")
        w_cfg = (
            self._config.guidance_scale
            if guidance_scale is None
            else _validate_float(guidance_scale, "guidance_scale", min_value=0.0)
        )
        n_steps = (
            self._config.diffusion_steps
            if steps is None
            else _validate_positive_int(steps, "steps")
        )

        cond_vec = self._conditioner.transform(ghost_graph)
        cond = torch.from_numpy(np.array(cond_vec, dtype=np.float32, copy=True)).unsqueeze(0)
        cond = cond.expand(n_gen, -1).contiguous()

        gen = torch.Generator(device="cpu").manual_seed(seed_val)
        z0 = torch.randn((n_gen, self._effective_latent_dim), dtype=torch.float32, generator=gen)

        z1 = self._integrate_ode(z0, cond, steps=n_steps, guidance_scale=w_cfg)
        z_np = z1.detach().cpu().numpy()
        decoded = self._decode_latent(z_np)
        if not bool(np.all(np.isfinite(decoded))):
            raise ValueError("Sampled weights contain non-finite values.")
        if n_gen == 1:
            return decoded[0]
        return decoded

    @torch.no_grad()
    def generate_reflow_pairs(
        self,
        ghost_graphs: Sequence[GhostGraph],
        *,
        n_pairs_per_graph: int = 4,
        teacher_steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int = 0,
    ) -> ReflowPairDataset:
        """Generate ``(z0, z1_teacher, cond)`` pairs under ``@torch.no_grad()`` without storing graphs."""
        if not self.is_fitted or self._net is None:
            raise RuntimeError(
                "ConditionalWeightDiffusion must be fitted before generating reflow pairs."
            )
        if not isinstance(ghost_graphs, Sequence) or len(ghost_graphs) == 0:
            raise ValueError("ghost_graphs must be a non-empty sequence of GhostGraph instances.")

        n_per = _validate_positive_int(n_pairs_per_graph, "n_pairs_per_graph")
        steps_val = (
            self._config.diffusion_steps
            if teacher_steps is None
            else _validate_positive_int(teacher_steps, "teacher_steps")
        )
        w_cfg = (
            self._config.guidance_scale
            if guidance_scale is None
            else _validate_float(guidance_scale, "guidance_scale", min_value=0.0)
        )
        seed_val = _validate_int(seed, "seed")

        cond_base = self._conditioner.transform_batch(ghost_graphs)  # (M, C)
        cond_rep = np.repeat(cond_base, n_per, axis=0).astype(np.float32, copy=True)
        n_total = int(cond_rep.shape[0])

        gen = torch.Generator(device="cpu").manual_seed(seed_val)
        z0 = torch.randn((n_total, self._effective_latent_dim), dtype=torch.float32, generator=gen)
        cond_t = torch.from_numpy(cond_rep)

        z1 = self._integrate_ode(z0, cond_t, steps=steps_val, guidance_scale=w_cfg)

        z0_np = z0.detach().cpu().numpy().astype(np.float32, copy=True)
        z1_np = z1.detach().cpu().numpy().astype(np.float32, copy=True)
        return ReflowPairDataset(
            z0=z0_np,
            z1=z1_np,
            cond=cond_rep,
            teacher_steps=steps_val,
            guidance_scale=w_cfg,
        )

    def distill_reflow(
        self,
        reflow_pairs: ReflowPairDataset,
        *,
        epochs: int = 200,
        batch_size: int | None = None,
        lr: float | None = None,
        student_steps: int = 4,
        seed: int = 0,
        runtime_config: RuntimePrecisionConfig | None = None,
    ) -> tuple[ConditionalWeightDiffusion, ReflowDistillResult]:
        """Distill a straight-trajectory student sharing the teacher's subspace and conditioner."""
        if not self.is_fitted or self._net is None:
            raise RuntimeError("Teacher ConditionalWeightDiffusion must be fitted before distillation.")
        if not isinstance(reflow_pairs, ReflowPairDataset):
            raise ValueError("reflow_pairs must be a ReflowPairDataset instance.")
        if int(reflow_pairs.z0.shape[1]) != self._effective_latent_dim:
            raise ValueError(
                f"reflow_pairs latent dim ({reflow_pairs.z0.shape[1]}) must match "
                f"teacher latent dim ({self._effective_latent_dim})."
            )
        if int(reflow_pairs.cond.shape[1]) != self._conditioner.feature_dim:
            raise ValueError(
                f"reflow_pairs cond dim ({reflow_pairs.cond.shape[1]}) must match "
                f"teacher conditioner dim ({self._conditioner.feature_dim})."
            )

        epochs_val = _validate_positive_int(epochs, "epochs")
        student_steps_val = _validate_positive_int(student_steps, "student_steps")
        bs_val = (
            self._config.batch_size
            if batch_size is None
            else _validate_positive_int(batch_size, "batch_size")
        )
        lr_val = (
            self._config.lr
            if lr is None
            else _validate_float(lr, "lr", strict_pos=True)
        )
        seed_val = _validate_int(seed, "seed")

        # Student bakes teacher's CFG into a direct conditional velocity field (1 NFE per step).
        student_cfg = replace(
            self._config,
            diffusion_steps=student_steps_val,
            epochs=epochs_val,
            batch_size=bs_val,
            lr=lr_val,
            cfg_dropout=0.0,
            guidance_scale=1.0,
            seed=seed_val,
        )

        student = ConditionalWeightDiffusion(config=student_cfg)
        student._conditioner = GhostConditioner.from_dict(self._conditioner.to_dict())
        student._raw_weight_dim = self._raw_weight_dim
        student._dir_latent_dim = self._dir_latent_dim
        student._effective_latent_dim = self._effective_latent_dim
        student._layer_groups = self._layer_groups
        student._reflow_generation = self._reflow_generation + 1

        if (
            self._weight_mean is None
            or self._weight_std is None
            or self._svd_components is None
            or self._latent_mean is None
            or self._latent_std is None
        ):
            raise RuntimeError("Teacher subspace statistics are missing.")
        student._weight_mean = self._weight_mean.copy()
        student._weight_std = self._weight_std.copy()
        student._svd_components = self._svd_components.copy()
        student._latent_mean = self._latent_mean.copy()
        student._latent_std = self._latent_std.copy()
        if self._log_scale_mean is not None:
            student._log_scale_mean = self._log_scale_mean.copy()
        if self._log_scale_std is not None:
            student._log_scale_std = self._log_scale_std.copy()
        if self._log_scale_min is not None:
            student._log_scale_min = self._log_scale_min.copy()
        if self._log_scale_max is not None:
            student._log_scale_max = self._log_scale_max.copy()

        resolved = None if runtime_config is None else resolve_runtime(runtime_config)
        train_device = torch.device("cpu") if resolved is None else resolved.device

        torch.manual_seed(seed_val)
        gen = torch.Generator(device="cpu").manual_seed(seed_val)

        student_net = student._build_velocity_net(self._conditioner.feature_dim)
        # Warm-start student from teacher velocity weights.
        student_net.load_state_dict(
            {k: v.detach().cpu().clone() for k, v in self._net.state_dict().items()},
            strict=True,
        )
        student_net = student_net.to(device=train_device)

        optimizer = torch.optim.AdamW(
            student_net.parameters(),
            lr=lr_val,
            weight_decay=student_cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(epochs_val, 1),
            eta_min=lr_val * 0.05,
        )

        z0_tensor = torch.from_numpy(np.array(reflow_pairs.z0, dtype=np.float32, copy=True)).to(
            device=train_device
        )
        z1_tensor = torch.from_numpy(np.array(reflow_pairs.z1, dtype=np.float32, copy=True)).to(
            device=train_device
        )
        c_tensor = torch.from_numpy(np.array(reflow_pairs.cond, dtype=np.float32, copy=True)).to(
            device=train_device
        )
        n_pairs = reflow_pairs.n_pairs
        eff_batch = min(bs_val, n_pairs)

        student_net.train()
        loss_history: list[float] = []
        for _ in range(epochs_val):
            perm = torch.randperm(n_pairs, generator=gen).to(device=train_device)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n_pairs, eff_batch):
                idx = perm[start : start + eff_batch]
                z0_b = z0_tensor.index_select(0, idx)
                z1_b = z1_tensor.index_select(0, idx)
                c_b = c_tensor.index_select(0, idx)
                bsz = int(z0_b.shape[0])

                t = torch.rand((bsz,), dtype=torch.float32, generator=gen).to(device=train_device)
                t_col = t.unsqueeze(-1)
                z_t = (1.0 - t_col) * z0_b + t_col * z1_b
                target_v = z1_b - z0_b

                if resolved is not None:
                    with autocast_context(resolved, phase="train"):
                        pred_v = student_net(z_t, t, c_b)
                    with autocast_context(resolved, phase="loss"):
                        loss = torch.mean((pred_v.float() - target_v.float()) ** 2)
                else:
                    pred_v = student_net(z_t, t, c_b)
                    loss = torch.mean((pred_v - target_v) ** 2)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if student_cfg.grad_clip_norm > 0.0:
                    nn.utils.clip_grad_norm_(student_net.parameters(), student_cfg.grad_clip_norm)
                optimizer.step()

                epoch_loss += float(loss.detach().cpu().item())
                n_batches += 1

            scheduler.step()
            loss_history.append(epoch_loss / float(max(n_batches, 1)))

        student_net = student_net.to(device="cpu")
        student_net.eval()
        student._net = student_net

        result = ReflowDistillResult(
            n_pairs=n_pairs,
            latent_dim=student._effective_latent_dim,
            teacher_steps=reflow_pairs.teacher_steps,
            student_steps=student_steps_val,
            reflow_generation=student._reflow_generation,
            initial_loss=float(loss_history[0]),
            final_loss=float(loss_history[-1]),
            loss_history=tuple(loss_history),
        )
        return student, result

    def _is_legacy_v2_compatible(self) -> bool:
        return (
            self._config.normalization_mode == "coord_zscore"
            and self._config.svd_variance_threshold is None
            and self._config.cond_norm_mode == "none"
            and self._config.cfg_delta_norm_clip is None
            and self._config.cfg_velocity_norm_clip is None
            and self._reflow_generation == 0
        )

    def save(self, path: str | Path) -> Path:
        """Serialize the fitted ``ConditionalWeightDiffusion`` model to ``path`` as ``safetensors``."""
        if (
            not self.is_fitted
            or self._net is None
            or self._weight_mean is None
            or self._weight_std is None
            or self._svd_components is None
            or self._latent_mean is None
            or self._latent_std is None
        ):
            raise RuntimeError("Cannot save an unfitted ConditionalWeightDiffusion model.")

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        use_v2 = self._is_legacy_v2_compatible()
        raw_tensors: dict[str, torch.Tensor] = {
            "stats.weight_mean": torch.from_numpy(np.asarray(self._weight_mean, dtype=np.float32)),
            "stats.weight_std": torch.from_numpy(np.asarray(self._weight_std, dtype=np.float32)),
            "stats.svd_components": torch.from_numpy(
                np.asarray(self._svd_components, dtype=np.float32)
            ),
            "stats.latent_mean": torch.from_numpy(np.asarray(self._latent_mean, dtype=np.float32)),
            "stats.latent_std": torch.from_numpy(np.asarray(self._latent_std, dtype=np.float32)),
        }
        if not use_v2 and self._config.normalization_mode == "norm_decoupled_group":
            if (
                self._log_scale_mean is None
                or self._log_scale_std is None
                or self._log_scale_min is None
                or self._log_scale_max is None
            ):
                raise RuntimeError("Missing log-scale statistics when saving v3 checkpoint.")
            raw_tensors["stats.log_scale_mean"] = torch.from_numpy(
                np.asarray(self._log_scale_mean, dtype=np.float32)
            )
            raw_tensors["stats.log_scale_std"] = torch.from_numpy(
                np.asarray(self._log_scale_std, dtype=np.float32)
            )
            raw_tensors["stats.log_scale_min"] = torch.from_numpy(
                np.asarray(self._log_scale_min, dtype=np.float32)
            )
            raw_tensors["stats.log_scale_max"] = torch.from_numpy(
                np.asarray(self._log_scale_max, dtype=np.float32)
            )

        for key, val in self._net.state_dict().items():
            raw_tensors[f"net.{key}"] = val

        tensors: dict[str, torch.Tensor] = {}
        for key, val in raw_tensors.items():
            tensor = val.detach().cpu().contiguous().clone()
            if tensor.is_floating_point() or tensor.is_complex():
                if not bool(torch.all(torch.isfinite(tensor)).item()):
                    raise ValueError(f"Cannot save non-finite tensor {key!r}.")
            tensors[key] = tensor

        if use_v2:
            sf_metadata: dict[str, str] = {
                "format": _CHECKPOINT_FORMAT_V2,
                "config_json": json.dumps(self._config.to_dict(), sort_keys=True, allow_nan=False),
                "conditioner_json": json.dumps(
                    self._conditioner.to_dict(), sort_keys=True, allow_nan=False
                ),
                "raw_weight_dim": str(self._raw_weight_dim),
                "effective_latent_dim": str(self._effective_latent_dim),
            }
        else:
            sf_metadata = {
                "format": _CHECKPOINT_FORMAT_V3,
                "config_json": json.dumps(self._config.to_dict(), sort_keys=True, allow_nan=False),
                "conditioner_json": json.dumps(
                    self._conditioner.to_dict(), sort_keys=True, allow_nan=False
                ),
                "raw_weight_dim": str(self._raw_weight_dim),
                "effective_latent_dim": str(self._effective_latent_dim),
                "dir_latent_dim": str(self._dir_latent_dim),
                "layer_groups_json": json.dumps(
                    [[int(s), int(e)] for s, e in self._layer_groups], allow_nan=False
                ),
                "reflow_generation": str(self._reflow_generation),
            }

        safetensors_save_file(tensors, str(out_path), metadata=sf_metadata)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> ConditionalWeightDiffusion:
        """Load a serialized ``ConditionalWeightDiffusion`` model from a ``v2`` or ``v3`` ``safetensors`` file."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"WeightDiffusion checkpoint not found: {in_path}")

        try:
            with safe_open(str(in_path), framework="pt", device="cpu") as handle:
                raw_meta = handle.metadata()
                if not isinstance(raw_meta, Mapping):
                    raise ValueError("Missing safetensors metadata header.")
                fmt = raw_meta.get("format")
                if fmt == _CHECKPOINT_FORMAT_V2:
                    expected_meta_keys = _METADATA_KEYS_V2
                elif fmt == _CHECKPOINT_FORMAT_V3:
                    expected_meta_keys = _METADATA_KEYS_V3
                else:
                    raise ValueError(
                        f"Invalid ConditionalWeightDiffusion checkpoint format: {fmt!r}."
                    )

                actual_meta_keys = set(raw_meta.keys())
                missing_meta = sorted(expected_meta_keys - actual_meta_keys)
                extra_meta = sorted(actual_meta_keys - expected_meta_keys)
                if missing_meta or extra_meta:
                    raise ValueError(
                        f"ConditionalWeightDiffusion metadata key mismatch: "
                        f"missing={missing_meta}, extra={extra_meta}."
                    )

                cfg_dict = _parse_json_object(raw_meta["config_json"], "config_json")
                cond_dict = _parse_json_object(raw_meta["conditioner_json"], "conditioner_json")
                raw_weight_dim = _parse_positive_int_str(raw_meta["raw_weight_dim"], "raw_weight_dim")
                effective_latent_dim = _parse_positive_int_str(
                    raw_meta["effective_latent_dim"], "effective_latent_dim"
                )

                try:
                    cfg = WeightDiffusionConfig.from_dict(cfg_dict)
                    conditioner = GhostConditioner.from_dict(cond_dict)
                except (TypeError, KeyError, ValueError) as exc:
                    raise ValueError(f"Invalid checkpoint configuration payload: {exc}") from exc

                if not conditioner.is_fitted:
                    raise ValueError("Loaded GhostConditioner must be fitted.")

                if fmt == _CHECKPOINT_FORMAT_V2:
                    dir_latent_dim = effective_latent_dim
                    layer_groups = ((0, raw_weight_dim),)
                    reflow_generation = 0
                    if effective_latent_dim > raw_weight_dim:
                        raise ValueError(
                            f"effective_latent_dim ({effective_latent_dim}) exceeds "
                            f"raw_weight_dim ({raw_weight_dim})."
                        )
                    if effective_latent_dim > cfg.latent_dim:
                        raise ValueError(
                            f"effective_latent_dim ({effective_latent_dim}) exceeds "
                            f"config.latent_dim ({cfg.latent_dim})."
                        )
                else:
                    dir_latent_dim = _parse_positive_int_str(
                        raw_meta["dir_latent_dim"], "dir_latent_dim"
                    )
                    raw_groups = _parse_json_list(
                        raw_meta["layer_groups_json"], "layer_groups_json"
                    )
                    layer_groups = _validate_layer_groups(raw_groups, raw_weight_dim)
                    reflow_generation = _parse_nonneg_int_str(
                        raw_meta["reflow_generation"], "reflow_generation"
                    )
                    if dir_latent_dim > raw_weight_dim:
                        raise ValueError(
                            f"dir_latent_dim ({dir_latent_dim}) exceeds "
                            f"raw_weight_dim ({raw_weight_dim})."
                        )
                    if cfg.svd_variance_threshold is None and dir_latent_dim > cfg.latent_dim:
                        raise ValueError(
                            f"dir_latent_dim ({dir_latent_dim}) exceeds "
                            f"config.latent_dim ({cfg.latent_dim})."
                        )
                    if (
                        cfg.svd_variance_threshold is not None
                        and cfg.max_latent_dim is not None
                        and dir_latent_dim > cfg.max_latent_dim
                    ):
                        raise ValueError(
                            f"dir_latent_dim ({dir_latent_dim}) exceeds "
                            f"config.max_latent_dim ({cfg.max_latent_dim})."
                        )
                    expected_eff = (
                        dir_latent_dim + len(layer_groups)
                        if cfg.normalization_mode == "norm_decoupled_group"
                        else dir_latent_dim
                    )
                    if effective_latent_dim != expected_eff:
                        raise ValueError(
                            f"effective_latent_dim ({effective_latent_dim}) does not match "
                            f"expected ({expected_eff}) for normalization_mode={cfg.normalization_mode!r}."
                        )

                net = _ConditionalVelocityNet(
                    latent_dim=effective_latent_dim,
                    cond_dim=conditioner.feature_dim,
                    hidden_dim=cfg.hidden_dim,
                    n_blocks=cfg.n_blocks,
                    cond_z_clip=cfg.cond_z_clip,
                    use_cond_layernorm=cfg.use_cond_layernorm,
                    cond_ood_decay_scale=cfg.cond_ood_decay_scale,
                    cond_ood_decay_threshold=cfg.cond_ood_decay_threshold,
                    cond_norm_mode=cfg.cond_norm_mode,
                )

                expected_stats_shapes: dict[str, tuple[int, ...]] = {
                    "stats.weight_mean": (raw_weight_dim,),
                    "stats.weight_std": (raw_weight_dim,),
                    "stats.svd_components": (dir_latent_dim, raw_weight_dim),
                    "stats.latent_mean": (dir_latent_dim,),
                    "stats.latent_std": (dir_latent_dim,),
                }
                has_log_scale_stats = (
                    fmt == _CHECKPOINT_FORMAT_V3
                    and cfg.normalization_mode == "norm_decoupled_group"
                )
                if has_log_scale_stats:
                    n_groups = len(layer_groups)
                    expected_stats_shapes["stats.log_scale_mean"] = (n_groups,)
                    expected_stats_shapes["stats.log_scale_std"] = (n_groups,)
                    expected_stats_shapes["stats.log_scale_min"] = (n_groups,)
                    expected_stats_shapes["stats.log_scale_max"] = (n_groups,)

                expected_net_sd = net.state_dict()
                expected_keys = set(expected_stats_shapes.keys()) | {
                    f"net.{key}" for key in expected_net_sd.keys()
                }
                actual_keys = set(handle.keys())
                missing_keys = sorted(expected_keys - actual_keys)
                extra_keys = sorted(actual_keys - expected_keys)
                if missing_keys or extra_keys:
                    raise ValueError(
                        f"ConditionalWeightDiffusion tensor key mismatch: "
                        f"missing={missing_keys}, extra={extra_keys}."
                    )

                def _read_stat(stat_key: str, *, strict_positive: bool = False) -> np.ndarray:
                    tensor = handle.get_tensor(stat_key)
                    expected_shape = expected_stats_shapes[stat_key]
                    actual_shape = tuple(int(d) for d in tensor.shape)
                    if actual_shape != expected_shape:
                        raise ValueError(
                            f"Shape mismatch for {stat_key!r}: "
                            f"expected {expected_shape}, got {actual_shape}."
                        )
                    if tensor.dtype != torch.float32:
                        raise ValueError(
                            f"Dtype mismatch for {stat_key!r}: "
                            f"expected torch.float32, got {tensor.dtype}."
                        )
                    if not bool(torch.all(torch.isfinite(tensor)).item()):
                        raise ValueError(f"Tensor {stat_key!r} contains non-finite values.")
                    if strict_positive and not bool(torch.all(tensor > 0.0).item()):
                        raise ValueError(
                            f"Tensor {stat_key!r} must contain strictly positive values."
                        )
                    return tensor.detach().cpu().contiguous().numpy().copy()

                weight_mean = _read_stat("stats.weight_mean")
                weight_std = _read_stat("stats.weight_std", strict_positive=True)
                svd_components = _read_stat("stats.svd_components")
                latent_mean = _read_stat("stats.latent_mean")
                latent_std = _read_stat("stats.latent_std", strict_positive=True)
                log_scale_mean = (
                    _read_stat("stats.log_scale_mean") if has_log_scale_stats else None
                )
                log_scale_std = (
                    _read_stat("stats.log_scale_std", strict_positive=True)
                    if has_log_scale_stats
                    else None
                )
                log_scale_min = (
                    _read_stat("stats.log_scale_min") if has_log_scale_stats else None
                )
                log_scale_max = (
                    _read_stat("stats.log_scale_max") if has_log_scale_stats else None
                )

                net_state: dict[str, torch.Tensor] = {}
                for key, ref_tensor in expected_net_sd.items():
                    full_key = f"net.{key}"
                    tensor = handle.get_tensor(full_key)
                    expected_shape = tuple(int(d) for d in ref_tensor.shape)
                    actual_shape = tuple(int(d) for d in tensor.shape)
                    if actual_shape != expected_shape:
                        raise ValueError(
                            f"Shape mismatch for {full_key!r}: "
                            f"expected {expected_shape}, got {actual_shape}."
                        )
                    if tensor.dtype != ref_tensor.dtype:
                        raise ValueError(
                            f"Dtype mismatch for {full_key!r}: "
                            f"expected {ref_tensor.dtype}, got {tensor.dtype}."
                        )
                    if tensor.is_floating_point() or tensor.is_complex():
                        if not bool(torch.all(torch.isfinite(tensor)).item()):
                            raise ValueError(f"Tensor {full_key!r} contains non-finite values.")
                    net_state[key] = tensor.detach().cpu().contiguous().clone()
        except (SafetensorError, OSError, RuntimeError, ValueError) as exc:
            if isinstance(exc, ValueError):
                raise
            raise ValueError(
                f"Failed to load ConditionalWeightDiffusion safetensors {in_path}: {exc}"
            ) from exc

        net.load_state_dict(net_state, strict=True)
        net.eval()

        instance = cls(config=cfg)
        instance._conditioner = conditioner
        instance._raw_weight_dim = raw_weight_dim
        instance._dir_latent_dim = dir_latent_dim
        instance._effective_latent_dim = effective_latent_dim
        instance._layer_groups = layer_groups
        instance._reflow_generation = reflow_generation
        instance._weight_mean = weight_mean
        instance._weight_std = weight_std
        instance._svd_components = svd_components
        instance._latent_mean = latent_mean
        instance._latent_std = latent_std
        instance._log_scale_mean = log_scale_mean
        instance._log_scale_std = log_scale_std
        instance._log_scale_min = log_scale_min
        instance._log_scale_max = log_scale_max
        instance._net = net
        return instance
