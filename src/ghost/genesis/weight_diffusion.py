"""Conditional Weight Diffusion core engine via Rectified Flow / Flow Matching (M7C-1, R7C1-3).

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
      ``t = 0`` to ``t = 1`` via Heun (2nd-order Runge-Kutta) steps using CFG:
      ``v_cfg(z, t, c) = v_phi(z, t, 0) + w * (v_phi(z, t, c) - v_phi(z, t, 0))``
      then map ``z_1`` back to full weight space ``R^D`` via inverse SVD & unstandardization.

Strict Anti-Shortcut Invariants
-------------------------------
- ZERO raw training ``weight_vectors`` or ``ghost_graphs`` are stored on the instance.
- ZERO gradient computation or optimizer calls inside ``sample_weights``.
- ZERO imports from ``ghost.worlds`` or ``scipy``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file as safetensors_save_file
from torch import nn

from ghost.core.types import GhostGraph
from ghost.genesis.conditioning import GhostConditionConfig, GhostConditioner

_EPS = 1e-6
_CHECKPOINT_FORMAT = "ghost_conditional_weight_diffusion_safetensors_v2"
_METADATA_KEYS = frozenset(
    {
        "format",
        "config_json",
        "conditioner_json",
        "raw_weight_dim",
        "effective_latent_dim",
    }
)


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


def _parse_positive_int_str(raw_val: Any, name: str) -> int:
    if not isinstance(raw_val, str) or not raw_val.isascii() or not raw_val.isdigit():
        raise ValueError(f"{name} must be a positive base-10 integer string (got {raw_val!r}).")
    ival = int(raw_val)
    if ival <= 0:
        raise ValueError(f"{name} must be > 0 (got {ival}).")
    return ival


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


def _validate_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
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
    if max_exclusive is not None and fval >= max_exclusive:
        raise ValueError(f"{name} must be < {max_exclusive} (got {fval}).")
    return fval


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
        if not isinstance(self.use_cond_layernorm, bool):
            raise ValueError(
                f"use_cond_layernorm must be a bool (got {self.use_cond_layernorm!r})."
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
            # Backward compatibility: pre-R1-A.2 / pre-R1-B checkpoints omit these keys.
            cond_z_clip=payload.get("cond_z_clip", None),
            use_cond_layernorm=payload.get("use_cond_layernorm", False),
            cond_ood_decay_scale=payload.get("cond_ood_decay_scale", None),
            cond_ood_decay_threshold=payload.get("cond_ood_decay_threshold", 2.5),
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "raw_weight_dim": self.raw_weight_dim,
            "latent_dim": self.latent_dim,
            "explained_variance_ratio": self.explained_variance_ratio,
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
    ) -> None:
        super().__init__()
        self.cond_z_clip: float | None = (
            None if cond_z_clip is None else float(cond_z_clip)
        )
        self.use_cond_layernorm: bool = bool(use_cond_layernorm)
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
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Keep state_dict keys strictly identical when use_cond_layernorm=False.
        self.cond_norm: nn.LayerNorm | None = (
            nn.LayerNorm(hidden_dim) if self.use_cond_layernorm else None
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
    - Weight standardization statistics (``mean``, ``std``)
    - Truncated-SVD basis matrix (``(d, D)``) and latent standardization stats (``(d,)``)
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
        self._effective_latent_dim: int = 0
        self._weight_mean: np.ndarray | None = None
        self._weight_std: np.ndarray | None = None
        self._svd_components: np.ndarray | None = None  # shape (d, D)
        self._latent_mean: np.ndarray | None = None  # shape (d,)
        self._latent_std: np.ndarray | None = None  # shape (d,)

    @property
    def config(self) -> WeightDiffusionConfig:
        return self._config

    @property
    def is_fitted(self) -> bool:
        return (
            self._net is not None
            and self._conditioner.is_fitted
            and self._svd_components is not None
            and self._weight_mean is not None
            and self._weight_std is not None
            and self._latent_mean is not None
            and self._latent_std is not None
        )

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

    def _fit_subspace(self, weight_vectors: np.ndarray) -> tuple[np.ndarray, float]:
        """Standardize weights and compute truncated-SVD latent codes without retaining raw weights."""
        w = np.asarray(weight_vectors, dtype=np.float64)
        if w.ndim != 2 or w.shape[0] < 2 or w.shape[1] < 1:
            raise ValueError(
                f"weight_vectors must have shape (M >= 2, D >= 1), got {w.shape}."
            )
        if not bool(np.all(np.isfinite(w))):
            raise ValueError("weight_vectors must contain only finite values.")

        n_samples, raw_dim = w.shape
        w_mean = np.mean(w, axis=0)
        w_std_raw = np.std(w, axis=0, ddof=0)
        w_std = np.where(w_std_raw < _EPS, 1.0, w_std_raw)
        w_norm = (w - w_mean[None, :]) / w_std[None, :]

        _, singular_values, vt = np.linalg.svd(w_norm, full_matrices=False)
        eff_dim = min(self._config.latent_dim, n_samples - 1, raw_dim)
        eff_dim = max(eff_dim, 1)

        components = vt[:eff_dim, :]  # (d, D)
        total_energy = float(np.sum(singular_values ** 2))
        kept_energy = float(np.sum(singular_values[:eff_dim] ** 2))
        explained_var = float(kept_energy / total_energy) if total_energy > 1e-12 else 1.0

        z_raw = w_norm @ components.T  # (M, d)
        z_mean = np.mean(z_raw, axis=0)
        z_centered = z_raw - z_mean[None, :]
        # Isotropic scalar RMS scaling preserves Parseval energy weighting across SVD modes.
        rms = float(np.sqrt(np.mean(z_centered ** 2)))
        scale_val = rms if rms >= _EPS else 1.0
        z_std = np.full(eff_dim, scale_val, dtype=np.float64)
        z_norm = (z_centered / scale_val).astype(np.float32)

        self._raw_weight_dim = int(raw_dim)
        self._effective_latent_dim = int(eff_dim)
        self._weight_mean = w_mean.astype(np.float32)
        self._weight_std = w_std.astype(np.float32)
        self._svd_components = components.astype(np.float32)
        self._latent_mean = z_mean.astype(np.float32)
        self._latent_std = z_std.astype(np.float32)

        return z_norm, float(np.clip(explained_var, 0.0, 1.0))

    def _decode_latent(self, z_norm: np.ndarray) -> np.ndarray:
        """Map standardized latent vectors ``(B, d)`` back to raw weight space ``(B, D)``."""
        assert (
            self._latent_mean is not None
            and self._latent_std is not None
            and self._svd_components is not None
            and self._weight_mean is not None
            and self._weight_std is not None
        )
        z_raw = z_norm.astype(np.float64) * self._latent_std[None, :].astype(np.float64) + (
            self._latent_mean[None, :].astype(np.float64)
        )
        w_norm = z_raw @ self._svd_components.astype(np.float64)
        w_hat = w_norm * self._weight_std[None, :].astype(np.float64) + (
            self._weight_mean[None, :].astype(np.float64)
        )
        return w_hat.astype(np.float32)

    def fit(
        self,
        weight_vectors: np.ndarray,
        ghost_graphs: Sequence[GhostGraph],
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

        z_data, explained_var = self._fit_subspace(w_arr)
        cond_data = self._conditioner.fit_transform(ghost_graphs)

        n_samples = int(z_data.shape[0])
        cond_dim = int(cond_data.shape[1])

        torch.manual_seed(self._config.seed)
        gen = torch.Generator(device="cpu").manual_seed(self._config.seed)

        net = _ConditionalVelocityNet(
            latent_dim=self._effective_latent_dim,
            cond_dim=cond_dim,
            hidden_dim=self._config.hidden_dim,
            n_blocks=self._config.n_blocks,
            cond_z_clip=self._config.cond_z_clip,
            use_cond_layernorm=self._config.use_cond_layernorm,
            cond_ood_decay_scale=self._config.cond_ood_decay_scale,
            cond_ood_decay_threshold=self._config.cond_ood_decay_threshold,
        )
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

        z_tensor = torch.from_numpy(np.array(z_data, dtype=np.float32, copy=True))
        c_tensor = torch.from_numpy(np.array(cond_data, dtype=np.float32, copy=True))
        batch_size = min(self._config.batch_size, n_samples)

        net.train()
        loss_history: list[float] = []
        for _ in range(self._config.epochs):
            perm = torch.randperm(n_samples, generator=gen)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                z1 = z_tensor.index_select(0, idx)
                c = c_tensor.index_select(0, idx)
                bsz = z1.shape[0]

                eps = torch.randn(z1.shape, dtype=z1.dtype, generator=gen)
                t = torch.rand((bsz,), dtype=z1.dtype, generator=gen)
                t_col = t.unsqueeze(-1)
                z_t = (1.0 - t_col) * eps + t_col * z1
                target_v = z1 - eps

                if self._config.cfg_dropout > 0.0:
                    drop_mask = (
                        torch.rand((bsz, 1), dtype=z1.dtype, generator=gen)
                        < self._config.cfg_dropout
                    )
                    c_in = torch.where(drop_mask, torch.zeros_like(c), c)
                else:
                    c_in = c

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

        net.eval()
        self._net = net

        return WeightDiffusionTrainResult(
            n_samples=n_samples,
            raw_weight_dim=self._raw_weight_dim,
            latent_dim=self._effective_latent_dim,
            explained_variance_ratio=explained_var,
            initial_loss=float(loss_history[0]),
            final_loss=float(loss_history[-1]),
            loss_history=tuple(loss_history),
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
    def sample_weights(
        self,
        ghost_graph: GhostGraph,
        *,
        seed: int,
        n_samples: int = 1,
        guidance_scale: float | None = None,
    ) -> np.ndarray:
        """Generate weight vectors from pure Gaussian noise via reverse Rectified Flow ODE.

        Executes strictly under ``@torch.no_grad()`` with ZERO gradient steps.

        Returns
        -------
        np.ndarray
            Shape ``(D,)`` when ``n_samples == 1``, or ``(n_samples, D)`` when ``n_samples > 1``.
        """
        if not self.is_fitted:
            raise RuntimeError("ConditionalWeightDiffusion must be fitted before sampling.")
        assert self._net is not None

        seed_val = _validate_int(seed, "seed")
        n_gen = _validate_positive_int(n_samples, "n_samples")
        w_cfg = (
            self._config.guidance_scale
            if guidance_scale is None
            else _validate_float(guidance_scale, "guidance_scale", min_value=0.0)
        )

        cond_vec = self._conditioner.transform(ghost_graph)
        cond = torch.from_numpy(np.array(cond_vec, dtype=np.float32, copy=True)).unsqueeze(0)
        cond = cond.expand(n_gen, -1).contiguous()
        uncond = torch.zeros_like(cond)

        gen = torch.Generator(device="cpu").manual_seed(seed_val)
        z = torch.randn((n_gen, self._effective_latent_dim), dtype=torch.float32, generator=gen)

        steps = self._config.diffusion_steps
        dt = 1.0 / float(steps)
        self._net.eval()

        def _velocity(z_curr: torch.Tensor, t_scalar: float) -> torch.Tensor:
            t_vec = torch.full((n_gen,), t_scalar, dtype=torch.float32)
            v_cond = self._net(z_curr, t_vec, cond)  # type: ignore[misc]
            if w_cfg == 1.0 or self._config.cfg_dropout == 0.0:
                return v_cond
            v_uncond = self._net(z_curr, t_vec, uncond)  # type: ignore[misc]
            return v_uncond + w_cfg * (v_cond - v_uncond)

        # Heun (2nd-order Runge-Kutta) ODE integration from t = 0 -> 1.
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

        z_np = z.detach().cpu().numpy()
        decoded = self._decode_latent(z_np)
        if not bool(np.all(np.isfinite(decoded))):
            raise ValueError("Sampled weights contain non-finite values.")
        if n_gen == 1:
            return decoded[0]
        return decoded

    def save(self, path: str | Path) -> Path:
        """Serialize the fitted ``ConditionalWeightDiffusion`` model to ``path`` as ``safetensors``."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted ConditionalWeightDiffusion model.")
        assert (
            self._net is not None
            and self._weight_mean is not None
            and self._weight_std is not None
            and self._svd_components is not None
            and self._latent_mean is not None
            and self._latent_std is not None
        )
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        raw_tensors: dict[str, torch.Tensor] = {
            "stats.weight_mean": torch.from_numpy(np.asarray(self._weight_mean, dtype=np.float32)),
            "stats.weight_std": torch.from_numpy(np.asarray(self._weight_std, dtype=np.float32)),
            "stats.svd_components": torch.from_numpy(
                np.asarray(self._svd_components, dtype=np.float32)
            ),
            "stats.latent_mean": torch.from_numpy(np.asarray(self._latent_mean, dtype=np.float32)),
            "stats.latent_std": torch.from_numpy(np.asarray(self._latent_std, dtype=np.float32)),
        }
        for key, val in self._net.state_dict().items():
            raw_tensors[f"net.{key}"] = val

        tensors: dict[str, torch.Tensor] = {}
        for key, val in raw_tensors.items():
            tensor = val.detach().cpu().contiguous().clone()
            if tensor.is_floating_point() or tensor.is_complex():
                if not bool(torch.all(torch.isfinite(tensor)).item()):
                    raise ValueError(f"Cannot save non-finite tensor {key!r}.")
            tensors[key] = tensor

        sf_metadata: dict[str, str] = {
            "format": _CHECKPOINT_FORMAT,
            "config_json": json.dumps(self._config.to_dict(), sort_keys=True, allow_nan=False),
            "conditioner_json": json.dumps(
                self._conditioner.to_dict(), sort_keys=True, allow_nan=False
            ),
            "raw_weight_dim": str(self._raw_weight_dim),
            "effective_latent_dim": str(self._effective_latent_dim),
        }
        safetensors_save_file(tensors, str(out_path), metadata=sf_metadata)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> ConditionalWeightDiffusion:
        """Load a serialized ``ConditionalWeightDiffusion`` model from a ``safetensors`` file."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"WeightDiffusion checkpoint not found: {in_path}")

        try:
            with safe_open(str(in_path), framework="pt", device="cpu") as handle:
                raw_meta = handle.metadata()
                if not isinstance(raw_meta, Mapping):
                    raise ValueError("Missing safetensors metadata header.")
                if raw_meta.get("format") != _CHECKPOINT_FORMAT:
                    raise ValueError(
                        f"Invalid ConditionalWeightDiffusion checkpoint format: "
                        f"{raw_meta.get('format')!r}."
                    )
                actual_meta_keys = set(raw_meta.keys())
                missing_meta = sorted(_METADATA_KEYS - actual_meta_keys)
                extra_meta = sorted(actual_meta_keys - _METADATA_KEYS)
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

                net = _ConditionalVelocityNet(
                    latent_dim=effective_latent_dim,
                    cond_dim=conditioner.feature_dim,
                    hidden_dim=cfg.hidden_dim,
                    n_blocks=cfg.n_blocks,
                    cond_z_clip=cfg.cond_z_clip,
                    use_cond_layernorm=cfg.use_cond_layernorm,
                    cond_ood_decay_scale=cfg.cond_ood_decay_scale,
                    cond_ood_decay_threshold=cfg.cond_ood_decay_threshold,
                )

                expected_stats_shapes: dict[str, tuple[int, ...]] = {
                    "stats.weight_mean": (raw_weight_dim,),
                    "stats.weight_std": (raw_weight_dim,),
                    "stats.svd_components": (effective_latent_dim, raw_weight_dim),
                    "stats.latent_mean": (effective_latent_dim,),
                    "stats.latent_std": (effective_latent_dim,),
                }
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
        instance._effective_latent_dim = effective_latent_dim
        instance._weight_mean = weight_mean
        instance._weight_std = weight_std
        instance._svd_components = svd_components
        instance._latent_mean = latent_mean
        instance._latent_std = latent_std
        instance._net = net
        return instance
