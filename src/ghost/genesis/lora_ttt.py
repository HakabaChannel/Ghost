"""Domain-agnostic 2-Stage Rocket LoRA Test-Time Adaptation utilities (Phase U-3.5).

Provides:
- Matched-L2 random LoRA weight control generator (total and per-layer-group).
- Track 2A: Strictly labelless Ghost-graph contrastive sculpting TTT
  (``sculpt_lora_from_ghost``) updating ONLY trainable LoRA ``B`` factors.
- Track 2B: Few-step supervised TTT (``adapt_lora_supervised_ttt``) updating
  ONLY trainable LoRA ``B`` factors while keeping ``input_adapter``, frozen
  ``backbone``, ``lora_A``, and anchored ``output_head`` bit-identical.

Invariants
----------
- Pure standard library + ``numpy`` + ``torch`` + ``ghost.core.types`` +
  ``ghost.genesis.lora_trunk`` + ``ghost.genesis.losses``.
- ZERO imports from ``ghost.worlds``, ``scipy``, or ``pickle``.
- ZERO hardcoded domain names, fixed dimensions, or dataset hyperparameters.
- ZERO bare ``assert`` statements (all contract checks raise explicit exceptions).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from ghost.core.types import GhostGraph
from ghost.genesis.lora_trunk import LoRATrunkModel
from ghost.genesis.losses import ghost_contrastive_loss, ghost_graph_to_tensors

_NORM_EPS: float = 1e-15


def _validate_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (got {value!r}).")
    ival = int(value)
    if min_value is not None and ival < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {ival}).")
    return ival


def _validate_float(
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


def _validate_betas(betas: Any) -> tuple[float, float]:
    if isinstance(betas, (str, bytes, bytearray, Mapping)) or not isinstance(betas, Sequence):
        raise ValueError(f"betas must be a length-2 sequence of floats in [0.0, 1.0) (got {betas!r}).")
    if len(betas) != 2:
        raise ValueError(f"betas must have length 2 (got {len(betas)}).")
    out: list[float] = []
    for idx, val in enumerate(betas):
        fval = _validate_float(val, f"betas[{idx}]", min_value=0.0)
        if fval >= 1.0:
            raise ValueError(f"betas[{idx}] must be < 1.0 (got {fval}).")
        out.append(fval)
    return (out[0], out[1])


def _validate_eval_steps(eval_steps: Any) -> tuple[int, ...]:
    if isinstance(eval_steps, (str, bytes, bytearray, Mapping)) or not isinstance(
        eval_steps, Sequence
    ):
        raise ValueError(
            f"eval_steps must be a sequence of non-negative integers (got {eval_steps!r})."
        )
    cleaned: set[int] = set()
    for idx, raw in enumerate(eval_steps):
        cleaned.add(_validate_int(raw, f"eval_steps[{idx}]", min_value=0))
    return tuple(sorted(cleaned))


def _validate_layer_groups(
    layer_groups: Sequence[tuple[int, int]],
    total_dim: int,
) -> tuple[tuple[int, int], ...]:
    if isinstance(layer_groups, (str, bytes, bytearray, Mapping)) or not isinstance(
        layer_groups, Sequence
    ):
        raise ValueError("layer_groups must be a non-empty sequence of (start, end) slices.")
    if len(layer_groups) == 0:
        raise ValueError("layer_groups must not be empty.")

    validated: list[tuple[int, int]] = []
    covered = np.zeros(total_dim, dtype=bool)
    for idx, pair in enumerate(layer_groups):
        if (
            isinstance(pair, (str, bytes, bytearray, Mapping))
            or not isinstance(pair, Sequence)
            or len(pair) != 2
        ):
            raise ValueError(f"layer_groups[{idx}] must be a (start, end) pair (got {pair!r}).")
        start = _validate_int(pair[0], f"layer_groups[{idx}][0]", min_value=0)
        end = _validate_int(pair[1], f"layer_groups[{idx}][1]", min_value=1)
        if start >= end or end > total_dim:
            raise ValueError(
                f"layer_groups[{idx}]={(start, end)} is invalid for total_dim={total_dim}."
            )
        if bool(np.any(covered[start:end])):
            raise ValueError(
                f"layer_groups[{idx}]={(start, end)} overlaps with a previous group."
            )
        covered[start:end] = True
        validated.append((start, end))

    if not bool(np.all(covered)):
        raise ValueError(
            "layer_groups must form a complete disjoint partition of [0, len(reference_weights))."
        )
    return tuple(validated)


def _sample_unit_gaussian(shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    for _ in range(8):
        z = rng.standard_normal(shape).astype(np.float64)
        norm = float(np.linalg.norm(z))
        if math.isfinite(norm) and norm > _NORM_EPS:
            return z / norm
    raise RuntimeError("Failed to sample a non-zero Gaussian direction vector.")


def make_matched_l2_random_lora_weights(
    reference_weights: np.ndarray,
    *,
    seed: int,
    layer_groups: Sequence[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Generate a finite ``float32`` Gaussian random LoRA weight vector matching reference L2 norm.

    Matches the exact shape and total L2 norm of ``reference_weights``. When
    ``layer_groups`` is provided, matches the exact L2 norm of every slice
    ``(start, end)`` in ``layer_groups`` (which automatically preserves total L2
    norm as well). Returns zeros if ``reference_weights`` has zero norm.
    """
    seed_val = _validate_int(seed, "seed")
    if isinstance(reference_weights, np.ndarray):
        raw = reference_weights
    else:
        raw = np.asarray(reference_weights)
    if np.issubdtype(raw.dtype, np.bool_) or not (
        np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)
    ):
        raise ValueError(
            f"reference_weights must have real numeric dtype (got {raw.dtype})."
        )
    ref = np.asarray(raw, dtype=np.float64)
    if ref.size < 1:
        raise ValueError("reference_weights must be non-empty.")
    if not bool(np.all(np.isfinite(ref))):
        raise ValueError("reference_weights must contain only finite values.")

    rng = np.random.default_rng(seed_val)

    if layer_groups is None:
        ref_norm = float(np.linalg.norm(ref))
        if ref_norm <= _NORM_EPS:
            return np.zeros(ref.shape, dtype=np.float32)
        unit = _sample_unit_gaussian(ref.shape, rng)
        out = (unit * ref_norm).astype(np.float32)
        if not bool(np.all(np.isfinite(out))):
            raise RuntimeError("Matched-L2 random weights overflowed float32.")
        return out

    if ref.ndim != 1:
        raise ValueError(
            f"reference_weights must be 1D when layer_groups is provided (got shape={ref.shape})."
        )
    groups = _validate_layer_groups(layer_groups, int(ref.shape[0]))
    out_f64 = np.zeros(ref.shape, dtype=np.float64)
    for start, end in groups:
        g_norm = float(np.linalg.norm(ref[start:end]))
        if g_norm <= _NORM_EPS:
            out_f64[start:end] = 0.0
        else:
            unit = _sample_unit_gaussian((end - start,), rng)
            out_f64[start:end] = unit * g_norm

    out = out_f64.astype(np.float32)
    if not bool(np.all(np.isfinite(out))):
        raise RuntimeError("Per-group matched-L2 random weights overflowed float32.")
    return out


def _model_device(model: nn.Module) -> torch.device:
    for param in model.parameters():
        return param.device
    for buf in model.buffers():
        return buf.device
    return torch.device("cpu")


def _extract_lora_and_frozen_snapshots(
    model: LoRATrunkModel,
) -> tuple[
    list[nn.Parameter],
    dict[str, bool],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
]:
    """Identify trainable LoRA parameters and snapshot all frozen non-LoRA params & buffers."""
    allowed_names = {f"trunk.{name}" for name in model.trunk.trainable_param_names}
    if len(allowed_names) == 0:
        raise ValueError("model.trunk.trainable_param_names must not be empty.")

    named_params = dict(model.named_parameters())
    missing = sorted(allowed_names - set(named_params.keys()))
    if missing:
        raise RuntimeError(
            f"Expected trainable LoRA parameters not found in model: {missing}."
        )

    orig_req_grad: dict[str, bool] = {}
    lora_params: list[nn.Parameter] = []
    frozen_param_snaps: dict[str, torch.Tensor] = {}

    for name, param in named_params.items():
        orig_req_grad[name] = bool(param.requires_grad)
        if name in allowed_names:
            lora_params.append(param)
        else:
            frozen_param_snaps[name] = param.detach().cpu().clone()

    frozen_buffer_snaps: dict[str, torch.Tensor] = {
        name: buf.detach().cpu().clone() for name, buf in model.named_buffers()
    }
    return lora_params, orig_req_grad, frozen_param_snaps, frozen_buffer_snaps


def _compute_frozen_max_abs_diff(
    model: LoRATrunkModel,
    frozen_param_snaps: Mapping[str, torch.Tensor],
    frozen_buffer_snaps: Mapping[str, torch.Tensor],
) -> float:
    max_diff = 0.0
    named_params = dict(model.named_parameters())
    for name, before in frozen_param_snaps.items():
        after = named_params[name].detach().cpu()
        diff = _tensor_max_abs_diff(before, after)
        if diff > max_diff:
            max_diff = diff

    named_buffers = dict(model.named_buffers())
    for name, before in frozen_buffer_snaps.items():
        after = named_buffers[name].detach().cpu()
        diff = _tensor_max_abs_diff(before, after)
        if diff > max_diff:
            max_diff = diff

    return float(max_diff)


def _tensor_max_abs_diff(before: torch.Tensor, after: torch.Tensor) -> float:
    """Max absolute difference; any non-finite drift is reported as ``inf`` (never silently 0.0)."""
    if before.shape != after.shape or before.dtype != after.dtype:
        return float("inf")
    if before.numel() == 0:
        return 0.0
    if bool(torch.equal(before, after)):
        return 0.0
    if before.is_floating_point() or after.is_floating_point():
        diff_t = torch.abs(after.to(dtype=torch.float64) - before.to(dtype=torch.float64))
        if not bool(torch.all(torch.isfinite(diff_t)).item()):
            return float("inf")
        val = float(torch.max(diff_t).item())
        # torch.equal() failed, so report a strictly positive drift (e.g. NaN == NaN mismatch).
        return val if val > 0.0 else float("inf")
    return 1.0


def _snapshot_module_modes(model: nn.Module) -> list[tuple[nn.Module, bool]]:
    """Record the exact ``training`` flag of every submodule (restored verbatim later)."""
    return [(mod, bool(mod.training)) for mod in model.modules()]


def _restore_module_modes(snapshot: Sequence[tuple[nn.Module, bool]]) -> None:
    for mod, flag in snapshot:
        mod.training = flag


def _to_input_tensor(
    data: np.ndarray | torch.Tensor,
    *,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    if isinstance(data, torch.Tensor):
        if data.dtype == torch.bool:
            raise ValueError(f"{name} must not have boolean dtype.")
        if data.ndim < 1 or data.shape[0] < 1:
            raise ValueError(f"{name} must be non-empty with ndim >= 1 (got shape={tuple(data.shape)}).")
        if data.is_floating_point():
            t = data.detach().to(device=device, dtype=torch.float32)
            if not bool(torch.all(torch.isfinite(t)).item()):
                raise ValueError(f"{name} contains non-finite values.")
            return t
        if data.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            return data.detach().to(device=device, dtype=torch.long)
        raise ValueError(f"{name} has unsupported tensor dtype {data.dtype}.")

    arr = np.asarray(data)
    if np.issubdtype(arr.dtype, np.bool_):
        raise ValueError(f"{name} must not have boolean dtype.")
    if arr.ndim < 1 or arr.shape[0] < 1:
        raise ValueError(f"{name} must be non-empty with ndim >= 1 (got shape={arr.shape}).")
    if np.issubdtype(arr.dtype, np.integer):
        return torch.from_numpy(np.array(arr, dtype=np.int64, copy=True, order="C")).to(
            device=device
        )
    if np.issubdtype(arr.dtype, np.floating):
        arr_f32 = np.array(arr, dtype=np.float32, copy=True, order="C")
        if not bool(np.all(np.isfinite(arr_f32))):
            raise ValueError(f"{name} contains non-finite values (or overflowed float32).")
        return torch.from_numpy(arr_f32).to(device=device)
    raise ValueError(f"{name} must have real numeric dtype (got {arr.dtype}).")


def _safe_edge_weights(edge_weight: torch.Tensor) -> torch.Tensor:
    """Rescale extreme positive edge weights into a safe float32 range without changing ratios."""
    ew_f64 = edge_weight.detach().to(dtype=torch.float64)
    if ew_f64.numel() == 0:
        return edge_weight
    max_w = float(torch.max(ew_f64).item())
    min_w = float(torch.min(ew_f64).item())
    if not (math.isfinite(max_w) and math.isfinite(min_w)) or max_w <= 0.0:
        raise ValueError("edge_weight must contain strictly positive finite values.")
    if max_w > 1e6 or min_w < 1e-6:
        mean_w = float(torch.mean(ew_f64).item())
        scale = mean_w if (math.isfinite(mean_w) and mean_w > 0.0) else max_w
        ew_scaled = torch.clamp(ew_f64 / scale, min=1e-6, max=1e6)
        return ew_scaled.to(device=edge_weight.device, dtype=torch.float32)
    return edge_weight.to(dtype=torch.float32)


def _compute_prox_term(
    lora_params: Sequence[nn.Parameter],
    p0: Sequence[torch.Tensor],
    prox_weight: float,
) -> torch.Tensor | None:
    if prox_weight == 0.0:
        return None
    acc: torch.Tensor | None = None
    for p, p_init in zip(lora_params, p0):
        diff = p - p_init
        term = torch.sum(diff * diff)
        acc = term if acc is None else (acc + term)
    if acc is None:
        return None
    return 0.5 * prox_weight * acc


def _compute_latent_anchor_term(
    z: torch.Tensor,
    z0: torch.Tensor | None,
    latent_anchor_weight: float,
) -> torch.Tensor | None:
    if latent_anchor_weight == 0.0:
        return None
    if z0 is None:
        return torch.full((), float("nan"), device=z.device, dtype=torch.float32)
    return latent_anchor_weight * torch.mean((z - z0) ** 2)


def _invoke_step_callback_isolated(
    step_callback: Callable[[int, LoRATrunkModel], Mapping[str, Any]],
    step: int,
    model: LoRATrunkModel,
) -> dict[str, Any]:
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    mode_snapshot = _snapshot_module_modes(model)
    try:
        model.eval()
        with torch.no_grad():
            extra = step_callback(int(step), model)
        if extra is None:
            return {}
        if not isinstance(extra, Mapping):
            raise ValueError(
                f"step_callback must return a Mapping[str, Any] (got {type(extra).__name__})."
            )
        return dict(extra)
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        _restore_module_modes(mode_snapshot)


def _pack_weight_stats(
    model: LoRATrunkModel,
    pre_weights_f64: np.ndarray,
) -> tuple[float, float, bool]:
    cur_w = model.pack_trunk_weights().astype(np.float64)
    finite = bool(np.all(np.isfinite(cur_w)))
    if not finite:
        return float("nan"), float("nan"), False
    w_l2 = float(np.linalg.norm(cur_w))
    d_l2 = float(np.linalg.norm(cur_w - pre_weights_f64))
    return w_l2, d_l2, True


@dataclass(frozen=True)
class LoRASculptTTTConfig:
    """Frozen configuration for Track 2A labelless Ghost-graph sculpting TTT."""

    steps: int = 100
    lr: float = 3e-3
    weight_decay: float = 0.0
    temperature: float = 0.15
    soft_norm_c: float = 0.5
    var_weight: float = 0.0
    var_target: float = 0.5
    cov_weight: float = 0.0
    prox_weight: float = 0.0
    latent_anchor_weight: float = 0.0
    betas: tuple[float, float] = (0.9, 0.98)
    eps: float = 1e-8
    grad_clip_norm: float = 2.0
    eval_steps: tuple[int, ...] = (0, 25, 50, 100)
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", _validate_int(self.steps, "steps", min_value=0))
        object.__setattr__(self, "lr", _validate_float(self.lr, "lr", strictly_positive=True))
        object.__setattr__(
            self, "weight_decay", _validate_float(self.weight_decay, "weight_decay", min_value=0.0)
        )
        object.__setattr__(
            self,
            "temperature",
            _validate_float(self.temperature, "temperature", strictly_positive=True),
        )
        object.__setattr__(
            self, "soft_norm_c", _validate_float(self.soft_norm_c, "soft_norm_c", min_value=0.0)
        )
        object.__setattr__(
            self, "var_weight", _validate_float(self.var_weight, "var_weight", min_value=0.0)
        )
        object.__setattr__(
            self,
            "var_target",
            _validate_float(self.var_target, "var_target", strictly_positive=True),
        )
        object.__setattr__(
            self, "cov_weight", _validate_float(self.cov_weight, "cov_weight", min_value=0.0)
        )
        object.__setattr__(
            self, "prox_weight", _validate_float(self.prox_weight, "prox_weight", min_value=0.0)
        )
        object.__setattr__(
            self,
            "latent_anchor_weight",
            _validate_float(self.latent_anchor_weight, "latent_anchor_weight", min_value=0.0),
        )
        object.__setattr__(self, "betas", _validate_betas(self.betas))
        object.__setattr__(self, "eps", _validate_float(self.eps, "eps", strictly_positive=True))
        object.__setattr__(
            self,
            "grad_clip_norm",
            _validate_float(self.grad_clip_norm, "grad_clip_norm", min_value=0.0),
        )
        object.__setattr__(self, "eval_steps", _validate_eval_steps(self.eval_steps))
        object.__setattr__(self, "seed", _validate_int(self.seed, "seed"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "temperature": self.temperature,
            "soft_norm_c": self.soft_norm_c,
            "var_weight": self.var_weight,
            "var_target": self.var_target,
            "cov_weight": self.cov_weight,
            "prox_weight": self.prox_weight,
            "latent_anchor_weight": self.latent_anchor_weight,
            "betas": list(self.betas),
            "eps": self.eps,
            "grad_clip_norm": self.grad_clip_norm,
            "eval_steps": list(self.eval_steps),
            "seed": self.seed,
        }


@dataclass(frozen=True)
class LoRASculptTTTResult:
    """Frozen result summary for Track 2A labelless Ghost-graph sculpting TTT."""

    steps: int
    initial_loss: float
    final_loss: float
    initial_contrastive_loss: float
    final_contrastive_loss: float
    initial_prox_loss: float
    final_prox_loss: float
    pre_weight_l2: float
    post_weight_l2: float
    delta_weight_l2: float
    frozen_non_lora_max_abs_diff: float
    elapsed_ms: float
    all_finite: bool
    trajectory: tuple[dict[str, Any], ...]
    config_dict: dict[str, Any]
    callback_elapsed_ms: float = 0.0
    initial_anchor_loss: float = 0.0
    final_anchor_loss: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "callback_elapsed_ms": self.callback_elapsed_ms,
            "steps": self.steps,
            "initial_loss": self.initial_loss,
            "final_loss": self.final_loss,
            "initial_contrastive_loss": self.initial_contrastive_loss,
            "final_contrastive_loss": self.final_contrastive_loss,
            "initial_prox_loss": self.initial_prox_loss,
            "final_prox_loss": self.final_prox_loss,
            "initial_anchor_loss": self.initial_anchor_loss,
            "final_anchor_loss": self.final_anchor_loss,
            "pre_weight_l2": self.pre_weight_l2,
            "post_weight_l2": self.post_weight_l2,
            "delta_weight_l2": self.delta_weight_l2,
            "frozen_non_lora_max_abs_diff": self.frozen_non_lora_max_abs_diff,
            "elapsed_ms": self.elapsed_ms,
            "all_finite": self.all_finite,
            "trajectory": [dict(row) for row in self.trajectory],
            "config_dict": dict(self.config_dict),
        }


def sculpt_lora_from_ghost(
    model: LoRATrunkModel,
    x_ghost: np.ndarray | torch.Tensor,
    ghost_graph: GhostGraph,
    config: LoRASculptTTTConfig | None = None,
    *,
    step_callback: Callable[[int, LoRATrunkModel], Mapping[str, Any]] | None = None,
) -> LoRASculptTTTResult:
    """Adapt ONLY LoRA ``B`` weights of ``model`` strictly from ``(x_ghost, ghost_graph)``.

    Strictly labelless: accepts ZERO labels or supervised targets. Keeps
    ``input_adapter``, frozen ``backbone``, ``lora_A``, and ``output_head``
    bit-identical throughout optimization.
    """
    if not isinstance(model, LoRATrunkModel):
        raise ValueError(f"model must be a LoRATrunkModel (got {type(model).__name__}).")
    if not isinstance(ghost_graph, GhostGraph):
        raise ValueError(f"ghost_graph must be a GhostGraph (got {type(ghost_graph).__name__}).")
    cfg = LoRASculptTTTConfig() if config is None else config
    if not isinstance(cfg, LoRASculptTTTConfig):
        raise ValueError(
            f"config must be a LoRASculptTTTConfig or None (got {type(cfg).__name__})."
        )
    if step_callback is not None and not callable(step_callback):
        raise ValueError("step_callback must be callable or None.")

    device = _model_device(model)
    x_ghost_t = _to_input_tensor(x_ghost, device=device, name="x_ghost")
    if int(x_ghost_t.shape[0]) != ghost_graph.n_anchors:
        raise ValueError(
            f"x_ghost leading axis ({int(x_ghost_t.shape[0])}) must match "
            f"ghost_graph.n_anchors ({ghost_graph.n_anchors})."
        )

    edge_index, edge_weight_raw = ghost_graph_to_tensors(ghost_graph, device=device)
    edge_weight = _safe_edge_weights(edge_weight_raw)

    lora_params, orig_req_grad, frozen_param_snaps, frozen_buffer_snaps = (
        _extract_lora_and_frozen_snapshots(model)
    )
    pre_weights_f64 = model.pack_trunk_weights().astype(np.float64)
    if not bool(np.all(np.isfinite(pre_weights_f64))):
        raise ValueError("model contains non-finite initial LoRA weights.")
    pre_weight_l2 = float(np.linalg.norm(pre_weights_f64))
    p0 = [p.detach().clone() for p in lora_params]

    mode_snapshot = _snapshot_module_modes(model)
    eval_steps_set = {s for s in cfg.eval_steps if 0 <= s <= cfg.steps}
    trajectory: list[dict[str, Any]] = []
    all_finite = True
    cb_ms = [0.0]
    t_start = time.perf_counter()

    try:
        # Enforce strict freeze on every non-LoRA parameter during TTT.
        allowed_names = {f"trunk.{n}" for n in model.trunk.trainable_param_names}
        for name, param in model.named_parameters():
            param.requires_grad_(name in allowed_names)

        # Frozen input_adapter is evaluated once without gradients.
        model.input_adapter.eval()
        model.output_head.eval()
        with torch.no_grad():
            h_in = model.input_adapter(x_ghost_t).detach()
        if not bool(torch.all(torch.isfinite(h_in)).item()):
            raise ValueError("model.input_adapter(x_ghost) produced non-finite activations.")

        z0: torch.Tensor | None = None
        if cfg.latent_anchor_weight > 0.0:
            model.trunk.eval()
            with torch.no_grad():
                z0_cand = model.trunk(h_in).detach()
            if bool(torch.all(torch.isfinite(z0_cand)).item()):
                z0 = z0_cand
            else:
                all_finite = False

        def _eval_losses_no_grad() -> tuple[float, float, float, float]:
            inner_modes = _snapshot_module_modes(model)
            model.trunk.eval()
            try:
                with torch.no_grad():
                    z_eval = model.trunk(h_in)
                    if not bool(torch.all(torch.isfinite(z_eval)).item()):
                        return float("nan"), float("nan"), float("nan"), float("nan")
                    c_loss = ghost_contrastive_loss(
                        z_eval,
                        edge_index,
                        edge_weight,
                        temperature=cfg.temperature,
                        var_weight=cfg.var_weight,
                        var_target=cfg.var_target,
                        cov_weight=cfg.cov_weight,
                        soft_norm_c=cfg.soft_norm_c,
                    )
                    p_term = _compute_prox_term(lora_params, p0, cfg.prox_weight)
                    a_term = _compute_latent_anchor_term(z_eval, z0, cfg.latent_anchor_weight)
                    c_val = float(c_loss.item())
                    p_val = 0.0 if p_term is None else float(p_term.item())
                    a_val = 0.0 if a_term is None else float(a_term.item())
                    tot_val = c_val + p_val if a_term is None else (c_val + p_val + a_val)
                    return tot_val, c_val, p_val, a_val
            finally:
                _restore_module_modes(inner_modes)

        def _record_step(
            step_idx: int, tot_val: float, c_val: float, p_val: float, a_val: float
        ) -> None:
            w_l2, d_l2, w_fin = _pack_weight_stats(model, pre_weights_f64)
            row: dict[str, Any] = {
                "step": int(step_idx),
                "loss": float(tot_val),
                "contrastive_loss": float(c_val),
                "prox_loss": float(p_val),
                "anchor_loss": float(a_val),
                "weight_l2": float(w_l2),
                "delta_weight_l2": float(d_l2),
                "elapsed_ms": float(max(0.0, (time.perf_counter() - t_start) * 1000.0 - cb_ms[0])),
                "weights_finite": bool(w_fin),
            }
            if step_callback is not None:
                t_cb = time.perf_counter()
                extra = _invoke_step_callback_isolated(step_callback, step_idx, model)
                cb_ms[0] += (time.perf_counter() - t_cb) * 1000.0
                row.update(extra)
            trajectory.append(row)

        init_tot, init_c, init_p, init_a = _eval_losses_no_grad()
        if not (
            math.isfinite(init_tot)
            and math.isfinite(init_c)
            and math.isfinite(init_p)
            and math.isfinite(init_a)
        ):
            all_finite = False
        if 0 in eval_steps_set:
            _record_step(0, init_tot, init_c, init_p, init_a)

        optimizer = torch.optim.AdamW(
            lora_params,
            lr=cfg.lr,
            betas=cfg.betas,
            eps=cfg.eps,
            weight_decay=cfg.weight_decay,
        )

        model.trunk.train()
        for step_idx in range(1, cfg.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            z = model.trunk(h_in)
            if not bool(torch.all(torch.isfinite(z)).item()):
                all_finite = False
                optimizer.zero_grad(set_to_none=True)
                if step_idx in eval_steps_set:
                    _record_step(step_idx, float("nan"), float("nan"), float("nan"), float("nan"))
                break
            c_loss = ghost_contrastive_loss(
                z,
                edge_index,
                edge_weight,
                temperature=cfg.temperature,
                var_weight=cfg.var_weight,
                var_target=cfg.var_target,
                cov_weight=cfg.cov_weight,
                soft_norm_c=cfg.soft_norm_c,
            )
            p_term = _compute_prox_term(lora_params, p0, cfg.prox_weight)
            loss = c_loss if p_term is None else (c_loss + p_term)
            if cfg.latent_anchor_weight > 0.0:
                a_term = _compute_latent_anchor_term(z, z0, cfg.latent_anchor_weight)
                if a_term is not None:
                    loss = loss + a_term

            if not bool(torch.isfinite(loss).item()):
                all_finite = False
                optimizer.zero_grad(set_to_none=True)
                if step_idx in eval_steps_set:
                    _record_step(step_idx, float("nan"), float("nan"), float("nan"), float("nan"))
                break

            loss.backward()

            grads_finite = True
            for p in lora_params:
                if p.grad is not None and not bool(torch.all(torch.isfinite(p.grad)).item()):
                    grads_finite = False
                    break
            if not grads_finite:
                all_finite = False
                optimizer.zero_grad(set_to_none=True)
                if step_idx in eval_steps_set:
                    ev_tot, ev_c, ev_p, ev_a = _eval_losses_no_grad()
                    _record_step(step_idx, ev_tot, ev_c, ev_p, ev_a)
                break

            if cfg.grad_clip_norm > 0.0:
                nn.utils.clip_grad_norm_(lora_params, max_norm=cfg.grad_clip_norm)
            optimizer.step()

            if step_idx in eval_steps_set:
                ev_tot, ev_c, ev_p, ev_a = _eval_losses_no_grad()
                if not (
                    math.isfinite(ev_tot)
                    and math.isfinite(ev_c)
                    and math.isfinite(ev_p)
                    and math.isfinite(ev_a)
                ):
                    all_finite = False
                _record_step(step_idx, ev_tot, ev_c, ev_p, ev_a)

        final_tot, final_c, final_p, final_a = _eval_losses_no_grad()
        if not (
            math.isfinite(final_tot)
            and math.isfinite(final_c)
            and math.isfinite(final_p)
            and math.isfinite(final_a)
        ):
            all_finite = False

        post_weight_l2, delta_weight_l2, weights_finite = _pack_weight_stats(
            model, pre_weights_f64
        )
        if not weights_finite:
            all_finite = False
    finally:
        for name, param in model.named_parameters():
            param.requires_grad_(orig_req_grad[name])
        _restore_module_modes(mode_snapshot)

    frozen_diff = _compute_frozen_max_abs_diff(model, frozen_param_snaps, frozen_buffer_snaps)
    elapsed_ms = float(max(0.0, (time.perf_counter() - t_start) * 1000.0 - cb_ms[0]))

    return LoRASculptTTTResult(
        callback_elapsed_ms=float(cb_ms[0]),
        steps=cfg.steps,
        initial_loss=float(init_tot),
        final_loss=float(final_tot),
        initial_contrastive_loss=float(init_c),
        final_contrastive_loss=float(final_c),
        initial_prox_loss=float(init_p),
        final_prox_loss=float(final_p),
        initial_anchor_loss=float(init_a),
        final_anchor_loss=float(final_a),
        pre_weight_l2=float(pre_weight_l2),
        post_weight_l2=float(post_weight_l2),
        delta_weight_l2=float(delta_weight_l2),
        frozen_non_lora_max_abs_diff=float(frozen_diff),
        elapsed_ms=elapsed_ms,
        all_finite=bool(all_finite and math.isfinite(frozen_diff)),
        trajectory=tuple(trajectory),
        config_dict=cfg.to_dict(),
    )


@dataclass(frozen=True)
class LoRASupervisedTTTConfig:
    """Frozen configuration for Track 2B few-step supervised LoRA TTT."""

    steps: int = 100
    lr: float = 3e-3
    weight_decay: float = 1e-2
    batch_size: int = 256
    prox_weight: float = 0.0
    betas: tuple[float, float] = (0.9, 0.98)
    eps: float = 1e-8
    grad_clip_norm: float = 2.0
    eval_steps: tuple[int, ...] = (0, 10, 25, 50, 100)
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", _validate_int(self.steps, "steps", min_value=0))
        object.__setattr__(self, "lr", _validate_float(self.lr, "lr", strictly_positive=True))
        object.__setattr__(
            self, "weight_decay", _validate_float(self.weight_decay, "weight_decay", min_value=0.0)
        )
        object.__setattr__(
            self, "batch_size", _validate_int(self.batch_size, "batch_size", min_value=1)
        )
        object.__setattr__(
            self, "prox_weight", _validate_float(self.prox_weight, "prox_weight", min_value=0.0)
        )
        object.__setattr__(self, "betas", _validate_betas(self.betas))
        object.__setattr__(self, "eps", _validate_float(self.eps, "eps", strictly_positive=True))
        object.__setattr__(
            self,
            "grad_clip_norm",
            _validate_float(self.grad_clip_norm, "grad_clip_norm", min_value=0.0),
        )
        object.__setattr__(self, "eval_steps", _validate_eval_steps(self.eval_steps))
        object.__setattr__(self, "seed", _validate_int(self.seed, "seed"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "prox_weight": self.prox_weight,
            "betas": list(self.betas),
            "eps": self.eps,
            "grad_clip_norm": self.grad_clip_norm,
            "eval_steps": list(self.eval_steps),
            "seed": self.seed,
        }


@dataclass(frozen=True)
class LoRASupervisedTTTResult:
    """Frozen result summary for Track 2B few-step supervised LoRA TTT."""

    steps: int
    initial_loss: float
    final_loss: float
    pre_weight_l2: float
    post_weight_l2: float
    delta_weight_l2: float
    frozen_non_lora_max_abs_diff: float
    elapsed_ms: float
    all_finite: bool
    trajectory: tuple[dict[str, Any], ...]
    config_dict: dict[str, Any]
    callback_elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "callback_elapsed_ms": self.callback_elapsed_ms,
            "steps": self.steps,
            "initial_loss": self.initial_loss,
            "final_loss": self.final_loss,
            "pre_weight_l2": self.pre_weight_l2,
            "post_weight_l2": self.post_weight_l2,
            "delta_weight_l2": self.delta_weight_l2,
            "frozen_non_lora_max_abs_diff": self.frozen_non_lora_max_abs_diff,
            "elapsed_ms": self.elapsed_ms,
            "all_finite": self.all_finite,
            "trajectory": [dict(row) for row in self.trajectory],
            "config_dict": dict(self.config_dict),
        }


def adapt_lora_supervised_ttt(
    model: LoRATrunkModel,
    x_train: np.ndarray | torch.Tensor,
    y_train: np.ndarray | torch.Tensor,
    loss_fn: Callable[[LoRATrunkModel, torch.Tensor, torch.Tensor], torch.Tensor],
    config: LoRASupervisedTTTConfig | None = None,
    *,
    step_callback: Callable[[int, LoRATrunkModel], Mapping[str, Any]] | None = None,
) -> LoRASupervisedTTTResult:
    """Adapt ONLY LoRA ``B`` weights of ``model`` with few-step supervised TTT.

    Strictly updates only ``model.trunk.trainable_param_names``, keeping
    ``input_adapter``, frozen ``backbone``, ``lora_A``, and ``output_head``
    bit-identical (verified via ``frozen_non_lora_max_abs_diff == 0.0``).
    """
    if not isinstance(model, LoRATrunkModel):
        raise ValueError(f"model must be a LoRATrunkModel (got {type(model).__name__}).")
    if not callable(loss_fn):
        raise ValueError("loss_fn must be callable.")
    cfg = LoRASupervisedTTTConfig() if config is None else config
    if not isinstance(cfg, LoRASupervisedTTTConfig):
        raise ValueError(
            f"config must be a LoRASupervisedTTTConfig or None (got {type(cfg).__name__})."
        )
    if step_callback is not None and not callable(step_callback):
        raise ValueError("step_callback must be callable or None.")

    device = _model_device(model)
    x_t = _to_input_tensor(x_train, device=device, name="x_train")
    y_t = _to_input_tensor(y_train, device=device, name="y_train")
    n_samples = int(x_t.shape[0])
    if int(y_t.shape[0]) != n_samples:
        raise ValueError(
            f"x_train leading axis ({n_samples}) must match y_train leading axis ({int(y_t.shape[0])})."
        )

    lora_params, orig_req_grad, frozen_param_snaps, frozen_buffer_snaps = (
        _extract_lora_and_frozen_snapshots(model)
    )
    pre_weights_f64 = model.pack_trunk_weights().astype(np.float64)
    if not bool(np.all(np.isfinite(pre_weights_f64))):
        raise ValueError("model contains non-finite initial LoRA weights.")
    pre_weight_l2 = float(np.linalg.norm(pre_weights_f64))
    p0 = [p.detach().clone() for p in lora_params]

    mode_snapshot = _snapshot_module_modes(model)
    eval_steps_set = {s for s in cfg.eval_steps if 0 <= s <= cfg.steps}
    trajectory: list[dict[str, Any]] = []
    all_finite = True
    cb_ms = [0.0]
    t_start = time.perf_counter()

    def _checked_loss(raw: Any) -> torch.Tensor:
        if not isinstance(raw, torch.Tensor) or raw.numel() != 1:
            raise ValueError("loss_fn must return a scalar torch.Tensor.")
        return raw.reshape(())

    try:
        allowed_names = {f"trunk.{n}" for n in model.trunk.trainable_param_names}
        for name, param in model.named_parameters():
            param.requires_grad_(name in allowed_names)

        model.input_adapter.eval()
        model.output_head.eval()

        def _eval_full_loss_no_grad() -> float:
            inner_modes = _snapshot_module_modes(model)
            model.eval()
            try:
                with torch.no_grad():
                    base_loss = _checked_loss(loss_fn(model, x_t, y_t))
                    p_term = _compute_prox_term(lora_params, p0, cfg.prox_weight)
                    tot = base_loss if p_term is None else (base_loss + p_term)
                    return float(tot.item())
            finally:
                _restore_module_modes(inner_modes)

        def _record_step(step_idx: int, loss_val: float) -> None:
            w_l2, d_l2, w_fin = _pack_weight_stats(model, pre_weights_f64)
            row: dict[str, Any] = {
                "step": int(step_idx),
                "loss": float(loss_val),
                "weight_l2": float(w_l2),
                "delta_weight_l2": float(d_l2),
                "elapsed_ms": float(max(0.0, (time.perf_counter() - t_start) * 1000.0 - cb_ms[0])),
                "weights_finite": bool(w_fin),
            }
            if step_callback is not None:
                t_cb = time.perf_counter()
                extra = _invoke_step_callback_isolated(step_callback, step_idx, model)
                cb_ms[0] += (time.perf_counter() - t_cb) * 1000.0
                row.update(extra)
            trajectory.append(row)

        init_loss = _eval_full_loss_no_grad()
        if not math.isfinite(init_loss):
            all_finite = False
        if 0 in eval_steps_set:
            _record_step(0, init_loss)

        optimizer = torch.optim.AdamW(
            lora_params,
            lr=cfg.lr,
            betas=cfg.betas,
            eps=cfg.eps,
            weight_decay=cfg.weight_decay,
        )

        batch_gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
        eff_bs = min(cfg.batch_size, n_samples)
        perm_buf = torch.empty(0, dtype=torch.long)
        perm_cursor = 0

        def _next_batch() -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal perm_buf, perm_cursor
            if eff_bs >= n_samples:
                return x_t, y_t
            if perm_cursor + eff_bs > int(perm_buf.numel()):
                perm_buf = torch.randperm(n_samples, generator=batch_gen)
                perm_cursor = 0
            idx = perm_buf[perm_cursor : perm_cursor + eff_bs]
            perm_cursor += eff_bs
            idx_dev = idx.to(device=device)
            return x_t[idx_dev], y_t[idx_dev]

        model.trunk.train()
        for step_idx in range(1, cfg.steps + 1):
            xb, yb = _next_batch()
            optimizer.zero_grad(set_to_none=True)
            base_loss = _checked_loss(loss_fn(model, xb, yb))
            p_term = _compute_prox_term(lora_params, p0, cfg.prox_weight)
            loss = base_loss if p_term is None else (base_loss + p_term)

            if not bool(torch.isfinite(loss).item()):
                all_finite = False
                optimizer.zero_grad(set_to_none=True)
                if step_idx in eval_steps_set:
                    _record_step(step_idx, float("nan"))
                break

            loss.backward()

            grads_finite = True
            for p in lora_params:
                if p.grad is not None and not bool(torch.all(torch.isfinite(p.grad)).item()):
                    grads_finite = False
                    break
            if not grads_finite:
                all_finite = False
                optimizer.zero_grad(set_to_none=True)
                if step_idx in eval_steps_set:
                    _record_step(step_idx, _eval_full_loss_no_grad())
                break

            if cfg.grad_clip_norm > 0.0:
                nn.utils.clip_grad_norm_(lora_params, max_norm=cfg.grad_clip_norm)
            optimizer.step()

            if step_idx in eval_steps_set:
                ev_loss = _eval_full_loss_no_grad()
                if not math.isfinite(ev_loss):
                    all_finite = False
                _record_step(step_idx, ev_loss)

        final_loss = _eval_full_loss_no_grad()
        if not math.isfinite(final_loss):
            all_finite = False

        post_weight_l2, delta_weight_l2, weights_finite = _pack_weight_stats(
            model, pre_weights_f64
        )
        if not weights_finite:
            all_finite = False
    finally:
        for name, param in model.named_parameters():
            param.requires_grad_(orig_req_grad[name])
        _restore_module_modes(mode_snapshot)

    frozen_diff = _compute_frozen_max_abs_diff(model, frozen_param_snaps, frozen_buffer_snaps)
    elapsed_ms = float(max(0.0, (time.perf_counter() - t_start) * 1000.0 - cb_ms[0]))

    return LoRASupervisedTTTResult(
        callback_elapsed_ms=float(cb_ms[0]),
        steps=cfg.steps,
        initial_loss=float(init_loss),
        final_loss=float(final_loss),
        pre_weight_l2=float(pre_weight_l2),
        post_weight_l2=float(post_weight_l2),
        delta_weight_l2=float(delta_weight_l2),
        frozen_non_lora_max_abs_diff=float(frozen_diff),
        elapsed_ms=elapsed_ms,
        all_finite=bool(all_finite and math.isfinite(frozen_diff)),
        trajectory=tuple(trajectory),
        config_dict=cfg.to_dict(),
    )
