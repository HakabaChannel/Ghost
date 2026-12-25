"""Shared multi-slot training, runtime precision, metrics, and safetensors IO for Dyck Bodies.

Zero bare ``assert`` statements and zero ``pickle`` imports.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch import nn

from ghost.bodies.registry import count_parameters, validate_requested_layers, validate_seed
from ghost.core.types import EmbeddingBundle, ObservationView
from ghost.runtime import (
    ResolvedRuntime,
    RuntimePrecisionConfig,
    autocast_context,
    resolve_runtime,
    seed_runtime,
    to_fp32_cpu_numpy,
)

DEFAULT_MAX_DEPTH_SLOTS: int = 8
DEFAULT_NUM_SLOT_CLASSES: int = 5
DEFAULT_LATENT_DIM: int = 32
DEFAULT_SEQ_LEN: int = 20
DEFAULT_VOCAB_SIZE: int = 9
DEFAULT_PAIR_CHANNELS: int = 10

__all__ = [
    "DEFAULT_LATENT_DIM",
    "DEFAULT_MAX_DEPTH_SLOTS",
    "DEFAULT_NUM_SLOT_CLASSES",
    "DEFAULT_PAIR_CHANNELS",
    "DEFAULT_SEQ_LEN",
    "DEFAULT_VOCAB_SIZE",
    "build_dyck_embedding_bundles",
    "compute_last_nonzero_slot",
    "compute_multi_slot_loss",
    "compute_multi_slot_metrics",
    "compute_weight_l2_norm",
    "count_parameters",
    "evaluate_multi_slot_model",
    "load_module_safetensors",
    "save_module_safetensors",
    "train_multi_slot_model",
    "validate_positive_int",
    "validate_requested_layers",
    "validate_slot_targets",
]


def validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (got {value!r}).")
    ival = int(value)
    if ival < 1:
        raise ValueError(f"{name} must be >= 1 (got {ival}).")
    return ival


def validate_slot_targets(
    targets: np.ndarray,
    expected_n: int,
    max_depth_slots: int,
    num_slot_classes: int,
) -> np.ndarray:
    """Validate 2D integer multi-slot targets ``(N, max_depth_slots)`` in ``[0, num_slot_classes)``."""
    if not isinstance(targets, np.ndarray):
        raise ValueError("targets must be a numpy.ndarray.")
    if np.issubdtype(targets.dtype, np.bool_):
        raise ValueError("targets must not have boolean dtype.")
    if not np.issubdtype(targets.dtype, np.integer):
        raise ValueError(f"targets must have integer dtype (got {targets.dtype}).")
    if targets.ndim != 2:
        raise ValueError(
            f"targets must be 2D (N, max_depth_slots), got shape {targets.shape}."
        )
    if targets.shape[0] != expected_n or targets.shape[1] != max_depth_slots:
        raise ValueError(
            f"targets must have shape ({expected_n}, {max_depth_slots}), got {targets.shape}."
        )
    out = np.array(targets, dtype=np.int64, copy=True, order="C")
    if bool(np.any(out < 0)) or bool(np.any(out >= num_slot_classes)):
        raise ValueError(
            f"targets values must be in [0, {num_slot_classes}), "
            f"got min={int(out.min())}, max={int(out.max())}."
        )
    return out


def compute_last_nonzero_slot(slots: np.ndarray) -> np.ndarray:
    """Return the value of the last non-zero slot per row (or ``0`` if all zero)."""
    arr = np.asarray(slots, dtype=np.int64)
    if arr.ndim != 2:
        raise ValueError(f"slots must be 2D (N, S), got shape {arr.shape}.")
    n, s = arr.shape
    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        row = arr[i]
        nz = np.flatnonzero(row != 0)
        if nz.size > 0:
            out[i] = int(row[int(nz[-1])])
    return out


def compute_multi_slot_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute fp32 multi-slot cross-entropy loss for ``logits (N, S, C)`` and ``targets (N, S)``."""
    if logits.ndim != 3 or targets.ndim != 2:
        raise ValueError(
            f"Expected logits (N, S, C) and targets (N, S), got {tuple(logits.shape)} and {tuple(targets.shape)}."
        )
    logits_f32 = logits.to(dtype=torch.float32)
    n, s, c = logits_f32.shape
    return F.cross_entropy(logits_f32.reshape(n * s, c), targets.reshape(n * s))


def compute_multi_slot_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute ``exact_match_acc``, ``slot_acc``, and ``top_of_stack_acc``."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape or yt.ndim != 2 or yt.shape[0] < 1:
        raise ValueError(
            f"y_true and y_pred must have matching non-empty 2D shape (got {yt.shape}, {yp.shape})."
        )
    slot_eq = yt == yp
    exact_match_acc = float(np.mean(np.all(slot_eq, axis=1)))
    slot_acc = float(np.mean(slot_eq))
    true_top = compute_last_nonzero_slot(yt)
    pred_top = compute_last_nonzero_slot(yp)
    top_of_stack_acc = float(np.mean(true_top == pred_top))
    return {
        "exact_match_acc": exact_match_acc,
        "slot_acc": slot_acc,
        "top_of_stack_acc": top_of_stack_acc,
    }


@torch.no_grad()
def compute_weight_l2_norm(model: nn.Module) -> float:
    sq_sum = 0.0
    for param in model.parameters():
        sq_sum += float(torch.sum(param.detach().to(dtype=torch.float64) ** 2).item())
    return float(math.sqrt(sq_sum))


def build_dyck_embedding_bundles(
    body_id: str,
    view: ObservationView,
    activations: dict[str, torch.Tensor],
    layers: Sequence[str],
) -> dict[str, EmbeddingBundle]:
    bundles: dict[str, EmbeddingBundle] = {}
    for layer_name in layers:
        arr = to_fp32_cpu_numpy(
            activations[layer_name],
            name=f"{body_id}:{layer_name}",
            check_finite=True,
        )
        bundles[layer_name] = EmbeddingBundle(
            body_id=body_id,
            layer_name=layer_name,
            anchor_ids=view.anchor_ids,
            embeddings=arr,
        )
    return bundles


def save_module_safetensors(module: nn.Module, path: str | Path) -> Path:
    """Save a PyTorch module's ``state_dict`` strictly as ``safetensors``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {
        key: tensor.detach().cpu().contiguous()
        for key, tensor in module.state_dict().items()
    }
    safetensors_save_file(tensors, str(out_path))
    return out_path


def load_module_safetensors(module: nn.Module, path: str | Path) -> None:
    """Load a ``safetensors`` state dict into ``module`` strictly."""
    in_path = Path(path)
    tensors = safetensors_load_file(str(in_path), device="cpu")
    module.load_state_dict(tensors, strict=True)


def _validate_float_positive(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be a positive finite float (got {value!r}).")
    return float(value)


def _validate_float_nonneg(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError(f"{name} must be a non-negative finite float (got {value!r}).")
    return float(value)


@torch.no_grad()
def evaluate_multi_slot_model(
    model: nn.Module,
    x_tensor: torch.Tensor,
    y_tensor: torch.Tensor,
    runtime: ResolvedRuntime,
    *,
    batch_size: int = 256,
) -> dict[str, float]:
    """Evaluate a multi-slot model strictly in ``fp32`` ``eval()`` mode."""
    was_training = model.training
    model.eval()
    n = int(x_tensor.shape[0])
    loss_sum = 0.0
    preds_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    try:
        for start in range(0, n, batch_size):
            xb = x_tensor[start : start + batch_size].to(device=runtime.device, non_blocking=False)
            yb = y_tensor[start : start + batch_size].to(device=runtime.device, non_blocking=False)
            with autocast_context(runtime, phase="eval"):
                logits = model(xb)
            with autocast_context(runtime, phase="loss"):
                loss = compute_multi_slot_loss(logits, yb)
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                raise ValueError(f"Non-finite eval loss encountered: {loss_val!r}.")
            loss_sum += loss_val * int(xb.shape[0])
            preds = torch.argmax(logits.to(dtype=torch.float32), dim=-1)
            preds_all.append(preds.detach().cpu().numpy().astype(np.int64))
            targets_all.append(yb.detach().cpu().numpy().astype(np.int64))
    finally:
        model.train(was_training)

    y_pred = np.concatenate(preds_all, axis=0)
    y_true = np.concatenate(targets_all, axis=0)
    metrics = compute_multi_slot_metrics(y_true, y_pred)
    metrics["loss"] = float(loss_sum / float(n))
    return metrics


def train_multi_slot_model(
    model: nn.Module,
    x_array: np.ndarray,
    y_array: np.ndarray,
    *,
    input_is_long: bool,
    seed: int,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 3e-3,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 1e-4,
    grad_clip: float = 5.0,
    warmup_epochs: int = 0,
    runtime_config: RuntimePrecisionConfig | None = None,
) -> dict[str, Any]:
    """Train a Dyck multi-slot classifier using ``ghost.runtime`` precision guardrails."""
    seed_val = validate_seed(seed)
    ep = validate_positive_int(epochs, "epochs")
    bs = validate_positive_int(batch_size, "batch_size")
    lr_val = _validate_float_positive(lr, "lr")
    eps_val = _validate_float_positive(eps, "eps")
    wd_val = _validate_float_nonneg(weight_decay, "weight_decay")
    gc_val = _validate_float_nonneg(grad_clip, "grad_clip")
    if isinstance(warmup_epochs, bool) or not isinstance(warmup_epochs, (int, np.integer)):
        raise ValueError(f"warmup_epochs must be a non-negative integer (got {warmup_epochs!r}).")
    warmup_req = int(warmup_epochs)
    if warmup_req < 0:
        raise ValueError(f"warmup_epochs must be >= 0 (got {warmup_req}).")
    eff_warmup = min(warmup_req, max(ep - 1, 0))
    if (
        not isinstance(betas, Sequence)
        or len(betas) != 2
        or any(
            isinstance(b, bool)
            or not isinstance(b, (int, float))
            or not (0.0 <= float(b) < 1.0)
            for b in betas
        )
    ):
        raise ValueError(f"betas must be a pair of floats in [0.0, 1.0) (got {betas!r}).")
    betas_tuple = (float(betas[0]), float(betas[1]))

    rt_cfg = (
        RuntimePrecisionConfig(device="cpu", use_bf16=False, seed=seed_val)
        if runtime_config is None
        else runtime_config
    )
    runtime = resolve_runtime(rt_cfg)
    _, np_rng = seed_runtime(seed_val, deterministic=rt_cfg.deterministic)

    model.to(device=runtime.device)
    if input_is_long:
        x_tensor = torch.from_numpy(np.array(x_array, dtype=np.int64, copy=True, order="C"))
    else:
        x_tensor = torch.from_numpy(np.array(x_array, dtype=np.float32, copy=True, order="C"))
    y_tensor = torch.from_numpy(np.array(y_array, dtype=np.int64, copy=True, order="C"))

    n_samples = int(x_tensor.shape[0])
    eff_bs = min(bs, n_samples)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr_val,
        betas=betas_tuple,
        eps=eps_val,
        weight_decay=wd_val,
    )
    eta_min_ratio = 0.05
    if eff_warmup > 0:
        decay_epochs = max(ep - eff_warmup, 1)

        def _lr_lambda(epoch_idx: int) -> float:
            if epoch_idx < eff_warmup:
                return float(epoch_idx + 1) / float(eff_warmup)
            progress = min(max(epoch_idx - eff_warmup, 0), decay_epochs) / float(decay_epochs)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return eta_min_ratio + (1.0 - eta_min_ratio) * cosine

        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=_lr_lambda
        )
        scheduler_name = "LinearWarmupCosineAnnealingLR"
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(ep, 1), eta_min=lr_val * eta_min_ratio
        )
        scheduler_name = "CosineAnnealingLR"

    init_l2 = compute_weight_l2_norm(model)
    model.train()
    final_loss = float("nan")
    for _ in range(ep):
        perm = np_rng.permutation(n_samples)
        ep_loss_sum = 0.0
        for start in range(0, n_samples, eff_bs):
            idx = torch.from_numpy(perm[start : start + eff_bs].astype(np.int64))
            xb = x_tensor[idx].to(device=runtime.device, non_blocking=False)
            yb = y_tensor[idx].to(device=runtime.device, non_blocking=False)

            optimizer.zero_grad(set_to_none=True)
            with autocast_context(runtime, phase="train"):
                logits = model(xb)
            with autocast_context(runtime, phase="loss"):
                loss = compute_multi_slot_loss(logits, yb)
            if not bool(torch.isfinite(loss).item()):
                raise ValueError("Non-finite training loss encountered.")
            loss.backward()
            if gc_val > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=gc_val)
            optimizer.step()
            ep_loss_sum += float(loss.item()) * int(xb.shape[0])
        scheduler.step()
        final_loss = ep_loss_sum / float(n_samples)

    model.eval()
    final_l2 = compute_weight_l2_norm(model)
    train_metrics = evaluate_multi_slot_model(model, x_tensor, y_tensor, runtime)

    return {
        "runtime": runtime.to_dict(),
        "hyperparams": {
            "optimizer": "AdamW",
            "seed": seed_val,
            "epochs": ep,
            "batch_size": bs,
            "lr": lr_val,
            "betas": list(betas_tuple),
            "eps": eps_val,
            "weight_decay": wd_val,
            "grad_clip": gc_val,
            "warmup_epochs": eff_warmup,
            "scheduler": scheduler_name,
            "eta_min": lr_val * eta_min_ratio,
        },
        "init_weight_l2_norm": init_l2,
        "final_weight_l2_norm": final_l2,
        "final_train_epoch_loss": float(final_loss),
        "train_metrics": train_metrics,
    }
