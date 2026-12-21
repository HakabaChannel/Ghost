"""Common classification training, checkpoint tracking, and validation helpers (M8A-2).

Provides deterministic, non-leaking full-batch AdamW training with strict RNG
isolation during checkpoint evaluation for Phase 4 modular arithmetic Bodies.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ghost.bodies.registry import (
    count_parameters,
    load_torch_checkpoint,
    save_torch_checkpoint,
    seed_everything,
    to_float32_tensor,
    validate_requested_layers,
    validate_seed,
)
from ghost.core.types import EmbeddingBundle, ObservationView

__all__ = [
    "build_modular_embedding_bundles",
    "compute_weight_l2_norm",
    "count_parameters",
    "evaluate_classifier",
    "load_torch_checkpoint",
    "save_torch_checkpoint",
    "seed_everything",
    "to_float32_tensor",
    "to_int64_tensor",
    "train_modular_classifier",
    "validate_class_targets",
    "validate_num_classes",
    "validate_requested_layers",
    "validate_seed",
]


def validate_num_classes(num_classes: object, name: str = "p") -> int:
    """Validate that ``num_classes`` is a non-boolean integer >= 2."""
    if isinstance(num_classes, bool) or not isinstance(num_classes, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 2 (got {num_classes!r}).")
    val = int(num_classes)
    if val < 2:
        raise ValueError(f"{name} must be >= 2 (got {val}).")
    return val


def to_int64_tensor(array: np.ndarray) -> torch.Tensor:
    """Convert a (possibly read-only) integer NumPy array to a writable contiguous int64 Tensor."""
    return torch.from_numpy(np.array(array, dtype=np.int64, copy=True, order="C"))


def validate_class_targets(
    targets: np.ndarray,
    n_samples: int,
    num_classes: int,
) -> np.ndarray:
    """Validate 1D integer classification targets in ``[0, num_classes)``.

    Rejects boolean arrays, floating-point arrays, wrong rank/length, and
    out-of-range class indices with ``ValueError``.
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, (int, np.integer)) or int(n_samples) < 1:
        raise ValueError(f"n_samples must be a positive integer (got {n_samples!r}).")
    n_expected = int(n_samples)
    c_expected = validate_num_classes(num_classes, name="num_classes")

    if not isinstance(targets, np.ndarray):
        raise ValueError("targets must be a numpy.ndarray.")
    if np.issubdtype(targets.dtype, np.bool_):
        raise ValueError("targets must not have boolean dtype.")
    if not np.issubdtype(targets.dtype, np.integer):
        raise ValueError(f"targets must have integer dtype (got {targets.dtype}).")
    if targets.ndim != 1:
        raise ValueError(f"targets must be 1-dimensional (N,), got shape {targets.shape}.")
    if targets.shape[0] != n_expected:
        raise ValueError(
            f"targets length ({targets.shape[0]}) must match n_samples ({n_expected})."
        )

    out = np.array(targets, dtype=np.int64, copy=True, order="C")
    if bool(np.any(out < 0)) or bool(np.any(out >= c_expected)):
        raise ValueError(
            f"targets values must be in [0, {c_expected}), "
            f"got min={int(out.min())}, max={int(out.max())}."
        )
    return out


def build_modular_embedding_bundles(
    body_id: str,
    view: ObservationView,
    activations: dict[str, torch.Tensor],
    layers: Sequence[str],
) -> dict[str, EmbeddingBundle]:
    """Convert selected 2D activation tensors into frozen ``float32`` ``EmbeddingBundle`` objects."""
    bundles: dict[str, EmbeddingBundle] = {}
    for layer_name in layers:
        tensor = activations[layer_name]
        arr = tensor.detach().cpu().to(dtype=torch.float32).numpy()
        bundles[layer_name] = EmbeddingBundle(
            body_id=body_id,
            layer_name=layer_name,
            anchor_ids=view.anchor_ids,
            embeddings=arr,
        )
    return bundles


@torch.no_grad()
def compute_weight_l2_norm(model: nn.Module) -> float:
    """Compute the Euclidean (L2) norm across all parameters of ``model``."""
    sq_sum = 0.0
    for param in model.parameters():
        sq_sum += float(torch.sum(param.detach().to(dtype=torch.float64) ** 2).item())
    return float(math.sqrt(sq_sum))


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    x_tensor: torch.Tensor,
    targets_tensor: torch.Tensor,
) -> tuple[float, float]:
    """Evaluate classification ``(accuracy, cross_entropy_loss)`` in ``eval()`` mode.

    Always restores ``model.training`` to its previous state on exit.
    """
    was_training = model.training
    model.eval()
    try:
        logits = model(x_tensor)
        loss = float(F.cross_entropy(logits, targets_tensor).item())
        preds = torch.argmax(logits, dim=-1)
        acc = float((preds == targets_tensor).to(dtype=torch.float64).mean().item())
    finally:
        model.train(was_training)

    if not (math.isfinite(acc) and math.isfinite(loss)):
        raise ValueError(
            f"evaluate_classifier produced non-finite metrics (acc={acc!r}, loss={loss!r})."
        )
    return acc, loss


def _validate_checkpoint_steps(checkpoint_steps: Sequence[int], steps: int) -> set[int]:
    if isinstance(checkpoint_steps, (str, bytes)):
        raise ValueError("checkpoint_steps must be a sequence of integers.")
    valid: set[int] = set()
    for raw_step in checkpoint_steps:
        if isinstance(raw_step, bool) or not isinstance(raw_step, (int, np.integer)):
            raise ValueError(f"checkpoint_steps entries must be integers (got {raw_step!r}).")
        s = int(raw_step)
        if s < 0 or s > steps:
            raise ValueError(f"checkpoint step {s} is out of valid range [0, {steps}].")
        valid.add(s)
    return valid


def train_modular_classifier(
    model: nn.Module,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    *,
    seed: int,
    steps: int,
    lr: float = 1e-3,
    betas: tuple[float, float] = (0.9, 0.98),
    weight_decay: float = 1.0,
    checkpoint_steps: Sequence[int] = (),
    eval_x: torch.Tensor | None = None,
    eval_y: torch.Tensor | None = None,
    checkpoint_callback: Callable[[int, dict[str, Any], nn.Module], None] | None = None,
) -> list[dict[str, Any]]:
    """Train a modular arithmetic classifier with full-batch AdamW and isolated checkpoints.

    Guarantees:
    - Strictly deterministic given initial ``model`` weights and ``seed``.
    - ``eval_x`` / ``eval_y`` NEVER participate in gradient updates, LR scheduling,
      early stopping, or RNG state consumption.
    - PyTorch CPU/CUDA RNG state and ``model.training`` mode are saved and restored
      around every checkpoint evaluation and callback invocation.
    """
    validate_seed(seed)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError(f"steps must be a positive integer (got {steps!r}).")
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"lr must be a positive finite float (got {lr!r}).")
    if (
        isinstance(weight_decay, bool)
        or not isinstance(weight_decay, (int, float))
        or not math.isfinite(weight_decay)
        or weight_decay < 0.0
    ):
        raise ValueError(f"weight_decay must be a non-negative finite float (got {weight_decay!r}).")
    if (
        not isinstance(betas, Sequence)
        or len(betas) != 2
        or any(
            isinstance(b, bool) or not isinstance(b, (int, float)) or not (0.0 <= float(b) < 1.0)
            for b in betas
        )
    ):
        raise ValueError(f"betas must be a pair of floats in [0.0, 1.0) (got {betas!r}).")
    if (eval_x is None) != (eval_y is None):
        raise ValueError("eval_x and eval_y must either both be provided or both be None.")

    ckpt_set = _validate_checkpoint_steps(checkpoint_steps, steps)
    seed_everything(seed)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(lr),
        betas=(float(betas[0]), float(betas[1])),
        weight_decay=float(weight_decay),
    )

    history: list[dict[str, Any]] = []

    def _record_checkpoint(step_idx: int) -> None:
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        was_training = model.training
        try:
            train_acc, train_loss = evaluate_classifier(model, train_x, train_y)
            if eval_x is not None and eval_y is not None:
                val_acc, val_loss = evaluate_classifier(model, eval_x, eval_y)
            else:
                val_acc, val_loss = None, None
            weight_l2 = compute_weight_l2_norm(model)
            record: dict[str, Any] = {
                "step": int(step_idx),
                "train_loss": float(train_loss),
                "train_acc": float(train_acc),
                "val_loss": None if val_loss is None else float(val_loss),
                "val_acc": None if val_acc is None else float(val_acc),
                "weight_l2_norm": float(weight_l2),
            }
            history.append(record)
            if checkpoint_callback is not None:
                model.eval()
                with torch.no_grad():
                    checkpoint_callback(int(step_idx), dict(record), model)
        finally:
            torch.set_rng_state(cpu_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)
            model.train(was_training)

    if 0 in ckpt_set:
        _record_checkpoint(0)

    model.train()
    for step_idx in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(train_x)
        loss = F.cross_entropy(logits, train_y)
        loss.backward()
        optimizer.step()

        if step_idx in ckpt_set:
            _record_checkpoint(step_idx)

    model.eval()
    return history
