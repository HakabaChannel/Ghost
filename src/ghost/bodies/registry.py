"""Common training utilities, metrics, and BodyRegistryEntry persistence (M3)."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ghost.core.types import BodyRegistryEntry, EmbeddingBundle, ObservationView


def validate_seed(seed: object) -> int:
    """Validate that ``seed`` is a non-boolean integer and return it as ``int``."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer (got {seed!r}).")
    return int(seed)


def seed_everything(seed: int) -> np.random.Generator:
    """Seed PyTorch (CPU/CUDA) and return a seeded NumPy Generator."""
    seed_val = validate_seed(seed)
    torch.manual_seed(seed_val)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_val)
    return np.random.default_rng(seed_val)


def count_parameters(module: nn.Module) -> int:
    """Return total number of parameters in a PyTorch module."""
    return int(sum(param.numel() for param in module.parameters()))


def to_float32_tensor(array: np.ndarray) -> torch.Tensor:
    """Convert a (possibly read-only) NumPy array to a writable contiguous float32 Tensor."""
    return torch.from_numpy(np.array(array, dtype=np.float32, copy=True, order="C"))


def validate_targets(
    targets: np.ndarray,
    expected_n: int,
    expected_dim: int | None = None,
) -> np.ndarray:
    """Validate 2D finite numeric regression targets and return float32 array."""
    if not isinstance(targets, np.ndarray):
        raise ValueError("targets must be a numpy.ndarray.")
    if np.issubdtype(targets.dtype, np.bool_) or not (
        np.issubdtype(targets.dtype, np.integer)
        or np.issubdtype(targets.dtype, np.floating)
    ):
        raise ValueError(f"targets must have real numeric dtype (got {targets.dtype}).")
    if targets.ndim != 2:
        raise ValueError(
            f"targets must be 2-dimensional (N, D_out), got shape {targets.shape}."
        )
    if targets.shape[0] != expected_n:
        raise ValueError(
            f"targets leading axis ({targets.shape[0]}) must match view.n_anchors ({expected_n})."
        )
    if expected_dim is not None and targets.shape[1] != expected_dim:
        raise ValueError(
            f"targets output dimension ({targets.shape[1]}) must match expected ({expected_dim})."
        )
    if not bool(np.all(np.isfinite(targets))):
        raise ValueError("targets must not contain NaN or Inf values.")
    return np.asarray(targets, dtype=np.float32)


def compute_standardization_stats(
    array: np.ndarray,
    *,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean and safe standard deviation along axis 0."""
    arr = np.asarray(array, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[0] < 1:
        raise ValueError(f"array must have at least 2 dimensions and N >= 1 (got {arr.shape}).")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("array must contain only finite values.")
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)
    safe_std = np.where(std < eps, 1.0, std)
    return mean.astype(np.float32), safe_std.astype(np.float32)


def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute mean squared error between finite numeric arrays of identical shape."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_pred={yp.shape}.")
    if yt.size == 0:
        raise ValueError("y_true and y_pred must not be empty.")
    if not bool(np.all(np.isfinite(yt))) or not bool(np.all(np.isfinite(yp))):
        raise ValueError("y_true and y_pred must contain only finite values.")
    return float(np.mean((yt - yp) ** 2))


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute variance-weighted multi-output coefficient of determination R^2."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_pred={yp.shape}.")
    if yt.size == 0:
        raise ValueError("y_true and y_pred must not be empty.")
    if not bool(np.all(np.isfinite(yt))) or not bool(np.all(np.isfinite(yp))):
        raise ValueError("y_true and y_pred must contain only finite values.")
    ss_res = float(np.sum((yt - yp) ** 2))
    mean_axis = 0 if yt.ndim >= 2 else None
    yt_mean = np.mean(yt, axis=mean_axis, keepdims=True)
    ss_tot = float(np.sum((yt - yt_mean) ** 2))
    if ss_tot <= 1e-12:
        raise ValueError("Cannot compute R^2 when target variance is zero.")
    return float(1.0 - ss_res / ss_tot)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return a dictionary containing MSE and R^2 for regression predictions."""
    return {
        "mse": compute_mse(y_true, y_pred),
        "r2": compute_r2(y_true, y_pred),
    }


def validate_requested_layers(
    layers: Sequence[str],
    available_layers: Sequence[str],
) -> list[str]:
    """Validate requested layer names against a Body's supported layer list."""
    if isinstance(layers, str) or not isinstance(layers, Sequence):
        raise ValueError("layers must be a non-empty sequence of layer names.")
    layer_list = list(layers)
    if len(layer_list) == 0:
        raise ValueError("layers must not be empty.")
    available_set = set(available_layers)
    unknown = [name for name in layer_list if name not in available_set]
    if unknown:
        raise ValueError(
            f"Unknown layer name(s): {unknown}. Available layers: {list(available_layers)}."
        )
    return layer_list


def build_embedding_bundles(
    body_id: str,
    view: ObservationView,
    activations: dict[str, torch.Tensor],
    layers: Sequence[str],
) -> dict[str, EmbeddingBundle]:
    """Convert selected PyTorch 2D activation tensors into frozen ``EmbeddingBundle`` objects."""
    bundles: dict[str, EmbeddingBundle] = {}
    for layer_name in layers:
        tensor = activations[layer_name]
        arr = tensor.detach().cpu().to(dtype=torch.float64).numpy()
        bundles[layer_name] = EmbeddingBundle(
            body_id=body_id,
            layer_name=layer_name,
            anchor_ids=view.anchor_ids,
            embeddings=arr,
        )
    return bundles


def train_supervised_regressor(
    model: nn.Module,
    inputs: np.ndarray,
    targets: np.ndarray,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float = 1e-4,
    grad_clip_norm: float = 5.0,
) -> dict[str, float]:
    """Deterministically train a PyTorch regression module on CPU with standardized targets.

    Expects ``model`` to expose ``set_target_stats(mean, std)`` and
    ``forward_normalized(x) -> Tensor`` (predicting standardized targets).
    """
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError(f"epochs must be a positive integer (got {epochs!r}).")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer (got {batch_size!r}).")
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"lr must be a positive finite float (got {lr!r}).")

    rng = seed_everything(seed)

    target_mean, target_std = compute_standardization_stats(targets)
    model.set_target_stats(target_mean, target_std)  # type: ignore[operator]
    norm_targets = (targets - target_mean) / target_std

    x_tensor = to_float32_tensor(inputs)
    y_tensor = to_float32_tensor(norm_targets)
    n_samples = int(x_tensor.shape[0])
    eff_batch = min(batch_size, n_samples)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=float(lr) * 0.02
    )
    loss_fn = nn.MSELoss()

    model.train()
    final_loss = float("nan")
    for _ in range(epochs):
        perm = rng.permutation(n_samples)
        epoch_loss_sum = 0.0
        for start in range(0, n_samples, eff_batch):
            idx = torch.from_numpy(perm[start : start + eff_batch].astype(np.int64))
            xb = x_tensor[idx]
            yb = y_tensor[idx]

            optimizer.zero_grad(set_to_none=True)
            pred_norm = model.forward_normalized(xb)  # type: ignore[operator]
            loss = loss_fn(pred_norm, yb)
            loss.backward()
            if grad_clip_norm > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()
            epoch_loss_sum += float(loss.item()) * int(xb.shape[0])
        scheduler.step()
        final_loss = epoch_loss_sum / float(n_samples)

    model.eval()
    return {"final_train_norm_mse": final_loss}


def save_torch_checkpoint(
    path: str | Path,
    *,
    body_id: str,
    architecture: str,
    config: dict[str, Any],
    state_dict: dict[str, torch.Tensor],
) -> Path:
    """Save a Body's PyTorch weights and metadata checkpoint to ``path``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "body_id": body_id,
        "architecture": architecture,
        "config": config,
        "state_dict": {k: v.detach().cpu() for k, v in state_dict.items()},
    }
    torch.save(payload, out_path)
    return out_path


def load_torch_checkpoint(
    path: str | Path,
    *,
    expected_architecture: str,
) -> dict[str, Any]:
    """Load and validate a Body checkpoint from ``path`` on CPU."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Weight checkpoint not found: {in_path}")
    payload = torch.load(in_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"Invalid checkpoint format in {in_path}.")
    arch = payload.get("architecture")
    if arch != expected_architecture:
        raise ValueError(
            f"Checkpoint architecture mismatch: expected {expected_architecture!r}, got {arch!r}."
        )
    return payload


def save_body_registry_entry(entry: BodyRegistryEntry, path: str | Path) -> Path:
    """Persist a frozen ``BodyRegistryEntry`` as UTF-8 JSON and return the written ``Path``."""
    if not isinstance(entry, BodyRegistryEntry):
        raise ValueError("entry must be a BodyRegistryEntry instance.")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Validate round-trip serialization via BodyRegistryEntry.to_json() first.
    entry.to_json()
    formatted = json.dumps(entry.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    out_path.write_text(formatted, encoding="utf-8")
    return out_path


def load_body_registry_entry(path: str | Path) -> BodyRegistryEntry:
    """Load and validate a ``BodyRegistryEntry`` from a UTF-8 JSON file."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"BodyRegistryEntry JSON file not found: {in_path}")
    raw_json = in_path.read_text(encoding="utf-8")
    return BodyRegistryEntry.from_json(raw_json)
