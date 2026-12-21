"""Pure-NumPy frozen linear probe and representation health diagnostics (M7A, R7A-2).

This module MUST remain strictly pure NumPy (no PyTorch, no ``ghost.worlds``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ghost.core.types import EmbeddingBundle

_EPS = 1e-12


def _as_2d_float64(data: EmbeddingBundle | np.ndarray, name: str) -> np.ndarray:
    arr = data.embeddings if isinstance(data, EmbeddingBundle) else data
    if not isinstance(arr, np.ndarray):
        arr = np.asarray(arr, dtype=np.float64)
    if np.issubdtype(arr.dtype, np.bool_) or not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise ValueError(f"{name} must have real numeric dtype (got {arr.dtype}).")
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 2:
        raise ValueError(f"{name} must be 2-dimensional (N, D), got shape {out.shape}.")
    if out.shape[0] < 2 or out.shape[1] < 1:
        raise ValueError(f"{name} must have shape (N >= 2, D >= 1), got {out.shape}.")
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} must contain only finite values (no NaN/Inf).")
    return out


@dataclass(frozen=True)
class LinearProbeResult:
    """Frozen non-leaking ridge linear probe evaluation metrics."""

    mse: float
    r2: float
    train_mse: float
    train_r2: float
    ridge_alpha: float
    n_train: int
    n_eval: int
    feature_dim: int
    target_dim: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mse": self.mse,
            "r2": self.r2,
            "train_mse": self.train_mse,
            "train_r2": self.train_r2,
            "ridge_alpha": self.ridge_alpha,
            "n_train": self.n_train,
            "n_eval": self.n_eval,
            "feature_dim": self.feature_dim,
            "target_dim": self.target_dim,
        }


@dataclass(frozen=True)
class ClassificationProbeResult:
    """Frozen non-leaking ridge linear classification probe evaluation metrics."""

    accuracy: float
    train_accuracy: float
    mse: float
    train_mse: float
    ridge_alpha: float
    num_classes: int
    n_train: int
    n_eval: int
    feature_dim: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "train_accuracy": self.train_accuracy,
            "mse": self.mse,
            "train_mse": self.train_mse,
            "ridge_alpha": self.ridge_alpha,
            "num_classes": self.num_classes,
            "n_train": self.n_train,
            "n_eval": self.n_eval,
            "feature_dim": self.feature_dim,
        }


@dataclass(frozen=True)
class RepresentationHealth:
    """Frozen representation collapse and spectral effective-rank diagnostics."""

    body_id: str
    layer_name: str
    n_anchors: int
    dim: int
    median_dim_std: float
    min_dim_std: float
    max_dim_std: float
    effective_rank: float
    participation_ratio: float
    is_collapsed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "body_id": self.body_id,
            "layer_name": self.layer_name,
            "n_anchors": self.n_anchors,
            "dim": self.dim,
            "median_dim_std": self.median_dim_std,
            "min_dim_std": self.min_dim_std,
            "max_dim_std": self.max_dim_std,
            "effective_rank": self.effective_rank,
            "participation_ratio": self.participation_ratio,
            "is_collapsed": self.is_collapsed,
        }


def _mse_and_r2(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    mse = float(np.mean((y_true - y_pred) ** 2))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    yt_mean = np.mean(y_true, axis=0, keepdims=True)
    ss_tot = float(np.sum((y_true - yt_mean) ** 2))
    if ss_tot <= _EPS:
        raise ValueError("Cannot compute R^2 when target variance is zero.")
    r2 = float(1.0 - ss_res / ss_tot)
    return mse, r2


def evaluate_frozen_linear_probe(
    train_emb: EmbeddingBundle | np.ndarray,
    train_targets: np.ndarray,
    eval_emb: EmbeddingBundle | np.ndarray,
    eval_targets: np.ndarray,
    ridge_alpha: float = 1e-2,
) -> LinearProbeResult:
    """Fit a closed-form Ridge linear probe strictly on ``train_emb`` and evaluate on ``eval_emb``.

    Strictly non-leaking: feature/target centering and ridge weights ``W`` are computed
    exclusively from ``(train_emb, train_targets)``, and ``mse`` / ``r2`` are measured
    exclusively on unseen ``(eval_emb, eval_targets)``.
    """
    if isinstance(ridge_alpha, bool) or not isinstance(
        ridge_alpha, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"ridge_alpha must be a finite non-negative float (got {ridge_alpha!r}).")
    alpha = float(ridge_alpha)
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError(f"ridge_alpha must be finite and >= 0.0 (got {ridge_alpha!r}).")

    x_train = _as_2d_float64(train_emb, "train_emb")
    y_train = _as_2d_float64(train_targets, "train_targets")
    x_eval = _as_2d_float64(eval_emb, "eval_emb")
    y_eval = _as_2d_float64(eval_targets, "eval_targets")

    if x_train.shape[0] != y_train.shape[0]:
        raise ValueError(
            f"train_emb rows ({x_train.shape[0]}) must match train_targets rows ({y_train.shape[0]})."
        )
    if x_eval.shape[0] != y_eval.shape[0]:
        raise ValueError(
            f"eval_emb rows ({x_eval.shape[0]}) must match eval_targets rows ({y_eval.shape[0]})."
        )
    if x_train.shape[1] != x_eval.shape[1]:
        raise ValueError(
            f"Feature dim mismatch: train_emb has {x_train.shape[1]}, eval_emb has {x_eval.shape[1]}."
        )
    if y_train.shape[1] != y_eval.shape[1]:
        raise ValueError(
            f"Target dim mismatch: train_targets has {y_train.shape[1]}, eval_targets has {y_eval.shape[1]}."
        )

    # Center strictly using training statistics (unpenalized intercept).
    x_mean = np.mean(x_train, axis=0, keepdims=True)
    y_mean = np.mean(y_train, axis=0, keepdims=True)
    xc_train = x_train - x_mean
    yc_train = y_train - y_mean
    xc_eval = x_eval - x_mean

    feat_dim = int(x_train.shape[1])
    gram = xc_train.T @ xc_train
    rhs = xc_train.T @ yc_train
    reg_gram = gram + alpha * np.eye(feat_dim, dtype=np.float64)

    try:
        weights = np.linalg.solve(reg_gram, rhs)
    except np.linalg.LinAlgError:
        weights, _, _, _ = np.linalg.lstsq(reg_gram, rhs, rcond=None)

    pred_train = xc_train @ weights + y_mean
    pred_eval = xc_eval @ weights + y_mean

    train_mse, train_r2 = _mse_and_r2(y_train, pred_train)
    eval_mse, eval_r2 = _mse_and_r2(y_eval, pred_eval)

    return LinearProbeResult(
        mse=eval_mse,
        r2=eval_r2,
        train_mse=train_mse,
        train_r2=train_r2,
        ridge_alpha=alpha,
        n_train=int(x_train.shape[0]),
        n_eval=int(x_eval.shape[0]),
        feature_dim=feat_dim,
        target_dim=int(y_train.shape[1]),
    )


def _as_1d_class_labels(labels: Any, name: str, num_classes: int) -> np.ndarray:
    arr = labels if isinstance(labels, np.ndarray) else np.asarray(labels)
    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must have integer dtype (got {arr.dtype}).")
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional (N,), got shape {arr.shape}.")
    out = np.asarray(arr, dtype=np.int64)
    if out.shape[0] < 2:
        raise ValueError(f"{name} must have length >= 2 (got {out.shape[0]}).")
    if bool(np.any(out < 0)) or bool(np.any(out >= num_classes)):
        raise ValueError(f"{name} values must be in [0, {num_classes}).")
    return out


def evaluate_frozen_classification_probe(
    train_emb: EmbeddingBundle | np.ndarray,
    train_labels: np.ndarray,
    eval_emb: EmbeddingBundle | np.ndarray,
    eval_labels: np.ndarray,
    *,
    num_classes: int,
    ridge_alpha: float = 1e-2,
) -> ClassificationProbeResult:
    """Fit a closed-form Ridge one-hot classification probe strictly on ``train_emb``.

    Strictly non-leaking: feature/target centering and ridge weights ``W`` are computed
    exclusively from ``(train_emb, train_labels)``, and ``accuracy`` / ``mse`` are
    measured exclusively on unseen ``(eval_emb, eval_labels)``.
    """
    if isinstance(num_classes, bool) or not isinstance(num_classes, (int, np.integer)):
        raise ValueError(f"num_classes must be an integer >= 2 (got {num_classes!r}).")
    n_classes = int(num_classes)
    if n_classes < 2:
        raise ValueError(f"num_classes must be >= 2 (got {n_classes}).")

    if isinstance(ridge_alpha, bool) or not isinstance(
        ridge_alpha, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"ridge_alpha must be a finite non-negative float (got {ridge_alpha!r}).")
    alpha = float(ridge_alpha)
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError(f"ridge_alpha must be finite and >= 0.0 (got {ridge_alpha!r}).")

    x_train = _as_2d_float64(train_emb, "train_emb")
    x_eval = _as_2d_float64(eval_emb, "eval_emb")
    y_train_idx = _as_1d_class_labels(train_labels, "train_labels", n_classes)
    y_eval_idx = _as_1d_class_labels(eval_labels, "eval_labels", n_classes)

    if x_train.shape[0] != y_train_idx.shape[0]:
        raise ValueError(
            f"train_emb rows ({x_train.shape[0]}) must match train_labels length ({y_train_idx.shape[0]})."
        )
    if x_eval.shape[0] != y_eval_idx.shape[0]:
        raise ValueError(
            f"eval_emb rows ({x_eval.shape[0]}) must match eval_labels length ({y_eval_idx.shape[0]})."
        )
    if x_train.shape[1] != x_eval.shape[1]:
        raise ValueError(
            f"Feature dim mismatch: train_emb has {x_train.shape[1]}, eval_emb has {x_eval.shape[1]}."
        )

    eye_classes = np.eye(n_classes, dtype=np.float64)
    y_train_oh = eye_classes[y_train_idx]
    y_eval_oh = eye_classes[y_eval_idx]

    # Center strictly using training statistics (unpenalized intercept).
    x_mean = np.mean(x_train, axis=0, keepdims=True)
    y_mean = np.mean(y_train_oh, axis=0, keepdims=True)
    xc_train = x_train - x_mean
    yc_train = y_train_oh - y_mean
    xc_eval = x_eval - x_mean

    feat_dim = int(x_train.shape[1])
    gram = xc_train.T @ xc_train
    rhs = xc_train.T @ yc_train
    reg_gram = gram + alpha * np.eye(feat_dim, dtype=np.float64)

    try:
        weights = np.linalg.solve(reg_gram, rhs)
    except np.linalg.LinAlgError:
        weights, _, _, _ = np.linalg.lstsq(reg_gram, rhs, rcond=None)

    train_scores = xc_train @ weights + y_mean
    eval_scores = xc_eval @ weights + y_mean

    train_preds = np.argmax(train_scores, axis=1)
    eval_preds = np.argmax(eval_scores, axis=1)

    train_accuracy = float(np.mean(train_preds == y_train_idx))
    eval_accuracy = float(np.mean(eval_preds == y_eval_idx))
    train_mse = float(np.mean((y_train_oh - train_scores) ** 2))
    eval_mse = float(np.mean((y_eval_oh - eval_scores) ** 2))

    return ClassificationProbeResult(
        accuracy=eval_accuracy,
        train_accuracy=train_accuracy,
        mse=eval_mse,
        train_mse=train_mse,
        ridge_alpha=alpha,
        num_classes=n_classes,
        n_train=int(x_train.shape[0]),
        n_eval=int(x_eval.shape[0]),
        feature_dim=feat_dim,
    )


def check_representation_health(
    emb: EmbeddingBundle,
    *,
    min_median_std: float = 1e-3,
    min_effective_rank: float = 1.5,
) -> RepresentationHealth:
    """Measure per-dimension dispersion, spectral effective rank, and collapse status."""
    if not isinstance(emb, EmbeddingBundle):
        raise ValueError("emb must be an EmbeddingBundle instance.")

    x = _as_2d_float64(emb, "emb")
    dim_stds = np.std(x, axis=0)
    median_std = float(np.median(dim_stds))
    min_std = float(np.min(dim_stds))
    max_std = float(np.max(dim_stds))

    xc = x - np.mean(x, axis=0, keepdims=True)
    singular_vals = np.linalg.svd(xc, full_matrices=False, compute_uv=False)
    eigvals = singular_vals ** 2
    total_energy = float(np.sum(eigvals))

    if not math.isfinite(total_energy) or total_energy <= _EPS:
        effective_rank = 0.0
        participation_ratio = 0.0
    else:
        probs = eigvals / total_energy
        nonzero = probs[probs > _EPS]
        entropy = float(-np.sum(nonzero * np.log(nonzero)))
        effective_rank = float(math.exp(entropy))
        sq_sum = float(np.sum(eigvals ** 2))
        participation_ratio = float((total_energy ** 2) / sq_sum) if sq_sum > _EPS else 0.0

    is_collapsed = bool(
        (total_energy <= _EPS)
        or (median_std < float(min_median_std))
        or (effective_rank < float(min_effective_rank))
    )

    return RepresentationHealth(
        body_id=emb.body_id,
        layer_name=emb.layer_name,
        n_anchors=emb.n_anchors,
        dim=emb.dim,
        median_dim_std=median_std,
        min_dim_std=min_std,
        max_dim_std=max_std,
        effective_rank=effective_rank,
        participation_ratio=participation_ratio,
        is_collapsed=is_collapsed,
    )
