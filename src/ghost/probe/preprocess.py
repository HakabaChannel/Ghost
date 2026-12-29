"""Anisotropy removal and spectral rank diagnostics for ``ghost.probe``.

INV-1 Strict Layer Isolation:
Only Python standard library and ``numpy`` are imported here.
ZERO bare ``assert`` statements; all contract violations raise ``ValueError``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

PREPROCESS_METHODS: tuple[str, ...] = ("mean_center", "raw", "abtt_r1")
ZERO_ROW_POLICIES: tuple[str, ...] = ("raise", "stabilize")
_DEGENERATE_ABS_TOL: float = 1e-15
_ZERO_ROW_REL_TOL: float = 1e-12
_STABILIZE_EPS: float = 1e-12


def _validate_2d_embeddings(embeddings: Any, name: str = "embeddings") -> np.ndarray:
    """Validate and copy a 2D real finite array ``(N >= 2, D >= 1)`` as ``float64``."""
    if isinstance(embeddings, (str, bytes, bytearray, bool)):
        raise ValueError(f"{name} must be a 2D numeric array (got {type(embeddings).__name__}).")
    arr = np.asarray(embeddings)
    if np.issubdtype(arr.dtype, np.bool_) or not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise ValueError(f"{name} must have real numeric dtype (got {arr.dtype}).")
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-dimensional (N, D), got shape {arr.shape}.")
    if arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"{name} must have shape (N >= 2, D >= 1), got {arr.shape}.")
    out = np.array(arr, dtype=np.float64, copy=True)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} must contain only finite values (found NaN or Inf).")
    return out


def _apply_zero_row_policy(
    processed: np.ndarray,
    original: np.ndarray,
    *,
    zero_row_policy: str,
    method: str,
) -> np.ndarray:
    """Detect zero-norm rows after preprocessing and apply explicit guard policy."""
    if not isinstance(zero_row_policy, str) or zero_row_policy not in ZERO_ROW_POLICIES:
        raise ValueError(
            f"zero_row_policy must be one of {ZERO_ROW_POLICIES} (got {zero_row_policy!r})."
        )

    norms = np.linalg.norm(processed, axis=1)
    if not bool(np.all(np.isfinite(norms))):
        raise ValueError(f"Non-finite row norms encountered after {method!r} preprocessing.")

    max_norm = float(np.max(norms))
    if not math.isfinite(max_norm) or max_norm <= _DEGENERATE_ABS_TOL:
        raise ValueError(
            f"Degenerate all-zero / zero-variance embeddings after {method!r} preprocessing."
        )

    row_tol = max(_ZERO_ROW_REL_TOL * max_norm, _DEGENERATE_ABS_TOL)
    zero_mask = norms <= row_tol
    if not bool(np.any(zero_mask)):
        return processed

    zero_indices = np.flatnonzero(zero_mask)
    if zero_row_policy == "raise":
        raise ValueError(
            f"{int(zero_indices.size)} row(s) have near-zero norm after {method!r} preprocessing "
            f"(first index={int(zero_indices[0])}); pass zero_row_policy='stabilize' to guard "
            "isolated mean-coincident rows."
        )

    # Deterministic, finite, scale-aware stabilization for isolated zero-norm rows.
    stabilized = processed.copy()
    dim = int(stabilized.shape[1])
    eps_mag = max(_STABILIZE_EPS * max_norm, 1e-12)
    for idx in zero_indices:
        i = int(idx)
        orig_row = original[i]
        orig_norm = float(np.linalg.norm(orig_row))
        if math.isfinite(orig_norm) and orig_norm > _DEGENERATE_ABS_TOL:
            stabilized[i] = (orig_row / orig_norm) * eps_mag
        else:
            unit = np.zeros(dim, dtype=np.float64)
            unit[i % dim] = eps_mag
            stabilized[i] = unit
    return stabilized


def preprocess_embeddings(
    embeddings: np.ndarray,
    method: str = "mean_center",
    *,
    zero_row_policy: str = "raise",
) -> np.ndarray:
    """Remove representation anisotropy in pure NumPy ``float64``.

    Supported methods
    -----------------
    - ``"mean_center"``: subtract per-feature column mean across anchors.
    - ``"raw"``: validate and convert to ``float64`` without centering.
    - ``"abtt_r1"``: mean-center, then project out the top-1 principal component
      (All-But-The-Top, rank-1) using scale-normalized SVD so extreme ``±1e4+``
      scales never overflow.

    Zero-norm handling
    ------------------
    - Completely degenerate matrices (all-zero under ``"raw"``, constant rows
      under ``"mean_center"``, or strictly rank-1 under ``"abtt_r1"``) ALWAYS
      raise ``ValueError``.
    - Isolated near-zero rows (e.g. an anchor coinciding with the centroid) are
      governed by ``zero_row_policy``: ``"raise"`` (default, matching
      ``ghost.core.knn.build_local_chart`` cosine validation) or ``"stabilize"``
      (deterministic ``1e-12`` scale-aware direction guard).
    """
    if not isinstance(method, str) or method not in PREPROCESS_METHODS:
        raise ValueError(
            f"Unsupported preprocess method {method!r}. Expected one of {PREPROCESS_METHODS}."
        )
    x = _validate_2d_embeddings(embeddings, "embeddings")

    if method == "raw":
        max_abs = float(np.max(np.abs(x)))
        if max_abs <= _DEGENERATE_ABS_TOL:
            raise ValueError("Degenerate all-zero embeddings matrix.")
        out = x
    elif method == "mean_center":
        out = x - np.mean(x, axis=0, keepdims=True)
        if float(np.max(np.abs(out))) <= _DEGENERATE_ABS_TOL:
            raise ValueError("Degenerate constant/zero-variance embeddings after mean centering.")
    else:  # method == "abtt_r1"
        xc = x - np.mean(x, axis=0, keepdims=True)
        scale = float(np.max(np.abs(xc)))
        if scale <= _DEGENERATE_ABS_TOL:
            raise ValueError("Degenerate constant/zero-variance embeddings before abtt_r1.")
        if xc.shape[1] < 2:
            raise ValueError("abtt_r1 requires feature dimension D >= 2 (got D=1).")
        # Scale-normalize before SVD to prevent overflow/underflow at extreme magnitudes.
        _, _, vt = np.linalg.svd(xc / scale, full_matrices=False)
        v1 = vt[0]  # unit top-1 right singular vector, shape (D,)
        proj = (xc @ v1)[:, None] * v1[None, :]
        out = xc - proj
        rem_scale = float(np.max(np.abs(out)))
        if rem_scale <= max(1e-12 * scale, _DEGENERATE_ABS_TOL):
            raise ValueError(
                "Degenerate rank-1 embeddings: abtt_r1 removed all variance."
            )

    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"Preprocessing ({method!r}) produced non-finite values.")

    return _apply_zero_row_policy(
        out,
        x,
        zero_row_policy=zero_row_policy,
        method=method,
    )


def compute_effective_rank(embeddings: np.ndarray) -> float:
    """Compute Roy-Vetterli spectral entropy effective rank of centered embeddings.

    Returns a finite float ``>= 1.0`` computed as ``exp(-sum(p_i log p_i))`` where
    ``p_i = sigma_i / sum_j sigma_j`` over positive singular values of the
    column-centered, scale-normalized matrix. Constant matrices return ``1.0``.
    """
    x = _validate_2d_embeddings(embeddings, "embeddings")
    xc = x - np.mean(x, axis=0, keepdims=True)
    scale = float(np.max(np.abs(xc)))
    if not math.isfinite(scale) or scale <= _DEGENERATE_ABS_TOL:
        return 1.0

    singular_values = np.linalg.svd(xc / scale, full_matrices=False, compute_uv=False)
    if singular_values.size == 0 or not bool(np.all(np.isfinite(singular_values))):
        return 1.0
    s0 = float(singular_values[0])
    if s0 <= _DEGENERATE_ABS_TOL:
        return 1.0

    s_pos = singular_values[singular_values > 1e-12 * s0]
    if s_pos.size <= 1:
        return 1.0

    probs = s_pos / float(np.sum(s_pos))
    entropy = -float(np.sum(probs * np.log(probs)))
    erank = math.exp(entropy)
    if not math.isfinite(erank):
        raise ValueError("Effective rank computation produced a non-finite value.")
    return float(max(1.0, erank))
