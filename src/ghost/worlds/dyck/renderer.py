"""Non-leaking pure-syntactic observation renderers for ``DyckWorld``.

All views are computed strictly from the raw token sequence ``tokens`` ``(N, L)``
and vocabulary metadata (``n_types``, ``max_k``). Parsed stacks, depths, running
balances, parities, and state distance matrices are NEVER accessed here.

Strictly uses ONLY Python standard library and ``numpy``.
"""

from __future__ import annotations

import numpy as np

from ghost.worlds.dyck.automaton import PAD_TOKEN

_PAIR_DIST_DECAY: float = 4.0


def _validate_tokens_and_dims(
    tokens: np.ndarray,
    *,
    n_types: int,
    max_k: int,
) -> tuple[np.ndarray, int, int]:
    arr = np.asarray(tokens, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"tokens must be a non-empty 2D array (N, L), got shape {arr.shape}.")
    if isinstance(max_k, bool) or not isinstance(max_k, (int, np.integer)) or int(max_k) < 2:
        raise ValueError(f"max_k must be an integer >= 2 (got {max_k!r}).")
    if isinstance(n_types, bool) or not isinstance(n_types, (int, np.integer)):
        raise ValueError(f"n_types must be an integer (got {n_types!r}).")
    mk = int(max_k)
    nt = int(n_types)
    if nt < 1 or nt > mk:
        raise ValueError(f"n_types ({nt}) must be in [1, max_k={mk}].")
    max_tok = 2 * nt
    if bool(np.any(arr < 0)) or bool(np.any(arr > max_tok)):
        raise ValueError(f"tokens values must be in [0, {max_tok}].")
    return arr, nt, mk


def render_tokens_view(
    tokens: np.ndarray,
    *,
    n_types: int,
    max_k: int = 4,
) -> np.ndarray:
    """Return raw integer token array ``(N, L)`` ``int64`` (unified range ``0..2*max_k``)."""
    arr, _, _ = _validate_tokens_and_dims(tokens, n_types=n_types, max_k=max_k)
    return np.array(arr, dtype=np.int64, copy=True, order="C")


def render_onehot_seq_view(
    tokens: np.ndarray,
    *,
    n_types: int,
    max_k: int = 4,
) -> np.ndarray:
    """Return unified one-hot sequence view ``(N, L, 2 * max_k + 1)`` ``float32``."""
    arr, _, mk = _validate_tokens_and_dims(tokens, n_types=n_types, max_k=max_k)
    n, seq_len = arr.shape
    vocab_size = 2 * mk + 1
    out = np.zeros((n, seq_len, vocab_size), dtype=np.float32)
    n_idx = np.arange(n)[:, None]
    t_idx = np.arange(seq_len)[None, :]
    out[n_idx, t_idx, arr] = 1.0
    return out


def render_pair_grid_view(
    tokens: np.ndarray,
    *,
    n_types: int,
    max_k: int = 4,
) -> np.ndarray:
    """Return purely syntactic pairwise grid view ``(N, 2 * max_k + 2, L, L)`` ``float32``.

    Channel layout (unified across regimes for ``max_k=4`` -> 10 channels):
    - ``0..max_k-1``: ``1[x_i == OPEN_c and j >= i]`` (rightward open-bracket span)
    - ``max_k..2*max_k-1``: ``1[x_i == CLOSE_c and j <= i]`` (leftward close-bracket span)
    - ``2*max_k``: ``sum_c 1[x_i == OPEN_c and x_j == CLOSE_c and i < j]`` (candidate pair mask)
    - ``2*max_k+1``: ``exp(-|i - j| / 4.0) * 1[x_i != 0 and x_j != 0]`` (relative distance decay)
    """
    arr, nt, mk = _validate_tokens_and_dims(tokens, n_types=n_types, max_k=max_k)
    n, seq_len = arr.shape
    n_channels = 2 * mk + 2
    out = np.zeros((n, n_channels, seq_len, seq_len), dtype=np.float32)

    idx = np.arange(seq_len)
    upper_tri = (idx[None, :] >= idx[:, None]).astype(np.float32)  # j >= i
    lower_tri = (idx[None, :] <= idx[:, None]).astype(np.float32)  # j <= i
    strict_upper = (idx[None, :] > idx[:, None]).astype(np.float32)  # i < j
    dist_kernel = np.exp(-np.abs(idx[:, None] - idx[None, :]).astype(np.float32) / _PAIR_DIST_DECAY)

    pair_compat = np.zeros((n, seq_len, seq_len), dtype=np.float32)
    for c in range(1, nt + 1):
        open_tok = c
        close_tok = nt + c
        is_open = (arr == open_tok).astype(np.float32)  # (N, L)
        is_close = (arr == close_tok).astype(np.float32)  # (N, L)
        out[:, c - 1, :, :] = is_open[:, :, None] * upper_tri[None, :, :]
        out[:, mk + c - 1, :, :] = is_close[:, :, None] * lower_tri[None, :, :]
        pair_compat += (is_open[:, :, None] * is_close[:, None, :]) * strict_upper[None, :, :]

    out[:, 2 * mk, :, :] = pair_compat
    non_pad = (arr != PAD_TOKEN).astype(np.float32)
    non_pad_pair = non_pad[:, :, None] * non_pad[:, None, :]
    out[:, 2 * mk + 1, :, :] = non_pad_pair * dist_kernel[None, :, :]
    return out


def render_flat_onehot_view(
    tokens: np.ndarray,
    *,
    n_types: int,
    max_k: int = 4,
) -> np.ndarray:
    """Return flattened one-hot sequence view ``(N, L * (2 * max_k + 1))`` ``float32``."""
    onehot = render_onehot_seq_view(tokens, n_types=n_types, max_k=max_k)
    return np.ascontiguousarray(onehot.reshape(onehot.shape[0], -1), dtype=np.float32)
