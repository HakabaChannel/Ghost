"""Non-leaking pure-syntactic observation renderers for ``FiniteGroupWorld``.

All views are computed strictly from raw generator token IDs ``tokens`` ``(N, L)``
and ``max_vocab``. Group multiplication tables, intermediate states, final group
elements, and Cayley distance matrices are NEVER accessed here.

Strictly uses ONLY Python standard library and ``numpy``.
"""

from __future__ import annotations

import numpy as np

from ghost.worlds.group.algebra import DEFAULT_MAX_VOCAB, PAD_TOKEN

_PAIR_DIST_DECAY: float = 4.0


def _validate_tokens_and_vocab(
    tokens: np.ndarray,
    *,
    max_vocab: int,
) -> tuple[np.ndarray, int]:
    arr = np.asarray(tokens)
    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"tokens must have integer dtype (got {arr.dtype}).")
    arr_i64 = np.asarray(arr, dtype=np.int64)
    if arr_i64.ndim != 2 or arr_i64.shape[0] < 1 or arr_i64.shape[1] < 1:
        raise ValueError(
            f"tokens must be a non-empty 2D array (N, L), got shape {arr_i64.shape}."
        )
    if isinstance(max_vocab, bool) or not isinstance(max_vocab, (int, np.integer)):
        raise ValueError(f"max_vocab must be an integer >= 3 (got {max_vocab!r}).")
    mv = int(max_vocab)
    if mv < 3:
        raise ValueError(f"max_vocab must be >= 3 (got {mv}).")
    if bool(np.any(arr_i64 < 0)) or bool(np.any(arr_i64 >= mv)):
        raise ValueError(
            f"tokens values must be in [0, {mv}), got min={int(arr_i64.min())}, max={int(arr_i64.max())}."
        )
    return arr_i64, mv


def render_tokens_view(
    tokens: np.ndarray,
    *,
    max_vocab: int = DEFAULT_MAX_VOCAB,
) -> np.ndarray:
    """Return raw integer generator token array ``(N, L)`` ``int64``."""
    arr, _ = _validate_tokens_and_vocab(tokens, max_vocab=max_vocab)
    return np.array(arr, dtype=np.int64, copy=True, order="C")


def render_onehot_seq_view(
    tokens: np.ndarray,
    *,
    max_vocab: int = DEFAULT_MAX_VOCAB,
) -> np.ndarray:
    """Return unified one-hot sequence view ``(N, L, max_vocab)`` ``float32``."""
    arr, mv = _validate_tokens_and_vocab(tokens, max_vocab=max_vocab)
    n, seq_len = arr.shape
    out = np.zeros((n, seq_len, mv), dtype=np.float32)
    n_idx = np.arange(n)[:, None]
    t_idx = np.arange(seq_len)[None, :]
    out[n_idx, t_idx, arr] = 1.0
    return out


def render_pair_grid_view(
    tokens: np.ndarray,
    *,
    max_vocab: int = DEFAULT_MAX_VOCAB,
) -> np.ndarray:
    """Return purely syntactic pairwise grid view ``(N, max_vocab + 3, L, L)`` ``float32``.

    Channel layout (strictly input-only; zero group multiplication or state leak):
    - ``0..max_vocab-1``: ``1[x_i == v and j >= i]`` (rightward generator span)
    - ``max_vocab``: ``1[x_i == x_j and x_i != 0 and x_j != 0]`` (same-generator pair)
    - ``max_vocab+1``: ``1[x_i != 0 and x_j != 0 and i < j]`` (strict causal order mask)
    - ``max_vocab+2``: ``exp(-|i - j| / 4.0) * 1[x_i != 0 and x_j != 0]`` (distance decay)
    """
    arr, mv = _validate_tokens_and_vocab(tokens, max_vocab=max_vocab)
    n, seq_len = arr.shape
    n_channels = mv + 3
    out = np.zeros((n, n_channels, seq_len, seq_len), dtype=np.float32)

    idx = np.arange(seq_len)
    upper_tri = (idx[None, :] >= idx[:, None]).astype(np.float32)  # j >= i
    strict_upper = (idx[None, :] > idx[:, None]).astype(np.float32)  # i < j
    dist_kernel = np.exp(
        -np.abs(idx[:, None] - idx[None, :]).astype(np.float32) / _PAIR_DIST_DECAY
    )

    non_pad = (arr != PAD_TOKEN).astype(np.float32)
    non_pad_pair = non_pad[:, :, None] * non_pad[:, None, :]

    for v in range(mv):
        is_v = (arr == v).astype(np.float32)
        out[:, v, :, :] = is_v[:, :, None] * upper_tri[None, :, :]

    same_tok = (arr[:, :, None] == arr[:, None, :]).astype(np.float32)
    out[:, mv, :, :] = same_tok * non_pad_pair
    out[:, mv + 1, :, :] = non_pad_pair * strict_upper[None, :, :]
    out[:, mv + 2, :, :] = non_pad_pair * dist_kernel[None, :, :]
    return out


def render_flat_onehot_view(
    tokens: np.ndarray,
    *,
    max_vocab: int = DEFAULT_MAX_VOCAB,
) -> np.ndarray:
    """Return flattened one-hot sequence view ``(N, L * max_vocab)`` ``float32``."""
    onehot = render_onehot_seq_view(tokens, max_vocab=max_vocab)
    return np.ascontiguousarray(onehot.reshape(onehot.shape[0], -1), dtype=np.float32)
