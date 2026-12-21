"""Non-leaking 3-modality observation renderers for ModularArithWorld.

All views encode ONLY the input pair ``(a, b)`` and NEVER include the target
residue ``c`` or trigonometric/Fourier circle hints ``(cos, sin)``.
This module uses ONLY the Python standard library and ``numpy``.
"""

from __future__ import annotations

import numpy as np

from ghost.worlds.modular.algebra import validate_prime_modulus


def binary_bit_width(p: int) -> int:
    """Return bit width ``B = ceil(log2(p)) = (p - 1).bit_length()`` for prime ``p``."""
    p_val = validate_prime_modulus(p)
    return int(p_val - 1).bit_length()


def _validate_1d_operands(
    a: np.ndarray,
    b: np.ndarray,
    p: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    p_val = validate_prime_modulus(p)
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    if a_arr.ndim != 1 or b_arr.ndim != 1:
        raise ValueError(
            f"a and b must be 1-dimensional arrays (got ndim={a_arr.ndim}, {b_arr.ndim})."
        )
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"a and b must have identical shape (got {a_arr.shape} vs {b_arr.shape}).")
    if np.issubdtype(a_arr.dtype, np.bool_) or not np.issubdtype(a_arr.dtype, np.integer):
        raise ValueError(f"a must have integer dtype (got {a_arr.dtype}).")
    if np.issubdtype(b_arr.dtype, np.bool_) or not np.issubdtype(b_arr.dtype, np.integer):
        raise ValueError(f"b must have integer dtype (got {b_arr.dtype}).")

    a_int = a_arr.astype(np.int64, copy=False)
    b_int = b_arr.astype(np.int64, copy=False)
    if a_int.size > 0:
        if bool(np.any(a_int < 0)) or bool(np.any(a_int >= p_val)):
            raise ValueError(f"a values must be in [0, {p_val}).")
        if bool(np.any(b_int < 0)) or bool(np.any(b_int >= p_val)):
            raise ValueError(f"b values must be in [0, {p_val}).")
    return a_int, b_int, p_val


def render_token_view(a: np.ndarray, b: np.ndarray, p: int) -> np.ndarray:
    """Render token ID view of shape ``(N, 2)``, ``dtype=int64``, values ``[a, b]``."""
    a_int, b_int, _ = _validate_1d_operands(a, b, p)
    return np.stack([a_int, b_int], axis=1).astype(np.int64, copy=False)


def render_onehot_view(a: np.ndarray, b: np.ndarray, p: int) -> np.ndarray:
    """Render concatenated one-hot view ``[one_hot(a), one_hot(b)]``.

    Returns an array of shape ``(N, 2 * p)``, ``dtype=float32``, where each row
    sums strictly to ``2.0``.
    """
    a_int, b_int, p_val = _validate_1d_operands(a, b, p)
    n = int(a_int.shape[0])
    out = np.zeros((n, 2 * p_val), dtype=np.float32)
    if n > 0:
        rows = np.arange(n, dtype=np.int64)
        out[rows, a_int] = 1.0
        out[rows, p_val + b_int] = 1.0
    return out


def render_binary_view(a: np.ndarray, b: np.ndarray, p: int) -> np.ndarray:
    """Render MSB-first binary bit representation ``[bits(a), bits(b)]``.

    Uses bit width ``B = (p - 1).bit_length()`` and returns an array of shape
    ``(N, 2 * B)``, ``dtype=float32`` with entries in ``{0.0, 1.0}``.
    """
    a_int, b_int, p_val = _validate_1d_operands(a, b, p)
    bit_width = binary_bit_width(p_val)
    shifts = np.arange(bit_width - 1, -1, -1, dtype=np.int64)
    bits_a = ((a_int[:, None] >> shifts[None, :]) & 1).astype(np.float32)
    bits_b = ((b_int[:, None] >> shifts[None, :]) & 1).astype(np.float32)
    return np.concatenate([bits_a, bits_b], axis=1).astype(np.float32, copy=False)


def decode_binary_view(data: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Invert ``render_binary_view`` back into integer residue arrays ``(a, b)``."""
    p_val = validate_prime_modulus(p)
    bit_width = binary_bit_width(p_val)
    arr = np.asarray(data)
    if arr.ndim != 2 or arr.shape[1] != 2 * bit_width:
        raise ValueError(
            f"data must have shape (N, {2 * bit_width}), got {arr.shape}."
        )
    if np.issubdtype(arr.dtype, np.bool_) or not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise ValueError(f"data must have numeric dtype (got {arr.dtype}).")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("data must contain only finite values.")
    if not bool(np.all((arr == 0) | (arr == 1))):
        raise ValueError("data entries must be strictly 0 or 1.")

    bits_int = arr.astype(np.int64, copy=False)
    bit_weights = (1 << np.arange(bit_width - 1, -1, -1, dtype=np.int64))
    a = (bits_int[:, :bit_width] @ bit_weights).astype(np.int64, copy=False)
    b = (bits_int[:, bit_width:] @ bit_weights).astype(np.int64, copy=False)
    if a.size > 0:
        if bool(np.any(a < 0)) or bool(np.any(a >= p_val)):
            raise ValueError(f"Decoded a values exceed valid range [0, {p_val}).")
        if bool(np.any(b < 0)) or bool(np.any(b >= p_val)):
            raise ValueError(f"Decoded b values exceed valid range [0, {p_val}).")
    return a, b
