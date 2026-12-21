"""Finite cyclic group arithmetic, cyclic metrics, and deterministic k-NN core.

This module uses ONLY the Python standard library and ``numpy``. Third-party ML
or scientific frameworks (``torch``, ``jax``, ``tensorflow``, ``sklearn``,
``scipy``) are strictly forbidden here.
"""

from __future__ import annotations

import numpy as np

SUPPORTED_OPERATIONS = frozenset({"add", "mul"})


def is_prime(p: int) -> bool:
    """Return ``True`` iff ``p`` is a prime integer (booleans are rejected)."""
    if isinstance(p, bool) or not isinstance(p, (int, np.integer)):
        return False
    n = int(p)
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def validate_prime_modulus(p: object) -> int:
    """Validate that ``p`` is a prime integer >= 5 (rejecting ``bool``)."""
    if isinstance(p, bool) or not isinstance(p, (int, np.integer)):
        raise ValueError(f"p must be a prime integer >= 5 (got {p!r}).")
    p_val = int(p)
    if p_val < 5 or not is_prime(p_val):
        raise ValueError(f"p must be a prime integer >= 5 (got {p_val}).")
    return p_val


def validate_operation(operation: object) -> str:
    """Validate that ``operation`` is one of ``SUPPORTED_OPERATIONS``."""
    if not isinstance(operation, str) or operation not in SUPPORTED_OPERATIONS:
        raise ValueError(
            f"Unsupported operation {operation!r}. "
            f"Supported operations are: {sorted(SUPPORTED_OPERATIONS)}."
        )
    return operation


def _validate_residue_pair(
    a: np.ndarray | int,
    b: np.ndarray | int,
    p: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate integer residue arrays ``a`` and ``b`` in ``[0, p)``."""
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    if np.issubdtype(a_arr.dtype, np.bool_) or not np.issubdtype(a_arr.dtype, np.integer):
        raise ValueError(f"a must contain integer values (got dtype={a_arr.dtype}).")
    if np.issubdtype(b_arr.dtype, np.bool_) or not np.issubdtype(b_arr.dtype, np.integer):
        raise ValueError(f"b must contain integer values (got dtype={b_arr.dtype}).")
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"a and b must have identical shape (got {a_arr.shape} vs {b_arr.shape}).")

    a_int = a_arr.astype(np.int64, copy=False)
    b_int = b_arr.astype(np.int64, copy=False)
    if a_int.size > 0:
        if bool(np.any(a_int < 0)) or bool(np.any(a_int >= p)):
            raise ValueError(f"a values must be in [0, {p}).")
        if bool(np.any(b_int < 0)) or bool(np.any(b_int >= p)):
            raise ValueError(f"b values must be in [0, {p}).")
    return a_int, b_int


def compute_modular_target(
    a: np.ndarray | int,
    b: np.ndarray | int,
    p: int,
    operation: str = "add",
) -> np.ndarray:
    """Evaluate modular arithmetic target ``c = f(a, b) mod p``.

    Parameters
    ----------
    a, b:
        Integer operands in ``[0, p)`` with identical shape.
    p:
        Prime modulus ``p >= 5``.
    operation:
        - ``"add"``: ``(a + b) % p`` on the additive cyclic group ``Z_p``.
        - ``"mul"``: ``(a * b) % p``.

    Notes
    -----
    For ``operation="mul"``, the intrinsic group topology of the multiplicative
    group ``Z_p^*`` is NOT the direct residue circle on ``c`` itself, but rather
    the discrete-logarithm circle ``log_g(c) mod (p - 1)`` with respect to a
    primitive root ``g``. Furthermore, all ``2p - 1`` pairs with ``a == 0`` or
    ``b == 0`` collapse onto ``c == 0``. Future extensions may introduce a
    dedicated discrete-logarithm chart for multiplicative group analysis.
    """
    p_val = validate_prime_modulus(p)
    op = validate_operation(operation)
    a_int, b_int = _validate_residue_pair(a, b, p_val)

    if op == "add":
        return np.asarray((a_int + b_int) % p_val, dtype=np.int64)
    return np.asarray((a_int * b_int) % p_val, dtype=np.int64)


def encode_pair_ids(
    a: np.ndarray | int,
    b: np.ndarray | int,
    p: int,
) -> np.ndarray:
    """Encode residue pairs ``(a, b)`` into canonical anchor IDs ``a * p + b``."""
    p_val = validate_prime_modulus(p)
    a_int, b_int = _validate_residue_pair(a, b, p_val)
    return np.asarray(a_int * p_val + b_int, dtype=np.int64)


def decode_pair_ids(
    anchor_ids: np.ndarray,
    p: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode canonical anchor IDs in ``[0, p^2)`` into ``(a, b)`` residue arrays.

    Satisfies the exact round-trip identity ``a = anchor_id // p``,
    ``b = anchor_id % p``, and ``a * p + b == anchor_id``.
    """
    p_val = validate_prime_modulus(p)
    ids = np.asarray(anchor_ids)
    if ids.ndim != 1:
        raise ValueError(f"anchor_ids must be 1-dimensional (got ndim={ids.ndim}).")
    if np.issubdtype(ids.dtype, np.bool_) or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError(f"anchor_ids must have integer dtype (got {ids.dtype}).")

    ids_int = ids.astype(np.int64, copy=False)
    max_id = p_val * p_val
    if ids_int.size > 0 and (bool(np.any(ids_int < 0)) or bool(np.any(ids_int >= max_id))):
        raise ValueError(f"anchor_ids must be in [0, {max_id}).")

    a = (ids_int // p_val).astype(np.int64, copy=False)
    b = (ids_int % p_val).astype(np.int64, copy=False)
    return a, b


def cyclic_distance_1d(
    u: np.ndarray | int,
    v: np.ndarray | int,
    p: int,
) -> np.ndarray:
    """Compute cyclic distance ``min(|u - v|, p - |u - v|)`` on ``Z_p``."""
    p_val = validate_prime_modulus(p)
    u_arr = np.asarray(u)
    v_arr = np.asarray(v)
    if np.issubdtype(u_arr.dtype, np.bool_) or not np.issubdtype(u_arr.dtype, np.integer):
        raise ValueError(f"u must have integer dtype (got {u_arr.dtype}).")
    if np.issubdtype(v_arr.dtype, np.bool_) or not np.issubdtype(v_arr.dtype, np.integer):
        raise ValueError(f"v must have integer dtype (got {v_arr.dtype}).")

    u_int = u_arr.astype(np.int64, copy=False)
    v_int = v_arr.astype(np.int64, copy=False)
    if u_int.size > 0 and (bool(np.any(u_int < 0)) or bool(np.any(u_int >= p_val))):
        raise ValueError(f"u values must be in [0, {p_val}).")
    if v_int.size > 0 and (bool(np.any(v_int < 0)) or bool(np.any(v_int >= p_val))):
        raise ValueError(f"v values must be in [0, {p_val}).")

    diff = np.abs(u_int - v_int)
    dist = np.minimum(diff, p_val - diff)
    return np.asarray(dist, dtype=np.float64)


def torus_distance_matrix(
    a: np.ndarray,
    b: np.ndarray,
    p: int,
) -> np.ndarray:
    """Compute symmetric ``(N, N)`` cyclic product-torus distance matrix on ``T^2``.

    ``D[i, j] = sqrt(d_S1(a_i, a_j)^2 + d_S1(b_i, b_j)^2)`` with zero diagonal.
    """
    p_val = validate_prime_modulus(p)
    a_int, b_int = _validate_residue_pair(a, b, p_val)
    if a_int.ndim != 1:
        raise ValueError(f"a and b must be 1-dimensional (got ndim={a_int.ndim}).")

    da = cyclic_distance_1d(a_int[:, None], a_int[None, :], p_val)
    db = cyclic_distance_1d(b_int[:, None], b_int[None, :], p_val)
    dist = np.hypot(da, db).astype(np.float64, copy=False)
    np.fill_diagonal(dist, 0.0)
    return dist


def target_circle_distance_matrix(
    a: np.ndarray,
    b: np.ndarray,
    p: int,
    operation: str = "add",
) -> np.ndarray:
    """Compute symmetric ``(N, N)`` cyclic distance matrix on target residue ``c``.

    ``D[i, j] = d_S1(c_i, c_j)`` where ``c = f(a, b) mod p``, with zero diagonal.
    """
    p_val = validate_prime_modulus(p)
    op = validate_operation(operation)
    a_int, b_int = _validate_residue_pair(a, b, p_val)
    if a_int.ndim != 1:
        raise ValueError(f"a and b must be 1-dimensional (got ndim={a_int.ndim}).")

    c = compute_modular_target(a_int, b_int, p_val, operation=op)
    dist = cyclic_distance_1d(c[:, None], c[None, :], p_val)
    np.fill_diagonal(dist, 0.0)
    return dist


def build_modular_knn(
    primary_dist: np.ndarray,
    tiebreak_dist: np.ndarray | None,
    p: int,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic k-NN indices and Gaussian kernel weights.

    Parameters
    ----------
    primary_dist:
        Symmetric ``(N, N)`` non-negative finite distance matrix.
    tiebreak_dist:
        Optional ``(N, N)`` non-negative finite tie-breaking distance matrix
        (typically ``torus_distance_matrix``). Combined as
        ``primary_dist + eps * tiebreak_dist`` with ``eps = 1e-4 / max(p, 1)``,
        guaranteeing that tie-breaking never inverts any unit step ``1.0`` of
        the discrete primary cyclic distance. Exact ties are further broken in
        ascending column-index order via ``np.argsort(..., kind="mergesort")``.
    p:
        Prime modulus ``p >= 5``.
    k:
        Number of nearest neighbors satisfying ``1 <= k < N``.

    Returns
    -------
    neighbors:
        ``(N, k)`` ``int64`` neighbor index matrix (no self-loops, no duplicates).
    weights:
        ``(N, k)`` ``float64`` Gaussian kernel weights
        ``exp(-d^2 / (2 * sigma^2))`` where ``d`` is the primary distance and
        ``sigma`` is the median of strictly positive k-NN primary distances.
        In degenerate cases where all k-NN primary distances are ``0.0``,
        falls back cleanly to ``1.0`` without division by zero.
    """
    p_val = validate_prime_modulus(p)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be a positive integer.")
    k_val = int(k)

    prim = np.asarray(primary_dist, dtype=np.float64)
    if prim.ndim != 2 or prim.shape[0] != prim.shape[1]:
        raise ValueError(f"primary_dist must be a square 2D matrix (got shape={prim.shape}).")
    n_points = int(prim.shape[0])
    if k_val <= 0 or k_val >= n_points:
        raise ValueError(f"k ({k_val}) must satisfy 1 <= k < N ({n_points}).")
    if not bool(np.all(np.isfinite(prim))) or bool(np.any(prim < 0.0)):
        raise ValueError("primary_dist must be finite and non-negative.")

    if tiebreak_dist is not None:
        tb = np.asarray(tiebreak_dist, dtype=np.float64)
        if tb.shape != prim.shape:
            raise ValueError(
                f"tiebreak_dist shape {tb.shape} must match primary_dist shape {prim.shape}."
            )
        if not bool(np.all(np.isfinite(tb))) or bool(np.any(tb < 0.0)):
            raise ValueError("tiebreak_dist must be finite and non-negative.")
        eps = 1e-4 / max(p_val, 1)
        sort_key = prim + eps * tb
    else:
        sort_key = prim.copy()

    np.fill_diagonal(sort_key, np.inf)

    # Stable mergesort guarantees deterministic ascending column-index tie-breaking.
    order = np.argsort(sort_key, axis=1, kind="mergesort")
    neighbors = order[:, :k_val].astype(np.int64, copy=True)
    knn_primary = np.take_along_axis(prim, neighbors, axis=1)

    nonzero = knn_primary[knn_primary > 0.0]
    if nonzero.size == 0:
        weights = np.ones_like(knn_primary, dtype=np.float64)
    else:
        sigma = float(np.median(nonzero))
        weights = np.exp(-(knn_primary * knn_primary) / (2.0 * sigma * sigma))

    return neighbors, weights.astype(np.float64, copy=False)
