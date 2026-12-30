"""Action-typed cellular sheaf contracts, pure-NumPy builders, and causal null controls.

This module implements Phase G-0 core sheaf primitives for Project Ghost:
- ``ActionTypedGhostSheaf``: immutable frozen contract supporting scalar/identity,
  Gauge-RoPE paired 2D rotations, Householder reflection products, and general
  orthogonal action transport.
- Pure-NumPy gauge-invariant spectral & Forman-Ricci feature extraction (zero raw
  eigenvector sign-flip ambiguity).
- ``lift_ghost_graph_to_sheaf``: lifts an existing ``GhostGraph`` without mutating it.
- ``build_action_typed_transition_sheaf``: closed-form, teacher-free Procrustes /
  Householder sheaf builder from unlabeled state-action transitions.
- ``make_rewired_null_sheaf`` & ``make_swapped_null_sheaf``: symmetric causal controls.

INV-1 Strict Layer Isolation:
This module MUST remain strictly independent of ``ghost.worlds``, ``ghost.bodies``,
``ghost.eval``, ``ghost.viz``, ``ghost.genesis``, ``ghost.runtime``, ``pickle``,
and third-party ML/SciPy frameworks. Only Python stdlib, ``numpy``, and
``ghost.core`` are permitted here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ghost.core.types import (
    GhostGraph,
    _freeze_array,
    _freeze_mapping,
    _validate_anchor_ids,
    _validate_non_empty_str,
    _validate_numeric_array,
    _validate_positive_int,
)

VALID_TRANSPORT_KINDS: tuple[str, ...] = (
    "identity",
    "gauge_rope",
    "householder",
    "orthogonal",
)
VALID_REWIRE_MODES: tuple[str, ...] = ("degree_preserving", "erdos_renyi")
ORTHOGONAL_MAX_TOL: float = 1e-3
HOUSEHOLDER_UNIT_TOL: float = 1e-3
HOUSEHOLDER_ZERO_TOL: float = 1e-12
HOUSEHOLDER_RECON_TOL: float = 1e-3


# ---------------------------------------------------------------------------
# Internal validation & linear algebra helpers (pure NumPy, zero bare assert)
# ---------------------------------------------------------------------------


def _validate_int_scalar(value: Any, field_name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{field_name} must be an integer.")
    ival = int(value)
    if min_value is not None and ival < min_value:
        raise ValueError(f"{field_name} must be >= {min_value} (got {ival}).")
    return ival


def _validate_transport_kind(transport_kind: Any, stalk_dim: int) -> str:
    kind = _validate_non_empty_str(transport_kind, "transport_kind")
    if kind not in VALID_TRANSPORT_KINDS:
        raise ValueError(
            f"transport_kind must be one of {VALID_TRANSPORT_KINDS} (got {kind!r})."
        )
    if kind == "gauge_rope" and stalk_dim % 2 != 0:
        raise ValueError(
            f"stalk_dim must be even when transport_kind == 'gauge_rope' (got {stalk_dim})."
        )
    return kind


def _validate_action_labels(action_labels: Any, *, require_tuple: bool = True) -> tuple[str, ...]:
    if require_tuple:
        if not isinstance(action_labels, tuple) or len(action_labels) == 0:
            raise ValueError("action_labels must be a non-empty tuple of strings.")
        raw_items: Sequence[Any] = action_labels
    else:
        if isinstance(action_labels, (str, bytes)) or not isinstance(action_labels, Sequence):
            raise ValueError("action_labels must be a non-empty sequence of strings.")
        if len(action_labels) == 0:
            raise ValueError("action_labels must not be empty.")
        raw_items = action_labels

    validated = tuple(
        _validate_non_empty_str(lbl, f"action_labels[{idx}]")
        for idx, lbl in enumerate(raw_items)
    )
    if len(set(validated)) != len(validated):
        raise ValueError("action_labels must not contain duplicate entries.")
    return validated


def reconstruct_householder_transforms(householder_vectors: np.ndarray) -> np.ndarray:
    """Reconstruct orthogonal matrices ``Q_a = H_{K-1} ... H_1 H_0`` from reflectors.

    Applying reflectors in index order ``k = 0, ..., K-1`` to a vector ``x`` via
    ``x <- x - 2 (v_k . x) v_k`` yields ``Q_a x``. Zero vectors act as identity.
    """
    vecs = _validate_numeric_array(householder_vectors, "householder_vectors")
    if vecs.ndim != 3:
        raise ValueError(
            f"householder_vectors must have shape (A, K_ref, stalk_dim), got {vecs.shape}."
        )
    n_actions, n_ref, dim = vecs.shape
    if n_actions < 1 or n_ref < 1 or dim < 2:
        raise ValueError(
            f"Invalid householder_vectors shape {vecs.shape}; expected A>=1, K_ref>=1, dim>=2."
        )
    vecs_f64 = np.asarray(vecs, dtype=np.float64)
    transforms = np.broadcast_to(np.eye(dim, dtype=np.float64), (n_actions, dim, dim)).copy()

    for k in range(n_ref):
        v = vecs_f64[:, k, :]  # (A, d)
        norms = np.linalg.norm(v, axis=1)  # (A,)
        active = norms > HOUSEHOLDER_ZERO_TOL
        if not bool(np.any(active)):
            continue
        v_act = v[active] / norms[active, None]  # unit vectors (A_act, d)
        q_act = transforms[active]  # (A_act, d, d)
        # H_k @ Q = Q - 2 v (v^T Q)
        vt_q = np.einsum("ai,aij->aj", v_act, q_act)
        transforms[active] = q_act - 2.0 * np.einsum("ai,aj->aij", v_act, vt_q)

    return transforms


def factorize_orthogonal_householder(
    q_matrix: np.ndarray,
    n_householder: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Factorize an orthogonal matrix ``Q`` into ``K = min(n_householder, d)`` reflectors.

    Uses cancellation-free column-by-column Householder elimination:
        ``P_{K-1} ... P_1 P_0 Q = R_K``
    so that the reconstructed product
        ``Q_hat = P_0 P_1 ... P_{K-1} = H_{K-1} ... H_1 H_0``
    matches ``Q`` exactly on the first ``K`` columns (and matches ``Q`` globally
    to machine precision whenever ``K == d``).

    Returns ``(vectors, q_reconstructed)`` where ``vectors`` has shape ``(K, d)``
    with unit or zero rows, and ``q_reconstructed`` has shape ``(d, d)``.
    """
    q = np.asarray(q_matrix, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] != q.shape[1] or q.shape[0] < 2:
        raise ValueError(f"q_matrix must be square (d, d) with d >= 2, got {q.shape}.")
    d = q.shape[0]
    k_eff = min(_validate_positive_int(n_householder, "n_householder"), d)

    work = q.copy()
    elim_vectors = np.zeros((k_eff, d), dtype=np.float64)

    for j in range(k_eff):
        col = work[j:, j]
        tail_sq = float(np.dot(col[1:], col[1:])) if j + 1 < d else 0.0
        c0 = float(col[0])
        if tail_sq <= 1e-28 and abs(c0 - 1.0) <= 1e-13:
            # Column j is already +e_j; no reflection needed.
            continue

        w = col.copy()
        if c0 > 0.0:
            # Cancellation-free c0 - 1 = -(1 - c0^2) / (1 + c0) = -tail_sq / (1 + c0)
            w[0] = -tail_sq / (1.0 + c0)
        else:
            w[0] = c0 - 1.0

        w_norm = float(np.linalg.norm(w))
        if w_norm <= HOUSEHOLDER_ZERO_TOL:
            continue

        u = np.zeros(d, dtype=np.float64)
        u[j:] = w / w_norm
        elim_vectors[j] = u

        # Apply P_j = I - 2 u u^T from the left to work[j:, j:]
        u_sub = u[j:]
        proj = u_sub @ work[j:, j:]
        work[j:, j:] -= 2.0 * np.outer(u_sub, proj)

    # Reverse order so applying k=0..k_eff-1 yields P_0 P_1 ... P_{k_eff-1}
    ordered_vectors = elim_vectors[::-1].copy()
    q_recon = reconstruct_householder_transforms(ordered_vectors[None, :, :])[0]
    return ordered_vectors, q_recon


def _sample_haar_orthogonal(rng: np.random.Generator, dim: int) -> np.ndarray:
    """Sample a Haar-distributed orthogonal matrix in O(dim) via QR decomposition."""
    mat = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(mat)
    diag = np.diag(r)
    signs = np.where(diag < 0.0, -1.0, 1.0)
    return (q * signs[None, :]).astype(np.float64, copy=False)


def _deterministic_sign_fix_columns(mat: np.ndarray) -> np.ndarray:
    """Fix column signs deterministically so max-abs entry in each column is positive."""
    out = np.array(mat, dtype=np.float64, copy=True)
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] == 0:
        return out
    max_idx = np.argmax(np.abs(out), axis=0)
    cols = np.arange(out.shape[1])
    pivots = out[max_idx, cols]
    signs = np.where(pivots < 0.0, -1.0, 1.0)
    out *= signs[None, :]
    return out


def _minimal_rotation_procrustes(cross_cov: np.ndarray) -> np.ndarray:
    """Compute orthogonal ``Q`` maximizing ``tr(Q^T M)`` with closest-to-identity null completion."""
    d = cross_cov.shape[0]
    if float(np.max(np.abs(cross_cov))) <= 1e-15:
        return np.eye(d, dtype=np.float64)

    u, s, vt = np.linalg.svd(cross_cov, full_matrices=True)
    tol = max(1e-10 * float(s[0]), 1e-12)
    rank = int(np.sum(s > tol))
    if rank == 0:
        return np.eye(d, dtype=np.float64)
    if rank == d:
        return (u @ vt).astype(np.float64, copy=False)

    u_r = u[:, :rank]
    v_r = vt[:rank, :].T
    u_perp = u[:, rank:]
    v_perp = vt[rank:, :].T

    # Closest-to-identity orthogonal completion on the null complement
    c_null = u_perp.T @ v_perp
    uc, _, vct = np.linalg.svd(c_null, full_matrices=True)
    r_perp = uc @ vct
    q = (u_r @ v_r.T) + (u_perp @ r_perp @ v_perp.T)
    return q.astype(np.float64, copy=False)


def _compute_node_tau_from_features(node_features: np.ndarray) -> np.ndarray:
    """Map gauge-invariant log-degree & Forman-Ricci node features smoothly into [0.25, 4.0]."""
    log_deg = node_features[:, -2]
    ricci = node_features[:, -1]

    deg_centered = log_deg - float(np.mean(log_deg))
    deg_std = float(np.std(deg_centered))
    deg_z = deg_centered / (deg_std + 1e-6) if deg_std > 1e-12 else np.zeros_like(deg_centered)

    ric_centered = ricci - float(np.mean(ricci))
    ric_std = float(np.std(ric_centered))
    ric_z = ric_centered / (ric_std + 1e-6) if ric_std > 1e-12 else np.zeros_like(ric_centered)

    raw_score = 0.6 * np.tanh(0.5 * ric_z) - 0.4 * np.tanh(0.5 * deg_z)
    tau = np.exp(raw_score * math.log(4.0))
    return np.clip(tau, 0.25, 4.0).astype(np.float64, copy=False)


def _compute_pairwise_plane_angles(
    coords: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    n_planes: int,
    fallback_angles: np.ndarray | None = None,
) -> np.ndarray:
    """Compute strictly antisymmetric relative 2D angles ``theta(u -> v)`` across planes."""
    n_edges = int(edge_src.shape[0])
    dim = int(coords.shape[1])
    angles = np.zeros((n_edges, n_planes), dtype=np.float64)

    pairs: list[tuple[int, int]] = []
    if dim >= 2:
        # First use disjoint consecutive orthogonal planes (0,1), (2,3), ...
        for idx in range(0, dim - 1, 2):
            pairs.append((idx, idx + 1))
        # Then additional distinct off-block planes if more planes are needed
        if len(pairs) < n_planes:
            seen = set(pairs)
            for i in range(dim):
                for j in range(i + 1, dim):
                    if (i, j) not in seen:
                        pairs.append((i, j))
                        seen.add((i, j))
                        if len(pairs) >= n_planes:
                            break
                if len(pairs) >= n_planes:
                    break

    n_geom = min(len(pairs), n_planes)
    for p in range(n_geom):
        ax0, ax1 = pairs[p]
        u0 = coords[edge_src, ax0]
        u1 = coords[edge_src, ax1]
        v0 = coords[edge_dst, ax0]
        v1 = coords[edge_dst, ax1]
        norm_prod = np.hypot(u0, u1) * np.hypot(v0, v1)
        cross = u0 * v1 - u1 * v0
        dot = u0 * v0 + u1 * v1
        valid = norm_prod > 1e-12
        theta = np.zeros(n_edges, dtype=np.float64)
        theta[valid] = np.arctan2(cross[valid], dot[valid])
        angles[:, p] = theta

    if n_geom < n_planes and fallback_angles is not None:
        n_fb = fallback_angles.shape[1]
        for p in range(n_geom, n_planes):
            angles[:, p] = fallback_angles[:, (p - n_geom) % n_fb]

    return angles


# ---------------------------------------------------------------------------
# Frozen Core Contract: ActionTypedGhostSheaf
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionTypedGhostSheaf:
    """Frozen action-typed cellular sheaf over a canonical Ghost AnchorSet."""

    world_id: str
    anchor_ids: np.ndarray
    action_labels: tuple[str, ...]
    edge_src: np.ndarray
    edge_dst: np.ndarray
    edge_action: np.ndarray
    edge_weights: np.ndarray
    stalk_dim: int
    transport_kind: str
    action_transforms: np.ndarray
    edge_angles: np.ndarray | None = None
    householder_vectors: np.ndarray | None = None
    node_tau: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "world_id", _validate_non_empty_str(self.world_id, "world_id")
        )
        ids = _validate_anchor_ids(self.anchor_ids, "anchor_ids")
        object.__setattr__(self, "anchor_ids", ids)
        n_nodes = int(ids.shape[0])

        labels = _validate_action_labels(self.action_labels, require_tuple=True)
        object.__setattr__(self, "action_labels", labels)
        n_actions = len(labels)

        raw_src = _validate_numeric_array(self.edge_src, "edge_src", require_integer=True)
        if raw_src.ndim != 1 or raw_src.shape[0] < 1:
            raise ValueError(
                f"edge_src must be 1D with E >= 1 edges (got shape {raw_src.shape})."
            )
        if bool(np.any(raw_src < 0)) or bool(np.any(raw_src >= n_nodes)):
            raise ValueError(f"edge_src values must be in [0, {n_nodes}).")
        edge_src = _freeze_array(np.asarray(raw_src, dtype=np.int64))
        n_edges = int(edge_src.shape[0])
        object.__setattr__(self, "edge_src", edge_src)

        raw_dst = _validate_numeric_array(self.edge_dst, "edge_dst", require_integer=True)
        if raw_dst.shape != (n_edges,):
            raise ValueError(
                f"edge_dst must have shape ({n_edges},), got {raw_dst.shape}."
            )
        if bool(np.any(raw_dst < 0)) or bool(np.any(raw_dst >= n_nodes)):
            raise ValueError(f"edge_dst values must be in [0, {n_nodes}).")
        object.__setattr__(
            self, "edge_dst", _freeze_array(np.asarray(raw_dst, dtype=np.int64))
        )

        raw_act = _validate_numeric_array(
            self.edge_action, "edge_action", require_integer=True
        )
        if raw_act.shape != (n_edges,):
            raise ValueError(
                f"edge_action must have shape ({n_edges},), got {raw_act.shape}."
            )
        if bool(np.any(raw_act < 0)) or bool(np.any(raw_act >= n_actions)):
            raise ValueError(f"edge_action values must be in [0, {n_actions}).")
        object.__setattr__(
            self, "edge_action", _freeze_array(np.asarray(raw_act, dtype=np.int64))
        )

        raw_w = _validate_numeric_array(self.edge_weights, "edge_weights")
        if raw_w.shape != (n_edges,):
            raise ValueError(
                f"edge_weights must have shape ({n_edges},), got {raw_w.shape}."
            )
        w_f64 = np.asarray(raw_w, dtype=np.float64)
        if bool(np.any(w_f64 <= 0.0)):
            raise ValueError("edge_weights must be strictly positive (> 0).")
        object.__setattr__(self, "edge_weights", _freeze_array(w_f64))

        stalk_dim = _validate_int_scalar(self.stalk_dim, "stalk_dim", min_value=2)
        object.__setattr__(self, "stalk_dim", stalk_dim)

        kind = _validate_transport_kind(self.transport_kind, stalk_dim)
        object.__setattr__(self, "transport_kind", kind)

        raw_q = _validate_numeric_array(self.action_transforms, "action_transforms")
        expected_q_shape = (n_actions, stalk_dim, stalk_dim)
        if raw_q.shape != expected_q_shape:
            raise ValueError(
                f"action_transforms must have shape {expected_q_shape}, got {raw_q.shape}."
            )
        q_f64 = np.asarray(raw_q, dtype=np.float64)
        qt_q = np.matmul(np.swapaxes(q_f64, -1, -2), q_f64)
        ident = np.eye(stalk_dim, dtype=np.float64)
        ortho_err = float(np.max(np.abs(qt_q - ident[None, :, :])))
        if ortho_err > ORTHOGONAL_MAX_TOL:
            raise ValueError(
                f"action_transforms must be orthogonal (||Q^T Q - I||_max={ortho_err:.3e} > {ORTHOGONAL_MAX_TOL})."
            )
        object.__setattr__(self, "action_transforms", _freeze_array(q_f64))

        if kind == "gauge_rope" and self.edge_angles is None:
            raise ValueError("edge_angles is required when transport_kind == 'gauge_rope'.")
        if self.edge_angles is not None:
            if stalk_dim % 2 != 0:
                raise ValueError(
                    f"stalk_dim must be even when edge_angles is provided (got {stalk_dim})."
                )
            raw_ang = _validate_numeric_array(self.edge_angles, "edge_angles")
            expected_ang_shape = (n_edges, stalk_dim // 2)
            if raw_ang.shape != expected_ang_shape:
                raise ValueError(
                    f"edge_angles must have shape {expected_ang_shape}, got {raw_ang.shape}."
                )
            object.__setattr__(
                self, "edge_angles", _freeze_array(np.asarray(raw_ang, dtype=np.float64))
            )

        if kind == "householder" and self.householder_vectors is None:
            raise ValueError(
                "householder_vectors is required when transport_kind == 'householder'."
            )
        if self.householder_vectors is not None:
            raw_hv = _validate_numeric_array(
                self.householder_vectors, "householder_vectors"
            )
            if (
                raw_hv.ndim != 3
                or raw_hv.shape[0] != n_actions
                or raw_hv.shape[1] < 1
                or raw_hv.shape[2] != stalk_dim
            ):
                raise ValueError(
                    f"householder_vectors must have shape ({n_actions}, K_ref>=1, {stalk_dim}), "
                    f"got {raw_hv.shape}."
                )
            hv_f64 = np.asarray(raw_hv, dtype=np.float64)
            hv_norms = np.linalg.norm(hv_f64, axis=-1)
            non_zero = hv_norms > HOUSEHOLDER_ZERO_TOL
            if bool(np.any(non_zero)):
                unit_err = float(np.max(np.abs(hv_norms[non_zero] - 1.0)))
                if unit_err > HOUSEHOLDER_UNIT_TOL:
                    raise ValueError(
                        f"Non-zero householder_vectors must have unit L2 norm "
                        f"(max |norm - 1| = {unit_err:.3e} > {HOUSEHOLDER_UNIT_TOL})."
                    )
            if kind == "householder":
                reconstructed = reconstruct_householder_transforms(hv_f64)
                recon_err = float(np.max(np.abs(reconstructed - q_f64)))
                if recon_err > HOUSEHOLDER_RECON_TOL:
                    raise ValueError(
                        f"householder_vectors reconstruction does not match action_transforms "
                        f"(max_abs_diff={recon_err:.3e} > {HOUSEHOLDER_RECON_TOL})."
                    )
            object.__setattr__(self, "householder_vectors", _freeze_array(hv_f64))

        if self.node_tau is not None:
            raw_tau = _validate_numeric_array(self.node_tau, "node_tau")
            if raw_tau.shape != (n_nodes,):
                raise ValueError(
                    f"node_tau must have shape ({n_nodes},), got {raw_tau.shape}."
                )
            tau_f64 = np.asarray(raw_tau, dtype=np.float64)
            if bool(np.any(tau_f64 <= 0.0)):
                raise ValueError("node_tau must be strictly positive (> 0).")
            object.__setattr__(self, "node_tau", _freeze_array(tau_f64))

        object.__setattr__(
            self,
            "metadata",
            _freeze_mapping(
                self.metadata, "metadata", require_json_serializable=True
            ),
        )

    @property
    def n_nodes(self) -> int:
        return int(self.anchor_ids.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.edge_src.shape[0])

    @property
    def n_actions(self) -> int:
        return len(self.action_labels)

    def commutator_norm(self) -> float:
        """Maximum Frobenius norm ``||Q_a Q_b - Q_b Q_a||_F`` over action pairs."""
        n_act = self.n_actions
        if n_act < 2:
            return 0.0
        q = self.action_transforms
        max_norm = 0.0
        for a in range(n_act - 1):
            qa = q[a]
            qb = q[a + 1 :]
            # Batched products Q_a Q_b and Q_b Q_a of shape (remaining, d, d)
            ab = np.matmul(qa[None, :, :], qb)
            ba = np.matmul(qb, qa[None, :, :])
            diff = ab - ba
            norms = np.sqrt(np.sum(diff * diff, axis=(-2, -1)))
            local_max = float(np.max(norms))
            if local_max > max_norm:
                max_norm = local_max
        return max_norm


# ---------------------------------------------------------------------------
# Pure-NumPy Gauge-Invariant Spectral & Curvature Features
# ---------------------------------------------------------------------------


def build_gauge_invariant_spectral_features(
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_weights: np.ndarray,
    n_nodes: int,
    *,
    n_times: int = 4,
    times: Sequence[float] = (0.25, 0.5, 1.0, 2.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute gauge-invariant node and edge heat-kernel + Forman-Ricci features.

    Strictly avoids raw eigenvector sign-flip ambiguity by computing only
    basis-invariant quadratic forms of the normalized Laplacian:
    - Node features ``(N, T + 2)``:
        ``[K_{t_0}(u,u), ..., K_{t_{T-1}}(u,u), log_norm_degree(u), forman_ricci_node(u)]``
    - Edge features ``(E, 2*T + 2)``:
        ``[K_{t_0}(u,v), ..., K_{t_{T-1}}(u,v), h_{t_0}(v)-h_{t_0}(u), ..., norm_weight(e), forman_ricci_edge(e)]``
    """
    n = _validate_positive_int(n_nodes, "n_nodes")
    src = np.asarray(
        _validate_numeric_array(edge_src, "edge_src", require_integer=True), dtype=np.int64
    )
    dst = np.asarray(
        _validate_numeric_array(edge_dst, "edge_dst", require_integer=True), dtype=np.int64
    )
    w = np.asarray(_validate_numeric_array(edge_weights, "edge_weights"), dtype=np.float64)

    if src.ndim != 1 or src.shape[0] < 1:
        raise ValueError(f"edge_src must be 1D with E >= 1 (got shape {src.shape}).")
    e_count = int(src.shape[0])
    if dst.shape != (e_count,) or w.shape != (e_count,):
        raise ValueError(
            f"edge_src ({src.shape}), edge_dst ({dst.shape}), and edge_weights ({w.shape}) must match."
        )
    if bool(np.any(src < 0)) or bool(np.any(src >= n)) or bool(np.any(dst < 0)) or bool(np.any(dst >= n)):
        raise ValueError(f"Edge node indices must be in [0, {n}).")
    if bool(np.any(w <= 0.0)):
        raise ValueError("edge_weights must be strictly positive (> 0).")

    n_times_val = _validate_positive_int(n_times, "n_times")
    default_times = (0.25, 0.5, 1.0, 2.0)
    if tuple(times) == default_times and n_times_val != len(default_times):
        t_arr = np.geomspace(0.25, 2.0, n_times_val).astype(np.float64)
    else:
        if isinstance(times, (str, bytes)) or not isinstance(times, Sequence) or len(times) == 0:
            raise ValueError("times must be a non-empty sequence of positive finite floats.")
        t_arr = np.asarray(times, dtype=np.float64)
        if t_arr.ndim != 1 or not bool(np.all(np.isfinite(t_arr))) or bool(np.any(t_arr <= 0.0)):
            raise ValueError("times must contain strictly positive finite floats.")
    n_t = int(t_arr.shape[0])

    # Symmetrized undirected weighted adjacency (excluding self-loops for Laplacian)
    off_diag = src != dst
    src_od = src[off_diag]
    dst_od = dst[off_diag]
    w_od = w[off_diag]

    # Node weighted degrees (symmetric)
    deg = np.zeros(n, dtype=np.float64)
    if src_od.shape[0] > 0:
        np.add.at(deg, src_od, 0.5 * w_od)
        np.add.at(deg, dst_od, 0.5 * w_od)
    mean_deg = float(np.mean(deg))
    deg_scale = mean_deg if mean_deg > 1e-12 else 1.0
    log_norm_deg = np.log1p(deg / deg_scale)

    # Scale-invariant weighted Forman-Ricci curvature proxy:
    # Ric_F(u, v) = 4 - sqrt(w_tilde_e) * (s_u + s_v), where s_u = sum_{e' ~ u} w_tilde_{e'}^{-1/2}
    mean_w = float(np.mean(w))
    w_tilde = w / (mean_w if mean_w > 1e-12 else 1.0)
    inv_sqrt_w = 1.0 / np.sqrt(w_tilde)
    node_inv_sqrt_sum = np.zeros(n, dtype=np.float64)
    np.add.at(node_inv_sqrt_sum, src, 0.5 * inv_sqrt_w)
    np.add.at(node_inv_sqrt_sum, dst, 0.5 * inv_sqrt_w)
    # Each undirected pair {(u,v), (v,u)} contributes 0.5*2 = 1.0 per endpoint -> weighted deg(u).
    edge_ricci = 4.0 - np.sqrt(w_tilde) * (node_inv_sqrt_sum[src] + node_inv_sqrt_sum[dst])

    node_ricci_num = np.zeros(n, dtype=np.float64)
    node_ricci_den = np.zeros(n, dtype=np.float64)
    np.add.at(node_ricci_num, src, w * edge_ricci)
    np.add.at(node_ricci_num, dst, w * edge_ricci)
    np.add.at(node_ricci_den, src, w)
    np.add.at(node_ricci_den, dst, w)
    node_ricci = np.divide(
        node_ricci_num,
        node_ricci_den,
        out=np.zeros(n, dtype=np.float64),
        where=node_ricci_den > 1e-12,
    )

    # Multi-scale heat kernel K_t = exp(-t L_sym)
    hks = np.zeros((n, n_t), dtype=np.float64)
    edge_kt = np.zeros((e_count, n_t), dtype=np.float64)

    if n <= 1024:
        adj = np.zeros((n, n), dtype=np.float64)
        if src_od.shape[0] > 0:
            np.add.at(adj, (src_od, dst_od), 0.5 * w_od)
            np.add.at(adj, (dst_od, src_od), 0.5 * w_od)
        inv_sqrt_deg = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
        norm_adj = (inv_sqrt_deg[:, None] * adj) * inv_sqrt_deg[None, :]
        # Exact normalized Laplacian: L_sym = I - D^{-1/2} W D^{-1/2} (0 on isolated nodes)
        l_sym = np.diag(np.where(deg > 1e-12, 1.0, 0.0)) - norm_adj
        l_sym = 0.5 * (l_sym + l_sym.T)

        evals, evecs = np.linalg.eigh(l_sym)
        evals = np.clip(evals, 0.0, 2.0)

        evecs_sq = evecs * evecs  # (N, N), strictly sign-invariant
        phi_src = evecs[src]  # (E, N)
        phi_dst = evecs[dst]  # (E, N)
        edge_prod = phi_src * phi_dst  # (E, N), strictly sign-invariant

        for ti in range(n_t):
            decay = np.exp(-float(t_arr[ti]) * evals)  # (N,)
            hks[:, ti] = evecs_sq @ decay
            edge_kt[:, ti] = edge_prod @ decay
    else:
        # Pure-NumPy memory-safe Taylor/power approximation of exp(-t L_sym) for N > 1024
        # Uses local 2-hop transition statistics (100% gauge-invariant, O(E) memory).
        inv_sqrt_deg = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
        norm_w = np.zeros(e_count, dtype=np.float64)
        if src_od.shape[0] > 0:
            norm_w[off_diag] = 0.5 * w_od * inv_sqrt_deg[src_od] * inv_sqrt_deg[dst_od]
        # Sum of squared normalized edge weights incident to u equals (S^2)_{uu}
        s2_diag = np.zeros(n, dtype=np.float64)
        np.add.at(s2_diag, src, norm_w * norm_w)
        np.add.at(s2_diag, dst, norm_w * norm_w)
        for ti in range(n_t):
            t_val = float(t_arr[ti])
            # exp(-t(I - S)) = exp(-t) (I + t S + 0.5 t^2 S^2 + ...)
            hks[:, ti] = math.exp(-t_val) * (1.0 + 0.5 * (t_val * t_val) * s2_diag)
            edge_kt[:, ti] = math.exp(-t_val) * (t_val * norm_w)

    edge_hks_diff = hks[dst] - hks[src]  # (E, T), antisymmetric under src <-> dst

    node_features = np.concatenate(
        [hks, log_norm_deg[:, None], node_ricci[:, None]], axis=1
    ).astype(np.float64, copy=False)
    edge_features = np.concatenate(
        [edge_kt, edge_hks_diff, w_tilde[:, None], edge_ricci[:, None]], axis=1
    ).astype(np.float64, copy=False)
    return node_features, edge_features


# ---------------------------------------------------------------------------
# Builder 1: Lift Existing GhostGraph -> ActionTypedGhostSheaf
# ---------------------------------------------------------------------------


def lift_ghost_graph_to_sheaf(
    ghost: GhostGraph,
    *,
    stalk_dim: int = 32,
    transport_kind: str = "gauge_rope",
    anchor_embeddings: np.ndarray | None = None,
) -> ActionTypedGhostSheaf:
    """Lift a frozen ``GhostGraph`` into a 1-action ``ActionTypedGhostSheaf`` without mutation."""
    if not isinstance(ghost, GhostGraph):
        raise ValueError(f"ghost must be a GhostGraph instance (got {type(ghost).__name__}).")
    d = _validate_int_scalar(stalk_dim, "stalk_dim", min_value=2)
    kind = _validate_transport_kind(transport_kind, d)

    n_nodes = ghost.n_anchors
    n_edges = ghost.n_edges
    edge_src = np.asarray(ghost.adjacency_indices[:, 0], dtype=np.int64)
    edge_dst = np.asarray(ghost.adjacency_indices[:, 1], dtype=np.int64)
    edge_action = np.zeros(n_edges, dtype=np.int64)
    edge_weights = np.asarray(ghost.edge_weights, dtype=np.float64)

    if anchor_embeddings is not None:
        emb = _validate_numeric_array(anchor_embeddings, "anchor_embeddings")
        if emb.ndim != 2 or emb.shape[0] != n_nodes or emb.shape[1] < 1:
            raise ValueError(
                f"anchor_embeddings must have shape ({n_nodes}, D>=1), got {emb.shape}."
            )
        emb_f64: np.ndarray | None = np.asarray(emb, dtype=np.float64)
    else:
        emb_f64 = None

    n_planes = d // 2
    spec_times = (
        tuple(float(x) for x in np.geomspace(0.15, 3.0, max(n_planes, 4)))
        if kind == "gauge_rope"
        else (0.25, 0.5, 1.0, 2.0)
    )
    node_feats, edge_feats = build_gauge_invariant_spectral_features(
        edge_src,
        edge_dst,
        edge_weights,
        n_nodes,
        n_times=len(spec_times),
        times=spec_times,
    )
    node_tau = _compute_node_tau_from_features(node_feats)

    action_transforms = np.eye(d, dtype=np.float64)[None, :, :]
    edge_angles: np.ndarray | None = None
    householder_vectors: np.ndarray | None = None

    if kind == "householder":
        householder_vectors = np.zeros((1, 1, d), dtype=np.float64)
    elif kind == "gauge_rope":
        n_t = len(spec_times)
        edge_kt = edge_feats[:, :n_t]
        edge_hks_diff = edge_feats[:, n_t : 2 * n_t]
        edge_ricci = edge_feats[:, -1]

        ric_std = float(np.std(edge_ricci))
        ric_mod = 0.5 + 0.5 * np.tanh(
            (edge_ricci - float(np.mean(edge_ricci))) / (ric_std + 1e-6)
        )
        # Strictly antisymmetric gauge-invariant spectral phase angles
        spectral_angles = np.zeros((n_edges, n_planes), dtype=np.float64)
        for p in range(n_planes):
            t_idx = p % n_t
            denom = np.maximum(np.abs(edge_kt[:, t_idx]), 1e-6)
            raw_ang = np.arctan(edge_hks_diff[:, t_idx] / denom)
            spectral_angles[:, p] = raw_ang * ric_mod

        if emb_f64 is not None:
            centered = emb_f64 - np.mean(emb_f64, axis=0, keepdims=True)
            if float(np.max(np.abs(centered))) > 1e-12:
                u, s, _ = np.linalg.svd(centered, full_matrices=False)
                u_fixed = _deterministic_sign_fix_columns(u)
                active_r = int(np.sum(s > 1e-12 * max(float(s[0]), 1.0)))
                active_r = max(active_r, 1)
                coords = u_fixed[:, :active_r] * s[None, :active_r]
                edge_angles = _compute_pairwise_plane_angles(
                    coords,
                    edge_src,
                    edge_dst,
                    n_planes,
                    fallback_angles=spectral_angles,
                )
            else:
                edge_angles = spectral_angles
        else:
            edge_angles = spectral_angles

    return ActionTypedGhostSheaf(
        world_id=ghost.world_id,
        anchor_ids=ghost.anchor_ids,
        action_labels=("geodesic",),
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_action=edge_action,
        edge_weights=edge_weights,
        stalk_dim=d,
        transport_kind=kind,
        action_transforms=action_transforms,
        edge_angles=edge_angles,
        householder_vectors=householder_vectors,
        node_tau=node_tau,
        metadata={
            "builder": "lift_ghost_graph_to_sheaf",
            "source_ids": list(ghost.source_ids),
            "calibrated_alignment_score": float(ghost.calibrated_alignment_score),
            "has_anchor_embeddings": emb_f64 is not None,
        },
    )


# ---------------------------------------------------------------------------
# Builder 2: Teacher-Free Action-Typed Transition Sheaf (0-Grad Procrustes)
# ---------------------------------------------------------------------------


def build_transition_state_basis(
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_action: np.ndarray,
    n_nodes: int,
    n_actions: int,
    stalk_dim: int,
    *,
    state_features: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Build deterministic state basis ``Psi`` of shape ``(N, stalk_dim)`` for transition Procrustes.

    - If ``state_features`` is provided: uses it directly when ``D == stalk_dim``,
      embeds isometrically into leading coordinates when ``D < stalk_dim``, or
      applies deterministic sign-fixed SVD projection when ``D > stalk_dim``.
    - If ``state_features`` is ``None``: constructs a deterministic spectral basis
      from the action-weighted normalized transition adjacency matrix (exact Fourier
      harmonics on abelian cycles, symmetry-broken non-degenerate basis on trees/stacks),
      with non-trivial harmonic modes ordered first and unit-norm rows.
    """
    n = _validate_positive_int(n_nodes, "n_nodes")
    n_act = _validate_positive_int(n_actions, "n_actions")
    d = _validate_int_scalar(stalk_dim, "stalk_dim", min_value=2)
    seed_int = _validate_int_scalar(seed, "seed")

    if state_features is not None:
        feat = _validate_numeric_array(state_features, "state_features")
        if feat.ndim != 2 or feat.shape[0] != n or feat.shape[1] < 1:
            raise ValueError(
                f"state_features must have shape ({n}, D>=1), got {feat.shape}."
            )
        f64 = np.asarray(feat, dtype=np.float64)
        if f64.shape[1] == d:
            return f64.copy()
        if f64.shape[1] < d:
            out = np.zeros((n, d), dtype=np.float64)
            out[:, : f64.shape[1]] = f64
            return out
        # D > d: deterministic sign-fixed SVD projection
        centered = f64 - np.mean(f64, axis=0, keepdims=True)
        u, s, _ = np.linalg.svd(centered, full_matrices=False)
        u_fixed = _deterministic_sign_fix_columns(u[:, :d])
        return (u_fixed * s[None, :d]).astype(np.float64, copy=False)

    src = np.asarray(edge_src, dtype=np.int64)
    dst = np.asarray(edge_dst, dtype=np.int64)
    act = np.asarray(edge_action, dtype=np.int64)

    # Non-linear positive action weighting preserves Cayley/circulant symmetry
    # (even on complete-graph transition tables like all-shifts Z_59, since
    # w_a + w_{N-a} stays distinct by distance) while breaking undirected
    # left/right subtree degeneracies on stack automata.
    act_weights = 1.0 + 0.5 / (1.0 + act.astype(np.float64))

    if n <= 1024:
        adj = np.zeros((n, n), dtype=np.float64)
        off_diag = src != dst
        if bool(np.any(off_diag)):
            np.add.at(adj, (src[off_diag], dst[off_diag]), act_weights[off_diag])
            np.add.at(adj, (dst[off_diag], src[off_diag]), act_weights[off_diag])
        deg = np.sum(adj, axis=1)
        inv_sqrt_deg = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
        norm_adj = (inv_sqrt_deg[:, None] * adj) * inv_sqrt_deg[None, :]
        norm_adj = 0.5 * (norm_adj + norm_adj.T)

        evals, evecs = np.linalg.eigh(norm_adj)
        # Sort by eigenvalue descending; move constant/trivial modes (|lambda - 1| < 1e-9)
        # to the back so leading coordinates carry the richest harmonic structure.
        order_desc = np.argsort(evals)[::-1]
        non_trivial = [int(i) for i in order_desc if abs(float(evals[i]) - 1.0) > 1e-9]
        trivial = [int(i) for i in order_desc if abs(float(evals[i]) - 1.0) <= 1e-9]
        ordered_idx = non_trivial + trivial
        evecs_ordered = _deterministic_sign_fix_columns(evecs[:, ordered_idx])

        if n <= d:
            psi = np.zeros((n, d), dtype=np.float64)
            psi[:, :n] = evecs_ordered
            # Orthonormal rows already have unit L2 norm (Psi @ Psi^T = I_n)
            return psi

        psi = evecs_ordered[:, :d].copy()
        row_norms = np.linalg.norm(psi, axis=1, keepdims=True)
        rng = np.random.default_rng(seed_int)
        zero_rows = row_norms[:, 0] <= 1e-12
        if bool(np.any(zero_rows)):
            fallback = rng.standard_normal((int(np.sum(zero_rows)), d))
            fallback /= np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-12)
            psi[zero_rows] = fallback
            row_norms = np.linalg.norm(psi, axis=1, keepdims=True)
        psi /= row_norms
        return psi

    # Large-N fallback (N > 1024): deterministic random orthogonal projection of
    # directed multi-action transition profiles
    rng = np.random.default_rng(seed_int)
    base = rng.standard_normal((n, d))
    base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
    # One-step action-typed neighborhood smoothing for local coherence
    smoothed = base.copy()
    for a in range(min(n_act, 16)):
        mask = act == a
        if bool(np.any(mask)):
            q_mix = _sample_haar_orthogonal(rng, d)
            np.add.at(smoothed, src[mask], 0.25 * (base[dst[mask]] @ q_mix))
    smoothed /= np.maximum(np.linalg.norm(smoothed, axis=1, keepdims=True), 1e-12)
    return smoothed


def build_action_typed_transition_sheaf(
    world_id: str,
    anchor_ids: np.ndarray,
    transitions: np.ndarray,
    action_labels: Sequence[str],
    *,
    stalk_dim: int = 32,
    transport_kind: str = "householder",
    n_householder: int = 8,
    state_features: np.ndarray | None = None,
    seed: int = 0,
) -> ActionTypedGhostSheaf:
    """Build a closed-form 0-grad action-typed sheaf from unlabeled transitions ``(src, action, dst)``."""
    world = _validate_non_empty_str(world_id, "world_id")
    ids = _validate_anchor_ids(anchor_ids, "anchor_ids")
    n_nodes = int(ids.shape[0])
    labels = _validate_action_labels(action_labels, require_tuple=False)
    n_actions = len(labels)

    d = _validate_int_scalar(stalk_dim, "stalk_dim", min_value=2)
    kind = _validate_transport_kind(transport_kind, d)
    n_hh = _validate_positive_int(n_householder, "n_householder")
    seed_int = _validate_int_scalar(seed, "seed")

    raw_trans = _validate_numeric_array(transitions, "transitions", require_integer=True)
    if raw_trans.ndim != 2 or raw_trans.shape[1] != 3 or raw_trans.shape[0] < 1:
        raise ValueError(
            f"transitions must have shape (E>=1, 3) with columns (src, action, dst), got {raw_trans.shape}."
        )
    trans = np.asarray(raw_trans, dtype=np.int64)
    edge_src = trans[:, 0].copy()
    edge_action = trans[:, 1].copy()
    edge_dst = trans[:, 2].copy()
    n_edges = int(trans.shape[0])

    if bool(np.any(edge_src < 0)) or bool(np.any(edge_src >= n_nodes)):
        raise ValueError(f"transitions src indices must be in [0, {n_nodes}).")
    if bool(np.any(edge_dst < 0)) or bool(np.any(edge_dst >= n_nodes)):
        raise ValueError(f"transitions dst indices must be in [0, {n_nodes}).")
    if bool(np.any(edge_action < 0)) or bool(np.any(edge_action >= n_actions)):
        raise ValueError(f"transitions action indices must be in [0, {n_actions}).")

    edge_weights = np.ones(n_edges, dtype=np.float64)

    psi = build_transition_state_basis(
        edge_src,
        edge_dst,
        edge_action,
        n_nodes,
        n_actions,
        d,
        state_features=state_features,
        seed=seed_int,
    )

    # Closed-form orthogonal Procrustes operator Q_a for each action a:
    # M_a = sum_{(u, a, v)} psi_v psi_u^T, Q_a = argmax_{Q in O(d)} tr(Q^T M_a)
    action_transforms = np.broadcast_to(
        np.eye(d, dtype=np.float64), (n_actions, d, d)
    ).copy()
    if kind != "identity":
        for a in range(n_actions):
            mask = edge_action == a
            if not bool(np.any(mask)):
                continue
            psi_u = psi[edge_src[mask]]  # (E_a, d)
            psi_v = psi[edge_dst[mask]]  # (E_a, d)
            m_a = psi_v.T @ psi_u  # (d, d)
            action_transforms[a] = _minimal_rotation_procrustes(m_a)

    householder_vectors: np.ndarray | None = None
    edge_angles: np.ndarray | None = None

    if kind == "householder":
        k_eff = min(n_hh, d)
        hv = np.zeros((n_actions, k_eff, d), dtype=np.float64)
        recon_q = np.zeros((n_actions, d, d), dtype=np.float64)
        for a in range(n_actions):
            vecs_a, q_a_hat = factorize_orthogonal_householder(action_transforms[a], k_eff)
            hv[a] = vecs_a
            recon_q[a] = q_a_hat
        householder_vectors = hv
        action_transforms = recon_q
    elif kind == "gauge_rope":
        edge_angles = _compute_pairwise_plane_angles(
            psi, edge_src, edge_dst, d // 2, fallback_angles=None
        )

    node_feats, _ = build_gauge_invariant_spectral_features(
        edge_src, edge_dst, edge_weights, n_nodes
    )
    node_tau = _compute_node_tau_from_features(node_feats)

    return ActionTypedGhostSheaf(
        world_id=world,
        anchor_ids=ids,
        action_labels=labels,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_action=edge_action,
        edge_weights=edge_weights,
        stalk_dim=d,
        transport_kind=kind,
        action_transforms=action_transforms,
        edge_angles=edge_angles,
        householder_vectors=householder_vectors,
        node_tau=node_tau,
        metadata={
            "builder": "build_action_typed_transition_sheaf",
            "seed": seed_int,
            "n_householder": int(min(n_hh, d)) if kind == "householder" else 0,
            "has_state_features": state_features is not None,
        },
    )


# ---------------------------------------------------------------------------
# Causal Null Controls: Rewired & Swapped Sheaves
# ---------------------------------------------------------------------------


def _rewire_action_edges_degree_preserving(
    src: np.ndarray,
    dst: np.ndarray,
    n_nodes: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-action Maslov-Sneppen double-edge swaps preserving exact in/out degrees."""
    new_src = src.copy()
    new_dst = dst.copy()
    m = int(new_src.shape[0])
    if m < 2 or n_nodes < 2:
        return new_src, new_dst

    had_self_loops = bool(np.any(new_src == new_dst))
    edge_pairs = list(zip(new_src.tolist(), new_dst.tolist()))
    had_duplicates = len(set(edge_pairs)) < m
    edge_set = set(edge_pairs)

    n_attempts = max(10 * m, 50)
    for _ in range(n_attempts):
        i = int(rng.integers(0, m))
        j = int(rng.integers(0, m - 1))
        if j >= i:
            j += 1

        u1, v1 = int(new_src[i]), int(new_dst[i])
        u2, v2 = int(new_src[j]), int(new_dst[j])
        if u1 == u2 or v1 == v2:
            continue
        if not had_self_loops and (u1 == v2 or u2 == v1):
            continue

        cand1 = (u1, v2)
        cand2 = (u2, v1)
        if not had_duplicates and (cand1 in edge_set or cand2 in edge_set):
            continue

        if not had_duplicates:
            edge_set.discard((u1, v1))
            edge_set.discard((u2, v2))
            edge_set.add(cand1)
            edge_set.add(cand2)

        new_dst[i] = v2
        new_dst[j] = v1

    return new_src, new_dst


def _rewire_action_edges_erdos_renyi(
    count: int,
    n_nodes: int,
    allow_self_loops: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``count`` uniform random directed edges on ``n_nodes`` vertices."""
    if n_nodes == 1:
        return np.zeros(count, dtype=np.int64), np.zeros(count, dtype=np.int64)

    max_simple = n_nodes * n_nodes if allow_self_loops else n_nodes * (n_nodes - 1)
    if count <= max_simple and max_simple <= 200_000:
        # Rejection-free unique directed edge sampling
        chosen_flat = rng.choice(max_simple, size=count, replace=False)
        if allow_self_loops:
            u = chosen_flat // n_nodes
            v = chosen_flat % n_nodes
        else:
            u = chosen_flat // (n_nodes - 1)
            rem = chosen_flat % (n_nodes - 1)
            v = rem + (rem >= u).astype(np.int64)
        return u.astype(np.int64), v.astype(np.int64)

    # Large graph or multigraph case: direct vectorized sampling
    u = rng.integers(0, n_nodes, size=count, dtype=np.int64)
    if allow_self_loops:
        v = rng.integers(0, n_nodes, size=count, dtype=np.int64)
    else:
        rem = rng.integers(0, n_nodes - 1, size=count, dtype=np.int64)
        v = rem + (rem >= u).astype(np.int64)
    return u, v


def _scramble_transport(
    sheaf: ActionTypedGhostSheaf,
    n_edges: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Create scrambled orthogonal/Householder/Gauge-RoPE transport matching ``sheaf``."""
    n_actions = sheaf.n_actions
    d = sheaf.stalk_dim
    kind = sheaf.transport_kind

    if kind == "identity":
        q = np.broadcast_to(np.eye(d, dtype=np.float64), (n_actions, d, d)).copy()
        return q, None, None

    if kind == "gauge_rope":
        q = np.broadcast_to(np.eye(d, dtype=np.float64), (n_actions, d, d)).copy()
        # Preserve original angle magnitude distribution while destroying geometric alignment
        src_angles = sheaf.edge_angles
        if src_angles is None:
            raise ValueError("gauge_rope sheaf is missing edge_angles.")
        perm = rng.permutation(src_angles.shape[0])
        if n_edges == src_angles.shape[0]:
            ang = src_angles[perm].copy()
        else:
            idx = rng.integers(0, src_angles.shape[0], size=n_edges)
            ang = src_angles[idx].copy()
        signs = rng.choice(np.array([-1.0, 1.0]), size=ang.shape)
        ang *= signs
        # If original angles were near-zero everywhere, inject small random phase jitter
        if float(np.max(np.abs(ang))) <= 1e-12:
            ang = rng.uniform(-math.pi, math.pi, size=ang.shape)
        return q, ang, None

    if kind == "householder":
        src_hv = sheaf.householder_vectors
        if src_hv is None:
            raise ValueError("householder sheaf is missing householder_vectors.")
        k_ref = int(src_hv.shape[1])
        hv = np.zeros((n_actions, k_ref, d), dtype=np.float64)
        norms = np.linalg.norm(src_hv, axis=-1)
        active = norms > HOUSEHOLDER_ZERO_TOL
        # Ensure at least non-trivial scrambled reflectors even if original had sparse slots
        raw = rng.standard_normal((n_actions, k_ref, d))
        raw_norms = np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1e-12)
        unit_raw = raw / raw_norms
        if bool(np.any(active)):
            hv[active] = unit_raw[active]
        else:
            hv = unit_raw
        q = reconstruct_householder_transforms(hv)
        return q, None, hv

    # transport_kind == "orthogonal"
    q = np.stack([_sample_haar_orthogonal(rng, d) for _ in range(n_actions)], axis=0)
    return q, None, None


def make_rewired_null_sheaf(
    sheaf: ActionTypedGhostSheaf,
    *,
    mode: str = "degree_preserving",
    seed: int = 0,
) -> ActionTypedGhostSheaf:
    """Build a causal rewired null sheaf preserving action counts and transport kind."""
    if not isinstance(sheaf, ActionTypedGhostSheaf):
        raise ValueError(
            f"sheaf must be an ActionTypedGhostSheaf instance (got {type(sheaf).__name__})."
        )
    mode_str = _validate_non_empty_str(mode, "mode")
    if mode_str not in VALID_REWIRE_MODES:
        raise ValueError(
            f"mode must be one of {VALID_REWIRE_MODES} (got {mode_str!r})."
        )
    seed_int = _validate_int_scalar(seed, "seed")
    rng = np.random.default_rng(seed_int)

    n_nodes = sheaf.n_nodes
    n_edges = sheaf.n_edges
    new_src = sheaf.edge_src.copy()
    new_dst = sheaf.edge_dst.copy()
    new_act = sheaf.edge_action.copy()
    new_w = sheaf.edge_weights.copy()

    for a in range(sheaf.n_actions):
        idx_a = np.flatnonzero(sheaf.edge_action == a)
        if idx_a.shape[0] == 0:
            continue
        if mode_str == "degree_preserving":
            s_a, d_a = _rewire_action_edges_degree_preserving(
                sheaf.edge_src[idx_a], sheaf.edge_dst[idx_a], n_nodes, rng
            )
        else:
            allow_self = bool(np.any(sheaf.edge_src[idx_a] == sheaf.edge_dst[idx_a]))
            s_a, d_a = _rewire_action_edges_erdos_renyi(
                int(idx_a.shape[0]), n_nodes, allow_self, rng
            )
        new_src[idx_a] = s_a
        new_dst[idx_a] = d_a
        new_w[idx_a] = rng.permutation(sheaf.edge_weights[idx_a])

    new_q, new_angles, new_hv = _scramble_transport(sheaf, n_edges, rng)
    new_tau = (
        rng.permutation(sheaf.node_tau).astype(np.float64)
        if sheaf.node_tau is not None
        else None
    )

    return ActionTypedGhostSheaf(
        world_id=sheaf.world_id,
        anchor_ids=sheaf.anchor_ids,
        action_labels=sheaf.action_labels,
        edge_src=new_src,
        edge_dst=new_dst,
        edge_action=new_act,
        edge_weights=new_w,
        stalk_dim=sheaf.stalk_dim,
        transport_kind=sheaf.transport_kind,
        action_transforms=new_q,
        edge_angles=new_angles,
        householder_vectors=new_hv,
        node_tau=new_tau,
        metadata={
            "null_control": f"rewired_{mode_str}",
            "source_world_id": sheaf.world_id,
            "seed": seed_int,
        },
    )


def _adapt_orthogonal_matrix(
    q_donor: np.ndarray,
    target_dim: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Adapt a donor orthogonal matrix ``(d_d, d_d)`` to ``O(target_dim)`` preserving spectrum."""
    d_d = int(q_donor.shape[0])
    if d_d == target_dim:
        base = q_donor.astype(np.float64, copy=True)
    elif d_d > target_dim:
        sub = q_donor[:target_dim, :target_dim]
        u, _, vt = np.linalg.svd(sub, full_matrices=True)
        base = (u @ vt).astype(np.float64, copy=False)
    else:
        base = np.eye(target_dim, dtype=np.float64)
        base[:d_d, :d_d] = q_donor

    rot = _sample_haar_orthogonal(rng, target_dim)
    return (rot @ base @ rot.T).astype(np.float64, copy=False)


def make_swapped_null_sheaf(
    target_sheaf: ActionTypedGhostSheaf,
    donor_sheaf: ActionTypedGhostSheaf,
    *,
    seed: int = 0,
) -> ActionTypedGhostSheaf:
    """Adapt ``donor_sheaf`` topology and transport statistics onto ``target_sheaf``'s schema."""
    if not isinstance(target_sheaf, ActionTypedGhostSheaf):
        raise ValueError(
            f"target_sheaf must be an ActionTypedGhostSheaf (got {type(target_sheaf).__name__})."
        )
    if not isinstance(donor_sheaf, ActionTypedGhostSheaf):
        raise ValueError(
            f"donor_sheaf must be an ActionTypedGhostSheaf (got {type(donor_sheaf).__name__})."
        )
    seed_int = _validate_int_scalar(seed, "seed")
    rng = np.random.default_rng(seed_int)

    n_t = target_sheaf.n_nodes
    n_d = donor_sheaf.n_nodes
    a_t = target_sheaf.n_actions
    a_d = donor_sheaf.n_actions
    d_t = target_sheaf.stalk_dim
    kind_t = target_sheaf.transport_kind

    # Deterministic random bijection/wrapping from donor node indices into target node indices
    perm_nodes = rng.permutation(n_t)
    node_map = perm_nodes[np.arange(n_d) % n_t]
    donor_action_perm = rng.permutation(a_d)

    src_chunks: list[np.ndarray] = []
    dst_chunks: list[np.ndarray] = []
    act_chunks: list[np.ndarray] = []
    w_chunks: list[np.ndarray] = []
    donor_edge_indices: list[np.ndarray] = []

    all_donor_idx = np.arange(donor_sheaf.n_edges, dtype=np.int64)

    for act_t in range(a_t):
        target_mask = target_sheaf.edge_action == act_t
        count_t = int(np.sum(target_mask))
        if count_t == 0:
            continue

        allow_self = bool(
            np.any(target_sheaf.edge_src[target_mask] == target_sheaf.edge_dst[target_mask])
        )
        act_d = int(donor_action_perm[act_t % a_d])
        pool = np.flatnonzero(donor_sheaf.edge_action == act_d)
        if pool.shape[0] == 0:
            pool = all_donor_idx

        if pool.shape[0] >= count_t:
            chosen = rng.choice(pool, size=count_t, replace=False)
            u = node_map[donor_sheaf.edge_src[chosen]].copy()
            v = node_map[donor_sheaf.edge_dst[chosen]].copy()
        else:
            # Take all donor edges in pool, then top up using secondary random node permutations
            parts_idx = [pool]
            parts_u = [node_map[donor_sheaf.edge_src[pool]]]
            parts_v = [node_map[donor_sheaf.edge_dst[pool]]]
            remaining = count_t - int(pool.shape[0])
            while remaining > 0:
                take = min(remaining, int(pool.shape[0]))
                sub = rng.choice(pool, size=take, replace=False)
                alt_perm = rng.permutation(n_t)
                alt_map = alt_perm[np.arange(n_d) % n_t]
                parts_idx.append(sub)
                parts_u.append(alt_map[donor_sheaf.edge_src[sub]])
                parts_v.append(alt_map[donor_sheaf.edge_dst[sub]])
                remaining -= take
            chosen = np.concatenate(parts_idx)
            u = np.concatenate(parts_u)
            v = np.concatenate(parts_v)

        if not allow_self and n_t >= 2:
            self_mask = u == v
            if bool(np.any(self_mask)):
                v = v.copy()
                v[self_mask] = (v[self_mask] + 1) % n_t

        src_chunks.append(u.astype(np.int64, copy=False))
        dst_chunks.append(v.astype(np.int64, copy=False))
        act_chunks.append(np.full(count_t, act_t, dtype=np.int64))
        w_chunks.append(donor_sheaf.edge_weights[chosen].astype(np.float64, copy=True))
        donor_edge_indices.append(chosen)

    new_src = np.concatenate(src_chunks)
    new_dst = np.concatenate(dst_chunks)
    new_act = np.concatenate(act_chunks)
    new_w = np.concatenate(w_chunks)
    selected_donor_edges = np.concatenate(donor_edge_indices)
    n_edges = int(new_src.shape[0])

    # Adapt transport operators matching target_sheaf.transport_kind
    new_q = np.broadcast_to(np.eye(d_t, dtype=np.float64), (a_t, d_t, d_t)).copy()
    new_angles: np.ndarray | None = None
    new_hv: np.ndarray | None = None

    if kind_t == "identity":
        pass
    elif kind_t == "gauge_rope":
        n_planes_t = d_t // 2
        if donor_sheaf.edge_angles is not None:
            d_ang = donor_sheaf.edge_angles[selected_donor_edges]
            n_planes_d = int(d_ang.shape[1])
            if n_planes_d >= n_planes_t:
                adapted = d_ang[:, :n_planes_t].copy()
            else:
                reps = (n_planes_t + n_planes_d - 1) // n_planes_d
                adapted = np.tile(d_ang, (1, reps))[:, :n_planes_t].copy()
            signs = rng.choice(np.array([-1.0, 1.0]), size=adapted.shape)
            new_angles = adapted * signs
        else:
            # Derive angle magnitude scale from donor transforms when donor is non-RoPE
            new_angles = rng.uniform(-0.5 * math.pi, 0.5 * math.pi, size=(n_edges, n_planes_t))
    elif kind_t == "householder":
        k_ref = (
            int(target_sheaf.householder_vectors.shape[1])
            if target_sheaf.householder_vectors is not None
            else min(8, d_t)
        )
        hv = np.zeros((a_t, k_ref, d_t), dtype=np.float64)
        recon_q = np.zeros((a_t, d_t, d_t), dtype=np.float64)
        for act_t in range(a_t):
            act_d = int(donor_action_perm[act_t % a_d])
            q_adapted = _adapt_orthogonal_matrix(
                donor_sheaf.action_transforms[act_d], d_t, rng
            )
            vecs_a, q_hat = factorize_orthogonal_householder(q_adapted, k_ref)
            # Pad with zero reflectors if k_ref > d_t
            hv[act_t, : vecs_a.shape[0], :] = vecs_a
            recon_q[act_t] = q_hat
        new_hv = hv
        new_q = recon_q
    else:
        # kind_t == "orthogonal"
        for act_t in range(a_t):
            act_d = int(donor_action_perm[act_t % a_d])
            new_q[act_t] = _adapt_orthogonal_matrix(
                donor_sheaf.action_transforms[act_d], d_t, rng
            )

    # Adapt node_tau
    new_tau: np.ndarray | None
    if donor_sheaf.node_tau is not None:
        d_tau = donor_sheaf.node_tau
        if d_tau.shape[0] >= n_t:
            idx_tau = rng.choice(d_tau.shape[0], size=n_t, replace=False)
        else:
            idx_tau = rng.integers(0, d_tau.shape[0], size=n_t)
        new_tau = d_tau[idx_tau].astype(np.float64, copy=True)
    elif target_sheaf.node_tau is not None:
        new_tau = rng.permutation(target_sheaf.node_tau).astype(np.float64)
    else:
        new_tau = None

    return ActionTypedGhostSheaf(
        world_id=target_sheaf.world_id,
        anchor_ids=target_sheaf.anchor_ids,
        action_labels=target_sheaf.action_labels,
        edge_src=new_src,
        edge_dst=new_dst,
        edge_action=new_act,
        edge_weights=new_w,
        stalk_dim=d_t,
        transport_kind=kind_t,
        action_transforms=new_q,
        edge_angles=new_angles,
        householder_vectors=new_hv,
        node_tau=new_tau,
        metadata={
            "null_control": "swapped",
            "target_world_id": target_sheaf.world_id,
            "donor_world_id": donor_sheaf.world_id,
            "seed": seed_int,
        },
    )


# ---------------------------------------------------------------------------
# Promoted Cross-Architecture Orthogonal Gauge & Action Sheaf Primitives
# (Promoted from exp17c STRONG_GO; pure NumPy, INV-1 isolated, zero bare assert)
# ---------------------------------------------------------------------------

_GAUGE_SCALE_EPS: float = 1e-15


def fit_orthogonal_gauge(
    z_source_train: np.ndarray,
    z_target_train: np.ndarray,
) -> np.ndarray:
    """Fit orthogonal gauge ``R in O(k)`` aligning ``z_source @ R.T ~= z_target`` on train pairs.

    Uses train-only centering and single-scalar normalization before invoking
    ``_minimal_rotation_procrustes``, ensuring strict positive-scale invariance.
    """
    src_raw = np.asarray(z_source_train)
    tgt_raw = np.asarray(z_target_train)
    if np.issubdtype(src_raw.dtype, np.bool_) or np.issubdtype(tgt_raw.dtype, np.bool_):
        raise ValueError("z_source_train and z_target_train must have numeric dtype.")
    src = np.asarray(src_raw, dtype=np.float64)
    tgt = np.asarray(tgt_raw, dtype=np.float64)
    if src.ndim != 2 or tgt.ndim != 2 or src.shape != tgt.shape:
        raise ValueError(
            f"z_source_train {src.shape} and z_target_train {tgt.shape} must be 2D with identical shape."
        )
    if src.shape[0] < 1 or src.shape[1] < 2:
        raise ValueError(
            f"fit_orthogonal_gauge requires shape (N >= 1, k >= 2), got {src.shape}."
        )
    if not bool(np.all(np.isfinite(src))) or not bool(np.all(np.isfinite(tgt))):
        raise ValueError("z_source_train and z_target_train must contain only finite values.")

    k = int(src.shape[1])
    src_c = src - np.mean(src, axis=0, keepdims=True)
    tgt_c = tgt - np.mean(tgt, axis=0, keepdims=True)

    s_src = float(np.max(np.abs(src_c)))
    s_tgt = float(np.max(np.abs(tgt_c)))
    if (
        not math.isfinite(s_src)
        or not math.isfinite(s_tgt)
        or s_src <= _GAUGE_SCALE_EPS
        or s_tgt <= _GAUGE_SCALE_EPS
    ):
        return np.eye(k, dtype=np.float64)

    cross_cov = (tgt_c / s_tgt).T @ (src_c / s_src)
    return _minimal_rotation_procrustes(cross_cov)


def conjugate_sheaf_operators(
    operators: np.ndarray,
    gauge_r: np.ndarray,
) -> np.ndarray:
    """Transport sheaf operators ``Q_a`` across an orthogonal gauge via ``R Q_a R^T``."""
    ops_raw = np.asarray(operators)
    r_raw = np.asarray(gauge_r)
    if np.issubdtype(ops_raw.dtype, np.bool_) or np.issubdtype(r_raw.dtype, np.bool_):
        raise ValueError("operators and gauge_r must have numeric dtype.")
    ops = np.asarray(ops_raw, dtype=np.float64)
    r = np.asarray(r_raw, dtype=np.float64)

    if ops.ndim != 3 or ops.shape[0] < 1 or ops.shape[1] != ops.shape[2] or ops.shape[1] < 2:
        raise ValueError(
            f"operators must have shape (A >= 1, k >= 2, k), got {ops.shape}."
        )
    k = int(ops.shape[1])
    if r.ndim != 2 or r.shape != (k, k):
        raise ValueError(f"gauge_r must have shape ({k}, {k}), got {r.shape}.")
    if not bool(np.all(np.isfinite(ops))) or not bool(np.all(np.isfinite(r))):
        raise ValueError("operators and gauge_r must contain only finite values.")

    orth_err = float(np.linalg.norm(r.T @ r - np.eye(k, dtype=np.float64), ord="fro"))
    if not math.isfinite(orth_err) or orth_err > ORTHOGONAL_MAX_TOL:
        raise ValueError(
            f"gauge_r must be orthogonal (||R^T R - I||_F = {orth_err:.3e} > {ORTHOGONAL_MAX_TOL:.0e})."
        )

    return np.einsum("ij,ajk,lk->ail", r, ops, r).astype(np.float64, copy=False)


def fit_action_sheaf_operators(
    z_train_src: np.ndarray,
    z_train_dst: np.ndarray,
    actions: np.ndarray,
    n_actions: int,
    *,
    action_center: bool = False,
) -> dict[str, Any]:
    """Fit per-action orthogonal Procrustes sheaf operators ``Q_a`` in row-vector convention.

    Row-vector convention:
    - ``action_center=False`` (pure linear ``s2s`` group representation):
      ``z_dst_pred = z_src @ Q_a.T``.
    - ``action_center=True`` (action-centered ``u -> v`` transition residuals):
      ``z_dst_pred = mu_dst_a + (z_src - mu_src_a) @ Q_a.T``.
    """
    n_act = _validate_int_scalar(n_actions, "n_actions", min_value=1)
    if not isinstance(action_center, bool):
        raise ValueError(f"action_center must be a bool (got {action_center!r}).")

    src_raw = np.asarray(z_train_src)
    dst_raw = np.asarray(z_train_dst)
    act_raw = np.asarray(actions)
    if np.issubdtype(src_raw.dtype, np.bool_) or np.issubdtype(dst_raw.dtype, np.bool_):
        raise ValueError("z_train_src and z_train_dst must have numeric dtype.")
    if not np.issubdtype(act_raw.dtype, np.integer) or np.issubdtype(act_raw.dtype, np.bool_):
        raise ValueError(f"actions must have integer dtype (got {act_raw.dtype}).")

    src = np.asarray(src_raw, dtype=np.float64)
    dst = np.asarray(dst_raw, dtype=np.float64)
    act = np.asarray(act_raw, dtype=np.int64)

    if src.ndim != 2 or dst.ndim != 2 or src.shape != dst.shape or src.shape[1] < 2:
        raise ValueError(
            f"z_train_src {src.shape} and z_train_dst {dst.shape} must have matching shape (E, k >= 2)."
        )
    if act.ndim != 1 or act.shape[0] != src.shape[0]:
        raise ValueError(
            f"actions must be 1D with length {src.shape[0]}, got {act.shape}."
        )
    if not bool(np.all(np.isfinite(src))) or not bool(np.all(np.isfinite(dst))):
        raise ValueError("z_train_src and z_train_dst must contain only finite values.")
    if act.size > 0 and (bool(np.any(act < 0)) or bool(np.any(act >= n_act))):
        raise ValueError(f"actions values must be in [0, {n_act}).")

    k = int(src.shape[1])
    operators = np.broadcast_to(np.eye(k, dtype=np.float64), (n_act, k, k)).copy()
    mu_src = np.zeros((n_act, k), dtype=np.float64)
    mu_dst = np.zeros((n_act, k), dtype=np.float64)
    translation_deltas = np.zeros((n_act, k), dtype=np.float64)
    edges_per_action: list[int] = []

    for a in range(n_act):
        mask = act == a
        count_a = int(np.sum(mask))
        edges_per_action.append(count_a)
        if count_a == 0:
            continue

        xs = src[mask]
        xd = dst[mask]
        m_s = np.mean(xs, axis=0)
        m_d = np.mean(xd, axis=0)
        mu_src[a] = m_s
        mu_dst[a] = m_d
        translation_deltas[a] = m_d - m_s

        if action_center:
            xs_fit = xs - m_s[None, :]
            xd_fit = xd - m_d[None, :]
        else:
            xs_fit = xs
            xd_fit = xd

        scale_s = float(np.max(np.abs(xs_fit)))
        scale_d = float(np.max(np.abs(xd_fit)))
        if (
            not math.isfinite(scale_s)
            or not math.isfinite(scale_d)
            or scale_s <= _GAUGE_SCALE_EPS
            or scale_d <= _GAUGE_SCALE_EPS
        ):
            operators[a] = np.eye(k, dtype=np.float64)
        else:
            cross_cov = (xd_fit / scale_d).T @ (xs_fit / scale_s)
            operators[a] = _minimal_rotation_procrustes(cross_cov)

    edge_coverage = float(sum(1 for c in edges_per_action if c >= 1) / n_act)
    min_edges = int(min(edges_per_action)) if len(edges_per_action) > 0 else 0

    comm_vals: list[float] = []
    denom_fro = math.sqrt(2.0 * float(k))
    for a in range(n_act):
        for b in range(a + 1, n_act):
            comm = operators[a] @ operators[b] - operators[b] @ operators[a]
            comm_vals.append(float(np.linalg.norm(comm, ord="fro")) / denom_fro)
    commutator_fro_mean = float(np.mean(comm_vals)) if len(comm_vals) > 0 else 0.0

    return {
        "operators": operators,
        "mu_src": mu_src,
        "mu_dst": mu_dst,
        "translation_deltas": translation_deltas,
        "edges_per_action": edges_per_action,
        "edge_coverage": float(edge_coverage),
        "min_edges_per_action": int(min_edges),
        "commutator_fro_mean": float(commutator_fro_mean),
        "action_centered": bool(action_center),
    }
