"""Deterministic grid-maze topology, exact BFS geodesics, and structural diagnostics.

Strictly uses ONLY Python standard library and ``numpy`` (no ``torch``, ``scipy``, ``pickle``).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

# Direction encoding: 0=North (-1, 0), 1=South (+1, 0), 2=East (0, +1), 3=West (0, -1).
DIR_N: int = 0
DIR_S: int = 1
DIR_E: int = 2
DIR_W: int = 3
DIR_DELTAS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, 1), (0, -1))
OPPOSITE_DIR: tuple[int, ...] = (DIR_S, DIR_N, DIR_W, DIR_E)


def _validate_int_range(
    value: Any,
    name: str,
    *,
    min_value: int,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (got {value!r}).")
    ival = int(value)
    if ival < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {ival}).")
    if max_value is not None and ival > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {ival}).")
    return ival


def _validate_float_range(
    value: Any,
    name: str,
    *,
    min_value: float,
    max_value: float,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float in [{min_value}, {max_value}].")
    fval = float(value)
    if not math.isfinite(fval) or fval < min_value or fval > max_value:
        raise ValueError(
            f"{name} must be a finite float in [{min_value}, {max_value}] (got {value!r})."
        )
    return fval


@dataclass(frozen=True)
class MazeParams:
    """Frozen configuration parameters for a 2D grid ``MazeWorld``."""

    grid_size: int = 32
    braid_ratio: float = 0.0
    maze_seed: int = 0
    n_landmarks: int = 8
    walk_length: int = 16
    n_fourier_freqs: int = 6

    def __post_init__(self) -> None:
        g = _validate_int_range(self.grid_size, "grid_size", min_value=6)
        b = _validate_float_range(self.braid_ratio, "braid_ratio", min_value=0.0, max_value=1.0)
        s = _validate_int_range(self.maze_seed, "maze_seed", min_value=0)
        n_cells = g * g
        nl = _validate_int_range(self.n_landmarks, "n_landmarks", min_value=2, max_value=n_cells)
        wl = _validate_int_range(self.walk_length, "walk_length", min_value=2)
        nf = _validate_int_range(self.n_fourier_freqs, "n_fourier_freqs", min_value=1)

        object.__setattr__(self, "grid_size", g)
        object.__setattr__(self, "braid_ratio", b)
        object.__setattr__(self, "maze_seed", s)
        object.__setattr__(self, "n_landmarks", nl)
        object.__setattr__(self, "walk_length", wl)
        object.__setattr__(self, "n_fourier_freqs", nf)

    @property
    def n_total_cells(self) -> int:
        return self.grid_size * self.grid_size

    def to_dict(self) -> dict[str, Any]:
        return {
            "grid_size": self.grid_size,
            "braid_ratio": self.braid_ratio,
            "maze_seed": self.maze_seed,
            "n_landmarks": self.n_landmarks,
            "walk_length": self.walk_length,
            "n_fourier_freqs": self.n_fourier_freqs,
        }


@dataclass(frozen=True)
class MazeTopology:
    """Immutable generated maze graph, exact geodesic distances, and structural metrics."""

    params: MazeParams
    passable: np.ndarray  # (G, G, 4) bool, read-only
    dist_matrix: np.ndarray  # (G^2, G^2) int32, read-only
    landmarks: np.ndarray  # (L,) int64, read-only
    landmark_distances: np.ndarray  # (G^2, L) float32 in [0, 1], read-only
    diameter: int
    n_undirected_edges: int
    n_connected_components: int
    betti_1: int
    dead_end_ratio: float
    mean_detour_ratio: float


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, copy=True)
    out.setflags(write=False)
    return out


def _generate_spanning_tree_prims(grid_size: int, rng: np.random.Generator) -> np.ndarray:
    """Build a deterministic spanning tree on a G x G grid via Randomized Prim's algorithm."""
    g = grid_size
    n_cells = g * g
    passable = np.zeros((g, g, 4), dtype=bool)
    visited = np.zeros(n_cells, dtype=bool)

    start = int(rng.integers(0, n_cells))
    visited[start] = True
    sr, sc = divmod(start, g)

    frontier: list[tuple[int, int, int]] = []
    for d, (dr, dc) in enumerate(DIR_DELTAS):
        nr, nc = sr + dr, sc + dc
        if 0 <= nr < g and 0 <= nc < g:
            frontier.append((start, nr * g + nc, d))

    while frontier:
        idx = int(rng.integers(0, len(frontier)))
        u, v, d = frontier[idx]
        frontier[idx] = frontier[-1]
        frontier.pop()

        if visited[v]:
            continue
        visited[v] = True
        ur, uc = divmod(u, g)
        vr, vc = divmod(v, g)
        passable[ur, uc, d] = True
        passable[vr, vc, OPPOSITE_DIR[d]] = True

        for nd, (dr, dc) in enumerate(DIR_DELTAS):
            nr, nc = vr + dr, vc + dc
            if 0 <= nr < g and 0 <= nc < g:
                nv = nr * g + nc
                if not visited[nv]:
                    frontier.append((v, nv, nd))

    return passable


def _apply_braiding(
    passable: np.ndarray,
    braid_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Deterministically open closed walls with dead-end priority so betti_1 rises monotonically.

    The wall-opening order depends only on the spanning tree and ``rng`` (never on
    ``braid_ratio``), so increasing ``braid_ratio`` opens a strict superset of walls.
    """
    out = np.array(passable, copy=True)
    if braid_ratio <= 0.0:
        return out

    g = int(out.shape[0])
    # Collect all closed undirected internal walls as canonical (u, v, d_from_u) with u < v.
    all_closed: list[tuple[int, int, int]] = []
    for r in range(g):
        for c in range(g):
            u = r * g + c
            if r + 1 < g and not out[r, c, DIR_S]:
                all_closed.append((u, (r + 1) * g + c, DIR_S))
            if c + 1 < g and not out[r, c, DIR_E]:
                all_closed.append((u, r * g + (c + 1), DIR_E))

    n_closed = len(all_closed)
    if n_closed == 0:
        return out

    # Prioritize one closed wall per dead-end cell (degree == 1 in the spanning tree).
    degrees = np.sum(out, axis=2)  # (G, G)
    dead_ends: list[tuple[int, int]] = [
        (r, c) for r in range(g) for c in range(g) if int(degrees[r, c]) == 1
    ]
    if dead_ends:
        de_order = rng.permutation(len(dead_ends))
    else:
        de_order = np.empty(0, dtype=np.int64)

    dead_end_walls: list[tuple[int, int, int]] = []
    seen_walls: set[tuple[int, int]] = set()
    for de_idx in de_order:
        r, c = dead_ends[int(de_idx)]
        u = r * g + c
        candidates: list[tuple[int, int, int]] = []
        for d, (dr, dc) in enumerate(DIR_DELTAS):
            nr, nc = r + dr, c + dc
            if 0 <= nr < g and 0 <= nc < g and not out[r, c, d]:
                v = nr * g + nc
                edge_key = (u, v) if u < v else (v, u)
                if edge_key not in seen_walls:
                    if u < v:
                        candidates.append((u, v, d))
                    else:
                        candidates.append((v, u, OPPOSITE_DIR[d]))
        if candidates:
            pick = candidates[int(rng.integers(0, len(candidates)))]
            seen_walls.add((pick[0], pick[1]))
            dead_end_walls.append(pick)

    remaining_walls = [w for w in all_closed if (w[0], w[1]) not in seen_walls]
    if remaining_walls:
        rem_order = rng.permutation(len(remaining_walls))
        remaining_shuffled = [remaining_walls[int(i)] for i in rem_order]
    else:
        remaining_shuffled = []

    ordered_walls = dead_end_walls + remaining_shuffled
    n_open = int(round(braid_ratio * len(ordered_walls)))
    if braid_ratio > 0.0 and n_open == 0:
        n_open = 1
    n_open = min(n_open, len(ordered_walls))

    for u, v, d in ordered_walls[:n_open]:
        ur, uc = divmod(u, g)
        vr, vc = divmod(v, g)
        out[ur, uc, d] = True
        out[vr, vc, OPPOSITE_DIR[d]] = True

    return out


def _build_adjacency_list(passable: np.ndarray) -> list[list[int]]:
    g = int(passable.shape[0])
    adj: list[list[int]] = [[] for _ in range(g * g)]
    for r in range(g):
        row_base = r * g
        for c in range(g):
            u = row_base + c
            nbrs = adj[u]
            if passable[r, c, DIR_N]:
                nbrs.append(u - g)
            if passable[r, c, DIR_S]:
                nbrs.append(u + g)
            if passable[r, c, DIR_E]:
                nbrs.append(u + 1)
            if passable[r, c, DIR_W]:
                nbrs.append(u - 1)
    return adj


def _all_pairs_bfs(adj: list[list[int]]) -> tuple[np.ndarray, int]:
    """Compute exact all-pairs shortest-path distances and connected-component count."""
    n = len(adj)
    dist_mat = np.full((n, n), -1, dtype=np.int32)
    visited_cc = [False] * n
    n_cc = 0

    for src in range(n):
        row = dist_mat[src]
        row[src] = 0
        q: deque[int] = deque([src])
        is_new_cc = not visited_cc[src]
        if is_new_cc:
            n_cc += 1
            visited_cc[src] = True
        while q:
            u = q.popleft()
            du = int(row[u]) + 1
            for v in adj[u]:
                if row[v] == -1:
                    row[v] = du
                    q.append(v)
                    if is_new_cc:
                        visited_cc[v] = True

    return dist_mat, n_cc


def _select_farthest_point_landmarks(dist_matrix: np.ndarray, n_landmarks: int) -> np.ndarray:
    """Deterministic Farthest-Point Sampling with smallest-cell-ID tie-breaking."""
    n = int(dist_matrix.shape[0])
    # First landmark: farthest cell from cell 0 (np.argmax breaks ties by smallest index).
    first = int(np.argmax(dist_matrix[0]))
    landmarks = [first]
    min_dist = dist_matrix[first].astype(np.int64, copy=True)

    for _ in range(1, n_landmarks):
        nxt = int(np.argmax(min_dist))
        landmarks.append(nxt)
        min_dist = np.minimum(min_dist, dist_matrix[nxt])

    if len(set(landmarks)) != n_landmarks:
        raise RuntimeError("Farthest-point sampling produced duplicate landmarks.")
    return np.asarray(landmarks, dtype=np.int64)


def build_maze_topology(params: MazeParams) -> MazeTopology:
    """Construct the complete deterministic ``MazeTopology`` for ``params``."""
    if not isinstance(params, MazeParams):
        raise ValueError("params must be a MazeParams instance.")

    g = params.grid_size
    n_cells = g * g
    rng_tree = np.random.default_rng(params.maze_seed)
    tree_passable = _generate_spanning_tree_prims(g, rng_tree)

    # Separate deterministic RNG stream for braiding so tree generation is unaffected.
    rng_braid = np.random.default_rng(params.maze_seed + 1000003)
    passable = _apply_braiding(tree_passable, params.braid_ratio, rng_braid)

    adj = _build_adjacency_list(passable)
    dist_matrix, n_cc = _all_pairs_bfs(adj)
    if bool(np.any(dist_matrix < 0)):
        raise RuntimeError("Generated maze is disconnected; all cells must be reachable.")

    diameter = int(np.max(dist_matrix))
    # Undirected edge count = sum of degrees / 2.
    degrees = np.sum(passable, axis=2).reshape(-1)
    n_undirected_edges = int(np.sum(degrees) // 2)
    betti_1 = int(n_undirected_edges - n_cells + n_cc)
    dead_end_ratio = float(np.mean(degrees == 1))

    # Exact mean detour ratio E[d_M(u, v) / ||x_u - x_v||_1] over all unordered pairs u < v.
    cell_ids = np.arange(n_cells, dtype=np.int32)
    rows = cell_ids // g
    cols = cell_ids % g
    iu, iv = np.triu_indices(n_cells, k=1)
    manhattan = np.abs(rows[iu] - rows[iv]) + np.abs(cols[iu] - cols[iv])
    geodesic = dist_matrix[iu, iv]
    mean_detour_ratio = float(np.mean(geodesic.astype(np.float64) / manhattan.astype(np.float64)))

    landmarks = _select_farthest_point_landmarks(dist_matrix, params.n_landmarks)
    denom = float(max(diameter, 1))
    landmark_distances = (dist_matrix[:, landmarks].astype(np.float64) / denom).astype(np.float32)

    return MazeTopology(
        params=params,
        passable=_freeze_array(passable),
        dist_matrix=_freeze_array(dist_matrix),
        landmarks=_freeze_array(landmarks),
        landmark_distances=_freeze_array(landmark_distances),
        diameter=diameter,
        n_undirected_edges=n_undirected_edges,
        n_connected_components=n_cc,
        betti_1=betti_1,
        dead_end_ratio=dead_end_ratio,
        mean_detour_ratio=mean_detour_ratio,
    )


def build_distance_knn(
    primary_dist: np.ndarray,
    tiebreak_dist: np.ndarray | None,
    *,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic k-NN ``(neighbors, weights)`` from a pairwise distance matrix.

    Tie-breaking order: ``primary_dist`` -> ``tiebreak_dist`` (if provided) -> index ascending.
    Weights are strictly positive finite ``exp(-d / median_scale)``.
    """
    n = int(primary_dist.shape[0])
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k must be a positive integer (got {k!r}).")
    k_val = int(k)
    if k_val <= 0 or k_val >= n:
        raise ValueError(f"k ({k_val}) must satisfy 1 <= k < n ({n}).")

    neighbors = np.empty((n, k_val), dtype=np.int64)
    knn_dists = np.empty((n, k_val), dtype=np.float64)
    all_idx = np.arange(n, dtype=np.int64)

    for i in range(n):
        p_row = primary_dist[i].astype(np.float64, copy=True)
        p_row[i] = np.inf
        if tiebreak_dist is not None:
            t_row = tiebreak_dist[i].astype(np.float64, copy=True)
            t_row[i] = np.inf
            order = np.lexsort((all_idx, t_row, p_row))
        else:
            order = np.lexsort((all_idx, p_row))
        chosen = order[:k_val]
        neighbors[i] = chosen
        knn_dists[i] = primary_dist[i, chosen]

    positive_dists = knn_dists[knn_dists > 0.0]
    scale = float(np.median(positive_dists)) if positive_dists.size > 0 else 1.0
    if not math.isfinite(scale) or scale <= 0.0:
        scale = 1.0

    weights = np.exp(-knn_dists / scale).astype(np.float64)
    weights = np.maximum(weights, 1e-12)
    return neighbors, weights
