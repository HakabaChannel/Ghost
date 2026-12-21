"""Topology-destroying edge-rewiring null GhostGraph generators (M7C-3, R7C3-1).

Provides permutation-sensitive null controls that destroy local neighborhood clustering
and normalized Laplacian spectra while strictly preserving node count, edge count,
and the edge-weight multiset:

- ``mode="erdos_renyi"``: Uniform random directed simple-graph rewiring without
  self-loops or duplicate directed edges.
- ``mode="degree_preserving"``: Maslov-Sneppen directed double-edge swaps preserving
  every node's exact in-degree and out-degree while breaking local clustering.

Strictly domain-agnostic:
- Pure NumPy + Python standard library only.
- ZERO imports from ``ghost.worlds`` or ``scipy``.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from ghost.core.types import GhostGraph

RewireMode = Literal["erdos_renyi", "degree_preserving"]
_VALID_MODES: tuple[str, ...] = ("erdos_renyi", "degree_preserving")


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer (got {value!r}).")
    ival = int(value)
    if ival < 0:
        raise ValueError(f"{name} must be >= 0 (got {ival}).")
    return ival


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer (got {value!r}).")
    ival = int(value)
    if ival <= 0:
        raise ValueError(f"{name} must be > 0 (got {ival}).")
    return ival


def _rewire_erdos_renyi(
    n_nodes: int,
    n_edges: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample ``n_edges`` distinct directed non-self-loop edges uniformly at random."""
    max_edges = n_nodes * (n_nodes - 1)
    if n_edges > max_edges:
        raise ValueError(
            f"n_edges ({n_edges}) exceeds maximum directed simple-graph edges "
            f"n_nodes * (n_nodes - 1) = {max_edges}."
        )
    # Bijection from [0, n_nodes * (n_nodes - 1)) to all ordered pairs (u, v) with u != v.
    flat_indices = rng.choice(max_edges, size=n_edges, replace=False).astype(np.int64)
    stride = n_nodes - 1
    u = flat_indices // stride
    v_raw = flat_indices % stride
    v = v_raw + (v_raw >= u).astype(np.int64)
    return np.stack([u, v], axis=1).astype(np.int64)


def _rewire_degree_preserving(
    orig_adj: np.ndarray,
    n_swaps_factor: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Perform Maslov-Sneppen directed double-edge swaps preserving in/out degrees."""
    n_edges = int(orig_adj.shape[0])
    edges: list[tuple[int, int]] = [(int(u), int(v)) for u, v in orig_adj]
    edge_set: set[tuple[int, int]] = set(edges)
    if len(edge_set) != n_edges:
        raise ValueError(
            "Input GhostGraph contains duplicate directed edges; degree-preserving "
            "simple-graph rewiring requires unique directed edges."
        )
    if n_edges < 2:
        return np.asarray(edges, dtype=np.int64)

    n_attempts = max(1, n_swaps_factor * n_edges)
    # Pre-draw candidate edge-index pairs in batches for speed while staying deterministic.
    batch_size = min(n_attempts, 4096)
    remaining = n_attempts
    while remaining > 0:
        cur = min(remaining, batch_size)
        i_arr = rng.integers(0, n_edges, size=cur)
        j_arr = rng.integers(0, n_edges - 1, size=cur)
        j_arr = j_arr + (j_arr >= i_arr)

        for k in range(cur):
            idx_a = int(i_arr[k])
            idx_b = int(j_arr[k])
            u, v = edges[idx_a]
            x, y = edges[idx_b]

            # Reject self-loops or degenerate swaps.
            if u == y or x == v or u == x or v == y:
                continue
            cand_a = (u, y)
            cand_b = (x, v)
            if cand_a in edge_set or cand_b in edge_set:
                continue

            edge_set.remove((u, v))
            edge_set.remove((x, y))
            edge_set.add(cand_a)
            edge_set.add(cand_b)
            edges[idx_a] = cand_a
            edges[idx_b] = cand_b

        remaining -= cur

    return np.asarray(edges, dtype=np.int64)


def make_rewired_null_ghost(
    ghost_graph: GhostGraph,
    seed: int,
    *,
    mode: RewireMode = "erdos_renyi",
    n_swaps_factor: int = 10,
) -> GhostGraph:
    """Create a topology-destroying edge-rewired null ``GhostGraph``.

    Unlike ``make_shuffled_null_ghost`` (which produces an isomorphic node-permuted graph
    that appears identical to a permutation-invariant ``GhostConditioner``), this function
    rewires edge endpoints so local clustering and normalized Laplacian spectra are broken
    while preserving:

    - ``world_id``, ``anchor_ids``, ``source_ids``
    - ``n_anchors`` and exact directed edge count ``n_edges``
    - Zero self-loops and zero duplicate directed edges
    - Exact multiset of ``edge_weights`` (randomly reassigned across rewired edges)
    - Strict determinism for a given ``seed``
    """
    if not isinstance(ghost_graph, GhostGraph):
        raise ValueError("ghost_graph must be a GhostGraph instance.")
    seed_val = _validate_non_negative_int(seed, "seed")
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES!r} (got {mode!r}).")
    swaps_factor = _validate_positive_int(n_swaps_factor, "n_swaps_factor")

    n_nodes = ghost_graph.n_anchors
    n_edges = ghost_graph.n_edges
    if n_nodes < 2:
        raise ValueError("ghost_graph must have at least 2 anchors to rewire.")

    rng = np.random.default_rng(seed_val)
    orig_adj = np.asarray(ghost_graph.adjacency_indices, dtype=np.int64)
    orig_weights = np.asarray(ghost_graph.edge_weights, dtype=np.float64)

    if mode == "erdos_renyi":
        rewired_adj = _rewire_erdos_renyi(n_nodes, n_edges, rng)
    else:
        rewired_adj = _rewire_degree_preserving(orig_adj, swaps_factor, rng)

    rewired_weights = rng.permutation(orig_weights).astype(np.float64)

    return GhostGraph(
        world_id=ghost_graph.world_id,
        anchor_ids=ghost_graph.anchor_ids,
        source_ids=ghost_graph.source_ids,
        adjacency_indices=rewired_adj,
        edge_weights=rewired_weights,
        null_baseline_mean=ghost_graph.null_baseline_mean,
        null_baseline_std=ghost_graph.null_baseline_std,
        calibrated_alignment_score=0.0,
    )
