"""Pure-Python/NumPy finite group algebra, exact Cayley BFS distances, and unique-word pool.

Strictly uses ONLY Python standard library and ``numpy`` (no ``torch``, ``scipy``,
``pickle``, ``matplotlib``, or bare ``assert`` statements).
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

ALLOWED_GROUP_FAMILIES: tuple[str, ...] = (
    "dihedral",
    "dihedral_abelian_prism",
    "cyclic",
    "symmetric_s4",
    "symmetric_s4_cyclic",
    "symmetric_s5",
)

PAD_TOKEN: int = 0
DEFAULT_MAX_VOCAB: int = 6  # 0=PAD, 1..5=generators (unified across all 6 families)
DEFAULT_GHOST_RESERVE: int = 160
GHOST_STATE_SAMPLING_VERSION: str = "dispersed_thinning_v2"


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


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, copy=True)
    out.setflags(write=False)
    return out


def _compute_group_order(family: str, order_n: int, cyclic_order: int) -> int:
    if family in ("dihedral", "dihedral_abelian_prism"):
        return 2 * order_n
    if family == "cyclic":
        return order_n
    if family == "symmetric_s4":
        return 24
    if family == "symmetric_s4_cyclic":
        return 24 * cyclic_order
    if family == "symmetric_s5":
        return 120
    raise ValueError(f"Unsupported group_family: {family!r}.")


def _compute_n_generators(family: str, extra_rot_step: int | None) -> int:
    if family in ("dihedral", "dihedral_abelian_prism"):
        return 5 if extra_rot_step is not None else 3
    if family == "cyclic":
        return 4 if extra_rot_step is not None else 2
    if family == "symmetric_s4":
        return 3
    if family == "symmetric_s4_cyclic":
        return 5
    if family == "symmetric_s5":
        return 3
    raise ValueError(f"Unsupported group_family: {family!r}.")


@dataclass(frozen=True)
class FiniteGroupParams:
    """Frozen configuration parameters for ``FiniteGroupWorld``."""

    group_family: str = "dihedral"
    order_n: int = 80
    cyclic_order: int = 7
    extra_rot_step: int | None = None
    seq_len: int = 16
    world_seed: int = 42
    pool_size: int = 3200
    max_vocab: int = DEFAULT_MAX_VOCAB
    ghost_reserve_size: int = DEFAULT_GHOST_RESERVE
    ensure_transition_cover: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.group_family, str)
            or self.group_family not in ALLOWED_GROUP_FAMILIES
        ):
            raise ValueError(
                f"group_family must be one of {ALLOWED_GROUP_FAMILIES} "
                f"(got {self.group_family!r})."
            )
        order_n = _validate_int_range(self.order_n, "order_n", min_value=3)
        cyclic_order = _validate_int_range(self.cyclic_order, "cyclic_order", min_value=2)
        seq_len = _validate_int_range(self.seq_len, "seq_len", min_value=2)
        world_seed = _validate_int_range(self.world_seed, "world_seed", min_value=0)
        pool_size = _validate_int_range(self.pool_size, "pool_size", min_value=1)
        max_vocab = _validate_int_range(self.max_vocab, "max_vocab", min_value=3)
        ghost_reserve_size = _validate_int_range(
            self.ghost_reserve_size, "ghost_reserve_size", min_value=1
        )
        if not isinstance(self.ensure_transition_cover, bool):
            raise ValueError(
                f"ensure_transition_cover must be a bool (got {self.ensure_transition_cover!r})."
            )

        extra_step: int | None = None
        if self.extra_rot_step is not None:
            if self.group_family not in ("dihedral", "dihedral_abelian_prism", "cyclic"):
                raise ValueError(
                    f"extra_rot_step is only supported for dihedral/dihedral_abelian_prism/cyclic "
                    f"(got group_family={self.group_family!r})."
                )
            extra_step = _validate_int_range(
                self.extra_rot_step, "extra_rot_step", min_value=2, max_value=order_n - 1
            )
            if extra_step * 2 == order_n:
                raise ValueError(
                    f"extra_rot_step ({extra_step}) must not equal order_n / 2 ({order_n / 2}) "
                    "so forward and inverse generators stay distinct."
                )

        n_gen = _compute_n_generators(self.group_family, extra_step)
        if n_gen + 1 > max_vocab:
            raise ValueError(
                f"max_vocab ({max_vocab}) must be >= n_generators + 1 ({n_gen + 1}) "
                f"for group_family={self.group_family!r}."
            )

        object.__setattr__(self, "group_family", self.group_family)
        object.__setattr__(self, "order_n", order_n)
        object.__setattr__(self, "cyclic_order", cyclic_order)
        object.__setattr__(self, "extra_rot_step", extra_step)
        object.__setattr__(self, "seq_len", seq_len)
        object.__setattr__(self, "world_seed", world_seed)
        object.__setattr__(self, "pool_size", pool_size)
        object.__setattr__(self, "max_vocab", max_vocab)
        object.__setattr__(self, "ghost_reserve_size", ghost_reserve_size)
        object.__setattr__(self, "ensure_transition_cover", self.ensure_transition_cover)

    @property
    def n_total_states(self) -> int:
        return _compute_group_order(self.group_family, self.order_n, self.cyclic_order)

    @property
    def n_generators(self) -> int:
        return _compute_n_generators(self.group_family, self.extra_rot_step)

    @property
    def vocab_size(self) -> int:
        """Unified vocabulary size: ``0=PAD``, ``1..max_vocab-1=generators``."""
        return self.max_vocab

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_family": self.group_family,
            "order_n": self.order_n,
            "cyclic_order": self.cyclic_order,
            "extra_rot_step": self.extra_rot_step,
            "seq_len": self.seq_len,
            "world_seed": self.world_seed,
            "pool_size": self.pool_size,
            "max_vocab": self.max_vocab,
            "ghost_reserve_size": self.ghost_reserve_size,
            "ensure_transition_cover": self.ensure_transition_cover,
            "n_total_states": self.n_total_states,
            "n_generators": self.n_generators,
            "vocab_size": self.vocab_size,
        }


def _perm_mul(p: tuple[int, ...], q: tuple[int, ...]) -> tuple[int, ...]:
    """Compose permutations ``(p * q)(i) = p[q[i]]``."""
    return tuple(p[qi] for qi in q)


def _perm_inv(p: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(p)
    for idx, val in enumerate(p):
        inv[val] = idx
    return tuple(inv)


def _build_group_structure(
    params: FiniteGroupParams,
) -> tuple[
    tuple[Any, ...],
    tuple[str, ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Build exact group elements, action labels, right-action mul_table, inv_table, rot_k, flip_f.

    ``elements[0]`` is ALWAYS the group identity ``e``.
    ``mul_table[g, a]`` is the state index of ``multiply(g, gen[a])``.
    ``inv_action[a]`` is the generator index of ``gen[a]^{-1}``.
    """
    fam = params.group_family
    n = params.order_n
    m_ext = params.extra_rot_step

    if fam in ("dihedral", "dihedral_abelian_prism"):
        # Canonical elements: (k, f) with k in [0, n), f in {0, 1}.
        # Index: f * n + k, so (0, 0) is index 0 (identity).
        elements_list: list[Any] = [(k, f) for f in (0, 1) for k in range(n)]
        elem_to_idx: dict[Any, int] = {e: idx for idx, e in enumerate(elements_list)}

        def _mul(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
            k1, f1 = a
            k2, f2 = b
            if fam == "dihedral":
                # (r^k1 s^f1)(r^k2 s^f2) = r^(k1 + (-1)^f1 * k2) s^(f1 ^ f2)
                dk = k2 if f1 == 0 else -k2
                return ((k1 + dk) % n, f1 ^ f2)
            # Abelian prism Z_n x Z_2: identical undirected Cayley graph, zero commutator
            return ((k1 + k2) % n, f1 ^ f2)

        if fam == "dihedral":
            if m_ext is not None:
                gens: list[tuple[int, int]] = [
                    (1, 0),
                    (n - 1, 0),
                    (m_ext, 0),
                    (n - m_ext, 0),
                    (0, 1),
                ]
                labels: tuple[str, ...] = ("r", "r_inv", f"r{m_ext}", f"r{m_ext}_inv", "s")
                inv_action = np.asarray([1, 0, 3, 2, 4], dtype=np.int64)
            else:
                gens = [(1, 0), (n - 1, 0), (0, 1)]
                labels = ("r", "r_inv", "s")
                inv_action = np.asarray([1, 0, 2], dtype=np.int64)
        else:
            if m_ext is not None:
                gens = [
                    (1, 0),
                    (n - 1, 0),
                    (m_ext, 0),
                    (n - m_ext, 0),
                    (0, 1),
                ]
                labels = ("a", "a_inv", f"a{m_ext}", f"a{m_ext}_inv", "b")
                inv_action = np.asarray([1, 0, 3, 2, 4], dtype=np.int64)
            else:
                gens = [(1, 0), (n - 1, 0), (0, 1)]
                labels = ("a", "a_inv", "b")
                inv_action = np.asarray([1, 0, 2], dtype=np.int64)

        rot_k = np.asarray([e[0] for e in elements_list], dtype=np.int64)
        flip_f = np.asarray([e[1] for e in elements_list], dtype=np.int64)

    elif fam == "cyclic":
        elements_list = list(range(n))
        elem_to_idx = {e: idx for idx, e in enumerate(elements_list)}

        def _mul(a: int, b: int) -> int:  # type: ignore[misc]
            return (a + b) % n

        if m_ext is not None:
            gens = [1, n - 1, m_ext, n - m_ext]  # type: ignore[assignment]
            labels = ("g1", "g1_inv", f"g{m_ext}", f"g{m_ext}_inv")
            inv_action = np.asarray([1, 0, 3, 2], dtype=np.int64)
        else:
            gens = [1, n - 1]  # type: ignore[assignment]
            labels = ("g1", "g1_inv")
            inv_action = np.asarray([1, 0], dtype=np.int64)

        rot_k = np.asarray(elements_list, dtype=np.int64)
        flip_f = np.zeros(n, dtype=np.int64)

    elif fam == "symmetric_s4":
        elements_list = list(itertools.permutations(range(4)))
        elem_to_idx = {e: idx for idx, e in enumerate(elements_list)}

        def _mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:  # type: ignore[misc]
            return _perm_mul(a, b)

        swap_01 = (1, 0, 2, 3)
        cyc_4 = (1, 2, 3, 0)
        cyc_4_inv = _perm_inv(cyc_4)
        gens = [swap_01, cyc_4, cyc_4_inv]  # type: ignore[assignment]
        labels = ("swap_01", "cyc_4", "cyc_4_inv")
        inv_action = np.asarray([0, 2, 1], dtype=np.int64)
        rot_k = np.arange(len(elements_list), dtype=np.int64)
        flip_f = np.zeros(len(elements_list), dtype=np.int64)

    elif fam == "symmetric_s4_cyclic":
        m_cyc = params.cyclic_order
        s4_elems = list(itertools.permutations(range(4)))
        elements_list = [(p, c) for p in s4_elems for c in range(m_cyc)]
        elem_to_idx = {e: idx for idx, e in enumerate(elements_list)}

        def _mul(  # type: ignore[misc]
            a: tuple[tuple[int, ...], int],
            b: tuple[tuple[int, ...], int],
        ) -> tuple[tuple[int, ...], int]:
            return (_perm_mul(a[0], b[0]), (a[1] + b[1]) % m_cyc)

        id_s4 = (0, 1, 2, 3)
        swap_01 = (1, 0, 2, 3)
        cyc_4 = (1, 2, 3, 0)
        cyc_4_inv = _perm_inv(cyc_4)
        gens = [  # type: ignore[assignment]
            (swap_01, 0),
            (cyc_4, 0),
            (cyc_4_inv, 0),
            (id_s4, 1),
            (id_s4, m_cyc - 1),
        ]
        labels = ("swap_01", "cyc_4", "cyc_4_inv", "z_pos", "z_neg")
        inv_action = np.asarray([0, 2, 1, 4, 3], dtype=np.int64)
        rot_k = np.asarray([e[1] for e in elements_list], dtype=np.int64)
        flip_f = np.zeros(len(elements_list), dtype=np.int64)

    elif fam == "symmetric_s5":
        elements_list = list(itertools.permutations(range(5)))
        elem_to_idx = {e: idx for idx, e in enumerate(elements_list)}

        def _mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:  # type: ignore[misc]
            return _perm_mul(a, b)

        swap_01 = (1, 0, 2, 3, 4)
        cyc_5 = (1, 2, 3, 4, 0)
        cyc_5_inv = _perm_inv(cyc_5)
        gens = [swap_01, cyc_5, cyc_5_inv]  # type: ignore[assignment]
        labels = ("swap_01", "cyc_5", "cyc_5_inv")
        inv_action = np.asarray([0, 2, 1], dtype=np.int64)
        rot_k = np.arange(len(elements_list), dtype=np.int64)
        flip_f = np.zeros(len(elements_list), dtype=np.int64)

    else:
        raise ValueError(f"Unsupported group_family: {fam!r}.")

    n_states = len(elements_list)
    n_gens = len(gens)
    mul_table = np.empty((n_states, n_gens), dtype=np.int64)
    for g_idx, g_elem in enumerate(elements_list):
        for a_idx, gen_elem in enumerate(gens):
            mul_table[g_idx, a_idx] = elem_to_idx[_mul(g_elem, gen_elem)]

    return tuple(elements_list), labels, mul_table, inv_action, rot_k, flip_f


def _compute_all_pairs_cayley_distances(
    mul_table: np.ndarray,
) -> tuple[np.ndarray, list[list[int]]]:
    """Compute exact undirected Cayley graph all-pairs shortest-path distances via BFS."""
    n_states, n_gens = mul_table.shape
    adj: list[list[int]] = []
    for u in range(n_states):
        nbrs: list[int] = []
        seen_u: set[int] = set()
        for a in range(n_gens):
            v = int(mul_table[u, a])
            if v != u and v not in seen_u:
                seen_u.add(v)
                nbrs.append(v)
        adj.append(nbrs)

    # Ensure undirected symmetry (holds whenever generator set is inverse-closed).
    adj_sets = [set(nbrs) for nbrs in adj]
    for u in range(n_states):
        for v in adj[u]:
            adj_sets[v].add(u)
    undir_adj = [sorted(s) for s in adj_sets]

    dist = np.full((n_states, n_states), -1, dtype=np.int32)
    for src in range(n_states):
        dist[src, src] = 0
        q: deque[int] = deque([src])
        while q:
            cur = q.popleft()
            next_d = int(dist[src, cur]) + 1
            for nxt in undir_adj[cur]:
                if dist[src, nxt] == -1:
                    dist[src, nxt] = next_d
                    q.append(nxt)

    if bool(np.any(dist < 0)):
        raise RuntimeError("Cayley graph is disconnected; generators do not generate the full group.")
    return dist, undir_adj


def _sample_connected_group_states(
    undir_adj: list[list[int]],
    dist_from_id: np.ndarray,
    *,
    n_select: int,
    max_dist: int,
    rng: np.random.Generator,
) -> list[int]:
    """Sample a connected BFS subset of exact size ``n_select`` starting at identity ``0``."""
    n_states = len(undir_adj)
    reachable_count = int(np.sum(dist_from_id <= max_dist))
    if reachable_count < n_select:
        max_d = int(np.max(dist_from_id))
        raise ValueError(
            f"seq_len={max_dist} reaches only {reachable_count}/{n_states} states "
            f"(needed {n_select}; full group diameter={max_d}). Increase seq_len."
        )

    selected: list[int] = [0]
    seen: set[int] = {0}
    frontier: list[int] = []
    frontier_set: set[int] = set()

    def _push(node: int) -> None:
        nbrs = [nxt for nxt in undir_adj[node] if nxt not in seen and nxt not in frontier_set and int(dist_from_id[nxt]) <= max_dist]
        if nbrs:
            order = rng.permutation(len(nbrs))
            for idx in order:
                nxt = nbrs[int(idx)]
                frontier.append(nxt)
                frontier_set.add(nxt)

    _push(0)
    while len(selected) < n_select:
        if not frontier:
            raise RuntimeError(
                f"Connected frontier exhausted at {len(selected)}/{n_select} states."
            )
        window = min(len(frontier), max(4, len(undir_adj[0]) * 2))
        pick_idx = int(rng.integers(0, window))
        node = frontier.pop(pick_idx)
        frontier_set.discard(node)
        selected.append(node)
        seen.add(node)
        _push(node)

    return selected


def _sample_dispersed_connected_group_states(
    undir_adj: list[list[int]],
    dist_matrix: np.ndarray,
    *,
    n_select: int,
    max_dist: int,
    rng: np.random.Generator,
) -> list[int]:
    """Select ``n_select`` reachable states via Farthest-Point Dispersed Thinning.

    When ``|reachable| > n_select``, drops ``|reachable| - n_select`` non-identity states
    maximally dispersed in exact Cayley distance ``dist_matrix`` to avoid contiguous
    antipodal holes (preserving S^1/manifold topology), verifying induced undirected
    Cayley connectivity (falling back to BFS only if disconnected).
    """
    n_states = len(undir_adj)
    dist_from_id = dist_matrix[0]
    reachable = [s for s in range(n_states) if int(dist_from_id[s]) <= max_dist]
    if len(reachable) < n_select:
        max_d = int(np.max(dist_from_id))
        raise ValueError(
            f"seq_len={max_dist} reaches only {len(reachable)}/{n_states} states "
            f"(needed {n_select}; full group diameter={max_d}). Increase seq_len."
        )
    if len(reachable) == n_select:
        return list(reachable)

    n_drop = len(reachable) - n_select
    candidates = [s for s in reachable if s != 0]
    if n_drop > len(candidates):
        raise ValueError(
            f"Cannot drop {n_drop} states from {len(candidates)} non-identity reachable states."
        )

    cand_arr = np.asarray(candidates, dtype=np.int64)
    n_cand = int(cand_arr.shape[0])
    dropped_mask = np.zeros(n_cand, dtype=bool)
    dropped_set: set[int] = set()

    # 1st dropped state: farthest from identity 0 in exact Cayley distance.
    d0_cands = dist_from_id[cand_arr]
    max_d0 = int(np.max(d0_cands))
    ties = np.flatnonzero(d0_cands == max_d0)
    pick_pos = int(ties[int(rng.integers(0, ties.size))])
    dropped_mask[pick_pos] = True
    first_dropped = int(cand_arr[pick_pos])
    dropped_set.add(first_dropped)
    min_dist_to_dropped = dist_matrix[first_dropped, cand_arr].astype(np.int32, copy=True)

    # Subsequent dropped states: maximize minimum Cayley distance to already-dropped set.
    for _ in range(1, n_drop):
        avail_idx = np.flatnonzero(~dropped_mask)
        avail_dists = min_dist_to_dropped[avail_idx]
        max_d = int(np.max(avail_dists))
        ties = avail_idx[avail_dists == max_d]
        pick_pos = int(ties[int(rng.integers(0, ties.size))])
        dropped_mask[pick_pos] = True
        picked_state = int(cand_arr[pick_pos])
        dropped_set.add(picked_state)
        min_dist_to_dropped = np.minimum(
            min_dist_to_dropped, dist_matrix[picked_state, cand_arr]
        )

    selected = [s for s in reachable if s not in dropped_set]
    if len(selected) != n_select:
        raise RuntimeError(
            f"Dispersed thinning produced {len(selected)} states instead of {n_select}."
        )

    # Verify induced undirected Cayley subgraph connectivity (n_cc == 1).
    selected_set = set(selected)
    visited: set[int] = {selected[0]}
    queue: deque[int] = deque([selected[0]])
    while queue:
        cur = queue.popleft()
        for nxt in undir_adj[cur]:
            if nxt in selected_set and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    if len(visited) == len(selected):
        return selected

    return _sample_connected_group_states(
        undir_adj,
        dist_from_id,
        n_select=n_select,
        max_dist=max_dist,
        rng=rng,
    )


def _generate_word_for_state(
    target_state: int,
    *,
    mul_table: np.ndarray,
    dist_matrix: np.ndarray,
    seq_len: int,
    rng: np.random.Generator,
    prefer_long: bool = False,
) -> np.ndarray:
    """Generate a valid left-padded generator word ``(seq_len,)`` reducing exactly to ``target_state``.

    Uses a random prefix walk followed by a randomized exact shortest-path suffix to
    ``target_state`` guided by ``dist_matrix``, guaranteeing exact group product equality
    ``e * w_1 * ... * w_L == target_state`` on both bipartite and non-bipartite Cayley graphs.
    """
    n_gens = int(mul_table.shape[1])
    d0 = int(dist_matrix[0, target_state])
    if d0 > seq_len:
        raise ValueError(
            f"Target state {target_state} at distance {d0} is unreachable within seq_len={seq_len}."
        )

    slack = seq_len - d0
    if slack == 0:
        eff_pre = 0
    elif prefer_long:
        # Take a longer random prefix so transitions spread broadly across the Cayley graph.
        # Keep trying shorter prefixes if parity/distance overshoots remaining length.
        eff_pre = int(rng.integers(max(0, slack // 2), slack + 1))
    else:
        eff_pre = int(rng.integers(0, slack + 1))

    # Build a random walk of length up to eff_pre that stays within dist(cur, target) <= seq_len - step.
    seq_actions: list[int] = []
    cur = 0
    for step in range(eff_pre):
        rem_after_step = seq_len - (step + 1)
        valid_a = [
            a for a in range(n_gens)
            if int(dist_matrix[int(mul_table[cur, a]), target_state]) <= rem_after_step
        ]
        if not valid_a:
            break
        act = valid_a[int(rng.integers(0, len(valid_a)))]
        seq_actions.append(act)
        cur = int(mul_table[cur, act])

    # Complete with a randomized shortest-path suffix from cur to target_state.
    while cur != target_state:
        d_cur = int(dist_matrix[cur, target_state])
        step_down = [
            a for a in range(n_gens)
            if int(dist_matrix[int(mul_table[cur, a]), target_state]) == d_cur - 1
        ]
        if not step_down:
            raise RuntimeError(
                f"Shortest-path guidance failed from state {cur} to {target_state} (d={d_cur})."
            )
        act = step_down[int(rng.integers(0, len(step_down)))]
        seq_actions.append(act)
        cur = int(mul_table[cur, act])

    out = np.zeros(seq_len, dtype=np.int64)
    if seq_actions:
        toks = np.asarray([a + 1 for a in seq_actions], dtype=np.int64)
        out[seq_len - len(seq_actions) :] = toks
    return out


def reduce_group_word(mul_table: np.ndarray, tokens: np.ndarray) -> int:
    """Execute right-multiplication rollout from identity ``0`` and return final state index."""
    cur = 0
    for raw_tok in tokens:
        tok = int(raw_tok)
        if tok == PAD_TOKEN:
            continue
        act = tok - 1
        if act < 0 or act >= int(mul_table.shape[1]):
            raise ValueError(
                f"Token {tok} out of valid range [0, {int(mul_table.shape[1])}]."
            )
        cur = int(mul_table[cur, act])
    return cur


def _sample_unique_word_exact_dp(
    target_state: int,
    *,
    mul_table: np.ndarray,
    seq_len: int,
    seen_strings: set[tuple[int, ...]],
    rng: np.random.Generator,
    max_dp_draws: int = 500,
) -> np.ndarray | None:
    """Exact backward-DP uniform sampler fallback for tight ``(seq_len, pool_size)`` regimes.

    Only invoked when the fast random-walk generator collides repeatedly. Uses Python
    arbitrary-precision integers so it never overflows on larger ``seq_len``.
    """
    n_states, n_gens = int(mul_table.shape[0]), int(mul_table.shape[1])
    # ways[rem][s] = exact number of words of length `rem` taking s -> target_state.
    ways: list[list[int]] = [[0] * n_states for _ in range(seq_len + 1)]
    ways[0][target_state] = 1
    mul_rows = [[int(mul_table[s, a]) for a in range(n_gens)] for s in range(n_states)]
    for rem in range(1, seq_len + 1):
        prev = ways[rem - 1]
        cur_row = ways[rem]
        for s in range(n_states):
            nxt_list = mul_rows[s]
            total_s = 0
            for nxt in nxt_list:
                total_s += prev[nxt]
            cur_row[s] = total_s

    len_weights = [ways[length][0] for length in range(seq_len + 1)]
    total_ways = sum(len_weights)
    if total_ways == 0:
        return None

    # First try exact uniform DP-weighted draws (exact O(seq_len * n_gens) per draw).
    for _ in range(max_dp_draws):
        r_len = int(rng.integers(0, total_ways))
        chosen_len = 0
        acc = 0
        for length, w in enumerate(len_weights):
            acc += w
            if r_len < acc:
                chosen_len = length
                break
        cur = 0
        seq_actions: list[int] = []
        for rem in range(chosen_len, 0, -1):
            prev = ways[rem - 1]
            nxt_list = mul_rows[cur]
            step_weights = [prev[nxt] for nxt in nxt_list]
            s_tot = sum(step_weights)
            r_act = int(rng.integers(0, s_tot))
            a_acc = 0
            chosen_a = 0
            for a_idx, aw in enumerate(step_weights):
                a_acc += aw
                if r_act < a_acc:
                    chosen_a = a_idx
                    break
            seq_actions.append(chosen_a)
            cur = nxt_list[chosen_a]
        arr = np.zeros(seq_len, dtype=np.int64)
        if seq_actions:
            arr[seq_len - len(seq_actions) :] = np.asarray(
                [a + 1 for a in seq_actions], dtype=np.int64
            )
        key = tuple(int(v) for v in arr)
        if key not in seen_strings:
            seen_strings.add(key)
            return arr

    # Deterministic DFS fallback (longest-first) guarantees finding an unseen word if any exists.
    for target_len in range(seq_len, -1, -1):
        if ways[target_len][0] == 0:
            continue
        stack: list[tuple[int, int, list[int]]] = [(0, target_len, [])]
        while stack:
            state, rem, path = stack.pop()
            if rem == 0:
                if state == target_state:
                    arr = np.zeros(seq_len, dtype=np.int64)
                    if path:
                        arr[seq_len - len(path) :] = np.asarray(
                            [a + 1 for a in path], dtype=np.int64
                        )
                    key = tuple(int(v) for v in arr)
                    if key not in seen_strings:
                        seen_strings.add(key)
                        return arr
                continue
            prev = ways[rem - 1]
            nxt_list = mul_rows[state]
            for a_idx in range(n_gens - 1, -1, -1):
                nxt = nxt_list[a_idx]
                if prev[nxt] > 0:
                    stack.append((nxt, rem - 1, path + [a_idx]))
    return None


def _generate_unique_word(
    target_state: int,
    *,
    mul_table: np.ndarray,
    dist_matrix: np.ndarray,
    seq_len: int,
    seen_strings: set[tuple[int, ...]],
    rng: np.random.Generator,
    prefer_long: bool,
    max_attempts: int = 500,
) -> np.ndarray:
    for attempt in range(max_attempts):
        arr = _generate_word_for_state(
            target_state,
            mul_table=mul_table,
            dist_matrix=dist_matrix,
            seq_len=seq_len,
            rng=rng,
            prefer_long=(prefer_long if attempt < max_attempts // 2 else False),
        )
        key = tuple(int(v) for v in arr)
        if key not in seen_strings:
            seen_strings.add(key)
            return arr
    fallback = _sample_unique_word_exact_dp(
        target_state,
        mul_table=mul_table,
        seq_len=seq_len,
        seen_strings=seen_strings,
        rng=rng,
    )
    if fallback is not None:
        return fallback
    raise RuntimeError(
        f"Failed to generate a unique word for state {target_state} after {max_attempts} attempts "
        f"(seq_len={seq_len}, n_seen={len(seen_strings)})."
    )


def build_distance_knn(
    primary_dist: np.ndarray,
    tiebreak_dist: np.ndarray | None,
    *,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic k-NN ``(neighbors, weights)`` from a pairwise distance matrix."""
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


@dataclass(frozen=True)
class FiniteGroupPool:
    """Immutable finite group state table, exact Cayley distance matrix, and unique-word pool."""

    params: FiniteGroupParams
    elements: tuple[Any, ...]
    action_labels: tuple[str, ...]
    mul_table: np.ndarray  # (n_states, n_generators) int64, read-only
    inv_action: np.ndarray  # (n_generators,) int64, read-only
    dist_matrix: np.ndarray  # (n_states, n_states) int32, read-only
    diameter: int
    tokens: np.ndarray  # (pool_size, seq_len) int64, read-only
    state_indices: np.ndarray  # (pool_size,) int64, read-only
    rot_k: np.ndarray  # (pool_size,) int64, read-only
    flip_f: np.ndarray  # (pool_size,) int64, read-only
    ghost_reserve_ids: np.ndarray  # (n_ghost_reserve,) int64 sorted ascending, read-only
    transition_cover_ids: np.ndarray  # (n_cover,) int64 sorted ascending, read-only


def _record_word_transitions(
    mul_table: np.ndarray,
    tokens: np.ndarray,
    observed_edges: set[tuple[int, int]],
) -> None:
    """Record all ``(state_t, action)`` pairs traversed by left-padded ``tokens``."""
    cur = 0
    for raw_tok in tokens:
        tok = int(raw_tok)
        if tok == PAD_TOKEN:
            continue
        act = tok - 1
        observed_edges.add((cur, act))
        cur = int(mul_table[cur, act])


def _generate_unique_transition_cover_word(
    src_state: int,
    action: int,
    *,
    mul_table: np.ndarray,
    dist_matrix: np.ndarray,
    seq_len: int,
    seen_strings: set[tuple[int, ...]],
    rng: np.random.Generator,
    max_attempts: int = 500,
) -> tuple[np.ndarray, int]:
    """Generate a unique left-padded word of length ``<= seq_len`` traversing ``(src_state, action)``.

    Constructs ``e -> ... -> src_state -> src_state * gen[action]`` with optional random
    prefix slack and optional random suffix slack on retries so uniqueness is preserved
    even when ``seq_len`` is close to ``diameter + 1``.
    """
    n_gens = int(mul_table.shape[1])
    d0 = int(dist_matrix[0, src_state])
    if d0 + 1 > seq_len:
        raise ValueError(
            f"Cannot cover transition ({src_state}, {action}): state distance {d0} "
            f"requires seq_len >= {d0 + 1} (got {seq_len})."
        )
    prefix_budget = seq_len - 1
    target_next = int(mul_table[src_state, action])

    for attempt in range(max_attempts):
        pre_arr = _generate_word_for_state(
            src_state,
            mul_table=mul_table,
            dist_matrix=dist_matrix,
            seq_len=prefix_budget,
            rng=rng,
            prefer_long=(attempt % 3 == 1),
        )
        seq_actions = [int(t) - 1 for t in pre_arr if int(t) != PAD_TOKEN]
        seq_actions.append(int(action))
        cur = target_next

        rem_suffix = seq_len - len(seq_actions)
        if rem_suffix > 0 and attempt > 0:
            # Append random suffix actions on retries to break shortest-word collisions.
            suffix_len = int(rng.integers(1, rem_suffix + 1))
            for _ in range(suffix_len):
                act_s = int(rng.integers(0, n_gens))
                seq_actions.append(act_s)
                cur = int(mul_table[cur, act_s])

        out = np.zeros(seq_len, dtype=np.int64)
        out[seq_len - len(seq_actions) :] = np.asarray(
            [a + 1 for a in seq_actions], dtype=np.int64
        )
        key = tuple(int(v) for v in out)
        if key not in seen_strings:
            seen_strings.add(key)
            return out, cur

    raise RuntimeError(
        f"Failed to generate unique transition-cover word for ({src_state}, {action}) "
        f"after {max_attempts} attempts (seq_len={seq_len}, n_seen={len(seen_strings)})."
    )


def build_group_pool(params: FiniteGroupParams) -> FiniteGroupPool:
    """Construct the deterministic finite group table, Cayley distances, and 0%-duplicate word pool."""
    if not isinstance(params, FiniteGroupParams):
        raise ValueError("params must be a FiniteGroupParams instance.")

    elements, labels, mul_table, inv_action, elem_rot_k, elem_flip_f = _build_group_structure(params)
    dist_matrix, undir_adj = _compute_all_pairs_cayley_distances(mul_table)
    diameter = int(np.max(dist_matrix))
    n_states = len(elements)
    n_gens = int(mul_table.shape[1])

    if params.ensure_transition_cover and params.seq_len < diameter + 1:
        raise ValueError(
            f"ensure_transition_cover=True requires seq_len >= diameter + 1 "
            f"({diameter + 1}), got seq_len={params.seq_len} (group_family={params.group_family!r})."
        )

    rng = np.random.default_rng(params.world_seed)
    rng_ghost = np.random.default_rng(params.world_seed + 1000003)

    n_ghost = min(params.ghost_reserve_size, n_states, params.pool_size)
    ghost_state_idxs = _sample_dispersed_connected_group_states(
        undir_adj,
        dist_matrix,
        n_select=n_ghost,
        max_dist=params.seq_len,
        rng=rng_ghost,
    )

    reachable_states = [s for s in range(n_states) if int(dist_matrix[0, s]) <= params.seq_len]
    if not reachable_states:
        raise ValueError("No reachable states found within seq_len.")

    seen_strings: set[tuple[int, ...]] = set()
    observed_edges: set[tuple[int, int]] = set()
    pool_tokens = np.empty((params.pool_size, params.seq_len), dtype=np.int64)
    pool_state_idxs = np.empty(params.pool_size, dtype=np.int64)
    pool_rot_k = np.empty(params.pool_size, dtype=np.int64)
    pool_flip_f = np.empty(params.pool_size, dtype=np.int64)

    # Reserve indices 0..n_ghost-1 for the connected unique-state ghost set.
    for anchor_idx, s_idx in enumerate(ghost_state_idxs):
        arr = _generate_unique_word(
            s_idx,
            mul_table=mul_table,
            dist_matrix=dist_matrix,
            seq_len=params.seq_len,
            seen_strings=seen_strings,
            rng=rng,
            prefer_long=True,
        )
        red = reduce_group_word(mul_table, arr)
        if red != s_idx:
            raise RuntimeError(
                f"Generated word failed exact group reduction check (expected {s_idx}, got {red})."
            )
        pool_tokens[anchor_idx] = arr
        pool_state_idxs[anchor_idx] = s_idx
        pool_rot_k[anchor_idx] = elem_rot_k[s_idx]
        pool_flip_f[anchor_idx] = elem_flip_f[s_idx]
        if params.ensure_transition_cover:
            _record_word_transitions(mul_table, arr, observed_edges)

    cursor = n_ghost
    if params.ensure_transition_cover:
        total_edges = n_states * n_gens
        rng_cover = np.random.default_rng(params.world_seed + 2000003)
        for src_state in range(n_states):
            for action in range(n_gens):
                if (src_state, action) in observed_edges:
                    continue
                if cursor >= params.pool_size:
                    raise ValueError(
                        f"pool_size={params.pool_size} exhausted while ensuring full transition cover: "
                        f"covered {len(observed_edges)}/{total_edges} (state, generator) edges. "
                        f"Increase pool_size."
                    )
                arr, end_state = _generate_unique_transition_cover_word(
                    src_state,
                    action,
                    mul_table=mul_table,
                    dist_matrix=dist_matrix,
                    seq_len=params.seq_len,
                    seen_strings=seen_strings,
                    rng=rng_cover,
                )
                red = reduce_group_word(mul_table, arr)
                if red != end_state:
                    raise RuntimeError(
                        f"Transition-cover word failed exact reduction check "
                        f"(expected {end_state}, got {red})."
                    )
                pool_tokens[cursor] = arr
                pool_state_idxs[cursor] = end_state
                pool_rot_k[cursor] = elem_rot_k[end_state]
                pool_flip_f[cursor] = elem_flip_f[end_state]
                _record_word_transitions(mul_table, arr, observed_edges)
                cursor += 1
        if len(observed_edges) != total_edges:
            raise RuntimeError(
                f"Transition cover incomplete: {len(observed_edges)}/{total_edges}."
            )
        transition_cover_ids = np.arange(cursor, dtype=np.int64)
    else:
        transition_cover_ids = np.empty(0, dtype=np.int64)

    # Fill remaining pool via shuffled round-robin over reachable states.
    n_reach = len(reachable_states)
    while cursor < params.pool_size:
        order = rng.permutation(n_reach)
        for o_i in order:
            if cursor >= params.pool_size:
                break
            s_idx = int(reachable_states[int(o_i)])
            arr = _generate_unique_word(
                s_idx,
                mul_table=mul_table,
                dist_matrix=dist_matrix,
                seq_len=params.seq_len,
                seen_strings=seen_strings,
                rng=rng,
                prefer_long=False,
            )
            pool_tokens[cursor] = arr
            pool_state_idxs[cursor] = s_idx
            pool_rot_k[cursor] = elem_rot_k[s_idx]
            pool_flip_f[cursor] = elem_flip_f[s_idx]
            cursor += 1

    if len(seen_strings) != params.pool_size:
        raise RuntimeError(
            f"Duplicate word sequences detected: {len(seen_strings)} unique vs {params.pool_size}."
        )

    ghost_reserve = np.arange(n_ghost, dtype=np.int64)
    return FiniteGroupPool(
        params=params,
        elements=elements,
        action_labels=labels,
        mul_table=_freeze_array(mul_table),
        inv_action=_freeze_array(inv_action),
        dist_matrix=_freeze_array(dist_matrix),
        diameter=diameter,
        tokens=_freeze_array(pool_tokens),
        state_indices=_freeze_array(pool_state_idxs),
        rot_k=_freeze_array(pool_rot_k),
        flip_f=_freeze_array(pool_flip_f),
        ghost_reserve_ids=_freeze_array(ghost_reserve),
        transition_cover_ids=_freeze_array(transition_cover_ids),
    )


def compute_exact_group_diameter(
    group_family: str,
    *,
    order_n: int = 80,
    cyclic_order: int = 7,
    extra_rot_step: int | None = None,
) -> int:
    """Compute the exact undirected Cayley graph diameter for a group specification."""
    probe_params = FiniteGroupParams(
        group_family=group_family,
        order_n=order_n,
        cyclic_order=cyclic_order,
        extra_rot_step=extra_rot_step,
        seq_len=2,
        pool_size=1,
        ghost_reserve_size=1,
    )
    _, _, mul_table, _, _, _ = _build_group_structure(probe_params)
    dist_matrix, _ = _compute_all_pairs_cayley_distances(mul_table)
    return int(np.max(dist_matrix))
