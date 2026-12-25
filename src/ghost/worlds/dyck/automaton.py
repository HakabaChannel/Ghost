"""Pure-Python/NumPy Dyck-k and regular DFA automata, exact distances, and disjoint splits.

Strictly uses ONLY Python standard library and ``numpy`` (no ``torch``, ``scipy``,
``pickle``, ``matplotlib``, or bare ``assert`` statements).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

ALLOWED_DYCK_MODES: tuple[str, ...] = (
    "dyck_stack",
    "dfa_ring_counter",
    "dfa_stack_parity",
)

PAD_TOKEN: int = 0
_DEFAULT_GHOST_RESERVE: int = 160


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


def _count_tree_states(k: int, max_depth: int) -> int:
    """Return |V(k, D)| = (k^(D+1) - 1) / (k - 1) for k >= 2."""
    return int((k ** (max_depth + 1) - 1) // (k - 1))


@dataclass(frozen=True)
class DyckParams:
    """Frozen configuration parameters for ``DyckWorld``."""

    mode: str = "dyck_stack"
    n_types: int = 2
    max_depth: int = 7
    seq_len: int = 20
    counter_mod: int = 4
    parity_mod: int = 2
    world_seed: int = 42
    pool_size: int = 3280
    max_k: int = 4
    max_depth_slots: int = 8

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or self.mode not in ALLOWED_DYCK_MODES:
            raise ValueError(
                f"mode must be one of {ALLOWED_DYCK_MODES} (got {self.mode!r})."
            )
        max_k = _validate_int_range(self.max_k, "max_k", min_value=2)
        max_slots = _validate_int_range(self.max_depth_slots, "max_depth_slots", min_value=2)
        n_types = _validate_int_range(self.n_types, "n_types", min_value=2, max_value=max_k)
        max_depth = _validate_int_range(self.max_depth, "max_depth", min_value=1, max_value=max_slots)
        seq_len = _validate_int_range(self.seq_len, "seq_len", min_value=4)
        counter_mod = _validate_int_range(self.counter_mod, "counter_mod", min_value=2, max_value=8)
        parity_mod = _validate_int_range(self.parity_mod, "parity_mod", min_value=2, max_value=4)
        world_seed = _validate_int_range(self.world_seed, "world_seed", min_value=0)
        pool_size = _validate_int_range(self.pool_size, "pool_size", min_value=1)

        if self.mode == "dyck_stack":
            n_states = _count_tree_states(n_types, max_depth)
            if n_states < 200:
                raise ValueError(
                    f"dyck_stack requires |V(k={n_types}, D={max_depth})| >= 200 (got {n_states})."
                )
            if seq_len < max_depth + 1:
                raise ValueError(
                    f"seq_len ({seq_len}) must be >= max_depth + 1 ({max_depth + 1})."
                )
        elif self.mode == "dfa_ring_counter":
            if n_types > max_slots:
                raise ValueError(
                    f"dfa_ring_counter requires n_types ({n_types}) <= max_depth_slots ({max_slots})."
                )
            n_states = int(counter_mod ** n_types)
            if n_states < 200:
                raise ValueError(
                    f"dfa_ring_counter requires counter_mod^n_types >= 200 "
                    f"(got {counter_mod}^{n_types} = {n_states})."
                )
        elif self.mode == "dfa_stack_parity":
            if max_depth + 1 > max_slots:
                raise ValueError(
                    f"dfa_stack_parity requires max_depth + 1 ({max_depth + 1}) <= "
                    f"max_depth_slots ({max_slots})."
                )
            n_states = _count_tree_states(n_types, max_depth) * parity_mod
            if n_states < 200:
                raise ValueError(
                    f"dfa_stack_parity requires |V(k={n_types}, D={max_depth})| * parity_mod >= 200 "
                    f"(got {n_states})."
                )
            if seq_len < max_depth + 2:
                raise ValueError(
                    f"seq_len ({seq_len}) must be >= max_depth + 2 ({max_depth + 2}) "
                    "for dfa_stack_parity."
                )

        object.__setattr__(self, "mode", self.mode)
        object.__setattr__(self, "n_types", n_types)
        object.__setattr__(self, "max_depth", max_depth)
        object.__setattr__(self, "seq_len", seq_len)
        object.__setattr__(self, "counter_mod", counter_mod)
        object.__setattr__(self, "parity_mod", parity_mod)
        object.__setattr__(self, "world_seed", world_seed)
        object.__setattr__(self, "pool_size", pool_size)
        object.__setattr__(self, "max_k", max_k)
        object.__setattr__(self, "max_depth_slots", max_slots)

    @property
    def vocab_size(self) -> int:
        """Unified vocabulary size: 0=PAD, 1..max_k=OPEN, max_k+1..2*max_k=CLOSE."""
        return 2 * self.max_k + 1

    @property
    def n_total_states(self) -> int:
        if self.mode == "dyck_stack":
            return _count_tree_states(self.n_types, self.max_depth)
        if self.mode == "dfa_ring_counter":
            return int(self.counter_mod ** self.n_types)
        return _count_tree_states(self.n_types, self.max_depth) * self.parity_mod

    @property
    def num_slot_classes(self) -> int:
        """Unified slot class cardinality across default regimes (0=EMPTY, 1..4)."""
        return max(self.max_k, self.counter_mod if self.mode == "dfa_ring_counter" else self.max_k) + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "n_types": self.n_types,
            "max_depth": self.max_depth,
            "seq_len": self.seq_len,
            "counter_mod": self.counter_mod,
            "parity_mod": self.parity_mod,
            "world_seed": self.world_seed,
            "pool_size": self.pool_size,
            "max_k": self.max_k,
            "max_depth_slots": self.max_depth_slots,
            "vocab_size": self.vocab_size,
            "n_total_states": self.n_total_states,
        }


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, copy=True)
    out.setflags(write=False)
    return out


def _enumerate_stack_states(n_types: int, max_depth: int) -> list[tuple[int, ...]]:
    """Enumerate all Dyck-k stack states up to ``max_depth`` in BFS order."""
    states: list[tuple[int, ...]] = [()]
    q: deque[tuple[int, ...]] = deque([()])
    while q:
        s = q.popleft()
        if len(s) >= max_depth:
            continue
        for c in range(1, n_types + 1):
            nxt = s + (c,)
            states.append(nxt)
            q.append(nxt)
    return states


def _enumerate_counter_states(n_types: int, counter_mod: int) -> list[tuple[int, ...]]:
    """Enumerate all ring-counter states in Z_m^k in lexicographic order."""
    states: list[tuple[int, ...]] = [()]
    for _ in range(n_types):
        states = [s + (v,) for s in states for v in range(counter_mod)]
    return states


def _stack_distance(s1: tuple[int, ...], s2: tuple[int, ...]) -> int:
    lcp = 0
    lim = min(len(s1), len(s2))
    while lcp < lim and s1[lcp] == s2[lcp]:
        lcp += 1
    return len(s1) + len(s2) - 2 * lcp


def _ring_distance(s1: tuple[int, ...], s2: tuple[int, ...], mod: int) -> int:
    total = 0
    for a, b in zip(s1, s2):
        d = abs(a - b)
        total += d if d <= mod - d else mod - d
    return total


def _reduce_dyck_sequence(
    tokens: np.ndarray,
    n_types: int,
    max_depth: int,
) -> tuple[tuple[int, ...], int]:
    """Deterministically execute a token sequence and return ``(stack, n_cancels)``."""
    stack: list[int] = []
    n_cancels = 0
    for raw_tok in tokens:
        tok = int(raw_tok)
        if tok == PAD_TOKEN:
            continue
        if 1 <= tok <= n_types:
            stack.append(tok)
            if len(stack) > max_depth:
                raise ValueError(
                    f"Stack depth exceeded max_depth={max_depth} while reducing sequence."
                )
        elif n_types + 1 <= tok <= 2 * n_types:
            ctype = tok - n_types
            if not stack or stack[-1] != ctype:
                raise ValueError(
                    f"Invalid CLOSE token {tok} (type {ctype}) on stack {stack}."
                )
            stack.pop()
            n_cancels += 1
        else:
            raise ValueError(f"Token {tok} out of valid range [0, {2 * n_types}].")
    return tuple(stack), n_cancels


def _reduce_counter_sequence(
    tokens: np.ndarray,
    n_types: int,
    counter_mod: int,
) -> tuple[int, ...]:
    counts = [0] * n_types
    for raw_tok in tokens:
        tok = int(raw_tok)
        if tok == PAD_TOKEN:
            continue
        if 1 <= tok <= n_types:
            c = tok - 1
            counts[c] = (counts[c] + 1) % counter_mod
        elif n_types + 1 <= tok <= 2 * n_types:
            c = tok - n_types - 1
            counts[c] = (counts[c] - 1) % counter_mod
        else:
            raise ValueError(f"Token {tok} out of valid range [0, {2 * n_types}].")
    return tuple(counts)


def _sample_connected_stack_states(
    n_types: int,
    max_depth: int,
    n_select: int,
    rng: np.random.Generator,
) -> list[tuple[int, ...]]:
    """Sample an ancestor-closed connected subtree of exact size ``n_select`` reaching ``max_depth``.

    Starts at root ``()`` and iteratively adds one unvisited child of a node already in
    the selected tree using depth-biased probabilities so deep states up to ``max_depth``
    are reliably reached while maintaining strict ancestor closure (``LCC = 1.0``).
    """
    selected: list[tuple[int, ...]] = [()]
    selected_set: set[tuple[int, ...]] = {()}
    frontier: list[tuple[int, ...]] = [(c,) for c in range(1, n_types + 1)]
    frontier_set: set[tuple[int, ...]] = set(frontier)

    # First guarantee a single spine reaching max_depth so depth D is always visited.
    curr: tuple[int, ...] = ()
    while len(selected) < n_select and len(curr) < max_depth:
        nxt_type = int(rng.integers(1, n_types + 1))
        nxt = curr + (nxt_type,)
        selected.append(nxt)
        selected_set.add(nxt)
        frontier_set.discard(nxt)
        frontier = [s for s in frontier if s != nxt]
        if len(nxt) < max_depth:
            for c in range(1, n_types + 1):
                child = nxt + (c,)
                if child not in selected_set and child not in frontier_set:
                    frontier.append(child)
                    frontier_set.add(child)
        curr = nxt

    # Expand remaining nodes with mild depth bias from the ancestor-closed frontier.
    while len(selected) < n_select:
        if not frontier:
            raise RuntimeError(
                f"Cannot select {n_select} connected stack states for k={n_types}, D={max_depth}."
            )
        depths = np.asarray([len(s) for s in frontier], dtype=np.float64)
        weights = (1.0 + depths) ** 1.0
        probs = weights / float(np.sum(weights))
        pick_idx = int(rng.choice(len(frontier), p=probs))
        node = frontier[pick_idx]
        frontier[pick_idx] = frontier[-1]
        frontier.pop()
        frontier_set.discard(node)
        selected.append(node)
        selected_set.add(node)
        if len(node) < max_depth:
            for c in range(1, n_types + 1):
                child = node + (c,)
                if child not in selected_set and child not in frontier_set:
                    frontier.append(child)
                    frontier_set.add(child)

    return selected


def _sample_connected_counter_states(
    n_types: int,
    counter_mod: int,
    n_select: int,
    rng: np.random.Generator,
) -> list[tuple[int, ...]]:
    """Sample a connected BFS subset of exact size ``n_select`` from torus Z_m^k."""
    origin = (0,) * n_types
    selected: list[tuple[int, ...]] = [origin]
    seen: set[tuple[int, ...]] = {origin}
    frontier: list[tuple[int, ...]] = []
    frontier_set: set[tuple[int, ...]] = set()

    def _push_neighbors(state: tuple[int, ...]) -> None:
        moves: list[tuple[int, ...]] = []
        for idx in range(n_types):
            for delta in (1, -1):
                lst = list(state)
                lst[idx] = (lst[idx] + delta) % counter_mod
                nxt = tuple(lst)
                if nxt not in seen and nxt not in frontier_set:
                    moves.append(nxt)
        if moves:
            order = rng.permutation(len(moves))
            for o_i in order:
                nxt = moves[int(o_i)]
                frontier.append(nxt)
                frontier_set.add(nxt)

    _push_neighbors(origin)
    while len(selected) < n_select:
        if not frontier:
            raise RuntimeError(
                f"Cannot select {n_select} connected counter states for k={n_types}, m={counter_mod}."
            )
        # Prefer early BFS shell with slight randomization for connected torus patches.
        window = min(len(frontier), max(4, 2 * n_types))
        pick_idx = int(rng.integers(0, window))
        node = frontier.pop(pick_idx)
        frontier_set.discard(node)
        selected.append(node)
        seen.add(node)
        _push_neighbors(node)

    return selected


def _generate_dyck_prefix(
    target_stack: tuple[int, ...],
    *,
    n_types: int,
    max_depth: int,
    seq_len: int,
    rng: np.random.Generator,
    exact_parity_mod: int | None = None,
    target_parity: int | None = None,
    min_eff_len: int = 4,
) -> np.ndarray:
    """Construct a valid left-padded Dyck prefix reducing exactly to ``target_stack``.

    Uses valid matched-pair insertion so depth never exceeds ``max_depth`` at any step
    and every inserted pair contributes +1 to ``n_cancels`` (enabling exact parity control).
    """
    base_len = len(target_stack)
    min_len = max(min_eff_len, base_len)
    if (min_len - base_len) % 2 != 0:
        min_len += 1

    valid_lengths: list[int] = []
    for cand_len in range(min_len, seq_len + 1, 2):
        n_extra = (cand_len - base_len) // 2
        if exact_parity_mod is not None and target_parity is not None:
            if (n_extra % exact_parity_mod) != target_parity:
                continue
        valid_lengths.append(cand_len)

    if not valid_lengths:
        raise RuntimeError(
            f"No valid sequence length in [{min_eff_len}, {seq_len}] for stack len {base_len} "
            f"(parity_mod={exact_parity_mod}, target_parity={target_parity})."
        )

    eff_len = valid_lengths[int(rng.integers(0, len(valid_lengths)))]
    n_extra = (eff_len - base_len) // 2

    seq: list[int] = list(target_stack)
    # Track depth before each insertion slot 0..len(seq).
    for _ in range(n_extra):
        depths: list[int] = [0] * (len(seq) + 1)
        d = 0
        for i, tok in enumerate(seq):
            depths[i] = d
            if 1 <= tok <= n_types:
                d += 1
            else:
                d -= 1
        depths[len(seq)] = d

        valid_slots = [pos for pos, dep in enumerate(depths) if dep < max_depth]
        if not valid_slots:
            raise RuntimeError("No valid insertion slot below max_depth.")
        pos = valid_slots[int(rng.integers(0, len(valid_slots)))]
        ctype = int(rng.integers(1, n_types + 1))
        seq[pos:pos] = [ctype, ctype + n_types]

    out = np.zeros(seq_len, dtype=np.int64)
    out[seq_len - len(seq) :] = np.asarray(seq, dtype=np.int64)
    return out


def _generate_counter_sequence(
    target_state: tuple[int, ...],
    *,
    n_types: int,
    counter_mod: int,
    seq_len: int,
    rng: np.random.Generator,
    min_eff_len: int = 4,
) -> np.ndarray:
    """Construct a left-padded token sequence reducing exactly to ``target_state`` in Z_m^k.

    Because ring-counter transitions commute, adding cancelling (+c, -c) pairs or
    m-cycles and permuting the multiset yields diverse valid strings landing on ``target_state``.
    """
    base_tokens: list[int] = []
    for c_idx, val in enumerate(target_state):
        up_tok = c_idx + 1
        down_tok = c_idx + 1 + n_types
        if val <= counter_mod - val:
            base_tokens.extend([up_tok] * val)
        else:
            base_tokens.extend([down_tok] * (counter_mod - val))

    min_len = max(min_eff_len, len(base_tokens))
    # Choose valid length (same parity as base_tokens for cancelling pairs, or >= min_len with m-cycles).
    valid_lengths = [
        cand for cand in range(min_len, seq_len + 1) if (cand - len(base_tokens)) % 2 == 0
    ]
    if not valid_lengths:
        valid_lengths = list(range(min_len, seq_len + 1))
    eff_len = valid_lengths[int(rng.integers(0, len(valid_lengths)))]
    rem = eff_len - len(base_tokens)

    tokens = list(base_tokens)
    # Optionally inject one m-cycle if rem >= counter_mod and parity is odd (or randomly).
    if rem >= counter_mod and (rem % 2 == 1 or bool(rng.integers(0, 4) == 0)):
        c_idx = int(rng.integers(0, n_types))
        sign_tok = (c_idx + 1) if bool(rng.integers(0, 2) == 0) else (c_idx + 1 + n_types)
        tokens.extend([sign_tok] * counter_mod)
        rem -= counter_mod

    # Fill remaining even slack with cancelling (+c, -c) pairs.
    while rem >= 2:
        c_idx = int(rng.integers(0, n_types))
        tokens.append(c_idx + 1)
        tokens.append(c_idx + 1 + n_types)
        rem -= 2

    if rem != 0:
        # Fallback if counter_mod was odd and parity didn't line up: adjust via exact +c/-c.
        raise RuntimeError(
            f"Unexpected residual length {rem} for counter_mod={counter_mod}, eff_len={eff_len}."
        )

    perm = rng.permutation(len(tokens))
    shuffled = [tokens[int(i)] for i in perm]
    out = np.zeros(seq_len, dtype=np.int64)
    out[seq_len - len(shuffled) :] = np.asarray(shuffled, dtype=np.int64)
    return out


def _generate_unique_string_for_state(
    params: DyckParams,
    state_idx: int,
    state_obj: Any,
    seen_strings: set[tuple[int, ...]],
    rng: np.random.Generator,
    max_attempts: int = 500,
) -> np.ndarray:
    """Sample a valid token array for ``state_obj`` guaranteed not in ``seen_strings``."""
    del state_idx
    for _ in range(max_attempts):
        if params.mode == "dyck_stack":
            arr = _generate_dyck_prefix(
                state_obj,
                n_types=params.n_types,
                max_depth=params.max_depth,
                seq_len=params.seq_len,
                rng=rng,
            )
        elif params.mode == "dfa_ring_counter":
            arr = _generate_counter_sequence(
                state_obj,
                n_types=params.n_types,
                counter_mod=params.counter_mod,
                seq_len=params.seq_len,
                rng=rng,
            )
        else:
            stack_tup, parity_val = state_obj
            arr = _generate_dyck_prefix(
                stack_tup,
                n_types=params.n_types,
                max_depth=params.max_depth,
                seq_len=params.seq_len,
                rng=rng,
                exact_parity_mod=params.parity_mod,
                target_parity=parity_val,
            )
        key = tuple(int(v) for v in arr)
        if key not in seen_strings:
            seen_strings.add(key)
            return arr
    raise RuntimeError(
        f"Failed to generate a unique string for state {state_obj!r} after {max_attempts} attempts "
        f"(mode={params.mode})."
    )


def _encode_state_slots(params: DyckParams, state_obj: Any) -> tuple[np.ndarray, int, int]:
    """Return ``(stack_slots, top_of_stack, stack_depth)`` for a canonical state."""
    slots = np.zeros(params.max_depth_slots, dtype=np.int64)
    if params.mode == "dyck_stack":
        stack_tup: tuple[int, ...] = state_obj
        for idx, tok in enumerate(stack_tup):
            slots[idx] = int(tok)
        top = int(stack_tup[-1]) if stack_tup else 0
        depth = len(stack_tup)
        return slots, top, depth

    if params.mode == "dfa_ring_counter":
        counts: tuple[int, ...] = state_obj
        for idx, val in enumerate(counts):
            slots[idx] = int(val) + 1
        top = int(counts[-1]) + 1 if counts else 0
        depth = int(sum(counts))
        return slots, top, depth

    stack_tup, parity_val = state_obj
    for idx, tok in enumerate(stack_tup):
        slots[idx] = int(tok)
    slots[params.max_depth] = int(parity_val) + 1
    top = int(slots[params.max_depth])
    depth = len(stack_tup)
    return slots, top, depth


def compute_state_distance_matrix(
    params: DyckParams,
    states: list[Any],
    state_indices: np.ndarray,
) -> np.ndarray:
    """Compute exact shortest-path distance matrix over the states referenced by ``state_indices``."""
    n = int(state_indices.shape[0])
    dist = np.zeros((n, n), dtype=np.int32)
    selected = [states[int(idx)] for idx in state_indices]

    if params.mode == "dyck_stack":
        for i in range(n):
            si = selected[i]
            for j in range(i + 1, n):
                d = _stack_distance(si, selected[j])
                dist[i, j] = d
                dist[j, i] = d
        return dist

    if params.mode == "dfa_ring_counter":
        mod = params.counter_mod
        for i in range(n):
            si = selected[i]
            for j in range(i + 1, n):
                d = _ring_distance(si, selected[j], mod)
                dist[i, j] = d
                dist[j, i] = d
        return dist

    pmod = params.parity_mod
    for i in range(n):
        si, qi = selected[i]
        for j in range(i + 1, n):
            sj, qj = selected[j]
            dq = abs(qi - qj)
            dq = dq if dq <= pmod - dq else pmod - dq
            d = _stack_distance(si, sj) + dq
            dist[i, j] = d
            dist[j, i] = d
    return dist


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


@dataclass(frozen=True)
class DyckAutomatonPool:
    """Immutable automaton state table and unique-string anchor pool for ``DyckWorld``."""

    params: DyckParams
    states: tuple[Any, ...]
    tokens: np.ndarray  # (pool_size, seq_len) int64, read-only
    state_indices: np.ndarray  # (pool_size,) int64, read-only
    stack_slots: np.ndarray  # (pool_size, max_depth_slots) int64, read-only
    top_of_stack: np.ndarray  # (pool_size,) int64, read-only
    stack_depth: np.ndarray  # (pool_size,) int64, read-only
    ghost_reserve_ids: np.ndarray  # (n_ghost_reserve,) int64 sorted ascending, read-only


def build_dyck_pool(params: DyckParams) -> DyckAutomatonPool:
    """Construct the deterministic automaton state space and 0%-duplicate string pool."""
    if not isinstance(params, DyckParams):
        raise ValueError("params must be a DyckParams instance.")

    rng = np.random.default_rng(params.world_seed)
    rng_ghost = np.random.default_rng(params.world_seed + 1000003)

    if params.mode == "dyck_stack":
        states_list: list[Any] = _enumerate_stack_states(params.n_types, params.max_depth)
        state_to_idx: dict[Any, int] = {s: idx for idx, s in enumerate(states_list)}
        n_ghost = min(_DEFAULT_GHOST_RESERVE, len(states_list), params.pool_size)
        ghost_states = _sample_connected_stack_states(
            params.n_types, params.max_depth, n_ghost, rng_ghost
        )
        ghost_state_idxs = [state_to_idx[s] for s in ghost_states]
    elif params.mode == "dfa_ring_counter":
        states_list = _enumerate_counter_states(params.n_types, params.counter_mod)
        state_to_idx = {s: idx for idx, s in enumerate(states_list)}
        n_ghost = min(_DEFAULT_GHOST_RESERVE, len(states_list), params.pool_size)
        ghost_states = _sample_connected_counter_states(
            params.n_types, params.counter_mod, n_ghost, rng_ghost
        )
        ghost_state_idxs = [state_to_idx[s] for s in ghost_states]
    else:
        stack_states = _enumerate_stack_states(params.n_types, params.max_depth)
        states_list = [
            (s, q) for s in stack_states for q in range(params.parity_mod)
        ]
        state_to_idx = {s: idx for idx, s in enumerate(states_list)}
        n_ghost_target = min(_DEFAULT_GHOST_RESERVE, len(states_list), params.pool_size)
        n_base_stacks = max(1, n_ghost_target // params.parity_mod)
        base_stacks = _sample_connected_stack_states(
            params.n_types, params.max_depth, n_base_stacks, rng_ghost
        )
        ghost_state_idxs = []
        for s in base_stacks:
            for q in range(params.parity_mod):
                if len(ghost_state_idxs) < n_ghost_target:
                    ghost_state_idxs.append(state_to_idx[(s, q)])

    n_states = len(states_list)
    seen_strings: set[tuple[int, ...]] = set()
    pool_tokens = np.empty((params.pool_size, params.seq_len), dtype=np.int64)
    pool_state_idxs = np.empty(params.pool_size, dtype=np.int64)
    pool_slots = np.empty((params.pool_size, params.max_depth_slots), dtype=np.int64)
    pool_top = np.empty(params.pool_size, dtype=np.int64)
    pool_depth = np.empty(params.pool_size, dtype=np.int64)

    # First reserve indices 0..n_ghost-1 for the connected unique-state ghost set.
    n_ghost_actual = len(ghost_state_idxs)
    for anchor_idx, s_idx in enumerate(ghost_state_idxs):
        s_obj = states_list[s_idx]
        arr = _generate_unique_string_for_state(params, s_idx, s_obj, seen_strings, rng)
        # Verify reduction matches exact canonical state.
        if params.mode == "dyck_stack":
            red_s, _ = _reduce_dyck_sequence(arr, params.n_types, params.max_depth)
            if red_s != s_obj:
                raise RuntimeError("Generated dyck_stack sequence failed exact reduction check.")
        elif params.mode == "dfa_ring_counter":
            red_c = _reduce_counter_sequence(arr, params.n_types, params.counter_mod)
            if red_c != s_obj:
                raise RuntimeError("Generated dfa_ring_counter sequence failed exact reduction check.")
        else:
            red_s, n_can = _reduce_dyck_sequence(arr, params.n_types, params.max_depth)
            if (red_s, n_can % params.parity_mod) != s_obj:
                raise RuntimeError("Generated dfa_stack_parity sequence failed exact reduction check.")

        slots, top, dep = _encode_state_slots(params, s_obj)
        pool_tokens[anchor_idx] = arr
        pool_state_idxs[anchor_idx] = s_idx
        pool_slots[anchor_idx] = slots
        pool_top[anchor_idx] = top
        pool_depth[anchor_idx] = dep

    # Fill the remaining pool via shuffled round-robin over all states for balanced coverage.
    cursor = n_ghost_actual
    while cursor < params.pool_size:
        order = rng.permutation(n_states)
        for o_i in order:
            if cursor >= params.pool_size:
                break
            s_idx = int(o_i)
            s_obj = states_list[s_idx]
            arr = _generate_unique_string_for_state(params, s_idx, s_obj, seen_strings, rng)
            slots, top, dep = _encode_state_slots(params, s_obj)
            pool_tokens[cursor] = arr
            pool_state_idxs[cursor] = s_idx
            pool_slots[cursor] = slots
            pool_top[cursor] = top
            pool_depth[cursor] = dep
            cursor += 1

    if len(seen_strings) != params.pool_size:
        raise RuntimeError(
            f"Duplicate token sequences detected in pool: {len(seen_strings)} unique vs {params.pool_size}."
        )

    ghost_reserve = np.arange(n_ghost_actual, dtype=np.int64)
    return DyckAutomatonPool(
        params=params,
        states=tuple(states_list),
        tokens=_freeze_array(pool_tokens),
        state_indices=_freeze_array(pool_state_idxs),
        stack_slots=_freeze_array(pool_slots),
        top_of_stack=_freeze_array(pool_top),
        stack_depth=_freeze_array(pool_depth),
        ghost_reserve_ids=_freeze_array(ghost_reserve),
    )


def verify_sequence_reduction(params: DyckParams, tokens: np.ndarray) -> bool:
    """Validate that a batch of token sequences obeys vocabulary and reduction rules."""
    arr = np.asarray(tokens, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != params.seq_len:
        raise ValueError(f"Expected tokens shape (N, {params.seq_len}), got {arr.shape}.")
    for row in arr:
        if params.mode in ("dyck_stack", "dfa_stack_parity"):
            _reduce_dyck_sequence(row, params.n_types, params.max_depth)
        else:
            _reduce_counter_sequence(row, params.n_types, params.counter_mod)
    return True
