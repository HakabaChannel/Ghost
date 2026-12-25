"""Fifth knowledge universe: Dyck-k / Regular DFA ``DyckWorld`` (R-2 / W5).

Strictly uses ONLY Python standard library, ``numpy``, ``ghost.core``, and ``ghost.worlds.base``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ghost.core.types import (
    AnchorSet,
    LocalChart,
    ObservationView,
    assert_disjoint_anchor_sets,
)
from ghost.worlds.base import BaseWorld
from ghost.worlds.dyck.automaton import (
    DyckAutomatonPool,
    DyckParams,
    build_distance_knn,
    build_dyck_pool,
    compute_state_distance_matrix,
)
from ghost.worlds.dyck.renderer import (
    render_flat_onehot_view,
    render_onehot_seq_view,
    render_pair_grid_view,
    render_tokens_view,
)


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


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer (got {seed!r}).")
    return int(seed)


class DyckWorld(BaseWorld):
    """Hierarchical Dyck-k stack world and matched regular-DFA control worlds.

    Provides three heterogeneous, purely syntactic, non-leaking observation views:
    - ``"tokens"`` (``modality="tokens"``): ``(N, seq_len)`` ``int64``
    - ``"onehot_seq"`` (``modality="sequence"``): ``(N, seq_len, 2 * max_k + 1)`` ``float32``
    - ``"pair_grid"`` (``modality="image"``): ``(N, 2 * max_k + 2, seq_len, seq_len)`` ``float32``

    Explicit flat helper (not included in ``render_views``):
    - ``render_flat_onehot_view(anchors)``: ``(N, seq_len * (2 * max_k + 1))`` ``float32``
    """

    def __init__(
        self,
        params: DyckParams | None = None,
        *,
        world_id: str | None = None,
    ) -> None:
        if params is None:
            resolved_params = DyckParams()
        elif isinstance(params, DyckParams):
            resolved_params = params
        else:
            raise ValueError("params must be a DyckParams instance or None.")

        if world_id is None:
            if resolved_params.mode == "dyck_stack":
                resolved_id = (
                    f"dyck_k{resolved_params.n_types}_d{resolved_params.max_depth}"
                    f"_s{resolved_params.world_seed}_v1"
                )
            elif resolved_params.mode == "dfa_ring_counter":
                resolved_id = (
                    f"dfa_ring_k{resolved_params.n_types}_m{resolved_params.counter_mod}"
                    f"_s{resolved_params.world_seed}_v1"
                )
            else:
                resolved_id = (
                    f"dfa_parity_k{resolved_params.n_types}_d{resolved_params.max_depth}"
                    f"_p{resolved_params.parity_mod}_s{resolved_params.world_seed}_v1"
                )
        else:
            if not isinstance(world_id, str) or not world_id.strip():
                raise ValueError("world_id must be a non-empty string or None.")
            resolved_id = world_id

        self._params = resolved_params
        self._world_id = resolved_id
        self._pool: DyckAutomatonPool = build_dyck_pool(resolved_params)

    @property
    def world_id(self) -> str:
        return self._world_id

    @property
    def params(self) -> DyckParams:
        return self._params

    @property
    def pool_size(self) -> int:
        return self._params.pool_size

    @property
    def n_total_states(self) -> int:
        return self._params.n_total_states

    @property
    def n_ghost_reserve(self) -> int:
        return int(self._pool.ghost_reserve_ids.shape[0])

    def _validate_anchors(self, anchors: AnchorSet) -> np.ndarray:
        if not isinstance(anchors, AnchorSet):
            raise ValueError("anchors must be an AnchorSet instance.")
        if anchors.world_id != self._world_id:
            raise ValueError(
                f"AnchorSet world_id mismatch: expected {self._world_id!r}, "
                f"got {anchors.world_id!r}."
            )
        ids = anchors.anchor_ids
        if not np.issubdtype(ids.dtype, np.integer):
            raise ValueError(f"DyckWorld requires integer anchor_ids (got {ids.dtype}).")
        if bool(np.any(ids < 0)) or bool(np.any(ids >= self.pool_size)):
            raise ValueError(
                f"DyckWorld anchor_ids must be in [0, {self.pool_size})."
            )
        return ids.astype(np.int64, copy=False)

    def get_tokens(self, anchors: AnchorSet) -> np.ndarray:
        """Return raw token array ``(N, seq_len)`` ``int64`` aligned to ``anchors``."""
        ids = self._validate_anchors(anchors)
        return np.array(self._pool.tokens[ids], dtype=np.int64, copy=True)

    def sample_anchors(self, n: int, seed: int) -> AnchorSet:
        """Deterministically sample ``n`` unique anchor IDs in strict ascending order."""
        n_val = _validate_int_range(n, "n", min_value=1, max_value=self.pool_size)
        seed_val = _validate_seed(seed)

        rng = np.random.default_rng(seed_val)
        chosen = rng.choice(self.pool_size, size=n_val, replace=False)
        anchor_ids = np.sort(chosen).astype(np.int64, copy=False)
        return AnchorSet(
            world_id=self._world_id,
            anchor_ids=anchor_ids,
            metadata={
                "mode": self._params.mode,
                "n_types": self._params.n_types,
                "max_depth": self._params.max_depth,
                "world_seed": self._params.world_seed,
                "seed": seed_val,
                "split": "sample",
            },
        )

    def sample_disjoint_splits(
        self,
        split_sizes: Mapping[str, int],
        seed: int,
    ) -> dict[str, AnchorSet]:
        """Partition anchors into strictly disjoint named splits with 0% string overlap.

        If ``"ghost"`` is requested with size ``<= n_ghost_reserve``, assigns a prefix
        of the pre-reserved connected unique-state ghost set (indices ``0..n_ghost-1``)
        and assigns all remaining splits strictly from the remaining pool anchors.
        """
        if not isinstance(split_sizes, Mapping) or len(split_sizes) == 0:
            raise ValueError("split_sizes must be a non-empty mapping of split_name -> size.")
        seed_val = _validate_seed(seed)

        validated: list[tuple[str, int]] = []
        total_requested = 0
        for raw_name, raw_size in split_sizes.items():
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError("split_sizes keys must be non-empty strings.")
            sz = _validate_int_range(raw_size, f"split_sizes[{raw_name!r}]", min_value=1)
            validated.append((raw_name, sz))
            total_requested += sz

        if total_requested > self.pool_size:
            raise ValueError(
                f"Sum of split_sizes ({total_requested}) exceeds pool_size ({self.pool_size})."
            )

        rng = np.random.default_rng(seed_val)
        reserved = self._pool.ghost_reserve_ids
        assigned: dict[str, np.ndarray] = {}
        used_mask = np.zeros(self.pool_size, dtype=bool)

        for name, sz in validated:
            if name == "ghost":
                if sz <= int(reserved.shape[0]):
                    ghost_ids = np.sort(reserved[:sz]).astype(np.int64, copy=False)
                    assigned[name] = ghost_ids
                    used_mask[ghost_ids] = True
                break

        remaining_ids = np.flatnonzero(~used_mask).astype(np.int64, copy=False)
        perm = remaining_ids[rng.permutation(remaining_ids.shape[0])]
        cursor = 0
        for name, sz in validated:
            if name in assigned:
                continue
            ids = np.sort(perm[cursor : cursor + sz]).astype(np.int64, copy=False)
            cursor += sz
            assigned[name] = ids

        splits: dict[str, AnchorSet] = {}
        for name, _ in validated:
            splits[name] = AnchorSet(
                world_id=self._world_id,
                anchor_ids=assigned[name],
                metadata={
                    "mode": self._params.mode,
                    "n_types": self._params.n_types,
                    "max_depth": self._params.max_depth,
                    "world_seed": self._params.world_seed,
                    "seed": seed_val,
                    "split": name,
                },
            )

        assert_disjoint_anchor_sets(splits)
        # Verify 0.0% raw token string overlap across all splits.
        seen_toks: set[tuple[int, ...]] = set()
        for name, aset in splits.items():
            toks = self._pool.tokens[aset.anchor_ids]
            for row in toks:
                key = tuple(int(v) for v in row)
                if key in seen_toks:
                    raise RuntimeError(f"String overlap detected involving split {name!r}.")
                seen_toks.add(key)

        return splits

    def render_views(self, anchors: AnchorSet) -> dict[str, ObservationView]:
        """Render non-leaking ``tokens``, ``onehot_seq``, and ``pair_grid`` views."""
        ids = self._validate_anchors(anchors)
        raw_tokens = self._pool.tokens[ids]
        nt = self._params.n_types
        mk = self._params.max_k
        return {
            "tokens": ObservationView(
                view_name="tokens",
                modality="tokens",
                anchor_ids=anchors.anchor_ids,
                data=render_tokens_view(raw_tokens, n_types=nt, max_k=mk),
            ),
            "onehot_seq": ObservationView(
                view_name="onehot_seq",
                modality="sequence",
                anchor_ids=anchors.anchor_ids,
                data=render_onehot_seq_view(raw_tokens, n_types=nt, max_k=mk),
            ),
            "pair_grid": ObservationView(
                view_name="pair_grid",
                modality="image",
                anchor_ids=anchors.anchor_ids,
                data=render_pair_grid_view(raw_tokens, n_types=nt, max_k=mk),
            ),
        }

    def render_flat_onehot_view(self, anchors: AnchorSet) -> ObservationView:
        """Render explicit flattened one-hot view ``(N, seq_len * (2 * max_k + 1))``."""
        ids = self._validate_anchors(anchors)
        raw_tokens = self._pool.tokens[ids]
        return ObservationView(
            view_name="flat_onehot",
            modality="numeric",
            anchor_ids=anchors.anchor_ids,
            data=render_flat_onehot_view(
                raw_tokens,
                n_types=self._params.n_types,
                max_k=self._params.max_k,
            ),
        )

    def render_targets(self, anchors: AnchorSet) -> dict[str, np.ndarray]:
        """Return target dictionary ``stack_slots``, ``top_of_stack``, and ``stack_depth``."""
        ids = self._validate_anchors(anchors)
        return {
            "stack_slots": np.array(self._pool.stack_slots[ids], dtype=np.int64, copy=True),
            "top_of_stack": np.array(self._pool.top_of_stack[ids], dtype=np.int64, copy=True),
            "stack_depth": np.array(self._pool.stack_depth[ids], dtype=np.int64, copy=True),
        }

    def compute_string_overlap_rate(
        self,
        splits: Mapping[str, AnchorSet],
    ) -> float:
        """Return fraction of duplicate raw token sequences across all provided splits."""
        total = 0
        seen: set[tuple[int, ...]] = set()
        for aset in splits.values():
            ids = self._validate_anchors(aset)
            for row in self._pool.tokens[ids]:
                total += 1
                seen.add(tuple(int(v) for v in row))
        if total == 0:
            return 0.0
        return float((total - len(seen)) / total)

    def _surface_hamming_distance_matrix(self, ids: np.ndarray) -> np.ndarray:
        toks = self._pool.tokens[ids]  # (N, L)
        return np.sum(toks[:, None, :] != toks[None, :, :], axis=2).astype(np.int32)

    def ground_truth_chart(self, anchors: AnchorSet, k: int) -> LocalChart:
        """Construct the exact automaton shortest-path k-NN ``LocalChart`` over ``anchors``."""
        ids = self._validate_anchors(anchors)
        state_idxs = self._pool.state_indices[ids]
        dist_mat = compute_state_distance_matrix(
            self._params,
            list(self._pool.states),
            state_idxs,
        ).astype(np.float64)
        tiebreak = self._pool.state_indices[ids].astype(np.float64)[None, :]
        tiebreak = np.broadcast_to(tiebreak, dist_mat.shape).copy()
        neighbors, weights = build_distance_knn(dist_mat, tiebreak, k=k)
        return LocalChart(
            source_id=self._world_id,
            layer_name=f"ground_truth_{self._params.mode}",
            anchor_ids=anchors.anchor_ids,
            k=int(k),
            neighbors=neighbors,
            weights=weights,
        )

    def surface_hamming_baseline_chart(self, anchors: AnchorSet, k: int) -> LocalChart:
        """Construct the surface-token Hamming k-NN ``LocalChart`` for divergence audits."""
        ids = self._validate_anchors(anchors)
        ham_dist = self._surface_hamming_distance_matrix(ids).astype(np.float64)
        neighbors, weights = build_distance_knn(ham_dist, None, k=k)
        return LocalChart(
            source_id=self._world_id,
            layer_name="baseline_surface_hamming",
            anchor_ids=anchors.anchor_ids,
            k=int(k),
            neighbors=neighbors,
            weights=weights,
        )
